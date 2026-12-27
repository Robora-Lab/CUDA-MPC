#!/usr/bin/env python3
# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/BabakAkbari/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License with Citation Requirement (see LICENSE). Any public work that uses
# this code must cite: B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive
# Control," arXiv:2608.03051, 2026.

"""
Python example: Reverse Bay Parking between two Rotated Parked Cars with 2-Obstacle OBCA with cuda_mpc.

Problem:     reverse into a bay between two cars parked at an angle, ending centered between them and
             aligned with them: the same task as the C++ car_parking example with the whole bay rotated
             by BAY_THETA. The car starts in the aisle right in front of the gap, perpendicular to the
             bay and facing up the aisle, pulls forward and reverses in.
Model:       cuda_mpc.models.bicycle: kinematic bicycle about the rear axle (wheelbase 2.5 m).
             state [x, y, theta, v], input [accel, steer]; the solver adds the OBCA duals itself.
Cost:        quadratic tracking of the bay pose (heading BAY_THETA).
Constraints: Box (|steer| <= 0.6 rad) + OBCA against the two cars, each the box [obs_min, obs_max]
             rotated by BAY_THETA about its center (cuda_mpc.OBCA(..., obs_theta=[...])), with
             clearance d_min = 0.25 m.
Jacobians:   analytic (exact), from cuda_mpc.models.bicycle.
Plant:       a numpy twin of the same kinematic bicycle, RK4 at the control step.
MPC:         one constant target and identical settings on every step: N = 1000, dt = 100 ms (100 s
             horizon), up to 20 SQP x 200 ADMM per solve with full warm start and early exit at
             tol = 1e-3.
Animation:   written as logs in the format of the C++ example and rendered by
             examples/car_parking/animate.py.

Usage:
  python3 python/examples/reverse_parking_rotated_py.py
  python3 python/examples/reverse_parking_rotated_py.py --show
  python3 python/examples/reverse_parking_rotated_py.py --gif media/reverse_parking_rotated_py.gif
  python3 python/examples/reverse_parking_rotated_py.py --no-checks --show   (testing: no failure checks)
"""
import argparse
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "examples", "common"))
import cuda_mpc
from timing_utils import median_solve_hz, status_summary, tail_solve_ms

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# Vehicle (rear-axle origin, matching the bicycle model): front/rear overhang and width
L_F, L_R, W_CAR = 3.5, 1.0, 2.0
WHEEL_BASE = 2.5

# Scene in the bay frame (bay along +x, target at the origin), rotated by BAY_THETA into the world
BAY_THETA = 0.3                                   # rad, counter-clockwise
BAY_CARS = [((0.0, 3.2), (2.0, 1.5)),             # parked cars beside the bay: (center, half-extents)
            ((0.0, -3.2), (2.0, 1.5))]
START_BAY = (4.0, -(L_F - L_R) / 2)               # right in front of the gap, the car body centered on it
START_HEADING = np.pi / 2                        # perpendicular to the bay, facing up the aisle
D_MIN = 0.25


def bay_to_world(px, py):
    c, s = np.cos(BAY_THETA), np.sin(BAY_THETA)
    return c * px - s * py, s * px + c * py


# OBCA obstacles: box [obs_min, obs_max] about the rotated center, rotated by obs_theta about that center
OBS_MIN, OBS_MAX = [], []
for (bcx, bcy), (bhx, bhy) in BAY_CARS:
    wcx, wcy = bay_to_world(bcx, bcy)
    OBS_MIN += [wcx - bhx, wcy - bhy]
    OBS_MAX += [wcx + bhx, wcy + bhy]
OBS_THETA = [BAY_THETA] * len(BAY_CARS)
# Target: rear axle (L_F - L_R) / 2 behind the bay center, so the parked car is centered between its neighbours
TARGET = (*bay_to_world(-(L_F - L_R) / 2, 0.0), BAY_THETA)


def obstacle_corners(m):
    """Corners of rotated obstacle m (for clearance checks and plotting)."""
    cx = 0.5 * (OBS_MIN[2 * m] + OBS_MAX[2 * m])
    cy = 0.5 * (OBS_MIN[2 * m + 1] + OBS_MAX[2 * m + 1])
    hx = 0.5 * (OBS_MAX[2 * m] - OBS_MIN[2 * m])
    hy = 0.5 * (OBS_MAX[2 * m + 1] - OBS_MIN[2 * m + 1])
    c, s = np.cos(OBS_THETA[m]), np.sin(OBS_THETA[m])
    local = np.array([[hx, hy], [-hx, hy], [-hx, -hy], [hx, -hy]])
    return local @ np.array([[c, s], [-s, c]]) + np.array([cx, cy])


def vehicle_corners(x, y, theta):
    local = np.array([[L_F, W_CAR / 2], [L_F, -W_CAR / 2], [-L_R, -W_CAR / 2], [-L_R, W_CAR / 2]])
    c, s = np.cos(theta), np.sin(theta)
    return local @ np.array([[c, s], [-s, c]]) + np.array([x, y])


def polygon_clearance(p1, p2):
    """Separating-axis clearance between two convex quadrilaterals (> 0: separated, distance lower bound)."""
    best = -1e9
    for poly in (p1, p2):
        for i in range(4):
            e = poly[(i + 1) % 4] - poly[i]
            ax = np.array([-e[1], e[0]]) / np.linalg.norm(e)
            a, b = p1 @ ax, p2 @ ax
            best = max(best, max(a.min() - b.max(), b.min() - a.max()))
    return best


def run_reverse_parking(steps: int = 150, N: int = 1000, dt: float = 0.1, checks: bool = True, sqp_tol: float = 1e-3):
    model = cuda_mpc.models.bicycle(wheelbase=WHEEL_BASE)  # OBCA duals: added by the solver
    obca = cuda_mpc.OBCA(n_obs=2, pose=[0, 1, 2], obs_min=OBS_MIN, obs_max=OBS_MAX, ego_g=[L_F, L_R, W_CAR / 2, W_CAR / 2],
                         d_min=D_MIN, obs_theta=OBS_THETA)
    box = cuda_mpc.Box(u_min=[-1e7, -0.6], u_max=[1e7, 0.6])  # steering limit
    solver = cuda_mpc.compile_solver(model, N=N, constraints=[box, obca], verbose=True)
    solver.set_options(sqp_iterations=20, admm_iterations=200, dt=dt, exit_tol=1e-3, rel_tol=1e-3, sqp_tol=sqp_tol,
                       rho=200.0)

    # state [x, y, theta, v], input [accel, steer]
    solver.set_cost(Q=[3.0, 3.0, 100.0, 0.0], R=[1.0, 5.0], Q_terminal=[10.0, 10.0, 100.0, 0.1])
    solver.set_reference([TARGET[0], TARGET[1], TARGET[2], 0.0])

    obstacles = [obstacle_corners(m) for m in range(2)]
    x = np.array([*bay_to_world(*START_BAY), BAY_THETA + START_HEADING, 0.0], dtype=np.float64)
    u = np.array([0.0, 0.0], dtype=np.float64)

    times = np.arange(steps, dtype=np.float64) * dt
    states = np.zeros((steps, 4))
    controls = np.zeros((steps, 2))
    stats = []
    horizons = np.zeros((steps, N + 1, 6), dtype=np.float32)
    min_clr = 1e9
    statuses = []
    for k in range(steps):
        states[k] = x
        u_opt, st = solver.solve(x, u)
        statuses.append(st["status"])
        u = u_opt.astype(np.float64)
        controls[k] = u
        stats.append(st)
        horizons[k] = solver.predicted_trajectory()[:, :6]
        car = vehicle_corners(*x[:3])
        min_clr = min(min_clr, min(polygon_clearance(car, ob) for ob in obstacles))

        def f(s):
            return np.array([s[3] * np.cos(s[2]), s[3] * np.sin(s[2]), s[3] * np.tan(u[1]) / WHEEL_BASE, u[0]])

        k1 = f(x)
        k2 = f(x + 0.5 * dt * k1)
        k3 = f(x + 0.5 * dt * k2)
        k4 = f(x + dt * k3)
        x = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    freqs = np.array([s["freq_hz"] for s in stats])
    p99_ms, max_ms = tail_solve_ms(freq_hz=freqs)
    print(f"[py reverse parking, rotated obstacles] steps={steps} | med_freq={median_solve_hz(freq_hz=freqs):.1f} Hz | "
        f"p99={p99_ms:.3f} ms max={max_ms:.3f} ms | {status_summary(statuses)} | "
          f"x_end=[{x[0]:.3f}, {x[1]:.3f}, {x[2]:.3f}, {x[3]:.3f}] | min_clr={min_clr:+.3f} m (d_min {D_MIN})")


    if checks:
        assert np.hypot(x[0] - TARGET[0], x[1] - TARGET[1]) < 0.20, f"Car failed to park: {x}"
        assert abs(x[2] - TARGET[2]) < 0.05, f"Car not aligned with the parked cars: heading {x[2]} vs {TARGET[2]}"
        assert min_clr > 0.0, f"Collision with a parked car! min_clr={min_clr}"
    return times, states, controls, stats, horizons, N


def write_logs(log_dir, times, states, controls, stats, horizons, N):
    """Logs in the format of examples/car_parking, plus a config with the rotated obstacles."""
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, "car_parking_log.csv"), "w") as f:
        f.write("time,x,y,theta,v,a,delta,solve_ms,freq_hz,iters_total,residual\n")
        for t, s, c, st in zip(times, states, controls, stats):
            f.write(f"{t:.6f},{s[0]:.6f},{s[1]:.6f},{s[2]:.6f},{s[3]:.6f},{c[0]:.6f},{c[1]:.6f},"
                    f"{st['solve_ms']:.6f},{st['freq_hz']:.6f},{st['iters_total']},{st['residual']:.6f}\n")
    with open(os.path.join(log_dir, "car_parking_horizon_log.csv"), "w") as f:
        f.write("time" + "".join(f",x_{j},y_{j},theta_{j},v_{j},a_{j},steer_{j}" for j in range(N + 1)) + "\n")
        for t, h in zip(times, horizons):
            f.write(f"{t:.4f}," + ",".join(f"{v:.4f}" for v in h.reshape(-1)) + "\n")
    with open(os.path.join(log_dir, "config.yaml"), "w") as f:
        f.write(f"obs_min: {[round(float(v), 6) for v in OBS_MIN]}\nobs_max: {[round(float(v), 6) for v in OBS_MAX]}\n"
                f"obs_theta: {[float(v) for v in OBS_THETA]}\nd_min: {float(D_MIN)}\ncar_geom: [{L_F}, {L_R}, {W_CAR}]\n"
                f"target: [{float(TARGET[0])}, {float(TARGET[1])}, {float(TARGET[2])}]\n")


# ---------------- animation ----------------
def render_gif(gif_path, times, states, controls, stats, horizons, N, show=False):
    """write the animation to gif_path, or with show=True play it in a window (nothing saved)."""
    import tempfile
    with tempfile.TemporaryDirectory() as log_dir:
        write_logs(log_dir, times, states, controls, stats, horizons, N)
        cmd = [sys.executable, os.path.join(REPO, "examples", "car_parking", "animate.py"),
               "--log-dir", log_dir, "--config", os.path.join(log_dir, "config.yaml"),
               "--title", "CUDA MPC (Python): Reverse Parking, Rotated Obstacles"]
        cmd += ["--show", "--output", ""] if show else ["--output", gif_path]
        subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--gif", default=None, help="write an animation to this path")
    ap.add_argument("--show", action="store_true", help="play the animation in a window instead of saving it")
    ap.add_argument("--no-checks", action="store_true", help="testing: run the full time with no failure checks or assertions")
    ap.add_argument("--sqp-tol", type=float, default=1e-3, help="outer SQP early-exit tolerance on max relative trajectory step (0: off)")
    args = ap.parse_args()
    out = run_reverse_parking(checks=not args.no_checks, sqp_tol=args.sqp_tol)
    if args.gif or args.show:
        render_gif(args.gif, *out, show=args.show)


if __name__ == "__main__":
    main()
