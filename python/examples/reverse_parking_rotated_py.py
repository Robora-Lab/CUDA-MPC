#!/usr/bin/env python3
# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/Robora-Lab/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
# B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
# arXiv:2608.03051, 2026.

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

Usage:
  python3 python/examples/reverse_parking_rotated_py.py
  python3 python/examples/reverse_parking_rotated_py.py --show
  python3 python/examples/reverse_parking_rotated_py.py --gif media/reverse_parking_rotated_py.gif
  python3 python/examples/reverse_parking_rotated_py.py --no-checks --show   (testing: no failure checks)
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "examples", "common"))
import cuda_mpc
from timing_utils import median_solve_hz, status_summary, tail_solve_ms

# Vehicle (rear-axle origin, matching the bicycle model): front/rear overhang and width
L_F, L_R, W_CAR = 3.5, 1.0, 2.0
WHEEL_BASE = 2.5
WHEEL_LEN, WHEEL_WIDTH = 0.6, 0.2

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


def wheel_corners(x, y, angle):
    hl, hw = WHEEL_LEN / 2, WHEEL_WIDTH / 2
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]]) @ np.array([[c, s], [-s, c]]) + np.array([x, y])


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


# ---------------- animation ----------------
def render_gif(gif_path, times, states, controls, stats, horizons, N, show=False):
    """write the animation to gif_path, or with show=True play it in a window (nothing saved)."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    import matplotlib.gridspec as gridspec
    from gif_utils import save_clean_gif

    x_act, y_act, th_act, v_act = states.T
    steer_act = controls[:, 1]
    freqs = np.array([st["freq_hz"] for st in stats])
    med_hz = median_solve_hz(freq_hz=freqs)
    errs = np.sqrt((x_act - TARGET[0]) ** 2 + (y_act - TARGET[1]) ** 2 + (th_act - TARGET[2]) ** 2 + v_act**2)
    rmse, max_err = float(np.sqrt(np.mean(errs**2))), float(np.max(errs))

    plt.style.use("seaborn-v0_8-whitegrid")
    fig = plt.figure(figsize=(14, 9), dpi=100)
    gs = gridspec.GridSpec(5, 2, width_ratios=[1.2, 1.0], wspace=0.25, hspace=0.4)

    # Left: top-down view of the bay
    ax = fig.add_subplot(gs[:, 0])
    ax.set_aspect("equal")
    ax.set_facecolor("#ffffff")
    ax.grid(True, linestyle="--", lw=1.5, alpha=0.5, color="#adb5bd")
    ax.set_title("CUDA MPC (Python): Reverse Parking, Rotated Obstacles", fontsize=14, fontweight="bold", color="#111111", pad=10)
    ax.set_xlabel("X Position [m]", fontsize=12)
    ax.set_ylabel("Y Position [m]", fontsize=12)
    ax.tick_params(axis="both", which="major", labelsize=10)
    ax.set_xlim(-10, 10)
    ax.set_ylim(-8, 8)

    for m in range(len(BAY_CARS)):
        ax.add_patch(patches.Polygon(obstacle_corners(m), closed=True, facecolor="#3a86ff", edgecolor="#293241", lw=2,
                                     zorder=2, label="Obstacles" if m == 0 else None))
    # Start and target poses: vehicle footprint, rear axle point and heading arrow
    for (px, py, pth), col, lbl in (((x_act[0], y_act[0], th_act[0]), "#8E44AD", "Start Pose"), (TARGET, "#33b149", "Target Pose")):
        ax.add_patch(patches.Polygon(vehicle_corners(px, py, pth), closed=True, facecolor="none", edgecolor=col, lw=1.8,
                                     linestyle="--", zorder=3, label=lbl))
        ax.plot(px, py, marker="o", color=col, markersize=7, linestyle="None", zorder=3.5)
        ax.add_patch(patches.FancyArrowPatch((px, py), (px + 1.8 * np.cos(pth), py + 1.8 * np.sin(pth)),
                                             color=col, arrowstyle="-|>", mutation_scale=18, lw=2.5, zorder=3.5))

    # Car, wheels, heading, predicted paths and history
    car_poly = ax.add_patch(patches.Polygon(np.zeros((4, 2)), closed=True, facecolor="#ee6c4d", edgecolor="black", lw=2, zorder=4))
    wheel_patches = [ax.add_patch(patches.Polygon(np.zeros((4, 2)), closed=True, facecolor="black", edgecolor="black",
                                                  alpha=0.9, zorder=5)) for _ in range(4)]
    horizon_line, = ax.plot([], [], color="#454653", linestyle="--", lw=2.0, alpha=0.8, zorder=3, label="Predicted Path")
    fl_pred_line, = ax.plot([], [], color="#f77f00", linestyle="--", lw=1.5, alpha=0.9, zorder=3, label="Predicted Front-Left Wheel")
    fr_pred_line, = ax.plot([], [], color="#00a6b4", linestyle="--", lw=1.5, alpha=0.9, zorder=3, label="Predicted Front-Right Wheel")
    history_line, = ax.plot([], [], color="#1d3557", lw=2.0, zorder=1, label="History")
    heading_arrow = ax.add_patch(patches.FancyArrowPatch((0, 0), (0, 0), color="#28396c", arrowstyle="-|>", mutation_scale=20,
                                                         lw=2, zorder=6))
    hud = ax.text(0.04, 0.96, "", transform=ax.transAxes, fontsize=10.5, fontweight="bold", family="monospace",
                  verticalalignment="top", zorder=100,
                  bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#888888", alpha=0.94))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3, fontsize=9.5, frameon=True,
              facecolor="#ffffff", edgecolor="black", framealpha=1.0)

    # Right: 5 stacked telemetry plots: the whole run in gray, the part up to the current frame in color
    panels = []
    for row, (data, label, color, step) in enumerate([(x_act, r"$x$ [m]", "#1f77b4", False), (y_act, r"$y$ [m]", "#d81b60", False),
                                                      (v_act, "Vel [m/s]", "#9467bd", True), (steer_act, "Steer [rad]", "#2ca02c", True),
                                                      (freqs, "Freq [Hz]", "#8c564b", False)]):
        a = fig.add_subplot(gs[row, 1], sharex=panels[0][0] if panels else None)
        style = "steps-post" if step else "default"
        a.plot(times, data, drawstyle=style, lw=1.4, color="gray", alpha=0.3)
        a.set_ylabel(label, fontsize=11.5)
        a.set_xlim(0.0, times[-1])
        a.grid(True, linestyle="-", lw=1.2, alpha=0.3, color="#adb5bd")
        a.tick_params(axis="both", which="major", labelsize=10)
        line, = a.plot([], [], drawstyle=style, lw=2.3 if row < 3 else 2.0, color=color)
        point, = a.plot([], [], "o", color=color, markersize=5.5)
        panels.append((a, data, line, point))
    ax_x, ax_y, ax_v, ax_s, ax_f = (p[0] for p in panels)
    ax_x.set_title(f"States, Controls & Solver Frequency (N = {N})", fontsize=13.5, fontweight="bold", color="#111111")
    ax_f.set_xlabel("Time [s]", fontsize=11.5)
    ax_x.axhline(TARGET[0], color="black", linestyle="--", alpha=0.5, label="Target x")
    ax_y.axhline(TARGET[1], color="black", linestyle="--", alpha=0.5, label="Target y")
    ax_v.axhline(0.0, color="black", linestyle="--", alpha=0.5)
    ax_s.axhline(0.6, color="red", linestyle="--", alpha=0.5, label="Constraint")
    ax_s.axhline(-0.6, color="red", linestyle="--", alpha=0.5)
    ax_f.axhline(med_hz, color="#8c564b", linestyle="--", alpha=0.65, lw=1.2, label=f"Median: {med_hz:,.0f} Hz")
    for a, loc in ((ax_x, "upper right"), (ax_y, "upper right"), (ax_s, "upper right"), (ax_f, "lower right")):
        a.legend(loc=loc, fontsize=9.5)

    def pad_lim(a, d, pad=0.12):  # the first value is left out: the first solve is much slower
        lo, hi = float(np.min(d[1:])), float(np.max(d[1:]))
        a.set_ylim(lo - pad * (hi - lo), hi + pad * (hi - lo))

    pad_lim(ax_x, x_act)
    pad_lim(ax_y, y_act)
    pad_lim(ax_v, v_act)
    ax_s.set_ylim(-0.744, 0.744)
    pad_lim(ax_f, freqs, pad=0.2)

    wheel_offsets = [(WHEEL_BASE, W_CAR / 2), (WHEEL_BASE, -W_CAR / 2), (0.0, W_CAR / 2), (0.0, -W_CAR / 2)]

    def draw_frame(i):
        xc, yc, thc = x_act[i], y_act[i], th_act[i]
        car_poly.set_xy(vehicle_corners(xc, yc, thc))
        heading_arrow.set_positions((xc, yc), (xc + L_F * np.cos(thc), yc + L_F * np.sin(thc)))
        c, s = np.cos(thc), np.sin(thc)
        for w, (ox, oy) in enumerate(wheel_offsets):
            wheel_patches[w].set_xy(wheel_corners(xc + c * ox - s * oy, yc + s * ox + c * oy, thc + (steer_act[i] if w < 2 else 0.0)))

        # Predicted horizon: rear axle and front wheels
        hx, hy, hth = horizons[i, :, 0], horizons[i, :, 1], horizons[i, :, 2]
        ch, sh = np.cos(hth), np.sin(hth)
        horizon_line.set_data(hx, hy)
        fl_pred_line.set_data(hx + WHEEL_BASE * ch - (W_CAR / 2) * sh, hy + WHEEL_BASE * sh + (W_CAR / 2) * ch)
        fr_pred_line.set_data(hx + WHEEL_BASE * ch + (W_CAR / 2) * sh, hy + WHEEL_BASE * sh - (W_CAR / 2) * ch)
        history_line.set_data(x_act[:i + 1], y_act[:i + 1])
        hud.set_text(f"Time  : {times[i]:5.2f} s\nFreq  : {freqs[i]:5.1f} Hz\nRMSE  : {rmse:.3f}\nMaxErr: {max_err:.3f}")
        for _, data, line, point in panels:
            line.set_data(times[:i + 1], data[:i + 1])
            point.set_data([times[i]], [data[i]])

    frame_ids = list(range(len(times)))
    if show:
        from matplotlib.animation import FuncAnimation
        anim = FuncAnimation(fig, draw_frame, frames=frame_ids, interval=1000.0 / 15, repeat=True)  # noqa: F841
        plt.show()
        return
    save_clean_gif(fig, draw_frame, frame_ids, gif_path, fps=15)
    plt.close(fig)
    print(f"Saved reverse parking animation to {gif_path}")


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
