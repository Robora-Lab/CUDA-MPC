#!/usr/bin/env python3
# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/BabakAkbari/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License with Citation Requirement (see LICENSE). Any public work that uses
# this code must cite: B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive
# Control," arXiv:2608.03051, 2026.

"""
Python example: Curbside Parallel Parking with 3-Obstacle OBCA Collision Avoidance with cuda_mpc.

Problem:     parallel-park into the curbside slot between two parked cars with a tight S-curve,
             keeping clear of both cars and the curb: from the driving lane alongside the front parked
             car, at (6, 3.4, 0), at rest.
Model:       cuda_mpc.models.bicycle: kinematic bicycle about the rear axle (wheelbase 2.5 m).
             state [x, y, theta, v], input [accel, steer]; the solver adds the OBCA duals itself.
Cost:        quadratic tracking of the parking pose at the origin.
Constraints: Box (|v| <= 3 m/s, |accel| <= 3 m/s^2, |steer| <= 0.6 rad) + OBCA: the car's footprint
             keeps its clearance from the rear car, the front car and the curb.
Jacobians:   analytic (exact), from cuda_mpc.models.bicycle.
Plant:       a numpy twin of the same kinematic bicycle, RK4 at the control step.
MPC:         one constant target and identical settings on every step: N = 200, dt = 100 ms (20 s
             horizon), up to 20 SQP x 250 ADMM per solve with full warm start and early exit at
             tol = 1e-3.

Usage:
  python3 python/examples/parallel_parking_py.py
  python3 python/examples/parallel_parking_py.py --show
  python3 python/examples/parallel_parking_py.py --gif media/parallel_parking_py.gif
  python3 python/examples/parallel_parking_py.py --no-checks --show   (testing: no failure checks)
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "examples", "common"))
import cuda_mpc
from timing_utils import median_solve_hz, status_summary, tail_solve_ms

# Vehicle dimensions (rear-axle origin, matching BicycleModel)
L_F = 3.5
L_R = 1.0
W_CAR = 2.0
WHEEL_BASE = 2.5
WHEEL_LEN = 0.6
WHEEL_WIDTH = 0.2

# 3 OBCA obstacles forming a tight curbside parallel-parking slot:
#   Ego car parked at (0, 0, 0) occupies x in [-1.0, 3.5], y in [-1.0, 1.0]
OBS_REAR  = [-7.5, -2.5, -1.2,  1.2]   # Rear parked car
OBS_FRONT = [ 5.0, 10.0, -1.2,  1.2]   # Front parked car
OBS_CURB  = [-11.0, 13.0, -4.0, -1.45] # Sidewalk / curb


def get_vehicle_corners(x, y, theta):
    corners_local = np.array([
        [ L_F,  W_CAR / 2],
        [ L_F, -W_CAR / 2],
        [-L_R, -W_CAR / 2],
        [-L_R,  W_CAR / 2],
    ])
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]])
    return corners_local @ R.T + np.array([x, y])


def get_wheel_poly(x, y, theta, steer=0.0):
    w_corners = np.array([
        [ WHEEL_LEN / 2,  WHEEL_WIDTH / 2],
        [ WHEEL_LEN / 2, -WHEEL_WIDTH / 2],
        [-WHEEL_LEN / 2, -WHEEL_WIDTH / 2],
        [-WHEEL_LEN / 2,  WHEEL_WIDTH / 2],
    ])
    ang = theta + steer
    c, s = np.cos(ang), np.sin(ang)
    R = np.array([[c, -s], [s, c]])
    return w_corners @ R.T + np.array([x, y])


def poly_aabb_clearance(x, y, theta, obs_list):
    """Exact Separating Axis Theorem (SAT) clearance between ego OBB and AABB obstacles."""
    corners = get_vehicle_corners(x, y, theta)
    c, s = np.cos(theta), np.sin(theta)
    axes = [np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([c, s]), np.array([-s, c])]
    min_clr = 1e9
    for xmin_o, xmax_o, ymin_o, ymax_o in obs_list:
        oc = np.array([[xmin_o, ymin_o], [xmax_o, ymin_o], [xmax_o, ymax_o], [xmin_o, ymax_o]])
        max_sep = -1e9
        for ax in axes:
            p1 = corners @ ax
            p2 = oc @ ax
            sep = max(p1.min() - p2.max(), p2.min() - p1.max())
            max_sep = max(max_sep, sep)
        min_clr = min(min_clr, max_sep)
    return min_clr


def run_parallel_parking(steps: int = 90, N: int = 200, dt: float = 0.1, checks: bool = True, sqp_tol: float = 1e-3):
    obs_min = [OBS_REAR[0], OBS_REAR[2], OBS_FRONT[0], OBS_FRONT[2], OBS_CURB[0], OBS_CURB[2]]
    obs_max = [OBS_REAR[1], OBS_REAR[3], OBS_FRONT[1], OBS_FRONT[3], OBS_CURB[1], OBS_CURB[3]]

    model = cuda_mpc.models.bicycle(wheelbase=WHEEL_BASE)  # OBCA duals: added by the solver
    obca = cuda_mpc.OBCA(
        n_obs=3,
        pose=[0, 1, 2],  # (x, y, theta) are the first three states
        obs_min=obs_min,
        obs_max=obs_max,
        ego_g=[L_F, L_R, W_CAR / 2, W_CAR / 2],
        d_min=0.20,
    )
    # state [x, y, theta, v], input [accel, steer]
    box = cuda_mpc.Box(x_min=[-1e7, -1e7, -1e7, -3.0], x_max=[1e7, 1e7, 1e7, 3.0],
                       u_min=[-3.0, -0.6], u_max=[3.0, 0.6])
    solver = cuda_mpc.compile_solver(model, N=N, constraints=[box, obca], verbose=True)
    solver.set_options(
        sqp_iterations=20,
        admm_iterations=250,
        dt=dt,
        exit_tol=1e-3,
        rel_tol=1e-3,
        sqp_tol=sqp_tol,
        rho=200.0,
    )

    # state [x, y, theta, v], input [accel, steer]
    solver.set_cost(Q=[5.0, 20.0, 60.0, 0.0], R=[1.0, 5.0], Q_terminal=[20.0, 60.0, 120.0, 0.5])
    solver.set_reference([0.0, 0.0, 0.0, 0.0])

    # Start in driving lane alongside the front parked car
    x = np.array([6.0, 3.4, 0.0, 0.0], dtype=np.float64)
    u = np.array([0.0, 0.0], dtype=np.float64)
    obs_list = [OBS_REAR, OBS_FRONT, OBS_CURB]

    times = np.arange(steps, dtype=np.float64) * dt
    states = np.zeros((steps, 4), dtype=np.float64)
    controls = np.zeros((steps, 2), dtype=np.float64)
    freqs = np.zeros(steps, dtype=np.float64)
    horizons = np.zeros((steps, N + 1, 3), dtype=np.float32)  # (x, y, theta)

    min_clr = 1e9
    statuses = []
    for k in range(steps):
        states[k] = x
        u_opt, st = solver.solve(x, u)
        statuses.append(st["status"])
        u = u_opt.astype(np.float64)
        controls[k] = u
        freqs[k] = st["freq_hz"]

        pred = solver.predicted_trajectory()
        horizons[k] = pred[:, :3]

        min_clr = min(min_clr, poly_aabb_clearance(x[0], x[1], x[2], obs_list))

        def f(s):
            return np.array([s[3] * np.cos(s[2]), s[3] * np.sin(s[2]), s[3] * np.tan(u[1]) / WHEEL_BASE, u[0]])

        k1 = f(x)
        k2 = f(x + 0.5 * dt * k1)
        k3 = f(x + 0.5 * dt * k2)
        k4 = f(x + dt * k3)
        x = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    med_freq = median_solve_hz(freq_hz=freqs)
    p99_ms, max_ms = tail_solve_ms(freq_hz=freqs)
    print(
        f"[py parallel parking] steps={steps} | med_freq={med_freq:.1f} Hz | "
        f"p99={p99_ms:.3f} ms max={max_ms:.3f} ms | {status_summary(statuses)} | "
        f"x_end=[{x[0]:.3f}, {x[1]:.3f}, {x[2]:.3f}, {x[3]:.3f}] | min_clr={min_clr:+.3f} m"
    )

    if checks:
        assert np.hypot(x[0], x[1]) < 0.20, f"Car failed to park cleanly: {x}"
        assert abs(x[2]) < 0.05, f"Car heading not aligned: {x[2]}"
        assert min_clr > 0.0, f"Collision with parked car or curb! min_clr={min_clr}"
    return times, states, controls, freqs, horizons, N


# ---------------- animation ----------------
def render_gif(gif_path, times, states, controls, freqs, horizons, N, show=False):
    """write the animation to gif_path, or with show=True play it in a window (nothing saved)."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    import matplotlib.gridspec as gridspec
    from gif_utils import save_clean_gif

    num_frames = len(times)
    x_act, y_act, th_act, v_act = states.T
    steer_act = controls[:, 1]
    t_max = times[-1]

    errs = np.sqrt(x_act**2 + y_act**2 + th_act**2 + v_act**2)
    rmse = float(np.sqrt(np.mean(errs**2)))
    med_hz = median_solve_hz(freq_hz=freqs)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig = plt.figure(figsize=(14, 9), dpi=100)
    gs = gridspec.GridSpec(5, 2, width_ratios=[1.25, 1.0], wspace=0.25, hspace=0.45)

    # Left: top-down parallel parking street view (matching car_parking color palette)
    ax = fig.add_subplot(gs[:, 0])
    ax.set_aspect("equal")
    ax.set_facecolor("#ffffff")
    ax.grid(True, linestyle="--", linewidth=1.2, alpha=0.5, color="#adb5bd")
    ax.set_title("CUDA MPC (Python): Parallel Parking", fontsize=14, fontweight="bold", pad=10)
    ax.set_xlabel("X Position [m]", fontsize=12)
    ax.set_ylabel("Y Position [m]", fontsize=12)
    ax.set_xlim(-9.0, 11.5)
    ax.set_ylim(-4.0, 7.2)

    # Road lane divider (dashed yellow/gray center line)
    ax.axhline(1.4, color="#adb5bd", linestyle=":", linewidth=1.5, alpha=0.8, zorder=1)

    # Static obstacles: Rear & Front parked cars (#3a86ff) + Sidewalk curb (#6c757d)
    for idx, obs in enumerate([OBS_REAR, OBS_FRONT]):
        ax.add_patch(patches.Rectangle(
            (obs[0], obs[2]), obs[1] - obs[0], obs[3] - obs[2],
            facecolor="#3a86ff", edgecolor="#293241", linewidth=2, alpha=1.0,
            label="Parked Cars" if idx == 0 else None, zorder=2,
        ))
    ax.add_patch(patches.Rectangle(
        (OBS_CURB[0], OBS_CURB[2]), OBS_CURB[1] - OBS_CURB[0], OBS_CURB[3] - OBS_CURB[2],
        facecolor="#ced4da", edgecolor="#293241", linewidth=2, hatch="///", alpha=0.95,
        label="Sidewalk Curb", zorder=2,
    ))
    # Start and target poses: vehicle footprint, rear axle point and heading arrow; target (0, 0, 0)
    for (px, py, pth), col, lbl in (((x_act[0], y_act[0], th_act[0]), "#8E44AD", "Start Pose"),
                                    ((0.0, 0.0, 0.0), "#33b149", "Target Pose")):
        ax.add_patch(patches.Polygon(
            get_vehicle_corners(px, py, pth), closed=True,
            facecolor="none", edgecolor=col, linewidth=1.8, linestyle="--", zorder=3, label=lbl,
        ))
        ax.plot(px, py, marker="o", color=col, markersize=7, zorder=3.5)
        ax.add_patch(patches.FancyArrowPatch(
            (px, py), (px + 1.8 * np.cos(pth), py + 1.8 * np.sin(pth)),
            color=col, arrowstyle="-|>", mutation_scale=18, lw=2.5, zorder=3.5,
        ))

    # Dynamic ego car + wheels + heading + horizon + history
    car_poly = patches.Polygon(np.zeros((4, 2)), closed=True, facecolor="#ee6c4d", edgecolor="black", lw=2, zorder=4)
    ax.add_patch(car_poly)
    wheel_patches = [
        patches.Polygon(np.zeros((4, 2)), closed=True, facecolor="black", edgecolor="black", alpha=0.9, zorder=4)
        for _ in range(4)
    ]
    for wp in wheel_patches:
        ax.add_patch(wp)

    horizon_line, = ax.plot([], [], color="#454653", linestyle="--", linewidth=2.0, alpha=0.85, zorder=3, label="Predicted Path")
    fl_pred_line, = ax.plot([], [], color="#f77f00", linestyle="--", linewidth=1.3, alpha=0.85, zorder=3, label="Predicted Front-Left Wheel")
    fr_pred_line, = ax.plot([], [], color="#00a6b4", linestyle="--", linewidth=1.3, alpha=0.85, zorder=3, label="Predicted Front-Right Wheel")
    history_line, = ax.plot([], [], color="#1d3557", linewidth=2.0, zorder=2, label="History")

    heading_arrow = patches.FancyArrowPatch((0, 0), (0, 0), color="#28396c", arrowstyle="-|>", mutation_scale=20, lw=2, zorder=5)
    ax.add_patch(heading_arrow)

    hud = ax.text(
        0.03, 0.96, "", transform=ax.transAxes, fontsize=11, fontweight="bold",
        verticalalignment="top", zorder=100,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#293241", alpha=0.95),
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=9.5, frameon=True,
              facecolor="#ffffff", edgecolor="black", framealpha=1.0).set_zorder(99)

    # Right: 5 stacked telemetry plots (x, y, v, steer, freq)
    ax_x = fig.add_subplot(gs[0, 1])
    ax_y = fig.add_subplot(gs[1, 1], sharex=ax_x)
    ax_v = fig.add_subplot(gs[2, 1], sharex=ax_x)
    ax_s = fig.add_subplot(gs[3, 1], sharex=ax_x)
    ax_f = fig.add_subplot(gs[4, 1], sharex=ax_x)

    ax_x.set_title(f"States, Controls & Solver Frequency (N = {N})", fontsize=13, fontweight="bold")
    ax_x.plot(times, x_act, lw=1.4, color="gray", alpha=0.3)
    ax_y.plot(times, y_act, lw=1.4, color="gray", alpha=0.3)
    ax_v.plot(times, v_act, lw=1.4, color="gray", alpha=0.3)
    ax_s.step(times, steer_act, where="post", lw=1.4, color="gray", alpha=0.3)
    ax_f.plot(times, freqs, lw=1.4, color="gray", alpha=0.3)

    ax_x.axhline(0.0, color="black", linestyle="--", alpha=0.45)
    ax_y.axhline(0.0, color="black", linestyle="--", alpha=0.45)
    ax_v.axhline(0.0, color="black", linestyle="--", alpha=0.45)
    ax_v.axhline( 3.0, color="red", linestyle="--", alpha=0.5, label="Limit")
    ax_v.axhline(-3.0, color="red", linestyle="--", alpha=0.5)
    ax_v.legend(loc="upper right", fontsize=9)
    ax_s.axhline( 0.6, color="red", linestyle="--", alpha=0.5, label="Limit")
    ax_s.axhline(-0.6, color="red", linestyle="--", alpha=0.5)
    ax_s.legend(loc="upper right", fontsize=9)

    def pad_lim(a, d, p=0.12):
        lo, hi = float(np.min(d)), float(np.max(d))
        r = max(hi - lo, 0.5)
        a.set_ylim(lo - p * r, hi + p * r)

    pad_lim(ax_x, x_act)
    pad_lim(ax_y, y_act)
    ax_v.set_ylim(-3.6, 3.6)
    ax_s.set_ylim(-0.75, 0.75)
    pad_lim(ax_f, freqs[1:] if len(freqs) > 1 else freqs, 0.2)

    for a, lbl in [(ax_x, "x [m]"), (ax_y, "y [m]"), (ax_v, "v [m/s]"), (ax_s, "steer [rad]"), (ax_f, "Freq [Hz]")]:
        a.set_ylabel(lbl, fontsize=11)
        a.set_xlim(0, t_max)
        a.grid(True, linestyle="-", linewidth=1.0, alpha=0.3, color="#adb5bd")
    ax_f.set_xlabel("Time [s]", fontsize=11)

    lx, = ax_x.plot([], [], lw=2.3, color="#1f77b4"); px, = ax_x.plot([], [], "o", color="#1f77b4", ms=5)
    ly, = ax_y.plot([], [], lw=2.3, color="#d81b60"); py, = ax_y.plot([], [], "o", color="#d81b60", ms=5)
    lv, = ax_v.plot([], [], lw=2.3, color="#9467bd"); pv, = ax_v.plot([], [], "o", color="#9467bd", ms=5)
    ls, = ax_s.plot([], [], drawstyle="steps-post", lw=2.0, color="#2ca02c"); ps, = ax_s.plot([], [], "o", color="#2ca02c", ms=5)
    lf, = ax_f.plot([], [], lw=2.0, color="#8c564b"); pf, = ax_f.plot([], [], "o", color="#8c564b", ms=5)

    wheel_offsets = [(WHEEL_BASE, W_CAR / 2), (WHEEL_BASE, -W_CAR / 2), (0, W_CAR / 2), (0, -W_CAR / 2)]

    def draw_frame(i):
        t = times[i]
        xc, yc, thc, vc = x_act[i], y_act[i], th_act[i], v_act[i]
        sc, fc = steer_act[i], freqs[i]

        car_poly.set_xy(get_vehicle_corners(xc, yc, thc))
        heading_arrow.set_positions((xc, yc), (xc + L_F * np.cos(thc), yc + L_F * np.sin(thc)))

        R = np.array([[np.cos(thc), -np.sin(thc)], [np.sin(thc), np.cos(thc)]])
        for idx, (ox, oy) in enumerate(wheel_offsets):
            wp = np.array([xc, yc]) + R @ np.array([ox, oy])
            wheel_patches[idx].set_xy(get_wheel_poly(wp[0], wp[1], thc, sc if idx < 2 else 0.0))

        # Predicted horizon (rear axle + front-left/front-right corner tracks)
        hx = horizons[i, :, 0]
        hy = horizons[i, :, 1]
        hth = horizons[i, :, 2]
        c_h, s_h = np.cos(hth), np.sin(hth)
        fl_x = hx + WHEEL_BASE * c_h - (W_CAR / 2) * s_h
        fl_y = hy + WHEEL_BASE * s_h + (W_CAR / 2) * c_h
        fr_x = hx + WHEEL_BASE * c_h + (W_CAR / 2) * s_h
        fr_y = hy + WHEEL_BASE * s_h - (W_CAR / 2) * c_h
        horizon_line.set_data(hx, hy)
        fl_pred_line.set_data(fl_x, fl_y)
        fr_pred_line.set_data(fr_x, fr_y)
        history_line.set_data(x_act[:i + 1], y_act[:i + 1])

        hud.set_text(f"Time: {t:.2f} s\nSolver: {fc:.0f} Hz (med {med_hz:.0f} Hz)\nRMSE: {rmse:.3f}")

        tt = times[:i + 1]
        lx.set_data(tt, x_act[:i + 1]); px.set_data([t], [xc])
        ly.set_data(tt, y_act[:i + 1]); py.set_data([t], [yc])
        lv.set_data(tt, v_act[:i + 1]); pv.set_data([t], [vc])
        ls.set_data(tt, steer_act[:i + 1]); ps.set_data([t], [sc])
        lf.set_data(tt, freqs[:i + 1]); pf.set_data([t], [fc])

    frame_ids = list(range(num_frames))
    if show:
        from matplotlib.animation import FuncAnimation
        anim = FuncAnimation(fig, draw_frame, frames=frame_ids, interval=1000.0 / 12, repeat=True)  # noqa: F841
        plt.show()
        return
    os.makedirs(os.path.dirname(os.path.abspath(gif_path)), exist_ok=True)
    save_clean_gif(fig, draw_frame, frame_ids, gif_path, fps=12)
    plt.close(fig)
    print(f"Saved parallel parking animation to {gif_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--gif", default=None, help="write an animation to this path")
    ap.add_argument("--show", action="store_true", help="play the animation in a window instead of saving it")
    ap.add_argument("--no-checks", action="store_true", help="testing: run the full time with no failure checks or assertions")
    ap.add_argument("--sqp-tol", type=float, default=1e-3, help="outer SQP early-exit tolerance on max relative trajectory step (0: off)")
    args = ap.parse_args()
    out = run_parallel_parking(checks=not args.no_checks, sqp_tol=args.sqp_tol)
    if args.gif or args.show:
        render_gif(args.gif, *out, show=args.show)


if __name__ == "__main__":
    main()
