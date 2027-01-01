#!/usr/bin/env python3
# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/Robora-Lab/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
# B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
# arXiv:2608.03051, 2026.

"""
Python example: Parking in a U-Shaped Bay from Behind, One vs. Four Branches, with cuda_mpc.

Problem:     park nose-out in a bay with walls on three sides, starting at rest behind its closed end. The way
             in leads around the bay, but the target pulls the car straight at the back wall: one solve gets
             stuck there. With num_branches = 4 the solver works from four starting plans at once, three of
             which lead around the bay, and applies the best result.
Model:       cuda_mpc.models.bicycle: kinematic bicycle about the rear axle (wheelbase 2.5 m).
             state [x, y, theta, v], input [accel, steer]; the solver adds the OBCA duals itself.
Cost:        quadratic tracking of the parking pose at the origin.
Constraints: Box (|v| <= 4 m/s, |accel| <= 3.5 m/s^2, |steer| <= 0.6 rad) + OBCA: the car's footprint keeps
             0.2 m from the three walls.
Jacobians:   analytic (exact), from cuda_mpc.models.bicycle.
Plant:       a numpy twin of the same kinematic bicycle, RK4 at the control step.
MPC:         one constant target and identical settings on every step and for both runs: N = 56, dt = 250 ms
             (14 s horizon), up to 20 SQP x 350 ADMM per solve with full warm start and early exit at tol = 1e-3.
Branches:    1 starts like a single solve; 2-4 start their first solve from smooth curves past the bay, above
             it, below it and in a wider arc. They are only starting plans: no reference, no cost.

Usage:
  python3 python/examples/u_parking_homotopy_py.py
  python3 python/examples/u_parking_homotopy_py.py --show
  python3 python/examples/u_parking_homotopy_py.py --gif media/u_parking_homotopy_py.gif
  python3 python/examples/u_parking_homotopy_py.py --no-checks --show   (testing: no failure checks)
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "examples", "common"))
import cuda_mpc
from timing_utils import median_solve_hz, status_summary, tail_solve_ms

# Vehicle dimensions (rear-axle origin, matching the bicycle model)
L_F = 3.5
L_R = 1.0
W_CAR = 2.0
WHEEL_BASE = 2.5
WHEEL_LEN = 0.6
WHEEL_WIDTH = 0.2

# The bay's three walls [x_min, x_max, y_min, y_max]; it is open on the right
WALLS = [
    [-3.2, -1.4, -3.0,  3.0],
    [-1.4,  3.8,  1.6,  3.0],
    [-1.4,  3.8, -3.0, -1.6],
]
X_START = [-7.6, 0.45, 0.0, 0.0]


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


def wall_clearance(x, y, theta):
    """Separating Axis Theorem (SAT) clearance between the car and the nearest wall."""
    corners = get_vehicle_corners(x, y, theta)
    c, s = np.cos(theta), np.sin(theta)
    axes = [np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([c, s]), np.array([-s, c])]
    min_clr = 1e9
    for x0, x1, y0, y1 in WALLS:
        wall = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        gaps = [max((corners @ a).min() - (wall @ a).max(), (wall @ a).min() - (corners @ a).max()) for a in axes]
        min_clr = min(min_clr, max(gaps))
    return min_clr


def curve_around(side, height, reach, N, dt, arrival=8.0):
    """A starting plan: a Bezier curve from the start past the bay (side +1: above, -1: below) to the target, which
    it reaches after `arrival` seconds. A plan stretched over the whole horizon would dawdle on the way."""
    points = np.array([X_START[:2], [-4.0, side * height], [reach, side * height], [0.0, 0.0]])
    t = np.minimum(np.arange(N + 1) * dt / arrival, 1.0)[:, None]
    xy = (1 - t)**3 * points[0] + 3 * (1 - t)**2 * t * points[1] + 3 * (1 - t) * t**2 * points[2] + t**3 * points[3]
    return np.column_stack([xy, np.zeros(N + 1), np.gradient(xy[:, 0], dt)])


def run_parking(num_branches, steps=66, N=56, dt=0.25, sqp_tol=1e-3):
    """Simulate the car under MPC with one or four branches; returns the log of the run."""
    model = cuda_mpc.models.bicycle(wheelbase=WHEEL_BASE)  # OBCA duals: added by the solver
    # state [x, y, theta, v], input [accel, steer]
    box = cuda_mpc.Box(x_min=[-12.0, -9.0, -1e7, -4.0], x_max=[14.0, 9.0, 1e7, 4.0],
                       u_min=[-3.5, -0.6], u_max=[3.5, 0.6])
    obca = cuda_mpc.OBCA(
        n_obs=3,
        pose=[0, 1, 2],  # (x, y, theta) are the first three states
        obs_min=[v for w in WALLS for v in (w[0], w[2])],
        obs_max=[v for w in WALLS for v in (w[1], w[3])],
        ego_g=[L_F, L_R, W_CAR / 2, W_CAR / 2],
        d_min=0.2,
    )
    solver = cuda_mpc.compile_solver(model, N=N, constraints=[box, obca], num_branches=num_branches)
    solver.set_options(
        sqp_iterations=20,
        admm_iterations=350,
        dt=dt,
        exit_tol=1e-3,
        rel_tol=1e-3,
        sqp_tol=sqp_tol,
        rho=400.0,
    )
    solver.set_cost(Q=[0.3, 0.8, 1.0, 0.02], R=[0.1, 1.5], Q_terminal=[800.0, 800.0, 400.0, 5.0])
    solver.set_reference([0.0, 0.0, 0.0, 0.0])
    if num_branches > 1:
        solver.set_branch_seed_trajectory(1, curve_around(+1.0, 8.0, 14.0, N, dt))
        solver.set_branch_seed_trajectory(2, curve_around(-1.0, 8.0, 14.0, N, dt))
        solver.set_branch_seed_trajectory(3, curve_around(+1.0, 10.0, 18.0, N, dt))

    x = np.array(X_START, dtype=np.float64)
    u = np.zeros(2)
    log = dict(
        states=np.zeros((steps, 4)),
        controls=np.zeros((steps, 2)),
        freqs=np.zeros(steps),
        plans=np.zeros((steps, num_branches, N + 1, 2)),  # (x, y) of every branch
        best=np.zeros(steps, dtype=int),
    )
    statuses = []
    min_clr = 1e9
    for k in range(steps):
        u_opt, st = solver.solve(x, u)
        u = u_opt.astype(np.float64)
        log["states"][k], log["controls"][k], log["freqs"][k] = x, u, st["freq_hz"]
        log["plans"][k] = solver.all_branch_trajectories()[:, :, :2]
        log["best"][k] = st["best_branch"]
        statuses.append(st["status"])
        min_clr = min(min_clr, wall_clearance(*x[:3]))

        def f(s):
            return np.array([s[3] * np.cos(s[2]), s[3] * np.sin(s[2]), s[3] * np.tan(u[1]) / WHEEL_BASE, u[0]])

        k1 = f(x)
        k2 = f(x + 0.5 * dt * k1)
        k3 = f(x + 0.5 * dt * k2)
        k4 = f(x + dt * k3)
        x = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    p99_ms, max_ms = tail_solve_ms(freq_hz=log["freqs"])
    print(
        f"[py U-bay parking] branches={num_branches} | steps={steps} | med_freq={median_solve_hz(freq_hz=log['freqs']):.1f} Hz | "
        f"p99={p99_ms:.3f} ms max={max_ms:.3f} ms | {status_summary(statuses)} | "
        f"x_end=[{x[0]:.3f}, {x[1]:.3f}, {x[2]:.3f}, {x[3]:.3f}] | min_clr={min_clr:+.3f} m"
    )
    log["x_end"], log["min_clr"] = x, min_clr
    return log


def run_u_parking(steps: int = 66, N: int = 56, dt: float = 0.25, checks: bool = True, sqp_tol: float = 1e-3):
    one = run_parking(1, steps, N, dt, sqp_tol)
    four = run_parking(4, steps, N, dt, sqp_tol)
    if checks:
        x = four["x_end"]
        assert np.hypot(x[0], x[1]) < 0.15, f"Car failed to park: {x}"
        assert abs(x[2]) < 0.05, f"Car heading not aligned: {x[2]}"
        assert min(one["min_clr"], four["min_clr"]) > 0.0, "Collision with a wall!"
        assert np.hypot(*one["x_end"][:2]) > 3.0, "One branch was expected to get stuck behind the bay"
    return np.arange(steps) * dt, one, four, N


# ---------------- animation ----------------
def render_gif(gif_path, times, one, four, N, show=False):
    """write the animation to gif_path, or with show=True play it in a window (nothing saved)."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    import matplotlib.gridspec as gridspec
    from gif_utils import save_clean_gif

    plt.style.use("seaborn-v0_8-whitegrid")
    fig = plt.figure(figsize=(14, 9), dpi=100)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.25, 1.0], wspace=0.18, left=0.05, right=0.98, top=0.915, bottom=0.135)
    gs_scene = gs[0].subgridspec(2, 1, hspace=0.22)
    gs_plots = gs[1].subgridspec(5, 1, hspace=0.35)

    plan_colors = ["#454653", "#8E44AD", "#00a6b4", "#f77f00"]
    dashed = dict(linestyle="--", linewidth=2.0)  # one style for every predicted path

    def make_scene(cell, title, log):
        ax = fig.add_subplot(cell)
        ax.set_aspect("equal")
        ax.set_facecolor("#ffffff")
        ax.grid(True, linestyle="--", linewidth=1.2, alpha=0.5, color="#adb5bd")
        ax.set_title(title, fontsize=13, fontweight="bold", pad=8)
        ax.set_ylabel("Y Position [m]", fontsize=12)
        ax.set_xlim(-10.0, 14.0)
        ax.set_ylim(-6.5, 6.5)
        for j, (x0, x1, y0, y1) in enumerate(WALLS):
            ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="#3a86ff", edgecolor="#293241",
                                           linewidth=2, zorder=2, label="Walls" if j == 0 else None))
        for (px, py, pth), col, lbl in ((X_START[:3], "#8E44AD", "Start Pose"), ((0.0, 0.0, 0.0), "#33b149", "Target Pose")):
            ax.add_patch(patches.Polygon(get_vehicle_corners(px, py, pth), closed=True, facecolor="none",
                                         edgecolor=col, linewidth=2.0, linestyle="--", zorder=3, label=lbl))
        K = log["plans"].shape[1]
        plans = [ax.plot([], [], color=plan_colors[b], zorder=3.2, label=f"Plan of Branch {b + 1}", **dashed)[0] for b in range(K)]
        history, = ax.plot([], [], color="#1d3557", linewidth=2.0, zorder=3, label="History")
        car = ax.add_patch(patches.Polygon(np.zeros((4, 2)), closed=True, facecolor="#ee6c4d", edgecolor="black", lw=2, zorder=4))
        wheels = [ax.add_patch(patches.Polygon(np.zeros((4, 2)), closed=True, facecolor="black", zorder=4.5)) for _ in range(4)]
        heading = ax.add_patch(patches.FancyArrowPatch((0, 0), (1, 0), color="#28396c", arrowstyle="-|>", mutation_scale=18, lw=2, zorder=5))
        hud = ax.text(0.985, 0.95, "", transform=ax.transAxes, fontsize=11, fontweight="bold", va="top", ha="right", zorder=100,
                      bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#293241", alpha=0.95))
        med_hz = median_solve_hz(freq_hz=log["freqs"])
        offsets = [(WHEEL_BASE, W_CAR / 2), (WHEEL_BASE, -W_CAR / 2), (0.0, W_CAR / 2), (0.0, -W_CAR / 2)]

        def draw(t):
            i = int(t)  # the last control step; the car is drawn between two steps
            x, y, th, _ = log["states"][i] + (t - i) * (log["states"][min(i + 1, len(times) - 1)] - log["states"][i])
            c, s = np.cos(th), np.sin(th)
            car.set_xy(get_vehicle_corners(x, y, th))
            heading.set_positions((x, y), (x + L_F * c, y + L_F * s))
            for j, (ox, oy) in enumerate(offsets):
                steer = log["controls"][i, 1] if j < 2 else 0.0
                wheels[j].set_xy(get_wheel_poly(x + c * ox - s * oy, y + s * ox + c * oy, th, steer))
            for b, line in enumerate(plans):
                line.set_data(log["plans"][i, b, :, 0], log["plans"][i, b, :, 1])
                line.set_alpha(1.0 if b == log["best"][i] else 0.4)
                line.set_zorder(3.3 if b == log["best"][i] else 3.2)
            history.set_data(np.append(log["states"][:i + 1, 0], x), np.append(log["states"][:i + 1, 1], y))
            hud.set_text(f"Time: {times[i]:.2f} s\nSolver: {med_hz:.0f} Hz (med)\nTo target: {np.hypot(x, y):.2f} m")

        return ax, draw

    fig.text(0.312, 0.965, "CUDA MPC (Python): Parking in a U-Shaped Bay", fontsize=14, fontweight="bold", ha="center")
    _, draw_one = make_scene(gs_scene[0], "One Branch", one)
    ax_four, draw_four = make_scene(gs_scene[1], "Four Branches in Parallel", four)
    ax_four.set_xlabel("X Position [m]", fontsize=12)
    ax_four.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, fontsize=9.5, frameon=True,
                   facecolor="#ffffff", edgecolor="black", framealpha=1.0)

    # Right: 5 stacked telemetry plots, both runs in each
    rows = [
        ("x [m]", lambda g: g["states"][:, 0], None),
        ("y [m]", lambda g: g["states"][:, 1], None),
        ("v [m/s]", lambda g: g["states"][:, 3], 4.0),
        ("steer [rad]", lambda g: g["controls"][:, 1], 0.6),
        ("Freq [Hz]", lambda g: g["freqs"], None),
    ]
    traces = []
    for r, (label, get, limit) in enumerate(rows):
        a = fig.add_subplot(gs_plots[r])
        a.set_ylabel(label, fontsize=11)
        a.set_xlim(0, times[-1])
        a.grid(True, linestyle="-", linewidth=1.0, alpha=0.3, color="#adb5bd")
        style = "steps-post" if r == 3 else "default"  # the input holds for a step
        for log, color, name in ((one, "#6c757d", "One branch"), (four, "#ee6c4d", "Four branches")):
            data = get(log)
            a.plot(times, data, drawstyle=style, lw=1.4, color=color, alpha=0.2)
            line, = a.plot([], [], drawstyle=style, lw=2.2, color=color, label=name)
            dot, = a.plot([], [], "o", color=color, ms=5)
            traces.append((line, dot, data))
        if limit is not None:
            line = a.axhline(limit, color="red", linestyle="--", alpha=0.5, label="Limit")
            a.axhline(-limit, color="red", linestyle="--", alpha=0.5)
            a.set_ylim(-1.2 * limit, 1.2 * limit)
            a.legend(handles=[line], loc="upper right", fontsize=9)
        if r < 2:
            a.axhline(0.0, color="black", linestyle="--", alpha=0.45)
        if r < 4:
            a.tick_params(labelbottom=False)
        if r == 0:
            a.set_title(f"States, Controls & Solver Frequency (N = {N})", fontsize=13, fontweight="bold")
            a.legend(loc="lower right", fontsize=9, ncol=2, frameon=True)
    a.set_yscale("log")
    a.set_xlabel("Time [s]", fontsize=11)

    def draw_frame(t):
        draw_one(t)
        draw_four(t)
        i = int(t)
        for line, dot, data in traces:
            line.set_data(times[:i + 1], data[:i + 1])
            dot.set_data([times[i]], [data[i]])

    frame_ids = np.arange(0.0, len(times) - 1 + 1e-9, 1 / 3)  # three frames per control step
    if show:
        from matplotlib.animation import FuncAnimation
        anim = FuncAnimation(fig, draw_frame, frames=frame_ids, interval=1000.0 / 25, repeat=True)  # noqa: F841
        plt.show()
        return
    os.makedirs(os.path.dirname(os.path.abspath(gif_path)), exist_ok=True)
    save_clean_gif(fig, draw_frame, frame_ids, gif_path, fps=25)
    plt.close(fig)
    print(f"Saved U-bay parking animation to {gif_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--gif", default=None, help="write an animation to this path")
    ap.add_argument("--show", action="store_true", help="play the animation in a window instead of saving it")
    ap.add_argument("--no-checks", action="store_true", help="testing: run the full time with no failure checks or assertions")
    ap.add_argument("--sqp-tol", type=float, default=1e-3, help="outer SQP early-exit tolerance on max relative trajectory step (0: off)")
    args = ap.parse_args()
    out = run_u_parking(checks=not args.no_checks, sqp_tol=args.sqp_tol)
    if args.gif or args.show:
        render_gif(args.gif, *out, show=args.show)


if __name__ == "__main__":
    main()
