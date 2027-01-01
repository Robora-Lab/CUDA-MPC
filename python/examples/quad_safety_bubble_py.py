#!/usr/bin/env python3
# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/Robora-Lab/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
# B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
# arXiv:2608.03051, 2026.

"""
Python example: a drone flies between moving obstacles with the largest safety bubble it can keep, with cuda_mpc.

Problem:     a drone seen from above flies to a target at the end of a corridor. Four round obstacles move
             across its way. It should stay as far from all of them, and from the walls, as it can.
Extra        glob[0] = d: the radius of the safety bubble, one value for the whole horizon. Every node of the
variable:    plan keeps the distance d to everything, and the solver makes d as large as possible: the best
             worst case. d also never gets smaller than the drone itself.
Model:       position and velocity in the plane, with the acceleration as input and linear air drag.
Cost:        -w_d * d, distance to the target, and small weights on velocity and input.
Constraints: NonlinearInequality:  distance to each obstacle, where it is at that node, >= its radius + d
             LinearInequality:     distance to both walls >= d
             L2Ball (2x):          speed and acceleration limits
             Box:                  drone radius <= d <= 2.5 m
MPC:         identical settings on every step: N = 50 (5 s), up to 4 SQP x 400 ADMM per solve, warm started.
             The first plan is to hover at the start; there is no reference path.

Usage:
  python3 python/examples/quad_safety_bubble_py.py
  python3 python/examples/quad_safety_bubble_py.py --show
  python3 python/examples/quad_safety_bubble_py.py --gif media/quad_safety_bubble_py.gif
  python3 python/examples/quad_safety_bubble_py.py --no-checks --show
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "examples", "common"))
import cuda_mpc
from timing_utils import median_solve_hz, status_summary, tail_solve_ms

NX, NU = 4, 2                                                    # x = (position, velocity), u = acceleration
DRAG = 0.1                                                       # 1/s
SPEED_MAX, ACC_MAX = 5.0, 6.0                                    # m/s, m/s^2
DRONE_R, BUBBLE_MAX = 1.0, 2.5                                   # m
START, TARGET = np.array([-17.0, 0.0]), np.array([18.0, 0.0])
WALL = 7.0                                                       # the corridor is |y| <= WALL (m)
# Obstacles: position at t = 0, velocity, radius
OBS_POS = np.array([[-9.0, -2.1], [-2.5, 1.75], [5.2, -5.05], [12.2, 5.65]])
OBS_VEL = np.array([[0.0, -0.30], [0.0, 0.25], [0.0, 0.30], [0.0, -0.30]])
OBS_R = np.array([2.6, 2.4, 2.6, 2.5])


def obstacles(t):
    return OBS_POS + OBS_VEL * t


def clearance(p, t):
    """Distance from p to the nearest obstacle or wall at time t."""
    return min(np.min(np.linalg.norm(obstacles(t) - p, axis=1) - OBS_R), WALL - abs(p[1]))


def plant_step(x, u, dt):
    def f(x):
        return np.r_[x[2:], u - DRAG * x[2:]]

    k1 = f(x)
    k2 = f(x + 0.5 * dt * k1)
    k3 = f(x + 0.5 * dt * k2)
    k4 = f(x + dt * k3)
    return x + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def run_quad_safety_bubble(N=50, dt=0.1, control_dt=0.05, max_steps=300, checks=True, sqp_tol=1e-2):
    model = cuda_mpc.ModelSpec(
        name="DroneSafetyBubble",
        nx=NX, nu=NU,
        n_global=1,                                              # glob[0] = d, radius of the safety bubble
        params_struct=f"float drag = {DRAG}f;",
        dynamics_body="""
            dx[0] = x[2];
            dx[1] = x[3];
            dx[2] = u[0] - p.drag * x[2];
            dx[3] = u[1] - p.drag * x[3];
        """,
    )
    walls = np.zeros((2, model.nx_bar))                          # y + d <= WALL, -y + d <= WALL
    walls[:, 1] = 1.0, -1.0
    walls[:, model.global_idx(0)] = 1.0
    fixed = [
        cuda_mpc.Box(global_min=[DRONE_R], global_max=[BUBBLE_MAX]),
        cuda_mpc.LinearInequality(A=walls, b=[WALL, WALL]),
        cuda_mpc.L2Ball(indices=[2, 3], radius=SPEED_MAX),
        cuda_mpc.L2Ball(indices=[4, 5], radius=ACC_MAX),
    ]

    def constraints_at(t):
        """All constraints, with the obstacles where they are at time t."""
        return fixed + [cuda_mpc.NonlinearInequality(
            rows=len(OBS_R),
            g_body=f"""
                for (int j = 0; j < {len(OBS_R)}; ++j) {{
                    const float* obs = p + 3 * j;                // x, y, radius
                    g[j] = obs[2] + glob[0] - sqrtf(sq(x[0] - obs[0]) + sq(x[1] - obs[1]) + 1e-6f);
                }}
            """,
            params=np.c_[obstacles(t), OBS_R].ravel().tolist(),
        )]

    bubble_cost = cuda_mpc.ScalarNonlinearCost(                  # adds up to -150 * d over the N nodes
        eval_body="cost = -p[0] * glob[0];",
        grad_body="g[GLOBAL_OFFSET] = -p[0];",
        reg=45.0 / N,
        params=[150.0 / N],
    )
    solver = cuda_mpc.compile_solver(model, N=N, constraints=constraints_at(0.0), costs=[bubble_cost], verbose=True)
    solver.set_options(
        dt=dt, sqp_iterations=4, admm_iterations=400, exit_tol=1e-2, sqp_tol=sqp_tol, initial_guess="hold_state",
        rho_x=[60.0, 60.0, 20.0, 20.0], rho_u=[0.3, 0.3], rho_global=[30.0],
    )
    solver.set_cost(Q=[0.04, 0.04, 0.02, 0.02], R=[0.1, 0.1], Q_terminal=[10.0] * 4)
    solver.set_reference([*TARGET, 0.0, 0.0])

    x, u = np.r_[START, 0.0, 0.0], np.zeros(NU)
    log = {k: [] for k in ("times", "states", "inputs", "bubble", "gap", "plans", "freqs")}
    statuses, arrived = [], False
    for k in range(max_steps):
        t = k * control_dt
        solver.set_stage_constraint_params([constraints_at(t + j * dt) for j in range(N + 1)])
        u, st = solver.solve(x, u)
        for key, val in zip(log, (t, x.copy(), u.copy(), float(solver.predicted_global()[0]), clearance(x[:2], t),
                                  solver.predicted_trajectory()[:, :2].copy(), st["freq_hz"])):
            log[key].append(val)
        statuses.append(st["status"])
        if np.linalg.norm(x[:2] - TARGET) < 0.15 and np.linalg.norm(x[2:]) < 0.2:
            arrived = True
            break
        x = plant_step(x, u.astype(float), control_dt)
    log = {k: np.array(v) for k, v in log.items()}
    log["N"] = N

    speed, acc = np.linalg.norm(log["states"][:, 2:], axis=1), np.linalg.norm(log["inputs"], axis=1)
    plan_gap = [min(clearance(p, t + (j + 1) * dt) for j, p in enumerate(plan[1:])) for t, plan in zip(log["times"], log["plans"])]
    excess = float(np.max(log["bubble"] - plan_gap))             # > 0: the plan does not keep the distance it promises
    p99_ms, max_ms = tail_solve_ms(freq_hz=log["freqs"])
    print(
        f"[quad_safety_bubble] arrived={arrived} after {log['times'][-1]:.2f} s | med_freq={median_solve_hz(freq_hz=log['freqs']):.1f} Hz | "
        f"p99={p99_ms:.2f} ms max={max_ms:.2f} ms | {status_summary(statuses)} | bubble {log['bubble'].min():.2f} .. "
        f"{log['bubble'].max():.2f} m, kept by the plans within {1000 * excess:.0f} mm | closest {log['gap'].min():.2f} m "
        f"(drone radius {DRONE_R:.1f} m) | max speed={speed.max():.2f} m/s acc={acc.max():.2f} m/s^2"
    )
    if checks:
        assert "non_finite" not in statuses, "solver hit non_finite"
        assert arrived, "did not reach the target"
        assert log["gap"].min() > DRONE_R, f"collision: {log['gap'].min():.2f} m from an obstacle or wall"
        assert excess < 0.05, f"a plan is {excess:.3f} m closer to an obstacle than its bubble"
        assert speed.max() < SPEED_MAX + 0.05 and acc.max() < ACC_MAX + 0.05, "speed or acceleration above its limit"
    return log


def render_gif(gif_path, log, show=False):
    """Write the animation to gif_path, or with show=True play it in a window."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    from matplotlib.collections import PolyCollection
    from gif_utils import save_clean_gif

    times, states, inputs, bubble, gap, plans, freqs, N = (
        log[k] for k in ("times", "states", "inputs", "bubble", "gap", "plans", "freqs", "N"))
    n, med_hz = len(times), median_solve_hz(freq_hz=freqs)
    speed, acc = np.linalg.norm(states[:, 2:], axis=1), np.linalg.norm(inputs, axis=1)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig = plt.figure(figsize=(15, 8.4), dpi=90)
    gs = fig.add_gridspec(4, 2, width_ratios=[1.9, 1.0], wspace=0.17, hspace=0.38, left=0.05, right=0.985, top=0.93, bottom=0.08)

    # Left: the corridor from above
    ax = fig.add_subplot(gs[:, 0])
    ax.set_aspect("equal")
    ax.set_facecolor("white")
    ax.grid(True, linestyle="--", linewidth=1.2, alpha=0.5, color="#adb5bd")
    ax.set_title("CUDA MPC (Python): Largest Safety Bubble Between Moving Obstacles", fontsize=14, fontweight="bold", pad=10)
    ax.set_xlabel("X Position [m]", fontsize=12)
    ax.set_ylabel("Y Position [m]", fontsize=12)
    ax.set_xlim(-20.0, 21.0)
    ax.set_ylim(-9.0, 9.0)
    for sign in (-1, 1):
        ax.add_patch(patches.Rectangle((-25.0, WALL if sign > 0 else -WALL - 5.0), 50.0, 5.0, facecolor="#ced4da", edgecolor="#293241",
                                       lw=2, hatch="///", zorder=3, label="Walls" if sign > 0 else None))

    th = np.linspace(0.0, 2.0 * np.pi, 49)
    unit = np.c_[np.cos(th), np.sin(th)]
    tube = PolyCollection([unit], facecolor="#d3f0d9", edgecolor="none", zorder=1.5, label="Bubble Along the Plan")
    ax.add_collection(tube)
    obs, arrows = [], []
    for j, r in enumerate(OBS_R):
        obs.append(ax.add_patch(patches.Circle((0, 0), r, facecolor="#3a86ff", edgecolor="#293241", lw=2, zorder=2,
                                               label="Moving Obstacles" if j == 0 else None)))
        arrows.append(ax.add_patch(patches.FancyArrowPatch((0, 0), (0, 0), color="white", arrowstyle="-|>", mutation_scale=22,
                                                           lw=3, zorder=2.5)))
    ax.plot(*TARGET, "X", color="#33b149", ms=14, mec="white", mew=1.2, zorder=4, label="Target")
    history, = ax.plot([], [], color="#1d3557", lw=2.4, zorder=4, label="History")
    plan_line, = ax.plot([], [], color="#2a9134", ls="--", lw=2.2, zorder=4, label="Predicted Path")
    ring = ax.add_patch(patches.Circle((0, 0), 1.0, facecolor="none", edgecolor="#2a9134", lw=2.6, zorder=5, label="Safety Bubble d"))
    arms = [ax.plot([], [], color="#1e293b", lw=4.0, solid_capstyle="round", zorder=6)[0] for _ in range(2)]
    rotors = [ax.add_patch(patches.Circle((0, 0), 0.36, facecolor="#ee6c4d", edgecolor="black", lw=1.4, zorder=7,
                                          label="Drone" if j == 0 else None)) for j in range(4)]
    hud = ax.text(0.015, 0.965, "", transform=ax.transAxes, fontsize=11, fontweight="bold", va="top", zorder=100,
                  bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#293241", alpha=0.95))
    order = ["Drone", "Safety Bubble d", "Bubble Along the Plan", "Predicted Path", "History", "Moving Obstacles", "Walls", "Target"]
    handles = dict(zip(*ax.get_legend_handles_labels()[::-1]))
    ax.legend([handles[k] for k in order], order, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4, fontsize=10, frameon=True,
              facecolor="white", edgecolor="black", framealpha=1.0)

    # Right: 4 stacked plots
    axes = [fig.add_subplot(gs[k, 1]) for k in range(4)]
    axes[0].set_title(f"Safety Bubble, Motion & Solver Frequency (N = {N})", fontsize=13, fontweight="bold")
    axes[0].plot(times, gap, color="#1d3557", ls="--", lw=1.4, alpha=0.7, label="Distance Now")
    axes[0].axhline(DRONE_R, color="red", ls="--", lw=1.3, alpha=0.5, label="Drone Radius")
    axes[1].axhline(SPEED_MAX, color="red", ls="--", alpha=0.5, label="Limit")
    axes[2].axhline(ACC_MAX, color="red", ls="--", alpha=0.5, label="Limit")
    curves = []
    for a, lbl, color, d, top in zip(axes, ("bubble d [m]", "speed [m/s]", "acc [m/s²]", "Freq [Hz]"),
                                     ("#2a9134", "#9467bd", "#ff7f0e", "#8c564b"), (bubble, speed, acc, freqs),
                                     (5.8, 1.25 * SPEED_MAX, 1.25 * ACC_MAX, 1.0)):
        a.plot(times, d, lw=1.4, color="gray", alpha=0.3)
        curves.append((a.plot([], [], lw=2.3, color=color, label="Bubble d" if a is axes[0] else None)[0],
                       a.plot([], [], "o", color=color, ms=5)[0], d))
        a.set_ylabel(lbl, fontsize=11)
        a.set_xlim(0, times[-1])
        a.set_ylim(0, top)
        a.grid(True, linestyle="-", linewidth=1.0, alpha=0.3, color="#adb5bd")
    axes[3].set_yscale("log")
    axes[3].set_ylim(0.7 * freqs.min(), 1.5 * freqs.max())
    for a in axes[:3]:
        a.legend(loc="upper right", fontsize=9, ncol=3)
    axes[3].set_xlabel("Time [s]", fontsize=11)

    def draw_frame(i):
        t, p = times[i], states[i, :2]
        for c, arrow, pos, vel, r in zip(obs, arrows, obstacles(t), OBS_VEL, OBS_R):
            c.center = tuple(pos)
            d = 0.55 * r * vel / np.linalg.norm(vel)
            arrow.set_positions(tuple(pos - d), tuple(pos + d))
        tube.set_verts([q + bubble[i] * unit for q in plans[i]])
        ring.center, ring.radius = tuple(p), bubble[i]
        history.set_data(*states[:i + 1, :2].T)
        plan_line.set_data(*plans[i].T)
        tips = p + 0.64 * DRONE_R * np.array([[1, 1], [-1, -1], [1, -1], [-1, 1]]) / np.sqrt(2.0)
        arms[0].set_data(*tips[:2].T)
        arms[1].set_data(*tips[2:].T)
        for c, tip in zip(rotors, tips):
            c.center = tuple(tip)
        hud.set_text(f"Time: {t:.2f} s\nSolver: {freqs[i]:.0f} Hz (med {med_hz:.0f} Hz)\nSafety bubble d: {bubble[i]:.2f} m")
        for line, dot, d in curves:
            line.set_data(times[:i + 1], d[:i + 1])
            dot.set_data([t], [d[i]])

    fps, frame_ids = 15, list(range(0, n, 2)) + [n - 1] * 12
    if show:
        from matplotlib.animation import FuncAnimation
        anim = FuncAnimation(fig, draw_frame, frames=frame_ids, interval=1000.0 / fps, repeat=True)  # noqa: F841
        plt.show()
        return
    os.makedirs(os.path.dirname(os.path.abspath(gif_path)), exist_ok=True)
    save_clean_gif(fig, draw_frame, frame_ids, gif_path, fps=fps)
    plt.close(fig)
    print(f"Saved safety bubble animation to {gif_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--gif", default=None, help="write an animation to this path")
    ap.add_argument("--show", action="store_true", help="play the animation in a window instead of saving it")
    ap.add_argument("--no-checks", action="store_true", help="testing: run without failure checks")
    ap.add_argument("--sqp-tol", type=float, default=1e-2, help="outer SQP early-exit tolerance")
    args = ap.parse_args()
    log = run_quad_safety_bubble(checks=not args.no_checks, sqp_tol=args.sqp_tol)
    if args.gif or args.show:
        render_gif(args.gif, log, show=args.show)


if __name__ == "__main__":
    main()
