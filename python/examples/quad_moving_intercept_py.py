#!/usr/bin/env python3
# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/Robora-Lab/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
# B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
# arXiv:2608.03051, 2026.

"""
Python example: a drone lands on a moving platform as fast as possible, with cuda_mpc.

Problem:     a platform moves at 4 m/s. A drone takes off from a hover 22 m away and has to touch
             down on it, level and at its speed, in the shortest possible time. A tower
             stands in the way, and half way a wind gust pushes the drone towards it.
Extra        glob[0] = T: the time left until touchdown, one value for the whole horizon. The solver chooses
variables:   it, and with it the place of the landing, since the platform moves on: p_pad + v_pad * T.
             aux[0] = s_k >= 0: how much of the 1.5 m safety margin around the tower is used at node k.
             Using it costs, so the drone keeps the margin when it can and borrows from it in the gust.
Model:       position, velocity and thrust acceleration (the thrust turns and grows at a limited rate), with
             gravity and air drag. The horizon covers the time T, whatever it is: dx/dtau = T * f(x, u).
Cost:        w_T * T, a weight on s_k^2, and small weights on thrust and input.
Constraints: Box:                  not below the platform, thrust rate, T and s_k >= 0
             SecondOrderCone:      thrust tilted by 35 deg at most
             L2Ball (2x):          thrust and speed limits
             NonlinearInequality:  distance to the tower >= radius + margin - s_k
             NonlinearEquality:    at the last node on the platform, at its velocity, upright
Plant:       the same physics, RK4 with the wind gust, which the solver does not know.
MPC:         identical settings on every step: N = 60, up to 4 SQP x 400 ADMM per solve, warm started. The
             first plan is a straight line at constant speed, right through the tower.

Usage:
  python3 python/examples/quad_moving_intercept_py.py
  python3 python/examples/quad_moving_intercept_py.py --show
  python3 python/examples/quad_moving_intercept_py.py --gif media/quad_moving_intercept_py.gif
  python3 python/examples/quad_moving_intercept_py.py --no-checks --show
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "examples", "common"))
import cuda_mpc
from timing_utils import median_solve_hz, status_summary, tail_solve_ms

NX, NU = 9, 3                                                    # x = (position, velocity, thrust acceleration)
GRAVITY, DRAG = 9.81, 0.02                                       # m/s^2, 1/m
TILT_MAX = 35.0                                                  # deg
THRUST_MIN, THRUST_MAX = 3.0, 20.0                               # m/s^2
JERK_MAX = 80.0                                                  # rate of the thrust acceleration, m/s^3
SPEED_MAX = 13.0                                                 # m/s

START = np.array([-22.0, -9.0, 13.0])
PAD_Z = 1.6                                                        # height of the platform (m)
PAD_START, PAD_VEL = np.array([-8.0, 4.0, PAD_Z]), np.array([4.0, 0.0, 0.0])
TOWER, TOWER_R, MARGIN = np.array([-7.0, -3.0]), 2.5, 1.5        # position, radius and safety margin (m)
GUST_START, GUST_END = 1.4, 2.2                                  # s
GUST_ACC = np.array([-5.0, 9.0, 0.0])                            # at its peak, m/s^2


def platform(t):
    return PAD_START + PAD_VEL * t


def gust(t):
    s = np.clip((t - GUST_START) / (GUST_END - GUST_START), 0.0, 1.0)
    return GUST_ACC * 0.5 * (1.0 - np.cos(2.0 * np.pi * s))


def plant_step(x, u, t, dt):
    def f(x, t):
        v, a = x[3:6], x[6:9]
        return np.r_[v, a - [0.0, 0.0, GRAVITY] - DRAG * np.linalg.norm(v) * v + gust(t), u]

    k1 = f(x, t)
    k2 = f(x + 0.5 * dt * k1, t + 0.5 * dt)
    k3 = f(x + 0.5 * dt * k2, t + 0.5 * dt)
    k4 = f(x + dt * k3, t + dt)
    return x + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def run_quad_intercept(N=60, dt=0.02, max_steps=400, checks=True, sqp_tol=2e-3):
    model = cuda_mpc.ModelSpec(
        name="DronePlatformLanding",
        nx=NX, nu=NU,
        n_global=1,                                              # glob[0] = T, time until touchdown
        n_aux=1,                                                 # aux[0] = s_k, used safety margin
        exact_rk4_jacobian=True,
        params_struct=f"float g = {GRAVITY}f; float cd = {DRAG}f;",
        dynamics_body="""
            const float T = glob[0];
            const float speed = sqrtf(x[3] * x[3] + x[4] * x[4] + x[5] * x[5] + 1e-6f);
            for (int i = 0; i < 3; ++i) {
                dx[i]     = T * x[3 + i];
                dx[3 + i] = T * (x[6 + i] - (i == 2 ? p.g : 0.0f) - p.cd * speed * x[3 + i]);
                dx[6 + i] = T * u[i];
            }
        """,
    )

    def constraints_at(t):
        """All constraints, with the platform where it is at time t."""
        return [
            cuda_mpc.Box(
                x_min=[-1e7, -1e7, PAD_Z] + [-1e7] * 5 + [THRUST_MIN],
                u_min=[-JERK_MAX] * 3, u_max=[JERK_MAX] * 3,
                global_min=[dt], global_max=[20.0], aux_min=[0.0],
            ),
            cuda_mpc.SecondOrderCone(iz=8, ix=[6, 7], slope=float(np.tan(np.radians(TILT_MAX)))),
            cuda_mpc.L2Ball(indices=[6, 7, 8], radius=THRUST_MAX),
            cuda_mpc.L2Ball(indices=[3, 4, 5], radius=SPEED_MAX),
            cuda_mpc.NonlinearInequality(
                rows=1,
                g_body="g[0] = p[2] - aux[0] - sqrtf(sq(x[0] - p[0]) + sq(x[1] - p[1]) + 1e-6f);",
                params=[*TOWER, TOWER_R + MARGIN],
            ),
            cuda_mpc.NonlinearEquality(
                rows=8,
                g_body="""
                    for (int i = 0; i < 3; ++i) {
                        g[i]     = x[i] - (p[i] + p[3 + i] * glob[0]);   // on the platform, where it is after T
                        g[3 + i] = x[3 + i] - p[3 + i];                  // at its velocity
                    }
                    g[6] = x[6]; g[7] = x[7];                            // upright
                """,
                params=[*platform(t), *PAD_VEL],
            ).at_nodes([N]),
        ]

    time_cost = cuda_mpc.ScalarNonlinearCost(                    # adds up to 100 * T over the N nodes
        eval_body="cost = p[0] * glob[0];",
        grad_body="g[GLOBAL_OFFSET] = p[0];",
        reg=1.0 / N,
        params=[100.0 / N],
    )
    solver = cuda_mpc.compile_solver(model, N=N, constraints=constraints_at(0.0), costs=[time_cost], verbose=True)
    solver.set_options(
        dt=1.0 / N, sqp_iterations=4, admm_iterations=400,       # tau runs from 0 to 1
        exit_tol=0.02, sqp_tol=sqp_tol,
        rho_x=[10.0] * 3 + [30.0] * 3 + [1.0] * 3, rho_u=[0.03] * 3, rho_global=[100.0], rho_aux=[100.0],
    )
    solver.set_cost(Q=[0.0] * 6 + [1e-2 / N] * 3, R=[1e-4 / N] * 3, Q_aux=[100.0])
    solver.set_reference([0.0] * 8 + [GRAVITY])

    # First plan: a straight line to where the platform is after 5 s, at constant speed
    T0 = 5.0
    tau = np.linspace(0.0, 1.0, N + 1)[:, None]
    plan = np.zeros((N + 1, model.nx_bar))
    plan[:, 0:3] = (1.0 - tau) * START + tau * platform(T0)
    plan[:, 3:6] = (platform(T0) - START) / T0
    plan[:, 8] = GRAVITY
    plan[:, model.global_idx(0)] = T0
    solver.set_initial_trajectory(plan)

    x = np.r_[START, np.zeros(5), GRAVITY]
    u = np.zeros(NU)
    log = {k: [] for k in ("times", "states", "pads", "T", "used", "plans", "freqs")}
    statuses, landed = [], False
    for k in range(max_steps):
        t = k * dt
        solver.set_constraint_params(constraints_at(t))
        u, st = solver.solve(x, u)
        T = float(solver.predicted_global()[0])
        for key, val in zip(log, (t, x.copy(), platform(t), T, float(solver.predicted_aux().max()),
                                  solver.predicted_trajectory()[:, :3].copy(), st["freq_hz"])):
            log[key].append(val)
        statuses.append(st["status"])
        if T <= 1.01 * dt:                                       # touchdown within this control step
            landed = True
            break
        x = plant_step(x, u.astype(float), t, dt)
    log = {k: np.array(v) for k, v in log.items()}
    log["N"] = N

    states, last = log["states"], log["pads"][-1]
    pos_err = float(np.linalg.norm(states[-1, :3] - last))
    vel_err = float(np.linalg.norm(states[-1, 3:6] - PAD_VEL))
    tower_gap = float(np.min(np.linalg.norm(states[:, :2] - TOWER, axis=1)) - TOWER_R)
    tilt = tilt_deg(states)
    thrust, speed = np.linalg.norm(states[:, 6:9], axis=1), np.linalg.norm(states[:, 3:6], axis=1)
    p99_ms, max_ms = tail_solve_ms(freq_hz=log["freqs"])
    print(
        f"[quad_moving_intercept] landed={landed} after {log['times'][-1]:.2f} s (first plan {log['T'][0]:.2f} s) | "
        f"med_freq={median_solve_hz(freq_hz=log['freqs']):.1f} Hz | p99={p99_ms:.2f} ms max={max_ms:.2f} ms | "
        f"{status_summary(statuses)} | touchdown {100 * pos_err:.1f} cm off at {vel_err:.2f} m/s | "
        f"tower clearance={tower_gap:.2f} m (margin {MARGIN:.1f} m) | max tilt={tilt.max():.1f} deg "
        f"thrust={thrust.max():.1f} m/s^2 speed={speed.max():.1f} m/s"
    )
    if checks:
        assert "non_finite" not in statuses, "solver hit non_finite"
        assert landed, f"no landing ({pos_err:.2f} m away)"
        assert pos_err < 0.10, f"touchdown {pos_err:.3f} m off"
        assert vel_err < 0.50, f"touchdown at {vel_err:.2f} m/s relative to the platform"
        assert tower_gap > 0.5 * MARGIN, f"only {tower_gap:.2f} m from the tower"
        assert tilt.max() < TILT_MAX + 1.0, f"tilt {tilt.max():.1f} deg"
        assert thrust.max() < THRUST_MAX + 0.3 and speed.max() < SPEED_MAX + 0.3, "thrust or speed above its limit"
    return log


def tilt_deg(states):
    return np.degrees(np.arctan2(np.linalg.norm(states[:, 6:8], axis=1), states[:, 8]))


# ---------------- animation ----------------
ARM, PAD_HALF = 2.0, 2.0                                         # drawn size of the drone's arms and of the platform (m)


def render_gif(gif_path, log, show=False):
    """Write the animation to gif_path, or with show=True play it in a window."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from gif_utils import save_clean_gif

    times, states, pads, T, used, plans, freqs, N = (
        log[k] for k in ("times", "states", "pads", "T", "used", "plans", "freqs", "N"))
    n, med_hz = len(times), median_solve_hz(freq_hz=freqs)
    pos = states[:, :3]
    dist = np.linalg.norm(pos - pads, axis=1)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig = plt.figure(figsize=(15, 8.4), dpi=90)
    gs = fig.add_gridspec(4, 1, hspace=0.38, left=0.69, right=0.985, top=0.94, bottom=0.07)

    # Left: the flight, with a fixed view
    ax = fig.add_axes([-0.055, -0.04, 0.70, 0.98], projection="3d", computed_zorder=False)
    ax.set_facecolor("white")
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1.0, 1.0, 1.0, 1.0))
        axis._axinfo["grid"]["color"] = "#e0e0e0"
    ax.set_title("CUDA MPC (Python): Fastest Landing on a Moving Platform", fontsize=14, fontweight="bold", pad=10)
    lims = (-25.0, 16.0), (-13.0, 8.0), (0.0, 17.0)
    for set_lim, lim in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), lims):
        set_lim(*lim)
    ax.set_box_aspect([b - a for a, b in lims], zoom=1.16)
    ax.view_init(elev=24, azim=-68)
    ax.set_xlabel("X [m]", fontsize=11, labelpad=14)
    ax.set_ylabel("Y [m]", fontsize=11, labelpad=6)
    ax.set_zlabel("Z [m]", fontsize=11, labelpad=4)
    ax.set_yticks([-10, -5, 0, 5])
    ax.set_zticks([0, 5, 10, 15])

    a, z = np.meshgrid(np.linspace(0.0, 2.0 * np.pi, 41), [0.0, 15.0])
    for r, color, alpha, label in ((TOWER_R, "#64748b", 0.45, "Tower"), (TOWER_R + MARGIN, "#f59e0b", 0.13, "Safety Margin")):
        ax.plot_surface(TOWER[0] + r * np.cos(a), TOWER[1] + r * np.sin(a), z, color=color, alpha=alpha, lw=0, shade=False,
                        zorder=3)
        for k in (0, 1):
            ax.plot(TOWER[0] + r * np.cos(a[k]), TOWER[1] + r * np.sin(a[k]), z[k], color=color, lw=1.6, zorder=3,
                    label=label if k else None)

    pad = Poly3DCollection([np.zeros((4, 3))], facecolor="#bbdfc4", edgecolor="#2ca02c", lw=1.8, zorder=4)
    ax.add_collection3d(pad)
    target, = ax.plot([], [], [], "X", color="#2ca02c", ms=13, mec="white", mew=1.0, zorder=5, label="Predicted Landing")
    shadow, = ax.plot([], [], [], "-", color="#cccccc", lw=1.8, zorder=2)
    trail, = ax.plot([], [], [], "-", color="#1f77b4", lw=2.4, zorder=6, label="Drone Path")
    plan, = ax.plot([], [], [], "--", color="#d62728", lw=2.2, zorder=6, label=f"Predicted Path (N={N})")
    thrust_line, = ax.plot([], [], [], "-", color="#ff7f0e", lw=4.0, zorder=8, label="Thrust")
    wind, = ax.plot([], [], [], "-", color="#0ea5e9", lw=5.0, zorder=8, label="Wind Gust")
    arms = [ax.plot([], [], [], "-", color="#1e293b", lw=5.0, solid_capstyle="round", zorder=7)[0] for _ in range(2)]
    rotors, = ax.plot([], [], [], "o", color="#d81b60", ms=11, zorder=7)

    hud = ax.text2D(0.08, 0.97, "", transform=ax.transAxes, fontsize=10.4, fontweight="bold", va="top", zorder=100,
                    bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#334155", alpha=0.95))
    ax.legend(loc="upper right", bbox_to_anchor=(0.93, 0.98), fontsize=9.2, frameon=True, facecolor="white",
              edgecolor="#333333", framealpha=0.95).set_zorder(99)

    # Right: 4 stacked plots
    axes = [fig.add_subplot(gs[k]) for k in range(4)]
    axes[0].set_title(f"Extra Optimization Variables & Solver Frequency (N = {N})", fontsize=12, fontweight="bold")
    lands, tilt = times + T, tilt_deg(states)
    panels = (("Landing at [s]", "#2ca02c", "Predicted (t + T)", lands), ("Margin Used [m]", "#f59e0b", None, used),
              ("Tilt [deg]", "#9467bd", "Tilt", tilt), ("Freq [Hz]", "#8c564b", None, freqs))
    curves = []
    for k, (a_ax, (ylabel, color, label, d)) in enumerate(zip(axes, panels)):
        a_ax.set_ylabel(ylabel, fontsize=10.5)
        a_ax.set_xlim(0, times[-1])
        a_ax.axvspan(GUST_START, GUST_END, color="#0ea5e9", alpha=0.13, lw=0, label="Wind Gust" if k == 0 else None)
        a_ax.plot(times, d, lw=1.3, color="gray", alpha=0.3)
        curves.append((a_ax.plot([], [], lw=2.2, color=color, label=label)[0], a_ax.plot([], [], "o", color=color, ms=5)[0], d))
    axes[2].axhline(TILT_MAX, color="red", ls="--", lw=1.3, alpha=0.65, label="Limit")
    axes[0].set_ylim(lands.min() - 0.1, lands.min() + 1.25 * np.ptp(lands))
    axes[1].set_ylim(-0.02, 1.25 * used.max())
    axes[2].set_ylim(0, 1.4 * TILT_MAX)
    axes[3].set_ylim(0, 1.15 * freqs[1:].max())
    axes[3].set_xlabel("Time [s]", fontsize=11)
    axes[0].legend(loc="upper right", fontsize=9, ncol=2)
    axes[2].legend(loc="upper right", fontsize=9, ncol=2)

    def draw_frame(i):
        t, p, c = times[i], pos[i], pads[i]
        h, top = PAD_HALF, [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        corners = np.array([[[c[0] + h * sx, c[1] + h * sy, z] for sx, sy in top] for z in (0.0, PAD_Z)])
        pad.set_verts([corners[:, [0, 1]].reshape(4, 3)[[0, 1, 3, 2]], corners[:, [1, 2]].reshape(4, 3)[[0, 1, 3, 2]], corners[1]])
        target.set_data_3d(*(c + PAD_VEL * T[i])[:, None])

        trail.set_data_3d(*pos[:i + 1].T)
        shadow.set_data_3d(pos[:i + 1, 0], pos[:i + 1, 1], np.zeros(i + 1))
        plan.set_data_3d(*plans[i].T)

        # The drone: two crossed arms, perpendicular to the thrust
        thrust = states[i, 6:9]
        ez = thrust / np.linalg.norm(thrust)
        ey = np.cross(ez, [1.0, 0.0, 0.0])
        ey /= np.linalg.norm(ey)
        ex = np.cross(ey, ez)
        tips = p + ARM * np.array([ex + ey, -ex - ey, ex - ey, ey - ex]) / np.sqrt(2.0)
        arms[0].set_data_3d(*tips[:2].T)
        arms[1].set_data_3d(*tips[2:].T)
        rotors.set_data_3d(*tips.T)
        thrust_line.set_data_3d(*np.array([p, p + 0.25 * thrust]).T)

        g = gust(t)                                              # an arrow towards the drone, as long as the gust is strong
        strong = np.linalg.norm(g) > 0.3
        wind.set_visible(strong)
        if strong:
            d = g / np.linalg.norm(g)
            side = np.array([-d[1], d[0], 0.0])
            tip = p - 2.6 * d
            wind.set_data_3d(*np.array([tip - 0.6 * g, tip, tip - 1.3 * d + 0.7 * side, tip, tip - 1.3 * d - 0.7 * side]).T)

        hud.set_text(f"Time: {t:.2f} s\nLanding in: {T[i]:.2f} s\nDistance: {dist[i]:.1f} m\n"
                     f"Solver: {freqs[i]:.0f} Hz (med {med_hz:.0f} Hz)")
        for line, dot, d in curves:
            line.set_data(times[:i + 1], d[:i + 1])
            dot.set_data([t], [d[i]])

    fps, frame_ids = 15, list(range(0, n, 2)) + [n - 1] * 12     # shown at 0.6 x real time
    if show:
        from matplotlib.animation import FuncAnimation
        anim = FuncAnimation(fig, draw_frame, frames=frame_ids, interval=1000.0 / fps, repeat=True)  # noqa: F841
        plt.show()
        return
    os.makedirs(os.path.dirname(os.path.abspath(gif_path)), exist_ok=True)
    save_clean_gif(fig, draw_frame, frame_ids, gif_path, fps=fps)
    plt.close(fig)
    print(f"Saved moving platform landing animation to {gif_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--gif", default=None, help="write an animation to this path")
    ap.add_argument("--show", action="store_true", help="play the animation in a window instead of saving it")
    ap.add_argument("--no-checks", action="store_true", help="testing: run without failure checks")
    ap.add_argument("--sqp-tol", type=float, default=2e-3, help="outer SQP early-exit tolerance")
    args = ap.parse_args()
    log = run_quad_intercept(checks=not args.no_checks, sqp_tol=args.sqp_tol)
    if args.gif or args.show:
        render_gif(args.gif, log, show=args.show)


if __name__ == "__main__":
    main()
