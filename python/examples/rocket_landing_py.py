#!/usr/bin/env python3
# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/BabakAkbari/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License with Citation Requirement (see LICENSE). Any public work that uses
# this code must cite: B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive
# Control," arXiv:2608.03051, 2026.

"""
Python example: 3D Rocket Powered-Descent Soft Landing with cuda_mpc.

Problem:     land a rocket softly on the pad from an offset approach, within glideslope, thrust and
             speed limits: from (35, -25, 60) m, moving at (-4, 3, -8) m/s, to the pad at the origin.
Model:       cuda_mpc.models.rocket: 3D point mass with gravity and quadratic aerodynamic drag.
             state [px, py, pz, vx, vy, vz], input [ux, uy, uz] (thrust per mass).
Cost:        quadratic tracking of the pad at rest, with hover thrust as the input reference.
Constraints: five sets, each projected exactly at every node:
               1. Box:                   pz >= 0, state and thrust bounds
               2. AffineSecondOrderCone: 55 deg glideslope, sqrt(px^2 + py^2) <= tan(55 deg) pz
               3. AffineSecondOrderCone: 25 deg thrust tilt, sqrt(ux^2 + uy^2) <= tan(25 deg) uz
               4. L2Ball:                total thrust ||u||_2 <= 16 m/s^2
               5. L2Ball:                total speed  ||v||_2 <= 18 m/s
             Both cones only pick out entries, so compile_solver builds them as SecondOrderCone, with
             no slack inputs; a cone that mixes entries is lifted onto hidden slacks instead.
Jacobians:   analytic (exact), from cuda_mpc.models.rocket.
Plant:       a numpy twin of the same point-mass model with drag, RK4 at the control step.
MPC:         one constant target and identical settings on every step: N = 100, dt = 100 ms (10 s
             horizon), up to 3 SQP x 250 ADMM per solve with full warm start and early exit at
             tol = 1e-4.

Usage:
  python3 python/examples/rocket_landing_py.py
  python3 python/examples/rocket_landing_py.py --show
  python3 python/examples/rocket_landing_py.py --gif media/rocket_landing_py.gif
  python3 python/examples/rocket_landing_py.py --no-checks --show   (testing: no failure checks)
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "examples", "common"))
import cuda_mpc
from timing_utils import median_solve_hz, status_summary, tail_solve_ms

# ---------------- physical setup ----------------
G, CD = 9.81, 0.005               # gravity (m/s^2) and quadratic drag coefficient (1/m)
GLIDESLOPE_DEG, TILT_DEG = 55.0, 25.0
THRUST_MIN_Z, THRUST_MAX, V_MAX = 3.0, 16.0, 18.0
X_START = np.array([35.0, -25.0, 60.0, -4.0, 3.0, -8.0], dtype=np.float64)


def f(s, a):
    """point-mass dynamics with gravity and quadratic drag (numpy twin of cuda_mpc.models.rocket)."""
    v = s[3:6]
    spd = np.sqrt(np.dot(v, v) + 1e-8)
    return np.array([
        v[0], v[1], v[2],
        a[0] - CD * spd * v[0],
        a[1] - CD * spd * v[1],
        a[2] - G - CD * spd * v[2],
    ])


def rk4(x, u, dt):
    k1 = f(x, u)
    k2 = f(x + 0.5 * dt * k1, u)
    k3 = f(x + 0.5 * dt * k2, u)
    k4 = f(x + dt * k3, u)
    return x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


# ---------------- solver ----------------
def run_rocket_landing(steps: int = 120, N: int = 100, dt: float = 0.1, checks: bool = True, sqp_tol: float = 1e-4):
    nx_bar = 6 + 3

    def unit(i, scale=1.0):
        e = np.zeros(nx_bar, dtype=np.float32)
        e[i] = scale
        return e

    constraints = [
        cuda_mpc.Box(x_min=[-200, -200, 0.0, -30, -30, -30], x_max=[200, 200, 200, 30, 30, 30],
                     u_min=[-20, -20, THRUST_MIN_Z], u_max=[20, 20, THRUST_MAX]),
        cuda_mpc.AffineSecondOrderCone(A=np.stack([unit(0), unit(1)]), c=unit(2, np.tan(np.radians(GLIDESLOPE_DEG)))),
        cuda_mpc.AffineSecondOrderCone(A=np.stack([unit(6), unit(7)]), c=unit(8, np.tan(np.radians(TILT_DEG)))),
        cuda_mpc.L2Ball(indices=[6, 7, 8], radius=THRUST_MAX),
        cuda_mpc.L2Ball(indices=[3, 4, 5], radius=V_MAX),
    ]
    solver = cuda_mpc.compile_solver(cuda_mpc.models.rocket(g=G, cd=CD), N=N, constraints=constraints, verbose=True)
    solver.set_options(sqp_iterations=3, admm_iterations=250, dt=dt, exit_tol=1e-4, rel_tol=1e-4, sqp_tol=sqp_tol,
                       rho_x=[40.0, 40.0, 40.0, 25.0, 25.0, 25.0], rho_u=[25.0, 25.0, 25.0])
    # state [px, py, pz, vx, vy, vz], input [Tx, Ty, Tz]
    solver.set_cost(Q=[10.0, 10.0, 10.0, 1.0, 1.0, 1.0], R=[0.2, 0.2, 0.2],
                    Q_terminal=[200.0, 200.0, 200.0, 50.0, 50.0, 50.0])
    solver.set_reference([0, 0, 0, 0, 0, 0], u_ref=[0, 0, G])  # hover thrust

    x = X_START.copy()
    u = np.array([0.0, 0.0, G], dtype=np.float64)
    times, states, controls, horizons, freqs, statuses = [], [], [], [], [], []
    for k in range(steps):
        u_opt, st = solver.solve(x, u)
        u = u_opt.astype(np.float64)
        times.append(k * dt); states.append(x.copy()); controls.append(u.copy())
        horizons.append(solver.predicted_trajectory()[:, :3].astype(np.float64))
        freqs.append(st["freq_hz"]); statuses.append(st["status"])
        x = rk4(x, u, dt)

    times, states, controls, freqs = (np.array(v) for v in (times, states, controls, freqs))
    max_tilt = float(np.max(np.degrees(np.arctan2(np.hypot(controls[:, 0], controls[:, 1]),
                                                  np.maximum(controls[:, 2], 1e-6)))))
    max_thrust = float(np.max(np.linalg.norm(controls, axis=1)))
    max_speed = float(np.max(np.linalg.norm(states[:, 3:6], axis=1)))
    p99_ms, max_ms = tail_solve_ms(freq_hz=freqs)
    print(
        f"[py rocket] med_freq={median_solve_hz(freq_hz=freqs):.1f} Hz | "
        f"p99={p99_ms:.3f} ms max={max_ms:.3f} ms | {status_summary(statuses)} | "
        f"x_end={np.round(x, 3)} | max_tilt={max_tilt:.2f} deg | "
        f"max_thrust={max_thrust:.2f} m/s^2 | max_speed={max_speed:.2f} m/s | pred={horizons[-1].shape[0]} nodes"
    )

    if checks:
        assert np.linalg.norm(x[:3]) < 0.25, f"Rocket missed pad: {x[:3]}"
        assert max_tilt < TILT_DEG + 0.5, f"thrust tilt cone violated ({max_tilt:.2f} deg)"
        assert max_thrust < THRUST_MAX + 0.2, f"thrust L2Ball violated ({max_thrust:.2f} m/s^2)"
        assert max_speed < V_MAX + 0.2, f"speed L2Ball violated ({max_speed:.2f} m/s)"
    return times, states, controls, horizons, freqs, N


# ---------------- animation ----------------
def render_gif(gif_path, times, states, controls, horizons, freqs, N, show=False):
    """write the animation to gif_path, or with show=True play it in a window (nothing saved)."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from gif_utils import save_clean_gif

    n = len(times)
    t_max = max(float(times[-1]), 0.1)
    med_hz = median_solve_hz(freq_hz=freqs)
    px, py, pz = states[:, 0], states[:, 1], states[:, 2]
    Tx, Ty, Tz = controls[:, 0], controls[:, 1], controls[:, 2]
    thrust_mag = np.sqrt(Tx**2 + Ty**2 + Tz**2)
    speed_mag = np.linalg.norm(states[:, 3:6], axis=1)
    tilt_deg = np.degrees(np.arctan2(np.hypot(Tx, Ty), np.maximum(Tz, 1e-6)))
    gs_deg = np.where(pz > 0.5, np.degrees(np.arctan2(np.hypot(px, py), pz)), 0.0)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig = plt.figure(figsize=(15, 8.4), dpi=95)
    gs = gridspec.GridSpec(4, 2, width_ratios=[1.3, 1.0], wspace=0.30, hspace=0.40,
                           left=0.03, right=0.98, top=0.94, bottom=0.07)

    # Left: 3D descent with the glideslope cone and the landing pad
    ax = fig.add_subplot(gs[:, 0], projection="3d")
    ax.set_facecolor("white")
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1.0, 1.0, 1.0, 1.0))
        axis._axinfo["grid"]["color"] = "#e0e0e0"
    ax.set_title("CUDA MPC (Python): 3D Rocket Powered Descent", fontsize=14, fontweight="bold", pad=10)
    ax.set_xlabel("East X [m]", fontsize=11, labelpad=6)
    ax.set_ylabel("North Y [m]", fontsize=11, labelpad=6)
    ax.set_zlabel("Altitude Z [m]", fontsize=11, labelpad=6)
    span = 1.05 * max(np.abs(px).max(), np.abs(py).max(), 10.0)
    ax.set_xlim(-span, span)
    ax.set_ylim(-span, span)
    ax.set_zlim(0.0, 1.05 * pz.max())
    ax.set_box_aspect((1.0, 1.0, 0.85), zoom=1.12)   # fill the panel: the scene, not empty axes
    ax.view_init(elev=22, azim=-48)

    z_cone = np.linspace(0.0, span / np.tan(np.radians(GLIDESLOPE_DEG)), 10)
    ang_cone = np.linspace(0.0, 2.0 * np.pi, 32)
    Z_c, A_c = np.meshgrid(z_cone, ang_cone)
    R_c = np.tan(np.radians(GLIDESLOPE_DEG)) * Z_c
    # glideslope region: translucent surface + wireframe (the feasible positions are inside the cone)
    ax.plot_surface(R_c * np.cos(A_c), R_c * np.sin(A_c), Z_c, color="#2a9d8f", alpha=0.12, linewidth=0,
                    shade=False)
    ax.plot_wireframe(R_c * np.cos(A_c), R_c * np.sin(A_c), Z_c, color="#2a9d8f", alpha=0.45, lw=0.9,
                      rstride=2, cstride=2, label=f"Glideslope Cone ({GLIDESLOPE_DEG:.0f}°)")
    pad_a = np.linspace(0, 2 * np.pi, 40)
    ax.plot(5.0 * np.cos(pad_a), 5.0 * np.sin(pad_a), np.zeros_like(pad_a), "-", color="#2ca02c", lw=2.0, alpha=0.8)
    ax.plot([0], [0], [0], "X", color="#2ca02c", markersize=10, label="Landing Pad")

    shadow_line, = ax.plot([], [], [], "-", color="#cccccc", lw=1.8, alpha=0.7)
    traj_line, = ax.plot([], [], [], "-", color="#1f77b4", lw=2.2, label="Descent Trajectory")
    pred_line, = ax.plot([], [], [], "--", color="#d62728", lw=2.0, alpha=0.85, label=f"MPC Horizon (N={N})")
    rocket_body, = ax.plot([], [], [], "-", color="#28396c", lw=9.0, solid_capstyle="round", label="Rocket Body")
    rocket_nose, = ax.plot([], [], [], "o", color="#e63946", markersize=10)
    nozzle, = ax.plot([], [], [], "o", color="#212529", markersize=7)
    flame_line, = ax.plot([], [], [], "-", color="#ff7f0e", lw=8.0, alpha=0.95, solid_capstyle="round",
                          label="Exhaust Plume (-thrust)")

    hud = ax.text2D(
        0.03, 0.96, "", transform=ax.transAxes, fontsize=10, family="monospace",
        verticalalignment="top", zorder=100,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#ffffff", edgecolor="#888888", alpha=0.95),
    )
    ax.legend(loc="upper right", fontsize=9.2, frameon=True,
              facecolor="white", edgecolor="#333333", framealpha=0.95).set_zorder(90)

    # Right: 4 stacked telemetry plots (cone angles, thrust, speed, solver Hz)
    ax_a = fig.add_subplot(gs[0, 1])
    ax_u = fig.add_subplot(gs[1, 1], sharex=ax_a)
    ax_v = fig.add_subplot(gs[2, 1], sharex=ax_a)
    ax_q = fig.add_subplot(gs[3, 1], sharex=ax_a)
    ax_a.set_title(f"Constraints & Solver Frequency (N = {N})", fontsize=13.5, fontweight="bold", color="#111111")
    ax_a.plot(times, tilt_deg, lw=1.3, color="#d81b60", alpha=0.25)
    ax_a.plot(times, gs_deg, lw=1.3, color="#2a9d8f", alpha=0.25)
    ax_u.step(times, thrust_mag, where="post", lw=1.3, color="gray", alpha=0.3)
    ax_v.plot(times, speed_mag, lw=1.3, color="gray", alpha=0.3)
    ax_q.plot(times, freqs, lw=1.3, color="gray", alpha=0.3)

    ax_a.axhline(TILT_DEG, color="#d81b60", linestyle="--", alpha=0.65, lw=1.3, label=f"Tilt Cone ({TILT_DEG:.0f}°)")
    ax_a.axhline(GLIDESLOPE_DEG, color="#2a9d8f", linestyle="--", alpha=0.65, lw=1.3,
                 label=f"Glideslope ({GLIDESLOPE_DEG:.0f}°)")
    ax_u.axhline(THRUST_MAX, color="red", linestyle="--", alpha=0.65, lw=1.3, label=f"L2 Ball ({THRUST_MAX:.0f})")
    ax_u.axhline(THRUST_MIN_Z, color="black", linestyle=":", alpha=0.55, lw=1.2, label=f"Min Tz ({THRUST_MIN_Z:.0f})")
    ax_v.axhline(V_MAX, color="red", linestyle="--", alpha=0.65, lw=1.3, label=f"Speed Ball ({V_MAX:.0f})")
    ax_q.axhline(med_hz, color="#2ca02c", linestyle="--", alpha=0.65, lw=1.2, label=f"Median: {med_hz:,.0f} Hz")

    ax_a.set_ylim(0.0, GLIDESLOPE_DEG + 8.0)
    ax_u.set_ylim(0.0, THRUST_MAX + 2.0)
    ax_v.set_ylim(0.0, V_MAX + 2.0)
    q = freqs[1:] if n > 1 else freqs
    q_lo, q_hi = float(np.min(q)), float(np.max(q))
    q_r = max(q_hi - q_lo, 1.0)
    ax_q.set_ylim(q_lo - 0.2 * q_r, q_hi + 0.2 * q_r)
    for a_ax, lbl in [(ax_a, "Angle [deg]"), (ax_u, "Thrust [m/s²]"), (ax_v, "Speed [m/s]"), (ax_q, "Freq [Hz]")]:
        a_ax.set_ylabel(lbl, fontsize=10.5)
        a_ax.set_xlim(0, t_max)
        a_ax.grid(True, linestyle="-", linewidth=1.0, alpha=0.3, color="#adb5bd")
        a_ax.tick_params(axis="both", which="major", labelsize=9.5)
    ax_q.set_xlabel("Time [s]", fontsize=11)

    def live(a_ax, color, label=None, step=False):
        ln, = a_ax.plot([], [], lw=2.2, color=color, label=label, drawstyle="steps-post" if step else "default")
        pt, = a_ax.plot([], [], "o", color=color, ms=5)
        return ln, pt

    lines = [
        (live(ax_a, "#d81b60", "Tilt"), tilt_deg),
        (live(ax_a, "#2a9d8f", "Glideslope"), gs_deg),
        (live(ax_u, "#ff7f0e", step=True), thrust_mag),
        (live(ax_v, "#9467bd"), speed_mag),
        (live(ax_q, "#2ca02c"), freqs),
    ]
    ax_a.legend(loc="upper right", fontsize=8.0, ncol=2)
    ax_u.legend(loc="lower right", fontsize=8.5, ncol=2)
    ax_v.legend(loc="upper right", fontsize=8.5)
    ax_q.legend(loc="lower right", fontsize=9.0)

    rocket_len = 0.22 * span
    plume_scale = 1.2 * rocket_len / THRUST_MAX   # plume length ~ |u|: 1.2 rocket lengths at full thrust

    def draw_frame(i):
        t = times[i]
        xc, yc, zc = px[i], py[i], pz[i]
        traj_line.set_data(px[:i + 1], py[:i + 1])
        traj_line.set_3d_properties(pz[:i + 1])
        shadow_line.set_data(px[:i + 1], py[:i + 1])
        shadow_line.set_3d_properties(np.zeros(i + 1))
        hz = horizons[i]
        pred_line.set_data(hz[:, 0], hz[:, 1])
        pred_line.set_3d_properties(hz[:, 2])
        # rocket axis along the thrust vector; the exhaust plume leaves the nozzle opposite to it (down)
        tm = max(thrust_mag[i], 1e-4)
        e = np.array([Tx[i], Ty[i], Tz[i]]) / tm
        top = np.array([xc, yc, zc]) + rocket_len * e
        rocket_body.set_data([xc, top[0]], [yc, top[1]])
        rocket_body.set_3d_properties([zc, top[2]])
        rocket_nose.set_data([top[0]], [top[1]])
        rocket_nose.set_3d_properties([top[2]])
        nozzle.set_data([xc], [yc])
        nozzle.set_3d_properties([zc])
        plume = plume_scale * tm
        flame_line.set_data([xc, xc - plume * e[0]], [yc, yc - plume * e[1]])
        flame_line.set_3d_properties([zc, max(0.0, zc - plume * e[2])])
        hud.set_text(f"Time  : {t:5.1f} s  |  Alt  : {zc:5.1f} m\n"
                     f"Speed : {speed_mag[i]:5.1f} m/s|  Tilt : {tilt_deg[i]:4.1f} deg\n"
                     f"Solver: {freqs[i]:,.0f} Hz |  Med  : {med_hz:,.0f} Hz")
        tt = times[:i + 1]
        for (ln, pt), d in lines:
            ln.set_data(tt, d[:i + 1])
            pt.set_data([t], [d[i]])

    fps = 20
    stride = max(1, int(round(1.0 / (fps * (times[1] - times[0]))))) if n > 1 else 1
    frame_ids = list(range(0, n, stride))
    if show:
        from matplotlib.animation import FuncAnimation
        anim = FuncAnimation(fig, draw_frame, frames=frame_ids, interval=1000.0 / fps, repeat=True)  # noqa: F841
        plt.show()
        return
    save_clean_gif(fig, draw_frame, frame_ids, gif_path, fps=fps)
    plt.close(fig)
    print(f"Saved rocket landing animation to {gif_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--gif", default=None, help="write an animation to this path")
    ap.add_argument("--show", action="store_true", help="play the animation in a window instead of saving it")
    ap.add_argument("--no-checks", action="store_true", help="testing: run the full time with no failure checks or assertions")
    ap.add_argument("--sqp-tol", type=float, default=1e-4, help="outer SQP early-exit tolerance on max relative trajectory step (0: off)")
    args = ap.parse_args()
    out = run_rocket_landing(checks=not args.no_checks, sqp_tol=args.sqp_tol)
    if args.gif or args.show:
        render_gif(args.gif, *out, show=args.show)


if __name__ == "__main__":
    main()
