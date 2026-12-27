#!/usr/bin/env python3
# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/BabakAkbari/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License with Citation Requirement (see LICENSE). Any public work that uses
# this code must cite: B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive
# Control," arXiv:2608.03051, 2026.

"""
Python example: 3D Spacecraft Orbital Rendezvous & Docking with cuda_mpc.

Problem:     approach and dock with a station along its docking axis, inside the approach cone,
             under the station's range-rate safety gate and clear of its solar arrays: from
             (11.5, 48, -8.5) m, moving at (0.30, -1.1, -0.22) m/s, to the port at the origin.
Model:       Clohessy-Wiltshire (Hill) relative motion in the LVLH frame, defined from Python as a
             ModelSpec. state [rx, ry, rz, vx, vy, vz], input [ux, uy, uz] (RCS acceleration).
Cost:        quadratic tracking of the docking port at rest.
Constraints: five sets, each projected exactly at every node:
               1. Box:                   ry >= 0 (no overshoot behind the port) + actuator bounds
               2. AffineSecondOrderCone: 20 deg line-of-sight cone, sqrt(rx^2 + rz^2) <= tan(20 deg) ry
               3. LinearInequality (3):  range-rate gate -vy <= 0.25 + 0.05 ry, and two tilted
                                         solar-array clearance planes
               4. L2Ball:                RCS thrust ||u||_2 <= 0.22 m/s^2
               5. L2Ball:                relative speed ||v||_2 <= 1.80 m/s
Jacobians:   analytic (exact); the model is LTI (is_lti=True), so its factors are precomputed on the host.
Plant:       a numpy twin of the same Clohessy-Wiltshire model, RK4 at the control step.
MPC:         one constant target and identical settings on every step: N = 80, dt = 0.5 s (40 s
             horizon), 1 SQP x up to 1000 ADMM per solve with full warm start and early exit at
             tol = 1e-5.

Usage:
  python3 python/examples/orbital_docking_py.py
  python3 python/examples/orbital_docking_py.py --show
  python3 python/examples/orbital_docking_py.py --gif media/orbital_docking_py.gif
  python3 python/examples/orbital_docking_py.py --no-checks --show   (testing: no failure checks)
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
# LEO orbital mean motion (ISS ~400 km circular orbit, rad/s)
N_ORB = 0.00113

# Constraint limits
LOS_DEG = 20.0
U_MAX_BALL = 0.22
V_MAX_BALL = 1.80
RR_INTERCEPT = 0.25
RR_SLOPE = 0.05


# ---------------- solver ----------------
def build_cw_model(n_orb: float = N_ORB) -> cuda_mpc.ModelSpec:
    """Clohessy-Wiltshire 3D LVLH relative motion model:
    x = [rx (R-bar), ry (V-bar), rz (H-bar), vx, vy, vz], u = [ux, uy, uz].
    """
    return cuda_mpc.ModelSpec(
        name="PyClohessyWiltshire3D",
        nx=6,
        nu=3,
        is_lti=True,
        params_struct=f"float n = {n_orb}f;",
        dynamics_body="""
        const float n2 = p.n * p.n;
        dx[0] = x[3];
        dx[1] = x[4];
        dx[2] = x[5];
        dx[3] =  3.0f * n2 * x[0] + 2.0f * p.n * x[4] + u[0];
        dx[4] = -2.0f * p.n * x[3] + u[1];
        dx[5] = -n2 * x[2] + u[2];
        """,
        jacobian_body="""
        const float n2 = p.n * p.n;
        Jx[0 * NX + 3] = 1.0f;
        Jx[1 * NX + 4] = 1.0f;
        Jx[2 * NX + 5] = 1.0f;
        Jx[3 * NX + 0] =  3.0f * n2;
        Jx[3 * NX + 4] =  2.0f * p.n;
        Jx[4 * NX + 3] = -2.0f * p.n;
        Jx[5 * NX + 2] = -n2;
        Ju[3 * NU + 0] = 1.0f;
        Ju[4 * NU + 1] = 1.0f;
        Ju[5 * NU + 2] = 1.0f;
        """,
    )


def run_orbital_docking(steps: int = 120, N: int = 80, dt: float = 0.5, checks: bool = True, sqp_tol: float = 0.0):
    # 3 LinearInequality half-spaces (A @ [rx, ry, rz, vx, vy, vz, ux, uy, uz] <= b):
    #   Row 0 (ISS range-rate gate):     -0.05 * ry - vy <= 0.25
    #   Row 1 (Upper solar-array plane):  rx + 0.45*rz - 0.25*ry <= 0.5
    #   Row 2 (Lower solar-array plane): -rx - 0.45*rz - 0.25*ry <= 0.5
    A_ineq = np.array([
        [ 0.0, -RR_SLOPE,  0.0,  0.0, -1.0, 0.0, 0.0, 0.0, 0.0],
        [ 1.0, -0.25,      0.45, 0.0,  0.0, 0.0, 0.0, 0.0, 0.0],
        [-1.0, -0.25,     -0.45, 0.0,  0.0, 0.0, 0.0, 0.0, 0.0],
    ], dtype=np.float32)
    b_ineq = np.array([RR_INTERCEPT, 0.5, 0.5], dtype=np.float32)

    # General SOC LOS cone ||A_los w||_2 <= c_los^T w over w = [r, v, u]
    A_los = np.zeros((2, 9), dtype=np.float32)
    A_los[0, 0] = 1.0  # rx
    A_los[1, 2] = 1.0  # rz
    c_los = np.zeros(9, dtype=np.float32)
    c_los[1] = np.tan(np.radians(LOS_DEG))  # ry

    constraints = [
        cuda_mpc.Box(x_min=[-30.0, 0.0, -30.0, -3.0, -3.0, -3.0], x_max=[30.0, 80.0, 30.0, 3.0, 3.0, 3.0],
                     u_min=[-0.25] * 3, u_max=[0.25] * 3),
        cuda_mpc.AffineSecondOrderCone(A=A_los, c=c_los, d=0.0),
        cuda_mpc.LinearInequality(A_ineq, b_ineq),
        cuda_mpc.L2Ball(indices=[6, 7, 8], radius=U_MAX_BALL),
        cuda_mpc.L2Ball(indices=[3, 4, 5], radius=V_MAX_BALL),
    ]

    model = build_cw_model(N_ORB)
    solver = cuda_mpc.compile_solver(model, N=N, constraints=constraints, verbose=True)
    solver.set_options(
        sqp_iterations=1,
        admm_iterations=1000,
        dt=dt,
        exit_tol=1e-5,
        rel_tol=1e-6,
        sqp_tol=sqp_tol,
        rho_x=[30.0] * 6,
        rho_u=[120.0] * 3,
    )
    # state [x, y, z, vx, vy, vz] (Hill frame), input [ax, ay, az]
    solver.set_cost(Q=[4.0, 2.0, 4.0, 8.0, 8.0, 8.0], R=[20.0, 20.0, 20.0],
                    Q_terminal=[120.0, 120.0, 120.0, 80.0, 80.0, 80.0])
    solver.set_reference([0.0] * 6)

    # Initial chaser state: 48 m down V-bar, off-axis inside 20 deg cone, drifting slightly outward
    x = np.array([11.5, 48.0, -8.5, 0.30, -1.1, -0.22], dtype=np.float64)
    u = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    u_prev = np.zeros(3, dtype=np.float64)

    def cw_f(s, a):
        n2 = N_ORB * N_ORB
        return np.array([
            s[3], s[4], s[5],
            3.0 * n2 * s[0] + 2.0 * N_ORB * s[4] + a[0],
            -2.0 * N_ORB * s[3] + a[1],
            -n2 * s[2] + a[2],
        ])

    times = np.arange(steps, dtype=np.float64) * dt
    states = np.zeros((steps, 6), dtype=np.float64)
    controls = np.zeros((steps, 3), dtype=np.float64)
    freqs = np.zeros(steps, dtype=np.float64)
    horizons = np.zeros((steps, N + 1, 3), dtype=np.float32)

    max_los = 0.0
    max_u = 0.0
    max_v = 0.0
    max_rr_viol = -1e9
    max_plane_viol = -1e9

    statuses = []
    for k in range(steps):
        states[k] = x
        u_opt, st = solver.solve(x, u_prev)
        statuses.append(st["status"])
        u = u_opt.astype(np.float64)
        controls[k] = u
        freqs[k] = st["freq_hz"]

        pred = solver.predicted_trajectory()
        u_prev = u
        horizons[k] = pred[:, :3]

        if x[1] > 0.5:
            los = float(np.degrees(np.arctan2(np.hypot(x[0], x[2]), x[1])))
            max_los = max(max_los, los)
        max_u = max(max_u, float(np.linalg.norm(u)))
        max_v = max(max_v, float(np.linalg.norm(x[3:6])))
        max_rr_viol = max(max_rr_viol, (-x[4]) - (RR_INTERCEPT + RR_SLOPE * x[1]))
        max_plane_viol = max(max_plane_viol, abs(x[0] + 0.45 * x[2]) - (0.25 * x[1] + 0.5))

        k1 = cw_f(x, u)
        k2 = cw_f(x + 0.5 * dt * k1, u)
        k3 = cw_f(x + 0.5 * dt * k2, u)
        k4 = cw_f(x + dt * k3, u)
        x = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    med_freq = median_solve_hz(freq_hz=freqs)
    p99_ms, max_ms = tail_solve_ms(freq_hz=freqs)
    print(
        f"[py orbital docking] steps={steps} | med_freq={med_freq:.1f} Hz | "
        f"p99={p99_ms:.3f} ms max={max_ms:.3f} ms | {status_summary(statuses)} | "
        f"pos_end={np.round(x[:3], 3)} m | vel_end={np.round(x[3:], 4)} m/s"
    )
    print(
        f"[py orbital docking] max_los={max_los:.2f} deg (lim {LOS_DEG:.1f}) | "
        f"max|u|={max_u:.3f} (lim {U_MAX_BALL:.2f}) | max|v|={max_v:.3f} (lim {V_MAX_BALL:.2f}) | "
        f"max_rr_viol={max_rr_viol:+.4f} | max_plane_viol={max_plane_viol:+.4f}"
    )

    if checks:
        assert np.linalg.norm(x[:3]) < 0.05, f"Chaser failed to dock: {x[:3]}"
        assert np.linalg.norm(x[3:]) < 0.02, f"Excessive docking impact speed: {x[3:]}"
        assert max_los <= LOS_DEG + 0.35, f"LOS cone violated: {max_los}"
        assert max_u <= U_MAX_BALL + 0.015, f"RCS thrust L2Ball violated: {max_u}"
        assert max_v <= V_MAX_BALL + 0.02, f"Speed L2Ball violated: {max_v}"
        assert max_rr_viol <= 0.02, f"Range-rate LinearInequality violated: {max_rr_viol}"
        assert max_plane_viol <= 0.05, f"Solar-array plane LinearInequality violated: {max_plane_viol}"
    return times, states, controls, freqs, horizons, N


# ---------------- animation ----------------
def render_gif(gif_path, times, states, controls, freqs, horizons, N, show=False):
    """write the animation to gif_path, or with show=True play it in a window (nothing saved)."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from gif_utils import save_clean_gif

    num_frames = len(times)
    rx, ry, rz, vx, vy, vz = states.T
    ux, uy, uz = controls.T

    lat_offset = np.hypot(rx, rz)
    closing_spd = -vy
    rr_gate = RR_INTERCEPT + RR_SLOPE * ry
    u_norm = np.linalg.norm(controls, axis=1)
    los_deg = np.where(ry > 0.35, np.degrees(np.arctan2(lat_offset, np.maximum(ry, 1e-6))), 0.0)
    med_hz = median_solve_hz(freq_hz=freqs)
    t_max = times[-1]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig = plt.figure(figsize=(14.5, 9.0), dpi=100)
    fig.patch.set_facecolor("#ffffff")
    gs = gridspec.GridSpec(5, 2, width_ratios=[1.35, 1.0], wspace=0.22, hspace=0.45)

    # ---- Left: 3D LVLH Orbital Rendezvous & Docking Scene ----
    ax = fig.add_subplot(gs[:, 0], projection="3d")
    ax.set_facecolor("#ffffff")
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((0.97, 0.98, 0.99, 1.0))

    ax.set_title("CUDA MPC (Python): 3D Orbital Rendezvous & Docking", fontsize=13.5, fontweight="bold", pad=10)
    ax.set_xlabel("V-bar Approach Y [m]", fontsize=10.5, labelpad=8)
    ax.set_ylabel("R-bar Radial X [m]", fontsize=10.5, labelpad=8)
    ax.set_zlabel("H-bar Cross-Track Z [m]", fontsize=10.5, labelpad=8)

    # Map LVLH (ry -> plot X, rx -> plot Y, rz -> plot Z) so approach flows cleanly toward station!
    ax.set_xlim(-6.0, 54.0)
    ax.set_ylim(-22.0, 22.0)
    ax.set_zlim(-20.0, 20.0)
    ax.view_init(elev=21, azim=-52)

    # 20 deg Line-of-Sight Docking Cone surface + rings
    y_c = np.linspace(0.0, 52.0, 28)
    th_c = np.linspace(0.0, 2.0 * np.pi, 36)
    Y_C, TH_C = np.meshgrid(y_c, th_c)
    R_C = np.tan(np.radians(LOS_DEG)) * Y_C
    ax.plot_surface(Y_C, R_C * np.cos(TH_C), R_C * np.sin(TH_C), color="#3a86ff", alpha=0.07, edgecolor="none")
    for y_ring in [12.0, 26.0, 40.0, 52.0]:
        r_ring = np.tan(np.radians(LOS_DEG)) * y_ring
        ax.plot(
            np.full_like(th_c, y_ring),
            r_ring * np.cos(th_c),
            r_ring * np.sin(th_c),
            color="#3a86ff", alpha=0.28, lw=0.9,
        )
    for ang in np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False):
        r_end = np.tan(np.radians(LOS_DEG)) * 52.0
        ax.plot([0.0, 52.0], [0.0, r_end * np.cos(ang)], [0.0, r_end * np.sin(ang)], color="#3a86ff", alpha=0.22, lw=0.8)

    # Target Space Station at (0, 0, 0): central module + twin solar array wings + docking port
    ax.plot([-5.5, 0.0], [0.0, 0.0], [0.0, 0.0], color="#293241", lw=9.0, solid_capstyle="butt", zorder=5)
    ax.plot([-3.0, -3.0], [-4.5, 4.5], [0.0, 0.0], color="#495057", lw=4.5, zorder=5)
    # Solar arrays (blue photovoltaic panels extending along +/- Z)
    for z_sign in (-1.0, 1.0):
        z0, z1 = z_sign * 2.0, z_sign * 14.5
        panel = [[
            (-4.2, -2.2, z0), (-1.8, -2.2, z0), (-1.8, -2.2, z1), (-4.2, -2.2, z1)
        ], [
            (-4.2,  2.2, z0), (-1.8,  2.2, z0), (-1.8,  2.2, z1), (-4.2,  2.2, z1)
        ]]
        poly = Poly3DCollection(panel, facecolor="#2b59c3", edgecolor="#1d3557", alpha=0.82, lw=1.0)
        ax.add_collection3d(poly)
    ax.scatter([0.0], [0.0], [0.0], color="#33b149", edgecolor="black", s=90, zorder=10, label="Docking Port")

    # Dynamic elements: chaser, history, horizon, thrust vector
    hist_line, = ax.plot([], [], [], color="#1f77b4", lw=2.4, label="Chaser Path")
    pred_line, = ax.plot([], [], [], color="#454653", ls="--", lw=1.8, alpha=0.9, label="Predicted Horizon")
    chaser_pt, = ax.plot([], [], [], "o", color="#ee6c4d", markeredgecolor="black", markersize=10, zorder=12, label="Chaser Spacecraft")
    thrust_line, = ax.plot([], [], [], color="#f77f00", lw=3.0, zorder=11, label="RCS Thrust Vector")

    hud = ax.text2D(
        0.02, 0.97, "", transform=ax.transAxes, fontsize=10.5, fontweight="bold",
        family="monospace", verticalalignment="top", zorder=100,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#293241", alpha=0.95),
    )
    ax.legend(loc="upper right", fontsize=8.8, frameon=True, facecolor="white", edgecolor="#293241", framealpha=0.95).set_zorder(99)

    # ---- Right: 5 stacked telemetry plots ----
    ax_r = fig.add_subplot(gs[0, 1])
    ax_v = fig.add_subplot(gs[1, 1], sharex=ax_r)
    ax_c = fig.add_subplot(gs[2, 1], sharex=ax_r)
    ax_u = fig.add_subplot(gs[3, 1], sharex=ax_r)
    ax_f = fig.add_subplot(gs[4, 1], sharex=ax_r)

    ax_r.set_title(f"States, Constraints & Solver Frequency (N = {N})", fontsize=13, fontweight="bold")
    ax_r.plot(times, ry, lw=1.3, color="gray", alpha=0.3)
    ax_r.plot(times, lat_offset, lw=1.3, color="gray", alpha=0.25)
    ax_v.plot(times, closing_spd, lw=1.3, color="gray", alpha=0.3)
    ax_v.plot(times, rr_gate, color="red", ls="--", lw=1.5, alpha=0.75, label="LinearIneq Gate")
    ax_c.plot(times, los_deg, lw=1.3, color="gray", alpha=0.3)
    ax_c.axhline(LOS_DEG, color="red", ls="--", lw=1.4, alpha=0.75, label="20° SOC Limit")
    ax_u.plot(times, u_norm, lw=1.3, color="gray", alpha=0.3)
    ax_u.axhline(U_MAX_BALL, color="red", ls="--", lw=1.4, alpha=0.75, label="L2Ball Limit")
    ax_f.plot(times, freqs, lw=1.3, color="gray", alpha=0.3)

    ax_r.set_ylim(-2.0, 54.0)
    ax_v.set_ylim(-0.2, 2.8)
    ax_c.set_ylim(-1.0, 24.0)
    ax_u.set_ylim(-0.02, 0.27)
    f_med_ref = freqs[1:] if num_frames > 1 else freqs
    ax_f.set_ylim(0.0, max(float(np.max(f_med_ref)) * 1.18, 1000.0))

    for a, lbl in [
        (ax_r, "Range [m]"),
        (ax_v, "Close [m/s]"),
        (ax_c, "LOS [deg]"),
        (ax_u, "||u|| [m/s²]"),
        (ax_f, "Freq [Hz]"),
    ]:
        a.set_ylabel(lbl, fontsize=10.5)
        a.set_xlim(0.0, t_max)
        a.grid(True, linestyle="-", lw=1.0, alpha=0.3, color="#adb5bd")
    ax_f.set_xlabel("Time [s]", fontsize=10.5)

    lr_y, = ax_r.plot([], [], lw=2.2, color="#1f77b4", label="V-bar y")
    lr_l, = ax_r.plot([], [], lw=1.8, color="#d81b60", label="Lat √(x²+z²)")
    pr_y, = ax_r.plot([], [], "o", color="#1f77b4", ms=4.5)
    ax_r.legend(loc="upper right", fontsize=8.5, ncol=2)

    lv, = ax_v.plot([], [], lw=2.2, color="#2ca02c"); pv, = ax_v.plot([], [], "o", color="#2ca02c", ms=4.5)
    ax_v.legend(loc="upper right", fontsize=8.5)

    lc, = ax_c.plot([], [], lw=2.2, color="#9467bd"); pc, = ax_c.plot([], [], "o", color="#9467bd", ms=4.5)
    ax_c.legend(loc="center right", fontsize=8.5)

    lu, = ax_u.plot([], [], lw=2.2, color="#ee6c4d"); pu, = ax_u.plot([], [], "o", color="#ee6c4d", ms=4.5)
    ax_u.legend(loc="center right", fontsize=8.5)

    lf, = ax_f.plot([], [], lw=2.0, color="#8c564b"); pf, = ax_f.plot([], [], "o", color="#8c564b", ms=4.5)

    def draw_frame(i):
        t = times[i]
        # LVLH (ry -> X, rx -> Y, rz -> Z)
        hist_line.set_data_3d(ry[:i + 1], rx[:i + 1], rz[:i + 1])
        pred_line.set_data_3d(horizons[i, :, 1], horizons[i, :, 0], horizons[i, :, 2])
        chaser_pt.set_data_3d([ry[i]], [rx[i]], [rz[i]])

        # Draw thruster exhaust opposite thrust acceleration (visual plume)
        scale = 28.0
        thrust_line.set_data_3d(
            [ry[i], ry[i] - scale * uy[i]],
            [rx[i], rx[i] - scale * ux[i]],
            [rz[i], rz[i] - scale * uz[i]],
        )

        rng = float(np.linalg.norm([rx[i], ry[i], rz[i]]))
        spd = float(np.linalg.norm([vx[i], vy[i], vz[i]]))
        hud.set_text(
            f"Time  : {t:5.1f} s\n"
            f"Range : {rng:5.2f} m | Speed: {spd:4.2f} m/s\n"
            f"LOS   : {los_deg[i]:4.1f}° (≤ {LOS_DEG:.0f}°) | ||u||: {u_norm[i]:.2f}\n"
            f"Solver: {freqs[i]:,.0f} Hz (med {med_hz:,.0f} Hz)"
        )

        tt = times[:i + 1]
        lr_y.set_data(tt, ry[:i + 1]); lr_l.set_data(tt, lat_offset[:i + 1]); pr_y.set_data([t], [ry[i]])
        lv.set_data(tt, closing_spd[:i + 1]); pv.set_data([t], [closing_spd[i]])
        lc.set_data(tt, los_deg[:i + 1]); pc.set_data([t], [los_deg[i]])
        lu.set_data(tt, u_norm[:i + 1]); pu.set_data([t], [u_norm[i]])
        lf.set_data(tt, freqs[:i + 1]); pf.set_data([t], [freqs[i]])

    frame_ids = list(range(0, num_frames, 2))
    if show:
        from matplotlib.animation import FuncAnimation
        anim = FuncAnimation(fig, draw_frame, frames=frame_ids, interval=1000.0 / 12, repeat=True)  # noqa: F841
        plt.show()
        return
    os.makedirs(os.path.dirname(os.path.abspath(gif_path)), exist_ok=True)
    save_clean_gif(fig, draw_frame, frame_ids, gif_path, fps=12)
    plt.close(fig)
    print(f"Saved 3D orbital docking animation to {gif_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--gif", default=None, help="write an animation to this path")
    ap.add_argument("--show", action="store_true", help="play the animation in a window instead of saving it")
    ap.add_argument("--no-checks", action="store_true", help="testing: run the full time with no failure checks or assertions")
    ap.add_argument("--sqp-tol", type=float, default=0.0, help="outer SQP early-exit tolerance on max relative trajectory step (0: off)")
    args = ap.parse_args()
    out = run_orbital_docking(checks=not args.no_checks, sqp_tol=args.sqp_tol)
    if args.gif or args.show:
        render_gif(args.gif, *out, show=args.show)


if __name__ == "__main__":
    main()
