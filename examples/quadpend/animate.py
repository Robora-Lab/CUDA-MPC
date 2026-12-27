#!/usr/bin/env python3
# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/BabakAkbari/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License with Citation Requirement (see LICENSE). Any public work that uses
# this code must cite: B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive
# Control," arXiv:2608.03051, 2026.

"""Animation script for 3D Quadrotor + Inverted Pendulum (CUDA MPC).
Unified 2-column layout: 3D quadrotor + pendulum on the left, 5 stacked state/control/frequency plots on the right.
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd
import matplotlib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
from gif_utils import save_clean_gif
from timing_utils import median_solve_hz


def parse_args():
    p = argparse.ArgumentParser(description="Animate CUDA MPC Quadrotor + Inverted Pendulum (3D + Telemetry)")
    p.add_argument("--log-dir", default="logs/quadpend", help="Directory containing quadpend_log.csv & quadpend_horizon_log.csv")
    p.add_argument("--output", default="media/quadpend.gif", help="Output GIF path")
    p.add_argument("--fps", type=int, default=20, help="Output GIF FPS")
    p.add_argument("--stride", type=int, default=3, help="Frame stride (default: 3)")
    p.add_argument("--dpi", type=int, default=100, help="Figure DPI")
    p.add_argument("--show", action="store_true", help="Display interactive window")
    return p.parse_args()


def quat_to_rotmat(qw, qx, qy, qz):
    n = np.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if n > 1e-8:
        qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw),     2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw),     1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw),     2 * (qy * qz + qx * qw),     1 - 2 * (qx * qx + qy * qy)],
    ])


def main():
    args = parse_args()
    if not args.show:
        matplotlib.use("Agg")

    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    import matplotlib.animation as animation
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    horizon_csv = os.path.join(args.log_dir, "quadpend_horizon_log.csv")
    ctrl_csv = os.path.join(args.log_dir, "quadpend_log.csv")
    df_horizon = pd.read_csv(horizon_csv)
    df_ctrl = pd.read_csv(ctrl_csv) if os.path.exists(ctrl_csv) else None

    num_frames = len(df_horizon) if df_ctrl is None else min(len(df_horizon), len(df_ctrl))
    df_horizon = df_horizon.iloc[:num_frames].reset_index(drop=True)
    if df_ctrl is not None:
        df_ctrl = df_ctrl.iloc[:num_frames].reset_index(drop=True)

    arm_length = 0.15
    pendulum_L = 0.50

    x_cols = [c for c in df_horizon.columns if c.startswith("x_") and c[2:].isdigit()]
    K_NODES = len(x_cols)
    N = K_NODES - 1

    time_vals = df_horizon["time"].to_numpy()
    t_max = float(time_vals[-1])
    if df_ctrl is not None and "freq_hz" in df_ctrl.columns:
        freq_actual = df_ctrl["freq_hz"].to_numpy()
    elif df_ctrl is not None and "solve_ms" in df_ctrl.columns:
        freq_actual = 1000.0 / np.maximum(df_ctrl["solve_ms"].to_numpy(), 1e-6)
    else:
        freq_actual = np.zeros(num_frames)
    med_freq = median_solve_hz(freq_hz=freq_actual)

    thrust = df_ctrl["thrust"].to_numpy() if (df_ctrl is not None and "thrust" in df_ctrl.columns) else np.zeros(num_frames)
    taux = df_ctrl["taux"].to_numpy() if (df_ctrl is not None and "taux" in df_ctrl.columns) else np.zeros(num_frames)
    tauy = df_ctrl["tauy"].to_numpy() if (df_ctrl is not None and "tauy" in df_ctrl.columns) else np.zeros(num_frames)
    tauz = df_ctrl["tauz"].to_numpy() if (df_ctrl is not None and "tauz" in df_ctrl.columns) else np.zeros(num_frames)

    # Convert NED (x=N, y=E, z=D) -> ENU (X=E, Y=N, Z=-D)
    hx_mat = df_horizon[[f"y_{k}" for k in range(K_NODES)]].to_numpy()
    hy_mat = df_horizon[[f"x_{k}" for k in range(K_NODES)]].to_numpy()
    hz_mat = -df_horizon[[f"z_{k}" for k in range(K_NODES)]].to_numpy()
    rx_mat = df_horizon[[f"rx_{k}" for k in range(K_NODES)]].to_numpy()
    ry_mat = df_horizon[[f"ry_{k}" for k in range(K_NODES)]].to_numpy()

    x_actual = hx_mat[:, 0]
    y_actual = hy_mat[:, 0]
    z_actual = hz_mat[:, 0]
    rx_actual = rx_mat[:, 0]
    ry_actual = ry_mat[:, 0]
    qw = df_horizon["qw_0"].to_numpy()
    qx = df_horizon["qx_0"].to_numpy()
    qy = df_horizon["qy_0"].to_numpy()
    qz = df_horizon["qz_0"].to_numpy()

    pend_r = np.clip(np.sqrt(rx_actual**2 + ry_actual**2), 0.0, pendulum_L)
    angle_deg = np.degrees(np.arcsin(pend_r / pendulum_L))

    state_errors = np.sqrt(x_actual**2 + y_actual**2 + z_actual**2 + rx_actual**2 + ry_actual**2)
    eval_rmse = float(np.sqrt(np.mean(state_errors**2)))

    frame_indices = list(range(0, num_frames, max(1, args.stride)))
    if frame_indices[-1] != num_frames - 1:
        frame_indices.append(num_frames - 1)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig = plt.figure(figsize=(14.5, 9.0), dpi=args.dpi)
    fig.patch.set_facecolor("#ffffff")
    gs = gridspec.GridSpec(5, 2, width_ratios=[1.35, 1.0], wspace=0.30, hspace=0.45,
                           left=0.01, right=0.97, top=0.93, bottom=0.07)

    # ---- Left: 3D Quadrotor + Inverted Pendulum ----
    ax_3d = fig.add_subplot(gs[:, 0], projection="3d")
    ax_3d.set_facecolor("#ffffff")
    for axis in (ax_3d.xaxis, ax_3d.yaxis, ax_3d.zaxis):
        axis.set_pane_color((0.97, 0.98, 0.99, 1.0))

    ax_3d.set_title("CUDA MPC: Quadrotor + Inverted Pendulum", fontsize=13.5, pad=10, fontweight="bold", color="#111111")
    ax_3d.set_xlabel("East [m]", fontsize=10.5, labelpad=8)
    ax_3d.set_ylabel("North [m]", fontsize=10.5, labelpad=8)
    ax_3d.set_zlabel("Altitude [m]", fontsize=10.5, labelpad=8)
    ax_3d.tick_params(axis="both", which="major", labelsize=9.5)

    xy_span = max(0.65, float(max(np.abs(x_actual).max(), np.abs(y_actual).max()) + 0.35))
    z_floor = min(-0.25, float(z_actual.min() - 0.15))
    z_ceil = max(0.75, float(z_actual.max() + pendulum_L + 0.15))
    ax_3d.set_xlim(-xy_span, xy_span)
    ax_3d.set_ylim(-xy_span, xy_span)
    ax_3d.set_zlim(z_floor, z_ceil)
    ax_3d.view_init(elev=22, azim=-40)
    ax_3d.set_box_aspect(None, zoom=1.08)  # fill the left panel instead of leaving a wide white margin

    shadow_line, = ax_3d.plot([], [], [], "-", color="#cccccc", lw=2.0, alpha=0.65)
    traj_line, = ax_3d.plot([], [], [], "-", color="#1f77b4", lw=2.0, alpha=0.8, label="Quadrotor Path")
    pred_line, = ax_3d.plot([], [], [], "--", color="#d62728", lw=2.0, alpha=0.85, label="Predicted Horizon")
    ax_3d.plot([0], [0], [0], "X", color="#33b149", markersize=10, alpha=0.95, label="Target")

    arm1_line, = ax_3d.plot([], [], [], "-", color="#333333", lw=4.6)
    arm2_line, = ax_3d.plot([], [], [], "-", color="#333333", lw=4.6)
    rotors, = ax_3d.plot([], [], [], "o", color="#1f77b4", markersize=9, alpha=0.95)
    drone_center, = ax_3d.plot([], [], [], "o", color="black", markersize=8)

    pend_rod, = ax_3d.plot([], [], [], "-", color="#000000", lw=3.6)
    pend_mass, = ax_3d.plot([], [], [], "o", color="#ee6c4d", markersize=14, markeredgecolor="black", markeredgewidth=1.2)
    pred_pend_line, = ax_3d.plot([], [], [], ":", color="#ee6c4d", lw=1.8, alpha=0.8, label="Pole Horizon")

    box_props = dict(boxstyle="round,pad=0.45", facecolor="#ffffff", edgecolor="#293241", alpha=0.95, lw=1.0)
    time_text = ax_3d.text2D(
        0.02, 0.97, "", transform=ax_3d.transAxes, fontsize=10.2, fontweight="bold",
        family="monospace", verticalalignment="top", bbox=box_props, color="#111111", zorder=100,
    )
    leg = ax_3d.legend(loc="upper right", fontsize=8.8, frameon=True, facecolor="white", edgecolor="#293241", framealpha=0.95)
    leg.set_zorder(99)

    # ---- Right: 5 stacked telemetry plots ----
    ax_pos = fig.add_subplot(gs[0, 1])
    ax_ang = fig.add_subplot(gs[1, 1], sharex=ax_pos)
    ax_thr = fig.add_subplot(gs[2, 1], sharex=ax_pos)
    ax_tau = fig.add_subplot(gs[3, 1], sharex=ax_pos)
    ax_frq = fig.add_subplot(gs[4, 1], sharex=ax_pos)

    ax_pos.set_title(f"States, Controls & Solver Frequency (N = {N})", fontsize=13, fontweight="bold")
    for arr in (x_actual, y_actual, z_actual):
        ax_pos.plot(time_vals, arr, lw=1.2, color="gray", alpha=0.28)
    ax_ang.plot(time_vals, angle_deg, lw=1.3, color="gray", alpha=0.3)
    ax_thr.plot(time_vals, thrust, lw=1.3, color="gray", alpha=0.3)
    for arr in (taux, tauy, tauz):
        ax_tau.plot(time_vals, arr, lw=1.2, color="gray", alpha=0.28)
    ax_frq.plot(time_vals, freq_actual, lw=1.3, color="gray", alpha=0.3)

    ax_pos.axhline(0.0, color="black", ls="--", alpha=0.4)
    ax_ang.axhline(0.0, color="black", ls="--", alpha=0.4)
    ax_tau.axhline(0.0, color="black", ls="--", alpha=0.4)

    def pad_lim(a, vals, p=0.14):
        lo, hi = float(np.min(vals)), float(np.max(vals))
        r = max(hi - lo, 0.1)
        a.set_ylim(lo - p * r, hi + p * r)

    pad_lim(ax_pos, np.concatenate([x_actual, y_actual, z_actual]))
    ax_ang.set_ylim(-1.0, max(float(np.max(angle_deg)) * 1.18, 5.0))
    pad_lim(ax_thr, thrust, 0.18)
    pad_lim(ax_tau, np.concatenate([taux, tauy, tauz]), 0.18)
    f_ref = freq_actual[1:] if num_frames > 1 else freq_actual
    ax_frq.set_ylim(0.0, max(float(np.max(f_ref)) * 1.18, 500.0))

    for a, lbl in [
        (ax_pos, "Pos [m]"),
        (ax_ang, "Pole [deg]"),
        (ax_thr, "Thrust [N]"),
        (ax_tau, "Torque [N·m]"),
        (ax_frq, "Freq [Hz]"),
    ]:
        a.set_ylabel(lbl, fontsize=10.5)
        a.set_xlim(0.0, t_max)
        a.grid(True, linestyle="-", lw=1.0, alpha=0.3, color="#adb5bd")
    ax_frq.set_xlabel("Time [s]", fontsize=10.5)

    lx, = ax_pos.plot([], [], lw=2.0, color="#1f77b4", label="East")
    ly, = ax_pos.plot([], [], lw=2.0, color="#d81b60", label="North")
    lz, = ax_pos.plot([], [], lw=2.0, color="#2ca02c", label="Alt")
    ax_pos.legend(loc="upper right", fontsize=8.2, ncol=3)

    la, = ax_ang.plot([], [], lw=2.2, color="#ee6c4d"); pa, = ax_ang.plot([], [], "o", color="#ee6c4d", ms=4.5)
    lt, = ax_thr.plot([], [], lw=2.2, color="#9467bd"); pt, = ax_thr.plot([], [], "o", color="#9467bd", ms=4.5)

    ltx, = ax_tau.plot([], [], lw=1.8, color="#1f77b4", label="τx")
    lty, = ax_tau.plot([], [], lw=1.8, color="#d81b60", label="τy")
    ltz, = ax_tau.plot([], [], lw=1.8, color="#2ca02c", label="τz")
    ax_tau.legend(loc="upper right", fontsize=8.2, ncol=3)

    lf, = ax_frq.plot([], [], lw=2.0, color="#8c564b"); pf, = ax_frq.plot([], [], "o", color="#8c564b", ms=4.5)

    offset_fr_bl = np.array([[arm_length, arm_length, 0.0], [-arm_length, -arm_length, 0.0]])
    offset_fl_br = np.array([[arm_length, -arm_length, 0.0], [-arm_length, arm_length, 0.0]])

    def animate(i):
        t = time_vals[i]
        xc, yc, zc = x_actual[i], y_actual[i], z_actual[i]

        traj_line.set_data_3d(x_actual[: i + 1], y_actual[: i + 1], z_actual[: i + 1])
        shadow_line.set_data_3d(x_actual[: i + 1], y_actual[: i + 1], np.full(i + 1, z_floor))

        Rmat = quat_to_rotmat(qw[i], qx[i], qy[i], qz[i])
        rot_fr_bl = offset_fr_bl @ Rmat.T
        rot_fl_br = offset_fl_br @ Rmat.T

        a1x, a1y, a1z = xc + rot_fr_bl[:, 1], yc + rot_fr_bl[:, 0], zc - rot_fr_bl[:, 2]
        a2x, a2y, a2z = xc + rot_fl_br[:, 1], yc + rot_fl_br[:, 0], zc - rot_fl_br[:, 2]
        arm1_line.set_data_3d(a1x, a1y, a1z)
        arm2_line.set_data_3d(a2x, a2y, a2z)
        rotors.set_data_3d([a1x[0], a1x[1], a2x[0], a2x[1]], [a1y[0], a1y[1], a2y[0], a2y[1]], [a1z[0], a1z[1], a2z[0], a2z[1]])
        drone_center.set_data_3d([xc], [yc], [zc])

        rx_c, ry_c = rx_actual[i], ry_actual[i]
        zp_c = np.sqrt(max(1e-6, pendulum_L**2 - rx_c**2 - ry_c**2))
        pm_x, pm_y, pm_z = xc + ry_c, yc + rx_c, zc + zp_c
        pend_rod.set_data_3d([xc, pm_x], [yc, pm_y], [zc, pm_z])
        pend_mass.set_data_3d([pm_x], [pm_y], [pm_z])

        hx, hy, hz = hx_mat[i], hy_mat[i], hz_mat[i]
        prx, pry = rx_mat[i], ry_mat[i]
        pzp = np.sqrt(np.maximum(1e-6, pendulum_L**2 - prx**2 - pry**2))
        pred_line.set_data_3d(hx, hy, hz)
        pred_pend_line.set_data_3d(hx + pry, hy + prx, hz + pzp)

        time_text.set_text(
            f"Time  : {t:5.2f} s | Tilt: {angle_deg[i]:4.1f}°\n"
            f"Solver: {freq_actual[i]:,.0f} Hz (med {med_freq:,.0f} Hz)\n"
            f"RMSE  : {eval_rmse:.3f} m"
        )

        tt = time_vals[: i + 1]
        lx.set_data(tt, x_actual[: i + 1]); ly.set_data(tt, y_actual[: i + 1]); lz.set_data(tt, z_actual[: i + 1])
        la.set_data(tt, angle_deg[: i + 1]); pa.set_data([t], [angle_deg[i]])
        lt.set_data(tt, thrust[: i + 1]); pt.set_data([t], [thrust[i]])
        ltx.set_data(tt, taux[: i + 1]); lty.set_data(tt, tauy[: i + 1]); ltz.set_data(tt, tauz[: i + 1])
        lf.set_data(tt, freq_actual[: i + 1]); pf.set_data([t], [freq_actual[i]])
        return []

    if args.output:
        print(f"Saving quadpend 3D+telemetry animation ({len(frame_indices)} frames @ {args.fps} FPS) -> {args.output}")
        save_clean_gif(fig, animate, frame_indices, args.output, fps=args.fps)

    if args.show:
        ani = animation.FuncAnimation(fig, animate, frames=frame_indices, blit=False, interval=1000 / args.fps)
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
