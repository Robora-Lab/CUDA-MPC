#!/usr/bin/env python3
# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/BabakAkbari/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License with Citation Requirement (see LICENSE). Any public work that uses
# this code must cite: B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive
# Control," arXiv:2608.03051, 2026.

"""Animation script for 3D Rocket Powered-Descent Soft Landing (CUDA MPC).
Unified 2-column layout:
  Left : 3D powered descent with glideslope cone, oriented rocket, exhaust plume, MPC horizon & HUD
  Right: 4 stacked traces (Cone Angles, Thrust Ball, Speed Ball, Solver Freq [Hz])
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd
import yaml
import matplotlib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
from gif_utils import save_clean_gif
from timing_utils import median_solve_hz


def parse_args():
    p = argparse.ArgumentParser(description="Animate CUDA MPC 3D Rocket Powered Descent")
    p.add_argument("--log-dir", default="logs/rocket", help="Directory containing rocket_log.csv & rocket_horizon_log.csv")
    p.add_argument("--config", default="examples/rocket/config.yaml", help="Path to rocket config.yaml")
    p.add_argument("--output", default="media/rocket.gif", help="Output GIF path")
    p.add_argument("--fps", type=int, default=15, help="Output GIF FPS")
    p.add_argument("--stride", type=int, default=1, help="Frame stride (default: 1)")
    p.add_argument("--dpi", type=int, default=100, help="Figure DPI")
    p.add_argument("--show", action="store_true", help="Display interactive window")
    return p.parse_args()


def set_padded_ylim(ax, data, pad=0.12, limits=None):
    d = data[1:] if len(data) > 1 else data
    d_min, d_max = float(np.min(d)), float(np.max(d))
    if limits:
        d_min = min(d_min, limits[0])
        d_max = max(d_max, limits[1])
    rng = (d_max - d_min) if (d_max - d_min) > 1e-6 else 1.0
    ax.set_ylim(d_min - pad * rng, d_max + pad * rng)


def main():
    args = parse_args()
    if not args.show:
        matplotlib.use("Agg")

    import matplotlib.pyplot as plt
    import matplotlib.animation as animation
    import matplotlib.gridspec as gridspec
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    gs_lim, tilt_lim, t_min_z, t_max_lim, v_max_lim = 55.0, 25.0, 3.0, 16.0, 18.0
    if os.path.exists(args.config):
        with open(args.config, "r") as f:
            cfg = yaml.safe_load(f) or {}
        gs_lim = float(cfg.get("glideslope_deg", gs_lim))
        tilt_lim = float(cfg.get("tilt_max_deg", tilt_lim))
        t_min_z = float(cfg.get("thrust_min_z", t_min_z))
        t_max_lim = float(cfg.get("thrust_max", t_max_lim))
        v_max_lim = float(cfg.get("v_max", v_max_lim))

    df_ctrl = pd.read_csv(os.path.join(args.log_dir, "rocket_log.csv"))
    df_h = pd.read_csv(os.path.join(args.log_dir, "rocket_horizon_log.csv"))

    num_frames = min(len(df_ctrl), len(df_h))
    df_ctrl = df_ctrl.iloc[:num_frames].reset_index(drop=True)
    df_h = df_h.iloc[:num_frames].reset_index(drop=True)

    px_cols = [c for c in df_h.columns if c.startswith("px_") and c[3:].isdigit()]
    K_NODES = len(px_cols)
    N = K_NODES - 1

    times = df_ctrl["time"].to_numpy()
    t_max = float(times[-1])
    px = df_ctrl["px"].to_numpy()
    py = df_ctrl["py"].to_numpy()
    pz = df_ctrl["pz"].to_numpy()
    vx = df_ctrl["vx"].to_numpy()
    vy = df_ctrl["vy"].to_numpy()
    vz = df_ctrl["vz"].to_numpy()
    Tx = df_ctrl["Tx"].to_numpy()
    Ty = df_ctrl["Ty"].to_numpy()
    Tz = df_ctrl["Tz"].to_numpy()
    freq_actual = df_ctrl["freq_hz"].to_numpy() if "freq_hz" in df_ctrl.columns else 1000.0 / np.maximum(df_ctrl["solve_ms"].to_numpy(), 1e-6)
    med_freq = median_solve_hz(freq_hz=freq_actual)

    hx_mat = df_h[[f"px_{k}" for k in range(K_NODES)]].to_numpy()
    hy_mat = df_h[[f"py_{k}" for k in range(K_NODES)]].to_numpy()
    hz_mat = df_h[[f"pz_{k}" for k in range(K_NODES)]].to_numpy()

    thrust_mag = np.sqrt(Tx**2 + Ty**2 + Tz**2)
    speed_mag = np.sqrt(vx**2 + vy**2 + vz**2)
    tilt_deg = np.degrees(np.arctan2(np.hypot(Tx, Ty), np.maximum(Tz, 1e-6)))
    gs_deg = np.where(pz > 0.5, np.degrees(np.arctan2(np.hypot(px, py), pz)), 0.0)

    frame_indices = list(range(0, num_frames, max(1, args.stride)))
    if frame_indices[-1] != num_frames - 1:
        frame_indices.append(num_frames - 1)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig = plt.figure(figsize=(14.5, 8.6), dpi=args.dpi, facecolor="#ffffff")
    gs = gridspec.GridSpec(4, 2, width_ratios=[1.3, 1.0], wspace=0.30, hspace=0.40,
                           left=0.03, right=0.98, top=0.94, bottom=0.07)

    # Left: 3D Rocket Powered Descent
    ax_3d = fig.add_subplot(gs[:, 0], projection="3d")
    ax_3d.set_facecolor("white")
    for axis in (ax_3d.xaxis, ax_3d.yaxis, ax_3d.zaxis):
        axis.set_pane_color((1.0, 1.0, 1.0, 1.0))
        axis._axinfo["grid"]["color"] = "#e0e0e0"

    ax_3d.set_title("CUDA MPC: 3D Rocket Powered Descent", fontsize=14, fontweight="bold", color="#111111", pad=10)
    ax_3d.set_xlabel("East X [m]", fontsize=11, labelpad=6)
    ax_3d.set_ylabel("North Y [m]", fontsize=11, labelpad=6)
    ax_3d.set_zlabel("Altitude Z [m]", fontsize=11, labelpad=6)
    span = 1.05 * max(np.abs(px).max(), np.abs(py).max(), 10.0)   # scene sized to the trajectory
    ax_3d.set_xlim(-span, span)
    ax_3d.set_ylim(-span, span)
    ax_3d.set_zlim(0.0, 1.05 * pz.max())
    ax_3d.view_init(elev=22, azim=-48)
    ax_3d.set_box_aspect((1.0, 1.0, 0.85), zoom=1.12)   # fill the panel: the scene, not empty axes

    # Glideslope cone (the feasible positions are inside it): translucent surface + wireframe, cut
    # where its radius reaches the edge of the view
    z_cone = np.linspace(0.0, span / np.tan(np.radians(gs_lim)), 10)
    ang_cone = np.linspace(0.0, 2.0 * np.pi, 32)
    Z_c, A_c = np.meshgrid(z_cone, ang_cone)
    R_c = np.tan(np.radians(gs_lim)) * Z_c
    ax_3d.plot_surface(R_c * np.cos(A_c), R_c * np.sin(A_c), Z_c, color="#2a9d8f", alpha=0.12, linewidth=0,
                       shade=False)
    ax_3d.plot_wireframe(
        R_c * np.cos(A_c), R_c * np.sin(A_c), Z_c,
        color="#2a9d8f", alpha=0.45, lw=0.9, rstride=2, cstride=2, label=f"Glideslope Cone ({gs_lim:.0f}°)"
    )

    # Landing pad circle & bullseye at origin
    pad_a = np.linspace(0, 2 * np.pi, 40)
    ax_3d.plot(5.0 * np.cos(pad_a), 5.0 * np.sin(pad_a), np.zeros_like(pad_a), "-", color="#2ca02c", lw=2.0, alpha=0.8)
    ax_3d.plot([0], [0], [0], "X", color="#2ca02c", markersize=10, label="Landing Pad")

    shadow_line, = ax_3d.plot([], [], [], "-", color="#cccccc", lw=1.8, alpha=0.7)
    traj_line, = ax_3d.plot([], [], [], "-", color="#1f77b4", lw=2.2, label="Descent Trajectory")
    pred_line, = ax_3d.plot([], [], [], "--", color="#d62728", lw=2.0, alpha=0.85, label=f"MPC Horizon (N={N})")

    rocket_body, = ax_3d.plot([], [], [], "-", color="#28396c", lw=9.0, solid_capstyle="round", label="Rocket Body")
    rocket_nose, = ax_3d.plot([], [], [], "o", color="#e63946", markersize=10)
    nozzle, = ax_3d.plot([], [], [], "o", color="#212529", markersize=7)
    flame_line, = ax_3d.plot([], [], [], "-", color="#ff7f0e", lw=8.0, alpha=0.95, solid_capstyle="round",
                             label="Exhaust Plume (-thrust)")

    time_text = ax_3d.text2D(
        0.03, 0.96, "", transform=ax_3d.transAxes, fontsize=10, family="monospace",
        verticalalignment="top", zorder=100,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#ffffff", edgecolor="#888888", alpha=0.95),
    )
    leg = ax_3d.legend(loc="upper right", fontsize=9.2, frameon=True, facecolor="white", edgecolor="#333333", framealpha=0.95)
    leg.set_zorder(90)

    # Right: 4 stacked constraint & solver frequency panels
    ax_ang = fig.add_subplot(gs[0, 1])
    ax_thr = fig.add_subplot(gs[1, 1], sharex=ax_ang)
    ax_spd = fig.add_subplot(gs[2, 1], sharex=ax_ang)
    ax_freq = fig.add_subplot(gs[3, 1], sharex=ax_ang)
    axes_r = [ax_ang, ax_thr, ax_spd, ax_freq]

    ax_ang.plot(times, tilt_deg, lw=1.3, color="#d81b60", alpha=0.25)
    ax_ang.plot(times, gs_deg, lw=1.3, color="#2a9d8f", alpha=0.25)
    ax_thr.step(times, thrust_mag, where="post", lw=1.3, color="gray", alpha=0.3)
    ax_spd.plot(times, speed_mag, lw=1.3, color="gray", alpha=0.3)
    ax_freq.plot(times, freq_actual, lw=1.3, color="gray", alpha=0.3)

    ax_ang.set_title(f"Constraints & Solver Frequency (N = {N})", fontsize=13.5, fontweight="bold", color="#111111")
    ax_ang.set_ylabel("Angle [deg]", fontsize=10.5)
    ax_thr.set_ylabel("Thrust [m/s²]", fontsize=10.5)
    ax_spd.set_ylabel("Speed [m/s]", fontsize=10.5)
    ax_freq.set_ylabel("Freq [Hz]", fontsize=10.5)
    ax_freq.set_xlabel("Time [s]", fontsize=11)

    ax_ang.axhline(tilt_lim, color="#d81b60", linestyle="--", alpha=0.65, lw=1.3, label=f"Tilt Cone ({tilt_lim:.0f}°)")
    ax_ang.axhline(gs_lim, color="#2a9d8f", linestyle="--", alpha=0.65, lw=1.3, label=f"Glideslope ({gs_lim:.0f}°)")
    ax_thr.axhline(t_max_lim, color="red", linestyle="--", alpha=0.65, lw=1.3, label=f"L2 Ball ({t_max_lim:.0f})")
    ax_thr.axhline(t_min_z, color="black", linestyle=":", alpha=0.55, lw=1.2, label=f"Min Tz ({t_min_z:.0f})")
    ax_spd.axhline(v_max_lim, color="red", linestyle="--", alpha=0.65, lw=1.3, label=f"Speed Ball ({v_max_lim:.0f})")
    ax_freq.axhline(med_freq, color="#2ca02c", linestyle="--", alpha=0.65, lw=1.2, label=f"Median: {med_freq:,.0f} Hz")

    set_padded_ylim(ax_ang, np.concatenate([tilt_deg, gs_deg]), limits=(0.0, gs_lim + 3.0))
    set_padded_ylim(ax_thr, thrust_mag, limits=(0.0, t_max_lim + 1.5))
    set_padded_ylim(ax_spd, speed_mag, limits=(0.0, v_max_lim + 1.5))
    set_padded_ylim(ax_freq, freq_actual, pad=0.2)

    for ax in axes_r:
        ax.set_xlim(0.0, t_max)
        ax.grid(True, linestyle="-", lw=1.0, alpha=0.3, color="#adb5bd")
        ax.tick_params(axis="both", which="major", labelsize=9.5)

    l_tilt, = ax_ang.plot([], [], lw=2.2, color="#d81b60", label="Tilt")
    l_gs, = ax_ang.plot([], [], lw=2.2, color="#2a9d8f", label="Glideslope")
    pt_tilt, = ax_ang.plot([], [], "o", color="#d81b60", markersize=5)
    pt_gs, = ax_ang.plot([], [], "o", color="#2a9d8f", markersize=5)
    ax_ang.legend(loc="upper right", fontsize=8.0, ncol=2)

    l_thr, = ax_thr.plot([], [], drawstyle="steps-post", lw=2.2, color="#ff7f0e")
    pt_thr, = ax_thr.plot([], [], "o", color="#ff7f0e", markersize=5)
    ax_thr.legend(loc="lower right", fontsize=8.5, ncol=2)

    l_spd, = ax_spd.plot([], [], lw=2.2, color="#9467bd")
    pt_spd, = ax_spd.plot([], [], "o", color="#9467bd", markersize=5)
    ax_spd.legend(loc="upper right", fontsize=8.5)

    l_freq, = ax_freq.plot([], [], lw=2.0, color="#2ca02c")
    pt_freq, = ax_freq.plot([], [], "o", color="#2ca02c", markersize=5)
    ax_freq.legend(loc="lower right", fontsize=9.0)

    rocket_len = 0.22 * span
    plume_scale = 1.2 * rocket_len / t_max_lim   # plume length ~ |u|: 1.2 rocket lengths at full thrust

    def animate(i):
        t_cur = times[i]
        xc, yc, zc = px[i], py[i], pz[i]

        traj_line.set_data(px[: i + 1], py[: i + 1])
        traj_line.set_3d_properties(pz[: i + 1])
        shadow_line.set_data(px[: i + 1], py[: i + 1])
        shadow_line.set_3d_properties(np.zeros(i + 1))

        pred_line.set_data(hx_mat[i], hy_mat[i])
        pred_line.set_3d_properties(hz_mat[i])

        # Rocket axis aligned with thrust vector u = [Tx, Ty, Tz]
        tm = max(thrust_mag[i], 1e-4)
        ux, uy, uz = Tx[i] / tm, Ty[i] / tm, Tz[i] / tm
        top_x, top_y, top_z = xc + rocket_len * ux, yc + rocket_len * uy, zc + rocket_len * uz
        rocket_body.set_data([xc, top_x], [yc, top_y])
        rocket_body.set_3d_properties([zc, top_z])
        rocket_nose.set_data([top_x], [top_y])
        rocket_nose.set_3d_properties([top_z])
        nozzle.set_data([xc], [yc])
        nozzle.set_3d_properties([zc])

        # Exhaust plume leaves the nozzle opposite to the thrust vector (down), length ~ thrust magnitude
        plume_len = plume_scale * tm
        flame_line.set_data([xc, xc - plume_len * ux], [yc, yc - plume_len * uy])
        flame_line.set_3d_properties([zc, max(0.0, zc - plume_len * uz)])

        time_text.set_text(
            f"Time  : {t_cur:5.1f} s  |  Alt  : {zc:5.1f} m\n"
            f"Speed : {speed_mag[i]:5.1f} m/s|  Tilt : {tilt_deg[i]:4.1f} deg\n"
            f"Solver: {freq_actual[i]:,.0f} Hz |  Med  : {med_freq:,.0f} Hz"
        )

        t_arr = times[: i + 1]
        l_tilt.set_data(t_arr, tilt_deg[: i + 1])
        l_gs.set_data(t_arr, gs_deg[: i + 1])
        pt_tilt.set_data([t_cur], [tilt_deg[i]])
        pt_gs.set_data([t_cur], [gs_deg[i]])
        l_thr.set_data(t_arr, thrust_mag[: i + 1])
        pt_thr.set_data([t_cur], [thrust_mag[i]])
        l_spd.set_data(t_arr, speed_mag[: i + 1])
        pt_spd.set_data([t_cur], [speed_mag[i]])
        l_freq.set_data(t_arr, freq_actual[: i + 1])
        pt_freq.set_data([t_cur], [freq_actual[i]])
        return []

    if args.output:
        print(f"Saving rocket animation ({len(frame_indices)} frames @ {args.fps} FPS) -> {args.output}")
        save_clean_gif(fig, animate, frame_indices, args.output, fps=args.fps)

    if args.show:
        ani = animation.FuncAnimation(fig, animate, frames=frame_indices, blit=False, interval=1000 / args.fps)
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()

