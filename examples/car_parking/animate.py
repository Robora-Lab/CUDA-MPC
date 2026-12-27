#!/usr/bin/env python3
# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/BabakAkbari/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License with Citation Requirement (see LICENSE). Any public work that uses
# this code must cite: B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive
# Control," arXiv:2608.03051, 2026.

"""Animation script for Kinematic Bicycle Car Parking with OBCA (CUDA MPC).
Adapted from bicycle_ws/plot_mpc.py (2-column animation + x/y/vel/steer/freq plots).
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

WHEEL_LEN = 0.6
WHEEL_WIDTH = 0.2
WHEEL_BASE = 2.5


def parse_args():
    p = argparse.ArgumentParser(description="Animate CUDA MPC Car Parking (OBCA)")
    p.add_argument("--log-dir", default="logs/car_parking", help="Directory containing car_parking_log.csv & car_parking_horizon_log.csv")
    p.add_argument("--config", default="examples/car_parking/config.yaml", help="Path to config.yaml")
    p.add_argument("--output", default="media/car_parking.gif", help="Output GIF path")
    p.add_argument("--fps", type=int, default=15, help="Output GIF FPS")
    p.add_argument("--stride", type=int, default=1, help="Frame stride (default: 1)")
    p.add_argument("--dpi", type=int, default=100, help="Figure DPI")
    p.add_argument("--show", action="store_true", help="Display interactive window")
    p.add_argument("--title", default="CUDA MPC: Car Parking (OBCA)", help="Title of the parking view")
    return p.parse_args()


def obstacle_polygon(x0, x1, y0, y1, theta=0.0):
    """Corners of the box [x0, x1] x [y0, y1] rotated by theta (rad, CCW) about its center,
    matching OBCAConstraint's obs_min / obs_max / obs_theta."""
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    hx, hy = 0.5 * (x1 - x0), 0.5 * (y1 - y0)
    c, s = np.cos(theta), np.sin(theta)
    local = np.array([[hx, hy], [-hx, hy], [-hx, -hy], [hx, -hy]])
    return local @ np.array([[c, s], [-s, c]]) + np.array([cx, cy])


def get_wheel_poly(x, y, theta, steer=0.0):
    w_corners = np.array([
        [WHEEL_LEN / 2, WHEEL_WIDTH / 2],
        [WHEEL_LEN / 2, -WHEEL_WIDTH / 2],
        [-WHEEL_LEN / 2, -WHEEL_WIDTH / 2],
        [-WHEEL_LEN / 2, WHEEL_WIDTH / 2],
    ])
    ang = theta + steer
    c, s = np.cos(ang), np.sin(ang)
    rot = np.array([[c, -s], [s, c]])
    return (w_corners @ rot.T) + np.array([x, y])


def get_vehicle_corners(x, y, theta, l_f, l_r, w_car):
    corners_local = np.array([
        [l_f, w_car / 2],
        [l_f, -w_car / 2],
        [-l_r, -w_car / 2],
        [-l_r, w_car / 2],
    ])
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, -s], [s, c]])
    return (corners_local @ rot.T) + np.array([x, y])


def set_padded_ylim(ax, data, pad=0.12, limits=None):
    if len(data) == 0:
        return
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
    import matplotlib.patches as patches
    import matplotlib.gridspec as gridspec

    l_f, l_r, w_car = 3.5, 1.0, 2.0
    obstacles = [(-2.0, 2.0, 1.5, 4.5), (-2.0, 2.0, -4.5, -1.5)]
    obs_theta = None
    target = [0.0, 0.0, 0.0]
    steer_lim = 0.6  # rad
    if os.path.exists(args.config):
        with open(args.config, "r") as f:
            cfg = yaml.safe_load(f) or {}
        if "car_geom" in cfg and len(cfg["car_geom"]) >= 3:
            l_f, l_r, w_car = cfg["car_geom"][:3]
        if "obs_min" in cfg and "obs_max" in cfg:
            omin, omax = cfg["obs_min"], cfg["obs_max"]
            obstacles = [(omin[2 * i], omax[2 * i], omin[2 * i + 1], omax[2 * i + 1]) for i in range(len(omin) // 2)]
        obs_theta = cfg.get("obs_theta")
        steer_lim = np.radians(float(cfg.get("steer_max_deg", np.degrees(steer_lim))))
        if cfg.get("target"):  # optional target pose [x, y, theta] (default: origin, heading 0)
            target = list(cfg["target"])
    if not obs_theta:
        obs_theta = [0.0] * len(obstacles)

    horizon_csv = os.path.join(args.log_dir, "car_parking_horizon_log.csv")
    state_csv = os.path.join(args.log_dir, "car_parking_log.csv")
    df_horizon = pd.read_csv(horizon_csv)
    df_state = pd.read_csv(state_csv)

    num_frames = min(len(df_horizon), len(df_state))
    df_horizon = df_horizon.iloc[:num_frames].reset_index(drop=True)
    df_state = df_state.iloc[:num_frames].reset_index(drop=True)

    x_cols = [c for c in df_horizon.columns if c.startswith("x_") and c[2:].isdigit()]
    K_NODES = len(x_cols)
    N = K_NODES - 1

    # Full horizon (no subsampling so tight turning cusps stay 100% smooth)
    x_mat = df_horizon[[f"x_{k}" for k in range(K_NODES)]].to_numpy()
    y_mat = df_horizon[[f"y_{k}" for k in range(K_NODES)]].to_numpy()
    th_mat = df_horizon[[f"theta_{k}" for k in range(K_NODES)]].to_numpy()

    time_vals = df_state["time"].to_numpy()
    t_max = float(time_vals[-1])
    x_actual = df_state["x"].to_numpy()
    y_actual = df_state["y"].to_numpy()
    theta_actual = df_state["theta"].to_numpy()
    v_actual = df_state["v"].to_numpy()
    steer_actual = df_state["delta"].to_numpy()
    if "freq_hz" in df_state.columns:
        freq_actual = df_state["freq_hz"].to_numpy()
    else:
        freq_actual = 1000.0 / np.maximum(df_state["solve_ms"].to_numpy(), 1e-6)
    med_freq = median_solve_hz(freq_hz=freq_actual)

    x_ref, y_ref, th_ref = float(target[0]), float(target[1]), float(target[2])
    state_errors = np.sqrt((x_actual - x_ref) ** 2 + (y_actual - y_ref) ** 2 + (theta_actual - th_ref) ** 2 + v_actual**2)
    rmse = float(np.sqrt(np.mean(state_errors**2)))
    max_err = float(np.max(state_errors))

    frame_indices = list(range(0, num_frames, max(1, args.stride)))
    if frame_indices[-1] != num_frames - 1:
        frame_indices.append(num_frames - 1)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig = plt.figure(figsize=(14.0, 9.0), dpi=args.dpi)
    gs = gridspec.GridSpec(5, 2, width_ratios=[1.2, 1.0], wspace=0.25, hspace=0.4)

    # Left: Car parking animation (exact user color scheme)
    ax_map = fig.add_subplot(gs[:, 0])
    ax_map.set_aspect("equal")
    ax_map.set_facecolor("#ffffff")
    ax_map.grid(True, linestyle="--", lw=1.5, alpha=0.5, color="#adb5bd")
    ax_map.set_title(args.title, fontsize=14, fontweight="bold", color="#111111", pad=10)
    ax_map.set_xlabel("X Position [m]", fontsize=12, fontweight="500")
    ax_map.set_ylabel("Y Position [m]", fontsize=12, fontweight="500")
    ax_map.tick_params(axis="both", which="major", labelsize=10)
    ax_map.set_xlim(-10, 10)
    ax_map.set_ylim(-8, 8)

    for idx, (ox0, ox1, oy0, oy1) in enumerate(obstacles):
        ax_map.add_patch(patches.Polygon(
            obstacle_polygon(ox0, ox1, oy0, oy1, float(obs_theta[idx])), closed=True,
            facecolor="#3a86ff", edgecolor="#293241", lw=2, alpha=1.0, zorder=2,
            label="Obstacles" if idx == 0 else None,
        ))
    # Start and target poses: vehicle footprint, rear axle point and heading arrow
    for (px, py, pth), col, lbl in (((x_actual[0], y_actual[0], theta_actual[0]), "#8E44AD", "Start Pose"),
                                    ((x_ref, y_ref, th_ref), "#33b149", "Target Pose")):
        ax_map.add_patch(patches.Polygon(
            get_vehicle_corners(px, py, pth, l_f, l_r, w_car), closed=True,
            facecolor="none", edgecolor=col, lw=1.8, linestyle="--", zorder=3, label=lbl,
        ))
        ax_map.plot(px, py, marker="o", color=col, markersize=7, linestyle="None", zorder=3.5)
        ax_map.add_patch(patches.FancyArrowPatch(
            (px, py), (px + 1.8 * np.cos(pth), py + 1.8 * np.sin(pth)),
            color=col, arrowstyle="-|>", mutation_scale=18, lw=2.5, zorder=3.5,
        ))

    car_poly = patches.Polygon(np.zeros((4, 2)), closed=True, facecolor="#ee6c4d", alpha=1.0, edgecolor="black", lw=2, zorder=4)
    ax_map.add_patch(car_poly)

    wheel_patches = [
        patches.Polygon(np.zeros((4, 2)), closed=True, facecolor="black", edgecolor="black", alpha=0.9, zorder=5)
        for _ in range(4)
    ]
    for wp in wheel_patches:
        ax_map.add_patch(wp)

    horizon_line, = ax_map.plot([], [], color="#454653", linestyle="--", lw=2.0, alpha=0.8, zorder=3, label="Predicted Path")
    fl_pred_line, = ax_map.plot([], [], color="#f77f00", linestyle="--", lw=1.5, alpha=0.9, zorder=3, label="Predicted Front-Left Wheel")
    fr_pred_line, = ax_map.plot([], [], color="#00a6b4", linestyle="--", lw=1.5, alpha=0.9, zorder=3, label="Predicted Front-Right Wheel")
    history_line, = ax_map.plot([], [], color="#1d3557", alpha=1.0, lw=2.0, label="History", zorder=1)

    heading_arrow = patches.FancyArrowPatch(
        (0, 0), (0, 0), color="#28396c", arrowstyle="-|>", mutation_scale=20, lw=2, zorder=6
    )
    ax_map.add_patch(heading_arrow)

    time_text = ax_map.text(
        0.04, 0.96, "", transform=ax_map.transAxes, fontsize=10.5, fontweight="bold",
        family="monospace", verticalalignment="top", zorder=100,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#888888", alpha=0.94),
    )
    ax_map.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3, fontsize=9.5, frameon=True,
                  facecolor="#ffffff", edgecolor="black", framealpha=1.0)

    # Right: 5 state/control/frequency plots
    ax_x = fig.add_subplot(gs[0, 1])
    ax_y = fig.add_subplot(gs[1, 1], sharex=ax_x)
    ax_v = fig.add_subplot(gs[2, 1], sharex=ax_x)
    ax_steer = fig.add_subplot(gs[3, 1], sharex=ax_x)
    ax_freq = fig.add_subplot(gs[4, 1], sharex=ax_x)
    axes_states = [ax_x, ax_y, ax_v, ax_steer, ax_freq]

    ax_x.plot(time_vals, x_actual, lw=1.4, color="gray", alpha=0.3)
    ax_y.plot(time_vals, y_actual, lw=1.4, color="gray", alpha=0.3)
    ax_v.step(time_vals, v_actual, where="post", lw=1.4, color="gray", alpha=0.3)
    ax_steer.step(time_vals, steer_actual, where="post", lw=1.4, color="gray", alpha=0.3)
    ax_freq.plot(time_vals, freq_actual, lw=1.4, color="gray", alpha=0.3)

    ax_x.set_title(f"States, Controls & Solver Frequency (N = {N})", fontsize=13.5, fontweight="bold", color="#111111")
    ax_x.set_ylabel(r"$x$ [m]", fontsize=11.5)
    ax_y.set_ylabel(r"$y$ [m]", fontsize=11.5)
    ax_v.set_ylabel("Vel [m/s]", fontsize=11.5)
    ax_steer.set_ylabel("Steer [rad]", fontsize=11.5)
    ax_freq.set_ylabel("Freq [Hz]", fontsize=11.5)
    ax_freq.set_xlabel("Time [s]", fontsize=11.5)

    ax_x.axhline(x_ref, color="black", linestyle="--", alpha=0.5, label="Target x")
    ax_y.axhline(y_ref, color="black", linestyle="--", alpha=0.5, label="Target y")
    ax_v.axhline(0.0, color="black", linestyle="--", alpha=0.5)
    ax_steer.axhline(0.6, color="red", linestyle="--", alpha=0.5, label="Constraint")
    ax_steer.axhline(-0.6, color="red", linestyle="--", alpha=0.5)
    ax_freq.axhline(med_freq, color="#8c564b", linestyle="--", alpha=0.65, lw=1.2, label=f"Median: {med_freq:,.0f} Hz")

    set_padded_ylim(ax_x, x_actual)
    set_padded_ylim(ax_y, y_actual)
    set_padded_ylim(ax_v, v_actual)
    set_padded_ylim(ax_steer, steer_actual, limits=(-steer_lim, steer_lim))
    set_padded_ylim(ax_freq, freq_actual, pad=0.2)

    for ax in axes_states:
        ax.set_xlim(0.0, t_max)
        ax.grid(True, linestyle="-", lw=1.2, alpha=0.3, color="#adb5bd")
        ax.tick_params(axis="both", which="major", labelsize=10)

    ax_x.legend(loc="upper right", fontsize=9.5)
    ax_y.legend(loc="upper right", fontsize=9.5)
    ax_steer.legend(loc="upper right", fontsize=9.5)
    ax_freq.legend(loc="lower right", fontsize=9.5)

    line_x, = ax_x.plot([], [], lw=2.3, color="#1f77b4")
    pt_x, = ax_x.plot([], [], "o", color="#1f77b4", markersize=5.5)
    line_y, = ax_y.plot([], [], lw=2.3, color="#d81b60")
    pt_y, = ax_y.plot([], [], "o", color="#d81b60", markersize=5.5)
    line_v, = ax_v.plot([], [], drawstyle="steps-post", lw=2.3, color="#9467bd")
    pt_v, = ax_v.plot([], [], "o", color="#9467bd", markersize=5.5)
    line_steer, = ax_steer.plot([], [], drawstyle="steps-post", lw=2.0, color="#2ca02c")
    pt_steer, = ax_steer.plot([], [], "o", color="#2ca02c", markersize=5.5)
    line_freq, = ax_freq.plot([], [], lw=2.0, color="#8c564b")
    pt_freq, = ax_freq.plot([], [], "o", color="#8c564b", markersize=5.5)

    wheel_offsets = [
        (WHEEL_BASE, w_car / 2),
        (WHEEL_BASE, -w_car / 2),
        (0.0, w_car / 2),
        (0.0, -w_car / 2),
    ]

    def animate(i):
        t_cur = time_vals[i]
        xc, yc, thc = x_actual[i], y_actual[i], theta_actual[i]
        vc, sc = v_actual[i], steer_actual[i]

        car_poly.set_xy(get_vehicle_corners(xc, yc, thc, l_f, l_r, w_car))
        heading_arrow.set_positions((xc, yc), (xc + l_f * np.cos(thc), yc + l_f * np.sin(thc)))

        c, s = np.cos(thc), np.sin(thc)
        rot_mat = np.array([[c, -s], [s, c]])
        for idx, (lx, ly) in enumerate(wheel_offsets):
            w_pos = np.array([xc, yc]) + rot_mat @ np.array([lx, ly])
            wheel_patches[idx].set_xy(get_wheel_poly(w_pos[0], w_pos[1], thc, sc if idx < 2 else 0.0))

        hx, hy, hth = x_mat[i], y_mat[i], th_mat[i]
        ch, sh = np.cos(hth), np.sin(hth)
        horizon_line.set_data(hx, hy)
        fl_pred_line.set_data(hx + WHEEL_BASE * ch - (w_car / 2) * sh, hy + WHEEL_BASE * sh + (w_car / 2) * ch)
        fr_pred_line.set_data(hx + WHEEL_BASE * ch + (w_car / 2) * sh, hy + WHEEL_BASE * sh - (w_car / 2) * ch)
        history_line.set_data(x_actual[: i + 1], y_actual[: i + 1])

        time_text.set_text(
            f"Time  : {t_cur:5.2f} s\n"
            f"Freq  : {freq_actual[i]:5.1f} Hz\n"
            f"RMSE  : {rmse:.3f}\n"
            f"MaxErr: {max_err:.3f}"
        )

        t_arr = time_vals[: i + 1]
        line_x.set_data(t_arr, x_actual[: i + 1])
        pt_x.set_data([t_cur], [xc])
        line_y.set_data(t_arr, y_actual[: i + 1])
        pt_y.set_data([t_cur], [yc])
        line_v.set_data(t_arr, v_actual[: i + 1])
        pt_v.set_data([t_cur], [vc])
        line_steer.set_data(t_arr, steer_actual[: i + 1])
        pt_steer.set_data([t_cur], [sc])
        line_freq.set_data(t_arr, freq_actual[: i + 1])
        pt_freq.set_data([t_cur], [freq_actual[i]])
        return []

    if args.output:
        print(f"Saving car_parking animation ({len(frame_indices)} frames @ {args.fps} FPS) -> {args.output}")
        save_clean_gif(fig, animate, frame_indices, args.output, fps=args.fps)

    if args.show:
        ani = animation.FuncAnimation(fig, animate, frames=frame_indices, blit=False, interval=1000 / args.fps)
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
