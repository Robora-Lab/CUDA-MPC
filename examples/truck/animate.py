#!/usr/bin/env python3
# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/BabakAkbari/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License with Citation Requirement (see LICENSE). Any public work that uses
# this code must cite: B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive
# Control," arXiv:2608.03051, 2026.

"""Animation script for the articulated truck + trailer examples (CUDA MPC): truck, and with
--name truck_parking --config examples/truck_parking/config.yaml, the loading-bay parking with obstacles.
Adapted from truck_ws/plot_mpc.py (2-column animation + vel/steer/beta3/beta2/freq plots).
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

# Kinematic & visual dimensions (matching examples/truck/main.cu)
L1 = 1.8
L2 = 1.2
L3 = 4.5
M1 = -0.7
D_TRUCK = 0.95  # cab centre ahead of the rear axle: the cab spans 0.3 m behind it to 2.2 m ahead

W_TRUCK = 1.5
LEN_TRUCK = 2.5
W_TRAILER = 1.8
LEN_TRAILER = 7.0
D_TRAILER = 2.1

WHEEL_LEN = 0.6
WHEEL_WIDTH = 0.2
AXIS_LEN = 2.0


def parse_args():
    p = argparse.ArgumentParser(description="Animate CUDA MPC Truck + Trailer")
    p.add_argument("--name", default="truck", help="Example name: reads <name>_log.csv & <name>_horizon_log.csv")
    p.add_argument("--log-dir", default="logs/truck", help="Directory containing the logs")
    p.add_argument("--config", default="", help="config.yaml: limits, obstacles, start and target "
                   "(default: examples/<name>/config.yaml)")
    p.add_argument("--title", default="CUDA MPC: Articulated Truck + Trailer", help="Plot title")
    p.add_argument("--output", default="media/truck.gif", help="Output GIF path")
    p.add_argument("--fps", type=int, default=20, help="Output GIF FPS")
    p.add_argument("--stride", type=int, default=3, help="Frame stride (default: 3)")
    p.add_argument("--dpi", type=int, default=100, help="Figure DPI")
    p.add_argument("--show", action="store_true", help="Display interactive window")
    return p.parse_args()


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


def get_box_corners(cx, cy, theta, length, width, offset_x):
    corners_local = np.array([
        [length / 2 + offset_x, width / 2],
        [length / 2 + offset_x, -width / 2],
        [-length / 2 + offset_x, -width / 2],
        [-length / 2 + offset_x, width / 2],
    ])
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, -s], [s, c]])
    return (corners_local @ rot.T) + np.array([cx, cy])


def compute_kinematics(x3, y3, theta3, beta3, beta2):
    p_trailer = np.array([x3, y3])
    p_dolly = p_trailer + np.array([L3 * np.cos(theta3), L3 * np.sin(theta3)])
    th2 = theta3 + beta3
    p_hitch = p_dolly + np.array([L2 * np.cos(th2), L2 * np.sin(th2)])
    th_truck = th2 + beta2
    p_truck_axle = p_hitch - np.array([M1 * np.cos(th_truck), M1 * np.sin(th_truck)])
    return p_trailer, p_truck_axle, p_dolly, p_hitch, th_truck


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

    horizon_csv = os.path.join(args.log_dir, f"{args.name}_horizon_log.csv")
    ctrl_csv = os.path.join(args.log_dir, f"{args.name}_log.csv")
    cfg = {}
    if not args.config and os.path.exists(f"examples/{args.name}/config.yaml"):
        args.config = f"examples/{args.name}/config.yaml"
    if args.config:
        import yaml
        with open(args.config, "r") as f:
            cfg = yaml.safe_load(f) or {}
    omin, omax = cfg.get("obs_min", []), cfg.get("obs_max", [])
    # scene_rotation_deg turns the scene (obstacles and target) counter-clockwise about the origin, as in
    # truck_parking/main.cu; each obstacle is then a box rotated by that angle about its moved center
    rot = np.radians(float(cfg.get("scene_rotation_deg", 0.0)))
    cr, sr = np.cos(rot), np.sin(rot)
    obstacle_polys = []
    for i in range(len(omin) // 2):
        cx, cy = 0.5 * (omin[2 * i] + omax[2 * i]), 0.5 * (omin[2 * i + 1] + omax[2 * i + 1])
        hx, hy = 0.5 * (omax[2 * i] - omin[2 * i]), 0.5 * (omax[2 * i + 1] - omin[2 * i + 1])
        local = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]])
        obstacle_polys.append(local @ np.array([[cr, sr], [-sr, cr]]) + np.array([cr * cx - sr * cy, sr * cx + cr * cy]))
    obstacles = obstacle_polys
    v_lim = float(cfg.get("v_max", 3.0))
    steer_lim = float(cfg.get("steer_max_deg", 45.0))
    b3_lim = float(cfg.get("beta3_max_deg", 45.0))
    b2_lim = float(cfg.get("beta2_max_deg", 20.0))
    df_h = pd.read_csv(horizon_csv)
    df_c = pd.read_csv(ctrl_csv)

    num_frames = min(len(df_h), len(df_c))
    df_h = df_h.iloc[:num_frames].reset_index(drop=True)
    df_c = df_c.iloc[:num_frames].reset_index(drop=True)

    x3_cols = [c for c in df_h.columns if c.startswith("x3_")]
    K_NODES = len(x3_cols)
    N = K_NODES - 1

    time_vals = df_c["time"].to_numpy()
    t_max = float(time_vals[-1])
    x3_mat = df_h[[f"x3_{k}" for k in range(K_NODES)]].to_numpy()
    y3_mat = df_h[[f"y3_{k}" for k in range(K_NODES)]].to_numpy()
    th3_mat = df_h[[f"theta3_{k}" for k in range(K_NODES)]].to_numpy()
    b3_mat = df_h[[f"beta3_{k}" for k in range(K_NODES)]].to_numpy()
    b2_mat = df_h[[f"beta2_{k}" for k in range(K_NODES)]].to_numpy()

    x3_actual = df_c["x3"].to_numpy()
    y3_actual = df_c["y3"].to_numpy()
    th3_actual = df_c["theta3"].to_numpy()
    b3_actual_rad = df_c["beta3"].to_numpy()
    b2_actual_rad = df_c["beta2"].to_numpy()
    b3_actual = np.degrees(b3_actual_rad)
    b2_actual = np.degrees(b2_actual_rad)
    v_actual = df_c["v"].to_numpy()
    steer_actual = np.degrees(df_c["delta"].to_numpy())
    if "freq_hz" in df_c.columns:
        freq_actual = df_c["freq_hz"].to_numpy()
    else:
        freq_actual = 1000.0 / np.maximum(df_c["solve_ms"].to_numpy(), 1e-6)
    med_freq = median_solve_hz(freq_hz=freq_actual)

    target_x, target_y, target_th = (cfg["target"][:3] if "target" in cfg else (-10.0, 0.0, -np.pi))
    target_x, target_y, target_th = cr * target_x - sr * target_y, sr * target_x + cr * target_y, target_th + rot
    wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
    state_errors = np.sqrt(
        (x3_actual - target_x) ** 2 + (y3_actual - target_y) ** 2
        + wrap(th3_actual - target_th) ** 2 + b3_actual_rad**2 + b2_actual_rad**2 + v_actual**2
    )
    rmse = float(np.sqrt(np.mean(state_errors**2)))
    max_err = float(np.max(state_errors))

    frame_indices = list(range(0, num_frames, max(1, args.stride)))
    if frame_indices[-1] != num_frames - 1:
        frame_indices.append(num_frames - 1)

    start_x, start_y, start_th = x3_actual[0], y3_actual[0], th3_actual[0]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig = plt.figure(figsize=(14.5, 9.0), dpi=args.dpi)
    # With obstacles the map gets more of the figure, so the truck shows larger
    gs = gridspec.GridSpec(5, 2, width_ratios=[1.6 if obstacles else 1.45, 1.0], wspace=0.22, hspace=0.4,
                           left=0.05, right=0.97, top=0.94 if obstacles else 0.92, bottom=0.07 if obstacles else 0.08)

    # Left: Truck-Trailer Tracking
    ax_main = fig.add_subplot(gs[:, 0])
    ax_main.set_aspect("equal")
    ax_main.set_facecolor("#ffffff")
    ax_main.grid(True, linestyle="--", lw=1.2, alpha=0.45, color="#adb5bd")

    all_x = np.concatenate([x3_actual, [start_x, target_x]])
    all_y = np.concatenate([y3_actual, [start_y, target_y]])
    if obstacles:
        # Fit both bodies (the cab reaches past the trailer's axle)
        cab_x = [compute_kinematics(*r)[1][0] for r in zip(x3_actual, y3_actual, th3_actual, b3_actual_rad, b2_actual_rad)]
        cab_y = [compute_kinematics(*r)[1][1] for r in zip(x3_actual, y3_actual, th3_actual, b3_actual_rad, b2_actual_rad)]
        # Fit the obstacles whole, and the manoeuvre
        all_x = np.concatenate([all_x, cab_x, *[o[:, 0] for o in obstacles]])
        all_y = np.concatenate([all_y, cab_y, *[o[:, 1] for o in obstacles]])
        ax_main.set_xlim(float(all_x.min() - 1.0), float(all_x.max() + 1.0))
        ax_main.set_ylim(float(all_y.min() - 0.3), float(all_y.max() + 2.8))  # + the cab's front past its axle
    else:
        # Fit the manoeuvre (plus the vehicle's reach) tightly; the extra height above it holds the HUD and legend
        ax_main.set_xlim(float(np.floor(all_x.min() - 3.0)), float(np.ceil(all_x.max() + 5.0)))
        ax_main.set_ylim(float(np.floor(all_y.min() - 3.0)), float(np.ceil(all_y.max() + 10.0)))
    ax_main.set_title(args.title, fontsize=14, fontweight="bold", color="#111111", pad=10)
    for idx, corners in enumerate(obstacles):
        ax_main.add_patch(patches.Polygon(corners, closed=True, facecolor="#3a86ff", edgecolor="#293241",
                                          lw=2, alpha=1.0, zorder=2, label="Obstacles" if idx == 0 else None))
    ax_main.set_xlabel("X Position [m]", fontsize=12, fontweight="500")
    ax_main.set_ylabel("Y Position [m]", fontsize=12, fontweight="500")
    ax_main.tick_params(axis="both", which="major", labelsize=10)

    # Start & Target Poses
    ax_main.plot(start_x, start_y, "o", color="#8E44AD", markersize=7, zorder=5)
    ax_main.add_patch(patches.FancyArrowPatch(
        (start_x, start_y), (start_x + 2.2 * np.cos(start_th), start_y + 2.2 * np.sin(start_th)),
        color="#8E44AD", arrowstyle="-|>", mutation_scale=18, lw=2.5, zorder=5
    ))
    ax_main.add_patch(patches.Polygon(
        get_box_corners(start_x, start_y, start_th, LEN_TRAILER, W_TRAILER, D_TRAILER),
        closed=True, facecolor="none", edgecolor="#8E44AD", linestyle="--", lw=1.8, zorder=2
    ))
    ax_main.plot([], [], color="#8E44AD", linestyle="--", lw=2, label="Start Pose")

    ax_main.plot(target_x, target_y, "o", color="#2A9D8F", markersize=7, zorder=5)
    ax_main.add_patch(patches.FancyArrowPatch(
        (target_x, target_y), (target_x + 2.2 * np.cos(target_th), target_y + 2.2 * np.sin(target_th)),
        color="#2A9D8F", arrowstyle="-|>", mutation_scale=18, lw=2.5, zorder=5
    ))
    ax_main.add_patch(patches.Polygon(
        get_box_corners(target_x, target_y, target_th, LEN_TRAILER, W_TRAILER, D_TRAILER),
        closed=True, facecolor="none", edgecolor="#2A9D8F", linestyle="--", lw=2.0, zorder=2
    ))
    ax_main.plot([], [], color="#2A9D8F", linestyle="--", lw=2, label="Target Pose")

    history_line, = ax_main.plot([], [], color="#7f8c8d", alpha=0.5, lw=1.8, zorder=1, label="Trailer History")
    truck_poly = patches.Polygon(np.zeros((4, 2)), closed=True, facecolor="#ffb703", alpha=0.95, edgecolor="#9c6500", lw=2, zorder=4, label="Truck")
    trailer_poly = patches.Polygon(np.zeros((4, 2)), closed=True, facecolor="#e74c3c", alpha=0.82, edgecolor="#c0392b", lw=2, zorder=4, label="Trailer")
    ax_main.add_patch(truck_poly)
    ax_main.add_patch(trailer_poly)

    truck_axle_dot, = ax_main.plot([], [], marker="o", color="#1A2873", markersize=6, zorder=6)
    trailer_axle_dot, = ax_main.plot([], [], marker="o", color="#1A2873", markersize=6, zorder=6)
    hitch_dot, = ax_main.plot([], [], marker="o", color="white", markeredgecolor="#212529", markeredgewidth=1.8,
                              markersize=7, zorder=6)  # the coupling: the truck and the drawbar pivot here

    trailer_x_arrow = patches.FancyArrowPatch((0, 0), (0, 0), color="red", arrowstyle="-|>", mutation_scale=14, lw=2.2, zorder=7)
    trailer_y_arrow = patches.FancyArrowPatch((0, 0), (0, 0), color="forestgreen", arrowstyle="-|>", mutation_scale=14, lw=2.2, zorder=7)
    ax_main.add_patch(trailer_x_arrow)
    ax_main.add_patch(trailer_y_arrow)

    linkage_L3, = ax_main.plot([], [], color="darkorange", lw=3.2, zorder=4)
    linkage_L2, = ax_main.plot([], [], color="mediumseagreen", lw=3.2, zorder=4)
    linkage_M1, = ax_main.plot([], [], color="darkorchid", lw=3.2, zorder=4)

    wheel_patches = [
        patches.Polygon(np.zeros((4, 2)), closed=True, facecolor="black", edgecolor="black", alpha=0.9, zorder=5)
        for _ in range(8)  # trailer rear axle, dolly axle, truck rear and front axles
    ]
    for wp in wheel_patches:
        ax_main.add_patch(wp)
    # An axle line through each fixed wheel pair (not the truck's steered front wheels), over the bodies
    axle_lines = [ax_main.plot([], [], color="#212529", lw=2.2, solid_capstyle="butt", zorder=4.5)[0] for _ in range(3)]

    trailer_path, = ax_main.plot([], [], color="darkorange", linestyle="--", lw=2.0, zorder=3, label="Pred Trailer Path")
    truck_path, = ax_main.plot([], [], color="royalblue", linestyle="--", lw=2.0, zorder=3, label="Pred Truck Path")
    fl_pred_line, = ax_main.plot([], [], color="red", linestyle="--", lw=1.4, alpha=0.45, zorder=3)
    fr_pred_line, = ax_main.plot([], [], color="red", linestyle="--", lw=1.4, alpha=0.45, zorder=3)

    time_text = ax_main.text(
        0.03, 0.97, "", transform=ax_main.transAxes, fontsize=10.5, fontweight="bold", family="monospace",
        verticalalignment="top", zorder=100,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.94, edgecolor="#888888")
    )
    leg = ax_main.legend(loc="lower right" if obstacles else "upper right", fontsize=11, frameon=True, facecolor="#ffffff", edgecolor="black", framealpha=1.0)
    leg.set_zorder(10)

    # Right: 5 state/control/frequency plots
    ax_v = fig.add_subplot(gs[0, 1])
    ax_steer = fig.add_subplot(gs[1, 1], sharex=ax_v)
    ax_b3 = fig.add_subplot(gs[2, 1], sharex=ax_v)
    ax_b2 = fig.add_subplot(gs[3, 1], sharex=ax_v)
    ax_freq = fig.add_subplot(gs[4, 1], sharex=ax_v)
    axes_states = [ax_v, ax_steer, ax_b3, ax_b2, ax_freq]

    ax_v.plot(time_vals, v_actual, lw=1.3, color="gray", alpha=0.3)
    ax_steer.plot(time_vals, steer_actual, lw=1.3, color="gray", alpha=0.3)
    ax_b3.plot(time_vals, b3_actual, lw=1.3, color="gray", alpha=0.3)
    ax_b2.plot(time_vals, b2_actual, lw=1.3, color="gray", alpha=0.3)
    ax_freq.plot(time_vals, freq_actual, lw=1.3, color="gray", alpha=0.3)

    ax_v.axhline(v_lim, color="r", linestyle="--", alpha=0.5, label="Limit")
    ax_v.axhline(-v_lim, color="r", linestyle="--", alpha=0.5)
    for a, lim in ((ax_steer, steer_lim), (ax_b3, b3_lim), (ax_b2, b2_lim)):
        a.axhline(lim, color="r", linestyle="--", alpha=0.5)
        a.axhline(-lim, color="r", linestyle="--", alpha=0.5)
    ax_freq.axhline(med_freq, color="#e67e22", linestyle="--", alpha=0.65, lw=1.2, label=f"Median: {med_freq:,.0f} Hz")

    ax_v.set_title(f"States, Controls & Solver Frequency (N = {N})", fontsize=13.5, fontweight="bold", color="#111111")
    ax_v.set_ylabel("Vel [m/s]", fontsize=11.5)
    ax_steer.set_ylabel("Steer [deg]", fontsize=11.5)
    ax_b3.set_ylabel(r"$\beta_3$ [deg]", fontsize=11.5)
    ax_b2.set_ylabel(r"$\beta_2$ [deg]", fontsize=11.5)
    ax_freq.set_ylabel("Freq [Hz]", fontsize=11.5)
    ax_freq.set_xlabel("Time [s]", fontsize=11.5)

    set_padded_ylim(ax_v, v_actual, limits=(-v_lim, v_lim))
    set_padded_ylim(ax_steer, steer_actual, limits=(-steer_lim, steer_lim))
    set_padded_ylim(ax_b3, b3_actual, limits=(-b3_lim, b3_lim))
    set_padded_ylim(ax_b2, b2_actual, limits=(-b2_lim, b2_lim))
    set_padded_ylim(ax_freq, freq_actual, pad=0.2)

    for ax in axes_states:
        ax.set_xlim(0.0, t_max)
        ax.grid(True, linestyle="-", lw=1.2, alpha=0.3, color="#adb5bd")
        ax.tick_params(axis="both", which="major", labelsize=10)

    ax_v.legend(loc="upper right", fontsize=10.5)
    ax_freq.legend(loc="lower right", fontsize=10.5)

    line_v, = ax_v.plot([], [], lw=2.2, color="#1f77b4")
    pt_v, = ax_v.plot([], [], "o", color="#1f77b4", markersize=5)
    line_steer, = ax_steer.plot([], [], lw=2.2, color="#d81b60")
    pt_steer, = ax_steer.plot([], [], "o", color="#d81b60", markersize=5)
    line_b3, = ax_b3.plot([], [], lw=2.2, color="#9467bd")
    pt_b3, = ax_b3.plot([], [], "o", color="#9467bd", markersize=5)
    line_b2, = ax_b2.plot([], [], lw=2.0, color="#2ca02c")
    pt_b2, = ax_b2.plot([], [], "o", color="#2ca02c", markersize=5)
    line_freq, = ax_freq.plot([], [], lw=2.0, color="#e67e22")
    pt_freq, = ax_freq.plot([], [], "o", color="#e67e22", markersize=5)

    def update(i):
        t = time_vals[i]
        x3, y3, th3 = x3_actual[i], y3_actual[i], th3_actual[i]
        b3, b2 = b3_actual_rad[i], b2_actual_rad[i]
        v = v_actual[i]
        steer_rad = np.radians(steer_actual[i])

        p_trailer, p_truck_axle, p_dolly, p_hitch, th_truck = compute_kinematics(x3, y3, th3, b3, b2)

        trailer_poly.set_xy(get_box_corners(p_trailer[0], p_trailer[1], th3, LEN_TRAILER, W_TRAILER, D_TRAILER))
        truck_poly.set_xy(get_box_corners(p_truck_axle[0], p_truck_axle[1], th_truck, LEN_TRUCK, W_TRUCK, D_TRUCK))
        truck_axle_dot.set_data([p_truck_axle[0]], [p_truck_axle[1]])
        trailer_axle_dot.set_data([p_trailer[0]], [p_trailer[1]])
        hitch_dot.set_data([p_hitch[0]], [p_hitch[1]])

        trailer_x_arrow.set_positions(
            (p_trailer[0], p_trailer[1]),
            (p_trailer[0] + AXIS_LEN * np.cos(th3), p_trailer[1] + AXIS_LEN * np.sin(th3)),
        )
        trailer_y_arrow.set_positions(
            (p_trailer[0], p_trailer[1]),
            (p_trailer[0] - AXIS_LEN * np.sin(th3), p_trailer[1] + AXIS_LEN * np.cos(th3)),
        )

        linkage_L3.set_data([p_trailer[0], p_dolly[0]], [p_trailer[1], p_dolly[1]])
        linkage_L2.set_data([p_dolly[0], p_hitch[0]], [p_dolly[1], p_hitch[1]])
        linkage_M1.set_data([p_hitch[0], p_truck_axle[0]], [p_hitch[1], p_truck_axle[1]])

        rm_trailer = np.array([[np.cos(th3), -np.sin(th3)], [np.sin(th3), np.cos(th3)]])
        tl_pos = p_trailer + rm_trailer @ np.array([0, W_TRAILER / 2])
        tr_pos = p_trailer + rm_trailer @ np.array([0, -W_TRAILER / 2])

        rm_truck = np.array([[np.cos(th_truck), -np.sin(th_truck)], [np.sin(th_truck), np.cos(th_truck)]])
        r_tl_pos = p_truck_axle + rm_truck @ np.array([0, W_TRUCK / 2])
        r_tr_pos = p_truck_axle + rm_truck @ np.array([0, -W_TRUCK / 2])
        f_tl_pos = p_truck_axle + rm_truck @ np.array([L1, W_TRUCK / 2])
        f_tr_pos = p_truck_axle + rm_truck @ np.array([L1, -W_TRUCK / 2])

        wheel_patches[0].set_xy(get_wheel_poly(tl_pos[0], tl_pos[1], th3, 0.0))
        wheel_patches[1].set_xy(get_wheel_poly(tr_pos[0], tr_pos[1], th3, 0.0))
        wheel_patches[2].set_xy(get_wheel_poly(r_tl_pos[0], r_tl_pos[1], th_truck, 0.0))
        wheel_patches[3].set_xy(get_wheel_poly(r_tr_pos[0], r_tr_pos[1], th_truck, 0.0))
        wheel_patches[4].set_xy(get_wheel_poly(f_tl_pos[0], f_tl_pos[1], th_truck, steer_rad))
        wheel_patches[5].set_xy(get_wheel_poly(f_tr_pos[0], f_tr_pos[1], th_truck, steer_rad))
        # The trailer's front axle sits on the dolly, which turns with the drawbar
        th_dolly = th3 + b3
        rm_dolly = np.array([[np.cos(th_dolly), -np.sin(th_dolly)], [np.sin(th_dolly), np.cos(th_dolly)]])
        for k, side in ((6, 1.0), (7, -1.0)):
            d_pos = p_dolly + rm_dolly @ np.array([0, side * W_TRAILER / 2])
            wheel_patches[k].set_xy(get_wheel_poly(d_pos[0], d_pos[1], th_dolly, 0.0))
        d_l = p_dolly + rm_dolly @ np.array([0, W_TRAILER / 2])
        d_r = p_dolly + rm_dolly @ np.array([0, -W_TRAILER / 2])
        for line, (a, b) in zip(axle_lines, ((tl_pos, tr_pos), (d_l, d_r), (r_tl_pos, r_tr_pos))):
            line.set_data([a[0], b[0]], [a[1], b[1]])

        kx3, ky3, kth3, kb3, kb2 = x3_mat[i], y3_mat[i], th3_mat[i], b3_mat[i], b2_mat[i]
        kth2 = kth3 + kb3
        kth_t = kth2 + kb2
        k_tx = kx3 + L3 * np.cos(kth3) + L2 * np.cos(kth2) - M1 * np.cos(kth_t)
        k_ty = ky3 + L3 * np.sin(kth3) + L2 * np.sin(kth2) - M1 * np.sin(kth_t)
        ct, st = np.cos(kth_t), np.sin(kth_t)

        trailer_path.set_data(kx3, ky3)
        truck_path.set_data(k_tx + D_TRUCK * ct, k_ty + D_TRUCK * st)
        fl_pred_line.set_data(k_tx + L1 * ct - (W_TRUCK / 2) * st, k_ty + L1 * st + (W_TRUCK / 2) * ct)
        fr_pred_line.set_data(k_tx + L1 * ct + (W_TRUCK / 2) * st, k_ty + L1 * st - (W_TRUCK / 2) * ct)
        history_line.set_data(x3_actual[: i + 1], y3_actual[: i + 1])

        time_text.set_text(
            f"Time  : {t:5.1f} s\n"
            f"Freq  : {freq_actual[i]:5.1f} Hz\n"
            f"Vel   : {v:+5.2f} m/s\n"
            f"Steer : {steer_actual[i]:+5.1f} deg\n"
            f"RMSE  : {rmse:.2f} | Max: {max_err:.2f}"
        )

        t_arr = time_vals[: i + 1]
        line_v.set_data(t_arr, v_actual[: i + 1])
        pt_v.set_data([t], [v])
        line_steer.set_data(t_arr, steer_actual[: i + 1])
        pt_steer.set_data([t], [steer_actual[i]])
        line_b3.set_data(t_arr, b3_actual[: i + 1])
        pt_b3.set_data([t], [b3_actual[i]])
        line_b2.set_data(t_arr, b2_actual[: i + 1])
        pt_b2.set_data([t], [b2_actual[i]])
        line_freq.set_data(t_arr, freq_actual[: i + 1])
        pt_freq.set_data([t], [freq_actual[i]])
        return []

    if args.output:
        print(f"Saving truck animation ({len(frame_indices)} frames @ {args.fps} FPS) -> {args.output}")
        save_clean_gif(fig, update, frame_indices, args.output, fps=args.fps)

    if args.show:
        ani = animation.FuncAnimation(fig, update, frames=frame_indices, blit=False, interval=1000 / args.fps)
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
