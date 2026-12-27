#!/usr/bin/env python3
# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/BabakAkbari/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License with Citation Requirement (see LICENSE). Any public work that uses
# this code must cite: B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive
# Control," arXiv:2608.03051, 2026.

"""Animation script for 10-Agent Swarm Antipodal Swap (CUDA MPC).
Unified 2-column layout matching all other examples:
  Left : 2D swarm arena with agents, trails, goals, predicted horizons, and HUD
  Right: 4 stacked traces (Mean Goal Error, Min Agent Separation, Max Speed, Solver Freq [Hz])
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
    p = argparse.ArgumentParser(description="Animate CUDA MPC 10-Agent Swarm")
    p.add_argument("--log-dir", default="logs/swarm", help="Directory containing swarm_state_log.csv")
    p.add_argument("--output", default="media/swarm.gif", help="Output GIF path")
    p.add_argument("--fps", type=int, default=15, help="Output GIF FPS")
    p.add_argument("--stride", type=int, default=1, help="Frame stride (default: 1)")
    p.add_argument("--dpi", type=int, default=100, help="Figure DPI")
    p.add_argument("--show", action="store_true", help="Display interactive window")
    return p.parse_args()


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
    import matplotlib.gridspec as gridspec
    from matplotlib.patches import Circle

    state_csv = os.path.join(args.log_dir, "swarm_state_log.csv")
    df = pd.read_csv(state_csv)

    n_agents = 0
    while f"x{n_agents}" in df.columns:
        n_agents += 1

    horizon_ks = sorted(
        int(c.split("_")[1]) for c in df.columns if c.startswith("px0_") and c.split("_")[1].isdigit()
    )
    n_horizon = horizon_ks[-1] if horizon_ks else 0

    agent_radius = 0.5
    min_safe_sep = 2.0 * agent_radius
    tab10 = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
        "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    ]
    color_of = lambda idx: tab10[idx % len(tab10)]

    times = df["time"].to_numpy()
    t_max = float(times[-1])
    freq_actual = df["freq_hz"].to_numpy()
    med_freq = median_solve_hz(freq_hz=freq_actual)

    xs = np.column_stack([df[f"x{i}"].to_numpy() for i in range(n_agents)])
    ys = np.column_stack([df[f"y{i}"].to_numpy() for i in range(n_agents)])
    vxs = np.column_stack([df[f"vx{i}"].to_numpy() for i in range(n_agents)])
    vys = np.column_stack([df[f"vy{i}"].to_numpy() for i in range(n_agents)])
    rxs = np.column_stack([df[f"ref_x{i}"].to_numpy() for i in range(n_agents)])
    rys = np.column_stack([df[f"ref_y{i}"].to_numpy() for i in range(n_agents)])

    err_mat = np.hypot(xs - rxs, ys - rys)
    mean_err_arr = np.mean(err_mat, axis=1)
    rmse_full = float(np.sqrt(np.mean(err_mat**2)))
    max_speed_arr = np.max(np.hypot(vxs, vys), axis=1)

    min_sep_arr = np.empty(len(times))
    for f in range(len(times)):
        dx = xs[f, :, None] - xs[f, None, :]
        dy = ys[f, :, None] - ys[f, None, :]
        dists = np.hypot(dx, dy)
        np.fill_diagonal(dists, np.inf)
        min_sep_arr[f] = float(dists.min())
    global_min_sep = float(min_sep_arr.min())

    if horizon_ks:
        px_pred = np.stack([df[[f"px{i}_{k}" for k in horizon_ks]].to_numpy() for i in range(n_agents)], axis=1)
        py_pred = np.stack([df[[f"py{i}_{k}" for k in horizon_ks]].to_numpy() for i in range(n_agents)], axis=1)
    else:
        px_pred = py_pred = None

    frame_indices = list(range(0, len(df), max(1, args.stride)))
    if frame_indices[-1] != len(df) - 1:
        frame_indices.append(len(df) - 1)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig = plt.figure(figsize=(14.0, 8.5), dpi=args.dpi, facecolor="#ffffff")
    gs = gridspec.GridSpec(4, 2, width_ratios=[1.25, 1.0], wspace=0.25, hspace=0.38)

    # Left: 2D Swarm Arena
    ax_map = fig.add_subplot(gs[:, 0])
    ax_map.set_aspect("equal")
    ax_map.set_facecolor("#ffffff")
    ax_map.grid(True, linestyle="--", lw=1.2, alpha=0.45, color="#adb5bd")
    ax_map.set_title(f"CUDA MPC: {n_agents}-Agent Swarm Swap", fontsize=14, fontweight="bold", color="#111111", pad=10)
    ax_map.set_xlabel("X Position [m]", fontsize=12)
    ax_map.set_ylabel("Y Position [m]", fontsize=12)
    ax_map.set_xlim(-6.2, 6.2)
    ax_map.set_ylim(-6.2, 6.2)

    agents, trails, horizons = [], [], []
    for i in range(n_agents):
        ax_map.plot(rxs[0, i], rys[0, i], "x", color=color_of(i), markersize=8, markeredgewidth=2, alpha=0.85)
        ax_map.add_patch(Circle((rxs[0, i], rys[0, i]), agent_radius, fill=False, edgecolor=color_of(i), linestyle="--", alpha=0.35, lw=1.1))

        circ = Circle((xs[0, i], ys[0, i]), agent_radius, facecolor=color_of(i), alpha=0.88, edgecolor="#222222", lw=0.9, zorder=4)
        ax_map.add_patch(circ)
        agents.append(circ)

        trail, = ax_map.plot([], [], color=color_of(i), alpha=0.55, lw=2.0, zorder=2)
        trails.append(trail)

        hor, = ax_map.plot([], [], color=color_of(i), linestyle="none", alpha=0.65, marker="o", markersize=3.2, zorder=3)
        horizons.append(hor)

    hud_text = ax_map.text(
        0.03, 0.97, "", transform=ax_map.transAxes, fontsize=10, family="monospace",
        verticalalignment="top", zorder=100,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#ffffff", alpha=0.94, edgecolor="#888888"),
    )

    # Right: 4 unified stacked telemetry panels (matching all other examples)
    ax_err = fig.add_subplot(gs[0, 1])
    ax_sep = fig.add_subplot(gs[1, 1], sharex=ax_err)
    ax_spd = fig.add_subplot(gs[2, 1], sharex=ax_err)
    ax_freq = fig.add_subplot(gs[3, 1], sharex=ax_err)
    axes_states = [ax_err, ax_sep, ax_spd, ax_freq]

    ax_err.plot(times, mean_err_arr, lw=1.4, color="gray", alpha=0.3)
    ax_sep.plot(times, min_sep_arr, lw=1.4, color="gray", alpha=0.3)
    ax_spd.plot(times, max_speed_arr, lw=1.4, color="gray", alpha=0.3)
    ax_freq.plot(times, freq_actual, lw=1.4, color="gray", alpha=0.3)

    ax_err.set_title(f"Swarm Metrics & Solver Frequency (N = {n_horizon})", fontsize=13.5, fontweight="bold", color="#111111")
    ax_err.set_ylabel("Mean Err [m]", fontsize=11)
    ax_sep.set_ylabel("Min Sep [m]", fontsize=11)
    ax_spd.set_ylabel("Max Vel [m/s]", fontsize=11)
    ax_freq.set_ylabel("Freq [Hz]", fontsize=11)
    ax_freq.set_xlabel("Time [s]", fontsize=11.5)

    ax_err.axhline(0.0, color="black", linestyle="--", alpha=0.5, label="Target (0 m)")
    ax_sep.axhline(min_safe_sep, color="red", linestyle="--", alpha=0.65, lw=1.4, label=f"Collision Limit ({min_safe_sep:.1f} m)")
    ax_spd.axhline(0.0, color="black", linestyle="--", alpha=0.4)
    ax_freq.axhline(med_freq, color="#2ca02c", linestyle="--", alpha=0.65, lw=1.2, label=f"Median: {med_freq:.1f} Hz")

    set_padded_ylim(ax_err, mean_err_arr, limits=(0.0, float(mean_err_arr.max())))
    set_padded_ylim(ax_sep, min_sep_arr, limits=(0.7, float(min_sep_arr.max())))
    set_padded_ylim(ax_spd, max_speed_arr, limits=(0.0, float(max_speed_arr.max())))
    set_padded_ylim(ax_freq, freq_actual, pad=0.2)

    for ax in axes_states:
        ax.set_xlim(0.0, t_max)
        ax.grid(True, linestyle="-", lw=1.0, alpha=0.3, color="#adb5bd")
        ax.tick_params(axis="both", which="major", labelsize=10)

    ax_err.legend(loc="upper right", fontsize=9.0)
    ax_sep.legend(loc="upper right", fontsize=9.0)
    ax_freq.legend(loc="lower right", fontsize=9.0)

    line_err, = ax_err.plot([], [], lw=2.3, color="#1f77b4")
    pt_err, = ax_err.plot([], [], "o", color="#1f77b4", markersize=5.5)
    line_sep, = ax_sep.plot([], [], lw=2.3, color="#d81b60")
    pt_sep, = ax_sep.plot([], [], "o", color="#d81b60", markersize=5.5)
    line_spd, = ax_spd.plot([], [], lw=2.3, color="#9467bd")
    pt_spd, = ax_spd.plot([], [], "o", color="#9467bd", markersize=5.5)
    line_freq, = ax_freq.plot([], [], lw=2.0, color="#2ca02c")
    pt_freq, = ax_freq.plot([], [], "o", color="#2ca02c", markersize=5.5)

    def animate(f):
        t_cur = times[f]
        for i in range(n_agents):
            agents[i].set_center((xs[f, i], ys[f, i]))
            trails[i].set_data(xs[: f + 1, i], ys[: f + 1, i])
            if px_pred is not None:
                horizons[i].set_data(px_pred[f, i], py_pred[f, i])

        hud_text.set_text(
            f"Time   : {t_cur:5.1f} s\n"
            f"Freq   : {freq_actual[f]:5.1f} Hz\n"
            f"MinSep : {min_sep_arr[f]:5.2f} m (min {global_min_sep:.2f})\n"
            f"MeanErr: {mean_err_arr[f]:5.2f} m\n"
            f"RMSE   : {rmse_full:5.2f} m"
        )

        t_arr = times[: f + 1]
        line_err.set_data(t_arr, mean_err_arr[: f + 1])
        pt_err.set_data([t_cur], [mean_err_arr[f]])
        line_sep.set_data(t_arr, min_sep_arr[: f + 1])
        pt_sep.set_data([t_cur], [min_sep_arr[f]])
        line_spd.set_data(t_arr, max_speed_arr[: f + 1])
        pt_spd.set_data([t_cur], [max_speed_arr[f]])
        line_freq.set_data(t_arr, freq_actual[: f + 1])
        pt_freq.set_data([t_cur], [freq_actual[f]])
        return []

    if args.output:
        print(f"Saving swarm animation ({len(frame_indices)} frames @ {args.fps} FPS) -> {args.output}")
        save_clean_gif(fig, animate, frame_indices, args.output, fps=args.fps)

    if args.show:
        ani = animation.FuncAnimation(fig, animate, frames=frame_indices, blit=False, interval=1000 / args.fps)
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
