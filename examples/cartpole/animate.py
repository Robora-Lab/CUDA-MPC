#!/usr/bin/env python3
# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/BabakAkbari/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License with Citation Requirement (see LICENSE). Any public work that uses
# this code must cite: B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive
# Control," arXiv:2608.03051, 2026.

"""Animation script for Cart-Pole Swing-Up (CUDA MPC).
Adapted from cartpole_ws/plot_mpc.py (2-column animation + state/control/frequency plots).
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
    p = argparse.ArgumentParser(description="Animate CUDA MPC Cart-Pole Swing-Up")
    p.add_argument("--log-dir", default="logs/cartpole", help="Directory containing cartpole_log.csv & cartpole_horizon_log.csv")
    p.add_argument("--output", default="media/cartpole.gif", help="Output GIF path")
    p.add_argument("--fps", type=int, default=20, help="Output GIF FPS")
    p.add_argument("--stride", type=int, default=5, help="Frame stride (default: 5 -> 1x real-time at dt=0.01s, 20fps)")
    p.add_argument("--dpi", type=int, default=100, help="Figure DPI")
    p.add_argument("--show", action="store_true", help="Display interactive window")
    return p.parse_args()


def set_padded_ylim(ax, data, pad=0.12):
    if len(data) == 0:
        return
    d = data[1:] if len(data) > 1 else data
    d_min, d_max = float(np.min(d)), float(np.max(d))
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

    horizon_csv = os.path.join(args.log_dir, "cartpole_horizon_log.csv")
    ctrl_csv = os.path.join(args.log_dir, "cartpole_log.csv")
    df_horizon = pd.read_csv(horizon_csv)
    df_ctrl = pd.read_csv(ctrl_csv)

    num_frames = min(len(df_horizon), len(df_ctrl))
    df_horizon = df_horizon.iloc[:num_frames].reset_index(drop=True)
    df_ctrl = df_ctrl.iloc[:num_frames].reset_index(drop=True)

    pole_length = 5.0
    cart_width = 1.0
    cart_height = 1.0
    x_ref = 0.0

    x_cols = [c for c in df_horizon.columns if c.startswith("x_") and c[2:].isdigit()]
    N = len(x_cols) - 1
    step_skip = max(1, N // 20)
    ghost_k = np.arange(0, N + 1, step_skip)

    time_vals = df_ctrl["time"].to_numpy()
    t_max = float(time_vals[-1])
    x_mat = df_horizon[[f"x_{k}" for k in range(N + 1)]].to_numpy()
    th_mat = df_horizon[[f"theta_{k}" for k in range(N + 1)]].to_numpy()

    x_actual = df_ctrl["x"].to_numpy()
    v_actual = df_ctrl["v"].to_numpy()
    theta_actual = df_ctrl["theta"].to_numpy()
    omega_actual = df_ctrl["omega"].to_numpy()
    u_actual = df_ctrl["force"].to_numpy()
    if "freq_hz" in df_ctrl.columns:
        freq_actual = df_ctrl["freq_hz"].to_numpy()
    else:
        freq_actual = 1000.0 / np.maximum(df_ctrl["solve_ms"].to_numpy(), 1e-6)
    med_freq = median_solve_hz(freq_hz=freq_actual)

    state_errors = np.sqrt((x_actual - x_ref) ** 2 + v_actual**2 + theta_actual**2 + omega_actual**2)
    rmse = float(np.sqrt(np.mean(state_errors**2)))
    max_err = float(np.max(state_errors))

    frame_indices = list(range(0, num_frames, max(1, args.stride)))
    if frame_indices[-1] != num_frames - 1:
        frame_indices.append(num_frames - 1)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig = plt.figure(figsize=(14.0, 8.0), dpi=args.dpi)
    gs = gridspec.GridSpec(4, 2, width_ratios=[1.25, 1.0], wspace=0.25, hspace=0.35)

    # Left: Cart-Pole animation
    ax_cp = fig.add_subplot(gs[:, 0])
    ax_cp.set_aspect("equal")
    ax_cp.set_facecolor("#ffffff")
    ax_cp.grid(True, linestyle="--", lw=1.2, alpha=0.45, color="#adb5bd")
    ax_cp.set_title("CUDA MPC: Cart-Pole Swing-Up", fontsize=14, fontweight="bold", color="#111111", pad=10)
    ax_cp.set_xlabel("X Position [m]", fontsize=12)
    ax_cp.set_ylabel("Y Position [m]", fontsize=12)
    ax_cp.tick_params(axis="both", which="major", labelsize=10)

    min_x = min(-10.0, float(np.floor(x_actual.min() - 2.5)))
    max_x = max(10.0, float(np.ceil(x_actual.max() + 2.5)))
    ax_cp.set_xlim(min_x, max_x)
    ax_cp.set_ylim(-6.2, 6.2)

    ax_cp.axhline(0, color="#343a40", lw=3, zorder=1)
    for tick_x in np.arange(np.floor(min_x), np.ceil(max_x) + 1.0, 1.0):
        ax_cp.plot([tick_x, tick_x], [0, -0.3], color="#343a40", lw=1.5, zorder=1)

    ax_cp.plot([x_ref, x_ref], [-6.0, 6.0], color="black", linestyle="--", lw=2.5, alpha=0.75, label="Reference (0 m)", zorder=1)

    ghost_carts = []
    for idx in range(len(ghost_k)):
        rect = patches.Rectangle(
            (-1e4, -1e4), cart_width, cart_height,
            fc="#1e88e5", ec="black", lw=1.2, alpha=0.22, zorder=2,
            label="Predicted Horizon" if idx == 0 else None,
        )
        ax_cp.add_patch(rect)
        ghost_carts.append(rect)

    pred_poles_line, = ax_cp.plot([], [], "-", color="#ffb300", alpha=0.4, lw=3.5, zorder=2)
    pred_tip_line, = ax_cp.plot([], [], "--", color="#d81b60", lw=2.2, alpha=0.85, label="Predicted Tip", zorder=3)

    cart = patches.Rectangle((0, 0), cart_width, cart_height, fc="#1e88e5", ec="#000000", lw=2, zorder=4)
    ax_cp.add_patch(cart)
    pole_line, = ax_cp.plot([], [], "-", lw=6, color="#ff8f00", zorder=5, label="Actual Pole")

    time_text = ax_cp.text(
        0.04, 0.96, "", transform=ax_cp.transAxes, fontsize=10.5, fontweight="bold",
        family="monospace", verticalalignment="top", zorder=100,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#888888", alpha=0.94),
    )
    leg = ax_cp.legend(loc="lower right", fontsize=9.5, frameon=True, facecolor="#ffffff", edgecolor="#333333", framealpha=0.95)
    for lh in leg.legend_handles:
        lh.set_alpha(1.0)

    # Right: State, control, and solver frequency plots
    ax_x = fig.add_subplot(gs[0, 1])
    ax_theta = fig.add_subplot(gs[1, 1], sharex=ax_x)
    ax_u = fig.add_subplot(gs[2, 1], sharex=ax_x)
    ax_freq = fig.add_subplot(gs[3, 1], sharex=ax_x)
    axes_states = [ax_x, ax_theta, ax_u, ax_freq]

    ax_x.plot(time_vals, x_actual, lw=1.4, color="gray", alpha=0.3)
    ax_theta.plot(time_vals, theta_actual, lw=1.4, color="gray", alpha=0.3)
    ax_u.step(time_vals, u_actual, where="post", lw=1.4, color="gray", alpha=0.3)
    ax_freq.plot(time_vals, freq_actual, lw=1.4, color="gray", alpha=0.3)

    ax_x.set_title(f"States, Controls & Solver Frequency (N = {N})", fontsize=13.5, fontweight="bold", color="#111111")
    ax_x.set_ylabel(r"$x$ [m]", fontsize=11.5)
    ax_theta.set_ylabel(r"$\theta$ [rad]", fontsize=11.5)
    ax_u.set_ylabel("Force [N]", fontsize=11.5)
    ax_freq.set_ylabel("Freq [Hz]", fontsize=11.5)
    ax_freq.set_xlabel("Time [s]", fontsize=11.5)

    ax_x.axhline(x_ref, color="black", linestyle="--", alpha=0.5, label="Target x")
    ax_theta.axhline(0, color="black", linestyle="--", alpha=0.5, label=r"Target $\theta$")
    ax_freq.axhline(med_freq, color="#2ca02c", linestyle="--", alpha=0.6, lw=1.2, label=f"Median: {med_freq:,.0f} Hz")

    set_padded_ylim(ax_x, x_actual)
    set_padded_ylim(ax_theta, theta_actual)
    set_padded_ylim(ax_u, u_actual)
    set_padded_ylim(ax_freq, freq_actual, pad=0.2)

    for ax in axes_states:
        ax.set_xlim(0.0, t_max)
        ax.grid(True, linestyle="-", lw=1.0, alpha=0.3, color="#adb5bd")
        ax.tick_params(axis="both", which="major", labelsize=10)

    ax_x.legend(loc="upper right", fontsize=9.5)
    ax_theta.legend(loc="upper right", fontsize=9.5)
    ax_freq.legend(loc="lower right", fontsize=9.5)

    line_x, = ax_x.plot([], [], lw=2.3, color="#1f77b4")
    pt_x, = ax_x.plot([], [], "o", color="#1f77b4", markersize=5.5)
    line_theta, = ax_theta.plot([], [], lw=2.3, color="#d81b60")
    pt_theta, = ax_theta.plot([], [], "o", color="#d81b60", markersize=5.5)
    line_u, = ax_u.plot([], [], drawstyle="steps-post", lw=2.3, color="#9467bd")
    pt_u, = ax_u.plot([], [], "o", color="#9467bd", markersize=5.5)
    line_freq, = ax_freq.plot([], [], lw=2.0, color="#2ca02c")
    pt_freq, = ax_freq.plot([], [], "o", color="#2ca02c", markersize=5.5)

    def animate(i):
        t_cur = time_vals[i]
        xc, thc = x_actual[i], theta_actual[i]
        cart.set_xy((xc - cart_width / 2, -cart_height / 2))
        pole_line.set_data([xc, xc + pole_length * np.sin(thc)], [0.0, pole_length * np.cos(thc)])

        xk = x_mat[i]
        thk = th_mat[i]
        pred_px = xk + pole_length * np.sin(thk)
        pred_py = pole_length * np.cos(thk)
        pred_tip_line.set_data(pred_px, pred_py)

        gx = np.empty(len(ghost_k) * 3)
        gy = np.empty(len(ghost_k) * 3)
        for j, k in enumerate(ghost_k):
            ghost_carts[j].set_xy((xk[k] - cart_width / 2, -cart_height / 2))
            gx[3 * j] = xk[k]
            gx[3 * j + 1] = pred_px[k]
            gx[3 * j + 2] = np.nan
            gy[3 * j] = 0.0
            gy[3 * j + 1] = pred_py[k]
            gy[3 * j + 2] = np.nan
        pred_poles_line.set_data(gx, gy)

        time_text.set_text(
            f"Time  : {t_cur:5.2f} s\n"
            f"Freq  : {freq_actual[i]:,.0f} Hz\n"
            f"RMSE  : {rmse:.3f}\n"
            f"MaxErr: {max_err:.3f}"
        )

        t_arr = time_vals[: i + 1]
        line_x.set_data(t_arr, x_actual[: i + 1])
        pt_x.set_data([t_cur], [xc])
        line_theta.set_data(t_arr, theta_actual[: i + 1])
        pt_theta.set_data([t_cur], [thc])
        line_u.set_data(t_arr, u_actual[: i + 1])
        pt_u.set_data([t_cur], [u_actual[i]])
        line_freq.set_data(t_arr, freq_actual[: i + 1])
        pt_freq.set_data([t_cur], [freq_actual[i]])
        return []

    if args.output:
        print(f"Saving cartpole animation ({len(frame_indices)} frames @ {args.fps} FPS) -> {args.output}")
        save_clean_gif(fig, animate, frame_indices, args.output, fps=args.fps)

    if args.show:
        ani = animation.FuncAnimation(fig, animate, frames=frame_indices, blit=False, interval=1000 / args.fps)
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
