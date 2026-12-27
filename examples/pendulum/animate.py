#!/usr/bin/env python3
# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/BabakAkbari/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License with Citation Requirement (see LICENSE). Any public work that uses
# this code must cite: B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive
# Control," arXiv:2608.03051, 2026.

"""Animation script for Inverted Pendulum Swing-Up (CUDA MPC).
Adapted from pendulum_ws/plot_mpc.py (2-column animation + state/control/frequency plots).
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
    p = argparse.ArgumentParser(description="Animate CUDA MPC Pendulum Swing-Up")
    p.add_argument("--log-dir", default="logs/pendulum", help="Directory containing pendulum_log.csv & pendulum_horizon_log.csv")
    p.add_argument("--output", default="media/pendulum.gif", help="Output GIF path")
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

    horizon_csv = os.path.join(args.log_dir, "pendulum_horizon_log.csv")
    ctrl_csv = os.path.join(args.log_dir, "pendulum_log.csv")
    df_horizon = pd.read_csv(horizon_csv)
    df_ctrl = pd.read_csv(ctrl_csv)

    num_frames = min(len(df_horizon), len(df_ctrl))
    df_horizon = df_horizon.iloc[:num_frames].reset_index(drop=True)
    df_ctrl = df_ctrl.iloc[:num_frames].reset_index(drop=True)

    pendulum_length = 1.0
    theta_cols = [c for c in df_horizon.columns if c.startswith("theta_") and c[6:].isdigit()]
    N = len(theta_cols) - 1
    step_skip = max(1, N // 20)
    ghost_k = np.arange(0, N + 1, step_skip)

    time_vals = df_ctrl["time"].to_numpy()
    t_max = float(time_vals[-1])
    theta_mat = df_horizon[[f"theta_{k}" for k in range(N + 1)]].to_numpy()
    theta_actual = df_ctrl["theta"].to_numpy()
    omega_actual = df_ctrl["omega"].to_numpy()
    tau_actual = df_ctrl["tau"].to_numpy()
    if "freq_hz" in df_ctrl.columns:
        freq_actual = df_ctrl["freq_hz"].to_numpy()
    else:
        freq_actual = 1000.0 / np.maximum(df_ctrl["solve_ms"].to_numpy(), 1e-6)
    med_freq = median_solve_hz(freq_hz=freq_actual)

    state_errors = np.sqrt(theta_actual**2 + omega_actual**2)
    rmse = float(np.sqrt(np.mean(state_errors**2)))
    max_err = float(np.max(state_errors))

    frame_indices = list(range(0, num_frames, max(1, args.stride)))
    if frame_indices[-1] != num_frames - 1:
        frame_indices.append(num_frames - 1)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig = plt.figure(figsize=(12.5, 8.0), dpi=args.dpi)
    gs = gridspec.GridSpec(4, 2, width_ratios=[1.0, 1.2], wspace=0.25, hspace=0.35)

    # Left: Pendulum animation
    ax_pend = fig.add_subplot(gs[:, 0])
    ax_pend.set_aspect("equal")
    ax_pend.set_facecolor("#ffffff")
    ax_pend.grid(True, linestyle="-", lw=1.2, alpha=0.35, color="#adb5bd")
    ax_pend.set_title("CUDA MPC: Pendulum Swing-Up", fontsize=14, fontweight="bold", color="#111111", pad=10)
    ax_pend.set_xlabel("X Position [m]", fontsize=12)
    ax_pend.set_ylabel("Y Position [m]", fontsize=12)
    ax_pend.tick_params(axis="both", which="major", labelsize=10)

    plot_lim = pendulum_length * 1.22
    ax_pend.set_xlim(-plot_lim, plot_lim)
    ax_pend.set_ylim(-plot_lim, plot_lim)

    ax_pend.add_patch(patches.Circle((0, 0), pendulum_length * 0.03, fc="black", zorder=10))
    ax_pend.plot([0], [pendulum_length], marker="*", color="black", markersize=14, linestyle="None", zorder=2, label="Target")

    pred_poles_line, = ax_pend.plot([], [], "-", color="#ffb300", alpha=0.4, lw=3, label="Predicted Horizon", zorder=2)
    pred_tip_line, = ax_pend.plot([], [], "--", color="#ffb300", lw=2.2, alpha=0.8, zorder=3)
    trail_line, = ax_pend.plot([], [], "--", color="#d81b60", lw=2.2, alpha=0.45, label="Tip Trail", zorder=4)
    pole_line, = ax_pend.plot([], [], "-", lw=6, color="#1e88e5", zorder=5, label="Actual Pole")
    bob, = ax_pend.plot([], [], "o", markersize=12, color="red", zorder=6)

    time_text = ax_pend.text(
        0.04, 0.96, "", transform=ax_pend.transAxes, fontsize=10.5, fontweight="bold",
        family="monospace", verticalalignment="top", zorder=100,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#888888", alpha=0.94),
    )
    ax_pend.legend(loc="lower right", fontsize=10, frameon=True, facecolor="#ffffff", edgecolor="#333333", framealpha=0.95)

    # Right: State, control, and solver frequency plots
    ax_theta = fig.add_subplot(gs[0, 1])
    ax_omega = fig.add_subplot(gs[1, 1], sharex=ax_theta)
    ax_tau = fig.add_subplot(gs[2, 1], sharex=ax_theta)
    ax_freq = fig.add_subplot(gs[3, 1], sharex=ax_theta)
    axes_states = [ax_theta, ax_omega, ax_tau, ax_freq]

    ax_theta.plot(time_vals, theta_actual, lw=1.4, color="gray", alpha=0.3)
    ax_omega.plot(time_vals, omega_actual, lw=1.4, color="gray", alpha=0.3)
    ax_tau.step(time_vals, tau_actual, where="post", lw=1.4, color="gray", alpha=0.3)
    ax_freq.plot(time_vals, freq_actual, lw=1.4, color="gray", alpha=0.3)

    ax_theta.set_title(f"States, Controls & Solver Frequency (N = {N})", fontsize=13.5, fontweight="bold", color="#111111")
    ax_theta.set_ylabel(r"$\theta$ [rad]", fontsize=11.5)
    ax_omega.set_ylabel(r"$\omega$ [rad/s]", fontsize=11.5)
    ax_tau.set_ylabel(r"$\tau$ [N·m]", fontsize=11.5)
    ax_freq.set_ylabel("Freq [Hz]", fontsize=11.5)
    ax_freq.set_xlabel("Time [s]", fontsize=11.5)

    ax_theta.axhline(0, color="black", linestyle="--", alpha=0.5, label="Target (Upright)")
    ax_omega.axhline(0, color="black", linestyle="--", alpha=0.5)
    ax_freq.axhline(med_freq, color="#2ca02c", linestyle="--", alpha=0.6, lw=1.2, label=f"Median: {med_freq:,.0f} Hz")

    set_padded_ylim(ax_theta, theta_actual)
    set_padded_ylim(ax_omega, omega_actual)
    set_padded_ylim(ax_tau, tau_actual)
    set_padded_ylim(ax_freq, freq_actual, pad=0.2)

    for ax in axes_states:
        ax.set_xlim(0.0, t_max)
        ax.grid(True, linestyle="-", lw=1.0, alpha=0.3, color="#adb5bd")
        ax.tick_params(axis="both", which="major", labelsize=10)

    ax_theta.legend(loc="upper right", fontsize=9.5)
    ax_freq.legend(loc="lower right", fontsize=9.5)

    line_theta, = ax_theta.plot([], [], lw=2.3, color="#1f77b4")
    pt_theta, = ax_theta.plot([], [], "o", color="#1f77b4", markersize=5.5)
    line_omega, = ax_omega.plot([], [], lw=2.3, color="#d81b60")
    pt_omega, = ax_omega.plot([], [], "o", color="#d81b60", markersize=5.5)
    line_tau, = ax_tau.plot([], [], drawstyle="steps-post", lw=2.3, color="#9467bd")
    pt_tau, = ax_tau.plot([], [], "o", color="#9467bd", markersize=5.5)
    line_freq, = ax_freq.plot([], [], lw=2.0, color="#2ca02c")
    pt_freq, = ax_freq.plot([], [], "o", color="#2ca02c", markersize=5.5)

    def animate(i):
        t_cur = time_vals[i]
        th = theta_actual[i]
        px = pendulum_length * np.sin(th)
        py = pendulum_length * np.cos(th)
        pole_line.set_data([0.0, px], [0.0, py])
        bob.set_data([px], [py])
        trail_line.set_data(pendulum_length * np.sin(theta_actual[: i + 1]), pendulum_length * np.cos(theta_actual[: i + 1]))

        th_h = theta_mat[i]
        pred_px = pendulum_length * np.sin(th_h)
        pred_py = pendulum_length * np.cos(th_h)
        pred_tip_line.set_data(pred_px, pred_py)

        gx = np.empty(len(ghost_k) * 3)
        gy = np.empty(len(ghost_k) * 3)
        gx[0::3] = 0.0
        gx[1::3] = pred_px[ghost_k]
        gx[2::3] = np.nan
        gy[0::3] = 0.0
        gy[1::3] = pred_py[ghost_k]
        gy[2::3] = np.nan
        pred_poles_line.set_data(gx, gy)

        time_text.set_text(
            f"Time  : {t_cur:5.2f} s\n"
            f"Freq  : {freq_actual[i]:,.0f} Hz\n"
            f"RMSE  : {rmse:.3f}\n"
            f"MaxErr: {max_err:.3f}"
        )

        t_arr = time_vals[: i + 1]
        line_theta.set_data(t_arr, theta_actual[: i + 1])
        pt_theta.set_data([t_cur], [theta_actual[i]])
        line_omega.set_data(t_arr, omega_actual[: i + 1])
        pt_omega.set_data([t_cur], [omega_actual[i]])
        line_tau.set_data(t_arr, tau_actual[: i + 1])
        pt_tau.set_data([t_cur], [tau_actual[i]])
        line_freq.set_data(t_arr, freq_actual[: i + 1])
        pt_freq.set_data([t_cur], [freq_actual[i]])
        return []

    if args.output:
        print(f"Saving pendulum animation ({len(frame_indices)} frames @ {args.fps} FPS) -> {args.output}")
        save_clean_gif(fig, animate, frame_indices, args.output, fps=args.fps)

    if args.show:
        ani = animation.FuncAnimation(fig, animate, frames=frame_indices, blit=False, interval=1000 / args.fps)
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
