#!/usr/bin/env python3
# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/Robora-Lab/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
# B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
# arXiv:2608.03051, 2026.

"""Solver results shown on the documentation website, written to docs/assets/:

  flight.json        the closed loop of quad_safety_bubble_py, replayed on the landing page
  shortest_time.svg  the solution of "Shortest time" in docs/extra_vars.md

Usage:
  python3 scripts/generate_docs_assets.py
"""
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(ROOT, "docs", "assets")
sys.path[:0] = [os.path.join(ROOT, "python"), os.path.join(ROOT, "python", "examples")]


def flight():
    import quad_safety_bubble_py as ex
    log = ex.run_quad_safety_bubble()

    def cm(a):
        return np.round(100 * np.asarray(a)).astype(int).tolist()

    data = {
        "dt": float(log["times"][1]), "plan_dt": 0.1, "wall": cm(ex.WALL), "target": cm(ex.TARGET),      # lengths in cm
        "obstacles": [{"p": cm(p), "v": cm(v), "r": cm(r)} for p, v, r in zip(ex.OBS_POS, ex.OBS_VEL, ex.OBS_R)],
        "d": cm(log["bubble"]), "plans": [cm(p[1:].ravel()) for p in log["plans"]], "x": cm(log["states"][:, :2]),
    }
    with open(os.path.join(ASSETS, "flight.json"), "w") as f:
        json.dump(data, f, separators=(",", ":"))


def shortest_time():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(os.path.join(ROOT, "docs", "extra_vars.md")) as f:
        code = next(c for c in re.findall(r"```python\n(.*?)```", f.read(), re.S) if "MinTimeCart" in c)
    ns = {}
    exec(code, ns)
    plan, T = ns["solver"].predicted_trajectory(), float(ns["T"])
    t = np.linspace(0.0, T, len(plan))

    ink = "#7b8296"                                              # readable on the light and the dark page
    plt.rcParams.update({"svg.hashsalt": "cuda_mpc", "font.size": 11, "text.color": ink, "axes.labelcolor": ink,
                         "axes.edgecolor": ink, "xtick.color": ink, "ytick.color": ink})
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 2.7), layout="constrained")
    axes[0].step(t, np.r_[plan[1:, 2], plan[-1, 2]], where="post", color="#4568ff", lw=2)
    axes[1].plot(t, plan[:, 1], color="#4568ff", lw=2)
    axes[2].plot(t, plan[:, 0], color="#4568ff", lw=2)
    for ax, title in zip(axes, ("Acceleration u [m/s²]", "Speed x[1] [m/s]", "Position x[0] [m]")):
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_xlabel("Time [s]")
        ax.set_xticks([0, 1, 2])
        ax.grid(color=ink, alpha=0.2, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks([-1, 0, 1])
    fig.savefig(os.path.join(ASSETS, "shortest_time.svg"), transparent=True, metadata={"Date": None})


if __name__ == "__main__":
    flight()
    shortest_time()
