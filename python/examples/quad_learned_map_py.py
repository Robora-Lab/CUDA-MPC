#!/usr/bin/env python3
# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/Robora-Lab/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
# B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
# arXiv:2608.03051, 2026.

"""
Python example: a drone learns the map of an unknown room while it flies through it, with cuda_mpc.

Problem:     a drone seen from above flies to a target on the other side of a room. It knows nothing about
             the obstacles. A range sensor measures the distance to them along 120 rays, as far as it sees.
Learning:    a small neural network d(x, y) learns the distance to the nearest obstacle from these
             measurements, with 320 steps of Adam in every control step. The trainer (compile_trainer) needs about
             20 ms for them. The new weights go to the solver in GPU memory (update_weights), which is never
             compiled again. quad_learned_map_jax_py.py trains in JAX instead.
Model:       position and velocity in the plane, with the acceleration as input and linear air drag.
Cost:        distance to the target, and small weights on velocity and input.
Constraints: NeuralInequality:     d(x, y) >= drone radius + margin at every node
             Box:                  the room
             L2Ball (2x):          speed and acceleration limits
MPC:         identical settings on every step: N = 40 (4 s), up to 8 SQP x 300 ADMM per solve. There is no
             reference path.
Branches:    a new obstacle can appear in the middle of the plan, so four plans are kept at once and the best
             one is applied. Branch 1 continues the last winner's plan, 2-4 start from a curve to the target (to
             the left, to the right, straight) and continue their own plans. Every two seconds, a branch whose
             plan is infeasible or goes the winner's way starts again. These are only starting plans: no
             reference, no cost.

Needs PyTorch with CUDA.

Usage:
  python3 python/examples/quad_learned_map_py.py
  python3 python/examples/quad_learned_map_py.py --show
  python3 python/examples/quad_learned_map_py.py --gif media/quad_learned_map_py.gif
  python3 python/examples/quad_learned_map_py.py --no-checks --show
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "examples", "common"))
import cuda_mpc
from timing_utils import median_solve_hz, status_summary, tail_solve_ms

NX, NU = 4, 2                                                    # x = (position, velocity), u = acceleration
DRAG = 0.1                                                       # 1/s
SPEED_MAX, ACC_MAX = 3.0, 5.0                                    # m/s, m/s^2
DRONE_R, MARGIN = 0.4, 0.25                                      # m
START, TARGET = np.array([-9.0, -3.5]), np.array([9.0, 3.5])
ROOM = np.array([10.5, 6.0])                                     # the room is |x| <= 10.5 m, |y| <= 6 m
# Obstacles, unknown to the controller: boxes (center, half length, half width, angle) with round corners
BOXES = np.array([[-5.6, -2.9, 1.5, 0.7, 0.9], [-4.6, 2.6, 1.9, 0.6, -0.5], [-0.9, -0.6, 1.2, 1.0, 0.4],
                  [0.3, 4.2, 0.8, 0.8, 0.2], [1.2, -4.3, 1.6, 0.6, 0.3], [4.2, 1.4, 1.8, 0.6, 1.2], [6.2, -2.6, 1.3, 0.9, -0.6]])
ROUND = 0.25                                                     # radius of the corners (m)
RAYS, RANGE = 120, 5.0                                           # range sensor


def distance(p):
    """True distance from the points p (..., 2) to the nearest obstacle, negative inside."""
    d = p[..., None, :] - BOXES[:, :2]
    c, s = np.cos(BOXES[:, 4]), np.sin(BOXES[:, 4])
    q = np.abs(np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]], -1)) - BOXES[:, 2:4] + ROUND
    return (np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(-1), 0.0) - ROUND).min(-1)


def scan(p):
    """The range sensor at p: directions of the rays, and how far each one gets (RANGE: nothing in sight)."""
    a = np.linspace(0.0, 2.0 * np.pi, RAYS, endpoint=False)
    rays, r = np.c_[np.cos(a), np.sin(a)], np.zeros(RAYS)
    for _ in range(200):
        r += np.maximum(distance(p + r[:, None] * rays), 0.0)
    return rays, np.minimum(r, RANGE)


class LearnedMap:
    """The distance to the obstacles as a neural network, learned from the scans so far. What no ray has reached counts as
    free, except next to a surface, on the far side of it: that is taken to be the obstacle."""
    FAR, DEPTH = 1.5, 0.8                                        # largest distance learned, depth assumed behind a surface (m)
    CELL = 0.1                                                   # the measurements are kept on a grid (m)

    def __init__(self, seed=0):
        try:
            import torch
            assert torch.cuda.is_available()
        except (ImportError, AssertionError):
            sys.exit("This example needs PyTorch with CUDA: https://pytorch.org/get-started")
        self.torch = torch
        torch.manual_seed(seed)
        nn = torch.nn
        self.net = nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1)).cuda()
        with torch.no_grad():
            self.net[4].weight.mul_(0.1)
            self.net[4].bias.fill_(self.FAR)                     # nothing seen yet: free
        self.spec = cuda_mpc.TinyMLP.from_torch(self.net)
        self.trainer = cuda_mpc.compile_trainer(self.spec, learning_rate=2e-3, average=0.98)
        self.weights = torch.empty(self.spec.num_weights, device="cuda")     # the running average: a steadier map
        axes = [torch.arange(-half, half + 1e-3, self.CELL, device="cuda") for half in ROOM]
        self.cells = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 2)
        self.free, self.behind = (torch.zeros(len(self.cells), dtype=torch.bool, device="cuda") for _ in range(2))
        self.rows = len(axes[1])

    def add(self, p, rays, r):
        """Mark the cells that the rays of a scan passed, and those behind the surfaces they hit."""
        torch = self.torch
        steps = np.arange(0.0, RANGE + self.DEPTH, 0.5 * self.CELL)[:, None]
        points = torch.tensor(p + steps[..., None] * rays, dtype=torch.float32, device="cuda")
        cell = ((points + torch.tensor(ROOM, dtype=torch.float32, device="cuda")) / self.CELL).round().long()
        in_room = ((cell >= 0) & (cell < torch.tensor([len(self.cells) // self.rows, self.rows], device="cuda"))).all(-1)
        cell = cell[..., 0] * self.rows + cell[..., 1]
        passed = torch.tensor(steps < r - 0.5 * self.CELL, device="cuda")
        behind = torch.tensor((steps >= r) & (steps < r + self.DEPTH) & (r < RANGE - 1e-3), device="cuda")
        self.free[cell[passed & in_room]] = True
        self.behind[cell[behind & in_room]] = True

    def learn(self, steps):
        """Gradient steps towards the distance on the grid, negative inside the obstacles."""
        torch, far = self.torch, self.FAR
        solid = self.behind & ~self.free
        y = torch.full((len(self.cells),), far, device="cuda")
        if solid.any():
            y = torch.cdist(self.cells, self.cells[solid]).min(1).values.clamp(max=far)
            y[solid] = -torch.cdist(self.cells[solid], self.cells[~solid & (y < 2 * self.CELL)]).min(1).values
        near = torch.nonzero(y < 0.9 * far)[:, 0]
        pick = torch.randint(len(y), (steps, 2048), device="cuda")
        if len(near):                                            # half of the points where there is something to learn
            pick[:, 1024:] = near[torch.randint(len(near), (steps, 1024), device="cuda")]
        self.trainer.train(self.cells[pick], y[pick], out=self.weights)
        torch.nn.utils.vector_to_parameters(self.weights, self.net.parameters())
        torch.cuda.synchronize()                                 # only to time the solve without the training

    def __call__(self, p):
        with self.torch.no_grad():
            return self.net(self.torch.tensor(p, dtype=self.torch.float32, device="cuda"))[..., 0].cpu().numpy()


def plant_step(x, u, dt):
    def f(x):
        return np.r_[x[2:], u - DRAG * x[2:]]

    k1 = f(x)
    k2 = f(x + 0.5 * dt * k1)
    k3 = f(x + 0.5 * dt * k2)
    k4 = f(x + dt * k3)
    return x + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def has_own_way(solver, b, winner):
    """Whether branch b has a feasible plan that goes another way than the winner's."""
    plans = solver.all_branch_trajectories()[..., :2]
    return solver.branch_metrics()[b]["feasible"] and np.linalg.norm(plans[b] - plans[winner], axis=1).max() > 1.0


def curve_to_target(x, side, N, dt):
    """A plan to start from: a curve to the target that swings out to one side (+1 left, -1 right, 0 straight), without obstacles."""
    way = TARGET - x[:2]
    length = np.linalg.norm(way) + 1e-6
    along = np.minimum(0.8 * SPEED_MAX * dt * np.arange(N + 1), length)[:, None]
    p = x[:2] + along * way / length + side * 2.0 * np.sin(np.pi * along / length) * np.array([-way[1], way[0]]) / length
    return np.c_[p, np.gradient(p, dt, axis=0)]


def run_quad_learned_map(Map=LearnedMap, N=40, dt=0.1, control_dt=0.1, max_steps=200, checks=True, sqp_tol=1e-2, seed=0, branches=4):
    model = cuda_mpc.ModelSpec(
        name="DroneLearnedMap",
        nx=NX, nu=NU,
        params_struct=f"float drag = {DRAG}f;",
        dynamics_body="""
            dx[0] = x[2];
            dx[1] = x[3];
            dx[2] = u[0] - p.drag * x[2];
            dx[3] = u[1] - p.drag * x[3];
        """,
        state_names=["px", "py", "vx", "vy"],
    )
    learned = Map(seed)
    walls = ROOM - DRONE_R
    solver = cuda_mpc.compile_solver(model, N=N, constraints={
        "map": cuda_mpc.NeuralInequality(learned.spec, inputs=model.idx(["px", "py"]),
                                         margin=DRONE_R + MARGIN),
        "room": cuda_mpc.Box(x_min=[*-walls, -1e4, -1e4], x_max=[*walls, 1e4, 1e4]),
        "speed": cuda_mpc.L2Ball(indices=[2, 3], radius=SPEED_MAX),
        "acceleration": cuda_mpc.L2Ball(indices=[4, 5], radius=ACC_MAX),
    }, num_branches=branches, verbose=True)
    solver.set_options(
        dt=dt, sqp_iterations=8, admm_iterations=300, exit_tol=1e-2, sqp_tol=sqp_tol, initial_guess="hold_state",
        rho_x=[400.0, 400.0, 100.0, 100.0], rho_u=[10.0, 10.0],
    )
    solver.set_cost(Q=[0.03] * 4, R=[0.1, 0.1], Q_terminal=[5.0] * 4)
    if branches > 1:
        solver.set_branch_selector(sqp_grace=-1)                 # let every branch finish its plan
    solver.set_reference([*TARGET, 0.0, 0.0])

    gx, gy = np.linspace(-ROOM[0], ROOM[0], 106), np.linspace(-ROOM[1], ROOM[1], 61)
    grid = np.stack(np.meshgrid(gx, gy), -1)
    x, u = np.r_[START, 0.0, 0.0], np.zeros(NU)
    log = {k: [] for k in ("times", "states", "inputs", "gap", "plans", "freqs", "maps", "ranges", "error", "best", "learn_ms")}
    statuses, arrived = [], False
    for k in range(max_steps):
        rays, r = scan(x[:2])
        start = time.perf_counter()
        learned.add(x[:2], rays, r)
        learned.learn(steps=320)
        solver.update_weights(learned.weights)                    # the map of this moment
        learn_ms = 1000.0 * (time.perf_counter() - start)
        if k % 20 == 0:                                           # every two seconds
            for b, side in zip(range(1, branches), (1.0, -1.0, 0.0)):
                if k == 0 or not has_own_way(solver, b, st["best_branch"]):
                    solver.set_branch_seed_trajectory(b, curve_to_target(x, side, N, dt))
        u, st = solver.solve(x, u)
        gap = float(distance(x[:2]))
        for key, val in zip(log, (k * control_dt, x.copy(), u.copy(), gap, (solver.all_branch_trajectories() if branches > 1 else solver.predicted_trajectory()[None])[..., :2].copy(),
                                  st["freq_hz"], learned(grid), x[:2] + r[:, None] * rays,
                                  float(learned(x[:2])) - min(gap, Map.FAR), st.get("best_branch", 0), learn_ms)):
            log[key].append(val)
        statuses.append(st["status"])
        if np.linalg.norm(x[:2] - TARGET) < 0.15 and np.linalg.norm(x[2:]) < 0.2:
            arrived = True
            break
        x = plant_step(x, u.astype(float), control_dt)
    log = {k: np.array(v) for k, v in log.items()}
    log["N"] = N

    speed, acc = np.linalg.norm(log["states"][:, 2:], axis=1), np.linalg.norm(log["inputs"], axis=1)
    p99_ms, max_ms = tail_solve_ms(freq_hz=log["freqs"])
    learn_ms, solve_ms = log["learn_ms"][1:], 1000.0 / log["freqs"][1:]     # without the first step, which starts everything up
    print(
        f"[quad_learned_map] arrived={arrived} after {log['times'][-1]:.2f} s | med_freq={median_solve_hz(freq_hz=log['freqs']):.1f} Hz | "
        f"p99={p99_ms:.2f} ms max={max_ms:.2f} ms | {status_summary(statuses)} | closest {log['gap'].min():.2f} m "
        f"(drone radius {DRONE_R:.1f} m) | map error at the drone {1000 * np.abs(log['error']).mean():.0f} mm on average | "
        f"max speed={speed.max():.2f} m/s acc={acc.max():.2f} m/s^2 | time of a {1000 * control_dt:.0f} ms control step, median (max): "
        f"learning {np.median(learn_ms):.1f} ({learn_ms.max():.1f}) ms + solve {np.median(solve_ms):.1f} ({solve_ms.max():.1f}) ms"
    )
    if checks:
        assert "non_finite" not in statuses, "solver hit non_finite"
        assert arrived, "did not reach the target"
        assert log["gap"].min() > DRONE_R, f"collision: {log['gap'].min():.2f} m from an obstacle"
        assert speed.max() < SPEED_MAX + 0.05 and acc.max() < ACC_MAX + 0.05, "speed or acceleration above its limit"
    return log


def render_gif(gif_path, log, show=False):
    """Write the animation to gif_path, or with show=True play it in a window."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    import matplotlib.transforms as transforms
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap
    from gif_utils import save_clean_gif

    times, states, inputs, gap, plans, freqs, maps, ranges, best, learn_ms, N = (
        log[k] for k in ("times", "states", "inputs", "gap", "plans", "freqs", "maps", "ranges", "best", "learn_ms", "N"))
    n, med_hz, med_learn = len(times), median_solve_hz(freq_hz=freqs), np.median(learn_ms[1:])
    speed, acc = np.linalg.norm(states[:, 2:], axis=1), np.linalg.norm(inputs, axis=1)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig = plt.figure(figsize=(15, 8.4), dpi=90)
    gs = fig.add_gridspec(5, 2, width_ratios=[2.25, 1.0], wspace=0.15, hspace=0.3, left=0.045, right=0.985, top=0.93, bottom=0.08)

    # Left: the room from above. Color: how close the network says the obstacles are
    ax = fig.add_subplot(gs[:, 0])
    ax.set_aspect("equal")
    ax.set_title("CUDA MPC (Python): Learning the Map While Flying", fontsize=14, fontweight="bold", pad=10)
    ax.set_xlabel("X Position [m]", fontsize=12)
    ax.set_ylabel("Y Position [m]", fontsize=12)
    ax.grid(False)
    extent = (-ROOM[0], ROOM[0], -ROOM[1], ROOM[1])
    blues = LinearSegmentedColormap.from_list("free_is_white", ["#08306b", "#2171b5", "#6baed6", "#c6dbef", "white"])
    shade = ax.imshow(maps[0], extent=extent, origin="lower", cmap=blues, vmin=-0.3, vmax=1.15, interpolation="bilinear", zorder=0)
    ax.set_xlim(extent[:2])
    ax.set_ylim(extent[2:])
    for j, (cx, cy, a, b, angle) in enumerate(BOXES):
        turn = transforms.Affine2D().rotate(angle).translate(cx, cy) + ax.transData
        ax.add_patch(patches.FancyBboxPatch((-a + ROUND, -b + ROUND), 2 * (a - ROUND), 2 * (b - ROUND), transform=turn, zorder=2,
                                            boxstyle=f"round,pad={ROUND}", facecolor="none", edgecolor="#293241", lw=1.8, ls=":"))
    beams = ax.add_collection(LineCollection([], colors="#ff9f1c", lw=0.7, alpha=0.35, zorder=1))
    seen, = ax.plot([], [], ".", color="#d62828", ms=4, zorder=3)
    ax.plot(*TARGET, "X", color="#33b149", ms=14, mec="white", mew=1.2, zorder=4)
    history, = ax.plot([], [], color="#1d3557", lw=2.4, zorder=4)
    branches = [("#454653", "Branch 1: Last Winner"), ("#8E44AD", "Branch 2: Left"), ("#00a6b4", "Branch 3: Right"),
                ("#f77f00", "Branch 4: Straight")][:plans.shape[1]]
    plan_lines = [ax.plot([], [], color=color, ls="--", lw=2.0, zorder=3.5)[0] for color, _ in branches]
    winner, = ax.plot([], [], color="#2a9134", ls="--", lw=2.6, zorder=4)
    arms = [ax.plot([], [], color="#1e293b", lw=3.0, solid_capstyle="round", zorder=6)[0] for _ in range(2)]
    rotors = [ax.add_patch(patches.Circle((0, 0), 0.19, facecolor="#ee6c4d", edgecolor="black", lw=1.2, zorder=7)) for _ in range(4)]
    hud = ax.text(0.985, 0.04, "", transform=ax.transAxes, fontsize=11, fontweight="bold", ha="right", ma="center", zorder=100,
                  bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#293241", alpha=0.95))

    def line(**style):
        return plt.Line2D([], [], **style)

    ax.legend([patches.Patch(fc="#ee6c4d", ec="black"), line(color="#1d3557", lw=2.4), line(color="#2a9134", ls="--", lw=2.6),
               *(line(color=color, ls="--", lw=2.0) for color, _ in branches),
               patches.Patch(fc="#2171b5"), line(color="#293241", ls=":", lw=1.8), line(color="#d62828", ls="", marker="."),
               line(color="#ff9f1c", lw=1.2), line(color="#33b149", ls="", marker="X", ms=11)],
              ["Drone", "History", "Winning Plan", *(name for _, name in branches), "Learned Map (dark: obstacle)", "True Obstacles (unknown)",
               "Measured Points", "Range Sensor", "Target"],
              loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4, fontsize=9.5, frameon=True, facecolor="white", edgecolor="black",
              framealpha=1.0)

    # Right: 5 stacked plots
    axes = [fig.add_subplot(gs[k, 1]) for k in range(5)]
    axes[0].set_title(f"Distance, Motion & Computation Time (N = {N})", fontsize=13, fontweight="bold")
    axes[0].axhline(DRONE_R + MARGIN, color="#2a9134", ls="--", lw=1.3, alpha=0.7, label="Wanted")
    axes[0].axhline(DRONE_R, color="red", ls="--", lw=1.3, alpha=0.5, label="Drone Radius")
    axes[1].axhline(SPEED_MAX, color="red", ls="--", alpha=0.5, label="Limit")
    axes[2].axhline(ACC_MAX, color="red", ls="--", alpha=0.5, label="Limit")
    curves = []
    for a, lbl, color, d, top in zip(axes, ("distance [m]", "speed [m/s]", "acc [m/s²]", "Winning Branch", "time [ms]"),
                                     ("#1f77b4", "#9467bd", "#ff7f0e", "#454653", "#8c564b"), (gap, speed, acc, best + 1, 1000.0 / freqs),
                                     (1.35 * gap.max(), 1.3 * SPEED_MAX, 1.3 * ACC_MAX, 4.6, 1.3 * 1000.0 * times[1])):
        style = "steps-post" if lbl in ("acc [m/s²]", "Winning Branch") else "default"    # these hold for a step
        a.plot(times, d, lw=1.4, color="gray", alpha=0.3, drawstyle=style)
        curves.append((a.plot([], [], lw=2.3, color=color, drawstyle=style)[0], a.plot([], [], "o", color=color, ms=5)[0], d))
        a.set_ylabel(lbl, fontsize=11)
        a.set_xlim(0, times[-1])
        a.set_ylim(0, top)
        a.grid(True, linestyle="-", linewidth=1.0, alpha=0.3, color="#adb5bd")
    for a in axes[:-1]:
        a.tick_params(labelbottom=False)
    axes[3].set_ylim(0.4, 4.6)
    axes[3].set_yticks(range(1, 5))
    learning = np.where(times > 0, learn_ms, np.nan)             # without the first step, which starts everything up
    axes[4].plot(times, learning, lw=1.4, color="gray", alpha=0.3)
    curves.append((axes[4].plot([], [], lw=2.3, color="#2a9d8f", label="Learning")[0], axes[4].plot([], [], "o", color="#2a9d8f", ms=5)[0], learning))
    curves[4][0].set_label("Solve")
    axes[4].axhline(1000.0 * times[1], color="red", ls="--", alpha=0.5, label="Control Step")
    axes[4].legend(loc="center right", fontsize=9, ncol=3)
    for a in axes[:3]:
        a.legend(loc="upper right", fontsize=9, ncol=2)
    axes[4].set_xlabel("Time [s]", fontsize=11)
    hit = np.linalg.norm(ranges - states[:, None, :2], axis=2) < RANGE - 1e-3

    def draw_frame(s):
        i = int(s)                                               # the last control step; the drone is drawn between two steps
        t, p = times[i], states[i, :2] + (s - i) * (states[min(i + 1, n - 1), :2] - states[i, :2])
        shade.set_data(maps[i])
        beams.set_segments([(p, q) for q in ranges[i, ::3]])
        seen.set_data(*np.concatenate([r[h] for r, h in zip(ranges[:i + 1], hit[:i + 1])]).T)
        history.set_data(*np.vstack([states[:i + 1, :2], p]).T)
        for curve, plan in zip(plan_lines, plans[i]):
            curve.set_data(*plan.T)
        winner.set_data(*plans[i, best[i]].T)
        tips = p + 0.75 * DRONE_R * np.array([[1, 1], [-1, -1], [1, -1], [-1, 1]]) / np.sqrt(2.0)
        arms[0].set_data(*tips[:2].T)
        arms[1].set_data(*tips[2:].T)
        for c, tip in zip(rotors, tips):
            c.center = tuple(tip)
        hud.set_text(f"Time: {t:.2f} s\nLearning: {med_learn:.0f} ms, solve: {1000 / med_hz:.0f} ms (med)\nControl step: {1000 * times[1]:.0f} ms\nNearest obstacle: {gap[i]:.2f} m"
                     + (f"\nWinner: [B{best[i] + 1}]" if len(branches) > 1 else ""))
        for curve, dot, d in curves:
            curve.set_data(times[:i + 1], d[:i + 1])
            dot.set_data([t], [d[i]])

    fps, frame_ids = 20, [*np.arange(0.0, n - 1, 0.5), *[n - 1] * 16]      # two frames per control step
    if show:
        from matplotlib.animation import FuncAnimation
        anim = FuncAnimation(fig, draw_frame, frames=frame_ids, interval=1000.0 / fps, repeat=True)  # noqa: F841
        plt.show()
        return
    os.makedirs(os.path.dirname(os.path.abspath(gif_path)), exist_ok=True)
    save_clean_gif(fig, draw_frame, frame_ids, gif_path, fps=fps)
    plt.close(fig)
    print(f"Saved learned map animation to {gif_path}")


def main(Map=LearnedMap):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--gif", default=None, help="write an animation to this path")
    ap.add_argument("--show", action="store_true", help="play the animation in a window instead of saving it")
    ap.add_argument("--no-checks", action="store_true", help="testing: run without failure checks")
    ap.add_argument("--sqp-tol", type=float, default=1e-2, help="outer SQP early-exit tolerance")
    args = ap.parse_args()
    log = run_quad_learned_map(Map, checks=not args.no_checks, sqp_tol=args.sqp_tol)
    if args.gif or args.show:
        render_gif(args.gif, log, show=args.show)


if __name__ == "__main__":
    main()
