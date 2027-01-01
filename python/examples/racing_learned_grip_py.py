#!/usr/bin/env python3
# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/Robora-Lab/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
# B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
# arXiv:2608.03051, 2026.

"""
Python example: a race car learns the grip of its tires while the track gets wet, with cuda_mpc.

Problem:     the race of mpcc_racing_py.py, but it starts to rain. Within 12 s all tires lose 40 % of their grip.
             Nobody tells the controller. Two cars drive the same race: one keeps the model of the dry car, the
             other one learns.
Learning:    a small neural network is added to the model of the car. It gives what the model gets wrong: the
             difference between the measured accelerations (forward, sideways, turning) and those of the model.
               Before the race it practices: it learns the differences that 64 random tires would make, in
               simulation. Its hidden layers then know how tires behave.
               In the race only the last layer is learned, by least squares on the measurements of the last half
               second or so. That takes about a millisecond in every control step. The new weights go to the
               solver (update_weights), which is never compiled again.
Model:       dynamic bicycle with Pacejka tires, plus the network (NeuralDynamics).
Cost:        that of mpcc_racing_py.py: progress along the track, small deviations from the centerline.
Constraints: Box:                 input, speed and yaw rate limits
             NonlinearInequality: the track limits. They are soft, with one auxiliary variable for the distance
                                  beyond them, so that a car that slides a bit too far can still be steered back.
             A car that is more than 10 m from the centerline is out of the race.
Plant:       the same car in NumPy with the true grip, RK4. Measurements at 100 Hz, with noise.
MPC:         the same problem and settings for both cars, on every step: N = 150, dt = 50 ms (7.5 s), up to
             5 SQP x 500 ADMM per solve. There is no reference path and no speed profile.

Needs PyTorch with CUDA.

Usage:
  python3 python/examples/racing_learned_grip_py.py
  python3 python/examples/racing_learned_grip_py.py --show
  python3 python/examples/racing_learned_grip_py.py --gif media/racing_learned_grip_py.gif
  python3 python/examples/racing_learned_grip_py.py --no-checks --show
"""
import argparse
import gc
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "examples", "common"))
import cuda_mpc
from mpcc_racing_py import (KAPPA_MAX, KAPPA_MIN, LAP_LENGTH, LF, STEER_MAX, TRACK_HALF_WIDTH, W_CAR, YAW_RATE_MAX,
                            build_model, build_solver, f_np, project_progress, rk4, start_on_track, track_eval_np, vehicle_corners,
                            wheel_track)
from timing_utils import median_solve_hz, status_summary, tail_solve_ms

RAIN_START, RAIN_TIME = 6.0, 12.0                                # s: when the rain starts, and until the track is fully wet
WET_GRIP = np.array([0.60, 0.60])                                # front and rear grip on the wet track, relative to the dry one
EDGE_PRICE = 200.0                                               # of the squared distance beyond the track limits
ON_TRACK = TRACK_HALF_WIDTH - W_CAR / 2                          # the whole car is on the track up to this offset (m)
LOST = 10.0                                                      # m: a car this far from the centerline is out of the race
SAMPLE_TIME, NOISE = 0.01, 0.1                                   # s: between two measurements, and their noise (m/s^2, rad/s^2)


def wetness(t):
    return min(max((t - RAIN_START) / RAIN_TIME, 0.0), 1.0)


class LearnedTires:
    """What the model of the car gets wrong, as a neural network (vx, vy, r, kappa, delta) -> (dvx, dvy, dr)."""
    HIDDEN, TIRES = 32, 64                                       # size of the hidden layers, number of tires to practice with
    INPUT_SCALE, OUTPUT_SCALE = np.array([20.0, 2.0, 1.0, 0.5, 0.3]), 4.0                  # typical sizes, for the training
    MEMORY = 0.5                                                 # s: how fast old measurements are forgotten
    SIGMA = 0.2                                                  # expected error of a measurement and of the network (m/s^2, rad/s^2)

    def __init__(self, seed=0):
        try:
            import torch
            assert torch.cuda.is_available()
        except (ImportError, AssertionError):
            sys.exit("This example needs PyTorch with CUDA: https://pytorch.org/get-started")
        self.practice(torch, np.random.default_rng(seed))
        self.spec = cuda_mpc.TinyMLP(inputs=5, hidden=self.HIDDEN, layers=2, outputs=3, activation="tanh")
        self.info, self.rhs = np.zeros_like(self.prior), np.zeros(len(self.prior))         # of the least squares problem
        self.spec.weights = self.weights()                       # nothing measured yet: no correction

    def practice(self, torch, rng, states=100_000, steps=6000):
        """Before the race: one network learns what each of many random tires would change, three outputs per tire."""
        h = self.HIDDEN
        vx = rng.uniform(3.0, 31.0, states)
        vy = np.clip(vx * np.tan(np.clip(0.35 * rng.normal(size=states) * rng.uniform(size=states), -0.9, 0.9)), -6.0, 6.0)
        r = YAW_RATE_MAX * rng.uniform(-1.0, 1.0, states) * rng.uniform(size=states)
        kappa, delta = rng.uniform(KAPPA_MIN, KAPPA_MAX, states), rng.uniform(-STEER_MAX, STEER_MAX, states)
        rolling = rng.uniform(size=states) < 0.6                 # most of the time, the front wheels point roughly where they go
        delta[rolling] = np.clip((vy + LF * r) / vx + 0.15 * rng.normal(size=states), -STEER_MAX, STEER_MAX)[rolling]
        car, inputs = [0.0 * vx, 0.0 * vx, 0.0 * vx, vx, vy, r, 0.0 * vx], [kappa, delta, 0.0 * vx]
        model = f_np(car, inputs)[3:6]
        y = np.stack([f_np(car, inputs, grip=rng.uniform(0.4, 1.1, 2), stiffness=rng.uniform(0.6, 1.25, 2))[3:6] - model
                      for _ in range(self.TIRES)])               # (tires, 3, states)
        x = torch.tensor(np.c_[vx, vy, r, kappa, delta] / self.INPUT_SCALE, dtype=torch.float32, device="cuda")
        y = torch.tensor(y.reshape(-1, states).T / self.OUTPUT_SCALE, dtype=torch.float32, device="cuda")

        start = [rng.normal(size=(h, n)) / np.sqrt(n) for n in (5, h)]
        net = cuda_mpc.TinyMLP(inputs=5, hidden=h, layers=2, outputs=3 * self.TIRES, activation="tanh", weights=np.concatenate(
            [start[0].ravel(), np.zeros(h), start[1].ravel(), np.zeros(h), np.zeros((h + 1) * 3 * self.TIRES)]))
        trainer = cuda_mpc.compile_trainer(net, learning_rate=2e-3, average=0.995)
        w = torch.empty(net.num_weights, device="cuda")
        torch.manual_seed(int(rng.integers(1 << 30)))
        for _ in range(steps // 200):
            pick = torch.randint(states, (200, 2048), device="cuda")
            trainer.train(x[pick], y[pick], out=w)

        w = w.cpu().numpy().astype(np.float64)
        first, second, last = np.split(w, [6 * h, 6 * h + (h + 1) * h])
        self.W1, self.b1 = first[:5 * h].reshape(h, 5) / self.INPUT_SCALE, first[5 * h:]
        self.W2, self.b2 = second[:h * h].reshape(h, h), second[h * h:]
        # The last layers of the 64 tires (matrix and bias of each output) show which ones are likely: their spread is the prior
        last = np.c_[last[:-3 * self.TIRES].reshape(-1, h), last[-3 * self.TIRES:]].reshape(self.TIRES, -1)
        spread = last.T @ last / self.TIRES
        self.prior = np.linalg.inv(spread + 1e-4 * np.trace(spread) / len(spread) * np.eye(len(spread)))

    def add(self, x, y):
        """New measurements: states and inputs of the car, and what was missing in the accelerations of the model."""
        features = np.c_[np.tanh(np.tanh(np.array(x) @ self.W1.T + self.b1) @ self.W2.T + self.b2), np.ones(len(x))]
        keep, weight = np.exp(-len(x) * SAMPLE_TIME / self.MEMORY), (self.OUTPUT_SCALE / self.SIGMA) ** 2
        self.info = keep * self.info + weight * np.kron(np.eye(3), features.T @ features)
        self.rhs = keep * self.rhs + weight * (np.array(y).T / self.OUTPUT_SCALE @ features).ravel()

    def weights(self):
        """All weights, with the last layer that fits the measurements best."""
        last = self.OUTPUT_SCALE * np.linalg.solve(self.prior + self.info, self.rhs).reshape(3, -1)
        return np.concatenate([self.W1.ravel(), self.b1, self.W2.ravel(), self.b2, last[:, :-1].ravel(), last[:, -1]]).astype(np.float32)


def race(learn, steps, N, dt, sqp_tol, seed):
    """One car alone on the track, with or without learning."""
    model, tires = build_model(n_aux=1), None                    # auxiliary variable: the distance beyond the track limits
    if learn:
        tires = LearnedTires(seed)
        model = cuda_mpc.NeuralDynamics(model, tires.spec, outputs=model.idx(["vx", "vy", "r"]),
                                        inputs=model.idx(["vx", "vy", "r", "kappa", "delta"]))
    solver = build_solver(model, N, dt, sqp_tol, edge_price=EDGE_PRICE, sqp_iterations=5)
    x, u = start_on_track(solver, dt)
    rng = np.random.default_rng(seed)
    log = {k: [] for k in ("states", "controls", "plans", "freqs", "status", "offset", "arc", "learn_ms", "error")}
    arc, samples = 0.0, round(dt / SAMPLE_TIME)
    measured, missing = [], []
    gc.collect(), gc.freeze()                                    # no long pauses of Python's garbage collector during the race

    for k in range(steps):
        x[6] = project_progress(x[0], x[1], x[6])                # progress: the closest point of the centerline
        cx, cy, _, _, nx, ny, speed, _ = track_eval_np(x[6])
        if k:
            arc += speed * (x[6] - log["states"][-1][6]) * 2.0 * np.pi / LAP_LENGTH
        learn_ms = 0.0
        if learn and k:                                          # learn from the last control step, then solve
            t0 = time.perf_counter()
            tires.add(measured, missing)
            solver.update_weights(tires.weights())
            learn_ms = 1000.0 * (time.perf_counter() - t0)
        u_opt, stats = solver.solve(x, u)
        u = u_opt[:3].astype(np.float64)
        plan = solver.predicted_trajectory()
        for key, value in (("states", x), ("controls", u), ("plans", plan[:, :2]), ("freqs", stats["freq_hz"]), ("status", stats["status"]),
                           ("offset", nx * (x[0] - cx) + ny * (x[1] - cy)), ("arc", arc), ("learn_ms", learn_ms)):
            log[key].append(value)
        if abs(log["offset"][-1]) > LOST:
            log["error"].append(log["error"][-1])
            break

        # The real car, with the grip of the wet track, and its sensors
        grip = 1.0 - (1.0 - WET_GRIP) * wetness(k * dt)
        before, measured, missing = x, [], []
        for _ in range(samples):
            acc = f_np(x, u, grip)[3:6] + rng.normal(0.0, NOISE, 3)
            measured.append(np.r_[x[3:6], u[:2]])
            missing.append(acc - f_np(x, u)[3:6])
            x = rk4(x, u, SAMPLE_TIME, 1, grip)
        # How far off the first step of the plan was: speed forward and sideways, per second
        log["error"].append(np.linalg.norm(plan[1, 3:5] - x[3:5]) / dt)
        assert np.isfinite(x).all(), f"the state is not finite after {k * dt:.1f} s (from {before})"
    return {key: np.array(value) for key, value in log.items()}


def run_racing_learned_grip(steps=720, N=150, dt=0.05, checks=True, sqp_tol=5e-3, seed=0):
    times = np.arange(steps) * dt
    dry, learned = (race(learn, steps, N, dt, sqp_tol, seed) for learn in (False, True))
    solve_ms, learn_ms = 1000.0 / learned["freqs"], learned["learn_ms"][2:]                # the first steps start everything up
    for name, log in (("without learning", dry), ("with learning", learned)):
        off = np.abs(log["offset"]) > ON_TRACK
        log["off_time"] = np.cumsum(off) * dt
        p99_ms, max_ms = tail_solve_ms(freq_hz=log["freqs"])
        print(f"[racing_learned_grip] {name}: med_freq={median_solve_hz(freq_hz=log['freqs']):.1f} Hz | p99={p99_ms:.2f} ms max={max_ms:.2f} ms | "
              f"{status_summary(log['status'])} | laps={log['arc'][-1] / LAP_LENGTH:.2f} | off the track {off.sum() * dt:.1f} s, "
              f"{f'out of the race after {times[len(off) - 1]:.1f} s' if len(off) < steps else 'finished'} | max offset {np.abs(log['offset']).max():.2f} m (track {ON_TRACK:.2f} m) | "
              f"model error in the last 10 s {log['error'][-round(10.0 / dt):].mean():.2f} m/s^2")
    print(f"[racing_learned_grip] time of a {1000 * dt:.0f} ms control step, median (max): learning {np.median(learn_ms):.1f} ({learn_ms.max():.1f}) ms + "
          f"solve {np.median(solve_ms):.1f} ({solve_ms.max():.1f}) ms")
    if checks:
        assert "non_finite" not in learned["status"] and "non_finite" not in dry["status"], "solver hit non_finite"
        assert learned["off_time"][-1] < 0.5, "the learning car leaves the track"
        assert len(learned["offset"]) == steps, "the learning car is out of the race"
        assert len(dry["offset"]) < steps, "the car without learning should not manage the wet track"
        assert learned["arc"][-1] >= 2.0 * LAP_LENGTH, "less than two laps"
    return times, dry, learned, N


# ---------------- animation ----------------
def render_gif(gif_path, times, dry, learned, N, show=False):
    """Write the animation to gif_path, or with show=True play it in a window."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    import matplotlib.patches as patches
    from matplotlib.collections import LineCollection
    from matplotlib.colors import to_rgb
    from gif_utils import save_clean_gif

    plt.style.use("seaborn-v0_8-whitegrid")
    fig = plt.figure(figsize=(15, 8.4), dpi=90)
    gs = gridspec.GridSpec(1, 2, width_ratios=[2.0, 1.0], wspace=0.15, left=0.045, right=0.985, top=0.93, bottom=0.08)
    gs_plots = gs[1].subgridspec(5, 1, hspace=0.3)
    dt, wet = times[1], np.array([wetness(t) for t in times])

    # Left: the whole circuit from above, with both cars
    s_grid = np.linspace(0.0, LAP_LENGTH, 600)
    cx, cy, _, _, nx, ny, _, _ = track_eval_np(s_grid)
    center, normal = np.column_stack([cx, cy]), np.column_stack([nx, ny])
    edges = [center + d * normal for d in (-TRACK_HALF_WIDTH, TRACK_HALF_WIDTH)]
    dry_color, wet_color = np.array(to_rgb("#e9ecef")), np.array(to_rgb("#a9c6e3"))
    wheel = 0.5 * np.array([[0.70, 0.30], [0.70, -0.30], [-0.70, -0.30], [-0.70, 0.30]])

    ax = fig.add_subplot(gs[0])
    ax.set_aspect("equal")
    ax.set_facecolor("#ffffff")
    ax.grid(False)
    ax.set_title("CUDA MPC (Python): Learning the Grip in the Rain", fontsize=14, fontweight="bold", pad=10)
    ax.set_xlim(cx.min() - 13.0, cx.max() + 13.0)
    ax.set_ylim(cy.min() - 13.0, cy.max() + 13.0)
    ax.set_xlabel("X Position [m]", fontsize=12)
    ax.set_ylabel("Y Position [m]", fontsize=12)
    road = ax.add_patch(patches.Polygon(np.vstack([edges[0], edges[1][::-1]]), closed=True, zorder=0))
    for edge in edges:
        ax.plot(*edge.T, color="#293241", linewidth=2.5, zorder=1)
    ax.plot(*center.T, color="white", linewidth=2.0, linestyle=(0, (6, 9)), zorder=1)
    for color, ls in (("white", "-"), ("#293241", (0, (1.2, 1.2)))):
        ax.plot(*np.array([edges[0][0], edges[1][0]]).T, color=color, linewidth=5.0, linestyle=ls, zorder=1.5)

    def make_car(log, color, plan_color, zorder):
        X, Y, PSI = log["states"][:, :3].T
        off = np.abs(log["offset"]) > ON_TRACK
        history, = ax.plot([], [], color=color, linewidth=2.2, alpha=0.9, zorder=zorder)
        slides = ax.add_collection(LineCollection([], colors="#d62828", linewidths=3.5, zorder=zorder + 0.1))
        plan, = ax.plot([], [], color=plan_color, linestyle="--", linewidth=2.0, zorder=zorder + 0.2)
        body = ax.add_patch(patches.Polygon(np.zeros((4, 2)), closed=True, facecolor=color, edgecolor="black", lw=1.4, zorder=zorder + 2))
        wheels = [ax.add_patch(patches.Polygon(np.zeros((4, 2)), closed=True, facecolor="black", zorder=zorder + 2.1)) for _ in range(4)]

        def draw(i):
            plan.set_visible(i < len(X))
            i = min(i, len(X) - 1)                               # a car that is out of the race stays where it is
            first = max(0, i - 160)                              # the last 8 s, so that the laps do not hide each other
            path = np.column_stack([X, Y])
            history.set_data(*path[first:i + 1].T)
            slides.set_segments([path[j:j + 2] for j in range(first, i) if off[j]])
            plan.set_data(*log["plans"][i, :61].T)               # the next 3 s
            body.set_xy(vehicle_corners(X[i], Y[i], PSI[i]))
            for k, patch in enumerate(wheels):
                ang = PSI[i] + (log["controls"][i, 1] if k < 2 else 0.0)
                c, s = np.cos(ang), np.sin(ang)
                patch.set_xy(wheel @ np.array([[c, s], [-s, c]]) + wheel_track(X[i], Y[i], PSI[i], k))

        return draw

    draw_dry, draw_learned = make_car(dry, "#6c757d", "#8E44AD", 2.0), make_car(learned, "#ee6c4d", "#2a9134", 2.5)
    box = dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#293241", alpha=0.95)
    hud = ax.text(0.5, 0.47, "", transform=ax.transAxes, fontsize=11, fontweight="bold", va="center", ha="center", zorder=100, bbox=box)

    def line(**style):
        return plt.Line2D([], [], **style)

    ax.legend([patches.Patch(fc="#ee6c4d", ec="black"), line(color="#ee6c4d", lw=2.2), line(color="#2a9134", ls="--", lw=2.0), patches.Patch(fc="#e9ecef", ec="#293241"),
               patches.Patch(fc="#6c757d", ec="black"), line(color="#6c757d", lw=2.2), line(color="#8E44AD", ls="--", lw=2.0), patches.Patch(fc="#a9c6e3", ec="#293241"),
               line(color="#d62828", lw=3.5)],
              ["With Learning", "History", "Predicted Plan", "Dry Track", "Without Learning", "History", "Predicted Plan", "Wet Track", "Off the Track"],
              loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=5, fontsize=9.5, frameon=True, facecolor="white", edgecolor="black", framealpha=1.0)

    # Right: 5 stacked plots
    def smooth(data, n=10):                                      # mean of the last half second
        total = np.cumsum(np.r_[0.0, data])
        k = np.arange(1, len(data) + 1)
        return (total[k] - total[np.maximum(k - n, 0)]) / np.minimum(k, n)

    gray, orange = ("#6c757d", "Without learning"), ("#ee6c4d", "With learning")
    grip = 100.0 * (1.0 - (1.0 - WET_GRIP) * wet[:, None])
    learn_ms = np.where(times > 2 * dt, learned["learn_ms"], np.nan)
    rows = [
        ("grip [%]", [(grip.mean(1), "#1f77b4", "All tires")]),
        ("model error\n[m/s²]", [(smooth(g["error"]), *style) for g, style in ((dry, gray), (learned, orange))]),
        ("offset [m]", [(g["offset"], *style) for g, style in ((dry, gray), (learned, orange))]),
        ("v [m/s]", [(np.hypot(*g["states"][:, 3:5].T), *style) for g, style in ((dry, gray), (learned, orange))]),
        ("time [ms]", [(1000.0 / learned["freqs"], "#8c564b", "Solve"), (learn_ms, "#2a9d8f", "Learning")]),
    ]
    traces = []
    for r, (label, series) in enumerate(rows):
        a = fig.add_subplot(gs_plots[r])
        a.set_ylabel(label, fontsize=11)
        a.set_xlim(0, times[-1])
        a.grid(True, linestyle="-", linewidth=1.0, alpha=0.3, color="#adb5bd")
        for data, color, name in series:
            a.plot(times[:len(data)], data, lw=1.4, color=color, alpha=0.2)
            line, = a.plot([], [], lw=2.2, color=color, label=name)
            dot, = a.plot([], [], "o", color=color, ms=5)
            traces.append((line, dot, data))
        if r == 0:
            a.set_title(f"Grip, Motion & Computation Time (N = {N})", fontsize=13, fontweight="bold")
            a.set_ylim(50, 110)
        if r == 1:
            a.set_ylim(-0.3, 8.0)
        if r == 2:
            a.axhline(-ON_TRACK, color="red", linestyle="--", alpha=0.5)
            a.axhline(ON_TRACK, color="red", linestyle="--", alpha=0.5, label="Limit")
            a.set_ylim(-7.0, 7.0)
        if r == 4:
            a.axhline(1000.0 * dt, color="red", linestyle="--", alpha=0.5, label="Control step")
            a.set_ylim(0, 1300.0 * dt)
        if r != 3:
            a.legend(loc={0: "lower left", 1: "upper left", 2: "upper left", 4: "center right"}[r], fontsize=9, ncol=3, frameon=True)
        if r < 4:
            a.tick_params(labelbottom=False)
    a.set_xlabel("Time [s]", fontsize=11)

    def place(log, i):
        if i >= len(log["offset"]):
            return f"out after {times[len(log['offset']) - 1]:.1f} s"
        return "off the track" if abs(log["offset"][i]) > ON_TRACK else "on the track"

    def draw_frame(i):
        road.set_facecolor(dry_color + wet[i] * (wet_color - dry_color))
        draw_dry(i)
        draw_learned(i)
        hud.set_text(f"Time: {times[i]:.1f} s\nGrip: {grip[i].mean():.0f} %\nLearning: {np.median(learn_ms[3:]):.1f} ms, solve: {np.median(1000.0 / learned['freqs']):.1f} ms (med)\n"
                     f"With learning: {place(learned, i)}\nWithout learning: {place(dry, i)}")
        for line, dot, data in traces:
            last = min(i, len(data) - 1)
            line.set_data(times[:last + 1], data[:last + 1])
            dot.set_data([times[last]], [data[last]])

    fps, frame_ids = 10, list(range(0, len(times), 3))           # 1.5 times as fast as real time
    if show:
        from matplotlib.animation import FuncAnimation
        anim = FuncAnimation(fig, draw_frame, frames=frame_ids, interval=1000.0 / fps, repeat=True)  # noqa: F841
        plt.show()
        return
    os.makedirs(os.path.dirname(os.path.abspath(gif_path)), exist_ok=True)
    save_clean_gif(fig, draw_frame, frame_ids, gif_path, fps=fps)
    plt.close(fig)
    print(f"Saved racing animation to {gif_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--gif", default=None, help="write an animation to this path")
    ap.add_argument("--show", action="store_true", help="play the animation in a window instead of saving it")
    ap.add_argument("--no-checks", action="store_true", help="testing: run without failure checks or assertions")
    ap.add_argument("--sqp-tol", type=float, default=5e-3, help="outer SQP early-exit tolerance on max relative trajectory step (0: off)")
    ap.add_argument("--seed", type=int, default=0, help="of the practice tires and the sensor noise")
    args = ap.parse_args()
    out = run_racing_learned_grip(checks=not args.no_checks, sqp_tol=args.sqp_tol, seed=args.seed)
    if args.gif or args.show:
        render_gif(args.gif, *out, show=args.show)


if __name__ == "__main__":
    main()
