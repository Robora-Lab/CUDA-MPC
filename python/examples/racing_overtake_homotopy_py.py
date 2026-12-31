#!/usr/bin/env python3
# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/Robora-Lab/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
# B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
# arXiv:2608.03051, 2026.

"""
Python example: Overtaking among Parked, Weaving and Braking Cars, One vs. Four Branches, with cuda_mpc.

Problem:     drive at 12 m/s on a three-lane road among ten cars at about 6 m/s: one weaves, one slows down, and
             three side by side block the road until one of them brakes. Seven more are parked at the curbs. Each way
             past them is a local optimum, and one solve can stay in a poor one. With num_branches = 4 the solver works
             from four plans at once and applies the best result.
Model:       cuda_mpc.models.bicycle: kinematic bicycle about the rear axle (wheelbase 2.7 m).
             state [x, y, theta, v], input [accel, steer]; the solver adds the OBCA duals itself.
Cost:        quadratic tracking of 12 m/s, heading along the road and, weakly, the middle lane.
Constraints: Box (road edges, 0 <= v <= 15 m/s, -6 <= accel <= 3 m/s^2, |steer| <= 0.15 rad) + OBCA: the car's
             footprint keeps 0.4 m from the three nearest cars, predicted at their present velocity until they reach
             the next lane.
Jacobians:   analytic (exact), from cuda_mpc.models.bicycle.
Plant:       a numpy twin of the same kinematic bicycle, RK4 at the control step. The traffic cars are the same
             bicycles under a simple driver (lane keeping, distance to the car ahead) that MPC does not know.
MPC:         one constant target and identical settings on every step and for both runs: N = 50, dt = 100 ms
             (5 s horizon), up to 8 SQP x 150 ADMM per solve with full warm start and early exit at tol = 1e-2.
Branches:    1 continues the last winner's plan like a single solve; 2-4 start from the simple driver moving to the
             right, middle or left lane and continue their own plans. Every two seconds, a branch whose plan is
             infeasible or goes the winner's way starts again. These are only starting plans: no reference, no cost.

Usage:
  python3 python/examples/racing_overtake_homotopy_py.py
  python3 python/examples/racing_overtake_homotopy_py.py --show
  python3 python/examples/racing_overtake_homotopy_py.py --gif media/racing_overtake_homotopy_py.gif
  python3 python/examples/racing_overtake_homotopy_py.py --no-checks --show   (testing: no failure checks)
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "examples", "common"))
import cuda_mpc
from timing_utils import median_solve_hz, status_summary, tail_solve_ms

# Vehicle dimensions of every car (rear-axle origin, matching the bicycle model)
L_F = 3.6
L_R = 1.0
W_CAR = 1.9
WHEEL_BASE = 2.7
WHEEL_LEN = 0.8
WHEEL_WIDTH = 0.3

LANE_WIDTH = 3.7     # lanes -1 (right), 0 (middle), +1 (left)
V_REF = 12.0
V_MAX = 15.0
OFFSET_MAX = 1.5 * LANE_WIDTH - W_CAR / 2  # of the rear axle from the middle of the road
CURB = 1.2           # lane number of a car parked at the left curb (-1.2: right)
STEER_MAX = 0.15     # 8 m/s^2 of lateral acceleration at V_REF

# The other cars: (x at t = 0, lane, speed, what the driver does later: {time: (new lane, new speed)})
TRAFFIC = [
    (22.0,   0, 6.0, {}),
    (27.0,   1, 6.0, {}),
    (50.0,   0, 6.0, {3.0: (1, 6.0), 6.0: (0, 6.0), 9.0: (1, 6.0), 12.0: (0, 6.0)}),  # weaves
    (68.0,   1, 6.0, {}),
    (78.0,   0, 6.0, {8.0: (0, 2.5)}),                                                # slows down
    (104.0,  1, 6.0, {}),                                                             # three side by side block
    (104.0,  0, 6.0, {}),                                                             # the road ...
    (104.0, -1, 6.0, {19.0: (-1, 1.5)}),                                              # ... until this one brakes
    (152.0,  1, 4.8, {}),
    (160.0,  0, 5.0, {}),
]
PARKED = [(8.0, CURB), (14.5, CURB), (70.0, -CURB), (76.5, -CURB), (90.0, -CURB), (312.0, CURB), (318.5, CURB)]


def rk4_step(x, u, dt):
    """The same bicycle in numpy; x is one state or an array of them (..., 4), u likewise (..., 2)."""
    def f(z):
        _, _, th, v = np.moveaxis(z, -1, 0)
        return np.stack([v * np.cos(th), v * np.sin(th), v * np.tan(u[..., 1]) / WHEEL_BASE, u[..., 0]], axis=-1)

    k1 = f(x)
    k2 = f(x + 0.5 * dt * k1)
    k3 = f(x + 0.5 * dt * k2)
    k4 = f(x + dt * k3)
    return x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def simple_driver(x, lane, speed, car_ahead=None):
    """Input [accel, steer] of a driver that steers toward a point ahead in its lane and holds a speed, or its
    distance to car_ahead."""
    accel = speed - x[3]
    if car_ahead is not None:
        gap = car_ahead[0] - x[0] - (L_F + L_R)
        accel = min(accel, 0.5 * (gap - 4.0 - x[3]) + 1.2 * (car_ahead[3] - x[3]))
    look = max(8.0, 1.6 * x[3])
    bearing = np.arctan2(lane * LANE_WIDTH - x[1], look) - x[2]
    steer = np.arctan(2.0 * WHEEL_BASE * np.sin(bearing) / look)
    return np.array([np.clip(accel, -6.0, 2.0), np.clip(steer, -STEER_MAX, STEER_MAX)])


class Traffic:
    """The other cars, driven by simple_driver, and after them the parked ones: states (n, 4) and inputs (n, 2)."""

    def __init__(self):
        self.x = np.array([[s, lane * LANE_WIDTH, 0.0, v] for s, lane, v, _ in TRAFFIC]
                          + [[s, lane * LANE_WIDTH, 0.0, 0.0] for s, lane in PARKED])
        self.u = np.zeros((len(self.x), 2))
        self.goal = [(lane, v) for _, lane, v, _ in TRAFFIC]

    def step(self, t, dt, ego):
        cars = np.vstack([self.x, ego])
        for i, (_, _, _, changes) in enumerate(TRAFFIC):
            for t_change, goal in changes.items():
                if t >= t_change:
                    self.goal[i] = goal
            ahead = [c for c in cars if 0.0 < c[0] - self.x[i, 0] < 40.0 and abs(c[1] - self.x[i, 1]) < 2.2]
            self.u[i] = simple_driver(self.x[i], *self.goal[i], min(ahead, key=lambda c: c[0], default=None))
        self.x = rk4_step(self.x, self.u, dt)


def lane_plan(x, lane, N, dt):
    """A starting plan: the simple driver moving to a lane. States (N+1, 4) and the inputs that led there (N+1, 2)."""
    states, inputs = np.zeros((N + 1, 4)), np.zeros((N + 1, 2))
    states[0] = x
    for k in range(N):
        inputs[k + 1] = simple_driver(states[k], lane, V_REF)
        states[k + 1] = rk4_step(states[k], inputs[k + 1], dt)
    return states, inputs


def nearest_cars(x, cars, slots):
    """The three cars nearest to the ego car. A car keeps its slot while it is among them (None: empty slot)."""
    near = [i for i in np.argsort(np.abs(cars[:, 0] - x[0] - 8.0)) if -9.0 < cars[i, 0] - x[0] < 90.0][:3]
    slots = [i if i in near else None for i in slots]
    for i in near:
        if i not in slots:
            slots[slots.index(None)] = i
    return slots


def predict_car(car, t):
    """Pose of a car after a time t at its present velocity; sideways it stops in the middle of the next lane."""
    x, y, th, v = car
    sideways = v * np.sin(th)
    if sideways > 0.0:
        y = min(y + sideways * t, max(y, LANE_WIDTH * (np.floor(y / LANE_WIDTH) + 1)))
    else:
        y = max(y + sideways * t, min(y, LANE_WIDTH * (np.ceil(y / LANE_WIDTH) - 1)))
    return x + v * np.cos(th) * t, y, th


def car_obstacles(x, cars, slots, t):
    """OBCA against the cars in the slots, each predicted a time t ahead."""
    poses = np.array([(x[0] - 500.0, 50.0 * m, 0.0) if i is None else predict_car(cars[i], t)
                      for m, i in enumerate(slots)])  # empty slot: far away
    centers = poses[:, :2] + (L_F - L_R) / 2 * np.column_stack([np.cos(poses[:, 2]), np.sin(poses[:, 2])])
    half = np.array([(L_F + L_R) / 2, W_CAR / 2])
    return cuda_mpc.OBCA(
        n_obs=len(slots),
        pose=[0, 1, 2],  # (x, y, theta) are the first three states
        obs_min=(centers - half).ravel(),
        obs_max=(centers + half).ravel(),
        obs_theta=poses[:, 2],
        ego_g=[L_F, L_R, W_CAR / 2, W_CAR / 2],
        d_min=0.4,
    )


def get_vehicle_corners(x, y, theta):
    corners_local = np.array([
        [ L_F,  W_CAR / 2],
        [ L_F, -W_CAR / 2],
        [-L_R, -W_CAR / 2],
        [-L_R,  W_CAR / 2],
    ])
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]])
    return corners_local @ R.T + np.array([x, y])


def car_clearance(a, b):
    """Separating Axis Theorem (SAT) clearance between two cars."""
    A, B = get_vehicle_corners(*a[:3]), get_vehicle_corners(*b[:3])
    axes = [np.array(v) for th in (a[2], b[2]) for v in ((np.cos(th), np.sin(th)), (-np.sin(th), np.cos(th)))]
    return max(max((A @ n).min() - (B @ n).max(), (B @ n).min() - (A @ n).max()) for n in axes)


def has_own_way(solver, b, winner):
    """Whether branch b has a feasible plan that goes another way than the winner's."""
    plans = solver.all_branch_trajectories()
    return solver.branch_metrics()[b]["feasible"] and np.abs(plans[b, :, 1] - plans[winner, :, 1]).max() > LANE_WIDTH / 2


def run_overtake(num_branches, steps=300, N=50, dt=0.1, sqp_tol=1e-3):
    """Simulate the drive under MPC with one or four branches; returns the log of the run."""
    x = np.array([0.0, 0.0, 0.0, 9.0])
    u = np.zeros(2)
    traffic = Traffic()
    slots = [None] * 3

    model = cuda_mpc.models.bicycle(wheelbase=WHEEL_BASE)  # OBCA duals: added by the solver
    # state [x, y, theta, v], input [accel, steer]
    box = cuda_mpc.Box(x_min=[-1e7, -OFFSET_MAX, -0.6, 0.0], x_max=[1e7, OFFSET_MAX, 0.6, V_MAX],
                       u_min=[-6.0, -STEER_MAX], u_max=[3.0, STEER_MAX])
    solver = cuda_mpc.compile_solver(model, N=N, constraints=[box, car_obstacles(x, traffic.x, slots, 0.0)],
                                     num_branches=num_branches)
    solver.set_options(
        sqp_iterations=8,
        admm_iterations=150,
        dt=dt,
        exit_tol=1e-2,
        rel_tol=1e-2,
        sqp_tol=sqp_tol,
        rho_x=[7.5, 150.0, 450.0, 15.0],
        rho_u=[7.5, 150.0],
    )
    solver.set_slack_rho(1500.0)
    solver.set_cost(Q=[0.0, 0.1, 5.0, 1.0], R=[0.2, 60.0], Q_terminal=[0.0, 1.0, 20.0, 2.0])
    solver.set_reference([0.0, 0.0, 0.0, V_REF])
    if num_branches > 1:
        solver.set_branch_selector(sqp_grace=-1)  # let every branch finish its plan

    log = dict(
        states=np.zeros((steps, 4)),
        controls=np.zeros((steps, 2)),
        freqs=np.zeros(steps),
        plan=np.zeros((steps, N + 1, 2)),                         # (x, y) of the winning plan
        plans=np.zeros((steps, num_branches, N + 1, 2)),       # and of every branch's plan
        best=np.zeros(steps, dtype=int),                       # the branch that won
        goal=np.zeros(steps),                                     # lane the winning plan is in halfway through the horizon
        cars=np.zeros((steps, len(traffic.x), 4)),
        car_steer=np.zeros((steps, len(traffic.x))),
        passed=np.zeros(steps, dtype=int),
    )
    statuses = []
    min_clr = 1e9
    for k in range(steps):
        slots = nearest_cars(x, traffic.x, slots)
        solver.set_stage_constraint_params([[box, car_obstacles(x, traffic.x, slots, j * dt)] for j in range(N + 1)])
        if k % 20 == 0:  # every two seconds, a branch without a way of its own starts again from a plan for its lane
            for b in range(1, num_branches):
                if k == 0 or not has_own_way(solver, b, log["best"][k - 1]):
                    solver.set_branch_seed_trajectory(b, *lane_plan(x, b - 2, N, dt))
        u_opt, st = solver.solve(x, u)
        u = u_opt.astype(np.float64)

        log["states"][k], log["controls"][k], log["freqs"][k] = x, u, st["freq_hz"]
        log["plan"][k] = solver.predicted_trajectory()[:, :2]
        log["goal"][k] = np.clip(round(solver.predicted_trajectory()[N // 2, 1] / LANE_WIDTH), -1, 1)
        log["best"][k] = st["best_branch"]
        if num_branches > 1:
            for b in range(num_branches):
                log["plans"][k, b] = solver.all_branch_trajectories()[b, :, :2]
        log["cars"][k], log["car_steer"][k] = traffic.x, traffic.u[:, 1]
        log["passed"][k] = np.sum(traffic.x[:len(TRAFFIC), 0] < x[0])
        statuses.append(st["status"])
        min_clr = min(min_clr, min(car_clearance(x, c) for c in traffic.x))

        x = rk4_step(x, u, dt)
        traffic.step(k * dt, dt, x)

    p99_ms, max_ms = tail_solve_ms(freq_hz=log["freqs"])
    print(
        f"[py overtake] branches={num_branches} | steps={steps} | med_freq={median_solve_hz(freq_hz=log['freqs']):.1f} Hz | "
        f"p99={p99_ms:.3f} ms max={max_ms:.3f} ms | {status_summary(statuses)} | "
        f"passed {log['passed'][-1]}/{len(TRAFFIC)} cars | distance={x[0]:.1f} m | "
        f"v mean={log['states'][:, 3].mean():.1f} min={log['states'][:, 3].min():.1f} m/s | min_clr={min_clr:+.3f} m"
    )
    log["min_clr"] = min_clr
    return log


def run_overtake_comparison(steps: int = 300, N: int = 50, dt: float = 0.1, checks: bool = True, sqp_tol: float = 1e-3):
    one = run_overtake(1, steps, N, dt, sqp_tol)
    four = run_overtake(4, steps, N, dt, sqp_tol)
    if checks:
        assert min(one["min_clr"], four["min_clr"]) > 0.0, "Collision with another car!"
        assert four["passed"][-1] == len(TRAFFIC), f"Passed only {four['passed'][-1]} of {len(TRAFFIC)} cars"
        assert four["passed"][-1] > one["passed"][-1], "Four branches were expected to pass more cars than one"
    return np.arange(steps) * dt, one, four, N


# ---------------- animation ----------------
def render_gif(gif_path, times, one, four, N, show=False):
    """write the animation to gif_path, or with show=True play it in a window (nothing saved)."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    import matplotlib.gridspec as gridspec
    from gif_utils import save_clean_gif

    plt.style.use("seaborn-v0_8-whitegrid")
    fig = plt.figure(figsize=(14, 9), dpi=100)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.0, 1.0], wspace=0.16, left=0.05, right=0.98, top=0.915, bottom=0.135)
    gs_scene = gs[0].subgridspec(1, 2, wspace=0.12)
    gs_plots = gs[1].subgridspec(5, 1, hspace=0.35)

    dashed = dict(linestyle="--", linewidth=2.0)  # one style for every path ahead
    branches = [("#454653", "Branch 1: Last Winner"), ("#8E44AD", "Branch 2: Right Lane"),
                ("#00a6b4", "Branch 3: Middle Lane"), ("#f77f00", "Branch 4: Left Lane")]
    lanes = {-1: "right lane", 0: "middle lane", 1: "left lane"}
    road = 1.5 * LANE_WIDTH
    behind, ahead = 11.0, 33.0  # part of the road shown around the ego car [m]

    def on_screen(points):
        """The road runs up the screen: x upward, y to the left."""
        points = np.atleast_2d(points)
        return np.column_stack([-points[:, 1], points[:, 0]])

    def make_car(ax, color, zorder):
        body = ax.add_patch(patches.Polygon(np.zeros((4, 2)), closed=True, facecolor=color, edgecolor="black", lw=1.6, zorder=zorder))
        wheels = [ax.add_patch(patches.Polygon(np.zeros((4, 2)), closed=True, facecolor="black", zorder=zorder + 0.1)) for _ in range(4)]
        return body, wheels

    def place_car(car, state, steer):
        body, wheels = car
        x, y, th = state[:3]
        body.set_xy(on_screen(get_vehicle_corners(x, y, th)))
        c, s = np.cos(th), np.sin(th)
        for j, (ox, oy) in enumerate([(WHEEL_BASE, W_CAR / 2), (WHEEL_BASE, -W_CAR / 2), (0.0, W_CAR / 2), (0.0, -W_CAR / 2)]):
            ang = th + (steer if j < 2 else 0.0)
            along = 0.5 * WHEEL_LEN * np.array([np.cos(ang), np.sin(ang)])
            across = 0.5 * WHEEL_WIDTH * np.array([-np.sin(ang), np.cos(ang)])
            center = np.array([x + c * ox - s * oy, y + s * ox + c * oy])
            wheels[j].set_xy(on_screen([center + along + across, center + along - across,
                                        center - along - across, center - along + across]))

    def make_scene(cell, title, log):
        ax = fig.add_subplot(cell)
        ax.set_aspect("equal")
        ax.set_facecolor("#ffffff")
        ax.grid(False)
        ax.set_title(title, fontsize=13, fontweight="bold", pad=8)
        ax.set_xlim(-road - 1.6, road + 1.6)
        ax.set_xticks([-LANE_WIDTH, 0.0, LANE_WIDTH])
        ax.set_xticklabels(["left", "middle", "right"], fontsize=10)
        x_all = [-100.0, log["states"][-1, 0] + 200.0]
        ax.add_patch(patches.Rectangle((-road, x_all[0]), 2 * road, x_all[1] - x_all[0], facecolor="#e9ecef", zorder=0))
        for side in (-road, road):
            ax.plot([side, side], x_all, color="#293241", linewidth=2.5, zorder=1)
        for side in (-LANE_WIDTH / 2, LANE_WIDTH / 2):  # lane markings, 3 m every 9 m
            ax.plot([side, side], x_all, color="white", linewidth=2.5, linestyle=(0, (6, 9)), zorder=1)

        K = log["plans"].shape[1]
        others = [ax.plot([], [], color=color, zorder=3, label=name, **dashed)[0] for color, name in branches[:K if K > 1 else 0]]
        plan, = ax.plot([], [], color="#2a9134", zorder=3.1, label="Winning Plan", **dashed)
        history, = ax.plot([], [], color="#1d3557", linewidth=2.0, zorder=2, label="History")
        ego = make_car(ax, "#ee6c4d", 5.0)
        cars = [make_car(ax, "#3a86ff", 4.0) for _ in TRAFFIC] + [make_car(ax, "#adb5bd", 4.0) for _ in PARKED]
        numbers = [ax.text(0, 0, str(j + 1), color="white", fontsize=14, fontweight="bold", ha="center", va="center",
                           zorder=6, clip_on=True) for j in range(len(TRAFFIC))]
        heading = ax.add_patch(patches.FancyArrowPatch((0, 0), (0, 1), color="#28396c", arrowstyle="-|>", mutation_scale=16, lw=2, zorder=6))
        hud = ax.text(0.5, 0.012, "", transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom", ha="center", zorder=100,
                      bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#293241", alpha=0.95))
        med_hz = median_solve_hz(freq_hz=log["freqs"])

        def draw(i):
            x_ego = log["states"][i, 0]
            ax.set_ylim(x_ego - behind, x_ego + ahead)
            place_car(ego, log["states"][i], log["controls"][i, 1])
            x, y, th = log["states"][i, :3]
            heading.set_positions(*on_screen([[x, y], [x + 0.8 * L_F * np.cos(th), y + 0.8 * L_F * np.sin(th)]]))
            for j, car in enumerate(cars):
                state = log["cars"][i, j]
                place_car(car, state, log["car_steer"][i, j])
                mid = 0.5 * (L_F - L_R)
                if j < len(TRAFFIC):
                    numbers[j].set_position(on_screen([state[0] + mid * np.cos(state[2]), state[1] + mid * np.sin(state[2])])[0])
            plan.set_data(*on_screen(log["plan"][i]).T)
            for b, line in enumerate(others):
                line.set_data(*on_screen(log["plans"][i, b]).T)
                line.set_visible(b != log["best"][i])  # drawn as the winning plan
            history.set_data(*on_screen(log["states"][:i + 1, :2]).T)
            winner = f"Winner: [B{log['best'][i] + 1}]" if K > 1 else "Plan:"
            hud.set_text(f"Time: {times[i]:.1f} s\nSolver: {med_hz:.0f} Hz (med)\n"
                         f"Speed: {log['states'][i, 3]:.1f} m/s\nPassed: {log['passed'][i]} of {len(TRAFFIC)}\n"
                         f"{winner} {lanes[int(log['goal'][i])]}")

        return ax, draw

    fig.text(0.27, 0.965, "CUDA MPC (Python): Overtaking in Traffic", fontsize=14, fontweight="bold", ha="center")
    ax_one, draw_one = make_scene(gs_scene[0], "One Branch", one)
    ax_one.set_ylabel("Distance [m]", fontsize=12)
    ax_four, draw_four = make_scene(gs_scene[1], "Four Branches in Parallel", four)
    handles = [patches.Patch(facecolor="#ee6c4d", edgecolor="black", label="MPC Car"),
               patches.Patch(facecolor="#adb5bd", edgecolor="black", label="Parked"),
               patches.Patch(facecolor="#3a86ff", edgecolor="black", label="Traffic")] + ax_four.get_legend_handles_labels()[0]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.27, 0.005), ncol=4, fontsize=9.5, frameon=True,
               facecolor="#ffffff", edgecolor="black", framealpha=1.0, columnspacing=1.2)

    # Right: 5 stacked telemetry plots, both runs in each
    rows = [
        ("v [m/s]", lambda g: g["states"][:, 3], (0.0, V_MAX)),
        ("y [m]", lambda g: g["states"][:, 1], None),
        ("steer [rad]", lambda g: g["controls"][:, 1], (-STEER_MAX, STEER_MAX)),
        ("Winning Branch", lambda g: g["best"] + 1, None),
        ("Freq [Hz]", lambda g: g["freqs"], None),
    ]
    traces = []
    for r, (label, get, limits) in enumerate(rows):
        a = fig.add_subplot(gs_plots[r])
        a.set_ylabel(label, fontsize=11)
        a.set_xlim(0, times[-1])
        a.grid(True, linestyle="-", linewidth=1.0, alpha=0.3, color="#adb5bd")
        style = "steps-post" if r in (2, 3) else "default"  # inputs and the winner hold for a step
        for log, color, name in ((one, "#6c757d", "One branch"), (four, "#ee6c4d", "Four branches")):
            data = get(log)
            a.plot(times, data, drawstyle=style, lw=1.4, color=color, alpha=0.2)
            line, = a.plot([], [], drawstyle=style, lw=2.2, color=color, label=name)
            dot, = a.plot([], [], "o", color=color, ms=5)
            traces.append((line, dot, data))
        if limits is not None:
            low, high = limits
            a.axhline(low, color="red", linestyle="--", alpha=0.5)
            a.axhline(high, color="red", linestyle="--", alpha=0.5, label="Limit")
            a.set_ylim(low - 0.12 * (high - low), high + 0.12 * (high - low))
        if r == 0:
            a.set_title(f"States, Controls & Solver Frequency (N = {N})", fontsize=13, fontweight="bold")
            a.axhline(V_REF, color="black", linestyle="--", alpha=0.45, label="Target")
            a.legend(loc="lower right", fontsize=9, ncol=4, frameon=True)
        if r == 3:
            a.set_ylim(0.6, 4.4)
            a.set_yticks([1, 2, 3, 4])
        if r < 4:
            a.tick_params(labelbottom=False)
    a.set_xlabel("Time [s]", fontsize=11)

    def draw_frame(i):
        draw_one(i)
        draw_four(i)
        for line, dot, data in traces:
            line.set_data(times[:i + 1], data[:i + 1])
            dot.set_data([times[i]], [data[i]])

    frame_ids = list(range(len(times)))
    if show:
        from matplotlib.animation import FuncAnimation
        anim = FuncAnimation(fig, draw_frame, frames=frame_ids, interval=1000.0 / 10, repeat=True)  # noqa: F841
        plt.show()
        return
    os.makedirs(os.path.dirname(os.path.abspath(gif_path)), exist_ok=True)
    save_clean_gif(fig, draw_frame, frame_ids, gif_path, fps=10)
    plt.close(fig)
    print(f"Saved overtaking animation to {gif_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--gif", default=None, help="write an animation to this path")
    ap.add_argument("--show", action="store_true", help="play the animation in a window instead of saving it")
    ap.add_argument("--no-checks", action="store_true", help="testing: run the full time with no failure checks or assertions")
    ap.add_argument("--sqp-tol", type=float, default=1e-3, help="outer SQP early-exit tolerance on max relative trajectory step (0: off)")
    args = ap.parse_args()
    out = run_overtake_comparison(checks=not args.no_checks, sqp_tol=args.sqp_tol)
    if args.gif or args.show:
        render_gif(args.gif, *out, show=args.show)


if __name__ == "__main__":
    main()
