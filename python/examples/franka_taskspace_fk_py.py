#!/usr/bin/env python3
# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/Robora-Lab/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
# B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
# arXiv:2608.03051, 2026.

"""
Python example: 7-DOF Franka FR3 follows a curve with its tool tip around a moving box, with a
nonlinear cost on the tool pose, with cuda_mpc.

Problem:     the torque-controlled 7-DOF arm traces a tilted figure-8 with its tool tip, the tool
             pointing down, twice. A box moves up and down through the figure-8: the arm leaves the
             curve, keeps tool and forearm clear of the box and returns to the curve. The cost is about the
             tool only; the solver finds the joint angles (no inverse kinematics, no joint reference).
Model:       exact rigid-body dynamics of the 7-joint Franka FR3 arm with hand and pointer tool
             (from franka_peg_in_hole_py.py): state (q, dq), input 7 joint torques.
Cost:        NonlinearCost (Gauss-Newton, exact analytic geometric Jacobian, per-node preview via
             set_stage_cost_params):
                 3D tool-tip position error p_tip(q) - p_des(t_k)
                 3D tool-axis orientation error z_tool(q) - [0, 0, -1]
             Quadratic: joint-velocity damping and a small torque weight; none on the joint angles.
Constraints: Box:    joint angle, velocity and torque limits
             OBCA3D: forearm (link 5) against the moving 3D obstacle, 15 mm clearance
             OBCA3D: hand + tool (link 7) against the moving 3D obstacle, 15 mm clearance
Jacobians:   analytic kinematics for task-space FK cost and OBCA3D poses; exact RK4 dynamics
             Jacobian via implicit differentiation of Newton-Euler.
Plant:       independent NumPy rigid-body simulation of the arm, 4 RK4 substeps per control step.
MPC:         identical settings on every step: N = 150, dt = 20 ms (3 s horizon), up to 4 SQP x 400
             ADMM per solve with full warm start; obstacle pose updated per step via
             set_stage_constraint_params and figure-8 preview via set_stage_cost_params.

Usage:
  python3 python/examples/franka_taskspace_fk_py.py
  python3 python/examples/franka_taskspace_fk_py.py --show
  python3 python/examples/franka_taskspace_fk_py.py --gif media/franka_taskspace_fk_py.gif
  python3 python/examples/franka_taskspace_fk_py.py --no-checks --show
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "examples", "common"))
import cuda_mpc
import franka_peg_in_hole_py as fr3
from timing_utils import median_solve_hz, status_summary, tail_solve_ms

NX, NU = fr3.NX, fr3.NU

# Tool tip (bottom of held pointer in link-7 frame) and collision boxes for forearm (link 5) & hand/tool (link 7)
TIP_C = fr3.PEG_C + np.array([0.0, 0.0, fr3.PEG_H[2]])        # [0, 0, 0.317] in link 7
FOREARM_C = np.array([0.0, 0.0, -0.18])                        # link-4/5 forearm box center in link 5 frame (index 4)
FOREARM_H = np.array([0.055, 0.055, 0.165])
TOOL_BOX_C = np.array([0.0, 0.0, 0.215])                       # covers palm + fingers + pointer in link 7 frame (index 6)
TOOL_BOX_H = np.array([0.040, 0.095, 0.105])

D_MIN = 0.015                                                  # 15 mm minimum clearance from the moving obstacle
OBS_H = np.array([0.065, 0.065, 0.065])                        # 13 cm moving obstacle cube

# 3D tilted figure-8 trajectory parameters (period = 4.0 s)
FIG8_PERIOD = 4.0
OBS_PERIOD = 3.4                                               # the box: up and down (s)
FIG8_CENTER = np.array([0.50, 0.0, 0.42])


def figure8_target(t):
    """3D tilted Lissajous figure-8 target position p_des(t) in meters."""
    w = 2.0 * np.pi / FIG8_PERIOD
    return np.array([
        FIG8_CENTER[0] - 0.05 * np.cos(w * t),
        FIG8_CENTER[1] + 0.22 * np.sin(w * t),
        FIG8_CENTER[2] + 0.09 * np.sin(2.0 * w * t),
    ], dtype=float)


def obstacle_center(t):
    """Center of the box: up and down through the figure-8 all the time, not in step with the arm."""
    phase = 2.0 * np.pi * max(t - 0.3, 0.0) / OBS_PERIOD
    return np.array([0.46, 0.10, 0.14 + 0.26 * (1.0 - np.cos(phase))])


def link_box_pose_cuda(link_idx, center):
    """OBCA3D pose and exact geometric Jacobian of a box at `center` in link `link_idx` (0..6)."""
    pose = fr3.KINEMATICS + f"""
    kinematics(x);
    const float t[3] = {fr3._c(center)};
    for (int k = 0; k < 3; ++k) {{
        pos[k] = o[{link_idx}][k] + A[{link_idx}][0][k]*t[0] + A[{link_idx}][1][k]*t[1] + A[{link_idx}][2][k]*t[2];
        for (int j = 0; j < 3; ++j) R[3*k + j] = A[{link_idx}][j][k];
    }}
"""
    jacobian = fr3.KINEMATICS + f"""
    kinematics(x);
    const float t[3] = {fr3._c(center)};
    float e[3];
    for (int k = 0; k < 3; ++k) e[k] = o[{link_idx}][k] + A[{link_idx}][0][k]*t[0] + A[{link_idx}][1][k]*t[1] + A[{link_idx}][2][k]*t[2];
    for (int i = 0; i <= {link_idx}; ++i) {{
        const float d[3] = {{e[0] - o[i][0], e[1] - o[i][1], e[2] - o[i][2]}};
        float v[3];
        cross(A[i][2], d, v);
        for (int k = 0; k < 3; ++k) {{ Jv[k*NX + i] = v[k]; Jw[k*NX + i] = A[i][2][k]; }}
    }}
"""
    return pose, jacobian


# Pure task-space 6-DOF NonlinearCost: 3D tool-tip position + tool z-axis orientation
FK_RESIDUAL_BODY = fr3.KINEMATICS + f"""
    kinematics(x);
    const float tc[3] = {fr3._c(TIP_C)};
    float tip[3];
    for (int k = 0; k < 3; ++k)
        tip[k] = o[6][k] + A[6][0][k]*tc[0] + A[6][1][k]*tc[1] + A[6][2][k]*tc[2];
    r[0] = tip[0] - p[0];
    r[1] = tip[1] - p[1];
    r[2] = tip[2] - p[2];
    r[3] = A[6][2][0] - p[3];
    r[4] = A[6][2][1] - p[4];
    r[5] = A[6][2][2] - p[5];
"""

FK_JACOBIAN_BODY = fr3.KINEMATICS + f"""
    kinematics(x);
    const float tc[3] = {fr3._c(TIP_C)};
    float tip[3];
    for (int k = 0; k < 3; ++k)
        tip[k] = o[6][k] + A[6][0][k]*tc[0] + A[6][1][k]*tc[1] + A[6][2][k]*tc[2];
    for (int i = 0; i < 7; ++i) {{
        const float d[3] = {{tip[0] - o[i][0], tip[1] - o[i][1], tip[2] - o[i][2]}};
        float vp[3], vz[3];
        cross(A[i][2], d, vp);
        cross(A[i][2], A[6][2], vz);
        for (int k = 0; k < 3; ++k) {{
            J[k * NX_BAR + i]       = vp[k];
            J[(k + 3) * NX_BAR + i] = vz[k];
        }}
    }}
"""


def link_box_pose_np(q, link_idx, center):
    R, p = fr3.link_frames(q)[link_idx]
    return p + R @ center, R


def tip_pose_np(q):
    R, p = fr3.link_frames(q)[6]
    return p + R @ TIP_C, R[:, 2]


def obstacle_clearances(q, obs_p):
    """Exact separating-axis clearance (m) of forearm and hand/tool from the obstacle cube."""
    pf, Rf = link_box_pose_np(q, 4, FOREARM_C)
    pt, Rt = link_box_pose_np(q, 6, TOOL_BOX_C)
    return (
        fr3.separation(pf, Rf, FOREARM_H, obs_p, np.eye(3), OBS_H),
        fr3.separation(pt, Rt, TOOL_BOX_H, obs_p, np.eye(3), OBS_H),
    )


def run_franka_taskspace_fk(steps=400, N=150, dt=0.02, checks=True, sqp_tol=1e-3):
    model = cuda_mpc.ModelSpec(
        name="PyFrankaTaskSpaceFK",
        nx=NX, nu=NU,
        dynamics_body=fr3.DYNAMICS,
        jacobian_body=fr3.JACOBIAN,
        exact_rk4_jacobian=True,
    )
    forearm_pose, forearm_jac = link_box_pose_cuda(4, FOREARM_C)
    tool_pose, tool_jac = link_box_pose_cuda(6, TOOL_BOX_C)

    def constraints_at(t):
        """Limits, and the clearance of the forearm and of the hand with the tool from the box at time t."""
        c = obstacle_center(t)
        around_box = dict(n_obs=1, obs_min=c - OBS_H, obs_max=c + OBS_H, obs_rot=[np.eye(3)], d_min=D_MIN)
        return [
            cuda_mpc.Box(),
            cuda_mpc.OBCA3D(pose=forearm_pose, jacobian_body=forearm_jac, ego_g=np.repeat(FOREARM_H, 2), **around_box),
            cuda_mpc.OBCA3D(pose=tool_pose, jacobian_body=tool_jac, ego_g=np.repeat(TOOL_BOX_H, 2), **around_box),
        ]

    p0 = figure8_target(0.0)
    fk_cost = cuda_mpc.NonlinearCost(
        rows=6,
        r_body=FK_RESIDUAL_BODY,
        jacobian_body=FK_JACOBIAN_BODY,
        weights=[2500.0, 2500.0, 2500.0, 120.0, 120.0, 120.0],
        params=[p0[0], p0[1], p0[2], 0.0, 0.0, -1.0],
    )

    solver = cuda_mpc.compile_solver(model, N=N, constraints=constraints_at(0.0), costs=[fk_cost], verbose=True)
    solver.set_options(
        sqp_iterations=4, admm_iterations=400, dt=dt,
        exit_tol=1e-3, rel_tol=1e-3, sqp_tol=sqp_tol,
        initial_guess="hold_state",
    )

    # Pure task-space objective: Q_q = 0 (no joint-angle reference), light velocity damping + tiny torque reg
    Q = np.r_[np.zeros(7), np.full(7, 0.25), np.full(4, 1e-4), np.full(3, 1e-3)]
    solver.set_cost_and_bounds(
        Q=Q, Q_terminal=np.r_[np.zeros(7), np.full(7, 1.0), Q[NX:]],
        x_min=np.r_[fr3.Q_MIN, -fr3.DQ_MAX, -fr3.TAU_MAX],
        x_max=np.r_[fr3.Q_MAX,  fr3.DQ_MAX,  fr3.TAU_MAX],
        rho_x=np.r_[np.full(7, 1.5e4), np.full(7, 5.0)],
        rho_u=np.r_[np.full(4, 0.01), np.full(3, 0.5)],
        slack_rho=60.0,
        nominal_dt=dt,
    )
    solver.set_reference(np.zeros(NX + NU))

    # Start near the beginning of the figure-8 (initial joint pose via IK ONLY for initial robot state x0)
    down = np.diag([1.0, -1.0, -1.0])
    q0 = fr3.ik(p0 - np.array([0.0, 0.0, -fr3.PEG_H[2]]), down, fr3.Q_HOME)
    x = np.r_[q0, np.zeros(7)]
    u_prev = fr3.gravity_torque(q0)

    # What each node needs, packed once for every time t = j * dt that comes up: solve k takes rows k .. k + N
    box_rows = np.array([solver.pack_constraint_params(constraints_at(j * dt)) for j in range(steps + N + 1)])
    cost_rows = np.tile(solver.pack_cost_params([fk_cost]), (steps + N + 1, 1))     # 6 weights, target position, tool axis
    cost_rows[:, 6:9] = [figure8_target(j * dt) for j in range(steps + N + 1)]
    weights_end = [8000.0, 8000.0, 8000.0, 350.0, 350.0, 350.0]                      # of the last node

    log = {k: [] for k in ("times", "states", "torques", "horizons", "freqs", "targets", "obs", "pos_err", "ori_err", "gaps")}
    statuses = []
    for k in range(steps):
        t = k * dt
        obs_t = obstacle_center(t)
        node_costs = cost_rows[k:k + N + 1].copy()
        node_costs[N, :6] = weights_end
        solver.set_stage_cost_params(node_costs)
        solver.set_stage_constraint_params(box_rows[k:k + N + 1])

        u, st = solver.solve(x, u_prev)
        u_prev = np.clip(u.astype(float), -fr3.TAU_MAX, fr3.TAU_MAX)

        tip_p, tip_z = tip_pose_np(x[:7])
        p_des = figure8_target(t)
        pos_err = float(np.linalg.norm(tip_p - p_des))
        ori_err = float(np.degrees(np.arccos(np.clip(np.dot(tip_z, [0.0, 0.0, -1.0]), -1.0, 1.0))))
        g_fore, g_tool = obstacle_clearances(x[:7], obs_t)

        log["times"].append(t)
        log["states"].append(x.copy())
        log["torques"].append(u_prev.copy())
        log["horizons"].append(solver.predicted_trajectory()[:, :NX].astype(float))
        log["freqs"].append(st["freq_hz"])
        log["targets"].append(p_des)
        log["obs"].append(obs_t)
        log["pos_err"].append(pos_err)
        log["ori_err"].append(ori_err)
        log["gaps"].append([g_fore, g_tool])
        statuses.append(st["status"])

        x = fr3.plant_step(x, u_prev, dt)
        if not np.all(np.isfinite(x)):
            break

    log = {k: np.array(v) for k, v in log.items()}
    med_hz = median_solve_hz(freq_hz=log["freqs"])
    p99_ms, max_ms = tail_solve_ms(freq_hz=log["freqs"])
    rmse_mm = 1000.0 * float(np.sqrt(np.mean(log["pos_err"] ** 2)))
    max_mm = 1000.0 * float(np.max(log["pos_err"]))
    max_ori = float(np.max(log["ori_err"]))
    min_fore_mm = 1000.0 * float(np.min(log["gaps"][:, 0]))
    min_tool_mm = 1000.0 * float(np.min(log["gaps"][:, 1]))
    free = log["gaps"].min(axis=1) > 0.1                                             # box far away
    free_mm = 1000.0 * float(np.median(log["pos_err"][free]))
    print(f"[franka_taskspace_fk] steps={len(log['states'])} | med_freq={med_hz:.1f} Hz | "
          f"p99={p99_ms:.2f} ms max={max_ms:.2f} ms | {status_summary(statuses)} | "
          f"tip RMSE={rmse_mm:.1f} mm (box far away: {free_mm:.1f} mm, detour max {max_mm:.1f} mm) | "
          f"max ori={max_ori:.1f} deg | min clearance forearm={min_fore_mm:.1f} mm tool={min_tool_mm:.1f} mm")
    if checks:
        assert np.all(np.isfinite(x)), "simulation diverged"
        assert min_fore_mm > 0.0, f"forearm hit obstacle ({min_fore_mm:.1f} mm)"
        assert min_tool_mm > 0.0, f"tool hit obstacle ({min_tool_mm:.1f} mm)"
        assert free_mm < 5.0, f"does not follow the curve without the box ({free_mm:.1f} mm)"
        assert rmse_mm < 60.0, f"tip tracking RMSE too large ({rmse_mm:.1f} mm)"
        assert max_ori < 25.0, f"orientation error too large ({max_ori:.1f} deg)"
    return log


def render_gif(gif_path, log, show=False):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from gif_utils import save_clean_gif

    times, states, torques, horizons, freqs = (log[k] for k in ("times", "states", "torques", "horizons", "freqs"))
    targets, obs, pos_err, ori_err, gaps = (log[k] for k in ("targets", "obs", "pos_err", "ori_err", "gaps"))
    n, N = len(times), horizons.shape[1] - 1
    med_hz = median_solve_hz(freq_hz=freqs)

    pegs = [fr3.box_pose(v, fr3.PEG_C) for v in states[:, :7]]
    tips = np.array([tip_pose_np(v)[0] for v in states[:, :7]])
    plans = [[tip_pose_np(v[:7])[0] for v in h] for h in horizons]
    fig8_curve = np.array([figure8_target(t) for t in np.linspace(0.0, FIG8_PERIOD, 200)])

    plt.style.use("seaborn-v0_8-whitegrid")
    fig = plt.figure(figsize=(15, 8.4), dpi=90)
    gs = fig.add_gridspec(5, 2, width_ratios=[1.85, 1.0], left=0.02, right=0.98, top=0.94, bottom=0.07,
                          wspace=0.14, hspace=0.42)
    ax = fig.add_subplot(gs[:, 0], projection="3d", box_aspect=(1, 1, 1))
    ax.set_title("CUDA MPC (Python): Franka FR3 Follows a Curve Around a Moving Box",
                 fontsize=13.2, fontweight="bold", pad=10, color="#0f172a")
    ax.set_xlim(-0.10, 0.70), ax.set_ylim(-0.32, 0.48), ax.set_zlim(0.02, 0.82)
    ax.view_init(elev=15, azim=-14)                                               # the figure-8 seen from the front, the arm from the side
    ax.set_box_aspect((1, 1, 1), zoom=1.45)
    ax.set_axis_off()
    for v in np.linspace(-0.40, 0.40, 9):
        ax.plot([-0.10, 0.72], [v, v], [0, 0], color="#cbd5e1", lw=0.9, zorder=0)
        ax.plot([v + 0.30, v + 0.30], [-0.40, 0.40], [0, 0], color="#cbd5e1", lw=0.9, zorder=0)

    # Way of the obstacle, and its outline on the floor
    obs_path = np.array([obstacle_center(t) for t in np.linspace(0.3, 0.3 + OBS_PERIOD / 2, 40)])
    ax.plot(obs_path[:, 0], obs_path[:, 1], obs_path[:, 2], color="#7c3aed", lw=1.8, ls="--", alpha=0.65, zorder=1)
    obs_drop, = ax.plot([], [], [], color="#7c3aed", lw=1.3, ls=":", alpha=0.75, zorder=1)
    obs_shadow, = ax.plot([], [], [], color="#7c3aed", lw=2.0, alpha=0.45, zorder=1)

    # Full 3D figure-8 reference path
    ax.plot(fig8_curve[:, 0], fig8_curve[:, 1], fig8_curve[:, 2],
            color="#16a34a", lw=2.4, ls=":", zorder=6)
    target_dot, = ax.plot([], [], [], "o", color="#16a34a", ms=8.5, mec="#14532d", mew=1.2, zorder=9)
    trail, = ax.plot([], [], [], color="#1e293b", lw=2.8, zorder=7, label="Tool Tip History")
    plan, = ax.plot([], [], [], color="#0ea5e9", lw=2.8, ls="--", zorder=8, label="Predicted Tip Path")

    light = np.array([0.45, -0.55, 0.75]) / np.linalg.norm([0.45, -0.55, 0.75])
    el, az = np.radians([ax.elev, ax.azim])
    view = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    solid = Poly3DCollection([np.zeros((4, 3))], zorder=5)
    ax.add_collection3d(solid)

    _OBS_COL = (0.55, 0.36, 0.78)
    hud = ax.text2D(0.03, 1.00, "", transform=ax.transAxes, fontsize=10.4, fontweight="bold", va="top", color="#0f172a",
                    zorder=100, bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#334155", alpha=0.95))
    handles = [
        ax.plot([], [], [], color="#16a34a", lw=2.0, ls=":", label="Target Curve")[0],
        trail, plan,
        Rectangle((0, 0), 1, 1, facecolor=_OBS_COL, edgecolor="#4c1d95", label="Moving Box"),
    ]
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.03, 1.01), fontsize=8.8, frameon=True,
              facecolor="white", edgecolor="#334155", framealpha=0.96)

    # Right: 5 stacked telemetry panels
    axes = [fig.add_subplot(gs[k, 1]) for k in range(5)]
    axes[0].set_title(f"Tracking, Clearance & Solver Frequency (N = {N})", fontsize=12.8, fontweight="bold", color="#0f172a")
    labels = ("tip err [mm]", "ori err [deg]", "gap [mm]", "joint q [deg]", "Freq [Hz]")
    for idx, (a, lbl) in enumerate(zip(axes, labels)):
        a.set_ylabel(lbl, fontsize=10.5, color="#1e293b")
        a.set_xlim(0, times[-1])
        a.grid(True, ls="-", lw=0.9, alpha=0.35, color="#cbd5e1")
        if idx < 4:
            a.tick_params(labelbottom=False)
    axes[4].set_xlabel("Time [s]", fontsize=10.8, color="#1e293b")

    axes[0].set_ylim(0, max(25.0, 1.2 * 1000.0 * float(np.max(pos_err))))
    axes[1].set_ylim(0, max(12.0, 1.2 * float(np.max(ori_err))))
    axes[2].set_yscale("log")
    axes[2].set_ylim(5.0, 6000.0)                                                  # room for the legend
    axes[2].axhline(1000.0 * D_MIN, color="#ef4444", ls="--", lw=1.2, alpha=0.8, label=f"Limit ({1000 * D_MIN:.0f} mm)")

    colors7 = ["#2563eb", "#e11d48", "#16a34a", "#f59e0b", "#7c3aed", "#0f766e", "#64748b"]
    q_deg = np.degrees(states[:, :7] - states[0, :7])
    series = [
        (axes[0], "#2563eb", None, 1000.0 * pos_err),
        (axes[1], "#7c3aed", None, ori_err),
        (axes[2], "#ea580c", "forearm", np.maximum(1.0, 1000.0 * gaps[:, 0])),
        (axes[2], "#2563eb", "tool", np.maximum(1.0, 1000.0 * gaps[:, 1])),
    ]
    series += [(axes[3], c, f"q{j + 1}" if j in (0, 2, 3) else None, q_deg[:, j]) for j, c in enumerate(colors7)]
    series += [(axes[4], "#0f766e", None, freqs)]

    curves = []
    for a, c, lbl, d in series:
        a.plot(times, d, lw=1.2, color="#94a3b8", alpha=0.35)
        curves.append((a.plot([], [], lw=2.0, color=c, label=lbl)[0], a.plot([], [], "o", color=c, ms=4.2)[0], d))
    axes[2].legend(loc="upper right", fontsize=8.3, ncol=3)
    axes[3].set_ylim(1.15 * q_deg.min(), q_deg.max() + 0.35 * np.ptp(q_deg))
    axes[3].legend(loc="upper right", fontsize=8.0, ncol=3)

    lap = int(round(0.9 * FIG8_PERIOD / (times[1] - times[0])))                   # the history shows one lap

    def draw_frame(i):
        q = states[i, :7]
        groups = fr3._arm_faces(q, pegs[i], 1.0) + [(fr3._box_faces(obs[i], np.eye(3), OBS_H), _OBS_COL)]
        faces = np.concatenate([f for f, _ in groups])
        colors = np.concatenate([np.tile(c, (len(f), 1)) for f, c in groups])
        normals = np.cross(faces[:, 2] - faces[:, 0], faces[:, 3] - faces[:, 1])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        front = normals @ view > -0.2
        colors = np.clip(colors * (0.62 + 0.38 * np.abs(normals @ light))[:, None], 0, 1)[front]
        solid.set_verts(faces[front])
        solid.set_facecolor(colors)
        solid.set_edgecolor(colors)
        solid.set_linewidth(0.85)

        ahead = np.array(plans[i])
        plan.set_data(ahead[:, 0], ahead[:, 1]); plan.set_3d_properties(ahead[:, 2])
        past = tips[max(0, i + 1 - lap):i + 1]
        trail.set_data(past[:, 0], past[:, 1]); trail.set_3d_properties(past[:, 2])
        target_dot.set_data([targets[i, 0]], [targets[i, 1]]); target_dot.set_3d_properties([targets[i, 2]])
        oc = obs[i]
        obs_drop.set_data([oc[0], oc[0]], [oc[1], oc[1]]); obs_drop.set_3d_properties([0.0, oc[2] - OBS_H[2]])
        sx = [oc[0] - OBS_H[0], oc[0] + OBS_H[0], oc[0] + OBS_H[0], oc[0] - OBS_H[0], oc[0] - OBS_H[0]]
        sy = [oc[1] - OBS_H[1], oc[1] - OBS_H[1], oc[1] + OBS_H[1], oc[1] + OBS_H[1], oc[1] - OBS_H[1]]
        obs_shadow.set_data(sx, sy); obs_shadow.set_3d_properties([0.0] * 5)

        hud.set_text(
            f"Time: {times[i]:.2f} s\n"
            f"Solver: {freqs[i]:.0f} Hz (med {med_hz:.0f} Hz)\n"
            f"Tip Err: {1000 * pos_err[i]:.1f} mm  |  Ori: {ori_err[i]:.1f} deg\n"
            f"Gap: tool {1000 * gaps[i, 1]:.1f} mm | arm {1000 * gaps[i, 0]:.1f} mm"
        )
        for line, dot, d in curves:
            line.set_data(times[:i + 1], d[:i + 1])
            dot.set_data([times[i]], [d[i]])

    fps, frame_ids = 15, list(range(0, n, 2)) + [n - 1] * 10                      # shown at 0.6 x real time
    if show:
        from matplotlib.animation import FuncAnimation
        anim = FuncAnimation(fig, draw_frame, frames=frame_ids, interval=1000.0 / fps, repeat=True)  # noqa: F841
        plt.show()
        return
    os.makedirs(os.path.dirname(os.path.abspath(gif_path)), exist_ok=True)
    save_clean_gif(fig, draw_frame, frame_ids, gif_path, fps=fps)
    plt.close(fig)
    print(f"Saved Franka task-space FK animation to {gif_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--gif", default=None, help="write an animation to this path")
    ap.add_argument("--show", action="store_true", help="play the animation in a window instead of saving it")
    ap.add_argument("--no-checks", action="store_true", help="testing: run without failure checks or assertions")
    ap.add_argument("--sqp-tol", type=float, default=1e-3, help="outer SQP early-exit tolerance on max relative trajectory step (0: off)")
    args = ap.parse_args()
    log = run_franka_taskspace_fk(checks=not args.no_checks, sqp_tol=args.sqp_tol)
    if args.gif or args.show:
        render_gif(args.gif, log, show=args.show)


if __name__ == "__main__":
    main()

