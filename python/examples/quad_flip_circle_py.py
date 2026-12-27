#!/usr/bin/env python3
# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/BabakAkbari/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License with Citation Requirement (see LICENSE). Any public work that uses
# this code must cite: B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive
# Control," arXiv:2608.03051, 2026.

"""
Python example: 3D quadrotor flying a fast vertical circle, flipping over the top on its own, with cuda_mpc.

Problem:     a quadrotor flies a 1.5 m vertical circle (x-z plane) fast enough that its centripetal
             acceleration, 1.5 g, exceeds gravity: over the top it must pull toward the center harder than
             gravity does, which a quadrotor (thrust only along its body z axis, never negative) can only
             do upside down. Nothing asks for a flip: it follows from tracking the circle, once per lap.
Model:       rigid-body quadrotor (1 kg) with a unit-quaternion attitude, kept on the manifold by a state
             projection, driven by its four rotor thrusts (X configuration).
             state [px, py, pz, qw, qx, qy, qz, vx, vy, vz, wx, wy, wz], input [f1, f2, f3, f4] (N).
Cost:        quadratic tracking of the circle (position and velocity, 3 laps); weights keep roll and
             yaw (qx, qz, wx, wz) at zero, which the circle does not determine. Pitch is free: there is
             no attitude or thrust reference, and no flip schedule.
Constraints: Box: 0 <= f_i <= 8 N (thrust-to-weight 3.3).
Jacobians:   analytic (exact).
Plant:       an independent numpy model of the same rigid body, RK4 with 5 substeps per control step.
MPC:         N = 100, dt = 10 ms (1 s preview, half a lap); up to 2 SQP x 100 ADMM per solve with full
             warm start and early exit at tol = 1e-4.

Usage:
  python3 python/examples/quad_flip_circle_py.py
  python3 python/examples/quad_flip_circle_py.py --show
  python3 python/examples/quad_flip_circle_py.py --gif media/quad_flip_circle_py.gif
  python3 python/examples/quad_flip_circle_py.py --no-checks --show   (testing: no failure checks)
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "examples", "common"))
import cuda_mpc
from timing_utils import median_solve_hz, status_summary, tail_solve_ms

# ---------------- physical setup ----------------
M, G = 1.0, 9.81                  # mass (kg), gravity (m/s^2)
JX, JY, JZ = 0.008, 0.008, 0.014  # inertia (kg m^2)
D, KAPPA = 0.12, 0.016            # rotor offset along body x and y (m), yaw torque per unit thrust (m)
F_MAX = 8.0                       # rotor thrust limit (N)
SX = np.array([1.0, 1.0, -1.0, -1.0])    # roll torque  tx = D * sum(SX f)     rotors: 1 front-left,
SY = np.array([-1.0, 1.0, 1.0, -1.0])    # pitch torque ty = D * sum(SY f)     2 back-left, 3 back-right,
SZ = np.array([1.0, -1.0, 1.0, -1.0])    # yaw torque   tz = KAPPA * sum(SZ f) 4 front-right

# circle in the x-z plane, from the bottom: p = (R sin phi, 0, Z_CENTER - R cos phi), phi = OMEGA t
R_CIRCLE, Z_CENTER = 1.5, 2.0
OMEGA = np.sqrt(1.5 * G / R_CIRCLE)     # centripetal acceleration 1.5 g > g: inverted over the top
LAPS = 3
T_LAP = 2 * np.pi / OMEGA

NX, NU = 13, 4
PARAMS = f"""
    const float M={M}f, G={G}f, JX={JX}f, JY={JY}f, JZ={JZ}f, D={D}f, KAPPA={KAPPA}f;
    const float qw = x[3], qx = x[4], qy = x[5], qz = x[6], wx = x[10], wy = x[11], wz = x[12];
    const float a = (u[0] + u[1] + u[2] + u[3]) / M;
    const float tx = D * (u[0] + u[1] - u[2] - u[3]);
    const float ty = D * (-u[0] + u[1] + u[2] - u[3]);
    const float tz = KAPPA * (u[0] - u[1] + u[2] - u[3]);
"""
DYNAMICS = PARAMS + """
    dx[0] = x[7]; dx[1] = x[8]; dx[2] = x[9];
    dx[3] = 0.5f * (-qx * wx - qy * wy - qz * wz);
    dx[4] = 0.5f * ( qw * wx + qy * wz - qz * wy);
    dx[5] = 0.5f * ( qw * wy - qx * wz + qz * wx);
    dx[6] = 0.5f * ( qw * wz + qx * wy - qy * wx);
    dx[7] = 2.0f * (qx * qz + qw * qy) * a;                  // thrust along the body z axis
    dx[8] = 2.0f * (qy * qz - qw * qx) * a;
    dx[9] = (1.0f - 2.0f * (qx * qx + qy * qy)) * a - G;
    dx[10] = (tx - (JZ - JY) * wy * wz) / JX;                // Euler's equations
    dx[11] = (ty - (JX - JZ) * wz * wx) / JY;
    dx[12] = (tz - (JY - JX) * wx * wy) / JZ;
"""
JACOBIAN = PARAMS + """
    Jx[0 * NX + 7] = 1.0f; Jx[1 * NX + 8] = 1.0f; Jx[2 * NX + 9] = 1.0f;
    Jx[3 * NX + 4] = -0.5f * wx; Jx[3 * NX + 5] = -0.5f * wy; Jx[3 * NX + 6] = -0.5f * wz;
    Jx[3 * NX + 10] = -0.5f * qx; Jx[3 * NX + 11] = -0.5f * qy; Jx[3 * NX + 12] = -0.5f * qz;
    Jx[4 * NX + 3] = 0.5f * wx; Jx[4 * NX + 5] = 0.5f * wz; Jx[4 * NX + 6] = -0.5f * wy;
    Jx[4 * NX + 10] = 0.5f * qw; Jx[4 * NX + 11] = -0.5f * qz; Jx[4 * NX + 12] = 0.5f * qy;
    Jx[5 * NX + 3] = 0.5f * wy; Jx[5 * NX + 4] = -0.5f * wz; Jx[5 * NX + 6] = 0.5f * wx;
    Jx[5 * NX + 10] = 0.5f * qz; Jx[5 * NX + 11] = 0.5f * qw; Jx[5 * NX + 12] = -0.5f * qx;
    Jx[6 * NX + 3] = 0.5f * wz; Jx[6 * NX + 4] = 0.5f * wy; Jx[6 * NX + 5] = -0.5f * wx;
    Jx[6 * NX + 10] = -0.5f * qy; Jx[6 * NX + 11] = 0.5f * qx; Jx[6 * NX + 12] = 0.5f * qw;
    Jx[7 * NX + 3] = 2.0f * qy * a; Jx[7 * NX + 4] = 2.0f * qz * a; Jx[7 * NX + 5] = 2.0f * qw * a; Jx[7 * NX + 6] = 2.0f * qx * a;
    Jx[8 * NX + 3] = -2.0f * qx * a; Jx[8 * NX + 4] = -2.0f * qw * a; Jx[8 * NX + 5] = 2.0f * qz * a; Jx[8 * NX + 6] = 2.0f * qy * a;
    Jx[9 * NX + 4] = -4.0f * qx * a; Jx[9 * NX + 5] = -4.0f * qy * a;
    Jx[10 * NX + 11] = -(JZ - JY) * wz / JX; Jx[10 * NX + 12] = -(JZ - JY) * wy / JX;
    Jx[11 * NX + 10] = -(JX - JZ) * wz / JY; Jx[11 * NX + 12] = -(JX - JZ) * wx / JY;
    Jx[12 * NX + 10] = -(JY - JX) * wy / JZ; Jx[12 * NX + 11] = -(JY - JX) * wx / JZ;
    const float bx = 2.0f * (qx * qz + qw * qy) / M, by = 2.0f * (qy * qz - qw * qx) / M;
    const float bz = (1.0f - 2.0f * (qx * qx + qy * qy)) / M;
    const float sx[4] = {1.0f, 1.0f, -1.0f, -1.0f}, sy[4] = {-1.0f, 1.0f, 1.0f, -1.0f}, sz[4] = {1.0f, -1.0f, 1.0f, -1.0f};
    for (int c = 0; c < 4; ++c) {
        Ju[7 * NU_CTRL + c] = bx; Ju[8 * NU_CTRL + c] = by; Ju[9 * NU_CTRL + c] = bz;
        Ju[10 * NU_CTRL + c] = D * sx[c] / JX; Ju[11 * NU_CTRL + c] = D * sy[c] / JY; Ju[12 * NU_CTRL + c] = KAPPA * sz[c] / JZ;
    }
"""
# unit quaternion: normalize, and project the linearization onto the tangent space
PROJECT_STATE = """
        const float n = sqrtf(x[3] * x[3] + x[4] * x[4] + x[5] * x[5] + x[6] * x[6]);
        if (n > 1e-6f) { x[3] /= n; x[4] /= n; x[5] /= n; x[6] /= n; }
"""
PROJECT_JACOBIAN = """
        for (int i = 0; i < NX * NX; ++i) P[i] = 0.0f;
        for (int i = 0; i < NX; ++i) P[i * NX + i] = 1.0f;
        const float n = sqrtf(x[3] * x[3] + x[4] * x[4] + x[5] * x[5] + x[6] * x[6]);
        if (n > 1e-6f) {
            const float q[4] = {x[3] / n, x[4] / n, x[5] / n, x[6] / n};
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c) P[(3 + r) * NX + (3 + c)] = ((r == c ? 1.0f : 0.0f) - q[r] * q[c]) / n;
        }
"""


# ---------------- reference: the circle ----------------
def circle(t):
    """position and velocity on the circle at time t, and the pitch and pitch rate a quadrotor needs to
    fly it (body z axis along the required acceleration plus gravity): for the initial state and the
    plots only, not in the cost."""
    phi = OMEGA * t
    p = np.array([R_CIRCLE * np.sin(phi), 0.0, Z_CENTER - R_CIRCLE * np.cos(phi)])
    v = R_CIRCLE * OMEGA * np.array([np.cos(phi), 0.0, np.sin(phi)])
    need = lambda ph: np.arctan2(-R_CIRCLE * OMEGA**2 * np.sin(ph), R_CIRCLE * OMEGA**2 * np.cos(ph) + G)
    h = 1e-4
    rate = (np.angle(np.exp(1j * (need(phi + OMEGA * h) - need(phi - OMEGA * h))))) / (2 * h)
    return p, v, need(phi), rate


def reference(t):
    """stage-vector reference row [state, input] at time t: the circle; zero roll, yaw and inputs
    (their weights decide what is tracked)."""
    p, v, _, _ = circle(t)
    row = np.zeros(NX + NU)
    row[0:3], row[7:10] = p, v
    row[3] = 1.0
    return row


# ---------------- independent plant ----------------
def f_plant(s, f):
    q, w = s[3:7], s[10:13]
    qw, qx, qy, qz = q
    a = f.sum() / M
    z_body = np.array([2 * (qx * qz + qw * qy), 2 * (qy * qz - qw * qx), 1 - 2 * (qx * qx + qy * qy)])
    tau = np.array([D * SX @ f, D * SY @ f, KAPPA * SZ @ f])
    J = np.array([JX, JY, JZ])
    qdot = 0.5 * np.array([-qx * w[0] - qy * w[1] - qz * w[2],
                           qw * w[0] + qy * w[2] - qz * w[1],
                           qw * w[1] - qx * w[2] + qz * w[0],
                           qw * w[2] + qx * w[1] - qy * w[0]])
    wdot = (tau - np.cross(w, J * w)) / J
    return np.concatenate([s[7:10], qdot, a * z_body - np.array([0, 0, G]), wdot])


def plant_step(s, f, dt, sub=5):
    h = dt / sub
    for _ in range(sub):
        k1 = f_plant(s, f); k2 = f_plant(s + h / 2 * k1, f); k3 = f_plant(s + h / 2 * k2, f); k4 = f_plant(s + h * k3, f)
        s = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        s[3:7] /= np.linalg.norm(s[3:7])
    return s


def pitch_of(q):
    """pitch about the y axis (the flip axis), unwrapped by the caller."""
    return 2 * np.arctan2(q[..., 2], q[..., 0])


# ---------------- solver ----------------
def run_quad_flip_circle(N: int = 100, dt: float = 0.01, sqp: int = 2, admm: int = 100, checks: bool = True, sqp_tol: float = 0.0):
    model = cuda_mpc.ModelSpec(name="PyQuadFlipCircle", nx=NX, nu=NU, dynamics_body=DYNAMICS, jacobian_body=JACOBIAN,
                               has_state_projection=True, project_state_body=PROJECT_STATE,
                               project_jacobian_body=PROJECT_JACOBIAN)
    constraints = [cuda_mpc.Box(u_min=[0.0] * NU, u_max=[F_MAX] * NU)]
    solver = cuda_mpc.compile_solver(model, N=N, constraints=constraints, verbose=True)
    solver.set_options(sqp_iterations=sqp, admm_iterations=admm, dt=dt, exit_tol=1e-4, rel_tol=1e-4, sqp_tol=sqp_tol,
                       rho_x=[30.0] * 3 + [30.0] * 4 + [3.0] * 3 + [0.3] * 3, rho_u=[0.3] * NU)
    # state [p, q, v, w], input [f1..f4]: the circle; qx, qz, wx, wz keep roll and yaw at zero; pitch (qw, qy,
    # wy) is free. (qw gets a negligible weight, not exactly 0: the quaternion projection removes the qw
    # direction from the linearization near upright, and with no weight either that entry is undetermined.)
    Q = [200.0, 200.0, 200.0] + [1e-3, 20.0, 0.0, 20.0] + [2.0] * 3 + [0.05, 0.0, 0.05]
    solver.set_cost(Q=Q, R=[1e-3] * NU, Q_terminal=Q, Wdu=[1e-3] * NU)

    steps = int(round(LAPS * T_LAP / dt))
    p0, v0, pitch0, rate0 = circle(0.0)       # on the circle at the bottom, at its speed, upright
    x = np.concatenate([p0, [np.cos(pitch0 / 2), 0.0, np.sin(pitch0 / 2), 0.0], v0, [0.0, rate0, 0.0]])
    u = np.full(NU, M * (R_CIRCLE * OMEGA**2 + G) / 4)
    times, states, controls, refs, horizons, freqs, statuses = [], [], [], [], [], [], []
    for k in range(steps):
        t = k * dt
        solver.set_reference_trajectory(np.array([reference(t + i * dt) for i in range(N + 1)]))
        u_opt, st = solver.solve(x, u)
        u = np.clip(u_opt.astype(np.float64), 0.0, F_MAX)
        times.append(t); states.append(x.copy()); controls.append(u.copy()); refs.append(circle(t))
        horizons.append(solver.predicted_trajectory()[:, :NX].astype(np.float64))
        freqs.append(st["freq_hz"]); statuses.append(st["status"])
        x = plant_step(x, u, dt)
        if not np.all(np.isfinite(x)):
            break

    times, states, controls, freqs = (np.array(v) for v in (times, states, controls, freqs))
    ref_p = np.array([r[0] for r in refs])
    pitch = np.unwrap(pitch_of(states[:, 3:7]))
    pitch_need = np.unwrap([r[2] for r in refs])
    refs = np.column_stack([ref_p, pitch_need, [r[3] for r in refs]])   # [x, y, z, pitch, pitch rate] needed
    pos_err = np.linalg.norm(states[:, 0:3] - ref_p, axis=1)
    turns = (pitch[-1] - pitch[0]) / (2 * np.pi)
    tops = [int(round((k + 0.5) * T_LAP / dt)) for k in range(LAPS)]
    top_pitch = [float(np.degrees(np.angle(np.exp(1j * pitch[i])))) for i in tops if i < len(pitch)]
    p99_ms, max_ms = tail_solve_ms(freq_hz=freqs)
    print(f"[py quad flip circle] steps={len(times)} | med_freq={median_solve_hz(freq_hz=freqs):.1f} Hz | "
          f"p99={p99_ms:.3f} ms max={max_ms:.3f} ms | {status_summary(statuses)} | "
          f"pos_rmse={np.sqrt(np.mean(pos_err**2)):.3f} m max={pos_err.max():.3f} m | "
          f"pitch vs needed max={np.degrees(np.abs(pitch - pitch_need).max()):.1f} deg | turns={turns:+.2f} | "
          f"pitch over the tops={np.round(top_pitch, 1)} deg | max_f={controls.max():.2f} N")


    if checks:
        assert len(times) == steps, "the state diverged"
        assert abs(abs(turns) - LAPS) < 0.05, f"expected {LAPS} full flips, got {turns:+.2f} turns"
        assert all(abs(abs(p) - 180.0) < 20.0 for p in top_pitch), f"not inverted over the tops: {top_pitch}"
        assert pos_err.max() < 0.3, f"left the circle by {pos_err.max():.3f} m"
    return times, states, controls, refs, horizons, freqs, N


# ---------------- animation ----------------
def render_gif(gif_path, times, states, controls, refs, horizons, freqs, N, show=False):
    """write the animation to gif_path, or with show=True play it in a window (nothing saved)."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    from gif_utils import save_clean_gif

    n = len(times)
    t_max = max(float(times[-1]), 0.1)
    med_hz = median_solve_hz(freq_hz=freqs)
    px, py, pz = states[:, 0], states[:, 1], states[:, 2]
    wrap = lambda a: (a + 180.0) % 360.0 - 180.0
    def broken(a):                              # wrapped to [-180, 180), with a gap where it crosses +-180
        a = np.array(a, dtype=float)
        a[1:][np.abs(np.diff(a)) > 180.0] = np.nan
        return a
    pitch = wrap(np.degrees(pitch_of(states[:, 3:7])))  # 0 upright, +-180 upside down
    pitch_ref = wrap(np.degrees(refs[:, 3]))            # the pitch the circle needs (not in the cost)
    pitch_plot, pitch_ref_plot = broken(pitch), broken(pitch_ref)
    pos_err = np.linalg.norm(states[:, 0:3] - refs[:, 0:3], axis=1)
    rmse = float(np.sqrt(np.mean(pos_err**2)))

    def rotmat(q):
        qw, qx, qy, qz = q
        return np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                         [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                         [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])

    arm = 3.0 * D                              # drawn arm (body x, y offset of each rotor), enlarged for visibility
    rotors_b = arm * np.array([[1, 1, 0], [-1, 1, 0], [-1, -1, 0], [1, -1, 0]], dtype=float)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig = plt.figure(figsize=(14.5, 9.0), dpi=100)
    fig.patch.set_facecolor("#ffffff")
    gs = gridspec.GridSpec(5, 2, width_ratios=[1.35, 1.0], wspace=0.29, hspace=0.45)

    # Left: 3D view
    ax = fig.add_subplot(gs[:, 0], projection="3d")
    ax.set_facecolor("#ffffff")
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((0.97, 0.98, 0.99, 1.0))
    ax.set_title("CUDA MPC (Python): Quadrotor Vertical Loop at 1.5 g", fontsize=13.5, pad=10, fontweight="bold", color="#111111")
    ax.set_xlabel("X [m]", fontsize=10.5, labelpad=8)
    ax.set_ylabel("Y [m]", fontsize=10.5, labelpad=8)
    ax.set_zlabel("Z [m]", fontsize=10.5, labelpad=8)
    ax.tick_params(axis="both", which="major", labelsize=9.5)
    span, depth = R_CIRCLE + 0.5, 0.8          # the motion is in the x-z plane: a shallow y range, same scale
    ax.set_xlim(-span, span); ax.set_ylim(-depth, depth); ax.set_zlim(Z_CENTER - span, Z_CENTER + span)
    ax.set_box_aspect((span, depth, span), zoom=1.15)
    ax.set_yticks([-0.5, 0.0, 0.5])
    ax.view_init(elev=14, azim=-70)
    z_floor = Z_CENTER - span

    ph = np.linspace(0, 2 * np.pi, 200)
    ax.plot(R_CIRCLE * np.sin(ph), 0 * ph, Z_CENTER - R_CIRCLE * np.cos(ph), "--", color="#33b149", lw=1.6, alpha=0.8,
            label="Reference Circle")
    shadow_line, = ax.plot([], [], [], "-", color="#cccccc", lw=2.0, alpha=0.65)
    traj_line, = ax.plot([], [], [], "-", color="#1f77b4", lw=2.0, alpha=0.8, label="Quadrotor Path")
    pred_line, = ax.plot([], [], [], "--", color="#d62728", lw=2.0, alpha=0.85, label="Predicted Horizon")
    target, = ax.plot([], [], [], "X", color="#33b149", markersize=10, alpha=0.95, label="Target")
    arm1, = ax.plot([], [], [], "-", color="#333333", lw=3.2)
    arm2, = ax.plot([], [], [], "-", color="#333333", lw=3.2)
    front, = ax.plot([], [], [], "o", color="#d81b60", markersize=7, label="Front Rotors")
    back, = ax.plot([], [], [], "o", color="#1f77b4", markersize=7)
    center, = ax.plot([], [], [], "o", color="black", markersize=5)
    ax.plot([], [], [], "-", color="#ff7f0e", lw=2.4, label="Thrust Axis")     # legend entry for the arrow
    thrust_arrow = [None]

    box_props = dict(boxstyle="round,pad=0.45", facecolor="#ffffff", edgecolor="#293241", alpha=0.95, lw=1.0)
    hud = ax.text2D(0.02, 0.97, "", transform=ax.transAxes, fontsize=10.2, fontweight="bold", family="monospace",
                    verticalalignment="top", bbox=box_props, color="#111111", zorder=100)
    ax.legend(loc="upper right", fontsize=8.8, frameon=True, facecolor="white", edgecolor="#293241",
              framealpha=0.95).set_zorder(99)

    # Right: 5 stacked telemetry plots
    ax_p = fig.add_subplot(gs[0, 1])
    ax_a = fig.add_subplot(gs[1, 1], sharex=ax_p)
    ax_f = fig.add_subplot(gs[2, 1], sharex=ax_p)
    ax_w = fig.add_subplot(gs[3, 1], sharex=ax_p)
    ax_q = fig.add_subplot(gs[4, 1], sharex=ax_p)
    ax_p.set_title(f"States, Controls & Solver Frequency (N = {N})", fontsize=13, fontweight="bold")
    for a, series in ((ax_p, (px, pz)), (ax_a, (pitch_plot,)), (ax_f, controls.T), (ax_w, (states[:, 11],)), (ax_q, (freqs,))):
        for d in series:
            a.plot(times, d, lw=1.3, color="gray", alpha=0.3)
    for d in (refs[:, 0], refs[:, 2]):
        ax_p.plot(times, d, color="black", linestyle="--", lw=1.0, alpha=0.45)
    ax_a.plot(times, pitch_ref_plot, color="black", linestyle="--", lw=1.0, alpha=0.45, label="Needed by Circle")
    ax_w.plot(times, refs[:, 4], color="black", linestyle="--", lw=1.0, alpha=0.45, label="Needed by Circle")
    ax_f.axhline(F_MAX, color="red", linestyle="--", alpha=0.5, label="Limits")
    ax_f.axhline(0.0, color="red", linestyle="--", alpha=0.5)

    def pad_lim(a, d, p=0.14, r_min=0.1):
        lo, hi = float(np.min(d)), float(np.max(d))
        r = max(hi - lo, r_min)
        a.set_ylim(lo - p * r, hi + p * r)

    pad_lim(ax_p, np.concatenate([px, pz]))
    ax_a.set_ylim(-200.0, 200.0)
    ax_a.set_yticks([-180, -90, 0, 90, 180])
    ax_f.set_ylim(-0.6, F_MAX * 1.12)
    pad_lim(ax_w, np.concatenate([states[:, 11], refs[:, 4]]), r_min=1.0)
    f_ref = freqs[1:] if n > 1 else freqs
    ax_q.set_ylim(0.0, max(float(np.max(f_ref)) * 1.18, 500.0))
    for a, lbl in [(ax_p, "Pos [m]"), (ax_a, "Pitch [deg]"), (ax_f, "Rotor [N]"), (ax_w, "Pitch Rate [rad/s]"),
                   (ax_q, "Freq [Hz]")]:
        a.set_ylabel(lbl, fontsize=10.5)
        a.set_xlim(0.0, t_max)
        a.grid(True, linestyle="-", lw=1.0, alpha=0.3, color="#adb5bd")
    ax_q.set_xlabel("Time [s]", fontsize=10.5)

    def live(a, color, label=None, lw=2.0):
        ln, = a.plot([], [], lw=lw, color=color, label=label)
        pt, = a.plot([], [], "o", color=color, ms=4.5)
        return ln, pt

    rotor_colors = ["#d81b60", "#1f77b4", "#2ca02c", "#ff7f0e"]
    lines = [(live(ax_p, "#1f77b4", "x"), px), (live(ax_p, "#2ca02c", "z"), pz),
             (live(ax_a, "#9467bd", "Pitch", 2.2), pitch_plot)]
    lines += [(live(ax_f, rotor_colors[i], f"f{i + 1}", 1.6), controls[:, i]) for i in range(NU)]
    lines += [(live(ax_w, "#ee6c4d", "Pitch Rate", 2.2), states[:, 11]), (live(ax_q, "#8c564b", None, 2.0), freqs)]
    ax_p.legend(loc="upper right", fontsize=8.2, ncol=2)
    ax_a.legend(loc="upper right", fontsize=8.2, ncol=2)
    ax_f.legend(loc="upper right", fontsize=8.2, ncol=5)
    ax_w.legend(loc="lower right", fontsize=8.2, ncol=2)

    def draw_frame(i):
        t = times[i]
        c = states[i, 0:3]
        Rm = rotmat(states[i, 3:7])
        rw = c + rotors_b @ Rm.T
        arm1.set_data_3d(rw[[0, 2], 0], rw[[0, 2], 1], rw[[0, 2], 2])
        arm2.set_data_3d(rw[[1, 3], 0], rw[[1, 3], 1], rw[[1, 3], 2])
        front.set_data_3d(rw[[0, 3], 0], rw[[0, 3], 1], rw[[0, 3], 2])
        back.set_data_3d(rw[[1, 2], 0], rw[[1, 2], 1], rw[[1, 2], 2])
        center.set_data_3d([c[0]], [c[1]], [c[2]])
        if thrust_arrow[0] is not None:
            thrust_arrow[0].remove()
        bz = 0.6 * Rm[:, 2]                    # body z axis: the direction of the thrust
        thrust_arrow[0] = ax.quiver(c[0], c[1], c[2], bz[0], bz[1], bz[2], color="#ff7f0e", lw=2.4,
                                    arrow_length_ratio=0.3)
        traj_line.set_data_3d(px[:i + 1], py[:i + 1], pz[:i + 1])
        shadow_line.set_data_3d(px[:i + 1], py[:i + 1], np.full(i + 1, z_floor))
        hz = horizons[i]
        pred_line.set_data_3d(hz[:, 0], hz[:, 1], hz[:, 2])
        target.set_data_3d([refs[i, 0]], [refs[i, 1]], [refs[i, 2]])
        hud.set_text(f"Time  : {t:5.2f} s | Pitch: {pitch[i]:6.0f} deg\n"
                     f"Solver: {freqs[i]:,.0f} Hz (med {med_hz:,.0f} Hz)\n"
                     f"RMSE  : {rmse:.3f} m")
        tt = times[:i + 1]
        for (ln, pt), d in lines:
            ln.set_data(tt, d[:i + 1]); pt.set_data([t], [d[i]])

    fps = 25
    stride = max(1, int(round(1.0 / (fps * (times[1] - times[0]))))) if n > 1 else 1   # real time
    frame_ids = list(range(0, n, stride))
    if frame_ids[-1] != n - 1:
        frame_ids.append(n - 1)
    if show:
        from matplotlib.animation import FuncAnimation
        anim = FuncAnimation(fig, draw_frame, frames=frame_ids, interval=1000.0 / fps, repeat=True)  # noqa: F841
        plt.show()
        return
    save_clean_gif(fig, draw_frame, frame_ids, gif_path, fps=fps)
    plt.close(fig)
    print(f"Saved quadrotor flip animation to {gif_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--gif", default=None, help="write an animation to this path")
    ap.add_argument("--show", action="store_true", help="play the animation in a window instead of saving it")
    ap.add_argument("--no-checks", action="store_true", help="testing: run the full time with no failure checks or assertions")
    ap.add_argument("--sqp-tol", type=float, default=0.0, help="outer SQP early-exit tolerance on max relative trajectory step (0: off)")
    args = ap.parse_args()
    out = run_quad_flip_circle(checks=not args.no_checks, sqp_tol=args.sqp_tol)
    if args.gif or args.show:
        render_gif(args.gif, *out, show=args.show)


if __name__ == "__main__":
    main()
