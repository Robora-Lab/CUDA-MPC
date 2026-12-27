#!/usr/bin/env python3
# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/BabakAkbari/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License with Citation Requirement (see LICENSE). Any public work that uses
# this code must cite: B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive
# Control," arXiv:2608.03051, 2026.

"""
Python example: High-Speed Drift Parking (handbrake turn into a parallel slot) with cuda_mpc.

Problem:     come down the lane at speed, lock the rear wheels to break the rear tires loose, spin
             180 deg and slide sideways into a curbside slot between two parked cars, stopping in it:
             from (0, 0, 0) at 12 m/s (run_drift_parking(v_start=, x_start=, y_start=) to change) to the
             slot at (18, -3) facing pi.
Model:       dynamic bicycle with tire slip about the center of gravity.
             state [X, Y, psi, vx, vy, r] (world position, heading, body-frame velocities, yaw rate),
             input [kappa, delta]: rear longitudinal grip used (kappa * mu * Fz_rear; < 0 brakes) and
             front steering.
             Tires: simplified Pacejka Fy = D sin(C atan(B alpha)) without a post-peak drop (C = 1);
             the rear lateral grip shrinks with sqrt(1 - kappa^2) (friction ellipse), so a hard rear
             brake lets the rear slide out. Normal loads are constant (no load transfer).
Cost:        quadratic tracking of the parked pose (facing -x after the spin), input and input-rate
             weights.
Constraints: Box (kappa and steering limits) + OBCA against the two parked cars and the curb.
Jacobians:   analytic (exact).
Plant:       a numpy twin of the same dynamic bicycle with tire slip, RK4 with 5 substeps per control step.
MPC:         one constant target and identical settings on every step: N = 90, dt = 50 ms (4.5 s
             horizon), up to 30 SQP x 300 ADMM per solve with full warm start and early exit at
             tol = 1e-4.

Usage:
  python3 python/examples/drift_parking_py.py
  python3 python/examples/drift_parking_py.py --show
  python3 python/examples/drift_parking_py.py --gif media/drift_parking_py.gif
  python3 python/examples/drift_parking_py.py --no-checks --show   (testing: no failure checks)
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "examples", "common"))
import cuda_mpc
from timing_utils import median_solve_hz, status_summary, tail_solve_ms

# Vehicle (reference point: center of gravity)
MASS, IZ = 1500.0, 2500.0
LF, LR = 1.2, 1.4                 # CG to front / rear axle (m)
MU, G = 0.9, 9.81
B_TIRE, C_TIRE = 8.0, 1.0         # Pacejka shape (C = 1: saturates without a post-peak drop)
V0 = 3.0                          # slip-angle regularization speed (m/s), keeps the model smooth at rest
DRAG = 0.05                       # linear drag (1/s)
FZF = MASS * G * LR / (LF + LR)
FZR = MASS * G * LF / (LF + LR)
OH_F, OH_R, W_CAR = 0.9, 0.8, 1.8  # front / rear overhang beyond the axles, width
EGO_G = [LF + OH_F, LR + OH_R, W_CAR / 2, W_CAR / 2]
KAPPA_MIN, KAPPA_MAX, STEER_MAX = -0.95, 0.6, 0.6

PARAMS = (f"float m = {MASS}f; float Iz = {IZ}f; float lf = {LF}f; float lr = {LR}f; "
          f"float Df = {MU * FZF}f; float Dr = {MU * FZR}f; float B = {B_TIRE}f; float C = {C_TIRE}f; "
          f"float v0 = {V0}f; float drag = {DRAG}f;")

DYNAMICS = """
        const float psi = x[2], vx = x[3], vy = x[4], r = x[5];
        const float kap = u[0], del = u[1];
        const float cd = cosf(del), sd = sinf(del);
        // front tire: velocity in the wheel frame, slip angle, lateral force
        const float vyf = vy + p.lf * r;
        const float lon_f = vx * cd + vyf * sd, lat_f = -vx * sd + vyf * cd;
        const float a_f = -atan2f(lat_f, sqrtf(lon_f * lon_f + p.v0 * p.v0));
        const float Fyf = p.Df * sinf(p.C * atanf(p.B * a_f));
        // rear tire: longitudinal force kappa * Dr, lateral grip scaled by the friction ellipse
        const float vyr = vy - p.lr * r;
        const float a_r = -atan2f(vyr, sqrtf(vx * vx + p.v0 * p.v0));
        const float Fxr = kap * p.Dr;
        const float Fyr = sqrtf(fmaxf(1.0f - kap * kap, 1e-4f)) * p.Dr * sinf(p.C * atanf(p.B * a_r));
        dx[0] = vx * cosf(psi) - vy * sinf(psi);
        dx[1] = vx * sinf(psi) + vy * cosf(psi);
        dx[2] = r;
        dx[3] = (Fxr - Fyf * sd) / p.m + vy * r - p.drag * vx;
        dx[4] = (Fyr + Fyf * cd) / p.m - vx * r - p.drag * vy;
        dx[5] = (p.lf * Fyf * cd - p.lr * Fyr) / p.Iz;
"""


JACOBIAN = """
        const float psi = x[2], vx = x[3], vy = x[4], r = x[5];
        const float kap = u[0], del = u[1];
        const float cd = cosf(del), sd = sinf(del), cp = cosf(psi), sp = sinf(psi);
        // front tire, derivatives over (vx, vy, r, delta)
        const float vyf = vy + p.lf * r;
        const float lon_f = vx * cd + vyf * sd, lat_f = -vx * sd + vyf * cd;
        const float s_f = sqrtf(lon_f * lon_f + p.v0 * p.v0);
        const float a_f = -atan2f(lat_f, s_f);
        const float den_f = lat_f * lat_f + s_f * s_f;
        const float dlon[4] = {cd, sd, p.lf * sd, lat_f};
        const float dlat[4] = {-sd, cd, p.lf * cd, -lon_f};
        const float t_f = atanf(p.B * a_f);
        const float Fyf = p.Df * sinf(p.C * t_f);
        const float dF_f = p.Df * cosf(p.C * t_f) * p.C * p.B / (1.0f + p.B * p.B * a_f * a_f);
        float dFyf[4];
        for (int i = 0; i < 4; ++i) {
            const float ds = lon_f * dlon[i] / s_f;
            dFyf[i] = dF_f * (-(s_f * dlat[i] - lat_f * ds) / den_f);
        }
        // rear tire, derivatives over (vx, vy, r) and kappa
        const float vyr = vy - p.lr * r;
        const float s_r = sqrtf(vx * vx + p.v0 * p.v0);
        const float a_r = -atan2f(vyr, s_r);
        const float den_r = vyr * vyr + s_r * s_r;
        const float t_r = atanf(p.B * a_r);
        const float Fr = p.Dr * sinf(p.C * t_r);
        const float dF_r = p.Dr * cosf(p.C * t_r) * p.C * p.B / (1.0f + p.B * p.B * a_r * a_r);
        const float q = 1.0f - kap * kap;
        const float sq = sqrtf(fmaxf(q, 1e-4f));
        const float dsq = (q > 1e-4f) ? -kap / sq : 0.0f;
        const float dar[3] = {vyr * vx / (s_r * den_r), -s_r / den_r, p.lr * s_r / den_r};
        const float Fyr = sq * Fr;
        float dFyr[3];
        for (int i = 0; i < 3; ++i) dFyr[i] = sq * dF_r * dar[i];
        const float dFyr_k = dsq * Fr;
        // kinematics
        Jx[0 * NX + 2] = -vx * sp - vy * cp; Jx[0 * NX + 3] = cp; Jx[0 * NX + 4] = -sp;
        Jx[1 * NX + 2] =  vx * cp - vy * sp; Jx[1 * NX + 3] = sp; Jx[1 * NX + 4] =  cp;
        Jx[2 * NX + 5] = 1.0f;
        // dvx = (Fxr - Fyf sd) / m + vy r - drag vx
        Jx[3 * NX + 3] = -sd * dFyf[0] / p.m - p.drag;
        Jx[3 * NX + 4] = -sd * dFyf[1] / p.m + r;
        Jx[3 * NX + 5] = -sd * dFyf[2] / p.m + vy;
        Ju[3 * NU_CTRL + 0] = p.Dr / p.m;
        Ju[3 * NU_CTRL + 1] = (-sd * dFyf[3] - Fyf * cd) / p.m;
        // dvy = (Fyr + Fyf cd) / m - vx r - drag vy
        Jx[4 * NX + 3] = (dFyr[0] + cd * dFyf[0]) / p.m - r;
        Jx[4 * NX + 4] = (dFyr[1] + cd * dFyf[1]) / p.m - p.drag;
        Jx[4 * NX + 5] = (dFyr[2] + cd * dFyf[2]) / p.m - vx;
        Ju[4 * NU_CTRL + 0] = dFyr_k / p.m;
        Ju[4 * NU_CTRL + 1] = (cd * dFyf[3] - Fyf * sd) / p.m;
        // dr = (lf Fyf cd - lr Fyr) / Iz
        Jx[5 * NX + 3] = (p.lf * cd * dFyf[0] - p.lr * dFyr[0]) / p.Iz;
        Jx[5 * NX + 4] = (p.lf * cd * dFyf[1] - p.lr * dFyr[1]) / p.Iz;
        Jx[5 * NX + 5] = (p.lf * cd * dFyf[2] - p.lr * dFyr[2]) / p.Iz;
        Ju[5 * NU_CTRL + 0] = -p.lr * dFyr_k / p.Iz;
        Ju[5 * NU_CTRL + 1] = (p.lf * (cd * dFyf[3] - Fyf * sd)) / p.Iz;
"""


def build_model() -> cuda_mpc.ModelSpec:
    return cuda_mpc.ModelSpec(name="PyDriftCar", nx=6, nu=2, params_struct=PARAMS,
                              dynamics_body=DYNAMICS, jacobian_body=JACOBIAN)


def f_np(s, u):
    """NumPy copy of the model, for the closed-loop simulation."""
    psi, vx, vy, r = s[2], s[3], s[4], s[5]
    kap, de = u
    cd, sd = np.cos(de), np.sin(de)
    vyf = vy + LF * r
    lon_f, lat_f = vx * cd + vyf * sd, -vx * sd + vyf * cd
    a_f = -np.arctan2(lat_f, np.sqrt(lon_f**2 + V0**2))
    Fyf = MU * FZF * np.sin(C_TIRE * np.arctan(B_TIRE * a_f))
    vyr = vy - LR * r
    a_r = -np.arctan2(vyr, np.sqrt(vx**2 + V0**2))
    Fxr = kap * MU * FZR
    Fyr = np.sqrt(max(1.0 - kap**2, 1e-4)) * MU * FZR * np.sin(C_TIRE * np.arctan(B_TIRE * a_r))
    return np.array([
        vx * np.cos(psi) - vy * np.sin(psi),
        vx * np.sin(psi) + vy * np.cos(psi),
        r,
        (Fxr - Fyf * sd) / MASS + vy * r - DRAG * vx,
        (Fyr + Fyf * cd) / MASS - vx * r - DRAG * vy,
        (LF * Fyf * cd - LR * Fyr) / IZ,
    ])


def rk4(s, u, dt, sub=5):
    h = dt / sub
    for _ in range(sub):
        k1 = f_np(s, u)
        k2 = f_np(s + 0.5 * h * k1, u)
        k3 = f_np(s + 0.5 * h * k2, u)
        k4 = f_np(s + h * k3, u)
        s = s + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return s


# Scene: lane along +x at y = 0, curb below; the slot between two parked cars, car parks facing -x (180 deg spin)
TARGET = [18.0, -3.0, np.pi, 0.0, 0.0, 0.0]
GAP = 1.2                                          # free length in the slot ahead of and behind the car (m)
CURB_Y = TARGET[1] - W_CAR / 2 - 0.35              # top of the curb
OBS_REAR  = [TARGET[0] - EGO_G[0] - GAP - 4.4, TARGET[0] - EGO_G[0] - GAP, CURB_Y + 0.1, CURB_Y + 1.9]
OBS_FRONT = [TARGET[0] + EGO_G[1] + GAP, TARGET[0] + EGO_G[1] + GAP + 4.4, CURB_Y + 0.1, CURB_Y + 1.9]
OBS_CURB  = [-5.0, 32.0, CURB_Y - 2.0, CURB_Y]
OBSTACLES = [OBS_REAR, OBS_FRONT, OBS_CURB]
D_MIN = 0.15


def vehicle_corners(x, y, psi):
    local = np.array([[EGO_G[0], W_CAR / 2], [EGO_G[0], -W_CAR / 2], [-EGO_G[1], -W_CAR / 2], [-EGO_G[1], W_CAR / 2]])
    c, s = np.cos(psi), np.sin(psi)
    return local @ np.array([[c, s], [-s, c]]) + np.array([x, y])


def clearance(x, y, psi):
    """Separating-axis clearance between the car and the nearest obstacle box (> 0: no contact)."""
    car = vehicle_corners(x, y, psi)
    c, s = np.cos(psi), np.sin(psi)
    axes = [np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([c, s]), np.array([-s, c])]
    best = 1e9
    for x0, x1, y0, y1 in OBSTACLES:
        ob = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        best = min(best, max(max((car @ a).min() - (ob @ a).max(), (ob @ a).min() - (car @ a).max()) for a in axes))
    return best


def run_drift_parking(steps: int = 150, N: int = 90, dt: float = 0.05, v_start: float = 12.0,
                      x_start: float = 0.0, y_start: float = 0.0, checks: bool = True, sqp_tol: float = 1e-3):
    model = build_model()
    model.use_preconditioning = True
    box = cuda_mpc.Box(u_min=[KAPPA_MIN, -STEER_MAX], u_max=[KAPPA_MAX, STEER_MAX])
    obca = cuda_mpc.OBCA(
        n_obs=3, pose=[0, 1, 2],  # (X, Y, psi) are the first three states
        obs_min=[v for o in OBSTACLES for v in (o[0], o[2])],
        obs_max=[v for o in OBSTACLES for v in (o[1], o[3])],
        ego_g=EGO_G, d_min=D_MIN)
    solver = cuda_mpc.compile_solver(model, N=N, constraints=[box, obca], verbose=True)
    solver.set_options(sqp_iterations=30, admm_iterations=300, dt=dt, exit_tol=1e-4, rel_tol=1e-4, sqp_tol=sqp_tol,
                       rho_x=[100.0] * 6, rho_u=[3000.0, 3000.0],
                       precond_x=[0.0, 0.0, 0.0, 8.0, 0.0, 0.0])  # preconditioner at a moving car (steering acts)
    # state [X, Y, psi, vx, vy, r], input [kappa, delta]
    solver.set_cost(Q=[1, 1, 10, 0.1, 0.1, 0.1], R=[1, 1], Q_terminal=[200, 1000, 2000, 50, 50, 50], Wdu=[1, 20])
    solver.set_reference(TARGET)

    x = np.array([x_start, y_start, 0.0, v_start, 0.0, 0.0])
    u = np.zeros(2)
    times = np.arange(steps) * dt
    states, controls = np.zeros((steps, 6)), np.zeros((steps, 2))
    freqs, statuses = np.zeros(steps), []
    horizons = np.zeros((steps, N + 1, 3), dtype=np.float32)
    min_clr = 1e9
    for k in range(steps):
        states[k] = x
        u_opt, st = solver.solve(x, u)
        u = u_opt.astype(np.float64)
        controls[k], freqs[k] = u, st["freq_hz"]
        statuses.append(st["status"])
        horizons[k] = solver.predicted_trajectory()[:, :3]
        min_clr = min(min_clr, clearance(*x[:3]))
        x = rk4(x, u, dt)

    slip = sideslip_deg(states)
    err = np.hypot(x[0] - TARGET[0], x[1] - TARGET[1])
    head_err = np.degrees(abs(np.arctan2(np.sin(x[2] - TARGET[2]), np.cos(x[2] - TARGET[2]))))
    p99_ms, max_ms = tail_solve_ms(freq_hz=freqs)
    print(f"[py drift parking] steps={steps} | med_freq={median_solve_hz(freq_hz=freqs):.1f} Hz | "
          f"p99={p99_ms:.3f} ms max={max_ms:.3f} ms | {status_summary(statuses)} | "
          f"x_end=[{x[0]:.3f}, {x[1]:.3f}, {x[2]:.3f}] | pos_err={err:.3f} m head_err={head_err:.1f} deg | "
          f"max_slip={np.abs(slip).max():.1f} deg max_yaw_rate={np.abs(states[:, 5]).max():.2f} rad/s | "
          f"min_clr={min_clr:+.3f} m")

    if checks:
        assert err < 0.20, f"Car did not stop in the slot: {x}"
        assert head_err < 5.0, f"Car not aligned with the slot: {x[2]}"
        assert np.hypot(x[3], x[4]) < 0.2, f"Car still moving: {x}"
        assert min_clr > 0.0, f"Collision! min_clr={min_clr}"
        assert np.abs(slip).max() > 45.0, "No drift: the car never slid"
    return times, states, controls, freqs, horizons, N


def sideslip_deg(states):
    """Body sideslip angle (deg): direction of travel relative to the heading (set to 0 near standstill)."""
    speed = np.hypot(states[:, 3], states[:, 4])
    return np.where(speed > 0.5, np.degrees(np.arctan2(states[:, 4], np.abs(states[:, 3]))), 0.0)


# ---------------- animation ----------------
def render_gif(gif_path, times, states, controls, freqs, horizons, N, show=False):
    """write the animation to gif_path, or with show=True play it in a window (nothing saved)."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    import matplotlib.gridspec as gridspec
    from matplotlib.collections import LineCollection
    from gif_utils import save_clean_gif

    X, Y, PSI, VX, VY, R = states.T
    kappa, steer = controls.T
    speed = np.hypot(VX, VY)
    slip = sideslip_deg(states)
    med_hz = median_solve_hz(freq_hz=freqs)
    t_max = times[-1]

    # Wheel centres (body frame): front left/right, rear left/right
    W_OFF = [(LF, W_CAR / 2 - 0.15), (LF, -W_CAR / 2 + 0.15), (-LR, W_CAR / 2 - 0.15), (-LR, -W_CAR / 2 + 0.15)]

    def wheel_track(x, y, psi, k):
        ox, oy = W_OFF[k]
        return np.stack([x + ox * np.cos(psi) - oy * np.sin(psi), y + ox * np.sin(psi) + oy * np.cos(psi)], -1)

    # Skid marks where the rear tires slide (slip angle beyond the linear range, or locked by the brake)
    a_r = np.abs(np.arctan2(VY - LR * R, np.sqrt(VX**2 + V0**2)))
    skid = (a_r > 0.12) | ((kappa < -0.5) & (speed > 1.0))
    rear_l, rear_r = wheel_track(X, Y, PSI, 2), wheel_track(X, Y, PSI, 3)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig = plt.figure(figsize=(15, 9), dpi=100)
    gs = gridspec.GridSpec(5, 2, width_ratios=[1.75, 1.0], wspace=0.17, hspace=0.45,
                           left=0.05, right=0.98, top=0.93, bottom=0.07)

    # Left: top-down street view
    ax = fig.add_subplot(gs[:, 0])
    ax.set_aspect("equal")
    ax.set_facecolor("#ffffff")
    ax.grid(True, linestyle="--", linewidth=1.2, alpha=0.5, color="#adb5bd")
    ax.set_title("CUDA MPC (Python): High-Speed Drift Parking", fontsize=14, fontweight="bold", pad=10)
    ax.set_xlabel("X Position [m]", fontsize=12)
    ax.set_ylabel("Y Position [m]", fontsize=12)
    ax.set_xlim(min(-2.5, float(X.min()) - 3.0), 29.0)
    ax.set_ylim(CURB_Y - 0.9, 5.2)
    ax.axhline(1.6, color="#adb5bd", linestyle=":", linewidth=1.5, alpha=0.8, zorder=1)

    for idx, obs in enumerate([OBS_REAR, OBS_FRONT]):
        ax.add_patch(patches.Rectangle((obs[0], obs[2]), obs[1] - obs[0], obs[3] - obs[2],
                                       facecolor="#3a86ff", edgecolor="#293241", linewidth=2,
                                       label="Parked Cars" if idx == 0 else None, zorder=2))
    ax.add_patch(patches.Rectangle((OBS_CURB[0], OBS_CURB[2]), OBS_CURB[1] - OBS_CURB[0], OBS_CURB[3] - OBS_CURB[2],
                                   facecolor="#ced4da", edgecolor="#293241", linewidth=2, hatch="///", alpha=0.95,
                                   label="Sidewalk Curb", zorder=2))
    # Start and target poses: footprint, reference point and heading arrow (as in the truck examples)
    for (px, py, pth), col, lbl in (((X[0], Y[0], PSI[0]), "#8E44AD", "Start Pose"),
                                    (tuple(TARGET[:3]), "#33b149", "Target Pose")):
        ax.add_patch(patches.Polygon(vehicle_corners(px, py, pth), closed=True, facecolor="none", edgecolor=col,
                                     linewidth=1.8, linestyle="--", zorder=3, label=lbl))
        ax.plot(px, py, marker="o", color=col, markersize=7, zorder=3.5)
        ax.add_patch(patches.FancyArrowPatch((px, py), (px + 2.2 * np.cos(pth), py + 2.2 * np.sin(pth)), color=col,
                                             arrowstyle="-|>", mutation_scale=18, lw=2.5, zorder=3.5))

    skid_l = LineCollection([], colors="#6c757d", linewidths=3.0, alpha=0.45, zorder=2.5, label="Skid Marks (rear)")
    skid_r = LineCollection([], colors="#6c757d", linewidths=3.0, alpha=0.45, zorder=2.5)
    ax.add_collection(skid_l)
    ax.add_collection(skid_r)
    history_line, = ax.plot([], [], color="#1d3557", linewidth=2.0, zorder=2.6, label="CG History")
    horizon_line, = ax.plot([], [], color="#454653", linestyle="--", linewidth=2.2, zorder=3.2, label="Predicted CG Path")
    fl_line, = ax.plot([], [], color="#f77f00", linestyle="--", linewidth=1.5, zorder=3.1, label="Predicted Front-Left Wheel")
    fr_line, = ax.plot([], [], color="#00a6b4", linestyle="--", linewidth=1.5, zorder=3.1, label="Predicted Front-Right Wheel")
    car_poly = patches.Polygon(np.zeros((4, 2)), closed=True, facecolor="#ee6c4d", edgecolor="black", lw=2, zorder=4)
    ax.add_patch(car_poly)
    w_len, w_wid = 0.6, 0.24
    w_local = np.array([[w_len / 2, w_wid / 2], [w_len / 2, -w_wid / 2], [-w_len / 2, -w_wid / 2], [-w_len / 2, w_wid / 2]])
    wheels = [patches.Polygon(np.zeros((4, 2)), closed=True, facecolor="black", edgecolor="black", zorder=4.5)
              for _ in range(4)]
    for w in wheels:
        ax.add_patch(w)
    heading_arrow = patches.FancyArrowPatch((0, 0), (0, 0), color="#28396c", arrowstyle="-|>", mutation_scale=18,
                                            lw=2, zorder=5, label="Heading")
    vel_arrow = patches.FancyArrowPatch((0, 0), (0, 0), color="#d81b60", arrowstyle="-|>", mutation_scale=18,
                                        lw=2, zorder=5, label="Velocity")
    ax.add_patch(heading_arrow)
    ax.add_patch(vel_arrow)

    hud = ax.text(0.02, 0.97, "", transform=ax.transAxes, fontsize=11, fontweight="bold", va="top", zorder=100,
                  bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#293241", alpha=0.95))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=9.5, frameon=True, facecolor="#ffffff",
              edgecolor="black", framealpha=1.0, ncol=4).set_zorder(99)

    # Right: 5 stacked telemetry plots
    ax_v = fig.add_subplot(gs[0, 1])
    ax_b = fig.add_subplot(gs[1, 1], sharex=ax_v)
    ax_r = fig.add_subplot(gs[2, 1], sharex=ax_v)
    ax_u = fig.add_subplot(gs[3, 1], sharex=ax_v)
    ax_f = fig.add_subplot(gs[4, 1], sharex=ax_v)
    ax_v.set_title(f"States, Controls & Solver Frequency (N = {N})", fontsize=13, fontweight="bold")

    ax_v.plot(times, speed, lw=1.4, color="gray", alpha=0.3)
    ax_b.plot(times, slip, lw=1.4, color="gray", alpha=0.3)
    ax_r.plot(times, R, lw=1.4, color="gray", alpha=0.3)
    ax_u.step(times, kappa, where="post", lw=1.4, color="gray", alpha=0.3)
    ax_u.step(times, steer, where="post", lw=1.4, color="gray", alpha=0.3)
    ax_f.plot(times, freqs, lw=1.4, color="gray", alpha=0.3)
    for a in (ax_b, ax_r):
        a.axhline(0.0, color="black", linestyle="--", alpha=0.45)
    ax_u.axhline(KAPPA_MIN, color="red", linestyle="--", alpha=0.5, label="$\\kappa$ limits")
    ax_u.axhline(KAPPA_MAX, color="red", linestyle="--", alpha=0.5)

    def pad_lim(a, d, p=0.12, r_min=0.5):
        lo, hi = float(np.min(d)), float(np.max(d))
        r = max(hi - lo, r_min)
        a.set_ylim(lo - p * r, hi + p * r)

    pad_lim(ax_v, speed)
    pad_lim(ax_b, slip, r_min=10.0)
    pad_lim(ax_r, R)
    ax_u.set_ylim(-1.1, 0.8)
    pad_lim(ax_f, freqs[1:] if len(freqs) > 1 else freqs, 0.2, r_min=1.0)
    for a, lbl in [(ax_v, "speed [m/s]"), (ax_b, "sideslip [deg]"), (ax_r, "yaw rate [rad/s]"),
                   (ax_u, "inputs"), (ax_f, "Freq [Hz]")]:
        a.set_ylabel(lbl, fontsize=11)
        a.set_xlim(0, t_max)
        a.grid(True, linestyle="-", linewidth=1.0, alpha=0.3, color="#adb5bd")
    ax_f.set_xlabel("Time [s]", fontsize=11)

    lv, = ax_v.plot([], [], lw=2.3, color="#1f77b4"); pv, = ax_v.plot([], [], "o", color="#1f77b4", ms=5)
    lb, = ax_b.plot([], [], lw=2.3, color="#d81b60"); pb, = ax_b.plot([], [], "o", color="#d81b60", ms=5)
    lr, = ax_r.plot([], [], lw=2.3, color="#9467bd"); pr, = ax_r.plot([], [], "o", color="#9467bd", ms=5)
    lk, = ax_u.plot([], [], drawstyle="steps-post", lw=2.0, color="#ff7f0e", label="$\\kappa$ (rear grip)")
    pk, = ax_u.plot([], [], "o", color="#ff7f0e", ms=5)
    ls, = ax_u.plot([], [], drawstyle="steps-post", lw=2.0, color="#2ca02c", label="steer [rad]")
    ps, = ax_u.plot([], [], "o", color="#2ca02c", ms=5)
    ax_u.legend(loc="lower right", fontsize=8.5, ncol=3)
    lf, = ax_f.plot([], [], lw=2.0, color="#8c564b"); pf, = ax_f.plot([], [], "o", color="#8c564b", ms=5)

    def segments(pts, mask, i):
        return [pts[j:j + 2] for j in range(i) if mask[j] and mask[j + 1]]

    def draw_frame(i):
        xc, yc, pc = X[i], Y[i], PSI[i]
        car_poly.set_xy(vehicle_corners(xc, yc, pc))
        c, s = np.cos(pc), np.sin(pc)
        Rm = np.array([[c, -s], [s, c]])
        for k in range(4):
            ang = pc + (steer[i] if k < 2 else 0.0)
            ca, sa = np.cos(ang), np.sin(ang)
            wheels[k].set_xy(w_local @ np.array([[ca, sa], [-sa, ca]]) + wheel_track(xc, yc, pc, k))
        heading_arrow.set_positions((xc, yc), (xc + 2.4 * c, yc + 2.4 * s))
        vw = Rm @ np.array([VX[i], VY[i]])
        vel_arrow.set_positions((xc, yc), (xc + 0.3 * vw[0], yc + 0.3 * vw[1]))

        hx, hy, hp = horizons[i, :, 0], horizons[i, :, 1], horizons[i, :, 2]
        horizon_line.set_data(hx, hy)
        fl, fr = wheel_track(hx, hy, hp, 0), wheel_track(hx, hy, hp, 1)
        fl_line.set_data(fl[:, 0], fl[:, 1])
        fr_line.set_data(fr[:, 0], fr[:, 1])
        history_line.set_data(X[:i + 1], Y[:i + 1])
        skid_l.set_segments(segments(rear_l, skid, i))
        skid_r.set_segments(segments(rear_r, skid, i))

        hud.set_text(f"Time: {times[i]:.2f} s\nSolver: {freqs[i]:.0f} Hz (med {med_hz:.0f} Hz)\n"
                     f"Speed: {speed[i] * 3.6:.0f} km/h\nSideslip: {slip[i]:+.0f}\u00b0")

        tt = times[:i + 1]
        lv.set_data(tt, speed[:i + 1]); pv.set_data([times[i]], [speed[i]])
        lb.set_data(tt, slip[:i + 1]); pb.set_data([times[i]], [slip[i]])
        lr.set_data(tt, R[:i + 1]); pr.set_data([times[i]], [R[i]])
        lk.set_data(tt, kappa[:i + 1]); pk.set_data([times[i]], [kappa[i]])
        ls.set_data(tt, steer[:i + 1]); ps.set_data([times[i]], [steer[i]])
        lf.set_data(tt, freqs[:i + 1]); pf.set_data([times[i]], [freqs[i]])

    frame_ids = list(range(len(times)))
    if show:
        from matplotlib.animation import FuncAnimation
        anim = FuncAnimation(fig, draw_frame, frames=frame_ids, interval=1000.0 / 20, repeat=True)  # noqa: F841
        plt.show()
        return
    os.makedirs(os.path.dirname(os.path.abspath(gif_path)), exist_ok=True)
    save_clean_gif(fig, draw_frame, frame_ids, gif_path, fps=20)   # dt = 0.05 s: real time
    plt.close(fig)
    print(f"Saved drift parking animation to {gif_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--gif", default=None, help="write an animation to this path")
    ap.add_argument("--show", action="store_true", help="play the animation in a window instead of saving it")
    ap.add_argument("--no-checks", action="store_true", help="testing: run the full time with no failure checks or assertions")
    ap.add_argument("--sqp-tol", type=float, default=1e-3, help="outer SQP early-exit tolerance on max relative trajectory step (0: off)")
    args = ap.parse_args()
    out = run_drift_parking(checks=not args.no_checks, sqp_tol=args.sqp_tol)
    if args.gif or args.show:
        render_gif(args.gif, *out, show=args.show)


if __name__ == "__main__":
    main()
