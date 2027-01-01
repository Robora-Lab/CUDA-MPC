#!/usr/bin/env python3
# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/Robora-Lab/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
# B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
# arXiv:2608.03051, 2026.

"""
Python example: Autonomous Racing with Nonlinear Model Predictive Contouring Control (MPCC) on a
hairpin circuit, with cuda_mpc.

Problem:     race a dynamic Pacejka-tire car at the grip limit around a closed 224 m technical circuit
             with a fast straight, sweeping S-bends and tight hairpins (min radius 7.6 m), cutting
             apexes from kerb to kerb without leaving the track. No precomputed racing line or speed
             profile: the solver discovers braking points, apex-clipping racing lines and drift angles
             online from the nonlinear contouring objective alone.
Model:       dynamic bicycle with Pacejka lateral tires and rear friction ellipse (as in
             drift_parking_py.py), augmented with track progress parameter s:
             state [X, Y, psi, vx, vy, r, s], input [kappa, delta, v_s].
Cost:        NonlinearCost (Gauss-Newton, exact Frenet-Serret Jacobian):
                 contouring error e_c(X, Y, s) (light, lets the car cut apexes across the track)
                 and lag error e_l(X, Y, s) (heavy, locks progress s to the car's projection)
             ScalarNonlinearCost (exact gradient):
                 physical arc-length progress reward -gamma * (ds_arc/ds) * v_s
             Quadratic set_cost: small yaw-rate / lateral-slip damping and control smoothness (Wdu).
Constraints: Box:                rear grip kappa, steering delta, speeds, yaw rate and progress rate v_s
             NonlinearInequality: exact signed lateral track boundaries |e_c(X, Y, s)| <= W_track - W_car/2
Jacobians:   analytic (exact) for dynamics, nonlinear cost and track boundaries.
Plant:       an independent NumPy twin of the Pacejka dynamic bicycle, RK4 with 5 substeps per step.
MPC:         identical settings on every step: N = 150, dt = 50 ms (7.5 s horizon), up to 3 SQP x 500
             ADMM per solve, warm-started.

Usage:
  python3 python/examples/mpcc_racing_py.py
  python3 python/examples/mpcc_racing_py.py --show
  python3 python/examples/mpcc_racing_py.py --gif media/mpcc_racing_py.gif
  python3 python/examples/mpcc_racing_py.py --no-checks --show
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "examples", "common"))
import cuda_mpc
from timing_utils import median_solve_hz, status_summary, tail_solve_ms

# ---------------- Vehicle (GT3 / racing-slick Pacejka dynamic bicycle) ----------------
MASS, IZ = 1500.0, 2500.0
LF, LR = 1.2, 1.4
MU, G = 1.55, 9.81                             # racing slicks (~1.55 g peak grip)
B_TIRE, C_TIRE = 8.0, 1.0
V0 = 2.0
DRAG = 0.015
FZF = MASS * G * LR / (LF + LR)
FZR = MASS * G * LF / (LF + LR)
OH_F, OH_R, W_CAR = 0.9, 0.8, 1.8
EGO_G = [LF + OH_F, LR + OH_R, W_CAR / 2, W_CAR / 2]
KAPPA_MIN, KAPPA_MAX, STEER_MAX = -0.95, 0.92, 0.55
VX_MIN, VX_MAX, VS_MAX = 0.5, 32.0, 35.0
VY_MAX, YAW_RATE_MAX = 4.0, 2.5                # beyond these the car spins

# ---------------- Closed Hairpin Race Circuit (C^inf polar-modulated centerline) ----------------
# r(th) = R0 + C2*cos(2*th) + S3*sin(3*th),  (cx, cy) = (SX*r*cos(th), SY*r*sin(th)),  th = s / R_SCALE
SX, SY = 1.35, 1.0
R0, C2, S3 = 26.0, 6.0, 5.0
TRACK_HALF_WIDTH = 3.5                         # asphalt half-width (7.0 m road)
TRACK_MARGIN = 0.15                            # safety margin from kerb edge
W_EFF = TRACK_HALF_WIDTH - W_CAR / 2 - TRACK_MARGIN   # max allowed CG offset |e_c| = 2.45 m


def track_eval_np(s):
    """Centerline (cx, cy), unit tangent (tx, ty), unit normal (nx, ny), speed |dc/dth|, curvature kappa."""
    th = s / R_SCALE
    c1, s1 = np.cos(th), np.sin(th)
    c2, s2 = np.cos(2.0 * th), np.sin(2.0 * th)
    c3, s3 = np.cos(3.0 * th), np.sin(3.0 * th)
    r = R0 + C2 * c2 + S3 * s3
    dr = -2.0 * C2 * s2 + 3.0 * S3 * c3
    ddr = -4.0 * C2 * c2 - 9.0 * S3 * s3
    cx = SX * r * c1
    cy = SY * r * s1
    dx = SX * (dr * c1 - r * s1)
    dy = SY * (dr * s1 + r * c1)
    ddx = SX * ((ddr - r) * c1 - 2.0 * dr * s1)
    ddy = SY * ((ddr - r) * s1 + 2.0 * dr * c1)
    spd = np.hypot(dx, dy)
    tx, ty = dx / spd, dy / spd
    nx, ny = -ty, tx
    kap = (dx * ddy - dy * ddx) / (spd ** 3)
    return cx, cy, tx, ty, nx, ny, spd, kap


# Compute exact lap length so R_SCALE = L / (2*pi) puts s in physical meters on average
_TH_GRID = np.linspace(0.0, 2.0 * np.pi, 4000, endpoint=False)
_r_g = R0 + C2 * np.cos(2.0 * _TH_GRID) + S3 * np.sin(3.0 * _TH_GRID)
_dr_g = -2.0 * C2 * np.sin(2.0 * _TH_GRID) + 3.0 * S3 * np.cos(3.0 * _TH_GRID)
_spd_g = np.hypot(SX * (_dr_g * np.cos(_TH_GRID) - _r_g * np.sin(_TH_GRID)),
                  SY * (_dr_g * np.sin(_TH_GRID) + _r_g * np.cos(_TH_GRID)))
LAP_LENGTH = float(np.sum(_spd_g) * (2.0 * np.pi / len(_TH_GRID)))
R_SCALE = LAP_LENGTH / (2.0 * np.pi)

# Shared CUDA inline snippet for centerline + Frenet frame at progress s = x[6]
TRACK_CUDA = f"""
        const float invR = {1.0 / R_SCALE:.9e}f;
        const float th = x[6] * invR;
        const float c1 = cosf(th), s1 = sinf(th);
        const float c2 = cosf(2.0f * th), s2 = sinf(2.0f * th);
        const float c3 = cosf(3.0f * th), s3 = sinf(3.0f * th);
        const float rad  = {R0}f + {C2}f * c2 + {S3}f * s3;
        const float dr   = -2.0f * {C2}f * s2 + 3.0f * {S3}f * c3;
        const float ddr  = -4.0f * {C2}f * c2 - 9.0f * {S3}f * s3;
        const float cx   = {SX}f * rad * c1;
        const float cy   = {SY}f * rad * s1;
        const float cdx  = {SX}f * (dr * c1 - rad * s1);
        const float cdy  = {SY}f * (dr * s1 + rad * c1);
        const float cddx = {SX}f * ((ddr - rad) * c1 - 2.0f * dr * s1);
        const float cddy = {SY}f * ((ddr - rad) * s1 + 2.0f * dr * c1);
        const float spd  = sqrtf(cdx * cdx + cdy * cdy);
        const float ispd = 1.0f / spd;
        const float tx = cdx * ispd, ty = cdy * ispd;
        const float nx = -ty, ny = tx;
        const float kap = (cdx * cddy - cdy * cddx) * ispd * ispd * ispd;
        const float darc = spd * invR;
        const float ex = x[0] - cx, ey = x[1] - cy;
        const float e_l = tx * ex + ty * ey;
        const float e_c = nx * ex + ny * ey;
"""

PARAMS = (f"float m = {MASS}f; float Iz = {IZ}f; float lf = {LF}f; float lr = {LR}f; "
          f"float Df = {MU * FZF}f; float Dr = {MU * FZR}f; float B = {B_TIRE}f; float C = {C_TIRE}f; "
          f"float v0 = {V0}f; float drag = {DRAG}f;")

DYNAMICS = """
        const float psi = x[2], vx = x[3], vy = x[4], r = x[5];
        const float kap = u[0], del = u[1], vs = u[2];
        const float cd = cosf(del), sd = sinf(del);
        const float vyf = vy + p.lf * r;
        const float lon_f = vx * cd + vyf * sd, lat_f = -vx * sd + vyf * cd;
        const float a_f = -atan2f(lat_f, sqrtf(lon_f * lon_f + p.v0 * p.v0));
        const float Fyf = p.Df * sinf(p.C * atanf(p.B * a_f));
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
        dx[6] = vs;
"""

JACOBIAN = """
        const float psi = x[2], vx = x[3], vy = x[4], r = x[5];
        const float kap = u[0], del = u[1];
        const float cd = cosf(del), sd = sinf(del), cp = cosf(psi), sp = sinf(psi);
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

        Jx[0 * NX + 2] = -vx * sp - vy * cp; Jx[0 * NX + 3] = cp; Jx[0 * NX + 4] = -sp;
        Jx[1 * NX + 2] =  vx * cp - vy * sp; Jx[1 * NX + 3] = sp; Jx[1 * NX + 4] =  cp;
        Jx[2 * NX + 5] = 1.0f;
        Jx[3 * NX + 3] = -sd * dFyf[0] / p.m - p.drag;
        Jx[3 * NX + 4] = -sd * dFyf[1] / p.m + r;
        Jx[3 * NX + 5] = -sd * dFyf[2] / p.m + vy;
        Ju[3 * NU_CTRL + 0] = p.Dr / p.m;
        Ju[3 * NU_CTRL + 1] = (-sd * dFyf[3] - Fyf * cd) / p.m;
        Jx[4 * NX + 3] = (dFyr[0] + cd * dFyf[0]) / p.m - r;
        Jx[4 * NX + 4] = (dFyr[1] + cd * dFyf[1]) / p.m - p.drag;
        Jx[4 * NX + 5] = (dFyr[2] + cd * dFyf[2]) / p.m - vx;
        Ju[4 * NU_CTRL + 0] = dFyr_k / p.m;
        Ju[4 * NU_CTRL + 1] = (cd * dFyf[3] - Fyf * sd) / p.m;
        Jx[5 * NX + 3] = (p.lf * cd * dFyf[0] - p.lr * dFyr[0]) / p.Iz;
        Jx[5 * NX + 4] = (p.lf * cd * dFyf[1] - p.lr * dFyr[1]) / p.Iz;
        Jx[5 * NX + 5] = (p.lf * cd * dFyf[2] - p.lr * dFyr[2]) / p.Iz;
        Ju[5 * NU_CTRL + 0] = -p.lr * dFyr_k / p.Iz;
        Ju[5 * NU_CTRL + 1] = (p.lf * (cd * dFyf[3] - Fyf * sd)) / p.Iz;
        Ju[6 * NU_CTRL + 2] = 1.0f;
"""


def build_model(n_aux: int = 0) -> cuda_mpc.ModelSpec:
    return cuda_mpc.ModelSpec(name="PyMPCCCar", nx=7, nu=3, n_aux=n_aux, params_struct=PARAMS,
                              dynamics_body=DYNAMICS, jacobian_body=JACOBIAN,
                              state_names=["X", "Y", "psi", "vx", "vy", "r", "s"], control_names=["kappa", "delta", "v_s"])


def f_np(s, u, grip=(1.0, 1.0), stiffness=(1.0, 1.0)):
    """The car of DYNAMICS in NumPy. grip, stiffness: of the front and rear tires, relative to the model."""
    psi, vx, vy, r = s[2], s[3], s[4], s[5]
    kap, de, vs = u
    cd, sd = np.cos(de), np.sin(de)
    vyf = vy + LF * r
    lon_f, lat_f = vx * cd + vyf * sd, -vx * sd + vyf * cd
    a_f = -np.arctan2(lat_f, np.sqrt(lon_f**2 + V0**2))
    Df, Dr = grip[0] * MU * FZF, grip[1] * MU * FZR
    Fyf = Df * np.sin(C_TIRE * np.arctan(stiffness[0] * B_TIRE * a_f))
    vyr = vy - LR * r
    a_r = -np.arctan2(vyr, np.sqrt(vx**2 + V0**2))
    Fxr = kap * Dr
    Fyr = np.sqrt(np.maximum(1.0 - kap**2, 1e-4)) * Dr * np.sin(C_TIRE * np.arctan(stiffness[1] * B_TIRE * a_r))
    return np.array([
        vx * np.cos(psi) - vy * np.sin(psi),
        vx * np.sin(psi) + vy * np.cos(psi),
        r,
        (Fxr - Fyf * sd) / MASS + vy * r - DRAG * vx,
        (Fyr + Fyf * cd) / MASS - vx * r - DRAG * vy,
        (LF * Fyf * cd - LR * Fyr) / IZ,
        vs,
    ])


def rk4(s, u, dt, sub=5, grip=(1.0, 1.0)):
    h = dt / sub
    for _ in range(sub):
        k1 = f_np(s, u, grip)
        k2 = f_np(s + 0.5 * h * k1, u, grip)
        k3 = f_np(s + 0.5 * h * k2, u, grip)
        k4 = f_np(s + h * k3, u, grip)
        s = s + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return s


def project_progress(px, py, s_guess):
    """Exact closest centerline progress s near s_guess (Newton refinement on e_l(s) = 0)."""
    s = float(s_guess)
    for _ in range(6):
        cx, cy, tx, ty, nx, ny, spd, kap = track_eval_np(s)
        ex, ey = px - cx, py - cy
        e_l = tx * ex + ty * ey
        e_c = nx * ex + ny * ey
        darc = spd / R_SCALE
        denom = darc * (1.0 - kap * e_c)
        if abs(denom) < 1e-4:
            break
        ds = np.clip(e_l / denom, -4.0, 4.0)
        s += ds
        if abs(ds) < 1e-5:
            break
    return s


def vehicle_corners(x, y, psi):
    local = np.array([[EGO_G[0], W_CAR / 2], [EGO_G[0], -W_CAR / 2], [-EGO_G[1], -W_CAR / 2], [-EGO_G[1], W_CAR / 2]])
    c, s = np.cos(psi), np.sin(psi)
    return local @ np.array([[c, s], [-s, c]]) + np.array([x, y])


def wheel_track(x, y, psi, k):
    wx, wy = (LF if k < 2 else -LR), (W_CAR / 2 - 0.12) * (1 if k % 2 == 0 else -1)
    c, s = np.cos(psi), np.sin(psi)
    return np.stack([x + c * wx - s * wy, y + s * wx + c * wy], axis=-1)


def build_solver(model, N, dt, sqp_tol, edge_price=None, **options):
    """The racing problem for a model of the car: cost, track, limits and solver settings. With edge_price, the model has one
    auxiliary variable, the distance beyond the track limits, which are then soft."""
    soft = edge_price is not None
    model.use_preconditioning = True

    box = cuda_mpc.Box(
        x_min=[-1e4, -1e4, -1e4, VX_MIN, -VY_MAX, -YAW_RATE_MAX, -1e4],
        x_max=[ 1e4,  1e4,  1e4, VX_MAX,  VY_MAX,  YAW_RATE_MAX,  1e4],
        u_min=[KAPPA_MIN, -STEER_MAX, 0.0],
        u_max=[KAPPA_MAX,  STEER_MAX, VS_MAX],
        aux_min=[0.0] if soft else None,
    )
    track_bounds = cuda_mpc.NonlinearInequality(
        rows=2,
        g_body=TRACK_CUDA + """
        g[0] =  e_c - p[0];
        g[1] = -e_c - p[0];
        """ + ("g[0] -= aux[0]; g[1] -= aux[0];" if soft else ""),
        jacobian_body=TRACK_CUDA + """
        const float de_c_ds = -darc * kap * e_l;
        J[0 * NX_BAR + 0] =  nx; J[0 * NX_BAR + 1] =  ny; J[0 * NX_BAR + 6] =  de_c_ds;
        J[1 * NX_BAR + 0] = -nx; J[1 * NX_BAR + 1] = -ny; J[1 * NX_BAR + 6] = -de_c_ds;
        """ + ("J[0 * NX_BAR + AUX_OFFSET] = J[1 * NX_BAR + AUX_OFFSET] = -1.0f;" if soft else ""),
        params=[W_EFF],
    )

    # Nonlinear MPCC cost: lag error (heavy) + contouring error (light, enables racing-line apex clipping)
    mpcc_err_cost = cuda_mpc.NonlinearCost(
        rows=2,
        r_body=TRACK_CUDA + """
        r[0] = e_l;
        r[1] = e_c;
        """,
        jacobian_body=TRACK_CUDA + """
        J[0 * NX_BAR + 0] = tx; J[0 * NX_BAR + 1] = ty; J[0 * NX_BAR + 6] = darc * (kap * e_c - 1.0f);
        J[1 * NX_BAR + 0] = nx; J[1 * NX_BAR + 1] = ny; J[1 * NX_BAR + 6] = -darc * kap * e_l;
        """,
        weights=[30.0, 0.4],
    )
    # Physical arc-length progress reward: L = -gamma * (ds_arc/ds) * v_s
    progress_cost = cuda_mpc.ScalarNonlinearCost(
        eval_body=TRACK_CUDA + """
        cost = -p[0] * darc * u[2];
        """,
        grad_body=TRACK_CUDA + """
        const float dspd_ds = (cdx * cddx + cdy * cddy) * ispd * invR;
        g[6] = -p[0] * (dspd_ds * invR) * u[2];
        g[NX + 2] = -p[0] * darc;
        """,
        reg=0.0,
        params=[2.2],
    )

    solver = cuda_mpc.compile_solver(
        model, N=N, constraints=[box, track_bounds], costs=[mpcc_err_cost, progress_cost], verbose=True
    )
    solver.set_options(**{**dict(
        sqp_iterations=3, admm_iterations=500, dt=dt,
        exit_tol=5e-3, rel_tol=5e-3, sqp_tol=sqp_tol,
        rho_x=[300.0, 300.0, 100.0, 30.0, 30.0, 30.0, 30.0],
        rho_u=[1e4, 4e4, 100.0],
    ), **options})
    # Light damping on slip/yaw-rate and smooth controls; zero position/progress quadratic cost
    solver.set_cost(
        Q=[0.0, 0.0, 0.0, 0.0, 0.3, 0.3, 0.0],
        R=[0.2, 1.0, 0.05],
        Wdu=[10.0, 60.0, 0.2],
        Q_aux=[edge_price] if soft else None,
    )
    solver.set_reference([0.0] * 7, [0.0] * 3)
    return solver


def start_on_track(solver, dt):
    """State and input at s = 0, moving at 10 m/s along the track. The solver starts from the centerline at this speed."""
    N = solver.N
    s0 = 0.0
    cx0, cy0, tx0, ty0, _, _, spd0, _ = track_eval_np(s0)
    psi0 = float(np.arctan2(ty0, tx0))
    v0_init = 10.0
    x = np.array([cx0, cy0, psi0, v0_init, 0.0, 0.0, s0], dtype=np.float64)
    u = np.array([0.0, 0.0, v0_init / (spd0 / R_SCALE)], dtype=np.float64)

    # Initial warm-start guess along the centerline at constant speed
    init = np.zeros((N + 1, solver.nx_bar), dtype=np.float32)
    sk, psi_prev = s0, psi0
    for k in range(N + 1):
        cx, cy, tx, ty, _, _, spd, _ = track_eval_np(sk)
        psi_k = float(np.unwrap([psi_prev, np.arctan2(ty, tx)])[1])
        vs_k = v0_init / (spd / R_SCALE)
        init[k, 0], init[k, 1], init[k, 2] = cx, cy, psi_k
        init[k, 3], init[k, 6], init[k, 9] = v0_init, sk, vs_k
        psi_prev = psi_k
        sk += vs_k * dt
    solver.set_initial_trajectory(init)
    return x, u


def run_mpcc_racing(steps: int = 380, N: int = 150, dt: float = 0.05, checks: bool = True, sqp_tol: float = 5e-3):
    solver = build_solver(build_model(), N, dt, sqp_tol)
    x, u = start_on_track(solver, dt)

    times = np.arange(steps) * dt
    states = np.zeros((steps, 7))
    controls = np.zeros((steps, 3))
    freqs = np.zeros(steps)
    statuses = []
    horizons = np.zeros((steps, N + 1, 3), dtype=np.float32)
    offsets = np.zeros(steps)
    arc_prog = np.zeros(steps)
    arc_total = 0.0

    for k in range(steps):
        # Keep progress state locked to exact closest centerline projection (standard MPCC feedback)
        x[6] = project_progress(x[0], x[1], x[6])
        cx, cy, tx, ty, nx, ny, spd, _ = track_eval_np(x[6])
        offsets[k] = nx * (x[0] - cx) + ny * (x[1] - cy)
        if k > 0:
            arc_total += (spd / R_SCALE) * (x[6] - states[k - 1, 6])
        arc_prog[k] = arc_total

        states[k] = x
        u_opt, st = solver.solve(x, u)
        u = u_opt.astype(np.float64)
        controls[k], freqs[k] = u, st["freq_hz"]
        statuses.append(st["status"])
        horizons[k] = solver.predicted_trajectory()[:, :3]
        x = rk4(x, u, dt)

    med_hz = median_solve_hz(freq_hz=freqs)
    p99_ms, max_ms = tail_solve_ms(freq_hz=freqs)
    speeds = np.hypot(states[:, 3], states[:, 4])
    slip_deg = np.degrees(np.arctan2(states[:, 4], np.maximum(np.abs(states[:, 3]), 0.5)))
    laps = arc_total / LAP_LENGTH
    max_ec = float(np.max(np.abs(offsets)))
    avg_spd = float(np.mean(speeds))
    max_spd = float(np.max(speeds))
    max_slip = float(np.max(np.abs(slip_deg)))
    print(f"[mpcc_racing] steps={steps} | solve_ms med={1000.0 / med_hz:.3f} p99={p99_ms:.3f} max={max_ms:.3f} "
          f"({med_hz:.1f} Hz) | {status_summary(statuses)} | laps={laps:.2f} ({arc_total:.1f} m) | "
          f"v avg/max={avg_spd:.1f}/{max_spd:.1f} m/s | max |e_c|={max_ec:.2f} m (lim {W_EFF:.2f} m) | "
          f"max |slip|={max_slip:.1f} deg")
    if checks:
        assert "non_finite" not in statuses, "solver hit non-finite values"
        assert laps >= 1.0, f"did not complete a full lap ({laps:.2f} laps)"
        assert max_ec <= TRACK_HALF_WIDTH - W_CAR / 2 + 0.15, f"left the track (max |e_c| = {max_ec:.2f} m)"
        assert avg_spd >= 10.0, f"too slow (avg speed = {avg_spd:.1f} m/s)"
    return times, states, controls, horizons, freqs, offsets, arc_prog


# ---------------- animation ----------------
def render_gif(gif_path, times, states, controls, horizons, freqs, offsets, arc_prog, show=False):
    """write the animation to gif_path, or with show=True play it in a window (nothing saved)."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    import matplotlib.patches as patches
    from matplotlib.collections import LineCollection
    from gif_utils import save_clean_gif

    N = horizons.shape[1] - 1
    X, Y, PSI, VX, VY = states[:, :5].T
    kappa, steer = controls[:, 0], controls[:, 1]
    speed = np.hypot(VX, VY)
    slip = np.degrees(np.arctan2(VY, np.maximum(np.abs(VX), 0.5)))
    med_hz = median_solve_hz(freq_hz=freqs)

    s_grid = np.linspace(0.0, LAP_LENGTH, 600)
    cx, cy, _, _, nx, ny, _, _ = track_eval_np(s_grid)
    center, normal = np.column_stack([cx, cy]), np.column_stack([nx, ny])
    edges = [center + d * normal for d in (-TRACK_HALF_WIDTH, TRACK_HALF_WIDTH)]
    road = np.vstack([edges[0], edges[1][::-1]])
    finish = np.array([edges[0][0], edges[1][0]])
    _, _, tx, ty, _, _, _, _ = track_eval_np(states[:, 6])
    road_dir = np.unwrap(np.arctan2(ty, tx))

    plt.style.use("seaborn-v0_8-whitegrid")
    fig = plt.figure(figsize=(14, 9), dpi=100)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.0, 1.0], wspace=0.16, left=0.05, right=0.98, top=0.915, bottom=0.135)
    gs_plots = gs[1].subgridspec(5, 1, hspace=0.35)

    # Left: the car from above, the road at the car running up the screen
    ax = fig.add_subplot(gs[0])
    ax.set_aspect("equal")
    ax.set_facecolor("#ffffff")
    ax.grid(False)
    ax.set_title("CUDA MPC (Python): Autonomous Racing on a Hairpin Circuit", fontsize=14, fontweight="bold", pad=10)
    ax.set_xlim(-20.0, 20.0)
    ax.set_ylim(-14.0, 32.5)
    ax.set_xticks([])
    ax.set_ylabel("Distance [m]", fontsize=12)

    def on_screen(points, i):
        """Points of the circuit as seen at step i: car at the origin, direction of the road upward."""
        c, s = np.cos(np.pi / 2 - road_dir[i]), np.sin(np.pi / 2 - road_dir[i])
        return (np.atleast_2d(points) - [X[i], Y[i]]) @ np.array([[c, s], [-s, c]])

    dashed = dict(linestyle="--", linewidth=2.0)
    road_poly = ax.add_patch(patches.Polygon(road, closed=True, facecolor="#e9ecef", zorder=0))
    edge_lines = [ax.plot([], [], color="#293241", linewidth=2.5, zorder=1)[0] for _ in edges]
    center_line, = ax.plot([], [], color="white", linewidth=2.5, linestyle=(0, (6, 9)), zorder=1)
    finish_line = [ax.plot([], [], color=color, linewidth=5.0, linestyle=ls, zorder=1.5)[0]
                   for color, ls in (("white", "-"), ("#293241", (0, (1.2, 1.2))))]
    skid = LineCollection([], colors="#495057", linewidths=3.2, alpha=0.55, zorder=1.8, label="Skid Marks")
    ax.add_collection(skid)
    history, = ax.plot([], [], color="#1d3557", linewidth=2.0, zorder=2, label="History")
    plan, = ax.plot([], [], color="#2a9134", zorder=3, label="Predicted Plan", **dashed)
    body = ax.add_patch(patches.Polygon(np.zeros((4, 2)), closed=True, facecolor="#ee6c4d", edgecolor="black", lw=1.6, zorder=5))
    wheels = [ax.add_patch(patches.Polygon(np.zeros((4, 2)), closed=True, facecolor="black", zorder=5.1)) for _ in range(4)]
    heading = ax.add_patch(patches.FancyArrowPatch((0, 0), (0, 1), color="#28396c", arrowstyle="-|>", mutation_scale=16, lw=2, zorder=6))
    hud = ax.text(0.84, 0.012, "", transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom", ha="center", zorder=100,
                  bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#293241", alpha=0.95))
    wheel = 0.5 * np.array([[0.70, 0.30], [0.70, -0.30], [-0.70, -0.30], [-0.70, 0.30]])
    tracks = [wheel_track(X, Y, PSI, k) for k in (2, 3)]                       # of the rear wheels
    sliding = (np.abs(slip) > 5.0) | (kappa < -0.5)

    # Map of the whole circuit, in the corner
    mini = ax.inset_axes([0.012, 0.012, 0.42, 0.225], zorder=90)
    mini.set_aspect("equal")
    mini.set_facecolor("#ffffff")
    mini.grid(False)
    mini.set_xticks([]), mini.set_yticks([])
    for side in mini.spines.values():
        side.set_edgecolor("#293241")
    mini.set_xlim(cx.min() - 6.0, cx.max() + 6.0)
    mini.set_ylim(cy.min() - 6.0, cy.max() + 6.0)
    mini.add_patch(patches.Polygon(road, closed=True, facecolor="#dee2e6", zorder=0))
    for edge in edges:
        mini.plot(*edge.T, color="#293241", linewidth=1.2, zorder=1)
    mini.plot(*finish.T, color="#293241", linewidth=2.5, zorder=1.5)
    mini_history, = mini.plot([], [], color="#1d3557", linewidth=1.3, zorder=2)
    mini_plan, = mini.plot([], [], color="#2a9134", linestyle="--", linewidth=1.6, zorder=3)
    mini_car, = mini.plot([], [], "o", color="#ee6c4d", mec="black", ms=7, zorder=5)

    handles = [patches.Patch(facecolor="#ee6c4d", edgecolor="black", label="MPC Car")] + ax.get_legend_handles_labels()[0]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.27, 0.04), ncol=4, fontsize=9.5, frameon=True,
               facecolor="#ffffff", edgecolor="black", framealpha=1.0, columnspacing=1.2)

    # Right: 5 stacked telemetry plots
    rows = [
        ("v [m/s]", [(speed, "#ee6c4d", None)], None),
        ("offset [m]", [(offsets, "#1d3557", None)], (-W_EFF, W_EFF)),
        ("slip [deg]", [(slip, "#8E44AD", None)], None),
        ("inputs", [(kappa, "#ee6c4d", "rear grip"), (steer / STEER_MAX, "#2a9134", "steer / max")], (KAPPA_MIN, KAPPA_MAX)),
        ("Freq [Hz]", [(freqs, "#00a6b4", None)], None),
    ]
    traces = []
    for r, (label, series, limits) in enumerate(rows):
        a = fig.add_subplot(gs_plots[r])
        a.set_ylabel(label, fontsize=11)
        a.set_xlim(0, times[-1])
        a.grid(True, linestyle="-", linewidth=1.0, alpha=0.3, color="#adb5bd")
        style = "steps-post" if r == 3 else "default"                          # inputs hold for a step
        for data, color, name in series:
            a.plot(times, data, drawstyle=style, lw=1.4, color=color, alpha=0.2)
            line, = a.plot([], [], drawstyle=style, lw=2.2, color=color, label=name)
            dot, = a.plot([], [], "o", color=color, ms=5)
            traces.append((line, dot, data))
        if limits is not None:
            low, high = limits
            a.axhline(low, color="red", linestyle="--", alpha=0.5)
            a.axhline(high, color="red", linestyle="--", alpha=0.5, label="Limit")
            a.set_ylim(low - 0.16 * (high - low), high + 0.16 * (high - low))
            a.legend(loc="lower right", fontsize=9, ncol=3, frameon=True)
        if r == 0:
            a.set_title(f"States, Controls & Solver Frequency (N = {N})", fontsize=13, fontweight="bold")
        if r < 4:
            a.tick_params(labelbottom=False)
    a.set_xlabel("Time [s]", fontsize=11)

    def draw_frame(i):
        road_poly.set_xy(on_screen(road, i))
        for line, edge in zip(edge_lines, edges):
            line.set_data(*on_screen(edge, i).T)
        center_line.set_data(*on_screen(center, i).T)
        for line in finish_line:
            line.set_data(*on_screen(finish, i).T)
        skid.set_segments([on_screen(t[j:j + 2], i) for t in tracks for j in range(i) if sliding[j] and sliding[j + 1]])
        history.set_data(*on_screen(np.column_stack([X[:i + 1], Y[:i + 1]]), i).T)
        plan.set_data(*on_screen(horizons[i, :, :2], i).T)
        body.set_xy(on_screen(vehicle_corners(X[i], Y[i], PSI[i]), i))
        for k, patch in enumerate(wheels):
            ang = PSI[i] + (steer[i] if k < 2 else 0.0)
            c, s = np.cos(ang), np.sin(ang)
            patch.set_xy(on_screen(wheel @ np.array([[c, s], [-s, c]]) + wheel_track(X[i], Y[i], PSI[i], k), i))
        nose = [X[i] + 2.0 * np.cos(PSI[i]), Y[i] + 2.0 * np.sin(PSI[i])]
        heading.set_positions(*on_screen([[X[i], Y[i]], nose], i))
        mini_history.set_data(X[:i + 1], Y[:i + 1])
        mini_plan.set_data(horizons[i, :, 0], horizons[i, :, 1])
        mini_car.set_data([X[i]], [Y[i]])
        hud.set_text(f"Time: {times[i]:.1f} s\nSolver: {med_hz:.0f} Hz (med)\nLap: {arc_prog[i] / LAP_LENGTH:.2f}\n"
                     f"Speed: {speed[i]:.1f} m/s\nSlip: {slip[i]:+.1f} deg")
        for line, dot, data in traces:
            line.set_data(times[:i + 1], data[:i + 1])
            dot.set_data([times[i]], [data[i]])

    fps, frame_ids = 10, list(range(0, len(times), 2))                         # real time
    if show:
        from matplotlib.animation import FuncAnimation
        anim = FuncAnimation(fig, draw_frame, frames=frame_ids, interval=1000.0 / fps, repeat=True)  # noqa: F841
        plt.show()
        return
    os.makedirs(os.path.dirname(os.path.abspath(gif_path)), exist_ok=True)
    save_clean_gif(fig, draw_frame, frame_ids, gif_path, fps=fps)
    plt.close(fig)
    print(f"Saved MPCC racing animation to {gif_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--gif", default=None, help="write an animation to this path")
    ap.add_argument("--show", action="store_true", help="play the animation in a window instead of saving it")
    ap.add_argument("--no-checks", action="store_true", help="testing: run without failure checks or assertions")
    ap.add_argument("--sqp-tol", type=float, default=5e-3, help="outer SQP early-exit tolerance on max relative trajectory step (0: off)")
    args = ap.parse_args()
    out = run_mpcc_racing(checks=not args.no_checks, sqp_tol=args.sqp_tol)
    if args.gif or args.show:
        render_gif(args.gif, *out, show=args.show)


if __name__ == "__main__":
    main()
