#!/usr/bin/env python3
# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/Robora-Lab/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
# B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
# arXiv:2608.03051, 2026.

"""
Python example: Unitree G1 articulated humanoid walking (9-DOF, 7-link, 4 heel/toe contacts)
with contact-implicit MPC, with cuda_mpc.

Problem:     a full 7-link, 9-DOF sagittal-plane Unitree G1 humanoid (35 kg, 1.22 m tall, separate
             left and right hip/knee/ankle actuators with real single-leg torque limits 88 / 139 /
             50 N m and 4 separate contact points: left heel, left toe, right heel, right toe)
             starts standing upright flat-footed at rest in static double-support and accelerates
             into relaxed, alternating, heel-strike bipedal walking (vx target 0.92 m/s) across
             ~6.0 m of flat ground.
             No reference trajectory, no footstep planner, no gait clock, no phase schedule, and
             no warm-start trajectory seed (initial_guess="hold_state"): alternating ~0.4 m steps,
             ~7 cm swing clearance, heel-strike and toe-off all emerge from a single constant
             velocity and posture target, 4-point Coulomb complementarity, smooth velocity-dependent
             ankle clearance, time-invariant virtual-leg anti-symmetry, and a constant cost on heel
             height (without it the solver tends to walk on tiptoe).
Model:       exact 7-link, 9-DOF floating-base multi-body Euler-Lagrange dynamics matching the
             Unitree G1 physical parameters of unitree_g1_flip_py.py split across two separate legs
             (9x9 mass matrix solved via Cholesky inside CUDA RK4).
             state [xh, zh, th0, q1L, q2L, q3L, q1R, q2R, q3R,
                    dxh, dzh, w0, dq1L, dq2L, dq3L, dq1R, dq2R, dq3R]:
               pelvis (xh, zh), torso pitch th0, left/right hip, knee and ankle angles & velocities.
             input [tau_hL, tau_kL, tau_aL, tau_hR, tau_kR, tau_aR,
                    fn_Lh, ft_Lh, fn_Lt, ft_Lt, fn_Rh, ft_Rh, fn_Rt, ft_Rt |
                    s_Lh..s_Rt, vp/vm_Lh..Rt, cp/cm_Lh..Rt, vn_Lh..vn_Rt]:
               tau_*:       6 joint torques scaled by 100 N m,
               fn_*, ft_*:  4 heel/toe ground reaction forces scaled by body weight (343.35 N),
               s_*:         4 contact heights >= 0; vp/vm: sliding speed splits;
               cp/cm:       Coulomb friction cone margins; vn_*: normal velocities.
Cost:        left-right symmetric, time-invariant stage & terminal cost tracking a single constant
             relaxed walking velocity (vx = 0.92 m/s, slight forward lean, hip height
             zh = 0.596 m), heel and toe height, contact-force regularization, and smooth torque cost.
Constraints: Box:                 pelvis height, pitch, joint angle, velocity and torque limits
             NonlinearEquality:   4 contact heights, tangential & normal velocities (12 rows, analytic J)
             AffineEquality:      Coulomb friction cones at all 4 heel/toe contacts (8 rows)
             Complementarity:     4 height-force (s perp fn) + 8 stick-slide (vp/vm perp cp/cm)
             VanishingQuadratic:  4 inelastic impact constraints (fn > 0 => |vn| <= 0.05 m/s)
             NonlinearInequality: 2 smooth velocity-dependent ankle swing-clearance bounds (analytic J)
             LinearInequality:    2 time-invariant virtual-leg anti-symmetry bounds (|alpha_L + alpha_R| <= 0.24)
Plant:       an independent 9-DOF rigid-body simulator using velocity-level Moreau time-stepping
             with regularized 8x8 Delassus block-PGS Coulomb contact (40 substeps per control step),
             driven solely by the 6 real Unitree G1 joint torques.

MPC:         one unified contact MPC with one constant reference and identical bounds, weights and
             solver options on every step (including k = 0, initial_guess="hold_state"): N = 60,
             dt = 20 ms (1.20 s horizon), up to 5 SQP x 150 ADMM per solve with full warm start
             and outer SQP early exit at sqp_tol = 1e-2.

Usage:
  python3 python/examples/unitree_g1_walk_py.py
  python3 python/examples/unitree_g1_walk_py.py --show
  python3 python/examples/unitree_g1_walk_py.py --gif media/unitree_g1_walk_py.gif
  python3 python/examples/unitree_g1_walk_py.py --no-checks --show
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "examples", "common"))
import cuda_mpc
from timing_utils import median_solve_hz, status_summary, tail_solve_ms

# ---------------- Exact Unitree G1 7-Link Planar Parameters (matching unitree_g1_flip_py.py) ----------------
G = 9.81
M0, I0, C0 = 21.0, 0.52, 0.22                       # torso + head + arms (kg, kg m^2, CoM above hip)
M1, I1, L1, C1 = 3.5, 0.026, 0.30, 0.14             # each thigh (2x = 7.0 kg, 0.052 kg m^2)
M2, I2, L2, C2 = 2.5, 0.019, 0.30, 0.14             # each shin  (2x = 5.0 kg, 0.038 kg m^2)
M3, I3, HF, CF, CD = 1.0, 0.004, 0.05, 0.02, 0.03   # each foot  (2x = 2.0 kg, 0.008 kg m^2)
I_ARM = (0.02, 0.02, 0.0125)                        # per-leg geared motor armature (2x = 0.04, 0.04, 0.025)
B_DAMP = (0.15, 0.15, 0.10)                         # per-leg joint viscous damping (2x = 0.30, 0.30, 0.20)
L_HEEL, L_TOE = 0.06, 0.09                          # heel & ball-of-foot levers from ankle (m)
M_TOT = M0 + 2.0 * (M1 + M2 + M3)                   # 35.0 kg
MU = 1.0                                            # rubber sole friction coefficient

# Real Unitree G1 single-leg torque limits (N m) and anatomical kinematic bounds (rad)
TAU_LIM = np.array([88.0, 139.0, 50.0, 88.0, 139.0, 50.0], dtype=np.float64)
Q_MIN = np.array([-0.70, -2.20, -0.90, -0.70, -2.20, -0.90], dtype=np.float64)
Q_MAX = np.array([ 1.60, -0.05,  0.90,  1.60, -0.05,  0.90], dtype=np.float64)
Q_MIN_WALK = np.array([-0.65, -1.80, -0.85, -0.65, -1.80, -0.85], dtype=np.float64)
Q_MAX_WALK = np.array([ 1.05, -0.05,  0.85,  1.05, -0.05,  0.85], dtype=np.float64)
TAU_SCALE = 100.0                                   # 1 control unit = 100 N m
F_SCALE = M_TOT * G                                 # 1 force unit = 1 bodyweight (343.35 N)
FN_MAX_BW = 4.0                                     # max normal force per contact point (in BW)

V_CMD = 0.92                                        # relaxed walking speed target (m/s), Froude number ~0.13
Z_NOM = 0.596                                       # pelvis height target (m, leg length 0.65 m)
TH_LEAN = -0.042                                    # slight forward torso lean reference (-2.4 deg)
H_CLR = 0.07                                        # smooth swing ankle clearance ceiling at peak swing speed (m)
V0_CLR = 0.6                                        # quartic ankle speed threshold (m/s): moving feet lift, not drag
EPS_VLEG = 0.3                                      # virtual-leg anti-symmetry band |alpha_L + alpha_R| (rad)
RHO_SCALE = 0.47                                    # global factor on the ADMM metric weights below

NX, NU, NU_CTRL = 18, 38, 14

# ---------------- CUDA device model: exact 9-DOF Euler-Lagrange dynamics + 9x9 Cholesky ----------------
DYNAMICS = f"""
    const float G = {G}f;
    const float M0 = {M0}f, I0 = {I0}f, C0 = {C0}f;
    const float M1 = {M1}f, I1 = {I1}f, L1 = {L1}f, C1 = {C1}f;
    const float M2 = {M2}f, I2 = {I2}f, L2 = {L2}f, C2 = {C2}f;
    const float M3 = {M3}f, I3 = {I3}f, HF = {HF}f, CF = {CF}f, CD = {CD}f;
    const float L_HEEL = {L_HEEL}f, L_TOE = {L_TOE}f;
    const float TAU_S = {TAU_SCALE}f, F_S = {F_SCALE}f;

    const float th0 = x[2], w0 = x[11];
    const float s0 = sinf(th0), c0 = cosf(th0);

    float M[9][9];
    float rhs[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) {{
        rhs[i] = 0.f;
        #pragma unroll
        for (int j = 0; j <= i; ++j) M[i][j] = 0.f;
    }}

    // Torso contribution
    {{
        const float jx[3] = {{1.f, 0.f, -C0*c0}};
        const float jz[3] = {{0.f, 1.f, -C0*s0}};
        const float ax = C0*s0*w0*w0, az = -C0*c0*w0*w0 + G;
        #pragma unroll
        for (int i = 0; i < 3; ++i) {{
            rhs[i] -= M0 * (jx[i]*ax + jz[i]*az);
            #pragma unroll
            for (int j = 0; j <= i; ++j) M[i][j] += M0 * (jx[i]*jx[j] + jz[i]*jz[j]);
        }}
        M[2][2] += I0;
    }}

    // Left (leg=0, q indices 3,4,5) and Right (leg=1, q indices 6,7,8) legs
    #pragma unroll
    for (int leg = 0; leg < 2; ++leg) {{
        const int iq1 = 3 + 3*leg, iq2 = 4 + 3*leg, iq3 = 5 + 3*leg;
        const float th1 = th0 + x[iq1], th2 = th1 + x[iq2], th3 = th2 + x[iq3];
        const float w1  = w0 + x[9 + iq1], w2 = w1 + x[9 + iq2], w3 = w2 + x[9 + iq3];
        const float s1 = sinf(th1), c1 = cosf(th1);
        const float s2 = sinf(th2), c2 = cosf(th2);
        const float s3 = sinf(th3), c3 = cosf(th3);
        const float l1c1 = L1*c1, l1s1 = L1*s1, l2c2 = L2*c2, l2s2 = L2*s2;

        const int idx[6] = {{0, 1, 2, iq1, iq2, iq3}};

        const float j1x[6] = {{1.f, 0.f, C1*c1, C1*c1, 0.f, 0.f}};
        const float j1z[6] = {{0.f, 1.f, C1*s1, C1*s1, 0.f, 0.f}};
        const float a1x = -C1*s1*w1*w1, a1z = C1*c1*w1*w1 + G;

        const float j2x[6] = {{1.f, 0.f, l1c1 + C2*c2, l1c1 + C2*c2, C2*c2, 0.f}};
        const float j2z[6] = {{0.f, 1.f, l1s1 + C2*s2, l1s1 + C2*s2, C2*s2, 0.f}};
        const float a2x = -l1s1*w1*w1 - C2*s2*w2*w2;
        const float a2z =  l1c1*w1*w1 + C2*c2*w2*w2 + G;

        const float d3x = -CF*s3 + CD*c3, d3z = CF*c3 + CD*s3;
        const float j3x[6] = {{1.f, 0.f, l1c1 + l2c2 + d3x, l1c1 + l2c2 + d3x, l2c2 + d3x, d3x}};
        const float j3z[6] = {{0.f, 1.f, l1s1 + l2s2 + d3z, l1s1 + l2s2 + d3z, l2s2 + d3z, d3z}};
        const float a3x = -l1s1*w1*w1 - l2s2*w2*w2 + (-CF*c3 - CD*s3)*w3*w3;
        const float a3z =  l1c1*w1*w1 + l2c2*w2*w2 + (-CF*s3 + CD*c3)*w3*w3 + G;

        const float fnh = F_S * u[6 + 4*leg], fth = F_S * u[7 + 4*leg];
        const float fnt = F_S * u[8 + 4*leg], ftt = F_S * u[9 + 4*leg];
        const float dhx =  L_HEEL*s3 + HF*c3, dhz = -L_HEEL*c3 + HF*s3;
        const float dtx = -L_TOE*s3  + HF*c3, dtz =  L_TOE*c3  + HF*s3;
        const float jhx[6] = {{1.f, 0.f, l1c1 + l2c2 + dhx, l1c1 + l2c2 + dhx, l2c2 + dhx, dhx}};
        const float jhz[6] = {{0.f, 1.f, l1s1 + l2s2 + dhz, l1s1 + l2s2 + dhz, l2s2 + dhz, dhz}};
        const float jtx[6] = {{1.f, 0.f, l1c1 + l2c2 + dtx, l1c1 + l2c2 + dtx, l2c2 + dtx, dtx}};
        const float jtz[6] = {{0.f, 1.f, l1s1 + l2s2 + dtz, l1s1 + l2s2 + dtz, l2s2 + dtz, dtz}};

        #pragma unroll
        for (int a = 0; a < 6; ++a) {{
            const int ia = idx[a];
            rhs[ia] += -(M1*(j1x[a]*a1x + j1z[a]*a1z) +
                         M2*(j2x[a]*a2x + j2z[a]*a2z) +
                         M3*(j3x[a]*a3x + j3z[a]*a3z))
                       + jhx[a]*fth + jhz[a]*fnh + jtx[a]*ftt + jtz[a]*fnt;
            #pragma unroll
            for (int b = 0; b <= a; ++b) {{
                const int ib = idx[b];
                float v = M1*(j1x[a]*j1x[b] + j1z[a]*j1z[b]) +
                          M2*(j2x[a]*j2x[b] + j2z[a]*j2z[b]) +
                          M3*(j3x[a]*j3x[b] + j3z[a]*j3z[b]);
                if (a >= 2 && b >= 2) {{
                    if (a <= 3 && b <= 3) v += I1;
                    if (a <= 4 && b <= 4) v += I2;
                    v += I3;
                }}
                M[ia][ib] += v;
            }}
        }}
        M[iq1][iq1] += {I_ARM[0]}f; M[iq2][iq2] += {I_ARM[1]}f; M[iq3][iq3] += {I_ARM[2]}f;
        rhs[iq1] += TAU_S * u[3*leg + 0] - {B_DAMP[0]}f * x[9 + iq1];
        rhs[iq2] += TAU_S * u[3*leg + 1] - {B_DAMP[1]}f * x[9 + iq2];
        rhs[iq3] += TAU_S * u[3*leg + 2] - {B_DAMP[2]}f * x[9 + iq3];
    }}

    float L[9][9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) {{
        for (int j = 0; j < i; ++j) {{
            float s = M[i][j];
            for (int k = 0; k < j; ++k) s -= L[i][k] * L[j][k];
            L[i][j] = s / L[j][j];
        }}
        float d = M[i][i];
        for (int k = 0; k < i; ++k) d -= L[i][k] * L[i][k];
        L[i][i] = sqrtf(fmaxf(d, 1e-8f));
    }}
    float y[9], qdd[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) {{
        float s = rhs[i];
        for (int k = 0; k < i; ++k) s -= L[i][k] * y[k];
        y[i] = s / L[i][i];
    }}
    #pragma unroll
    for (int i = 8; i >= 0; --i) {{
        float s = y[i];
        for (int k = i + 1; k < 9; ++k) s -= L[k][i] * qdd[k];
        qdd[i] = s / L[i][i];
    }}
    #pragma unroll
    for (int i = 0; i < 9; ++i) {{
        dx[i]     = x[9 + i];
        dx[9 + i] = qdd[i];
    }}
"""

CONTACT = f"""
    const float L1 = {L1}f, L2 = {L2}f, HF = {HF}f;
    const float L_HEEL = {L_HEEL}f, L_TOE = {L_TOE}f;
    const float th0 = x[2], w0 = x[11];
    const float px_arr[2] = {{-L_HEEL, L_TOE}};

    #pragma unroll
    for (int leg = 0; leg < 2; ++leg) {{
        const int iq1 = 3 + 3*leg, iq2 = 4 + 3*leg, iq3 = 5 + 3*leg;
        const float th1 = th0 + x[iq1], th2 = th1 + x[iq2], th3 = th2 + x[iq3];
        const float w1  = w0 + x[9 + iq1], w2 = w1 + x[9 + iq2], w3 = w2 + x[9 + iq3];
        const float s1 = sinf(th1), c1 = cosf(th1);
        const float s2 = sinf(th2), c2 = cosf(th2);
        const float s3 = sinf(th3), c3 = cosf(th3);
        const float z_ank = x[1] - L1*c1 - L2*c2;

        #pragma unroll
        for (int j = 0; j < 2; ++j) {{
            const int c = 2*leg + j;  // 0:Lh, 1:Lt, 2:Rh, 3:Rt
            const float px = px_arr[j];
            const float z_c  = z_ank + px*s3 - HF*c3;
            const float dx3  = -px*s3 + HF*c3;
            const float dz3  =  px*c3 + HF*s3;
            const float vx_c = x[9]  + L1*c1*w1 + L2*c2*w2 + dx3*w3;
            const float vz_c = x[10] + L1*s1*w1 + L2*s2*w2 + dz3*w3;

            g[c]     = u[14 + c] - z_c;
            g[4 + c] = u[18 + 2*c] - u[19 + 2*c] - vx_c;
            g[8 + c] = u[34 + c] - vz_c;
        }}
    }}
"""

CONTACT_JACOBIAN = f"""
    const float L1 = {L1}f, L2 = {L2}f, HF = {HF}f;
    const float L_HEEL = {L_HEEL}f, L_TOE = {L_TOE}f;
    const float th0 = x[2], w0 = x[11];
    const float px_arr[2] = {{-L_HEEL, L_TOE}};

    #pragma unroll
    for (int leg = 0; leg < 2; ++leg) {{
        const int iq1 = 3 + 3*leg, iq2 = 4 + 3*leg, iq3 = 5 + 3*leg;
        const int iw1 = 9 + iq1, iw2 = 9 + iq2, iw3 = 9 + iq3;
        const float th1 = th0 + x[iq1], th2 = th1 + x[iq2], th3 = th2 + x[iq3];
        const float w1  = w0 + x[iw1], w2 = w1 + x[iw2], w3 = w2 + x[iw3];
        const float s1 = sinf(th1), c1 = cosf(th1);
        const float s2 = sinf(th2), c2 = cosf(th2);
        const float s3 = sinf(th3), c3 = cosf(th3);

        #pragma unroll
        for (int j = 0; j < 2; ++j) {{
            const int c = 2*leg + j;
            const float px   = px_arr[j];
            const float dx3  = -px*s3 + HF*c3;
            const float dz3  =  px*c3 + HF*s3;
            const float d2x3 = (-px*c3 - HF*s3) * w3;
            const float d2z3 = (-px*s3 + HF*c3) * w3;

            float* Jz = J + c * NX_BAR;
            Jz[1]   = -1.f;
            Jz[2]   = -(L1*s1 + L2*s2 + dz3);
            Jz[iq1] = -(L1*s1 + L2*s2 + dz3);
            Jz[iq2] = -(L2*s2 + dz3);
            Jz[iq3] = -dz3;
            Jz[NX + 14 + c] = 1.f;

            float* Jvx = J + (4 + c) * NX_BAR;
            const float t1 = -L1*s1*w1, t2 = -L2*s2*w2;
            Jvx[2]   = -(t1 + t2 + d2x3);
            Jvx[iq1] = -(t1 + t2 + d2x3);
            Jvx[iq2] = -(t2 + d2x3);
            Jvx[iq3] = -d2x3;
            Jvx[9]   = -1.f;
            Jvx[11]  = -(L1*c1 + L2*c2 + dx3);
            Jvx[iw1] = -(L1*c1 + L2*c2 + dx3);
            Jvx[iw2] = -(L2*c2 + dx3);
            Jvx[iw3] = -dx3;
            Jvx[NX + 18 + 2*c] =  1.f;
            Jvx[NX + 19 + 2*c] = -1.f;

            float* Jvz = J + (8 + c) * NX_BAR;
            const float u1 = L1*c1*w1, u2 = L2*c2*w2;
            Jvz[2]   = -(u1 + u2 + d2z3);
            Jvz[iq1] = -(u1 + u2 + d2z3);
            Jvz[iq2] = -(u2 + d2z3);
            Jvz[iq3] = -d2z3;
            Jvz[10]  = -1.f;
            Jvz[11]  = -(L1*s1 + L2*s2 + dz3);
            Jvz[iw1] = -(L1*s1 + L2*s2 + dz3);
            Jvz[iw2] = -(L2*s2 + dz3);
            Jvz[iw3] = -dz3;
            Jvz[NX + 34 + c] = 1.f;
        }}
    }}
"""

# Time-invariant, left-right symmetric smooth quartic ankle swing-clearance bound:
#   z_ank - HF >= H_CLR * vx_ank^4 / (vx_ank^4 + V0_CLR^4)
# Leaves heel-strike and toe-off foot rolling completely unconstrained (zero q3/w3 coupling)
# while ensuring a briskly swinging foot clears the floor cleanly rather than scuffing.
ANKLE_CLEARANCE = f"""
    const float L1 = {L1}f, L2 = {L2}f, HF = {HF}f;
    const float H_CLR = {H_CLR}f, V04 = {V0_CLR**4}f;
    const float th0 = x[2], w0 = x[11];

    #pragma unroll
    for (int leg = 0; leg < 2; ++leg) {{
        const int iq1 = 3 + 3*leg, iq2 = 4 + 3*leg;
        const float th1 = th0 + x[iq1], th2 = th1 + x[iq2];
        const float w1  = w0 + x[9 + iq1], w2 = w1 + x[9 + iq2];
        const float c1 = cosf(th1), c2 = cosf(th2);
        const float z_clr = (x[1] - L1*c1 - L2*c2) - HF;
        const float vx = x[9] + L1*c1*w1 + L2*c2*w2;
        const float v2 = vx * vx;
        const float v4 = v2 * v2;
        g[leg] = H_CLR * (v4 / (v4 + V04)) - z_clr;
    }}
"""

ANKLE_CLEARANCE_JACOBIAN = f"""
    const float L1 = {L1}f, L2 = {L2}f;
    const float H_CLR = {H_CLR}f, V04 = {V0_CLR**4}f;
    const float th0 = x[2], w0 = x[11];

    #pragma unroll
    for (int leg = 0; leg < 2; ++leg) {{
        const int iq1 = 3 + 3*leg, iq2 = 4 + 3*leg;
        const int iw1 = 9 + iq1, iw2 = 9 + iq2;
        const float th1 = th0 + x[iq1], th2 = th1 + x[iq2];
        const float w1  = w0 + x[iw1], w2 = w1 + x[iw2];
        const float s1 = sinf(th1), c1 = cosf(th1);
        const float s2 = sinf(th2), c2 = cosf(th2);
        const float vx = x[9] + L1*c1*w1 + L2*c2*w2;
        const float v2 = vx * vx;
        const float d  = v2 * v2 + V04;
        const float df = 4.f * H_CLR * V04 * (v2 * vx) / (d * d);

        float* Jr = J + leg * NX_BAR;
        const float t1 = -L1*s1*w1, t2 = -L2*s2*w2;
        Jr[1]   = -1.f;
        Jr[2]   = -(L1*s1 + L2*s2) + df * (t1 + t2);
        Jr[iq1] = -(L1*s1 + L2*s2) + df * (t1 + t2);
        Jr[iq2] = -(L2*s2)         + df * t2;
        Jr[9]   = df;
        Jr[11]  = df * (L1*c1 + L2*c2);
        Jr[iw1] = df * (L1*c1 + L2*c2);
        Jr[iw2] = df * (L2*c2);
    }}
"""


# ---------------- NumPy twins and independent 9-DOF Moreau contact plant ----------------
def kinematics(q):
    xh, zh, th0 = q[0], q[1], q[2]
    p_hip  = np.array([xh, zh])
    p_c0   = p_hip + np.array([-C0*np.sin(th0), C0*np.cos(th0)])
    p_hcen = p_hip + np.array([-0.52*np.sin(th0), 0.52*np.cos(th0)])
    p_head = p_hip + np.array([-0.58*np.sin(th0), 0.58*np.cos(th0)])
    out = dict(hip=p_hip, c0=p_c0, hcen=p_hcen, head=p_head, th0=th0)
    com_num = M0 * p_c0
    for leg, tag in ((0, "L"), (1, "R")):
        q1, q2, q3 = q[3 + 3*leg : 6 + 3*leg]
        th1 = th0 + q1; th2 = th1 + q2; th3 = th2 + q3
        s1, c1 = np.sin(th1), np.cos(th1)
        s2, c2 = np.sin(th2), np.cos(th2)
        s3, c3 = np.sin(th3), np.cos(th3)
        pk   = p_hip + np.array([L1*s1, -L1*c1])
        pa   = pk + np.array([L2*s2, -L2*c2])
        psol = pa + np.array([HF*s3, -HF*c3])
        ph   = psol + np.array([-L_HEEL*c3, -L_HEEL*s3])
        pt   = psol + np.array([ L_TOE*c3,   L_TOE*s3])
        pc1  = p_hip + np.array([C1*s1, -C1*c1])
        pc2  = pk + np.array([C2*s2, -C2*c2])
        pc3  = pa + np.array([CF*c3 + CD*s3, CF*s3 - CD*c3])
        com_num = com_num + M1*pc1 + M2*pc2 + M3*pc3
        out[f"k{tag}"] = pk
        out[f"a{tag}"] = pa
        out[f"h{tag}"] = ph
        out[f"t{tag}"] = pt
        out[f"th3{tag}"] = th3
    out["com"] = com_num / M_TOT
    return out


def dynamics_mats(q, qd):
    th0, w0 = q[2], qd[2]
    s0, c0 = np.sin(th0), np.cos(th0)
    M = np.zeros((9, 9), dtype=np.float64)
    Cg = np.zeros(9, dtype=np.float64)

    j0x = np.zeros(9); j0x[0] = 1.0; j0x[2] = -C0*c0
    j0z = np.zeros(9); j0z[1] = 1.0; j0z[2] = -C0*s0
    a0x, a0z = C0*s0*w0*w0, -C0*c0*w0*w0 + G
    jw0 = np.zeros(9); jw0[2] = 1.0
    M += M0*(np.outer(j0x, j0x) + np.outer(j0z, j0z)) + I0*np.outer(jw0, jw0)
    Cg += M0*(j0x*a0x + j0z*a0z)

    Js = []
    for leg in range(2):
        iq1, iq2, iq3 = 3 + 3*leg, 4 + 3*leg, 5 + 3*leg
        th1 = th0 + q[iq1]; th2 = th1 + q[iq2]; th3 = th2 + q[iq3]
        w1 = w0 + qd[iq1]; w2 = w1 + qd[iq2]; w3 = w2 + qd[iq3]
        s1, c1 = np.sin(th1), np.cos(th1)
        s2, c2 = np.sin(th2), np.cos(th2)
        s3, c3 = np.sin(th3), np.cos(th3)

        j1x = np.zeros(9); j1x[0] = 1.0; j1x[[2, iq1]] = C1*c1
        j1z = np.zeros(9); j1z[1] = 1.0; j1z[[2, iq1]] = C1*s1
        a1x, a1z = -C1*s1*w1*w1, C1*c1*w1*w1 + G

        j2x = np.zeros(9); j2x[0] = 1.0; j2x[[2, iq1]] = L1*c1 + C2*c2; j2x[iq2] = C2*c2
        j2z = np.zeros(9); j2z[1] = 1.0; j2z[[2, iq1]] = L1*s1 + C2*s2; j2z[iq2] = C2*s2
        a2x = -L1*s1*w1*w1 - C2*s2*w2*w2
        a2z =  L1*c1*w1*w1 + C2*c2*w2*w2 + G

        d3x, d3z = -CF*s3 + CD*c3, CF*c3 + CD*s3
        j3x = np.zeros(9); j3x[0] = 1.0; j3x[[2, iq1]] = L1*c1 + L2*c2 + d3x; j3x[iq2] = L2*c2 + d3x; j3x[iq3] = d3x
        j3z = np.zeros(9); j3z[1] = 1.0; j3z[[2, iq1]] = L1*s1 + L2*s2 + d3z; j3z[iq2] = L2*s2 + d3z; j3z[iq3] = d3z
        a3x = -L1*s1*w1*w1 - L2*s2*w2*w2 + (-CF*c3 - CD*s3)*w3*w3
        a3z =  L1*c1*w1*w1 + L2*c2*w2*w2 + (-CF*s3 + CD*c3)*w3*w3 + G

        jw1 = np.zeros(9); jw1[[2, iq1]] = 1.0
        jw2 = np.zeros(9); jw2[[2, iq1, iq2]] = 1.0
        jw3 = np.zeros(9); jw3[[2, iq1, iq2, iq3]] = 1.0

        M += (M1*(np.outer(j1x, j1x) + np.outer(j1z, j1z)) + I1*np.outer(jw1, jw1) +
              M2*(np.outer(j2x, j2x) + np.outer(j2z, j2z)) + I2*np.outer(jw2, jw2) +
              M3*(np.outer(j3x, j3x) + np.outer(j3z, j3z)) + I3*np.outer(jw3, jw3))
        M[iq1, iq1] += I_ARM[0]; M[iq2, iq2] += I_ARM[1]; M[iq3, iq3] += I_ARM[2]

        Cg += (M1*(j1x*a1x + j1z*a1z) + M2*(j2x*a2x + j2z*a2z) + M3*(j3x*a3x + j3z*a3z))
        Cg[iq1] += B_DAMP[0]*qd[iq1]; Cg[iq2] += B_DAMP[1]*qd[iq2]; Cg[iq3] += B_DAMP[2]*qd[iq3]

        for px in (-L_HEEL, L_TOE):
            dx3, dz3 = -px*s3 + HF*c3, px*c3 + HF*s3
            J = np.zeros((2, 9))
            J[0, 0] = 1.0; J[0, [2, iq1]] = L1*c1 + L2*c2 + dx3; J[0, iq2] = L2*c2 + dx3; J[0, iq3] = dx3
            J[1, 1] = 1.0; J[1, [2, iq1]] = L1*s1 + L2*s2 + dz3; J[1, iq2] = L2*s2 + dz3; J[1, iq3] = dz3
            Js.append(J)

    return M, Cg, Js  # [JLh, JLt, JRh, JRt]


def ik_leg_flat(dx_ank, zh):
    """2-link IK from hip (0, zh) to ankle (dx_ank, HF) with flat foot (th3 = 0)."""
    dz = HF - zh
    r2 = dx_ank*dx_ank + dz*dz
    c2 = np.clip((r2 - L1*L1 - L2*L2) / (2.0 * L1 * L2), -1.0, 1.0)
    q2 = -np.arccos(c2)
    alpha = np.arctan2(dx_ank, -dz)
    beta = np.arctan2(L2*np.sin(-q2), L1 + L2*np.cos(q2))
    q1 = alpha + beta
    q3 = -(q1 + q2)
    return float(q1), float(q2), float(q3)


def compute_standing(zh=Z_NOM, half_span=0.08):
    """Exact static flat-foot upright standing equilibrium (both heels & toes on z=0)."""
    q1L, q2L, q3L = ik_leg_flat(-half_span, zh)
    q1R, q2R, q3R = ik_leg_flat(+half_span, zh)
    q = np.array([0.0, zh, 0.0, q1L, q2L, q3L, q1R, q2R, q3R], dtype=np.float64)
    _, Cg, Js = dynamics_mats(q, np.zeros(9))
    A = np.array([[1.0, 1.0, 1.0, 1.0], [Js[0][1, 2], Js[1][1, 2], Js[2][1, 2], Js[3][1, 2]]])
    b = np.array([Cg[1], Cg[2]])
    f0 = np.full(4, 0.25 * Cg[1])
    fn = f0 + A.T @ np.linalg.solve(A @ A.T, b - A @ f0)
    tau = Cg[3:9] - sum(Js[c][1, 3:9] * fn[c] for c in range(4))
    return q, tau, fn


def compute_lean_ref(zh=Z_NOM, th0_lean=TH_LEAN):
    """Flat-foot reference posture with slight natural forward torso lean (th0_lean < 0)."""
    q1, q2, q3 = ik_leg_flat(0.0, zh)
    return np.array([0.0, zh, th0_lean, q1 - th0_lean, q2, q3, q1 - th0_lean, q2, q3], dtype=np.float64)


def standing_u(tau, fn):
    u = np.zeros(NU, dtype=np.float64)
    u[0:6] = tau / TAU_SCALE
    for c in range(4):
        u[6 + 2*c] = fn[c] / F_SCALE
        u[26 + 2*c] = MU * u[6 + 2*c]
        u[27 + 2*c] = MU * u[6 + 2*c]
    return u


class Plant:
    """Independent 9-DOF Unitree G1 rigid-body simulator using velocity-level Moreau time-stepping
    with regularized 8x8 Delassus block-PGS Coulomb contact (4 contacts: L/R heel & toe)."""

    def __init__(self, s0, checks=True):
        self.s = s0.copy().astype(np.float64)
        self.checks = checks
        self.failed = None
        self.F = np.zeros((4, 2), dtype=np.float64)  # [Lh, Lt, Rh, Rt] x [ft, fn] in N

    @staticmethod
    def _solve_2x2_coulomb(A, c):
        att, atn, ann = A[0, 0], A[0, 1], A[1, 1]
        ct, cn = c[0], c[1]
        if cn >= 0.0:
            return 0.0, 0.0
        det = att * ann - atn * atn
        if det > 1e-12:
            xt = -(ann * ct - atn * cn) / det
            xn = -(-atn * ct + att * cn) / det
            if xn > 0.0 and abs(xt) <= MU * xn + 1e-12:
                return xt, xn
        best = None
        for sgn in (1.0, -1.0):
            denom = ann + sgn * MU * atn
            if denom > 1e-12:
                xn = -cn / denom
                if xn > 0.0:
                    xt = sgn * MU * xn
                    if sgn * (att * xt + atn * xn + ct) <= 1e-10:
                        return xt, xn
                    best = (xt, xn)
        xn = max(0.0, -cn / ann)
        xt = float(np.clip(-(ct + atn * xn) / att, -MU * xn, MU * xn))
        return best if best is not None else (xt, xn)

    @classmethod
    def _solve_pgs(cls, W, b, iters=120):
        m = len(b)
        x = np.zeros(m, dtype=np.float64)
        W_reg = W + 1e-6 * np.eye(m)
        for _ in range(iters):
            max_dx = 0.0
            for k in range(m // 2):
                sl = slice(2 * k, 2 * k + 2)
                A = W_reg[sl, sl]
                c = b[sl] + W_reg[sl] @ x - A @ x[sl]
                xt, xn = cls._solve_2x2_coulomb(A, c)
                max_dx = max(max_dx, abs(xt - x[2 * k]), abs(xn - x[2 * k + 1]))
                x[2 * k], x[2 * k + 1] = xt, xn
            if max_dx < 1e-11:
                break
        return x

    def step(self, tau_cmd, dt, t, sub=40):
        tau = np.clip(np.asarray(tau_cmd, dtype=np.float64), -TAU_LIM, TAU_LIM)
        h = dt / sub
        F_avg = np.zeros((4, 2), dtype=np.float64)
        for i in range(sub):
            ti = t + i * h
            q, qd = self.s[:9], self.s[9:]
            kin = kinematics(q)
            M, Cg, Js = dynamics_mats(q, qd)
            Minv = np.linalg.inv(M)

            tau_tot = tau.copy()
            for idx in range(6):
                qj, dqj = q[3 + idx], qd[3 + idx]
                if qj < Q_MIN[idx]:
                    tau_tot[idx] += 800.0 * (Q_MIN[idx] - qj) - 10.0 * dqj
                elif qj > Q_MAX[idx]:
                    tau_tot[idx] += 800.0 * (Q_MAX[idx] - qj) - 10.0 * dqj

            rhs = -Cg.copy()
            rhs[3:9] += tau_tot
            qd_free = qd + h * (Minv @ rhs)

            pts_z = [kin["hL"][1], kin["tL"][1], kin["hR"][1], kin["tR"][1]]
            active = [j for j in range(4) if pts_z[j] <= 2e-3 or (pts_z[j] + h * float(Js[j][1] @ qd_free) <= 0.0)]

            F_pts = np.zeros((4, 2), dtype=np.float64)
            if active:
                J = np.vstack([Js[j] for j in active])
                W = J @ Minv @ J.T
                b = np.zeros(2 * len(active), dtype=np.float64)
                for k_idx, j in enumerate(active):
                    vf = Js[j] @ qd_free
                    gap = (0.3 * pts_z[j] / h) if pts_z[j] < 0.0 else (pts_z[j] / h)
                    b[2 * k_idx] = vf[0]
                    b[2 * k_idx + 1] = vf[1] + gap
                P = self._solve_pgs(W, b)
                qd_new = qd_free + Minv @ (J.T @ P)
                for k_idx, j in enumerate(active):
                    F_pts[j, 0] = P[2 * k_idx] / h
                    F_pts[j, 1] = P[2 * k_idx + 1] / h
            else:
                qd_new = qd_free

            q_new = q + h * qd_new
            self.s[:9] = q_new
            self.s[9:] = qd_new
            F_avg += F_pts

            if self.checks and self.failed is None:
                k_now = kinematics(q_new)
                if k_now["hip"][1] < 0.30:
                    self.failed = f"pelvis dropped too low ({k_now['hip'][1]:.2f} m) at t = {ti:.2f} s"
                elif abs(np.degrees(q_new[2])) > 35.0:
                    self.failed = f"torso tilted too far ({np.degrees(q_new[2]):.1f} deg) at t = {ti:.2f} s"

        self.F = F_avg / sub
        return self.s


# ---------------- contact-implicit MPC solver ----------------
def contact_constraints():
    C = np.zeros((8, NX + NU), np.float32)
    for c in range(4):
        ifn, ift = NX + 6 + 2 * c, NX + 7 + 2 * c
        icp, icm = NX + 26 + 2 * c, NX + 27 + 2 * c
        C[2 * c,     [icp, ifn, ift]] = [1.0, -MU, -1.0]
        C[2 * c + 1, [icm, ifn, ift]] = [1.0, -MU,  1.0]

    # Exact virtual-leg anti-symmetry: since L1 == L2 == 0.30 m, alpha = th0 + q1 + 0.5*q2 is the
    # hip-to-ankle angle in the world frame, independent of knee flexion q2 and torso pitch th0.
    # Bounding |alpha_L + alpha_R| <= EPS_VLEG keeps the pelvis centered between the two ankles
    # without any gait clock, phase schedule, or reference trajectory.
    A_vleg = np.zeros((2, NX + NU), dtype=np.float32)
    A_vleg[0, [2, 3, 4, 6, 7]] = [ 2.0,  1.0,  0.5,  1.0,  0.5]
    A_vleg[1, [2, 3, 4, 6, 7]] = [-2.0, -1.0, -0.5, -1.0, -0.5]
    b_vleg = np.array([EPS_VLEG, EPS_VLEG], dtype=np.float32)

    cs = [
        cuda_mpc.Box(),
        cuda_mpc.NonlinearEquality(rows=12, g_body=CONTACT, jacobian_body=CONTACT_JACOBIAN),
        cuda_mpc.AffineEquality(C=C, d=np.zeros(8, dtype=np.float32)),
    ]
    for c in range(4):
        cs.append(cuda_mpc.Complementarity(ia=NX + 14 + c, ib=NX + 6 + 2 * c))
        cs.append(cuda_mpc.Complementarity(ia=NX + 18 + 2 * c, ib=NX + 26 + 2 * c))
        cs.append(cuda_mpc.Complementarity(ia=NX + 19 + 2 * c, ib=NX + 27 + 2 * c))
    for c in range(4):
        cs.append(cuda_mpc.VanishingQuadratic(is_idx=NX + 6 + 2 * c, indices=[NX + 34 + c], radius=0.05))
    cs.append(cuda_mpc.NonlinearInequality(rows=2, g_body=ANKLE_CLEARANCE, jacobian_body=ANKLE_CLEARANCE_JACOBIAN))
    cs.append(cuda_mpc.LinearInequality(A=A_vleg, b=b_vleg))
    return cs


def count_leg_crossings(xf_hist, zf_hist, thresh=0.08):
    """Count alternating left-right ankle crossings beyond +-thresh and peak sole clearance."""
    diff = xf_hist[:, 0] - xf_hist[:, 1]
    state = 0
    crosses = 0
    swing_peaks = []
    cur_pk = 0.0
    for k, d in enumerate(diff):
        if state == -1:
            cur_pk = max(cur_pk, zf_hist[k, 0])
        elif state == 1:
            cur_pk = max(cur_pk, zf_hist[k, 1])
        if d > thresh:
            if state == -1:
                crosses += 1
                swing_peaks.append(cur_pk)
                cur_pk = 0.0
            state = 1
        elif d < -thresh:
            if state == 1:
                crosses += 1
                swing_peaks.append(cur_pk)
                cur_pk = 0.0
            state = -1
    return crosses, swing_peaks


def run_unitree_g1_walk(steps: int = 360, N: int = 60, dt: float = 0.020,
                        sqp: int = 5, admm: int = 150, checks: bool = True,
                        sqp_tol: float = 1e-2):
    model = cuda_mpc.ModelSpec(
        name="PyUnitreeG1Walk9DOF",
        nx=NX, nu=NU, nu_ctrl=NU_CTRL,
        dynamics_body=DYNAMICS,
        jacobian_body=None,
        exact_rk4_jacobian=True,
        use_preconditioning=False,
    )
    constraints = contact_constraints()
    solver = cuda_mpc.compile_solver(model, N=N, constraints=constraints, verbose=True)
    # Unified options on every step (including k = 0, no cold-start special case)
    solver.set_options(
        sqp_iterations=sqp, admm_iterations=admm, dt=dt,
        exit_tol=1e-2, rel_tol=1e-2, sqp_tol=sqp_tol,
        initial_guess="hold_state",
    )

    big = 1e7
    tu = TAU_LIM / TAU_SCALE
    # 100% left-right symmetric, time-invariant cost tracking a relaxed walk at V_CMD
    Q = (
        [0.0, 390.0, 170.0, 1.6, 0.25, 0.5, 1.6, 0.25, 0.5,
         80.0, 130.0, 14.0, 0.39, 0.05, 0.06, 0.39, 0.05, 0.06]
        # Similar heel and toe load costs (heel-to-toe roll), costlier heel than toe height (no tiptoe)
        + [1.2, 1.2, 2.2] * 2 + [5.0, 0.05, 6.0, 0.05] * 2 + [1000.0, 100.0] * 2 + [0.0] * 20
    )
    Q_terminal = [2.0 * q if i < NX else q for i, q in enumerate(Q)]
    x_min = (
        [-big, 0.512, -0.35] + list(Q_MIN_WALK)
        + [-3.5, -3.5, -8.0] + [-14.0] * 6
        + [-tu[0], -tu[1], -tu[2], -tu[3], -tu[4], -tu[5]]
        + [0.0, -FN_MAX_BW] * 4 + [0.0] * 20 + [-big] * 4
    )
    x_max = (
        [ big, 0.632,  0.35] + list(Q_MAX_WALK)
        + [ 3.5,  3.5,  8.0] + [ 14.0] * 6
        + [ tu[0],  tu[1],  tu[2],  tu[3],  tu[4],  tu[5]]
        + [FN_MAX_BW, FN_MAX_BW] * 4 + [big] * 24
    )
    # Mass-matrix-balanced ADMM metric weights (inversely tapered along distal leg inertia)
    rho_x = [600.0, 600.0, 600.0, 350.0, 220.0, 100.0, 350.0, 220.0, 100.0,
             120.0, 120.0,  90.0,  35.0,  18.0,   6.0,  35.0,  18.0,   6.0]
    rho_u = (
        [16.7] * 6
        + [30.0] * 8 + [600.0] * 4 + [22.0] * 8 + [25.0] * 8 + [40.0] * 4
    )
    rho_x = [RHO_SCALE * r for r in rho_x]
    rho_u = [RHO_SCALE * r for r in rho_u]
    Wdu = [0.72] * 6 + [0.16] * 8 + [0.0] * 24

    solver.set_cost_and_bounds(
        Q=Q, Q_terminal=Q_terminal, x_min=x_min, x_max=x_max,
        rho_x=rho_x, rho_u=rho_u, Wdu=Wdu, nominal_dt=dt,
    )
    solver.set_constraint_params(constraints)

    # Single constant left-right symmetric reference (natural forward lean, zero force bias, zero phase)
    q_ref = compute_lean_ref(Z_NOM, TH_LEAN)
    x_ref = np.concatenate([q_ref, [V_CMD] + [0.0] * 8])
    u_ref = np.zeros(NU, dtype=np.float64)
    solver.set_reference(np.concatenate([x_ref, u_ref]).tolist())

    # Initial state: exact static upright flat-foot standing equilibrium at rest
    q0, tau0, fn0 = compute_standing(Z_NOM, 0.08)
    x0 = np.concatenate([q0, np.zeros(9)])
    u0 = standing_u(tau0, fn0)
    plant = Plant(x0, checks=checks)

    times, states, torques, forces, horizons, freqs, statuses = [], [], [], [], [], [], []
    u_prev = u0.copy()
    for k in range(steps):
        _, st = solver.solve(plant.s.copy(), u_prev)
        traj = solver.predicted_trajectory().astype(np.float64)
        u = traj[1, NX:].copy()
        tau_cmd = np.clip(u[0:6] * TAU_SCALE, -TAU_LIM, TAU_LIM)

        times.append(k * dt)
        states.append(plant.s.copy())
        torques.append(tau_cmd)
        horizons.append(traj[:, :NX].copy())
        freqs.append(st["freq_hz"])
        statuses.append(st["status"])

        plant.step(tau_cmd, dt, k * dt)
        forces.append(plant.F.copy())  # shape (4, 2): [Lh, Lt, Rh, Rt] x [ft, fn] in N
        u_prev = u

        if plant.failed or not np.all(np.isfinite(plant.s)):
            break

    times = np.array(times)
    states = np.array(states)
    torques = np.array(torques)
    forces = np.array(forces)
    freqs = np.array(freqs)

    kins = [kinematics(s[:9]) for s in states]
    xa_hist = np.array([[k["aL"][0], k["aR"][0]] for k in kins])
    zf_hist = np.array([[min(k["hL"][1], k["tL"][1]), min(k["hR"][1], k["tR"][1])] for k in kins])
    crosses, swing_peaks = count_leg_crossings(xa_hist, zf_hist, thresh=0.08)
    med_sw = float(np.median(swing_peaks)) if swing_peaks else 0.0
    max_sw = float(np.max(zf_hist))
    dist = float(states[-1, 0])
    avg_vx = float(np.mean(states[25:, 9])) if len(states) > 25 else float(np.mean(states[:, 9]))
    max_pitch = float(np.max(np.abs(np.degrees(states[:, 2]))))
    air_steps = int(np.sum(((forces[:, 0, 1] + forces[:, 1, 1]) <= 15.0) &
                           ((forces[:, 2, 1] + forces[:, 3, 1]) <= 15.0)))
    loaded = forces[25:, :, 1] > 15.0                       # [Lh, Lt, Rh, Rt] after the first 0.5 s
    stance = int(np.sum(loaded[:, 0] | loaded[:, 1]) + np.sum(loaded[:, 2] | loaded[:, 3]))
    toe_only = int(np.sum(loaded[:, 1] & ~loaded[:, 0]) + np.sum(loaded[:, 3] & ~loaded[:, 2])) / max(stance, 1)
    p99_ms, max_ms = tail_solve_ms(freq_hz=freqs)
    print(
        f"[py unitree g1 walk] steps={len(times)} | med_freq={median_solve_hz(freq_hz=freqs):.1f} Hz | "
        f"p99={p99_ms:.2f} ms max={max_ms:.2f} ms | {status_summary(statuses)} | "
        f"dist={dist:.2f} m avg_vx={avg_vx:.2f} m/s max_pitch={max_pitch:.2f} deg | "
        f"crossings={crosses} sole_z(med/max)=({med_sw:.2f},{max_sw:.2f}) m air={air_steps} "
        f"toe_only={100.0 * toe_only:.0f}%"
    )

    if checks:
        assert plant.failed is None, plant.failed
        assert dist > 4.5, f"insufficient walking distance ({dist:.2f} m)"
        assert avg_vx > 0.70, f"average walking speed too low ({avg_vx:.2f} m/s)"
        assert max_pitch < 10.0, f"excessive torso pitch ({max_pitch:.2f} deg)"
        assert float(np.min(states[:, 1])) > 0.53, f"hip crouched too low ({np.min(states[:, 1]):.2f} m)"
        assert crosses >= 6, f"too few alternating left-right leg crossings ({crosses})"
        assert med_sw >= 0.055, f"insufficient median swing sole clearance ({med_sw:.3f} m)"
        assert toe_only < 0.35, f"walking on tiptoe ({100.0 * toe_only:.0f}% of stance on the toe alone)"

    return times, states, torques, forces, horizons, freqs, N


# ---------------- 2.5D Unitree G1 Humanoid Walking Animation (matching unitree_g1_flip_py.py) ----------------
def _tapered_link(p0, p1, w0, w1):
    """Return 4-corner tapered capsule/plate polygon along segment p0 -> p1."""
    d = p1 - p0
    L = float(np.hypot(d[0], d[1]))
    if L < 1e-6:
        return np.array([p0, p0, p0, p0])
    n = np.array([-d[1] / L, d[0] / L])
    return np.array([p0 + w0 * n, p1 + w1 * n, p1 - w1 * n, p0 - w0 * n])


def _arrow_poly(origin, vec, shaft_w=0.008, head_w=0.022, head_l=0.038):
    """Return a crisp filled arrow polygon from origin along vec (empty if too short)."""
    L = float(np.hypot(vec[0], vec[1]))
    if L < 0.015:
        return np.zeros((0, 2))
    u = vec / L
    n = np.array([-u[1], u[0]])
    hl = min(head_l, 0.45 * L)
    sl = L - hl
    tip = origin + vec
    base_h = origin + sl * u
    return np.array([
        origin + shaft_w * n,
        base_h + shaft_w * n,
        base_h + head_w * n,
        tip,
        base_h - head_w * n,
        base_h - shaft_w * n,
    ])


def _boot_poly(p_ank, p_heel, p_toe, th3):
    f_fw = np.array([ np.cos(th3), np.sin(th3)])
    f_up = np.array([-np.sin(th3), np.cos(th3)])
    p_sole = p_ank - HF * f_up
    return np.array([
        p_heel,
        p_toe,
        p_toe + 0.022 * f_up - 0.010 * f_fw,
        p_sole + 0.048 * f_up + 0.026 * f_fw,
        p_sole + 0.052 * f_up - 0.026 * f_fw,
        p_heel + 0.028 * f_up,
    ])


def _hand_poly(p_wrist, p_hand, r):
    """Forearm end and a round hand of radius r centered at p_hand."""
    d = p_hand - p_wrist
    a = np.arctan2(d[1], d[0]) + np.linspace(-0.6 * np.pi, 0.6 * np.pi, 15)
    n = np.array([-d[1], d[0]]) / np.hypot(d[0], d[1])
    arc = p_hand + r * np.column_stack([np.cos(a), np.sin(a)])
    return np.vstack([p_wrist - 0.6 * r * n, arc, p_wrist + 0.6 * r * n])


def _g1_visual_parts(kin):
    """Build detailed side-profile 9-DOF Unitree G1 geometry matching unitree_g1_flip_py.py."""
    th0 = kin["th0"]
    u_up = np.array([-np.sin(th0), np.cos(th0)])
    u_fw = np.array([ np.cos(th0), np.sin(th0)])
    hip = kin["hip"]

    def tw(fwd, up):
        return hip + fwd * u_fw + up * u_up

    # Sculpted pelvis / waist dark core & rear battery backpack
    pelvis_poly = np.array([
        tw(-0.062, -0.028), tw( 0.068, -0.025), tw( 0.062,  0.095), tw(-0.064,  0.095),
    ])
    pack_poly = np.array([
        tw(-0.108,  0.115), tw(-0.058,  0.110), tw(-0.052,  0.345), tw(-0.102,  0.330),
    ])
    # Brushed titanium-silver armored chest carapace + dark accent panel + glowing cyan LED bar
    chest_poly = np.array([
        tw(-0.064,  0.088), tw( 0.064,  0.088), tw( 0.094,  0.220),
        tw( 0.084,  0.375), tw( 0.032,  0.415), tw(-0.056,  0.408), tw(-0.072,  0.235),
    ])
    chest_panel = np.array([
        tw( 0.028,  0.140), tw( 0.082,  0.215), tw( 0.074,  0.345), tw( 0.022,  0.355),
    ])
    chest_led = np.array([tw(0.068, 0.220), tw(0.063, 0.320)])

    # Neck collar + iconic Unitree G1 helmet (titanium shell + obsidian face dome + cyan LiDAR bar)
    neck_poly = np.array([
        tw(-0.024, 0.402), tw(0.030, 0.402), tw(0.026, 0.468), tw(-0.022, 0.468),
    ])
    ang = np.linspace(0.0, 2.0 * np.pi, 28, endpoint=False)
    head_shell = np.array([tw(0.008 + 0.070 * np.cos(a), 0.518 + 0.066 * np.sin(a)) for a in ang])
    a_face = np.linspace(-0.48 * np.pi, 0.48 * np.pi, 16)
    face_dome = np.vstack([
        [tw(0.022, 0.458)],
        [tw(0.014 + 0.068 * np.cos(a), 0.518 + 0.062 * np.sin(a)) for a in a_face],
        [tw(0.022, 0.576)],
    ])
    visor_led = np.array([tw(0.066, 0.538), tw(0.078, 0.520), tw(0.068, 0.500)])

    # Sculpted tucked humanoid arms (rigidly attached to torso frame — honest to lumped upper body)
    p_shld = tw(-0.004, 0.352)
    p_elb  = tw(-0.052, 0.184)
    p_hand = tw( 0.180, 0.104)
    p_wrst = p_elb + 0.80 * (p_hand - p_elb)
    uarm_poly = _tapered_link(p_shld, p_elb, 0.028, 0.022)
    farm_poly = _tapered_link(p_elb, p_wrst, 0.021, 0.016)
    hand_poly = _hand_poly(p_wrst, p_hand, 0.030)

    # Far (Left) leg — gunmetal slate silhouette behind pelvis, matching unitree_g1_flip_py.py
    thigh_L = _tapered_link(hip, kin["kL"], 0.042, 0.028)
    shin_L  = _tapered_link(kin["kL"], kin["aL"], 0.028, 0.020)
    boot_L  = _boot_poly(kin["aL"], kin["hL"], kin["tL"], kin["th3L"])
    sole_L  = np.array([kin["hL"], kin["tL"]])

    # Near (Right) leg — brushed titanium armor plates + dark structural inner core + obsidian boot
    thigh_Ro = _tapered_link(hip, kin["kR"], 0.044, 0.030)
    thigh_Ri = _tapered_link(hip, kin["kR"], 0.022, 0.015)
    shin_Ro  = _tapered_link(kin["kR"], kin["aR"], 0.030, 0.021)
    shin_Ri  = _tapered_link(kin["kR"], kin["aR"], 0.015, 0.010)
    boot_R   = _boot_poly(kin["aR"], kin["hR"], kin["tR"], kin["th3R"])
    sole_R   = np.array([kin["hR"], kin["tR"]])

    return dict(
        pelvis=pelvis_poly, pack=pack_poly, chest=chest_poly, chest_panel=chest_panel,
        chest_led=chest_led, neck=neck_poly, head=head_shell, face=face_dome, visor=visor_led,
        uarm=uarm_poly, farm=farm_poly, hand=hand_poly, shld=p_shld, elb=p_elb,
        thigh_L=thigh_L, shin_L=shin_L, boot_L=boot_L, sole_L=sole_L,
        thigh_Ro=thigh_Ro, thigh_Ri=thigh_Ri, shin_Ro=shin_Ro, shin_Ri=shin_Ri,
        boot_R=boot_R, sole_R=sole_R,
    )


def render_gif(gif_path, times, states, torques, forces, horizons, freqs, N, show=False):
    """Write the animation to gif_path, or with show=True play it in a window."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Ellipse, Polygon
    from gif_utils import save_clean_gif

    n = len(times)
    t_max = max(float(times[-1]), 0.1)
    med_hz = median_solve_hz(freq_hz=freqs)
    xh, zh, th, vx = states[:, 0], states[:, 1], states[:, 2], states[:, 9]
    th_deg = np.degrees(th)
    kins = [kinematics(s[:9]) for s in states]
    zL = np.array([min(k["hL"][1], k["tL"][1]) for k in kins])
    zR = np.array([min(k["hR"][1], k["tR"][1]) for k in kins])
    fnL = forces[:, 0, 1] + forces[:, 1, 1]
    fnR = forces[:, 2, 1] + forces[:, 3, 1]

    # Footstep touchdown pads along the floor
    td_L_x, td_L_k, td_R_x, td_R_k = [], [], [], []
    in_cL, in_cR = fnL[0] > 30.0, fnR[0] > 30.0
    for k in range(1, n):
        cL, cR = fnL[k] > 30.0, fnR[k] > 30.0
        if cL and not in_cL:
            td_L_x.append(kins[k]["aL"][0]); td_L_k.append(k)
        if cR and not in_cR:
            td_R_x.append(kins[k]["aR"][0]); td_R_k.append(k)
        in_cL, in_cR = cL, cR
    td_L_x, td_L_k = np.array(td_L_x), np.array(td_L_k)
    td_R_x, td_R_k = np.array(td_R_x), np.array(td_R_k)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig = plt.figure(figsize=(15, 8.4), dpi=90)
    gs = gridspec.GridSpec(5, 2, width_ratios=[1.85, 1.0], wspace=0.22, hspace=0.48,
                           left=0.05, right=0.98, top=0.94, bottom=0.07)

    ax = fig.add_subplot(gs[:, 0])
    ax.set_aspect("equal")
    ax.set_facecolor("#f8fafc")
    ax.grid(True, linestyle="--", linewidth=1.0, alpha=0.45, color="#cbd5e1")
    ax.set_title("CUDA MPC (Python): Unitree G1 9-DOF Contact-Implicit Walking (No Gait Schedule)",
                 fontsize=13.2, fontweight="bold", pad=10, color="#0f172a")
    ax.set_xlabel("X Position [m]", fontsize=12, color="#1e293b")
    ax.set_ylabel("Z Position [m]", fontsize=12, color="#1e293b")

    z_lo, z_hi = -0.14, 1.56
    box = ax.get_position()
    aspect = box.width * fig.get_figwidth() / (box.height * fig.get_figheight())
    cam_half = 0.5 * (z_hi - z_lo) * aspect
    ax.set_ylim(z_lo, z_hi)

    # Clean lab floor matching unitree_g1_flip_py.py with clipped distance ticks & meter labels
    ax.axhspan(z_lo, 0.0, color="#e2e8f0", alpha=0.95, zorder=0)
    ax.axhspan(-0.022, 0.0, color="#cbd5e1", alpha=0.92, zorder=0.5)
    ax.axhline(0.0, color="#334155", lw=2.4, zorder=1.0)
    for xm in np.arange(-1.5, 10.01, 0.25):
        is_m = abs(xm - round(xm)) < 1e-6
        ax.plot([xm, xm], [-0.032 if is_m else -0.016, 0.0],
                color="#475569" if is_m else "#94a3b8", lw=1.4 if is_m else 0.9, zorder=1.1)
        if is_m and xm >= 0.0:
            ax.text(xm, -0.085, f"{int(round(xm))} m", ha="center", va="center",
                    fontsize=9.5, fontweight="bold", color="#475569", zorder=1.2, clip_on=True)

    shadow = Ellipse((kins[0]["com"][0], -0.005), width=0.32, height=0.024,
                     facecolor="#0f172a", edgecolor="none", alpha=0.22, zorder=1.3)
    ax.add_patch(shadow)

    fp_L, = ax.plot([], [], "^", color="#3b82f6", ms=6.0, alpha=0.72, zorder=1.6)
    fp_R, = ax.plot([], [], "^", color="#f43f5e", ms=6.0, alpha=0.72, zorder=1.6)

    history_line, = ax.plot([], [], color="#475569", lw=2.0, alpha=0.50, zorder=2.0, label="Hip History")
    hor_hip, = ax.plot([], [], color="#0ea5e9", ls="--", lw=1.9, alpha=0.78, zorder=2.4,
                       label="Predicted Hip Path")
    n_pred = 4
    pred_alphas = np.linspace(0.24, 0.06, n_pred)
    ghost_rgb = np.array([0x33 / 255.0, 0x41 / 255.0, 0x55 / 255.0])
    ghost_rgba = np.column_stack([np.tile(ghost_rgb, (7 * n_pred, 1)), np.repeat(pred_alphas, 7)])
    ghost_head_rgba = np.column_stack([np.tile(ghost_rgb, (n_pred, 1)), pred_alphas * 1.15])
    pred_ghosts = LineCollection([], linewidths=1.5, capstyle="round", colors=ghost_rgba,
                                 zorder=2.1, label="Predicted Poses")
    ax.add_collection(pred_ghosts)
    pred_heads = ax.scatter([], [], s=32, edgecolors="none", zorder=2.2)

    # --- Unitree G1 layered 2.5D industrial-robotics patches (exact unitree_g1_flip_py.py palette) ---
    far_off = np.array([-0.016, 0.007])
    z_dummy = np.zeros((3, 2))

    # 1. Background (far / Left) leg + far arm in gunmetal slate
    thigh_Lp = Polygon(z_dummy, closed=True, facecolor="#475569", edgecolor="#1e293b", lw=1.3,
                       zorder=3.0, label="Far Leg (Left)")
    shin_Lp  = Polygon(z_dummy, closed=True, facecolor="#475569", edgecolor="#1e293b", lw=1.3, zorder=3.1)
    boot_Lp  = Polygon(z_dummy, closed=True, facecolor="#334155", edgecolor="#0f172a", lw=1.3, zorder=3.2)
    far_uarm = Polygon(z_dummy, closed=True, facecolor="#475569", edgecolor="#1e293b", lw=1.0, zorder=3.3)
    far_farm = Polygon(z_dummy, closed=True, facecolor="#475569", edgecolor="#1e293b", lw=1.0, zorder=3.3)

    # 2. Torso chassis, backpack, brushed titanium armor carapace, helmet & glowing cyan visor
    pack_p   = Polygon(z_dummy, closed=True, facecolor="#334155", edgecolor="#0f172a", lw=1.4, zorder=4.0)
    pelvis_p = Polygon(z_dummy, closed=True, facecolor="#1e293b", edgecolor="#0f172a", lw=1.4, zorder=4.2)
    neck_p   = Polygon(z_dummy, closed=True, facecolor="#334155", edgecolor="#0f172a", lw=1.2, zorder=4.3)
    chest_p  = Polygon(z_dummy, closed=True, facecolor="#e2e8f0", edgecolor="#1e293b", lw=1.7,
                       zorder=4.5, label="Unitree G1 (Near)")
    panel_p  = Polygon(z_dummy, closed=True, facecolor="#1e293b", edgecolor="#334155", lw=1.0, zorder=4.6)
    head_p   = Polygon(z_dummy, closed=True, facecolor="#cbd5e1", edgecolor="#1e293b", lw=1.6, zorder=4.8)
    face_p   = Polygon(z_dummy, closed=True, facecolor="#0f172a", edgecolor="#1e293b", lw=1.2, zorder=4.9)

    # 3. Foreground (near / Right) leg: brushed titanium armor + dark structural core + obsidian boot
    thigh_Rop = Polygon(z_dummy, closed=True, facecolor="#e2e8f0", edgecolor="#1e293b", lw=1.6, zorder=5.2)
    thigh_Rip = Polygon(z_dummy, closed=True, facecolor="#334155", edgecolor="none",    lw=0.0, zorder=5.3)
    shin_Rop  = Polygon(z_dummy, closed=True, facecolor="#cbd5e1", edgecolor="#1e293b", lw=1.6, zorder=5.4)
    shin_Rip  = Polygon(z_dummy, closed=True, facecolor="#334155", edgecolor="none",    lw=0.0, zorder=5.5)
    boot_Rp   = Polygon(z_dummy, closed=True, facecolor="#1e293b", edgecolor="#0f172a", lw=1.6, zorder=5.6)

    # 4. Foreground (near) sculpted arm + hand
    uarm_p   = Polygon(z_dummy, closed=True, facecolor="#cbd5e1", edgecolor="#1e293b", lw=1.4, zorder=5.8)
    farm_p   = Polygon(z_dummy, closed=True, facecolor="#94a3b8", edgecolor="#1e293b", lw=1.3, zorder=5.9)
    hand_p   = Polygon(z_dummy, closed=True, facecolor="#475569", edgecolor="#0f172a", lw=1.1, zorder=6.0)

    # 5. Four filled GRF arrows (blue = Left heel/toe, crimson = Right heel/toe)
    grf_ps = [
        Polygon(z_dummy, closed=True, facecolor="#2563eb", edgecolor="#1d4ed8", lw=0.8, alpha=0.88, zorder=6.6),
        Polygon(z_dummy, closed=True, facecolor="#3b82f6", edgecolor="#1d4ed8", lw=0.8, alpha=0.88, zorder=6.6),
        Polygon(z_dummy, closed=True, facecolor="#e11d48", edgecolor="#be123c", lw=0.8, alpha=0.88, zorder=6.6),
        Polygon(z_dummy, closed=True, facecolor="#f43f5e", edgecolor="#be123c", lw=0.8, alpha=0.88, zorder=6.6),
    ]

    for patch in (thigh_Lp, shin_Lp, boot_Lp, far_uarm, far_farm,
                  pack_p, pelvis_p, neck_p, chest_p, panel_p, head_p, face_p,
                  thigh_Rop, thigh_Rip, shin_Rop, shin_Rip, boot_Rp,
                  uarm_p, farm_p, hand_p, *grf_ps):
        ax.add_patch(patch)

    # Glowing cyan visor & chest status LEDs + rubber sole accents
    chest_led_ln, = ax.plot([], [], color="#00d4ff", lw=2.4, solid_capstyle="round", zorder=4.7)
    visor_ln,     = ax.plot([], [], color="#00e5ff", lw=3.0, solid_capstyle="round", zorder=5.1)
    sole_L_ln,    = ax.plot([], [], color="#0f172a", lw=2.8, solid_capstyle="round", zorder=3.4)
    sole_R_ln,    = ax.plot([], [], color="#0f172a", lw=3.4, solid_capstyle="round", zorder=5.7)

    # Rotary actuator housings (outer metallic ring + dark stator + glowing cyan hub)
    act_L,  = ax.plot([], [], "o", color="#1e293b", ms=8.5, markeredgecolor="#94a3b8", markeredgewidth=1.1, zorder=3.6)
    act_Li, = ax.plot([], [], "o", color="#38bdf8", ms=2.8, alpha=0.75, zorder=3.7)
    act_R,  = ax.plot([], [], "o", color="#1e293b", ms=10.8, markeredgecolor="#e2e8f0", markeredgewidth=1.4, zorder=6.2)
    act_Ri, = ax.plot([], [], "o", color="#38bdf8", ms=3.8, zorder=6.3)
    arm_joints, = ax.plot([], [], "o", color="#1e293b", ms=7.0, markeredgecolor="#e2e8f0", markeredgewidth=1.1, zorder=6.1)

    pts_L, = ax.plot([], [], "o", color="#3b82f6", ms=6.2, markeredgecolor="#0f172a",
                     markeredgewidth=1.1, zorder=6.9, label="Left Contact")
    pts_R, = ax.plot([], [], "o", color="#f43f5e", ms=6.2, markeredgecolor="#0f172a",
                     markeredgewidth=1.1, zorder=7.0, label="Right Contact")
    grf_scale = 0.00042

    hud = ax.text(
        0.03, 0.96, "", transform=ax.transAxes, fontsize=10.4, fontweight="bold",
        horizontalalignment="left", verticalalignment="top", zorder=100, color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#334155", alpha=0.95),
    )
    ax.legend(loc="upper right", fontsize=8.8, frameon=True,
              facecolor="#ffffff", edgecolor="#334155", framealpha=0.96).set_zorder(99)

    # Right: 5 stacked telemetry subplots
    ax_v = fig.add_subplot(gs[0, 1])
    ax_z = fig.add_subplot(gs[1, 1], sharex=ax_v)
    ax_a = fig.add_subplot(gs[2, 1], sharex=ax_v)
    ax_f = fig.add_subplot(gs[3, 1], sharex=ax_v)
    ax_q = fig.add_subplot(gs[4, 1], sharex=ax_v)

    ax_v.set_title(f"Unitree G1 States, GRFs & Solver Frequency (N = {N})", fontsize=12.8, fontweight="bold", color="#0f172a")
    for a_ax, series in ((ax_v, (vx,)), (ax_z, (zL, zR)), (ax_a, (th_deg,)), (ax_q, (freqs,))):
        for d in series:
            a_ax.plot(times, d, lw=1.3, color="#94a3b8", alpha=0.35)
    for d in (fnL, fnR):
        ax_f.step(times, d, where="post", lw=1.3, color="#94a3b8", alpha=0.35)

    ax_v.axhline(V_CMD, color="#334155", ls="--", lw=1.2, alpha=0.60, label=f"Target ({V_CMD:.2f} m/s)")
    ax_a.axhline(0.0, color="#334155", ls="--", lw=1.1, alpha=0.50)

    def pad_lim(a_ax, d, p=0.14, r_min=0.05):
        lo, hi = float(np.min(d)), float(np.max(d))
        r = max(hi - lo, r_min)
        a_ax.set_ylim(lo - p * r, hi + p * r)

    pad_lim(ax_v, np.concatenate([vx, [0.0, V_CMD]]), r_min=0.4)
    pad_lim(ax_z, np.concatenate([zL, zR, [0.0]]), r_min=0.06)
    pad_lim(ax_a, np.concatenate([th_deg, [-6.0, 6.0]]), r_min=6.0)
    pad_lim(ax_f, np.concatenate([fnL, fnR, [0.0]]), r_min=100.0)
    pad_lim(ax_q, freqs[1:] if n > 1 else freqs, 0.2, r_min=20.0)

    for a_ax, lbl in [(ax_v, "vx [m/s]"), (ax_z, "sole z [m]"), (ax_a, "pitch [deg]"),
                      (ax_f, "GRF Fn [N]"), (ax_q, "Freq [Hz]")]:
        a_ax.set_ylabel(lbl, fontsize=10.5, color="#1e293b")
        a_ax.set_xlim(0, t_max)
        a_ax.grid(True, ls="-", lw=0.9, alpha=0.35, color="#cbd5e1")
    ax_q.set_xlabel("Time [s]", fontsize=11, color="#1e293b")

    def live(a_ax, color, label=None, step=False):
        ln, = a_ax.plot([], [], lw=2.2 if not step else 1.8, color=color, label=label,
                        drawstyle="steps-post" if step else "default")
        pt, = a_ax.plot([], [], "o", color=color, ms=4.5)
        return ln, pt

    lines = [
        (live(ax_v, "#0f766e", "hip vx"), vx),
        (live(ax_z, "#2563eb", "left sole"), zL),
        (live(ax_z, "#e11d48", "right sole"), zR),
        (live(ax_a, "#7c3aed", "torso pitch"), th_deg),
        (live(ax_f, "#2563eb", "left Fn", step=True), fnL),
        (live(ax_f, "#e11d48", "right Fn", step=True), fnR),
        (live(ax_q, "#0f766e"), freqs),
    ]
    ax_v.legend(loc="lower right", fontsize=8.5, ncol=2)
    ax_z.legend(loc="upper right", fontsize=8.5, ncol=2)
    ax_a.legend(loc="upper right", fontsize=8.5)
    ax_f.legend(loc="upper right", fontsize=8.5, ncol=2)

    hz_steps = max(10, int(round(0.75 / max(times[1] - times[0], 1e-3)))) if n > 1 else 10

    def draw_frame(i):
        t = times[i]
        k = kins[i]
        p = _g1_visual_parts(k)

        x_cam = float(xh[i]) + 0.22
        ax.set_xlim(x_cam - cam_half, x_cam + cam_half)

        shadow.center = (float(k["com"][0]), -0.005)
        thigh_Lp.set_xy(p["thigh_L"])
        shin_Lp.set_xy(p["shin_L"])
        boot_Lp.set_xy(p["boot_L"])
        sole_L_ln.set_data(p["sole_L"][:, 0], p["sole_L"][:, 1])
        far_uarm.set_xy(p["uarm"] + far_off)
        far_farm.set_xy(p["farm"] + far_off)

        pack_p.set_xy(p["pack"])
        pelvis_p.set_xy(p["pelvis"])
        neck_p.set_xy(p["neck"])
        chest_p.set_xy(p["chest"])
        panel_p.set_xy(p["chest_panel"])
        head_p.set_xy(p["head"])
        face_p.set_xy(p["face"])
        chest_led_ln.set_data(p["chest_led"][:, 0], p["chest_led"][:, 1])
        visor_ln.set_data(p["visor"][:, 0], p["visor"][:, 1])

        thigh_Rop.set_xy(p["thigh_Ro"])
        thigh_Rip.set_xy(p["thigh_Ri"])
        shin_Rop.set_xy(p["shin_Ro"])
        shin_Rip.set_xy(p["shin_Ri"])
        boot_Rp.set_xy(p["boot_R"])
        sole_R_ln.set_data(p["sole_R"][:, 0], p["sole_R"][:, 1])
        uarm_p.set_xy(p["uarm"])
        farm_p.set_xy(p["farm"])
        hand_p.set_xy(p["hand"])

        act_L.set_data([k["kL"][0], k["aL"][0]], [k["kL"][1], k["aL"][1]])
        act_Li.set_data([k["kL"][0], k["aL"][0]], [k["kL"][1], k["aL"][1]])
        act_R.set_data([k["hip"][0], k["kR"][0], k["aR"][0]], [k["hip"][1], k["kR"][1], k["aR"][1]])
        act_Ri.set_data([k["hip"][0], k["kR"][0], k["aR"][0]], [k["hip"][1], k["kR"][1], k["aR"][1]])
        arm_joints.set_data([p["shld"][0], p["elb"][0]], [p["shld"][1], p["elb"][1]])
        pts_L.set_data([k["hL"][0], k["tL"][0]], [k["hL"][1], k["tL"][1]])
        pts_R.set_data([k["hR"][0], k["tR"][0]], [k["hR"][1], k["tR"][1]])

        origins = [k["hL"], k["tL"], k["hR"], k["tR"]]
        for c in range(4):
            fv = forces[i, c]
            arr = _arrow_poly(origins[c], grf_scale * fv) if fv[1] > 15.0 else np.zeros((0, 2))
            grf_ps[c].set_visible(len(arr) > 0)
            if len(arr) > 0:
                grf_ps[c].set_xy(arr)

        mL = td_L_k <= i
        fp_L.set_data(td_L_x[mL], np.full(int(np.sum(mL)), -0.015))
        mR = td_R_k <= i
        fp_R.set_data(td_R_x[mR], np.full(int(np.sum(mR)), -0.015))

        history_line.set_data(xh[:i + 1], zh[:i + 1])

        hz = horizons[i]
        hor_hip.set_data(hz[:, 0], hz[:, 1])
        kk = np.unique(np.linspace(8, min(len(hz) - 1, hz_steps), n_pred, dtype=int))
        segs, h_pts = [], []
        for idx in kk:
            gk = kinematics(hz[idx, :9])
            segs.append([gk["hip"], gk["hcen"]])
            segs.append([gk["hip"], gk["kL"]])
            segs.append([gk["kL"], gk["aL"]])
            segs.append([gk["hL"], gk["tL"]])
            segs.append([gk["hip"], gk["kR"]])
            segs.append([gk["kR"], gk["aR"]])
            segs.append([gk["hR"], gk["tR"]])
            h_pts.append(gk["hcen"])
        pred_ghosts.set_segments(segs)
        pred_ghosts.set_color(ghost_rgba[:len(segs)])
        pred_heads.set_offsets(np.asarray(h_pts))
        pred_heads.set_facecolors(ghost_head_rgba[:len(h_pts)])

        cL, cR = fnL[i] > 15.0, fnR[i] > 15.0
        if cL and cR:
            c_str = "double support"
        elif cL:
            c_str = "left stance"
        elif cR:
            c_str = "right stance"
        else:
            c_str = "flight"
        hud.set_text(
            f"Time: {t:.2f} s   Dist: {xh[i]:.2f} m\n"
            f"Solver: {freqs[i]:.0f} Hz (med {med_hz:.0f} Hz)\n"
            f"Speed: {vx[i]:.2f} / {V_CMD:.2f} m/s\n"
            f"Contact: {c_str}"
        )
        tt = times[:i + 1]
        for (ln, pt), d in lines:
            ln.set_data(tt, d[:i + 1])
            pt.set_data([t], [d[i]])

    fps = 18
    stride = max(1, int(round(1.0 / (fps * (times[1] - times[0]))))) if n > 1 else 1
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
    print(f"Saved Unitree G1 walking animation to {gif_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--gif", default=None, help="write an animation to this path")
    ap.add_argument("--show", action="store_true", help="play the animation in a window instead of saving it")
    ap.add_argument("--no-checks", action="store_true", help="testing: run without failure checks or assertions")
    ap.add_argument("--sqp-tol", type=float, default=1e-2,
                    help="outer SQP early-exit tolerance on max relative trajectory step (0: off)")
    args = ap.parse_args()
    out = run_unitree_g1_walk(checks=not args.no_checks, sqp_tol=args.sqp_tol)
    if args.gif or args.show:
        render_gif(args.gif, *out, show=args.show)


if __name__ == "__main__":
    main()
