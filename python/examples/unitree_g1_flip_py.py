#!/usr/bin/env python3
# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/Robora-Lab/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
# B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
# arXiv:2608.03051, 2026.

"""
Python example: Unitree G1 articulated humanoid standing backflip or frontflip (+-360 deg) with
contact-implicit MPC, with cuda_mpc.

Problem:     a full 6-DOF sagittal-plane Unitree G1 humanoid (35 kg, 1.22 m tall, 2-leg combined
             hip/knee/ankle actuators with separate heel and toe contacts) starts standing upright
             on flat ground and executes a full standing backflip (+360 deg, landing 40 cm behind) or
             frontflip (-360 deg, landing 40 cm ahead), landing back on both heel and toe and
             returning to static upright balance.
             No phase schedule, no jump/tuck/land timing, no pre-computed reference trajectory:
             crouch, launch, mid-air knee tuck, leg extension, and flat-foot landing all
             emerge directly from the heel/toe contact complementarity constraints and a single
             constant target state (upright at th0 = +-2*pi).
Model:       6-DOF floating-base articulated humanoid (torso+head+arms, thighs, shins, feet) with
             Unitree G1 mass/inertia, reflected geared motor armature, and real 2-leg combined
             torque limits (hip 176 N m, knee 278 N m, ankle 100 N m).
             state [xh, zh, th0, q1, q2, q3, dxh, dzh, w0, dq1, dq2, dq3]:
               pelvis position (xh, zh), torso pitch th0 (0 upright, +-2*pi after a backflip/frontflip),
               hip/knee/ankle joint angles (q1, q2, q3), and their velocities.
             input [tau_h, tau_k, tau_a, fn_h, ft_h, fn_t, ft_t |
                    s_h, s_t, vp_h, vm_h, vp_t, vm_t, cp_h, cm_h, cp_t, cm_t,
                    s_head, s_knee, vn_h, vn_t, u_up]:
               tau_*:       joint torques scaled by 100 N m,
               fn_*, ft_*:  heel & toe ground reaction forces scaled by body weight (M_TOT * G),
               s_h, s_t:    heel & toe heights >= 0; vp/vm: sliding speed splits; cp/cm: friction
                            cone margins; s_head, s_knee: head & knee clearance slacks >= 0;
               vn_h, vn_t:  heel & toe normal velocities (enforcing inelastic contact when fn > 0);
               u_up:        1 - cos(th0) >= 0 (upright torso at takeoff and landing when fn > 0).
Cost:        static upright standing at th0 = +-2*pi with balanced 50/50 heel/toe load split, small
             stage weights, strong terminal posture/contact weights, and input-rate regularization.
Constraints: Box:                joint angle, velocity, and torque limits; unilateral contact & slacks >= 0
             NonlinearEquality:  heel/toe heights, sliding & normal velocities, head/knee clearances, u_up
             AffineEquality:     Coulomb friction cones at heel & toe (cp = mu*fn + ft, cm = mu*fn - ft)
             Complementarity:    s_h perp fn_h, s_t perp fn_t, vp_* perp cp_*, vm_* perp cm_*
             VanishingQuadratic: fn > 0 => |vn| <= 0.05 m/s (inelastic contact) and 1 - cos(th0) <= 0.20
                                 (straight upright torso on takeoff and landing, unconstrained mid-air)
Plant:       an independent 6-DOF rigid-body simulator using velocity-level Moreau time-stepping
             with regularized 4x4 Delassus block-PGS Coulomb contact (40 substeps per control step),
             driven solely by the 3 joint torques [tau_hip, tau_knee, tau_ankle].

MPC:         one unified contact MPC with one constant target and identical bounds, weights and
             solver options on every step (including k = 0, no special cold-start solve): N = 90,
             dt = 16 ms backflip / 14 ms frontflip (1.44 s / 1.26 s horizon), up to 10 SQP x 180 ADMM
             per solve with full warm start and outer SQP early exit at sqp_tol = 5e-3.

Usage:
  python3 python/examples/unitree_g1_flip_py.py                      (backflip)
  python3 python/examples/unitree_g1_flip_py.py --flip front         (frontflip)
  python3 python/examples/unitree_g1_flip_py.py --show
  python3 python/examples/unitree_g1_flip_py.py --gif media/unitree_g1_backflip_py.gif
  python3 python/examples/unitree_g1_flip_py.py --flip front --gif media/unitree_g1_frontflip_py.gif
  python3 python/examples/unitree_g1_flip_py.py --no-checks --show
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "examples", "common"))
import cuda_mpc
from timing_utils import median_solve_hz, status_summary, tail_solve_ms

# ---------------- Unitree G1 sagittal-plane physical parameters (2-leg combined) ----------------
G = 9.81
M0, I0, C0 = 21.0, 0.52, 0.22                      # torso + head + arms (kg, kg m^2, CoM above hip)
M1, I1, L1, C1 = 7.0, 0.052, 0.30, 0.14            # 2 thighs
M2, I2, L2, C2 = 5.0, 0.038, 0.30, 0.14            # 2 shins
M3, I3, HF, CF, CD = 2.0, 0.008, 0.05, 0.02, 0.03  # 2 feet (ankle height HF, CoM offset CF/CD)
I_ARM = (0.04, 0.04, 0.025)                        # 2-leg combined geared motor armature (kg m^2)
B_DAMP = (0.30, 0.30, 0.20)                        # 2-leg combined joint viscous damping (N m s/rad)
L_HEEL, L_TOE = 0.06, 0.09                         # heel & ball-of-foot push-off levers from ankle (m)
L_HEAD = 0.58                                      # top-of-head distance above hip along torso (m)
H_HEAD_MIN = 0.18                                  # minimum head clearance above ground (m)
H_KNEE_MIN = 0.06                                  # minimum knee clearance above ground (m)
M_TOT = M0 + M1 + M2 + M3                          # 35.0 kg
MU = 1.0                                           # rubber sole friction coefficient

# Real Unitree G1 2-leg combined joint torque limits (N m) and anatomical kinematic bounds (rad)
TAU_LIM = np.array([176.0, 278.0, 100.0], dtype=np.float64)
Q_MIN = np.array([-0.45, -2.50, -1.20], dtype=np.float64)   # hip, knee, ankle (realistic human/G1 hip extension)
Q_MAX = np.array([ 2.20, -0.05,  1.20], dtype=np.float64)
TAU_SCALE = 100.0                                  # 1 control unit = 100 N m
F_SCALE = M_TOT * G                                # 1 force unit = 1 bodyweight (343.35 N)
FN_MAX_BW = 6.0                                    # max normal force per contact point (in BW)

NX, NU, NU_CTRL = 12, 22, 7
(ITAU_H, ITAU_K, ITAU_A, IFN_H, IFT_H, IFN_T, IFT_T,
 IS_H, IS_T, IVP_H, IVM_H, IVP_T, IVM_T,
 ICP_H, ICM_H, ICP_T, ICM_T, IS_HEAD, IS_KNEE, IVN_H, IVN_T, IU_UP) = range(NX, NX + NU)

# ---------------- CUDA device model: exact 6-DOF Lagrangian dynamics + 6x6 Cholesky ----------------
DYNAMICS = f"""
    const float G = {G}f;
    const float M0 = {M0}f, I0 = {I0}f, C0 = {C0}f;
    const float M1 = {M1}f, I1 = {I1}f, L1 = {L1}f, C1 = {C1}f;
    const float M2 = {M2}f, I2 = {I2}f, L2 = {L2}f, C2 = {C2}f;
    const float M3 = {M3}f, I3 = {I3}f, HF = {HF}f, CF = {CF}f, CD = {CD}f;
    const float L_HEEL = {L_HEEL}f, L_TOE = {L_TOE}f;
    const float TAU_S = {TAU_SCALE}f, F_S = {F_SCALE}f;

    const float th0 = x[2], th1 = th0 + x[3], th2 = th1 + x[4], th3 = th2 + x[5];
    const float w0  = x[8], w1  = w0  + x[9], w2  = w1  + x[10], w3 = w2  + x[11];
    const float s0 = sinf(th0), c0 = cosf(th0);
    const float s1 = sinf(th1), c1 = cosf(th1);
    const float s2 = sinf(th2), c2 = cosf(th2);
    const float s3 = sinf(th3), c3 = cosf(th3);

    const float j0x[6] = {{1.0f, 0.0f, -C0*c0, 0.0f, 0.0f, 0.0f}};
    const float j0z[6] = {{0.0f, 1.0f, -C0*s0, 0.0f, 0.0f, 0.0f}};
    const float a0x =  C0*s0*w0*w0, a0z = -C0*c0*w0*w0 + G;

    const float j1x[6] = {{1.0f, 0.0f, C1*c1, C1*c1, 0.0f, 0.0f}};
    const float j1z[6] = {{0.0f, 1.0f, C1*s1, C1*s1, 0.0f, 0.0f}};
    const float a1x = -C1*s1*w1*w1, a1z =  C1*c1*w1*w1 + G;

    const float l1c1 = L1*c1, l1s1 = L1*s1, l2c2 = L2*c2, l2s2 = L2*s2;
    const float j2x[6] = {{1.0f, 0.0f, l1c1 + C2*c2, l1c1 + C2*c2, C2*c2, 0.0f}};
    const float j2z[6] = {{0.0f, 1.0f, l1s1 + C2*s2, l1s1 + C2*s2, C2*s2, 0.0f}};
    const float a2x = -l1s1*w1*w1 - C2*s2*w2*w2;
    const float a2z =  l1c1*w1*w1 + C2*c2*w2*w2 + G;

    const float d3x = -CF*s3 + CD*c3, d3z = CF*c3 + CD*s3;
    const float j3x[6] = {{1.0f, 0.0f, l1c1 + l2c2 + d3x, l1c1 + l2c2 + d3x, l2c2 + d3x, d3x}};
    const float j3z[6] = {{0.0f, 1.0f, l1s1 + l2s2 + d3z, l1s1 + l2s2 + d3z, l2s2 + d3z, d3z}};
    const float a3x = -l1s1*w1*w1 - l2s2*w2*w2 + (-CF*c3 - CD*s3)*w3*w3;
    const float a3z =  l1c1*w1*w1 + l2c2*w2*w2 + (-CF*s3 + CD*c3)*w3*w3 + G;

    float M[6][6];
    float rhs[6];
    #pragma unroll
    for (int i = 0; i < 6; ++i) {{
        rhs[i] = -(M0*(j0x[i]*a0x + j0z[i]*a0z) +
                   M1*(j1x[i]*a1x + j1z[i]*a1z) +
                   M2*(j2x[i]*a2x + j2z[i]*a2z) +
                   M3*(j3x[i]*a3x + j3z[i]*a3z));
        #pragma unroll
        for (int j = 0; j <= i; ++j) {{
            float v = M0*(j0x[i]*j0x[j] + j0z[i]*j0z[j]) +
                      M1*(j1x[i]*j1x[j] + j1z[i]*j1z[j]) +
                      M2*(j2x[i]*j2x[j] + j2z[i]*j2z[j]) +
                      M3*(j3x[i]*j3x[j] + j3z[i]*j3z[j]);
            if (i >= 2 && j >= 2) {{
                if (i == 2 && j == 2) v += I0;
                if (i <= 3 && j <= 3) v += I1;
                if (i <= 4 && j <= 4) v += I2;
                v += I3;
            }}
            M[i][j] = v;
        }}
    }}
    M[3][3] += {I_ARM[0]}f; M[4][4] += {I_ARM[1]}f; M[5][5] += {I_ARM[2]}f;
    rhs[3] += TAU_S * u[0] - {B_DAMP[0]}f * x[9];
    rhs[4] += TAU_S * u[1] - {B_DAMP[1]}f * x[10];
    rhs[5] += TAU_S * u[2] - {B_DAMP[2]}f * x[11];

    const float fnh = F_S * u[3], fth = F_S * u[4];
    const float fnt = F_S * u[5], ftt = F_S * u[6];
    const float dhx =  L_HEEL*s3 + HF*c3, dhz = -L_HEEL*c3 + HF*s3;
    const float dtx = -L_TOE*s3  + HF*c3, dtz =  L_TOE*c3  + HF*s3;
    const float jhx[6] = {{1.0f, 0.0f, l1c1 + l2c2 + dhx, l1c1 + l2c2 + dhx, l2c2 + dhx, dhx}};
    const float jhz[6] = {{0.0f, 1.0f, l1s1 + l2s2 + dhz, l1s1 + l2s2 + dhz, l2s2 + dhz, dhz}};
    const float jtx[6] = {{1.0f, 0.0f, l1c1 + l2c2 + dtx, l1c1 + l2c2 + dtx, l2c2 + dtx, dtx}};
    const float jtz[6] = {{0.0f, 1.0f, l1s1 + l2s2 + dtz, l1s1 + l2s2 + dtz, l2s2 + dtz, dtz}};
    #pragma unroll
    for (int i = 0; i < 6; ++i) {{
        rhs[i] += jhx[i]*fth + jhz[i]*fnh + jtx[i]*ftt + jtz[i]*fnt;
    }}

    float L[6][6];
    #pragma unroll
    for (int i = 0; i < 6; ++i) {{
        for (int j = 0; j < i; ++j) {{
            float s = M[i][j];
            for (int k = 0; k < j; ++k) s -= L[i][k] * L[j][k];
            L[i][j] = s / L[j][j];
        }}
        float d = M[i][i];
        for (int k = 0; k < i; ++k) d -= L[i][k] * L[i][k];
        L[i][i] = sqrtf(fmaxf(d, 1e-8f));
    }}
    float y[6], qdd[6];
    #pragma unroll
    for (int i = 0; i < 6; ++i) {{
        float s = rhs[i];
        for (int k = 0; k < i; ++k) s -= L[i][k] * y[k];
        y[i] = s / L[i][i];
    }}
    #pragma unroll
    for (int i = 5; i >= 0; --i) {{
        float s = y[i];
        for (int k = i + 1; k < 6; ++k) s -= L[k][i] * qdd[k];
        qdd[i] = s / L[i][i];
    }}

    #pragma unroll
    for (int i = 0; i < 6; ++i) {{
        dx[i]     = x[6 + i];
        dx[6 + i] = qdd[i];
    }}
"""

CONTACT = f"""
    const float L1 = {L1}f, L2 = {L2}f, HF = {HF}f;
    const float L_HEEL = {L_HEEL}f, L_TOE = {L_TOE}f;
    const float L_HEAD = {L_HEAD}f, H_HEAD = {H_HEAD_MIN}f, H_KNEE = {H_KNEE_MIN}f;
    const float th0 = x[2], th1 = th0 + x[3], th2 = th1 + x[4], th3 = th2 + x[5];
    const float w0  = x[8], w1  = w0  + x[9], w2  = w1  + x[10], w3 = w2  + x[11];
    const float c0 = cosf(th0), s1 = sinf(th1), c1 = cosf(th1);
    const float s2 = sinf(th2), c2 = cosf(th2), s3 = sinf(th3), c3 = cosf(th3);

    const float z_ank = x[1] - L1*c1 - L2*c2;
    const float z_h   = z_ank - L_HEEL*s3 - HF*c3;
    const float z_t   = z_ank + L_TOE*s3  - HF*c3;
    const float dhx   =  L_HEEL*s3 + HF*c3, dhz = -L_HEEL*c3 + HF*s3;
    const float dtx   = -L_TOE*s3  + HF*c3, dtz =  L_TOE*c3  + HF*s3;
    const float vx_h  = x[6] + L1*c1*w1 + L2*c2*w2 + dhx*w3;
    const float vx_t  = x[6] + L1*c1*w1 + L2*c2*w2 + dtx*w3;
    const float vz_h  = x[7] + L1*s1*w1 + L2*s2*w2 + dhz*w3;
    const float vz_t  = x[7] + L1*s1*w1 + L2*s2*w2 + dtz*w3;
    const float z_hd  = x[1] + L_HEAD*c0 - H_HEAD;
    const float z_kn  = x[1] - L1*c1 - H_KNEE;

    g[0] = u[7]  - z_h;
    g[1] = u[8]  - z_t;
    g[2] = u[9]  - u[10] - vx_h;
    g[3] = u[11] - u[12] - vx_t;
    g[4] = u[17] - z_hd;
    g[5] = u[18] - z_kn;
    g[6] = u[19] - vz_h;
    g[7] = u[20] - vz_t;
    g[8] = u[21] - (1.0f - c0);
"""

CONTACT_JACOBIAN = f"""
    const float L1 = {L1}f, L2 = {L2}f, HF = {HF}f;
    const float L_HEEL = {L_HEEL}f, L_TOE = {L_TOE}f, L_HEAD = {L_HEAD}f;
    const float th0 = x[2], th1 = th0 + x[3], th2 = th1 + x[4], th3 = th2 + x[5];
    const float w0  = x[8], w1  = w0  + x[9], w2  = w1  + x[10], w3 = w2  + x[11];
    const float s0 = sinf(th0), s1 = sinf(th1), c1 = cosf(th1);
    const float s2 = sinf(th2), c2 = cosf(th2), s3 = sinf(th3), c3 = cosf(th3);

    const float px_arr[2] = {{-L_HEEL, L_TOE}};
    for (int j = 0; j < 2; ++j) {{
        const float px = px_arr[j];
        const float dx3  = -px*s3 + HF*c3;
        const float dz3  =  px*c3 + HF*s3;
        const float d2x3 = (-px*c3 - HF*s3) * w3;
        const float d2z3 = (-px*s3 + HF*c3) * w3;

        float* Jz = J + j * NX_BAR;
        Jz[1] = -1.0f;
        Jz[2] = -(L1*s1 + L2*s2 + dz3);
        Jz[3] = -(L1*s1 + L2*s2 + dz3);
        Jz[4] = -(L2*s2 + dz3);
        Jz[5] = -dz3;
        Jz[NX + 7 + j] = 1.0f;

        float* Jv = J + (2 + j) * NX_BAR;
        const float t1 = -L1*s1*w1, t2 = -L2*s2*w2;
        Jv[2]  = -(t1 + t2 + d2x3);
        Jv[3]  = -(t1 + t2 + d2x3);
        Jv[4]  = -(t2 + d2x3);
        Jv[5]  = -d2x3;
        Jv[6]  = -1.0f;
        Jv[8]  = -(L1*c1 + L2*c2 + dx3);
        Jv[9]  = -(L1*c1 + L2*c2 + dx3);
        Jv[10] = -(L2*c2 + dx3);
        Jv[11] = -dx3;
        Jv[NX + 9 + 2*j]  =  1.0f;
        Jv[NX + 10 + 2*j] = -1.0f;

        float* Jvn = J + (6 + j) * NX_BAR;
        const float u1 = L1*c1*w1, u2 = L2*c2*w2;
        Jvn[2]  = -(u1 + u2 + d2z3);
        Jvn[3]  = -(u1 + u2 + d2z3);
        Jvn[4]  = -(u2 + d2z3);
        Jvn[5]  = -d2z3;
        Jvn[7]  = -1.0f;
        Jvn[8]  = -(L1*s1 + L2*s2 + dz3);
        Jvn[9]  = -(L1*s1 + L2*s2 + dz3);
        Jvn[10] = -(L2*s2 + dz3);
        Jvn[11] = -dz3;
        Jvn[NX + 19 + j] = 1.0f;
    }}

    float* Jhd = J + 4 * NX_BAR;
    Jhd[1] = -1.0f;
    Jhd[2] =  L_HEAD * s0;
    Jhd[NX + 17] = 1.0f;

    float* Jkn = J + 5 * NX_BAR;
    Jkn[1] = -1.0f;
    Jkn[2] = -L1 * s1;
    Jkn[3] = -L1 * s1;
    Jkn[NX + 18] = 1.0f;

    float* Jup = J + 8 * NX_BAR;
    Jup[2] = -s0;
    Jup[NX + 21] = 1.0f;
"""


# ---------------- NumPy twins and independent Moreau contact plant ----------------
def kinematics(q):
    xh, zh, th0, q1, q2, q3 = q
    th1 = th0 + q1
    th2 = th1 + q2
    th3 = th2 + q3
    s0, c0 = np.sin(th0), np.cos(th0)
    s1, c1 = np.sin(th1), np.cos(th1)
    s2, c2 = np.sin(th2), np.cos(th2)
    s3, c3 = np.sin(th3), np.cos(th3)
    p_hip  = np.array([xh, zh])
    p_c0   = np.array([xh - C0*s0, zh + C0*c0])
    p_shld = np.array([xh - 0.40*s0, zh + 0.40*c0])
    p_neck = np.array([xh - 0.45*s0, zh + 0.45*c0])
    p_hcen = np.array([xh - 0.52*s0, zh + 0.52*c0])
    p_head = np.array([xh - L_HEAD*s0, zh + L_HEAD*c0])
    p_c1   = np.array([xh + C1*s1, zh - C1*c1])
    p_knee = np.array([xh + L1*s1, zh - L1*c1])
    p_c2   = p_knee + np.array([C2*s2, -C2*c2])
    p_ank  = p_knee + np.array([L2*s2, -L2*c2])
    p_c3   = p_ank + np.array([CF*c3 + CD*s3, CF*s3 - CD*c3])
    p_sole = p_ank + np.array([HF*s3, -HF*c3])
    p_heel = p_sole + np.array([-L_HEEL*c3, -L_HEEL*s3])
    p_toe  = p_sole + np.array([ L_TOE*c3,   L_TOE*s3])
    com    = (M0*p_c0 + M1*p_c1 + M2*p_c2 + M3*p_c3) / M_TOT
    return dict(hip=p_hip, c0=p_c0, shld=p_shld, neck=p_neck, hcen=p_hcen, head=p_head,
                c1=p_c1, knee=p_knee, c2=p_c2, ank=p_ank, c3=p_c3,
                heel=p_heel, toe=p_toe, com=com, th0=th0, th3=th3)


def dynamics_mats(q, qd):
    xh, zh, th0, q1, q2, q3 = q
    dxh, dzh, w0, dq1, dq2, dq3 = qd
    th1 = th0 + q1; w1 = w0 + dq1
    th2 = th1 + q2; w2 = w1 + dq2
    th3 = th2 + q3; w3 = w2 + dq3
    s0, c0 = np.sin(th0), np.cos(th0)
    s1, c1 = np.sin(th1), np.cos(th1)
    s2, c2 = np.sin(th2), np.cos(th2)
    s3, c3 = np.sin(th3), np.cos(th3)

    j0x = np.array([1.0, 0.0, -C0*c0, 0.0, 0.0, 0.0])
    j0z = np.array([0.0, 1.0, -C0*s0, 0.0, 0.0, 0.0])
    a0x, a0z = C0*s0*w0*w0, -C0*c0*w0*w0

    j1x = np.array([1.0, 0.0, C1*c1, C1*c1, 0.0, 0.0])
    j1z = np.array([0.0, 1.0, C1*s1, C1*s1, 0.0, 0.0])
    a1x, a1z = -C1*s1*w1*w1, C1*c1*w1*w1

    j2x = np.array([1.0, 0.0, L1*c1 + C2*c2, L1*c1 + C2*c2, C2*c2, 0.0])
    j2z = np.array([0.0, 1.0, L1*s1 + C2*s2, L1*s1 + C2*s2, C2*s2, 0.0])
    a2x = -L1*s1*w1*w1 - C2*s2*w2*w2
    a2z =  L1*c1*w1*w1 + C2*c2*w2*w2

    d3x = -CF*s3 + CD*c3; d3z = CF*c3 + CD*s3
    j3x = np.array([1.0, 0.0, L1*c1 + L2*c2 + d3x, L1*c1 + L2*c2 + d3x, L2*c2 + d3x, d3x])
    j3z = np.array([0.0, 1.0, L1*s1 + L2*s2 + d3z, L1*s1 + L2*s2 + d3z, L2*s2 + d3z, d3z])
    a3x = -L1*s1*w1*w1 - L2*s2*w2*w2 + (-CF*c3 - CD*s3)*w3*w3
    a3z =  L1*c1*w1*w1 + L2*c2*w2*w2 + (-CF*s3 + CD*c3)*w3*w3

    jw0 = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    jw1 = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0])
    jw2 = np.array([0.0, 0.0, 1.0, 1.0, 1.0, 0.0])
    jw3 = np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0])

    M = (M0*(np.outer(j0x, j0x) + np.outer(j0z, j0z)) + I0*np.outer(jw0, jw0) +
         M1*(np.outer(j1x, j1x) + np.outer(j1z, j1z)) + I1*np.outer(jw1, jw1) +
         M2*(np.outer(j2x, j2x) + np.outer(j2z, j2z)) + I2*np.outer(jw2, jw2) +
         M3*(np.outer(j3x, j3x) + np.outer(j3z, j3z)) + I3*np.outer(jw3, jw3))
    M[3, 3] += I_ARM[0]; M[4, 4] += I_ARM[1]; M[5, 5] += I_ARM[2]

    Cg = (M0*(j0x*a0x + j0z*(a0z + G)) +
          M1*(j1x*a1x + j1z*(a1z + G)) +
          M2*(j2x*a2x + j2z*(a2z + G)) +
          M3*(j3x*a3x + j3z*(a3z + G)))
    Cg[3] += B_DAMP[0]*qd[3]; Cg[4] += B_DAMP[1]*qd[4]; Cg[5] += B_DAMP[2]*qd[5]

    def pt_jac(px3):
        dx3 = -px3*s3 + HF*c3; dz3 = px3*c3 + HF*s3
        return np.array([
            [1.0, 0.0, L1*c1 + L2*c2 + dx3, L1*c1 + L2*c2 + dx3, L2*c2 + dx3, dx3],
            [0.0, 1.0, L1*s1 + L2*s2 + dz3, L1*s1 + L2*s2 + dz3, L2*s2 + dz3, dz3],
        ])

    return M, Cg, pt_jac(-L_HEEL), pt_jac(L_TOE)


def compute_standing_equilibrium(q2_stand=-0.32):
    """Exact upright standing pose with flat feet on z=0 and 50/50 heel-toe load split."""
    mid_foot = 0.5 * (L_TOE - L_HEEL)
    lo, hi = -0.5, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        k = kinematics([0.0, 0.7, 0.0, mid, q2_stand, -(mid + q2_stand)])
        if (k["com"][0] - k["ank"][0]) > mid_foot:
            lo = mid
        else:
            hi = mid
    q1 = 0.5 * (lo + hi)
    q3 = -(q1 + q2_stand)
    k0 = kinematics([0.0, 0.0, 0.0, q1, q2_stand, q3])
    q_stand = np.array([-k0["ank"][0], -k0["heel"][1], 0.0, q1, q2_stand, q3], dtype=np.float64)
    M, Cg, Jh, Jt = dynamics_mats(q_stand, np.zeros(6))
    fn_h, fn_t = np.linalg.solve([[1.0, 1.0], [Jh[1, 2], Jt[1, 2]]], [Cg[1], Cg[2]])
    tau_eq = Cg[3:6] - Jh[1, 3:6]*fn_h - Jt[1, 3:6]*fn_t
    return q_stand, tau_eq, float(fn_h), float(fn_t)


Q_STAND, TAU_EQ, FN_H_EQ, FN_T_EQ = compute_standing_equilibrium()

# Per-flip settings: pitch direction (+1 backflip, -1 frontflip), step, stage pitch weight. Each flip
# lands 40 cm in the direction it rotates (behind for a backflip, ahead for a frontflip).
FLIPS = {
    "back":  dict(sign=+1.0, dt=0.016, w_pitch=0.05, label="Backflip"),
    "front": dict(sign=-1.0, dt=0.014, w_pitch=0.40, label="Frontflip"),
}
X_LAND = 0.40   # landing distance from the start mark (m)


def standing_u(q_ref):
    k = kinematics(q_ref)
    u = np.zeros(NU, dtype=np.float64)
    u[0:3] = TAU_EQ / TAU_SCALE
    u[3] = FN_H_EQ / F_SCALE
    u[5] = FN_T_EQ / F_SCALE
    u[IS_H - NX] = max(0.0, k["heel"][1])
    u[IS_T - NX] = max(0.0, k["toe"][1])
    u[ICP_H - NX] = MU * u[3]
    u[ICM_H - NX] = MU * u[3]
    u[ICP_T - NX] = MU * u[5]
    u[ICM_T - NX] = MU * u[5]
    u[IS_HEAD - NX] = max(0.0, k["head"][1] - H_HEAD_MIN)
    u[IS_KNEE - NX] = max(0.0, k["knee"][1] - H_KNEE_MIN)
    return u


class Plant:
    """Independent 6-DOF Unitree G1 rigid-body simulator using velocity-level Moreau time-stepping
    with regularized 4x4 Delassus block-PGS Coulomb contact (simultaneous heel+toe stick/slide/
    release and inelastic impacts)."""

    def __init__(self, s0, checks=True):
        self.s = s0.copy().astype(np.float64)
        self.checks = checks
        self.failed = None
        self.events = []
        kin = kinematics(self.s[:6])
        self.in_contact = [kin["heel"][1] <= 1e-3, kin["toe"][1] <= 1e-3]
        self.F = np.zeros((2, 2), dtype=np.float64)  # [[ft_h, fn_h], [ft_t, fn_t]] in N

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
        F_avg = np.zeros((2, 2), dtype=np.float64)
        for i in range(sub):
            ti = t + i * h
            q, qd = self.s[:6], self.s[6:]
            kin = kinematics(q)
            M, Cg, Jh, Jt = dynamics_mats(q, qd)
            Minv = np.linalg.inv(M)

            tau_tot = tau.copy()
            for idx in range(3):
                q_j, dq_j = q[3 + idx], qd[3 + idx]
                if q_j < Q_MIN[idx]:
                    tau_tot[idx] += 800.0 * (Q_MIN[idx] - q_j) - 10.0 * dq_j
                elif q_j > Q_MAX[idx]:
                    tau_tot[idx] += 800.0 * (Q_MAX[idx] - q_j) - 10.0 * dq_j

            rhs = -Cg.copy()
            rhs[3:6] += tau_tot
            qd_free = qd + h * (Minv @ rhs)

            pts_z = [kin["heel"][1], kin["toe"][1]]
            Js = [Jh, Jt]
            active = [j for j in range(2) if pts_z[j] <= 2e-3 or (pts_z[j] + h * float(Js[j][1] @ qd_free) <= 0.0)]

            F_pts = np.zeros((2, 2), dtype=np.float64)
            if active:
                J = np.vstack([Js[j] for j in active])
                W = J @ Minv @ J.T
                b = np.zeros(2 * len(active), dtype=np.float64)
                for k_idx, j in enumerate(active):
                    v_free = Js[j] @ qd_free
                    gap_bias = (0.3 * pts_z[j] / h) if pts_z[j] < 0.0 else (pts_z[j] / h)
                    b[2 * k_idx] = v_free[0]
                    b[2 * k_idx + 1] = v_free[1] + gap_bias
                P = self._solve_pgs(W, b)
                qd_new = qd_free + Minv @ (J.T @ P)
                for k_idx, j in enumerate(active):
                    F_pts[j, 0] = P[2 * k_idx] / h
                    F_pts[j, 1] = P[2 * k_idx + 1] / h
                for j in range(2):
                    if j in active and F_pts[j, 1] > 1.0:
                        if not self.in_contact[j]:
                            self.in_contact[j] = True
                            self.events.append((round(ti, 3), "touchdown", ("heel", "toe")[j]))
                    elif self.in_contact[j] and (j not in active or F_pts[j, 1] <= 1.0):
                        self.in_contact[j] = False
                        self.events.append((round(ti, 3), "liftoff", ("heel", "toe")[j]))
            else:
                qd_new = qd_free
                for j in range(2):
                    if self.in_contact[j]:
                        self.in_contact[j] = False
                        self.events.append((round(ti, 3), "liftoff", ("heel", "toe")[j]))

            q_new = q + h * qd_new
            self.s[:6] = q_new
            self.s[6:] = qd_new
            F_avg += F_pts

            if self.checks and self.failed is None:
                k_now = kinematics(q_new)
                if k_now["head"][1] <= 0.02:
                    self.failed = f"head hit the ground at t = {ti:.2f} s"
                elif k_now["hip"][1] <= 0.05:
                    self.failed = f"pelvis hit the ground at t = {ti:.2f} s"
                elif k_now["knee"][1] <= 0.0:
                    self.failed = f"knee hit the ground at t = {ti:.2f} s"

        self.F = F_avg / sub
        return self.s


# ---------------- contact-implicit MPC solver ----------------
def contact_constraints():
    C = np.zeros((4, NX + NU), np.float32)
    C[0, [ICP_H, IFN_H, IFT_H]] = [1.0, -MU, -1.0]
    C[1, [ICM_H, IFN_H, IFT_H]] = [1.0, -MU,  1.0]
    C[2, [ICP_T, IFN_T, IFT_T]] = [1.0, -MU, -1.0]
    C[3, [ICM_T, IFN_T, IFT_T]] = [1.0, -MU,  1.0]

    return [
        cuda_mpc.Box(),
        cuda_mpc.NonlinearEquality(rows=9, g_body=CONTACT, jacobian_body=CONTACT_JACOBIAN),
        cuda_mpc.AffineEquality(C=C, d=np.zeros(4, dtype=np.float32)),
        cuda_mpc.Complementarity(ia=IS_H, ib=IFN_H),
        cuda_mpc.Complementarity(ia=IS_T, ib=IFN_T),
        cuda_mpc.Complementarity(ia=IVP_H, ib=ICP_H),
        cuda_mpc.Complementarity(ia=IVM_H, ib=ICM_H),
        cuda_mpc.Complementarity(ia=IVP_T, ib=ICP_T),
        cuda_mpc.Complementarity(ia=IVM_T, ib=ICM_T),
        cuda_mpc.VanishingQuadratic(is_idx=IFN_H, indices=[IVN_H], radius=0.05),
        cuda_mpc.VanishingQuadratic(is_idx=IFN_T, indices=[IVN_T], radius=0.05),
        cuda_mpc.VanishingQuadratic(is_idx=IFN_H, indices=[IU_UP], radius=0.20),
        cuda_mpc.VanishingQuadratic(is_idx=IFN_T, indices=[IU_UP], radius=0.20),
    ]


def goal_pose(flip):
    q_goal = Q_STAND.copy()
    q_goal[0] -= FLIPS[flip]["sign"] * X_LAND
    q_goal[2] = FLIPS[flip]["sign"] * 2.0 * np.pi
    return q_goal


def run_unitree_g1_flip(flip: str = "back", steps: int = 260, N: int = 90, sqp: int = 10,
                        admm: int = 180, checks: bool = True, sqp_tol: float = 5e-3):
    cfg = FLIPS[flip]
    dt = cfg["dt"]
    model = cuda_mpc.ModelSpec(
        name="PyUnitreeG1Flip",
        nx=NX, nu=NU, nu_ctrl=NU_CTRL,
        dynamics_body=DYNAMICS,
        jacobian_body=None,
        exact_rk4_jacobian=True,
        use_preconditioning=False,
    )
    constraints = contact_constraints()
    solver = cuda_mpc.compile_solver(model, N=N, constraints=constraints, verbose=True)
    # Unified options on every step (including the cold start at k = 0)
    solver.set_options(
        sqp_iterations=sqp, admm_iterations=admm, dt=dt,
        exit_tol=1e-2, rel_tol=1e-2, sqp_tol=sqp_tol,
        initial_guess="hold_state",
    )

    big = 1e7
    tau_u = TAU_LIM / TAU_SCALE
    Q = (
        [0.1, 0.1, cfg["w_pitch"], 0.1, 0.1, 0.10, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02]
        + [0.05, 0.05, 0.05, 0.30, 0.01, 0.30, 0.01]
        + [0.0, 0.0, 0.05, 0.05, 0.05, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    )
    Q_terminal = (
        [80.0, 150.0, 1400.0, 150.0, 150.0, 150.0, 25.0, 25.0, 60.0, 10.0, 10.0, 10.0]
        + [0.5, 0.5, 0.5, 5.0, 0.5, 5.0, 0.5]
        + [400.0, 400.0, 10.0, 10.0, 10.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0, 10.0, 0.0]
    )
    x_min = (
        [-3.0, 0.22, -big, Q_MIN[0], Q_MIN[1], Q_MIN[2], -8.0, -8.0, -25.0, -25.0, -25.0, -25.0]
        + [-tau_u[0], -tau_u[1], -tau_u[2], 0.0, -FN_MAX_BW, 0.0, -FN_MAX_BW]
        + [0.0] * 12 + [-big, -big, 0.0]
    )
    x_max = (
        [ 3.0, 2.50,  big, Q_MAX[0], Q_MAX[1], Q_MAX[2],  8.0,  8.0,  25.0,  25.0,  25.0,  25.0]
        + [ tau_u[0],  tau_u[1],  tau_u[2], FN_MAX_BW, FN_MAX_BW, FN_MAX_BW, FN_MAX_BW]
        + [big] * 15
    )
    # Mass-matrix-balanced ADMM metric weights (inversely tapered along distal leg inertia)
    rho_x = [600.0, 600.0, 600.0, 400.0, 300.0, 150.0, 120.0, 120.0, 90.0, 35.0, 18.0, 6.0]
    rho_u = (
        [12.0, 12.0, 12.0, 20.0, 20.0, 20.0, 20.0]
        + [750.0, 750.0, 50.0, 50.0, 50.0, 50.0, 20.0, 20.0, 20.0, 20.0, 750.0, 750.0, 50.0, 50.0, 400.0]
    )
    Wdu = [0.02] * 7 + [0.0] * 15

    solver.set_cost_and_bounds(
        Q=Q, Q_terminal=Q_terminal, x_min=x_min, x_max=x_max,
        rho_x=rho_x, rho_u=rho_u, Wdu=Wdu, nominal_dt=dt,
    )
    solver.set_constraint_params(constraints)

    q_goal = goal_pose(flip)
    x_ref = np.concatenate([q_goal, np.zeros(6)])
    u_ref = standing_u(q_goal)
    solver.set_reference(np.concatenate([x_ref, u_ref]).tolist())

    x0 = np.concatenate([Q_STAND, np.zeros(6)])
    u0 = standing_u(Q_STAND)
    plant = Plant(x0, checks=checks)

    times, states, torques, forces, horizons, freqs, statuses = [], [], [], [], [], [], []
    u_prev = u0.copy()
    for k in range(steps):
        _, st = solver.solve(plant.s.copy(), u_prev)
        traj = solver.predicted_trajectory().astype(np.float64)
        u = traj[1, NX:].copy()
        tau_cmd = np.clip(u[0:3] * TAU_SCALE, -TAU_LIM, TAU_LIM)

        times.append(k * dt)
        states.append(plant.s.copy())
        torques.append(tau_cmd)
        horizons.append(traj[:, :NX].copy())
        freqs.append(st["freq_hz"])
        statuses.append(st["status"])

        plant.step(tau_cmd, dt, k * dt)
        forces.append(plant.F.copy())  # shape (2, 2): [[ft_h, fn_h], [ft_t, fn_t]] in N
        u_prev = u

        if plant.failed or not np.all(np.isfinite(plant.s)):
            break

    times = np.array(times)
    states = np.array(states)
    torques = np.array(torques)
    forces = np.array(forces)
    freqs = np.array(freqs)

    zf_min = [min(kinematics(x[:6])["heel"][1], kinematics(x[:6])["toe"][1]) for x in states]
    z_hd = [kinematics(x[:6])["head"][1] for x in states]
    kin_end = kinematics(plant.s[:6])
    flip_err = float(abs(np.degrees(plant.s[2]) - 360.0 * cfg["sign"]))
    pos_err = float(abs(plant.s[0] - q_goal[0]))
    final_spd = float(np.linalg.norm(plant.s[6:]))
    p99_ms, max_ms = tail_solve_ms(freq_hz=freqs)
    print(
        f"[py unitree g1 {flip}flip] steps={len(times)} | med_freq={median_solve_hz(freq_hz=freqs):.1f} Hz | "
        f"p99={p99_ms:.2f} ms max={max_ms:.2f} ms | {status_summary(statuses)} | "
        f"zf_peak={max(zf_min):.2f} m hd_min={min(z_hd):.2f} m | "
        f"pos_err={pos_err:.3f} m flip_err={flip_err:.2f} deg "
        f"zf_end=({kin_end['heel'][1]:.3f},{kin_end['toe'][1]:.3f}) m spd={final_spd:.3f}"
    )

    if checks:
        assert plant.failed is None, plant.failed
        assert max(zf_min) > 0.50, f"insufficient jump clearance ({max(zf_min):.2f} m)"
        assert pos_err < 0.05, f"missed landing target by {pos_err:.3f} m"
        assert flip_err < 4.5, f"did not complete the {flip}flip ({np.degrees(plant.s[2]):.1f} deg)"
        assert kin_end["heel"][1] < 0.01 and kin_end["toe"][1] < 0.01, (
            f"feet not flat on landing: heel={kin_end['heel'][1]:.3f}, toe={kin_end['toe'][1]:.3f}"
        )
        assert final_spd < 0.25, f"robot not settled at rest (spd={final_spd:.3f})"

    return flip, times, states, torques, forces, horizons, freqs, N


# ---------------- Unitree G1 humanoid animation ----------------
def _tapered_link(p0, p1, w0, w1):
    """Return 4-corner tapered capsule/plate polygon along segment p0 -> p1."""
    d = p1 - p0
    L = float(np.hypot(d[0], d[1]))
    if L < 1e-6:
        return np.array([p0, p0, p0, p0])
    n = np.array([-d[1] / L, d[0] / L])
    return np.array([p0 + w0 * n, p1 + w1 * n, p1 - w1 * n, p0 - w0 * n])


def _arrow_poly(origin, vec, shaft_w=0.009, head_w=0.024, head_l=0.042):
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


def _hand_poly(p_wrist, p_hand, r):
    """Forearm end and a round hand of radius r centered at p_hand."""
    d = p_hand - p_wrist
    a = np.arctan2(d[1], d[0]) + np.linspace(-0.6 * np.pi, 0.6 * np.pi, 15)
    n = np.array([-d[1], d[0]]) / np.hypot(d[0], d[1])
    arc = p_hand + r * np.column_stack([np.cos(a), np.sin(a)])
    return np.vstack([p_wrist - 0.6 * r * n, arc, p_wrist + 0.6 * r * n])


def _g1_visual_parts(kin):
    """Build detailed side-profile Unitree G1 geometry from exact 6-DOF kinematics."""
    th0, th3 = kin["th0"], kin["th3"]
    u_up = np.array([-np.sin(th0), np.cos(th0)])
    u_fw = np.array([ np.cos(th0), np.sin(th0)])
    hip = kin["hip"]

    def tw(fwd, up):
        return hip + fwd * u_fw + up * u_up

    # Sculpted pelvis / waist dark core
    pelvis_poly = np.array([
        tw(-0.062, -0.028), tw( 0.068, -0.025), tw( 0.062,  0.095), tw(-0.064,  0.095),
    ])
    # Rear battery backpack
    pack_poly = np.array([
        tw(-0.108,  0.115), tw(-0.058,  0.110), tw(-0.052,  0.345), tw(-0.102,  0.330),
    ])
    # Brushed titanium-silver armored chest carapace (iconic G1 tapered chest)
    chest_poly = np.array([
        tw(-0.064,  0.088), tw( 0.064,  0.088), tw( 0.094,  0.220),
        tw( 0.084,  0.375), tw( 0.032,  0.415), tw(-0.056,  0.408), tw(-0.072,  0.235),
    ])
    # Dark chest accent panel + glowing cyan LED bar
    chest_panel = np.array([
        tw( 0.028,  0.140), tw( 0.082,  0.215), tw( 0.074,  0.345), tw( 0.022,  0.355),
    ])
    chest_led = np.array([tw(0.068, 0.220), tw(0.063, 0.320)])

    # Neck collar + iconic Unitree G1 helmet (titanium rear shell + obsidian face dome + cyan LiDAR bar)
    neck_poly = np.array([
        tw(-0.024, 0.402), tw(0.030, 0.402), tw(0.026, 0.468), tw(-0.022, 0.468),
    ])
    ang = np.linspace(0.0, 2.0 * np.pi, 28, endpoint=False)
    head_shell = np.array([tw(0.008 + 0.070 * np.cos(a), 0.518 + 0.066 * np.sin(a)) for a in ang])
    # Glossy dark front face dome (right half of helmet)
    a_face = np.linspace(-0.48 * np.pi, 0.48 * np.pi, 16)
    face_dome = np.vstack([
        [tw(0.022, 0.458)],
        [tw(0.014 + 0.068 * np.cos(a), 0.518 + 0.062 * np.sin(a)) for a in a_face],
        [tw(0.022, 0.576)],
    ])
    visor_led = np.array([tw(0.066, 0.538), tw(0.078, 0.520), tw(0.068, 0.500)])

    # Sculpted tucked humanoid arm (rigidly attached to torso frame — honest to lumped upper body)
    p_shld = tw(-0.004, 0.352)
    p_elb  = tw(-0.052, 0.184)
    p_hand = tw( 0.180, 0.104)
    p_wrst = p_elb + 0.80 * (p_hand - p_elb)
    uarm_poly = _tapered_link(p_shld, p_elb, 0.028, 0.022)
    farm_poly = _tapered_link(p_elb, p_wrst, 0.021, 0.016)
    hand_poly = _hand_poly(p_wrst, p_hand, 0.030)

    # Sculpted legs (thigh & shin metallic armor + inner dark frame + articulated boot)
    p_knee, p_ank, p_heel, p_toe = kin["knee"], kin["ank"], kin["heel"], kin["toe"]
    thigh_outer = _tapered_link(hip, p_knee, 0.044, 0.030)
    thigh_inner = _tapered_link(hip, p_knee, 0.022, 0.015)
    shin_outer  = _tapered_link(p_knee, p_ank, 0.030, 0.021)
    shin_inner  = _tapered_link(p_knee, p_ank, 0.015, 0.010)

    # Sculpted boot polygon aligned with foot frame (f_fw, f_up)
    f_fw = np.array([ np.cos(th3), np.sin(th3)])
    f_up = np.array([-np.sin(th3), np.cos(th3)])
    p_sole = p_ank - HF * f_up
    boot_poly = np.array([
        p_heel,
        p_toe,
        p_toe + 0.022 * f_up - 0.010 * f_fw,
        p_sole + 0.048 * f_up + 0.026 * f_fw,
        p_sole + 0.052 * f_up - 0.026 * f_fw,
        p_heel + 0.028 * f_up,
    ])
    sole_line = np.array([p_heel, p_toe])

    return dict(
        pelvis=pelvis_poly, pack=pack_poly, chest=chest_poly, chest_panel=chest_panel,
        chest_led=chest_led, neck=neck_poly, head=head_shell, face=face_dome, visor=visor_led,
        uarm=uarm_poly, farm=farm_poly, hand=hand_poly,
        shld=p_shld, elb=p_elb,
        thigh_o=thigh_outer, thigh_i=thigh_inner, shin_o=shin_outer, shin_i=shin_inner,
        boot=boot_poly, sole=sole_line,
    )


def render_gif(gif_path, flip, times, states, torques, forces, horizons, freqs, N, show=False):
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
    cfg = FLIPS[flip]
    th_tgt = 360.0 * cfg["sign"]
    xh, zh, th = states[:, 0], states[:, 1], states[:, 2]
    th_deg = np.degrees(th)
    kins = [kinematics(s[:6]) for s in states]
    z_head = np.array([k["head"][1] for k in kins])
    fn_h, fn_t = forces[:, 0, 1], forces[:, 1, 1]

    x_pts = np.concatenate([xh, [k["head"][0] for k in kins], [k["toe"][0] for k in kins],
                            [k["heel"][0] for k in kins]])
    z_pts = np.concatenate([zh, z_head, [k["toe"][1] for k in kins], [k["heel"][1] for k in kins]])
    z_lo = -0.10
    z_hi = float(np.max(z_pts)) + 0.24
    x_c = 0.5 * (float(np.min(x_pts)) + float(np.max(x_pts)))

    plt.style.use("seaborn-v0_8-whitegrid")
    fig = plt.figure(figsize=(15, 8.4), dpi=95)
    gs = gridspec.GridSpec(5, 2, width_ratios=[1.85, 1.0], wspace=0.22, hspace=0.48,
                           left=0.05, right=0.98, top=0.94, bottom=0.07)

    # Left: side view of the Unitree G1 humanoid
    ax = fig.add_subplot(gs[:, 0])
    ax.set_aspect("equal")
    ax.set_facecolor("#f8fafc")
    ax.grid(True, linestyle="--", linewidth=1.0, alpha=0.45, color="#cbd5e1")
    ax.set_title(f"CUDA MPC (Python): Unitree G1 Standing {cfg['label']} ({th_tgt:+.0f}°)",
                 fontsize=14, fontweight="bold", pad=10, color="#0f172a")
    ax.set_xlabel("X Position [m]", fontsize=12, color="#1e293b")
    ax.set_ylabel("Z Position [m]", fontsize=12, color="#1e293b")

    box = ax.get_position()
    aspect = box.width * fig.get_figwidth() / (box.height * fig.get_figheight())
    half = max(0.5 * (z_hi - z_lo) * aspect, 0.5 * (float(np.max(x_pts)) - float(np.min(x_pts))) + 0.35)
    z_hi = max(z_hi, z_lo + 2.0 * half / aspect)
    ax.set_xlim(x_c - half, x_c + half)
    ax.set_ylim(z_lo, z_hi)

    # Clean lab floor with subtle depth band & distance ticks
    ax.axhspan(z_lo, 0.0, color="#e2e8f0", alpha=0.95, zorder=0)
    ax.axhspan(-0.018, 0.0, color="#cbd5e1", alpha=0.9, zorder=0.5)
    ax.axhline(0.0, color="#334155", lw=2.4, zorder=1.0)
    for xm in np.arange(-1.6, 1.61, 0.2):
        ax.plot([xm, xm], [-0.016, 0.0], color="#64748b", lw=1.0, alpha=0.7, zorder=1.1)

    # Faint Start Pose (slate) at x = 0 and Target Pose (green) at the landing mark
    sk = kinematics(Q_STAND)
    sp = _g1_visual_parts(sk)
    for key in ("chest", "pelvis", "head", "thigh_o", "shin_o", "boot"):
        lbl = "Start Pose" if key == "chest" else None
        ax.add_patch(Polygon(sp[key], closed=True, facecolor="#94a3b8", edgecolor="#64748b",
                             lw=0.9, ls="--", alpha=0.14, zorder=1.15, label=lbl))
    tk = kinematics(goal_pose(flip))
    tp = _g1_visual_parts(tk)
    for key in ("chest", "pelvis", "head", "thigh_o", "shin_o", "boot"):
        lbl = "Target Pose" if key == "chest" else None
        ax.add_patch(Polygon(tp[key], closed=True, facecolor="#22c55e", edgecolor="#16a34a",
                             lw=1.1, alpha=0.15, zorder=1.2, label=lbl))
    ax.plot([tk["heel"][0] - 0.03, tk["toe"][0] + 0.03], [0.0, 0.0],
            color="#16a34a", lw=4.2, solid_capstyle="round", alpha=0.85, zorder=1.4)

    # Dynamic soft ground shadow directly beneath CoM (fades & shrinks with jump height)
    shadow = Ellipse((kins[0]["com"][0], -0.004), width=0.28, height=0.022,
                     facecolor="#0f172a", edgecolor="none", alpha=0.22, zorder=1.3)
    ax.add_patch(shadow)

    # History & predicted hip path + subtle fading predicted robot ghosts
    history_line, = ax.plot([], [], color="#475569", lw=2.0, alpha=0.50, zorder=2.0, label="Hip History")
    hor_hip, = ax.plot([], [], color="#0ea5e9", ls="--", lw=1.9, alpha=0.75, zorder=2.4,
                       label="Predicted Hip Path")
    n_pred = 4
    pred_alphas = np.linspace(0.24, 0.06, n_pred)
    ghost_rgb = np.array([0x33 / 255.0, 0x41 / 255.0, 0x55 / 255.0])
    ghost_rgba = np.column_stack([np.tile(ghost_rgb, (4 * n_pred, 1)), np.repeat(pred_alphas, 4)])
    ghost_head_rgba = np.column_stack([np.tile(ghost_rgb, (n_pred, 1)), pred_alphas * 1.15])
    pred_ghosts = LineCollection([], linewidths=1.8, capstyle="round", colors=ghost_rgba,
                                 zorder=2.1, label="Predicted Poses")
    ax.add_collection(pred_ghosts)
    pred_heads = ax.scatter([], [], s=34, edgecolors="none", zorder=2.2)
    hz_steps = max(10, int(round(0.80 / max(times[1] - times[0], 1e-3)))) if n > 1 else 10

    # --- Unitree G1 layered 2.5D industrial-robotics patches ---
    # 1. Background (far) leg + far arm for unmistakable bipedal depth
    far_off = np.array([-0.016, 0.007])
    z_dummy = np.zeros((3, 2))
    far_thigh = Polygon(z_dummy, closed=True, facecolor="#475569", edgecolor="#1e293b", lw=1.2, zorder=3.0)
    far_shin  = Polygon(z_dummy, closed=True, facecolor="#475569", edgecolor="#1e293b", lw=1.2, zorder=3.1)
    far_boot  = Polygon(z_dummy, closed=True, facecolor="#334155", edgecolor="#0f172a", lw=1.2, zorder=3.2)
    far_uarm  = Polygon(z_dummy, closed=True, facecolor="#475569", edgecolor="#1e293b", lw=1.0, zorder=3.3)
    far_farm  = Polygon(z_dummy, closed=True, facecolor="#475569", edgecolor="#1e293b", lw=1.0, zorder=3.3)

    # 2. Torso chassis, backpack, titanium armor carapace, head & glowing cyan visor
    pack_p   = Polygon(z_dummy, closed=True, facecolor="#334155", edgecolor="#0f172a", lw=1.4, zorder=4.0)
    pelvis_p = Polygon(z_dummy, closed=True, facecolor="#1e293b", edgecolor="#0f172a", lw=1.4, zorder=4.2)
    neck_p   = Polygon(z_dummy, closed=True, facecolor="#334155", edgecolor="#0f172a", lw=1.2, zorder=4.3)
    chest_p  = Polygon(z_dummy, closed=True, facecolor="#e2e8f0", edgecolor="#1e293b", lw=1.7,
                       zorder=4.5, label="Unitree G1")
    panel_p  = Polygon(z_dummy, closed=True, facecolor="#1e293b", edgecolor="#334155", lw=1.0, zorder=4.6)
    head_p   = Polygon(z_dummy, closed=True, facecolor="#cbd5e1", edgecolor="#1e293b", lw=1.6, zorder=4.8)
    face_p   = Polygon(z_dummy, closed=True, facecolor="#0f172a", edgecolor="#1e293b", lw=1.2, zorder=4.9)

    # 3. Foreground (near) leg: titanium armor plates + dark structural core + boot
    thigh_op = Polygon(z_dummy, closed=True, facecolor="#e2e8f0", edgecolor="#1e293b", lw=1.6, zorder=5.2)
    thigh_ip = Polygon(z_dummy, closed=True, facecolor="#334155", edgecolor="none",    lw=0.0, zorder=5.3)
    shin_op  = Polygon(z_dummy, closed=True, facecolor="#cbd5e1", edgecolor="#1e293b", lw=1.6, zorder=5.4)
    shin_ip  = Polygon(z_dummy, closed=True, facecolor="#334155", edgecolor="none",    lw=0.0, zorder=5.5)
    boot_p   = Polygon(z_dummy, closed=True, facecolor="#1e293b", edgecolor="#0f172a", lw=1.6, zorder=5.6)

    # 4. Foreground (near) sculpted arm
    uarm_p   = Polygon(z_dummy, closed=True, facecolor="#cbd5e1", edgecolor="#1e293b", lw=1.4, zorder=5.8)
    farm_p   = Polygon(z_dummy, closed=True, facecolor="#94a3b8", edgecolor="#1e293b", lw=1.3, zorder=5.9)
    hand_p   = Polygon(z_dummy, closed=True, facecolor="#475569", edgecolor="#0f172a", lw=1.1, zorder=6.0)

    # 5. Ground reaction force filled arrow polygons (blue = heel, magenta = toe)
    grf_hp   = Polygon(z_dummy, closed=True, facecolor="#2563eb", edgecolor="#1d4ed8", lw=0.8, alpha=0.88, zorder=6.6)
    grf_tp   = Polygon(z_dummy, closed=True, facecolor="#e11d48", edgecolor="#be123c", lw=0.8, alpha=0.88, zorder=6.6)

    for patch in (far_thigh, far_shin, far_boot, far_uarm, far_farm,
                  pack_p, pelvis_p, neck_p, chest_p, panel_p, head_p, face_p,
                  thigh_op, thigh_ip, shin_op, shin_ip, boot_p,
                  uarm_p, farm_p, hand_p, grf_hp, grf_tp):
        ax.add_patch(patch)

    # Glowing cyan visor & chest status LEDs + rubber sole accent
    chest_led_ln, = ax.plot([], [], color="#00d4ff", lw=2.4, solid_capstyle="round", zorder=4.7)
    visor_ln,     = ax.plot([], [], color="#00e5ff", lw=3.0, solid_capstyle="round", zorder=5.1)
    sole_ln,      = ax.plot([], [], color="#0f172a", lw=3.6, solid_capstyle="round", zorder=5.7)

    # Rotary actuator housings (outer metallic ring + inner dark stator + cyan/silver hub)
    act_outer, = ax.plot([], [], "o", color="#1e293b", ms=11.0, markeredgecolor="#e2e8f0",
                         markeredgewidth=1.4, zorder=6.2)
    act_inner, = ax.plot([], [], "o", color="#38bdf8", ms=4.0, zorder=6.3)
    arm_joints, = ax.plot([], [], "o", color="#1e293b", ms=7.2, markeredgecolor="#e2e8f0",
                          markeredgewidth=1.1, zorder=6.1)

    heel_pt, = ax.plot([], [], "o", color="#3b82f6", ms=7.5, markeredgecolor="#0f172a",
                       markeredgewidth=1.2, zorder=7.0, label="Heel Contact")
    toe_pt,  = ax.plot([], [], "o", color="#f43f5e", ms=7.5, markeredgecolor="#0f172a",
                       markeredgewidth=1.2, zorder=7.0, label="Toe Contact")
    grf_scale = 0.00024   # 1000 N -> 0.24 m arrow

    hud = ax.text(
        0.03, 0.96, "", transform=ax.transAxes, fontsize=10.8, fontweight="bold",
        horizontalalignment="left", verticalalignment="top", zorder=100, color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#334155", alpha=0.95),
    )
    ax.legend(loc="upper right", fontsize=9.0, frameon=True,
              facecolor="#ffffff", edgecolor="#334155", framealpha=0.96).set_zorder(99)

    # Right: 5 stacked telemetry subplots
    ax_p = fig.add_subplot(gs[0, 1])
    ax_a = fig.add_subplot(gs[1, 1], sharex=ax_p)
    ax_u = fig.add_subplot(gs[2, 1], sharex=ax_p)
    ax_f = fig.add_subplot(gs[3, 1], sharex=ax_p)
    ax_q = fig.add_subplot(gs[4, 1], sharex=ax_p)

    ax_p.set_title(f"States, Controls & Solver Frequency (N = {N})", fontsize=13, fontweight="bold", color="#0f172a")
    for a_ax, series in ((ax_p, (zh, z_head)), (ax_a, (th_deg,)),
                         (ax_u, (torques[:, 0], torques[:, 1], torques[:, 2])), (ax_q, (freqs,))):
        for d in series:
            a_ax.plot(times, d, lw=1.3, color="#94a3b8", alpha=0.35)
    for d in (fn_h, fn_t):
        ax_f.step(times, d, where="post", lw=1.3, color="#94a3b8", alpha=0.35)

    ax_p.axhline(Q_STAND[1], color="#334155", ls="--", lw=1.1, alpha=0.45)
    ax_a.axhline(th_tgt, color="#334155", ls="--", lw=1.2, alpha=0.55, label=f"Target ({th_tgt:+.0f}°)")
    ax_u.axhline(0.0, color="#334155", ls="-", lw=0.8, alpha=0.25)
    ax_u.axhline( TAU_LIM[1], color="#ef4444", ls="--", lw=1.1, alpha=0.5, label="±278 N·m")
    ax_u.axhline(-TAU_LIM[1], color="#ef4444", ls="--", lw=1.1, alpha=0.5)

    def pad_lim(a_ax, d, p=0.12, r_min=0.05):
        lo, hi = float(np.min(d)), float(np.max(d))
        r = max(hi - lo, r_min)
        a_ax.set_ylim(lo - p * r, hi + p * r)

    pad_lim(ax_p, np.concatenate([zh, z_head]), r_min=0.4)
    pad_lim(ax_a, np.concatenate([th_deg, [0.0, th_tgt]]), r_min=20.0)
    ax_u.set_ylim(-1.14 * TAU_LIM[1], 1.14 * TAU_LIM[1])
    pad_lim(ax_f, np.concatenate([fn_h, fn_t]), r_min=100.0)
    pad_lim(ax_q, freqs[1:] if n > 1 else freqs, 0.2, r_min=20.0)

    for a_ax, lbl in [(ax_p, "height [m]"), (ax_a, "pitch [deg]"), (ax_u, "torque [N·m]"),
                      (ax_f, "GRF Fn [N]"), (ax_q, "Freq [Hz]")]:
        a_ax.set_ylabel(lbl, fontsize=10.5, color="#1e293b")
        a_ax.set_xlim(0, t_max)
        a_ax.grid(True, ls="-", lw=0.9, alpha=0.35, color="#cbd5e1")
    ax_q.set_xlabel("Time [s]", fontsize=11, color="#1e293b")

    def live(a_ax, color, label=None, step=False):
        ln, = a_ax.plot([], [], lw=2.2 if not step else 1.9, color=color, label=label,
                        drawstyle="steps-post" if step else "default")
        pt, = a_ax.plot([], [], "o", color=color, ms=4.5)
        return ln, pt

    lines = [
        (live(ax_p, "#2563eb", "hip z"), zh),
        (live(ax_p, "#16a34a", "head z"), z_head),
        (live(ax_a, "#7c3aed", "torso pitch"), th_deg),
        (live(ax_u, "#2563eb", "hip"), torques[:, 0]),
        (live(ax_u, "#ea580c", "knee"), torques[:, 1]),
        (live(ax_u, "#16a34a", "ankle"), torques[:, 2]),
        (live(ax_f, "#2563eb", "heel", step=True), fn_h),
        (live(ax_f, "#e11d48", "toe", step=True), fn_t),
        (live(ax_q, "#0f766e"), freqs),
    ]
    ax_p.legend(loc="lower right", fontsize=8.5, ncol=2)
    ax_a.legend(loc="lower right" if th_tgt > 0 else "upper right", fontsize=8.5, ncol=2)
    ax_u.legend(loc="lower right", fontsize=8.0, ncol=4)
    ax_f.legend(loc="upper right", fontsize=8.5, ncol=2)

    def draw_frame(i):
        t = times[i]
        k = kins[i]
        p = _g1_visual_parts(k)

        # Ground shadow beneath CoM
        zc = max(0.05, float(k["com"][1]))
        scale_sh = float(np.clip(0.65 / zc, 0.35, 1.15))
        shadow.center = (float(k["com"][0]), -0.004)
        shadow.width = 0.28 * scale_sh
        shadow.set_alpha(0.24 * scale_sh)

        # Far (background) leg & arm
        far_thigh.set_xy(p["thigh_o"] + far_off)
        far_shin.set_xy(p["shin_o"] + far_off)
        far_boot.set_xy(p["boot"] + far_off)
        far_uarm.set_xy(p["uarm"] + far_off)
        far_farm.set_xy(p["farm"] + far_off)

        # Torso & head
        pack_p.set_xy(p["pack"])
        pelvis_p.set_xy(p["pelvis"])
        neck_p.set_xy(p["neck"])
        chest_p.set_xy(p["chest"])
        panel_p.set_xy(p["chest_panel"])
        head_p.set_xy(p["head"])
        face_p.set_xy(p["face"])
        chest_led_ln.set_data(p["chest_led"][:, 0], p["chest_led"][:, 1])
        visor_ln.set_data(p["visor"][:, 0], p["visor"][:, 1])

        # Near leg & arm
        thigh_op.set_xy(p["thigh_o"])
        thigh_ip.set_xy(p["thigh_i"])
        shin_op.set_xy(p["shin_o"])
        shin_ip.set_xy(p["shin_i"])
        boot_p.set_xy(p["boot"])
        sole_ln.set_data(p["sole"][:, 0], p["sole"][:, 1])
        uarm_p.set_xy(p["uarm"])
        farm_p.set_xy(p["farm"])
        hand_p.set_xy(p["hand"])

        # Rotary actuator housings
        act_x = [k["hip"][0], k["knee"][0], k["ank"][0]]
        act_z = [k["hip"][1], k["knee"][1], k["ank"][1]]
        act_outer.set_data(act_x, act_z)
        act_inner.set_data(act_x, act_z)
        arm_joints.set_data([p["shld"][0], p["elb"][0]], [p["shld"][1], p["elb"][1]])
        heel_pt.set_data([k["heel"][0]], [k["heel"][1]])
        toe_pt.set_data([k["toe"][0]], [k["toe"][1]])

        # Filled GRF arrows with crisp arrowheads
        fh = forces[i, 0]
        arr_h = _arrow_poly(k["heel"], grf_scale * fh) if fh[1] > 15.0 else np.zeros((0, 2))
        grf_hp.set_visible(len(arr_h) > 0)
        if len(arr_h) > 0:
            grf_hp.set_xy(arr_h)
        ft = forces[i, 1]
        arr_t = _arrow_poly(k["toe"], grf_scale * ft) if ft[1] > 15.0 else np.zeros((0, 2))
        grf_tp.set_visible(len(arr_t) > 0)
        if len(arr_t) > 0:
            grf_tp.set_xy(arr_t)

        history_line.set_data(xh[:i + 1], zh[:i + 1])

        hz = horizons[i]
        hor_hip.set_data(hz[:, 0], hz[:, 1])
        kk = np.unique(np.linspace(8, min(len(hz) - 1, hz_steps), n_pred, dtype=int))
        segs, h_pts = [], []
        for idx in kk:
            gk = kinematics(hz[idx, :6])
            segs.append([gk["hip"], gk["hcen"]])
            segs.append([gk["hip"], gk["knee"]])
            segs.append([gk["knee"], gk["ank"]])
            segs.append([gk["heel"], gk["toe"]])
            h_pts.append(gk["hcen"])
        pred_ghosts.set_segments(segs)
        pred_ghosts.set_color(ghost_rgba[:len(segs)])
        pred_heads.set_offsets(np.asarray(h_pts))
        pred_heads.set_facecolors(ghost_head_rgba[:len(h_pts)])

        ch, ct = fn_h[i] > 10.0, fn_t[i] > 10.0
        if ch and ct:
            c_str = "both heel & toe"
        elif ch:
            c_str = "heel contact"
        elif ct:
            c_str = "toe contact"
        else:
            c_str = "airborne"
        hud.set_text(f"Time: {t:.2f} s\nSolver: {freqs[i]:.0f} Hz (med {med_hz:.0f} Hz)\n"
                     f"Pitch: {th_deg[i]:+.0f}° / {th_tgt:+.0f}°\nContact: {c_str}")
        tt = times[:i + 1]
        for (ln, pt), d in lines:
            ln.set_data(tt, d[:i + 1])
            pt.set_data([t], [d[i]])

    fps = 25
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
    print(f"Saved Unitree G1 {flip}flip animation to {gif_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--flip", choices=sorted(FLIPS), default="back", help="backflip (default) or frontflip")
    ap.add_argument("--gif", default=None, help="write an animation to this path")
    ap.add_argument("--show", action="store_true", help="play the animation in a window instead of saving it")
    ap.add_argument("--no-checks", action="store_true", help="testing: run without failure checks or assertions")
    ap.add_argument("--sqp-tol", type=float, default=5e-3,
                    help="outer SQP early-exit tolerance on max relative trajectory step (0: off)")
    args = ap.parse_args()
    out = run_unitree_g1_flip(args.flip, checks=not args.no_checks, sqp_tol=args.sqp_tol)
    if args.gif or args.show:
        render_gif(args.gif, *out, show=args.show)


if __name__ == "__main__":
    main()
