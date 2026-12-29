#!/usr/bin/env python3
# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/Robora-Lab/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
# B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
# arXiv:2608.03051, 2026.

"""
Python example: Unitree G1 humanoid walking up behind a box and pushing it to a target, with contact-implicit
MPC, with cuda_mpc.

Problem:     a planar Unitree G1 (35 kg) stands 15 cm from a low 10 kg box (0.5 m) and has to move the box
             1.5 m. It has to bend down to the box, push harder than floor friction, step after it and stop at the
             target. No gait or push schedule, no footstep plan and no reference motion: one constant target
             for the box and the robot, and the solver finds every contact.
Model:       exact Euler-Lagrange dynamics of torso, legs and arms (both arms move together), and the box
             sliding on the floor with Coulomb friction. q = [hip x, hip z, torso pitch, left hip, knee, ankle,
             right hip, knee, ankle, shoulders, elbows, box x], state (q, dq).
             input: 8 joint torques, foot forces at the heels and toes, the hand force on the box, the floor
             friction on the box | contact gaps, sliding speeds and friction cone margins.
Cost:        quadratic, around the constant target: box position, robot bent behind it with the hands on its
             face, zero speeds; heel and toe height, torques, forces and their rates.
Constraints: Box:                 joint, torque, force and speed limits (box speed <= 0.5 m/s)
             NonlinearEquality:   contact gaps and speeds of the feet and hands (analytic Jacobian)
             AffineEquality:      friction cones, box slip
             Complementarity:     gap - normal force (heels, toes, hands), slip - cone margin (hands, box)
             VanishingQuadratic:  loaded feet stick to the floor, and touch-down is gentle (feet and hands)
             NonlinearInequality: the box does not tip, hands stay on its face, knees and toes stay out of it;
                                  a foot moving forward lifts (as in unitree_g1_walk_py.py)
             LinearInequality:    hips stay between the two feet (as in unitree_g1_walk_py.py)
Plant:       an independent rigid-body simulator (Moreau time stepping, 40 substeps per control step) in which
             the box can also lift and tip. It gets only the 8 joint torques.
MPC:         identical settings on every step: N = 60, dt = 20 ms (1.2 s horizon), up to 3 SQP x 100 ADMM per
             solve with full warm start.

Usage:
  python3 python/examples/unitree_g1_box_push_py.py
  python3 python/examples/unitree_g1_box_push_py.py --show
  python3 python/examples/unitree_g1_box_push_py.py --gif media/unitree_g1_box_push_py.gif
  python3 python/examples/unitree_g1_box_push_py.py --no-checks --show
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "examples", "common"))
import cuda_mpc
from timing_utils import median_solve_hz, status_summary, tail_solve_ms

# ---------------- Unitree G1 planar parameters: legs as in unitree_g1_walk_py.py, arms from its MJCF ----------------
G = 9.81
M4, I4, L4, C4 = 4.14, 0.0266, 0.175, 0.066         # both upper arms (kg, kg m^2, length, CoM from the shoulder)
M5, I5, L5, C5 = 2.22, 0.0216, 0.30, 0.142          # both forearms with hands
LS = 0.36                                           # shoulder height above the hip (m)
# Torso and head: the walking example's lumped upper body (21 kg, 0.52 kg m^2, CoM 0.22 m) minus hanging arms
_UP = np.array([[M4, I4, LS - C4], [M5, I5, LS - L4 - C5]])
M0 = 21.0 - M4 - M5
C0 = (21.0 * 0.22 - _UP[:, 0] @ _UP[:, 2]) / M0
I0 = 0.52 + 21.0 * 0.22**2 - M0 * C0**2 - np.sum(_UP[:, 1] + _UP[:, 0] * _UP[:, 2]**2)
M1, I1, L1, C1 = 3.5, 0.026, 0.30, 0.14             # each thigh
M2, I2, L2, C2 = 2.5, 0.019, 0.30, 0.14             # each shin
M3, I3, HF, CF, CD = 1.0, 0.004, 0.05, 0.02, 0.03   # each foot
I_ARM = (0.02, 0.02, 0.0125)                        # leg motor armature
B_DAMP = (0.15, 0.15, 0.10)                         # leg joint viscous damping
ARM_ARMATURE, ARM_DAMP = 0.02, 0.10                 # both arms: motor armature and viscous damping
L_HEEL, L_TOE = 0.06, 0.09                          # heel & ball-of-foot levers from ankle (m)
M_TOT = M0 + M4 + M5 + 2.0 * (M1 + M2 + M3)         # 35.0 kg
MU = 1.0                                            # sole-floor friction

M_BOX, W_BOX, H_BOX = 10.0, 0.60, 0.50              # box mass (kg), width and height (m)
MU_BOX, MU_HAND, R_HAND = 0.30, 0.60, 0.03          # box-floor and hand-box friction, hand radius (m)

R_KNEE, CLR_BOX = 0.04, 0.02                        # knee radius, and clearance kept between the legs and the box (m)
TIP_EDGE = 0.8                                      # floor pressure stays within this share of the box half width
V_BOX_MAX = 0.5                                     # handling speed limit of the box (m/s)

# Joint order: left hip, knee, ankle, right hip, knee, ankle, shoulders, elbows (arm limits: both motors)
TAU_LIM = np.array([88.0, 139.0, 50.0, 88.0, 139.0, 50.0, 40.0, 40.0])
Q_MIN = np.array([-0.70, -2.20, -0.90, -0.70, -2.20, -0.90, -1.50, 0.05])
Q_MAX = np.array([1.60, -0.05, 0.90, 1.60, -0.05, 0.90, 2.50, 2.40])
TAU_SCALE = 100.0                                   # 1 control unit = 100 N m
F_SCALE = M_TOT * G                                 # 1 unit of foot force = 1 bodyweight
FH_SCALE = 100.0                                    # 1 unit of hand or box-floor force = 100 N
FN_MAX_BW, FH_MAX = 4.0, 3.0                        # largest foot and hand normal force (in units)

Z_NOM = 0.60                                        # standing hip height (m)
Q_ARMS = (0.0, 0.9)                                 # standing shoulder and elbow angles: hands forward (rad)
Q_GOAL = (0.54, -0.40, 0.70, 0.30)                  # goal hip height (m), torso pitch, shoulder and elbow angles (rad)
X_GOAL_ANK = 0.11                                   # goal ankle position ahead of the hip: CoM over the feet (m)

H_CLR, V0_CLR = 0.07, 0.6                           # swing ankle clearance (m) and the speed it sets in at (m/s)
EPS_VLEG = 0.3                                      # largest |left + right hip-to-ankle angle| (rad): hips between the feet

NX, NU, NU_CTRL = 24, 49, 19

# ---------------- CUDA device model: exact Euler-Lagrange dynamics of the robot, and the box ----------------

DYNAMICS = f"""
    const float G = {G}f;
    const float M0 = {M0}f, I0 = {I0}f, C0 = {C0}f;
    const float M1 = {M1}f, I1 = {I1}f, L1 = {L1}f, C1 = {C1}f;
    const float M2 = {M2}f, I2 = {I2}f, L2 = {L2}f, C2 = {C2}f;
    const float M3 = {M3}f, I3 = {I3}f, HF = {HF}f, CF = {CF}f, CD = {CD}f;
    const float L_HEEL = {L_HEEL}f, L_TOE = {L_TOE}f;
    const float TAU_S = {TAU_SCALE}f, F_S = {F_SCALE}f, FH_S = {FH_SCALE}f;

    const float th0 = x[2], w0 = x[14];
    const float s0 = sinf(th0), c0 = cosf(th0);

    float M[11][11];
    float rhs[11];
    #pragma unroll
    for (int i = 0; i < 11; ++i) {{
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
        const float w1  = w0 + x[12 + iq1], w2 = w1 + x[12 + iq2], w3 = w2 + x[12 + iq3];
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

        const float fnh = F_S * u[8 + 4*leg], fth = F_S * u[9 + 4*leg];
        const float fnt = F_S * u[10 + 4*leg], ftt = F_S * u[11 + 4*leg];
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
        rhs[iq1] += TAU_S * u[3*leg + 0] - {B_DAMP[0]}f * x[12 + iq1];
        rhs[iq2] += TAU_S * u[3*leg + 1] - {B_DAMP[1]}f * x[12 + iq2];
        rhs[iq3] += TAU_S * u[3*leg + 2] - {B_DAMP[2]}f * x[12 + iq3];
    }}

    // Both arms, moving together (q indices 9, 10), with the hand contact force
    {{
        const float LS = {LS}f, M4 = {M4}f, I4 = {I4}f, L4 = {L4}f, C4 = {C4}f;
        const float M5 = {M5}f, I5 = {I5}f, L5 = {L5}f, C5 = {C5}f;
        const float th4 = th0 + x[9], th5 = th4 + x[10];
        const float w4 = w0 + x[21], w5 = w4 + x[22];
        const float s4 = sinf(th4), c4 = cosf(th4), s5 = sinf(th5), c5 = cosf(th5);
        const int idx[5] = {{0, 1, 2, 9, 10}};

        const float j4x[5] = {{1.f, 0.f, -LS*c0 + C4*c4, C4*c4, 0.f}};
        const float j4z[5] = {{0.f, 1.f, -LS*s0 + C4*s4, C4*s4, 0.f}};
        const float a4x =  LS*s0*w0*w0 - C4*s4*w4*w4;
        const float a4z = -LS*c0*w0*w0 + C4*c4*w4*w4 + G;

        const float j5x[5] = {{1.f, 0.f, -LS*c0 + L4*c4 + C5*c5, L4*c4 + C5*c5, C5*c5}};
        const float j5z[5] = {{0.f, 1.f, -LS*s0 + L4*s4 + C5*s5, L4*s4 + C5*s5, C5*s5}};
        const float a5x =  LS*s0*w0*w0 - L4*s4*w4*w4 - C5*s5*w5*w5;
        const float a5z = -LS*c0*w0*w0 + L4*c4*w4*w4 + C5*c5*w5*w5 + G;

        const float jx[5] = {{1.f, 0.f, -LS*c0 + L4*c4 + L5*c5, L4*c4 + L5*c5, L5*c5}};
        const float jz[5] = {{0.f, 1.f, -LS*s0 + L4*s4 + L5*s5, L4*s4 + L5*s5, L5*s5}};
        const float fx = -FH_S * u[16], fz = -FH_S * u[17];   // reaction of the box on the hands

        #pragma unroll
        for (int a = 0; a < 5; ++a) {{
            const int ia = idx[a];
            rhs[ia] += -(M4*(j4x[a]*a4x + j4z[a]*a4z) + M5*(j5x[a]*a5x + j5z[a]*a5z)) + jx[a]*fx + jz[a]*fz;
            #pragma unroll
            for (int b = 0; b <= a; ++b) {{
                float v = M4*(j4x[a]*j4x[b] + j4z[a]*j4z[b]) + M5*(j5x[a]*j5x[b] + j5z[a]*j5z[b]);
                if (a >= 2 && b >= 2) {{
                    if (a <= 3 && b <= 3) v += I4;
                    v += I5;
                }}
                M[ia][idx[b]] += v;
            }}
        }}
        M[9][9] += {ARM_ARMATURE}f; M[10][10] += {ARM_ARMATURE}f;
        rhs[9]  += TAU_S * u[6] - {ARM_DAMP}f * x[21];
        rhs[10] += TAU_S * u[7] - {ARM_DAMP}f * x[22];
    }}

    float L[11][11];
    #pragma unroll
    for (int i = 0; i < 11; ++i) {{
        for (int j = 0; j < i; ++j) {{
            float s = M[i][j];
            for (int k = 0; k < j; ++k) s -= L[i][k] * L[j][k];
            L[i][j] = s / L[j][j];
        }}
        float d = M[i][i];
        for (int k = 0; k < i; ++k) d -= L[i][k] * L[i][k];
        L[i][i] = sqrtf(fmaxf(d, 1e-8f));
    }}
    float y[11], qdd[11];
    #pragma unroll
    for (int i = 0; i < 11; ++i) {{
        float s = rhs[i];
        for (int k = 0; k < i; ++k) s -= L[i][k] * y[k];
        y[i] = s / L[i][i];
    }}
    #pragma unroll
    for (int i = 10; i >= 0; --i) {{
        float s = y[i];
        for (int k = i + 1; k < 11; ++k) s -= L[k][i] * qdd[k];
        qdd[i] = s / L[i][i];
    }}
    #pragma unroll
    for (int i = 0; i < 11; ++i) {{
        dx[i]      = x[12 + i];
        dx[12 + i] = qdd[i];
    }}

    // Box: pushed by the hands, held back by floor friction
    dx[11] = x[23];
    dx[23] = FH_S * (u[16] + u[18]) / {M_BOX}f;
"""

CONTACT = f"""
    const float L1 = {L1}f, L2 = {L2}f, HF = {HF}f;
    const float L_HEEL = {L_HEEL}f, L_TOE = {L_TOE}f;
    const float th0 = x[2], w0 = x[14];
    const float px_arr[2] = {{-L_HEEL, L_TOE}};

    #pragma unroll
    for (int leg = 0; leg < 2; ++leg) {{
        const int iq1 = 3 + 3*leg, iq2 = 4 + 3*leg, iq3 = 5 + 3*leg;
        const float th1 = th0 + x[iq1], th2 = th1 + x[iq2], th3 = th2 + x[iq3];
        const float w1  = w0 + x[12 + iq1], w2 = w1 + x[12 + iq2], w3 = w2 + x[12 + iq3];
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
            const float vx_c = x[12]  + L1*c1*w1 + L2*c2*w2 + dx3*w3;
            const float vz_c = x[13] + L1*s1*w1 + L2*s2*w2 + dz3*w3;

            g[c]     = u[19 + c] - z_c;
            g[4 + c] = u[23 + c] - vx_c;
            g[8 + c] = u[35 + c] - vz_c;
        }}
    }}

    // Hands on the box face x = xb - W/2: gap, sliding speed and closing speed
    const float LS = {LS}f, L4 = {L4}f, L5 = {L5}f;
    const float th4 = th0 + x[9], th5 = th4 + x[10];
    const float w4 = w0 + x[21], w5 = w4 + x[22];
    const float s0 = sinf(th0), c0 = cosf(th0), s4 = sinf(th4), c4 = cosf(th4), s5 = sinf(th5), c5 = cosf(th5);
    g[12] = u[39] - (x[11] - {W_BOX / 2 + R_HAND}f - x[0] + LS*s0 - L4*s4 - L5*s5);
    g[13] = u[40] - u[41] - (x[13] - LS*s0*w0 + L4*s4*w4 + L5*s5*w5);
    g[14] = u[44] - (x[23] - x[12] + LS*c0*w0 - L4*c4*w4 - L5*c5*w5);
"""

CONTACT_JACOBIAN = f"""
    const float L1 = {L1}f, L2 = {L2}f, HF = {HF}f;
    const float L_HEEL = {L_HEEL}f, L_TOE = {L_TOE}f;
    const float th0 = x[2], w0 = x[14];
    const float px_arr[2] = {{-L_HEEL, L_TOE}};

    #pragma unroll
    for (int leg = 0; leg < 2; ++leg) {{
        const int iq1 = 3 + 3*leg, iq2 = 4 + 3*leg, iq3 = 5 + 3*leg;
        const int iw1 = 12 + iq1, iw2 = 12 + iq2, iw3 = 12 + iq3;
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
            Jz[NX + 19 + c] = 1.f;

            float* Jvx = J + (4 + c) * NX_BAR;
            const float t1 = -L1*s1*w1, t2 = -L2*s2*w2;
            Jvx[2]   = -(t1 + t2 + d2x3);
            Jvx[iq1] = -(t1 + t2 + d2x3);
            Jvx[iq2] = -(t2 + d2x3);
            Jvx[iq3] = -d2x3;
            Jvx[12]   = -1.f;
            Jvx[14]  = -(L1*c1 + L2*c2 + dx3);
            Jvx[iw1] = -(L1*c1 + L2*c2 + dx3);
            Jvx[iw2] = -(L2*c2 + dx3);
            Jvx[iw3] = -dx3;
            Jvx[NX + 23 + c] = 1.f;

            float* Jvz = J + (8 + c) * NX_BAR;
            const float u1 = L1*c1*w1, u2 = L2*c2*w2;
            Jvz[2]   = -(u1 + u2 + d2z3);
            Jvz[iq1] = -(u1 + u2 + d2z3);
            Jvz[iq2] = -(u2 + d2z3);
            Jvz[iq3] = -d2z3;
            Jvz[13]  = -1.f;
            Jvz[14]  = -(L1*s1 + L2*s2 + dz3);
            Jvz[iw1] = -(L1*s1 + L2*s2 + dz3);
            Jvz[iw2] = -(L2*s2 + dz3);
            Jvz[iw3] = -dz3;
            Jvz[NX + 35 + c] = 1.f;
        }}
    }}

    // Hands on the box face x = xb - W/2: gap, sliding speed and closing speed
    const float LS = {LS}f, L4 = {L4}f, L5 = {L5}f;
    const float th4 = th0 + x[9], th5 = th4 + x[10];
    const float w4 = w0 + x[21], w5 = w4 + x[22];
    const float s0 = sinf(th0), c0 = cosf(th0), s4 = sinf(th4), c4 = cosf(th4), s5 = sinf(th5), c5 = cosf(th5);
    float* Jg = J + 12 * NX_BAR;
    Jg[0] = 1.f;  Jg[11] = -1.f;
    Jg[2]  = -LS*c0 + L4*c4 + L5*c5;  Jg[9] = L4*c4 + L5*c5;  Jg[10] = L5*c5;
    Jg[NX + 39] = 1.f;

    float* Jt = J + 13 * NX_BAR;
    Jt[2]  = LS*c0*w0 - L4*c4*w4 - L5*c5*w5;  Jt[9] = -L4*c4*w4 - L5*c5*w5;  Jt[10] = -L5*c5*w5;
    Jt[13] = -1.f;
    Jt[14] = LS*s0 - L4*s4 - L5*s5;  Jt[21] = -L4*s4 - L5*s5;  Jt[22] = -L5*s5;
    Jt[NX + 40] = 1.f;  Jt[NX + 41] = -1.f;

    float* Jn = J + 14 * NX_BAR;
    Jn[2]  = LS*s0*w0 - L4*s4*w4 - L5*s5*w5;  Jn[9] = -L4*s4*w4 - L5*s5*w5;  Jn[10] = -L5*s5*w5;
    Jn[12] = 1.f;  Jn[23] = -1.f;
    Jn[14] = -LS*c0 + L4*c4 + L5*c5;  Jn[21] = L4*c4 + L5*c5;  Jn[22] = L5*c5;
    Jn[NX + 44] = 1.f;
"""

# The box neither tips (the floor pressure stays well between its lower edges) nor meets the toes and knees, and
# the hands stay on its face.
BOX_LIMITS = f"""
    const float L1 = {L1}f, L2 = {L2}f, HF = {HF}f, L_TOE = {L_TOE}f;
    const float LS = {LS}f, L4 = {L4}f, L5 = {L5}f, W2 = {W_BOX / 2}f, H2 = {H_BOX / 2}f;
    const float th0 = x[2], th4 = th0 + x[9], th5 = th4 + x[10];
    const float z_hand = x[1] + LS*cosf(th0) - L4*cosf(th4) - L5*cosf(th5);
    const float fn = u[16], ft = u[17], fb = u[18], load = {M_BOX * G / FH_SCALE}f - ft;
    const float moment = W2*ft + (z_hand - H2)*fn - H2*fb;    // floor load times its lever about the box center
    g[0] =  moment - {TIP_EDGE}f*W2*load;
    g[1] = -moment - {TIP_EDGE}f*W2*load;
    g[2] = z_hand - {H_BOX - R_HAND}f;
    #pragma unroll
    for (int leg = 0; leg < 2; ++leg) {{
        const float th1 = th0 + x[3 + 3*leg], th2 = th1 + x[4 + 3*leg], th3 = th2 + x[5 + 3*leg];
        g[3 + leg] = x[0] + L1*sinf(th1) + L2*sinf(th2) + L_TOE*cosf(th3) + HF*sinf(th3) + {CLR_BOX}f - (x[11] - W2);
        g[5 + leg] = x[0] + L1*sinf(th1) + {R_KNEE + CLR_BOX}f - (x[11] - W2);
    }}
"""

BOX_LIMITS_JACOBIAN = f"""
    const float L1 = {L1}f, L2 = {L2}f, HF = {HF}f, L_TOE = {L_TOE}f;
    const float LS = {LS}f, L4 = {L4}f, L5 = {L5}f, W2 = {W_BOX / 2}f, H2 = {H_BOX / 2}f;
    const float th0 = x[2], th4 = th0 + x[9], th5 = th4 + x[10];
    const float s0 = sinf(th0), s4 = sinf(th4), s5 = sinf(th5);
    const float z_hand = x[1] + LS*cosf(th0) - L4*cosf(th4) - L5*cosf(th5);
    const float dz[4] = {{1.f, -LS*s0 + L4*s4 + L5*s5, L4*s4 + L5*s5, L5*s5}};
    const int iz[4] = {{1, 2, 9, 10}};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {{
        J[iz[j]]              =  u[16] * dz[j];
        J[NX_BAR + iz[j]]     = -u[16] * dz[j];
        J[2 * NX_BAR + iz[j]] =  dz[j];
    }}
    J[NX + 16] = z_hand - H2;            J[NX_BAR + NX + 16] = H2 - z_hand;
    J[NX + 17] = {1.0 + TIP_EDGE}f*W2;   J[NX_BAR + NX + 17] = {TIP_EDGE - 1.0}f*W2;
    J[NX + 18] = -H2;                    J[NX_BAR + NX + 18] = H2;
    #pragma unroll
    for (int leg = 0; leg < 2; ++leg) {{
        const int iq1 = 3 + 3*leg;
        const float th1 = th0 + x[iq1], th2 = th1 + x[iq1 + 1], th3 = th2 + x[iq1 + 2];
        const float d3 = -L_TOE*sinf(th3) + HF*cosf(th3), d2 = L2*cosf(th2) + d3, d1 = L1*cosf(th1) + d2;
        float* Jr = J + (3 + leg) * NX_BAR;
        Jr[0] = 1.f;  Jr[2] = d1;  Jr[iq1] = d1;  Jr[iq1 + 1] = d2;  Jr[iq1 + 2] = d3;  Jr[11] = -1.f;
        float* Jk = J + (5 + leg) * NX_BAR;
        Jk[0] = 1.f;  Jk[2] = L1*cosf(th1);  Jk[iq1] = L1*cosf(th1);  Jk[11] = -1.f;
    }}
"""

# As in unitree_g1_walk_py.py: the faster an ankle moves forward, the higher it is (feet lift, not drag)
ANKLE_CLEARANCE = f"""
    const float L1 = {L1}f, L2 = {L2}f, HF = {HF}f;
    const float H_CLR = {H_CLR}f, V04 = {V0_CLR**4}f;
    const float th0 = x[2], w0 = x[14];

    #pragma unroll
    for (int leg = 0; leg < 2; ++leg) {{
        const int iq1 = 3 + 3*leg, iq2 = 4 + 3*leg;
        const float th1 = th0 + x[iq1], th2 = th1 + x[iq2];
        const float w1  = w0 + x[12 + iq1], w2 = w1 + x[12 + iq2];
        const float c1 = cosf(th1), c2 = cosf(th2);
        const float z_clr = (x[1] - L1*c1 - L2*c2) - HF;
        const float vx = x[12] + L1*c1*w1 + L2*c2*w2;
        const float v2 = vx * vx;
        const float v4 = v2 * v2;
        g[leg] = H_CLR * (v4 / (v4 + V04)) - z_clr;
    }}
"""

ANKLE_CLEARANCE_JACOBIAN = f"""
    const float L1 = {L1}f, L2 = {L2}f;
    const float H_CLR = {H_CLR}f, V04 = {V0_CLR**4}f;
    const float th0 = x[2], w0 = x[14];

    #pragma unroll
    for (int leg = 0; leg < 2; ++leg) {{
        const int iq1 = 3 + 3*leg, iq2 = 4 + 3*leg;
        const int iw1 = 12 + iq1, iw2 = 12 + iq2;
        const float th1 = th0 + x[iq1], th2 = th1 + x[iq2];
        const float w1  = w0 + x[iw1], w2 = w1 + x[iw2];
        const float s1 = sinf(th1), c1 = cosf(th1);
        const float s2 = sinf(th2), c2 = cosf(th2);
        const float vx = x[12] + L1*c1*w1 + L2*c2*w2;
        const float v2 = vx * vx;
        const float d  = v2 * v2 + V04;
        const float df = 4.f * H_CLR * V04 * (v2 * vx) / (d * d);

        float* Jr = J + leg * NX_BAR;
        const float t1 = -L1*s1*w1, t2 = -L2*s2*w2;
        Jr[1]   = -1.f;
        Jr[2]   = -(L1*s1 + L2*s2) + df * (t1 + t2);
        Jr[iq1] = -(L1*s1 + L2*s2) + df * (t1 + t2);
        Jr[iq2] = -(L2*s2)         + df * t2;
        Jr[12]  = df;
        Jr[14]  = df * (L1*c1 + L2*c2);
        Jr[iw1] = df * (L1*c1 + L2*c2);
        Jr[iw2] = df * (L2*c2);
    }}
"""

# ---------------- independent plant: NumPy multi-body dynamics and Moreau contact ----------------
# Links: 0 torso, 1-3 left thigh, shin, foot, 4-6 right, 7 upper arms, 8 forearms. A point is the hip plus one
# offset per link of its chain, each in that link's frame; ANGLES maps joint angles to absolute link angles.
ANGLES = np.zeros((9, 14))
ANGLES[:, 2] = 1.0
for _link, _joints in {1: [3], 2: [3, 4], 3: [3, 4, 5], 4: [6], 5: [6, 7], 6: [6, 7, 8], 7: [9], 8: [9, 10]}.items():
    ANGLES[_link, _joints] = 1.0


def _chains():
    pts, links = {"hip": {}, "head": {0: (0, 0.58)}, "hcen": {0: (0, 0.52)}, "shoulder": {0: (0, LS)}}, []
    links.append((M0, I0, 0, {0: (0, C0)}))
    for tag, b in (("L", 1), ("R", 4)):
        thigh, shin = {b: (0, -L1)}, {b: (0, -L1), b + 1: (0, -L2)}
        pts[f"k{tag}"], pts[f"a{tag}"] = thigh, shin
        pts[f"h{tag}"], pts[f"t{tag}"] = {**shin, b + 2: (-L_HEEL, -HF)}, {**shin, b + 2: (L_TOE, -HF)}
        links += [(M1, I1, b, {b: (0, -C1)}), (M2, I2, b + 1, {**thigh, b + 1: (0, -C2)}),
                  (M3, I3, b + 2, {**shin, b + 2: (CF, -CD)})]
    arm = {0: (0, LS), 7: (0, -L4)}
    pts["elbow"], pts["hand"] = arm, {**arm, 8: (0, -L5)}
    links += [(M4, I4, 7, {0: (0, LS), 7: (0, -C4)}), (M5, I5, 8, {**arm, 8: (0, -C5)})]
    return pts, links


POINTS, LINKS = _chains()
FEET = ("hL", "tL", "hR", "tR")
ARMATURE = np.array([0, 0, 0, *I_ARM, *I_ARM, ARM_ARMATURE, ARM_ARMATURE, 0, 0, 0])
DAMPING = np.array([0, 0, 0, *B_DAMP, *B_DAMP, ARM_DAMP, ARM_DAMP, 0, 0, 0])


def _point(chain, q, th, w=None):
    """World position of a chain's end and, given link speeds w, its Jacobian and velocity-product acceleration."""
    p, J, acc = np.array([q[0], q[1]]), np.zeros((2, 14)), np.zeros(2)
    J[0, 0] = J[1, 1] = 1.0
    for b, (rx, rz) in chain.items():
        c, s = np.cos(th[b]), np.sin(th[b])
        r = np.array([c * rx - s * rz, s * rx + c * rz])
        p = p + r
        if w is not None:
            J += np.outer([-r[1], r[0]], ANGLES[b])
            acc -= r * w[b]**2
    return (p, J, acc) if w is not None else p


def kinematics(q):
    th = ANGLES[:, :11] @ np.asarray(q)[:11]
    out = {name: _point(chain, q, th) for name, chain in POINTS.items()}
    out["com"] = sum(m * _point(chain, q, th) for m, _, _, chain in LINKS) / M_TOT
    out.update(th0=th[0], th3L=th[3], th3R=th[6])
    return out


def dynamics_mats(q, qd):
    """Mass matrix and bias force of the robot (0-10) and the box (x, z, tilt)."""
    th, w = ANGLES @ q, ANGLES @ qd
    M, bias = np.diag(ARMATURE.copy()), DAMPING * qd
    for m, inertia, b, chain in LINKS:
        _, J, acc = _point(chain, q, th, w)
        M += m * J.T @ J + inertia * np.outer(ANGLES[b], ANGLES[b])
        bias += m * J.T @ (acc + [0.0, G])
    M[11, 11] = M[12, 12] = M_BOX
    M[13, 13] = M_BOX * (W_BOX**2 + H_BOX**2) / 12.0
    bias[12] = M_BOX * G
    return M, bias


def ik_leg_flat(dx_ank, zh):
    """2-link IK from hip (0, zh) to ankle (dx_ank, HF) with a flat foot."""
    dz = HF - zh
    q2 = -np.arccos(np.clip((dx_ank**2 + dz**2 - L1**2 - L2**2) / (2.0 * L1 * L2), -1.0, 1.0))
    q1 = np.arctan2(dx_ank, -dz) + np.arctan2(L2 * np.sin(-q2), L1 + L2 * np.cos(q2))
    return [q1, q2, -(q1 + q2)]


def goal_pose(target):
    """Goal configuration: box at the target, robot bent behind it with the hands on the box face."""
    z, pitch, shoulder, elbow = Q_GOAL
    leg = ik_leg_flat(X_GOAL_ANK, z)
    leg[0] -= pitch
    q = np.array([0.0, z, pitch, *leg, *leg, shoulder, elbow, target])
    q[0] = target - W_BOX / 2 - R_HAND - kinematics(q)["hand"][0]
    return q


def compute_standing(gap):
    """Flat-foot standing pose with the hands `gap` from the box: q, holding torques and foot forces."""
    q = np.array([0.0, Z_NOM, 0.0, *ik_leg_flat(-0.08, Z_NOM), *ik_leg_flat(0.08, Z_NOM), *Q_ARMS, 0.0])
    q[11] = kinematics(q)["hand"][0] + R_HAND + gap + W_BOX / 2
    qp = np.array([*q, H_BOX / 2, 0.0])
    _, bias = dynamics_mats(qp, np.zeros(14))
    Js = [_point(POINTS[f], qp, ANGLES @ qp, np.zeros(9))[1] for f in FEET]
    A = np.array([np.ones(4), [J[1, 2] for J in Js]])
    f0 = np.full(4, 0.25 * bias[1])
    fn = f0 + A.T @ np.linalg.solve(A @ A.T, bias[1:3] - A @ f0)
    return q, bias[3:11] - sum(J[1, 3:11] * f for J, f in zip(Js, fn)), fn


class Plant:
    """The robot and a box free to slide, lift and tip: Moreau time stepping with Coulomb contacts at the heels,
    toes, hands and the two lower box edges."""

    def __init__(self, q0, checks=True):
        self.q, self.v = np.array([*q0, H_BOX / 2, 0.0]), np.zeros(14)
        self.checks, self.failed = checks, None
        self.F = np.zeros((7, 2))   # heel L, toe L, heel R, toe R, hands, box edges: average (tangential, normal) in N

    @property
    def s(self):
        return np.concatenate([self.q[:12], self.v[:12]])

    @staticmethod
    def _solve_2x2_coulomb(A, c, mu):
        att, atn, ann = A[0, 0], A[0, 1], A[1, 1]
        ct, cn = c[0], c[1]
        if cn >= 0.0:
            return 0.0, 0.0
        det = att * ann - atn * atn
        if det > 1e-12:
            xt = -(ann * ct - atn * cn) / det
            xn = -(-atn * ct + att * cn) / det
            if xn > 0.0 and abs(xt) <= mu * xn + 1e-12:
                return xt, xn
        best = None
        for sgn in (1.0, -1.0):
            denom = ann + sgn * mu * atn
            if denom > 1e-12:
                xn = -cn / denom
                if xn > 0.0:
                    xt = sgn * mu * xn
                    if sgn * (att * xt + atn * xn + ct) <= 1e-10:
                        return xt, xn
                    best = (xt, xn)
        xn = max(0.0, -cn / ann)
        xt = float(np.clip(-(ct + atn * xn) / att, -mu * xn, mu * xn))
        return best if best is not None else (xt, xn)

    @classmethod
    def _solve_pgs(cls, W, b, mus, iters=120):
        m = len(b)
        x = np.zeros(m, dtype=np.float64)
        W_reg = W + 1e-6 * np.eye(m)
        for _ in range(iters):
            max_dx = 0.0
            for k in range(m // 2):
                sl = slice(2 * k, 2 * k + 2)
                A = W_reg[sl, sl]
                c = b[sl] + W_reg[sl] @ x - A @ x[sl]
                xt, xn = cls._solve_2x2_coulomb(A, c, mus[k])
                max_dx = max(max_dx, abs(xt - x[2 * k]), abs(xn - x[2 * k + 1]))
                x[2 * k], x[2 * k + 1] = xt, xn
            if max_dx < 1e-11:
                break
        return x

    def _contacts(self, w):
        """(gap, Jacobian [tangential, normal], friction) of the seven contacts."""
        q, th = self.q, ANGLES @ self.q
        out = []
        for f in FEET:
            p, J, _ = _point(POINTS[f], q, th, w)
            out.append((p[1], J, MU))
        c, s = np.cos(q[13]), np.sin(q[13])
        ex, ez, center = np.array([c, s]), np.array([-s, c]), q[11:13]

        def box_jac(p):
            J = np.zeros((2, 14))
            J[0, 11] = J[1, 12] = 1.0
            J[:, 13] = [-(p - center)[1], (p - center)[0]]
            return J

        p, J, _ = _point(POINTS["hand"], q, th, w)
        dx, dz = ex @ (p - center), ez @ (p - center)
        over = np.array([min(dx + W_BOX / 2, 0.0), max(dz - H_BOX / 2, 0.0)])    # beyond the face and above the top
        dist = np.hypot(*over)
        if dist > 0.0:
            n = over / dist
        else:                                                                    # inside: leave by the nearer side
            dist, n = max((-dx - W_BOX / 2, (-1.0, 0.0)), (dz - H_BOX / 2, (0.0, 1.0)))
        normal, tangent = n[0] * ex + n[1] * ez, n[1] * ex - n[0] * ez
        out.append((dist - R_HAND, np.array([tangent, normal]) @ (J - box_jac(p - R_HAND * normal)), MU_HAND))
        for side in (-1, 1):
            p = center + side * W_BOX / 2 * ex - H_BOX / 2 * ez
            out.append((p[1], box_jac(p), MU_BOX))
        return out

    def step(self, tau_cmd, dt, t, sub=40):
        tau, h = np.clip(tau_cmd, -TAU_LIM, TAU_LIM), dt / sub
        self.F = np.zeros((7, 2))
        for _ in range(sub):
            M, bias = dynamics_mats(self.q, self.v)
            Minv = np.linalg.inv(M)
            qj, vj = self.q[3:11], self.v[3:11]
            stop = 800.0 * (np.clip(qj, Q_MIN, Q_MAX) - qj)
            rhs = -bias
            rhs[3:11] += tau + stop - 10.0 * vj * (stop != 0.0)
            v = self.v + h * Minv @ rhs

            act = [(i, *c) for i, c in enumerate(self._contacts(ANGLES @ self.v))
                   if c[0] <= 2e-3 or c[0] + h * c[1][1] @ v <= 0.0]
            if act:
                J = np.vstack([a[2] for a in act])
                b = J @ v
                b[1::2] += [(0.3 if a[1] < 0.0 else 1.0) * a[1] / h for a in act]
                P = self._solve_pgs(J @ Minv @ J.T, b, [a[3] for a in act])
                v = v + Minv @ J.T @ P
                for k, a in enumerate(act):
                    self.F[a[0]] += P[2 * k:2 * k + 2] / (h * sub)
            self.q, self.v = self.q + h * v, v

            if self.checks and self.failed is None:
                if self.q[1] < 0.30 or abs(np.degrees(self.q[2])) > 70.0:
                    self.failed = f"the robot fell at t = {t:.2f} s"
                elif abs(np.degrees(self.q[13])) > 10.0:
                    self.failed = f"the box tipped at t = {t:.2f} s"
        return self.s


# ---------------- contact-implicit MPC ----------------
# Input entries: 0-7 joint torques, 8-15 foot forces (fn, ft), 16-17 hand force on the box (push, up), 18 floor
# friction on the box, then the contact variables: foot gaps 19-22, sliding speeds 23-26, cone margins 27-34,
# normal speeds 35-38; hand gap 39, slip 40-41, margins 42-43, closing speed 44; box slip 45-46, margins 47-48.
def contact_constraints():
    C, d = np.zeros((13, NX + NU), np.float32), np.zeros(13, np.float32)
    for c in range(4):
        fn, ft, cp, cm = NX + 8 + 2 * c, NX + 9 + 2 * c, NX + 27 + 2 * c, NX + 28 + 2 * c
        C[2 * c, [cp, fn, ft]] = [1.0, -MU, -1.0]
        C[2 * c + 1, [cm, fn, ft]] = [1.0, -MU, 1.0]
    C[8, [NX + 42, NX + 16, NX + 17]] = [1.0, -MU_HAND, 1.0]
    C[9, [NX + 43, NX + 16, NX + 17]] = [1.0, -MU_HAND, -1.0]
    C[10, [NX + 47, NX + 18, NX + 17]] = [1.0, -1.0, MU_BOX]     # floor load = weight - upward hand friction
    C[11, [NX + 48, NX + 18, NX + 17]] = [1.0, 1.0, MU_BOX]
    d[10:12] = MU_BOX * M_BOX * G / FH_SCALE
    C[12, [NX + 45, NX + 46, 23]] = [1.0, -1.0, -1.0]            # box slip split = box speed
    cs = [cuda_mpc.Box(), cuda_mpc.NonlinearEquality(rows=15, g_body=CONTACT, jacobian_body=CONTACT_JACOBIAN),
          cuda_mpc.AffineEquality(C=C, d=d)]
    for c in range(4):
        cs.append(cuda_mpc.Complementarity(ia=NX + 19 + c, ib=NX + 8 + 2 * c))
    for a, b in ((39, 16), (40, 42), (41, 43), (45, 47), (46, 48)):
        cs.append(cuda_mpc.Complementarity(ia=NX + a, ib=NX + b))
    for c in range(4):
        cs.append(cuda_mpc.VanishingQuadratic(is_idx=NX + 8 + 2 * c, indices=[NX + 23 + c, NX + 35 + c], radius=0.05))
    cs.append(cuda_mpc.VanishingQuadratic(is_idx=NX + 16, indices=[NX + 44], radius=0.05))
    cs.append(cuda_mpc.NonlinearInequality(rows=7, g_body=BOX_LIMITS, jacobian_body=BOX_LIMITS_JACOBIAN))
    cs.append(cuda_mpc.NonlinearInequality(rows=2, g_body=ANKLE_CLEARANCE, jacobian_body=ANKLE_CLEARANCE_JACOBIAN))
    A_leg = np.zeros((2, NX + NU), np.float32)
    A_leg[0, [2, 3, 4, 6, 7]] = [2.0, 1.0, 0.5, 1.0, 0.5]
    A_leg[1] = -A_leg[0]
    cs.append(cuda_mpc.LinearInequality(A=A_leg, b=np.full(2, EPS_VLEG, np.float32)))
    return cs


def make_solver(N=60, dt=0.020, sqp=3, admm=100, push=1.5, gap=0.15, sqp_tol=1e-2, verbose=True):
    """The solver with its constant target, the standing start pose and input, and the box goal."""
    model = cuda_mpc.ModelSpec(name="PyUnitreeG1BoxPush", nx=NX, nu=NU, nu_ctrl=NU_CTRL, dynamics_body=DYNAMICS,
                               jacobian_body=None, exact_rk4_jacobian=True, use_preconditioning=False)
    constraints = contact_constraints()
    solver = cuda_mpc.compile_solver(model, N=N, constraints=constraints, verbose=verbose)
    solver.set_options(sqp_iterations=sqp, admm_iterations=admm, dt=dt, exit_tol=1e-2, rel_tol=1e-2, sqp_tol=sqp_tol,
                       initial_guess="hold_state")
    big, tu = 1e7, list(TAU_LIM / TAU_SCALE)
    Q = ([24.0, 3600.0, 1500.0] + [1.9, 0.3, 0.58] * 2 + [2.0, 0.98] + [140.0]                # pose, box position
         + [16.0, 110.0, 40.0] + [1.56, 0.2, 0.24] * 2 + [1.7, 0.86] + [6.7]                  # speeds, box speed
         + [2.1, 2.1, 3.9] * 2 + [1.6, 1.6] + [0.34, 0.05] * 4 + [1.6, 0.05, 0.05]            # torques and forces
         + [290.0, 29.0] * 2 + [0.0] * 26)                                                    # heel and toe heights
    Q_terminal = [2.0 * q if i < NX else q for i, q in enumerate(Q)]
    x_min = ([-big, 0.35, -1.00] + list(Q_MIN) + [-big] + [-3.5, -3.5, -8.0] + [-14.0] * 8 + [-3.0]
             + [-t for t in tu] + [0.0, -FN_MAX_BW] * 4 + [0.0, -FH_MAX, -FH_MAX]
             + [0.0] * 4 + [-big] * 4 + [0.0] * 8 + [-big] * 4 + [0.0] * 5 + [-big] + [0.0] * 4)
    x_max = ([big, 0.645, 0.60] + list(Q_MAX) + [big] + [3.5, 3.5, 8.0] + [14.0] * 8 + [V_BOX_MAX]
             + tu + [FN_MAX_BW] * 8 + [FH_MAX] * 3 + [big] * 30)
    rho_x = ([2700.0] * 3 + [1800.0, 1000.0, 490.0] * 2 + [975.0, 585.0] + [260.0]
             + [440.0, 440.0, 340.0] + [26.0, 14.0, 4.5] * 2 + [6.5, 3.2] + [1800.0])
    rho_u = ([35.0] * 8 + [29.0] * 8 + [190.0, 190.0, 710.0]                                  # torques and forces
             + [165.0] * 4 + [88.0] * 4 + [4.0] * 8 + [195.0] * 4                             # foot contact variables
             + [480.0, 2.4, 2.4, 400.0, 400.0, 3.5] + [1100.0, 1100.0, 330.0, 330.0])        # hands, box
    solver.set_cost_and_bounds(Q=Q, Q_terminal=Q_terminal, x_min=x_min, x_max=x_max, rho_x=rho_x, rho_u=rho_u,
                               Wdu=[0.31] * 6 + [58.0] * 2 + [0.31] * 8 + [0.051] * 3 + [0.0] * 30, nominal_dt=dt)
    solver.set_constraint_params(constraints)

    q0, tau0, fn0 = compute_standing(gap)
    target = q0[11] + push
    x_ref = np.zeros(NX + NU)
    x_ref[:12] = goal_pose(target)
    solver.set_reference(x_ref.tolist())

    u_prev = np.zeros(NU)
    u_prev[:8] = tau0 / TAU_SCALE
    u_prev[8:16:2] = fn0 / F_SCALE
    u_prev[27:35] = MU * np.repeat(u_prev[8:16:2], 2)
    u_prev[47:49] = MU_BOX * M_BOX * G / FH_SCALE
    return solver, q0, u_prev, target


def run_unitree_g1_box_push(steps=240, dt=0.020, checks=True, **solver_args):
    solver, q0, u_prev, target = make_solver(dt=dt, **solver_args)
    plant = Plant(q0, checks=checks)
    log = {k: [] for k in ("times", "states", "tilt", "torques", "forces", "horizons", "freqs")}
    statuses = []
    for k in range(steps):
        x = plant.s
        _, st = solver.solve(x, u_prev)
        traj = solver.predicted_trajectory().astype(np.float64)
        u_prev = traj[1, NX:].copy()
        tau = np.clip(u_prev[:8] * TAU_SCALE, -TAU_LIM, TAU_LIM)
        tilt = plant.q[12:14].copy()
        plant.step(tau, dt, k * dt)
        for name, value in (("times", k * dt), ("states", x), ("tilt", tilt), ("torques", tau),
                            ("forces", plant.F), ("horizons", traj[:, :NX]), ("freqs", st["freq_hz"])):
            log[name].append(value)
        statuses.append(st["status"])
        if plant.failed or not np.all(np.isfinite(plant.s)):
            break

    log = {name: np.array(values) for name, values in log.items()}
    log["target"] = target
    states, forces, kins = log["states"], log["forces"], [kinematics(s) for s in log["states"]]
    swings = []                                                         # (lift-off step, foot) of every real step
    for foot, ankle in enumerate(("aL", "aR")):
        air = np.r_[0, forces[:, 2 * foot:2 * foot + 2, 1].sum(axis=1) < 5.0, 0].astype(int)
        for a, b in zip(np.flatnonzero(np.diff(air) == 1), np.flatnonzero(np.diff(air) == -1)):
            if b - a >= 5 and kins[min(b, len(kins) - 1)][ankle][0] - kins[a][ankle][0] > 0.05:
                swings.append((a, foot))
    order = [foot for _, foot in sorted(swings)]
    steps_alt = sum(p != q for p, q in zip(order, order[1:])) + bool(order)     # steps with the other foot
    feet = np.array([[k[f][0] for f in FEET] for k in kins])
    loaded = forces[:-1, :4, 1] > 30.0
    slide = float(np.sum(np.abs(np.diff(feet, axis=0)) * loaded))
    legs = np.array([max(k["tL"][0], k["tR"][0], k["kL"][0] + R_KNEE, k["kR"][0] + R_KNEE) for k in kins])
    overlap = float(np.max(legs - (states[:, 11] - W_BOX / 2)))
    pushed, err = plant.q[11] - q0[11], plant.q[11] - target
    pitch = float(np.max(np.abs(np.degrees(states[:, 2]))))
    max_tilt = float(np.max(np.abs(np.degrees(log["tilt"][:, 1]))))
    p99_ms, max_ms = tail_solve_ms(freq_hz=log["freqs"])
    print(f"[py unitree g1 box push] steps={len(states)} | med_freq={median_solve_hz(freq_hz=log['freqs']):.1f} Hz | "
          f"p99={p99_ms:.2f} ms max={max_ms:.2f} ms | {status_summary(statuses)} | "
          f"box={pushed:.2f} m err={100 * err:+.1f} cm v_max={states[:, 23].max():.2f} m/s tilt={max_tilt:.1f} deg | "
          f"max_pitch={pitch:.1f} deg alternating_steps={steps_alt} foot_slide={slide:.2f} m "
          f"hand_contact={100 * np.mean(forces[:, 4, 1] > 1.0):.0f}% leg_overlap={100 * overlap:+.1f} cm")

    if checks:
        assert plant.failed is None, plant.failed
        assert abs(err) < 0.08, f"box not at its target ({100 * err:+.1f} cm)"
        assert abs(plant.v[11]) < 0.05, f"box still moving ({plant.v[11]:.2f} m/s)"
        assert pitch < 40.0, f"excessive torso pitch ({pitch:.1f} deg)"
        assert max_tilt < 5.0, f"box nearly tipped ({max_tilt:.1f} deg)"
        assert steps_alt >= 3, f"too few alternating steps ({steps_alt})"
        assert slide < 0.30, f"feet slid under load ({slide:.2f} m)"
        assert overlap < 0.02, f"a leg went into the box ({100 * overlap:.1f} cm)"
    return log


# ---------------- 2.5D Unitree G1 animation (matching unitree_g1_walk_py.py) ----------------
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
    """Build detailed side-profile Unitree G1 geometry, with the model's moving arms."""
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

    # Moving arms: upper arm, forearm and hand along the model's links
    p_shld, p_elb, p_hand = kin["shoulder"], kin["elbow"], kin["hand"]
    p_wrst = p_elb + 0.80 * (p_hand - p_elb)
    uarm_poly = _tapered_link(p_shld, p_elb, 0.030, 0.024)
    farm_poly = _tapered_link(p_elb, p_wrst, 0.023, 0.017)
    hand_poly = _hand_poly(p_wrst, p_hand, R_HAND)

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


def render_gif(gif_path, log, show=False):
    """Write the animation to gif_path, or with show=True play it in a window."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Ellipse, Polygon
    from gif_utils import save_clean_gif

    times, states, tilt, forces, horizons, freqs, target = (
        log[k] for k in ("times", "states", "tilt", "forces", "horizons", "freqs", "target"))
    n, N = len(times), horizons.shape[1] - 1
    t_max = max(float(times[-1]), 0.1)
    med_hz = median_solve_hz(freq_hz=freqs)
    xh, zh = states[:, 0], states[:, 1]
    box_x, box_v = states[:, 11] - states[0, 11], states[:, 23]
    goal, fh = target - states[0, 11], forces[:, 4, 1]
    kins = [kinematics(s[:11]) for s in states]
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
    ax.set_title("CUDA MPC (Python): Unitree G1 Contact-Implicit Box Pushing (No Gait Schedule)",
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

    # Box, and its outline at the goal
    ax.add_patch(plt.Rectangle((target - W_BOX / 2, 0.0), W_BOX, H_BOX, facecolor="none", edgecolor="#16a34a",
                               lw=2.0, ls="--", zorder=1.8, label="Box Target"))
    box_p = Polygon(np.zeros((4, 2)), closed=True, facecolor="#d6a76c", edgecolor="#7c4a1e", lw=2.0, zorder=2.6,
                    label=f"Box ({M_BOX:.0f} kg)")
    ax.add_patch(box_p)
    box_txt = ax.text(0, 0, f"{M_BOX:.0f} kg", ha="center", va="center", fontsize=12, fontweight="bold",
                      color="#5b3413", zorder=2.7, clip_on=True)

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

    # 5. Contact force arrows (blue = left foot, crimson = right foot, green = push on the box)
    grf_ps = [
        Polygon(z_dummy, closed=True, facecolor="#2563eb", edgecolor="#1d4ed8", lw=0.8, alpha=0.88, zorder=6.6),
        Polygon(z_dummy, closed=True, facecolor="#3b82f6", edgecolor="#1d4ed8", lw=0.8, alpha=0.88, zorder=6.6),
        Polygon(z_dummy, closed=True, facecolor="#e11d48", edgecolor="#be123c", lw=0.8, alpha=0.88, zorder=6.6),
        Polygon(z_dummy, closed=True, facecolor="#f43f5e", edgecolor="#be123c", lw=0.8, alpha=0.88, zorder=6.6),
    ]

    push_p = Polygon(z_dummy, closed=True, facecolor="#16a34a", edgecolor="#166534", lw=0.8, alpha=0.92, zorder=6.8)

    for patch in (thigh_Lp, shin_Lp, boot_Lp, far_uarm, far_farm,
                  pack_p, pelvis_p, neck_p, chest_p, panel_p, head_p, face_p,
                  thigh_Rop, thigh_Rip, shin_Rop, shin_Rip, boot_Rp,
                  uarm_p, farm_p, hand_p, *grf_ps, push_p):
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
    ax_x = fig.add_subplot(gs[0, 1])
    ax_v = fig.add_subplot(gs[1, 1], sharex=ax_x)
    ax_h = fig.add_subplot(gs[2, 1], sharex=ax_x)
    ax_f = fig.add_subplot(gs[3, 1], sharex=ax_x)
    ax_q = fig.add_subplot(gs[4, 1], sharex=ax_x)

    ax_x.set_title(f"Box, Contact Forces & Solver Frequency (N = {N})", fontsize=12.8, fontweight="bold", color="#0f172a")
    for a_ax, d in ((ax_x, box_x), (ax_v, box_v), (ax_q, freqs)):
        a_ax.plot(times, d, lw=1.3, color="#94a3b8", alpha=0.35)
    for a_ax, d in ((ax_h, fh), (ax_f, fnL), (ax_f, fnR)):
        a_ax.step(times, d, where="post", lw=1.3, color="#94a3b8", alpha=0.35)
    ax_x.axhline(goal, color="#334155", ls="--", lw=1.2, alpha=0.60, label=f"Target ({goal:.1f} m)")
    ax_v.axhline(V_BOX_MAX, color="#334155", ls="--", lw=1.2, alpha=0.60, label=f"Planned limit ({V_BOX_MAX:.1f} m/s)")

    def pad_lim(a_ax, d, p=0.14, r_min=0.05):
        lo, hi = float(np.min(d)), float(np.max(d))
        r = max(hi - lo, r_min)
        a_ax.set_ylim(lo - p * r, hi + p * r)

    pad_lim(ax_x, np.append(box_x, [0.0, goal]), r_min=0.4)
    pad_lim(ax_v, np.append(box_v, [0.0, V_BOX_MAX]), r_min=0.2)
    pad_lim(ax_h, np.append(fh, 0.0), r_min=50.0)
    pad_lim(ax_f, np.concatenate([fnL, fnR, [0.0]]), r_min=100.0)
    pad_lim(ax_q, freqs[1:] if n > 1 else freqs, 0.2, r_min=20.0)

    for a_ax, lbl in [(ax_x, "box x [m]"), (ax_v, "box v [m/s]"), (ax_h, "push Fn [N]"), (ax_f, "GRF Fn [N]"),
                      (ax_q, "Freq [Hz]")]:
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
        (live(ax_x, "#b45309", "box"), box_x),
        (live(ax_v, "#0f766e", "box speed"), box_v),
        (live(ax_h, "#16a34a", "hands on box", step=True), fh),
        (live(ax_f, "#2563eb", "left foot", step=True), fnL),
        (live(ax_f, "#e11d48", "right foot", step=True), fnR),
        (live(ax_q, "#0f766e"), freqs),
    ]
    for a_ax in (ax_x, ax_v, ax_h, ax_f):
        a_ax.legend(loc="lower right" if a_ax is ax_x else "upper right", fontsize=8.5, ncol=2)

    hz_steps = max(10, int(round(0.75 / max(times[1] - times[0], 1e-3)))) if n > 1 else 10

    def draw_frame(i):
        t = times[i]
        k = kins[i]
        p = _g1_visual_parts(k)

        x_cam = float(xh[i]) + 0.45
        ax.set_xlim(x_cam - cam_half, x_cam + cam_half)

        (bz, phi), bx = tilt[i], states[i, 11]
        c, s = np.cos(phi), np.sin(phi)
        corners = 0.5 * np.array([[-W_BOX, -H_BOX], [W_BOX, -H_BOX], [W_BOX, H_BOX], [-W_BOX, H_BOX]])
        box_p.set_xy(corners @ np.array([[c, s], [-s, c]]) + [bx, bz])
        box_txt.set_position((bx, bz))
        push = _arrow_poly(k["hand"] + [R_HAND, 0.0], np.array([0.004 * fh[i], 0.0])) if fh[i] > 1.0 else np.zeros((0, 2))
        push_p.set_visible(len(push) > 0)
        if len(push) > 0:
            push_p.set_xy(push)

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
            gk = kinematics(hz[idx, :11])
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
            f"Time: {t:.2f} s   Push: {fh[i]:.0f} N\n"
            f"Solver: {freqs[i]:.0f} Hz (med {med_hz:.0f} Hz)\n"
            f"Box: {box_x[i]:.2f} / {goal:.2f} m\n"
            f"Feet: {c_str}"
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
    print(f"Saved Unitree G1 box pushing animation to {gif_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--gif", default=None, help="write an animation to this path")
    ap.add_argument("--show", action="store_true", help="play the animation in a window instead of saving it")
    ap.add_argument("--no-checks", action="store_true", help="testing: run without failure checks or assertions")
    ap.add_argument("--sqp-tol", type=float, default=1e-2,
                    help="outer SQP early-exit tolerance on max relative trajectory step (0: off)")
    args = ap.parse_args()
    log = run_unitree_g1_box_push(checks=not args.no_checks, sqp_tol=args.sqp_tol)
    if args.gif or args.show:
        render_gif(args.gif, log, show=args.show)


if __name__ == "__main__":
    main()
