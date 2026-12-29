#!/usr/bin/env python3
# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/Robora-Lab/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
# B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
# arXiv:2608.03051, 2026.

"""
Python example: Franka FR3 robot arm putting a square peg into a tilted square hole, with full rigid-body dynamics
and 3D collision avoidance (OBCA), with cuda_mpc.

Problem:     the arm holds a 40 mm square peg beside a block and has to insert it 60 mm deep into a 44 mm square
             hole (2 mm of play on each side). The block is turned 23 deg and tilted 20 deg, and the straight
             joint motion would cut through it. No waypoints, approach phase or reference path: one constant target
             (the joint angles with the peg inserted), and the solver finds the way over the block and into the hole.
Model:       exact rigid-body dynamics of the 7-joint arm with hand and peg (Newton-Euler and composite-body inertia,
             parameters from the FR3 model in MuJoCo Menagerie). state (q, dq), input: 7 joint torques; the solver
             adds the OBCA duals itself.
Cost:        quadratic tracking of the target joint angles at rest with its gravity torque; heavier at the last node.
Constraints: Box:    joint angle, speed and torque limits
             OBCA3D: peg against the four walls of the hole, 1 mm clearance (the peg may touch no wall at any time)
             OBCA3D: hand against the whole block, 10 mm clearance
Jacobians:   analytic kinematics (OBCA3D poses); dynamics by implicit differentiation of Newton-Euler.
Plant:       an independent NumPy rigid-body simulation of the arm, 4 RK4 substeps per control step. Contact is not
             simulated: the run fails if the peg or the hand touches the block.
MPC:         identical settings on every step: N = 50, dt = 20 ms (1 s horizon), up to 5 SQP x 300 ADMM per solve
             with full warm start.

Usage:
  python3 python/examples/franka_peg_in_hole_py.py
  python3 python/examples/franka_peg_in_hole_py.py --show
  python3 python/examples/franka_peg_in_hole_py.py --gif media/franka_peg_in_hole_py.gif
  python3 python/examples/franka_peg_in_hole_py.py --no-checks --show
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "examples", "common"))
import cuda_mpc
from timing_utils import median_solve_hz, status_summary, tail_solve_ms

# ---------------- Franka FR3: kinematics and inertia of the 7 links (from its MJCF in MuJoCo Menagerie) ----------------
G = 9.81
# Joint i turns about the z axis of link frame i, which sits at P[i] in frame i - 1 after TWIST[i] quarter turns about x
P = np.array([[0, 0, 0.333], [0, 0, 0], [0, -0.316, 0], [0.0825, 0, 0], [-0.0825, 0.384, 0], [0, 0, 0], [0.088, 0, 0]])
TWIST = np.array([0, -1, 1, 1, -1, 1, 1])
MASS = np.array([2.92747, 2.93554, 2.2449, 2.6156, 2.32712, 1.81704, 0.627143])
COM = np.array([[0.0, -0.0181251, -0.0386036], [0.00318289, -0.0743222, 0.00881461], [0.0407016, -0.00482006, -0.0289731],
                [-0.0459101, 0.0630493, -0.00851879], [-0.00160396, 0.0292536, -0.0972966], [0.0597131, -0.0410295, -0.0101693],
                [0.00452258, 0.00862619, -0.0161633]])
INERTIA = np.array([[0.023927, 0.022482, 0.006350, 0.000013, -0.000114, -0.001995],      # xx, yy, zz, xy, xz, yz about the CoM
                    [0.041939, 0.025145, 0.061702, 0.000203, 0.004078, -0.004225],
                    [0.024101, 0.019741, 0.019045, 0.002405, -0.002856, -0.002104],
                    [0.034530, 0.028882, 0.041255, 0.013226, 0.010151, -0.000976],
                    [0.051610, 0.047877, 0.016424, -0.005715, -0.003567, 0.010674],
                    [0.005412, 0.014058, 0.016081, 0.006193, 0.001422, -0.001314],
                    [0.000211, 0.000177, 0.000060, -0.000024, 0.000046, 0.000087]])
ARMATURE = np.array([0.195] * 4 + [0.074] * 3)       # reflected rotor inertia (kg m^2)
DAMPING = 0.21                                       # joint damping (N m s / rad)
Q_MIN = np.array([-2.9007, -1.8361, -2.9007, -3.0770, -2.8763, 0.4398, -3.0508])
Q_MAX = np.array([2.9007, 1.8361, 2.9007, -0.1169, 2.8763, 4.6216, 3.0508])
DQ_MAX = np.array([2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26])
TAU_MAX = np.array([87.0] * 4 + [12.0] * 3)


def _add_body(m1, c1, i1, m2, c2, half):
    """Link 7 with a rigidly attached box (mass m2, center c2, half-extents half): mass, CoM and inertia about it."""
    def matrix(v):
        return np.array([[v[0], v[3], v[4]], [v[3], v[1], v[5]], [v[4], v[5], v[2]]])

    def shift(m, d):
        return m * (d @ d * np.eye(3) - np.outer(d, d))
    m, half = m1 + m2, np.asarray(half)
    c = (m1 * c1 + m2 * c2) / m
    I = matrix(i1) + shift(m1, c1 - c) + np.diag(m2 / 3.0 * (half @ half - half ** 2)) + shift(m2, c2 - c)
    return m, c, np.array([I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]])


# Tool, in the frame of link 7 (z along the peg): the hand and the square peg it holds, both boxes
HAND_C, HAND_H, HAND_M = np.array([0.0, 0.0, 0.162]), np.array([0.035, 0.100, 0.055]), 0.73
PEG_C, PEG_H, PEG_M = np.array([0.0, 0.0, 0.267]), np.array([0.020, 0.020, 0.050]), 0.30
LINK7_HAND = _add_body(MASS[6], COM[6].copy(), INERTIA[6].copy(), HAND_M, HAND_C, HAND_H)
LINK7_HAND_PEG = _add_body(*LINK7_HAND, PEG_M, PEG_C, PEG_H)
MASS[6], COM[6], INERTIA[6] = LINK7_HAND_PEG

NX, NU = 14, 7


def _c(a):
    """A NumPy array as a C initializer."""
    return "{" + ", ".join(_c(v) if np.ndim(v) else f"{float(v):.9e}f" for v in a) + "}"


# ---------------- CUDA device model: exact rigid-body dynamics, everything in world axes ----------------
# Link frames: axes A[i] (columns; A[i][2] is joint axis i) and origins p[i]
KINEMATICS = f"""
    const float OFS[7][3] = {_c(P)};
    const float TW[7] = {_c(TWIST)};
    float A[7][3][3], o[7][3];
    auto cross = [](const float* a, const float* b, float* c) {{
        c[0] = a[1]*b[2] - a[2]*b[1]; c[1] = a[2]*b[0] - a[0]*b[2]; c[2] = a[0]*b[1] - a[1]*b[0];
    }};
    auto dot = [](const float* a, const float* b) {{ return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }};
    auto kinematics = [&](const float* q) {{
        float X[3] = {{1.f, 0.f, 0.f}}, Y[3] = {{0.f, 1.f, 0.f}}, Z[3] = {{0.f, 0.f, 1.f}}, r[3] = {{0.f, 0.f, 0.f}};
        #pragma unroll
        for (int i = 0; i < 7; ++i) {{
            const float s = sinf(q[i]), c = cosf(q[i]), t = TW[i];
            for (int k = 0; k < 3; ++k) {{
                r[k] += X[k]*OFS[i][0] + Y[k]*OFS[i][1] + Z[k]*OFS[i][2];
                const float y = (t == 0.f) ? Y[k] : t*Z[k], z = (t == 0.f) ? Z[k] : -t*Y[k], x = X[k];
                X[k] = c*x + s*y;  Y[k] = c*y - s*x;  Z[k] = z;
                A[i][0][k] = X[k]; A[i][1][k] = Y[k]; A[i][2][k] = Z[k]; o[i][k] = r[k];
            }}
        }}
    }};
"""

# Newton-Euler: joint torques of the motion (qd, qdd) at the current kinematics; and the joint-space inertia matrix
def dynamics_functions(const="const"):
    """const="" lets the model change the inertia of a link at run time."""
    return KINEMATICS + f"""
    {const} float M[7] = {_c(MASS)};
    {const} float C[7][3] = {_c(COM)};
    {const} float I[7][6] = {_c(INERTIA)};
    const float ARM[7] = {_c(ARMATURE)};
    float rc[7][3];          // CoM - link origin, world axes
    auto centers = [&]() {{
        for (int i = 0; i < 7; ++i)
            for (int k = 0; k < 3; ++k) rc[i][k] = A[i][0][k]*C[i][0] + A[i][1][k]*C[i][1] + A[i][2][k]*C[i][2];
    }};
    // World-axes inertia of link i times v
    auto inertia = [&](int i, const float* v, float* out) {{
        const float a = dot(A[i][0], v), b = dot(A[i][1], v), c = dot(A[i][2], v);
        const float x = I[i][0]*a + I[i][3]*b + I[i][4]*c, y = I[i][3]*a + I[i][1]*b + I[i][5]*c, z = I[i][4]*a + I[i][5]*b + I[i][2]*c;
        for (int k = 0; k < 3; ++k) out[k] = A[i][0][k]*x + A[i][1][k]*y + A[i][2][k]*z;
    }};
    auto inverse_dynamics = [&](const float* qd, const float* qdd, float* tau) {{
        float w[3] = {{0.f, 0.f, 0.f}}, dw[3] = {{0.f, 0.f, 0.f}}, a[3] = {{0.f, 0.f, {G}f}}, F[7][3], N[7][3], t1[3], t2[3];
        #pragma unroll
        for (int i = 0; i < 7; ++i) {{
            if (i > 0) {{
                const float d[3] = {{o[i][0] - o[i-1][0], o[i][1] - o[i-1][1], o[i][2] - o[i-1][2]}};
                cross(w, d, t1); cross(w, t1, t2); cross(dw, d, t1);
                for (int k = 0; k < 3; ++k) a[k] += t1[k] + t2[k];
            }}
            const float* z = A[i][2];
            cross(w, z, t1);
            for (int k = 0; k < 3; ++k) {{ dw[k] += z[k]*qdd[i] + t1[k]*qd[i]; w[k] += z[k]*qd[i]; }}
            cross(w, rc[i], t1); cross(w, t1, t2); cross(dw, rc[i], t1);
            for (int k = 0; k < 3; ++k) F[i][k] = M[i]*(a[k] + t1[k] + t2[k]);
            float Iw[3], Idw[3];
            inertia(i, w, Iw); inertia(i, dw, Idw); cross(w, Iw, t1); cross(rc[i], F[i], t2);
            for (int k = 0; k < 3; ++k) N[i][k] = Idw[k] + t1[k] + t2[k];
        }}
        #pragma unroll
        for (int i = 6; i >= 0; --i) {{
            tau[i] = dot(A[i][2], N[i]) + ARM[i]*qdd[i] + {DAMPING}f*qd[i];
            if (i > 0) {{
                const float d[3] = {{o[i][0] - o[i-1][0], o[i][1] - o[i-1][1], o[i][2] - o[i-1][2]}};
                cross(d, F[i], t1);
                for (int k = 0; k < 3; ++k) {{ N[i-1][k] += N[i][k] + t1[k]; F[i-1][k] += F[i][k]; }}
            }}
        }}
    }};
    // Composite bodies i..6 (mass, CoM, inertia about it): column j is the momentum of body j under a unit joint speed.
    // H is the Cholesky factor of the inertia matrix (lower triangle, inverse diagonal).
    float H[7][7];
    auto factor_inertia = [&]() {{
        float mc = 0.f, cc[3] = {{0.f, 0.f, 0.f}}, J[6] = {{0.f, 0.f, 0.f, 0.f, 0.f, 0.f}};
        #pragma unroll
        for (int j = 6; j >= 0; --j) {{
            const float m1 = mc, m2 = M[j], mt = m1 + m2, mu = m1*m2/mt;
            float d[3], c2[3];
            for (int k = 0; k < 3; ++k) {{ c2[k] = o[j][k] + rc[j][k]; d[k] = cc[k] - c2[k]; cc[k] = (m1*cc[k] + m2*c2[k])/mt; }}
            mc = mt;
            const int e[6][2] = {{{{0,0}},{{1,1}},{{2,2}},{{0,1}},{{0,2}},{{1,2}}}};
            const float dd = dot(d, d);
            for (int s = 0; s < 6; ++s) {{
                const int a = e[s][0], b = e[s][1];
                float v = 0.f;
                for (int p = 0; p < 3; ++p)
                    for (int q = 0; q < 3; ++q) v += A[j][p][a]*I[j][p == q ? p : p + q + 2]*A[j][q][b];
                J[s] += v + mu*((a == b ? dd : 0.f) - d[a]*d[b]);
            }}
            const float* z = A[j][2];
            const float r[3] = {{cc[0] - o[j][0], cc[1] - o[j][1], cc[2] - o[j][2]}};
            float f[3], n[3], t[3];
            cross(z, r, f);
            for (int k = 0; k < 3; ++k) f[k] *= mc;
            cross(r, f, t);
            n[0] = J[0]*z[0] + J[3]*z[1] + J[4]*z[2] + t[0];
            n[1] = J[3]*z[0] + J[1]*z[1] + J[5]*z[2] + t[1];
            n[2] = J[4]*z[0] + J[5]*z[1] + J[2]*z[2] + t[2];
            for (int i = j; i >= 0; --i) {{
                const float l[3] = {{o[j][0] - o[i][0], o[j][1] - o[i][1], o[j][2] - o[i][2]}};
                cross(l, f, t);
                H[j][i] = A[i][2][0]*(n[0] + t[0]) + A[i][2][1]*(n[1] + t[1]) + A[i][2][2]*(n[2] + t[2]);
            }}
            H[j][j] += ARM[j];
        }}
        for (int j = 0; j < 7; ++j) {{
            for (int k = 0; k < j; ++k) H[j][j] -= H[j][k]*H[j][k];
            H[j][j] = 1.f/sqrtf(H[j][j]);
            for (int i = j + 1; i < 7; ++i) {{
                for (int k = 0; k < j; ++k) H[i][j] -= H[i][k]*H[j][k];
                H[i][j] *= H[j][j];
            }}
        }}
    }};
    auto solve_inertia = [&](float* b) {{
        for (int i = 0; i < 7; ++i) {{ for (int k = 0; k < i; ++k) b[i] -= H[i][k]*b[k]; b[i] *= H[i][i]; }}
        for (int i = 6; i >= 0; --i) {{ for (int k = i + 1; k < 7; ++k) b[i] -= H[k][i]*b[k]; b[i] *= H[i][i]; }}
    }};
"""


DYNAMICS_FUNCTIONS = dynamics_functions()

# Forward dynamics: qdd = H^-1 (tau - h(q, qd))
DYNAMICS = DYNAMICS_FUNCTIONS + """
    const float zero[7] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float h[7], qdd[7];
    kinematics(x); centers();
    inverse_dynamics(x + 7, zero, h);
    factor_inertia();
    for (int i = 0; i < 7; ++i) qdd[i] = u[i] - h[i];
    solve_inertia(qdd);
    for (int i = 0; i < 7; ++i) { dx[i] = x[7 + i]; dx[7 + i] = qdd[i]; }
"""

# Its Jacobian: d(qdd)/du = H^-1 and d(qdd)/dx = -H^-1 d(tau)/dx at fixed qdd, the latter by central differences
JACOBIAN = DYNAMICS_FUNCTIONS + """
    const float zero[7] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float h[7], qdd[7], y[7], t0[7], t1[7];
    kinematics(x); centers();
    inverse_dynamics(x + 7, zero, h);
    factor_inertia();
    for (int i = 0; i < 7; ++i) qdd[i] = u[i] - h[i];
    solve_inertia(qdd);
    for (int i = 0; i < 7; ++i) y[i] = x[i];
    for (int c = 0; c < 7; ++c) {
        Jx[c*NX + 7 + c] = 1.f;
        float e[7] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        e[c] = 1.f;
        solve_inertia(e);
        for (int r = 0; r < 7; ++r) Ju[(7 + r)*NU_CTRL + c] = e[r];
    }
    for (int c = 0; c < 7; ++c) {        // speeds: the torque is quadratic in them, so central differences are exact
        float v[7];
        for (int i = 0; i < 7; ++i) v[i] = x[7 + i];
        v[c] += 1.f;  inverse_dynamics(v, qdd, t1);
        v[c] -= 2.f;  inverse_dynamics(v, qdd, t0);
        for (int i = 0; i < 7; ++i) t1[i] = -0.5f*(t1[i] - t0[i]);
        solve_inertia(t1);
        for (int r = 0; r < 7; ++r) Jx[(7 + r)*NX + 7 + c] = t1[r];
    }
    for (int c = 0; c < 7; ++c) {
        const float eps = 1e-2f;
        y[c] = x[c] + eps; kinematics(y); centers(); inverse_dynamics(x + 7, qdd, t1);
        y[c] = x[c] - eps; kinematics(y); centers(); inverse_dynamics(x + 7, qdd, t0);
        y[c] = x[c];
        for (int i = 0; i < 7; ++i) t1[i] = -(t1[i] - t0[i])/(2.f*eps);
        solve_inertia(t1);
        for (int r = 0; r < 7; ++r) Jx[(7 + r)*NX + c] = t1[r];
    }
"""


def tool_pose(center):
    """OBCA3D pose of the box at `center` in the frame of link 7, and its geometric Jacobian."""
    pose = KINEMATICS + f"""
    kinematics(x);
    const float t[3] = {_c(center)};
    for (int k = 0; k < 3; ++k) {{
        pos[k] = o[6][k] + A[6][0][k]*t[0] + A[6][1][k]*t[1] + A[6][2][k]*t[2];
        for (int j = 0; j < 3; ++j) R[3*k + j] = A[6][j][k];
    }}
"""
    jacobian = KINEMATICS + f"""
    kinematics(x);
    const float t[3] = {_c(center)};
    float e[3];
    for (int k = 0; k < 3; ++k) e[k] = o[6][k] + A[6][0][k]*t[0] + A[6][1][k]*t[1] + A[6][2][k]*t[2];
    for (int i = 0; i < 7; ++i) {{
        const float d[3] = {{e[0] - o[i][0], e[1] - o[i][1], e[2] - o[i][2]}};
        float v[3];
        cross(A[i][2], d, v);
        for (int k = 0; k < 3; ++k) {{ Jv[k*NX + i] = v[k]; Jw[k*NX + i] = A[i][2][k]; }}
    }}
"""
    return pose, jacobian


# ---------------- Scene: a tilted block with a square hole, made of four wall boxes ----------------
def _rotation(axis, angle):
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


HOLE_H = 0.022                                       # hole half-width (m): 2 mm of play on each side of the peg
BLOCK_H = np.array([0.080, 0.080, 0.040])            # block half-extents
BLOCK_P = np.array([0.50, 0.20, 0.25])
BLOCK_R = _rotation([0, 0, 1], 0.4) @ _rotation([1, 0, 0], 0.35)    # yawed 23 deg and tilted 20 deg
_W = (BLOCK_H[0] - HOLE_H) / 2
WALLS = [((HOLE_H + _W, 0, 0), (_W, BLOCK_H[1], BLOCK_H[2])), ((-HOLE_H - _W, 0, 0), (_W, BLOCK_H[1], BLOCK_H[2])),
         ((0, HOLE_H + _W, 0), (HOLE_H, _W, BLOCK_H[2])), ((0, -HOLE_H - _W, 0), (HOLE_H, _W, BLOCK_H[2]))]
WALLS = [(BLOCK_P + BLOCK_R @ np.array(c), np.array(h)) for c, h in WALLS]
D_MIN, D_MIN_HAND = 0.001, 0.010                     # clearance kept from the walls by the peg, from the block by the hand (m)
DEPTH = 0.060                                        # insertion depth at the goal (m)
START_P = np.array([0.50, -0.25, 0.25])              # peg center at the start, peg vertical


# ---------------- Plant: the same arm in NumPy, Newton-Euler in link frames ----------------
def _joint_rotation(i, q):
    c, s, t = np.cos(q), np.sin(q), TWIST[i]
    X = np.array([[1, 0, 0], [0, 1 - abs(t), -t], [0, t, 1 - abs(t)]], float)
    return X @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def link_frames(q):
    """World rotation and origin of every link frame."""
    R, p, frames = np.eye(3), np.zeros(3), []
    for i in range(7):
        p = p + R @ P[i]
        R = R @ _joint_rotation(i, q[i])
        frames.append((R, p))
    return frames


def box_pose(q, center):
    R, p = link_frames(q)[6]
    return p + R @ center, R


def _matrix(v):
    return np.array([[v[0], v[3], v[4]], [v[3], v[1], v[5]], [v[4], v[5], v[2]]])


_Z = np.array([0.0, 0.0, 1.0])


def inverse_dynamics(q, qd, qdd, gravity=G, link7=LINK7_HAND_PEG):
    """Joint torques without rotor inertia and damping; qdd may hold several columns, one motion each."""
    bodies = list(zip(MASS[:6], COM[:6], INERTIA[:6])) + [link7]
    qdd = np.asarray(qdd, float).reshape(7, -1)
    n = qdd.shape[1]
    w, dw, a = np.zeros(3), np.zeros((n, 3)), np.tile([0.0, 0.0, gravity], (n, 1))
    F, N, Rs = [], [], []
    for i in range(7):
        R = _joint_rotation(i, q[i])
        a = (a + np.cross(dw, P[i]) + np.cross(w, np.cross(w, P[i]))) @ R
        dw = dw @ R + np.outer(qdd[i], _Z) + np.cross(w @ R, _Z * qd[i])
        w = w @ R + _Z * qd[i]
        m, c, I = bodies[i][0], bodies[i][1], _matrix(bodies[i][2])
        f = m * (a + np.cross(dw, c) + np.cross(w, np.cross(w, c)))
        F.append(f)
        N.append(dw @ I + np.cross(w, I @ w) + np.cross(c, f))
        Rs.append(R)
    tau = np.zeros((7, n))
    for i in range(6, -1, -1):
        tau[i] = N[i][:, 2]
        if i > 0:
            f = F[i] @ Rs[i].T
            F[i - 1] = F[i - 1] + f
            N[i - 1] = N[i - 1] + N[i] @ Rs[i].T + np.cross(P[i], f)
    return tau


def gravity_torque(q):
    return inverse_dynamics(q, np.zeros(7), np.zeros(7))[:, 0]


def plant_step(x, tau, dt, substeps=4, link7=LINK7_HAND_PEG):
    def f(s):
        q, qd = s[:7], s[7:]
        M = inverse_dynamics(q, np.zeros(7), np.eye(7), 0.0, link7) + np.diag(ARMATURE)
        return np.r_[qd, np.linalg.solve(M, tau - DAMPING * qd - inverse_dynamics(q, qd, np.zeros(7), G, link7)[:, 0])]
    h = dt / substeps
    for _ in range(substeps):
        k1 = f(x)
        k2 = f(x + 0.5 * h * k1)
        k3 = f(x + 0.5 * h * k2)
        k4 = f(x + h * k3)
        x = x + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x


def ik(p_goal, R_goal, q):
    """Joint angles that put the peg at (p_goal, R_goal), by damped Gauss-Newton from q."""
    q = np.array(q, float)
    for _ in range(300):
        p, R = box_pose(q, PEG_C)
        frames = link_frames(q)
        J = np.array([np.r_[np.cross(Ri[:, 2], p - pi), Ri[:, 2]] for Ri, pi in frames]).T
        E = R_goal @ R.T
        e = np.r_[p_goal - p, 0.5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])]
        step = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
        q = np.clip(q + step * min(1.0, 0.2 / max(np.abs(step).max(), 1e-9)), Q_MIN + 0.05, Q_MAX - 0.05)
    assert np.linalg.norm(e) < 1e-4, "the pose is out of reach"
    return q


def separation(p1, R1, h1, p2, R2, h2):
    """Largest gap between two boxes over the 15 separating-axis directions: > 0 exactly when they do not touch."""
    axes = [R1.T, R2.T, np.cross(R1.T[:, None], R2.T[None]).reshape(-1, 3)]
    L = np.concatenate(axes)
    norm = np.linalg.norm(L, axis=1)
    L = L[norm > 1e-6] / norm[norm > 1e-6, None]
    return float(np.max(np.abs(L @ (p2 - p1)) - np.abs(L @ R1) @ h1 - np.abs(L @ R2) @ h2))


def wall_clearance(q, peg=None):
    """Smallest separation of the peg (its pose, default: held in the hand) and of the hand from the walls of the hole."""
    boxes = ((peg or box_pose(q, PEG_C), PEG_H), (box_pose(q, HAND_C), HAND_H))
    return [min(separation(*pose, h, wc, BLOCK_R, wh) for wc, wh in WALLS) for pose, h in boxes]


def insertion(q, peg=None):
    """Depth of the peg tip below the top of the block, and lateral offset of the tip from the hole axis (m)."""
    p, R = peg or box_pose(q, PEG_C)
    tip = BLOCK_R.T @ (p + R[:, 2] * PEG_H[2] - BLOCK_P)
    return BLOCK_H[2] - tip[2], float(np.hypot(tip[0], tip[1]))


# ---------------- MPC ----------------
Q_HOME = np.array([0.0, 0.0, 0.0, -1.5708, 0.0, 1.5708, 0.7853])


def start_and_goal():
    down = np.diag([1.0, -1.0, -1.0])
    q0 = ik(START_P, down, Q_HOME)
    return q0, ik(BLOCK_P + BLOCK_R[:, 2] * (BLOCK_H[2] - DEPTH + PEG_H[2]), BLOCK_R @ down, q0)


def make_solver(N=50, dt=0.02, sqp=5, admm=300, sqp_tol=1e-3, verbose=True):
    """The solver with its constant target, the start and the goal joint angles."""
    model = cuda_mpc.ModelSpec(name="PyFrankaPegInHole", nx=NX, nu=NU, dynamics_body=DYNAMICS, jacobian_body=JACOBIAN,
                               exact_rk4_jacobian=True)
    c, h = np.array([w[0] for w in WALLS]), np.array([w[1] for w in WALLS])
    peg, peg_jacobian = tool_pose(PEG_C)
    hand, hand_jacobian = tool_pose(HAND_C)
    constraints = [
        cuda_mpc.Box(),
        cuda_mpc.OBCA3D(n_obs=len(WALLS), pose=peg, jacobian_body=peg_jacobian, obs_min=(c - h).ravel(), obs_max=(c + h).ravel(),
                        obs_rot=[BLOCK_R] * len(WALLS), ego_g=np.repeat(PEG_H, 2), d_min=D_MIN),
        cuda_mpc.OBCA3D(n_obs=1, pose=hand, jacobian_body=hand_jacobian, obs_min=BLOCK_P - BLOCK_H, obs_max=BLOCK_P + BLOCK_H,
                        obs_rot=[BLOCK_R], ego_g=np.repeat(HAND_H, 2), d_min=D_MIN_HAND)]
    solver = cuda_mpc.compile_solver(model, N=N, constraints=constraints, verbose=verbose)
    solver.set_options(sqp_iterations=sqp, admm_iterations=admm, dt=dt, exit_tol=1e-3, rel_tol=1e-3, sqp_tol=sqp_tol,
                       initial_guess="hold_state")
    Q = np.r_[np.full(7, 8.0), np.full(7, 0.05), np.full(4, 1e-4), np.full(3, 1e-3)]
    solver.set_cost_and_bounds(Q=Q, Q_terminal=np.r_[250.0 * Q[:NX], Q[NX:]],
                               x_min=np.r_[Q_MIN, -DQ_MAX, -TAU_MAX], x_max=np.r_[Q_MAX, DQ_MAX, TAU_MAX],
                               rho_x=np.r_[np.full(7, 2e4), np.full(7, 5.0)], rho_u=np.r_[np.full(4, 0.01), np.full(3, 0.5)],
                               slack_rho=20.0, nominal_dt=dt)
    solver.set_constraint_params(constraints)
    q0, q_goal = start_and_goal()
    solver.set_reference(np.r_[q_goal, np.zeros(7), gravity_torque(q_goal)])
    return solver, q0, q_goal


def run_franka_peg_in_hole(steps=120, dt=0.02, checks=True, **solver_args):
    solver, q0, _ = make_solver(dt=dt, **solver_args)
    x, u_prev = np.r_[q0, np.zeros(7)], gravity_torque(q0)
    log = {k: [] for k in ("times", "states", "torques", "horizons", "freqs")}
    statuses = []
    for k in range(steps):
        u, st = solver.solve(x, u_prev)
        u_prev = np.clip(u.astype(float), -TAU_MAX, TAU_MAX)
        for name, value in (("times", k * dt), ("states", x), ("torques", u_prev),
                            ("horizons", solver.predicted_trajectory()[:, :NX].astype(float)), ("freqs", st["freq_hz"])):
            log[name].append(value)
        statuses.append(st["status"])
        x = plant_step(x, u_prev, dt)
        if not np.all(np.isfinite(x)):
            break
    log = {name: np.array(values) for name, values in log.items()}
    q = np.vstack([log["states"][:, :7], x[:7]])
    fine = np.concatenate([q[:-1] + a * np.diff(q, axis=0) for a in np.arange(5) / 5.0])     # also between the control steps
    peg_gap, hand_gap = np.min([wall_clearance(v) for v in fine], axis=0)
    depth, offset = insertion(x[:7])
    done = [d > DEPTH - 0.005 and o < HOLE_H - PEG_H[0] for d, o in map(insertion, log["states"][:, :7])]
    t_in = log["times"][done.index(True)] if any(done) else np.nan
    p99_ms, max_ms = tail_solve_ms(freq_hz=log["freqs"])
    print(f"[py franka peg in hole] steps={len(log['states'])} | med_freq={median_solve_hz(freq_hz=log['freqs']):.1f} Hz | "
          f"p99={p99_ms:.2f} ms max={max_ms:.2f} ms | {status_summary(statuses)} | "
          f"depth={1000 * depth:.1f} mm offset={1000 * offset:.2f} mm inserted_at={t_in:.2f} s | "
          f"min_clearance peg={1000 * peg_gap:.2f} mm hand={1000 * hand_gap:.1f} mm")

    if checks:
        assert np.all(np.isfinite(x)), "the simulation diverged"
        assert peg_gap > 0.0, f"the peg hit a wall ({1000 * peg_gap:.2f} mm)"
        assert hand_gap > 0.0, f"the hand hit the block ({1000 * hand_gap:.1f} mm)"
        assert abs(depth - DEPTH) < 0.002 and offset < 0.001, f"peg not inserted (depth {1000 * depth:.1f} mm, offset {1000 * offset:.2f} mm)"
        assert np.abs(x[7:]).max() < 0.05, f"arm still moving ({np.abs(x[7:]).max():.2f} rad/s)"
    return log


# ---------------- Animation ----------------
TILE = 0.008          # the solids are drawn as small quads of this size (m), which keeps the depth sorting right where they overlap


def _quads(grid):
    """Quads (K, 4, 3) of a grid of points (I, J, 3); their normals point along d/dI x d/dJ."""
    return np.stack([grid[:-1, :-1], grid[1:, :-1], grid[1:, 1:], grid[:-1, 1:]], axis=2).reshape(-1, 4, 3)


def _box_faces(p, R, h):
    faces = []
    for ax in range(3):
        b, c = (ax + 1) % 3, (ax + 2) % 3
        for side in (-1, 1):
            v = np.zeros((int(np.ceil(2 * h[b] / TILE)) + 1, int(np.ceil(2 * h[c] / TILE)) + 1, 3))
            v[..., ax] = side * h[ax]
            v[..., b] = side * np.linspace(-h[b], h[b], v.shape[0])[:, None]
            v[..., c] = np.linspace(-h[c], h[c], v.shape[1])
            faces.append(_quads(p + v @ R.T))
    return np.concatenate(faces)


def _tube_faces(a, b, ra, rb):
    """A cone from a to b with its end caps."""
    L, sides = np.linalg.norm(b - a), int(np.ceil(2 * np.pi * max(ra, rb) / TILE))
    z = (b - a) / L
    x = np.cross(z, [1.0, 0, 0] if abs(z[0]) < 0.9 else [0, 1.0, 0])
    x /= np.linalg.norm(x)
    t = np.linspace(0, 2 * np.pi, sides + 1)[:, None, None]
    ring = np.cos(t) * x + np.sin(t) * np.cross(z, x)
    s = np.linspace(0, 1, int(np.ceil(L / TILE)) + 1)[:, None]
    r = np.linspace(0, 1, int(np.ceil(max(ra, rb) / TILE)) + 1)[:, None]
    return np.concatenate([_quads(a + s * (b - a) + (ra + s * (rb - ra)) * ring), _quads(b + rb * r[::-1] * ring), _quads(a + ra * r * ring)])


_WHITE, _DARK, _BLUE, _PEG, _WOOD = (0.93, 0.95, 0.97), (0.25, 0.29, 0.36), (0.24, 0.47, 0.85), (0.93, 0.35, 0.15), (0.84, 0.68, 0.46)


def _arm_faces(q, peg, grip=1.0):
    """(faces, color) groups of the arm, the hand (fingers closed at grip = 1) and the peg at its pose (p, R)."""
    fr = link_frames(q)
    o = [p for _, p in fr]
    ax = [R[:, 2] for R, _ in fr]
    flange = o[6] + 0.107 * ax[6]
    groups = [(_tube_faces(np.zeros(3), np.array([0, 0, 0.14]), 0.095, 0.075), _WHITE),
              (_tube_faces(np.array([0, 0, 0.14]), o[0] - [0, 0, 0.055], 0.060, 0.060), _WHITE)]
    for i, h, r in ((1, 0.070, 0.062), (3, 0.065, 0.060), (5, 0.060, 0.052)):                # elbows: the joints across the arm
        groups.append((_tube_faces(o[i] - h * ax[i], o[i] + h * ax[i], r, r), _DARK))
    elbow = o[2] + fr[2][0] @ np.array([0.0825, 0.0, 0.0])                                   # joint 4, off the upper arm's axis
    wrist = o[4] - 0.10 * ax[4]
    groups += [(_tube_faces(o[1], o[2] - 0.06 * ax[2], 0.058, 0.055), _WHITE), (_tube_faces(o[2] - 0.06 * ax[2], elbow, 0.055, 0.050), _WHITE),
               (_tube_faces(elbow, o[4] - 0.26 * ax[4], 0.050, 0.055), _WHITE), (_tube_faces(o[4] - 0.26 * ax[4], wrist, 0.055, 0.048), _WHITE),
               (_tube_faces(wrist, o[4], 0.048, 0.046), _WHITE), (_tube_faces(o[5], o[6], 0.045, 0.045), _WHITE),
               (_tube_faces(o[6] - 0.045 * ax[6], flange, 0.046, 0.042), _WHITE)]
    R, p = fr[6]
    palm = np.array([0.022, 0.100, 0.030])
    groups.append((_box_faces(p + R @ [0, 0, 0.137], R, palm), _BLUE))
    for side in (-1, 1):
        groups.append((_box_faces(p + R @ [0, side * (0.049 - 0.020 * grip), 0.197], R, np.array([0.010, 0.009, 0.035])), _DARK))
    groups.append((_box_faces(*peg, PEG_H), _PEG))
    return groups


def render_gif(gif_path, log, show=False, title="Franka FR3 Peg-in-Hole Insertion", stand=None, d_min=D_MIN):
    """Write the animation to gif_path, or with show=True play it in a window. log may also hold the pose of the peg ("pegs"),
    the planned peg tip ("plans") and the grip ("grips"); without them the peg is the one fixed in the hand."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Rectangle
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from gif_utils import save_clean_gif

    times, states, torques, horizons, freqs = (log[k] for k in ("times", "states", "torques", "horizons", "freqs"))
    n, N, med_hz = len(times), horizons.shape[1] - 1, median_solve_hz(freq_hz=freqs)
    held = "grips" not in log
    pegs = [box_pose(v, PEG_C) for v in states[:, :7]] if held else log["pegs"]
    plans = [[box_pose(v, PEG_C + [0, 0, PEG_H[2]])[0] for v in h[::3, :7]] for h in horizons] if held else log["plans"]
    grips = np.ones(n) if held else log["grips"]
    hand_plans = None if held else [[box_pose(v, PEG_C)[0] for v in h[::3, :7]] for h in horizons]                    # of the grasp point
    tips = np.array([p + PEG_H[2] * R[:, 2] for p, R in pegs])
    gaps = 1000.0 * np.array([wall_clearance(v, peg) for v, peg in zip(states[:, :7], pegs)])
    depths = np.array([1000.0 * d if o < HOLE_H else 0.0 for d, o in (insertion(None, peg) for peg in pegs)])
    err = np.degrees(states[:, :7] - start_and_goal()[1])

    plt.style.use("seaborn-v0_8-whitegrid")
    fig = plt.figure(figsize=(15, 8.4), dpi=90)
    gs = fig.add_gridspec(5, 2, width_ratios=[1.85, 1.0], height_ratios=[2.5, 1, 1, 1, 1], left=0.02, right=0.98, top=0.94, bottom=0.07,
                          wspace=0.14, hspace=0.42)
    ax = fig.add_subplot(gs[:, 0], projection="3d", box_aspect=(1, 1, 1))
    ax.set_title(f"CUDA MPC (Python): {title}", fontsize=13.2, fontweight="bold", pad=10, color="#0f172a")
    ax.set_xlim(-0.10, 0.70), ax.set_ylim(-0.40, 0.40), ax.set_zlim(0.02, 0.82)
    ax.view_init(elev=24, azim=-28)
    ax.set_box_aspect((1, 1, 1), zoom=1.45)
    ax.set_axis_off()
    for v in np.linspace(-0.45, 0.45, 10):
        ax.plot([-0.15, 0.75], [v, v], [0, 0], color="#cbd5e1", lw=0.9, zorder=0)
        ax.plot([v + 0.30, v + 0.30], [-0.45, 0.45], [0, 0], color="#cbd5e1", lw=0.9, zorder=0)
    scene = [(_box_faces(c, BLOCK_R, h), _WOOD) for c, h in WALLS]
    post = np.array([0.03, 0.03, (BLOCK_P[2] - BLOCK_H[2]) / 2])
    scene.append((_box_faces(np.array([BLOCK_P[0], BLOCK_P[1], post[2]]), np.eye(3), post), (0.62, 0.66, 0.72)))
    if stand is not None:                                                         # what the peg rests on: (center, half-extents)
        scene.append((_box_faces(stand[0], np.eye(3), stand[1]), (0.62, 0.66, 0.72)))
    light = np.array([0.45, -0.55, 0.75]) / np.linalg.norm([0.45, -0.55, 0.75])
    el, az = np.radians([ax.elev, ax.azim])
    view = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])                                   # towards the camera
    solid = Poly3DCollection([np.zeros((4, 3))], zorder=5)
    ax.add_collection3d(solid)
    trail, = ax.plot([], [], [], color="#475569", lw=2.2, zorder=7, label="Peg Tip History")
    plan, = ax.plot([], [], [], color="#0ea5e9", lw=2.2, ls="--", zorder=8, label="Predicted Peg Tip")
    hand_plan, = ax.plot([], [], [], color="#db2777", lw=2.8, ls="--", zorder=8, label="Predicted Hand")
    box = dict(facecolor="white", edgecolor="#334155", alpha=0.95)
    hud = ax.text2D(0.03, 0.97, "", transform=ax.transAxes, fontsize=10.4, fontweight="bold", va="top", color="#0f172a", zorder=100,
                    bbox=dict(boxstyle="round,pad=0.45", **box))
    handles = [Rectangle((0, 0), 1, 1, facecolor="none", edgecolor="#16a34a", lw=1.8, ls="--", label="Peg Target"),
               Rectangle((0, 0), 1, 1, facecolor=_PEG, edgecolor="#7c2d12", label="Peg (40 mm)"),
               Rectangle((0, 0), 1, 1, facecolor=_WOOD, edgecolor="#7c4a1e", label="Block (44 mm hole)"), trail, plan] + ([] if held else [hand_plan])
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.98, 0.98), fontsize=8.8, frameon=True, facecolor="white",
              edgecolor="#334155", framealpha=0.96)

    # Section through the hole axis, in the frame of the block
    sec = fig.add_subplot(gs[0, 1])
    sec.set_aspect("equal")
    sec.grid(True, ls="-", lw=0.9, alpha=0.35, color="#cbd5e1")
    sec.set_title(f"Hole Section, States, Controls & Solver Frequency (N = {N})", fontsize=12.8, fontweight="bold", color="#0f172a")
    hx, hz, hh = 1000 * BLOCK_H[0], 1000 * BLOCK_H[2], 1000 * HOLE_H
    for x0 in (-hx, hh):
        sec.add_patch(Rectangle((x0, -hz), hx - hh, 2 * hz, facecolor="#d6a76c", edgecolor="#7c4a1e", lw=1.5))
    sec.add_patch(Rectangle((-1000 * PEG_H[0], hz - 1000 * DEPTH), 2000 * PEG_H[0], 2000 * PEG_H[2], facecolor="none", edgecolor="#16a34a",
                            lw=1.8, ls="--", zorder=4))
    peg_p = Polygon(np.zeros((4, 2)), closed=True, facecolor=_PEG, edgecolor="#7c2d12", lw=1.5, zorder=3)
    sec.add_patch(peg_p)
    sec.set_xlim(-150, 150), sec.set_ylim(-48, 112)
    sec.set_ylabel("section [mm]", fontsize=10.5, color="#1e293b")

    axes = [fig.add_subplot(gs[k, 1]) for k in range(1, 5)]
    for a, label in zip(axes, ("joint err [deg]" if held else "grip", "gap [mm]", "torque / max", "Freq [Hz]")):
        a.set_ylabel(label, fontsize=10.5, color="#1e293b")
        a.set_xlim(0, times[-1])
        a.grid(True, ls="-", lw=0.9, alpha=0.35, color="#cbd5e1")
    axes[3].set_xlabel("Time [s]", fontsize=11, color="#1e293b")
    axes[0].axhline(0.0 if held else 1.0, color="#334155", ls="--", lw=1.2, alpha=0.6, label="Target" if held else "Closed")
    axes[1].set_yscale("log")
    axes[1].set_ylim(0.4, 700)
    axes[1].axhline(1000 * d_min, color="#ef4444", ls="--", lw=1.2, alpha=0.8, label=f"Limit ({1000 * d_min:.2g} mm)")
    for v, label in ((-1, None), (1, "Limits")):
        axes[2].axhline(v, color="#ef4444", ls="--", lw=1.2, alpha=0.8, label=label)
    axes[2].set_ylim(-1.2, 1.2)
    colors7 = ["#2563eb", "#e11d48", "#16a34a", "#f59e0b", "#7c3aed", "#0f766e", "#64748b"]
    series = [(axes[0], c, None, err[:, j]) for j, c in enumerate(colors7)] if held else [(axes[0], "#7c3aed", "grip", grips)]
    series += [(axes[1], "#ea580c", "peg", gaps[:, 0]), (axes[1], "#2563eb", "hand", gaps[:, 1])]
    series += [(axes[2], c, None, torques[:, j] / TAU_MAX[j]) for j, c in enumerate(colors7)] + [(axes[3], "#0f766e", None, freqs)]
    curves = []
    for a, c, label, d in series:
        a.plot(times, d, lw=1.3, color="#94a3b8", alpha=0.35)
        curves.append((a.plot([], [], lw=2.0, color=c, label=label)[0], a.plot([], [], "o", color=c, ms=4.5)[0], d))
    for a in axes[:3]:
        a.legend(loc="upper right" if held or a is not axes[0] else "lower right", fontsize=8.5, ncol=3)
    corners = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]) * PEG_H

    def draw_frame(i):
        q = states[i, :7]
        groups = scene + _arm_faces(q, pegs[i], grips[i])
        faces = np.concatenate([f for f, _ in groups])
        colors = np.concatenate([np.tile(c, (len(f), 1)) for f, c in groups])
        normals = np.cross(faces[:, 2] - faces[:, 0], faces[:, 3] - faces[:, 1])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        front = normals @ view > -0.2                                             # the others face away (with a margin for the perspective)
        colors = np.clip(colors * (0.62 + 0.38 * np.abs(normals @ light))[:, None], 0, 1)[front]
        solid.set_verts(faces[front])
        solid.set_facecolor(colors)
        solid.set_edgecolor(colors)
        solid.set_linewidth(0.9)
        ahead = np.array(plans[i])
        plan.set_data(ahead[:, 0], ahead[:, 1]), plan.set_3d_properties(ahead[:, 2])
        if not held:
            hand = np.array(hand_plans[i])
            hand_plan.set_data(hand[:, 0], hand[:, 1]), hand_plan.set_3d_properties(hand[:, 2])
        trail.set_data(tips[:i + 1, 0], tips[:i + 1, 1]), trail.set_3d_properties(tips[:i + 1, 2])
        p, R = pegs[i]
        v = 1000 * ((p + corners @ R.T - BLOCK_P) @ BLOCK_R)[:, [0, 2]]
        hull, order = [], v[np.lexsort((v[:, 1], v[:, 0]))]                      # outline: convex hull (monotone chain)
        for pts in (order, order[::-1]):
            side = []
            for w in pts:
                while len(side) > 1 and np.cross(side[-1] - side[-2], w - side[-1]) <= 0:
                    side.pop()
                side.append(w)
            hull += side[:-1]
        peg_p.set_xy(np.array(hull))
        hud.set_text(f"Time: {times[i]:.2f} s\nSolver: {freqs[i]:.0f} Hz (med {med_hz:.0f} Hz)\n"
                     f"Depth: {max(depths[i], 0.0):.1f} / {1000 * DEPTH:.0f} mm\nClearance: {gaps[i, 0]:.1f} mm")
        for line, dot, d in curves:
            line.set_data(times[:i + 1], d[:i + 1])
            dot.set_data([times[i]], [d[i]])

    fps, frame_ids = 20, list(range(n)) + [n - 1] * 15                            # shown at 0.4 x real time
    if show:
        from matplotlib.animation import FuncAnimation
        anim = FuncAnimation(fig, draw_frame, frames=frame_ids, interval=1000.0 / fps, repeat=True)  # noqa: F841
        plt.show()
        return
    save_clean_gif(fig, draw_frame, frame_ids, gif_path, fps=fps)
    plt.close(fig)
    print(f"Saved Franka FR3 animation to {gif_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--gif", default=None, help="write an animation to this path")
    ap.add_argument("--show", action="store_true", help="play the animation in a window instead of saving it")
    ap.add_argument("--no-checks", action="store_true", help="testing: run without failure checks or assertions")
    ap.add_argument("--sqp-tol", type=float, default=1e-3, help="outer SQP early-exit tolerance on max relative trajectory step (0: off)")
    args = ap.parse_args()
    log = run_franka_peg_in_hole(checks=not args.no_checks, sqp_tol=args.sqp_tol)
    if args.gif or args.show:
        render_gif(args.gif, log, show=args.show)


if __name__ == "__main__":
    main()
