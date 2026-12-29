#!/usr/bin/env python3
# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/Robora-Lab/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
# B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
# arXiv:2608.03051, 2026.

"""
Python example: Franka FR3 robot arm picking a square peg from a stand and putting it into a tilted square hole, with
full rigid-body dynamics, a gripper and 3D collision avoidance (OBCA), with cuda_mpc.

Problem:     the peg stands on a post beside the arm. The arm has to reach it, grasp it, lift it over the block and insert
             it 60 mm deep into the 44 mm hole of franka_peg_in_hole_py.py (2 mm of play on each side). No phases,
             waypoints or grasp schedule: one constant target (peg in the hole, hand at the peg), and the solver finds
             when to grasp and the whole motion.
Model:       the arm of franka_peg_in_hole_py.py, whose hand carries the peg in proportion to the grip g. A held peg
             moves with the hand, a free one stands still. state (q, dq, peg position and quaternion, g).
             input: 7 joint torques, grip rate | 1 - g, offset of the peg from the grasp (position and rotation),
             distance of the peg from the axis of the hole (2 directions).
Cost:        quadratic, around the constant target: pose of the peg, with more weight on its distance from the axis of the
             hole than on its depth, offset between hand and peg, joint speeds.
Constraints: Box:                joint angle, speed and torque limits; the grip takes 0.2 s to close
             NonlinearEquality:  offset of the peg from the grasp
             AffineEquality:     1 - g, distance from the axis of the hole
             VanishingQuadratic: g > 0 only with the hand at the peg; 1 - g > 0 only with the peg on its stand
             SecondOrderCone:    approach cone, which keeps the open fingers off the peg
             OBCA3D:             peg against the four walls of the hole (1.7 mm) and its stand, hand against the block (10 mm)
Jacobians:   analytic kinematics; dynamics by implicit differentiation of Newton-Euler.
Plant:       an independent NumPy simulation of the arm. The peg is held only when the fingers have closed on it, and drops
             if they open anywhere but at the stand. The run fails if the peg, hand or fingers touch what they should not.
MPC:         identical settings on every step: N = 75, dt = 20 ms (1.5 s horizon), up to 3 SQP x 300 ADMM per solve
             with full warm start.

Usage:
  python3 python/examples/franka_pick_and_insert_py.py
  python3 python/examples/franka_pick_and_insert_py.py --show
  python3 python/examples/franka_pick_and_insert_py.py --gif media/franka_pick_and_insert_py.gif
  python3 python/examples/franka_pick_and_insert_py.py --no-checks --show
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

NX, NU = 22, 17
PEG_P, PEG_Q, GRIP = slice(14, 17), slice(17, 21), 21      # in the state
OPEN, OFFSET, ACROSS = NX + 8, NX + 9, NX + 15             # in the stage vector (state, input)
GRIP_RATE = 5.0                                      # 1/s: the gripper closes in 0.2 s
PEG_START = np.array([0.50, -0.25, 0.25])            # peg center on its stand (m)
STAND_H = np.array([0.03, 0.03, (PEG_START[2] - fr3.PEG_H[2]) / 2])                             # the stand: half-extents
STAND_P = np.array([PEG_START[0], PEG_START[1], STAND_H[2]])                                    # and center (m)
HAND_START = np.array([0.40, -0.02, 0.52])           # grasp point of the hand at the start (m)
DOWN = np.diag([1.0, -1.0, -1.0])
D_MIN = 0.0017                                        # clearance kept by the peg from the walls and its stand (m)
REST_TOL = 0.0003                                    # how exactly a free peg has to be at rest on its stand (m)
AHEAD = 0.002                                        # tip of the approach cone behind the grasp (m)
OPEN_HAND = [(np.array([0.0, s * 0.049, 0.197]), np.array([0.010, 0.009, 0.035])) for s in (-1, 1)]    # open fingers
OPEN_HAND += [(np.array([0.0, 0.0, 0.137]), np.array([0.022, 0.100, 0.030]))]                          # and palm, in link 7


# ---------------- CUDA device model ----------------
# carry(g): link 7 is the hand with g times the peg. peg_rate: the held peg moves with the hand.
FUNCTIONS = fr3.dynamics_functions(const="") + f"""
    const float M_HAND = {fr3.LINK7_HAND[0]:.9e}f, C_HAND[3] = {fr3._c(fr3.LINK7_HAND[1])}, I_HAND[6] = {fr3._c(fr3.LINK7_HAND[2])};
    const float C_PEG[3] = {fr3._c(fr3.PEG_C)}, I_PEG[3] = {fr3._c(fr3.PEG_M / 3 * (fr3.PEG_H @ fr3.PEG_H - fr3.PEG_H ** 2))};
    auto carry = [&](float g) {{
        const float m = g*{fr3.PEG_M}f, mt = M_HAND + m, mu = M_HAND*m/mt;
        const float d[3] = {{C_PEG[0] - C_HAND[0], C_PEG[1] - C_HAND[1], C_PEG[2] - C_HAND[2]}}, dd = dot(d, d);
        M[6] = mt;
        for (int k = 0; k < 3; ++k) {{
            C[6][k] = (M_HAND*C_HAND[k] + m*C_PEG[k])/mt;
            I[6][k] = I_HAND[k] + g*I_PEG[k] + mu*(dd - d[k]*d[k]);
        }}
        I[6][3] = I_HAND[3] - mu*d[0]*d[1];
        I[6][4] = I_HAND[4] - mu*d[0]*d[2];
        I[6][5] = I_HAND[5] - mu*d[1]*d[2];
    }};
    auto peg_rate = [&](const float* qd, const float* p, const float* e, float g, float* out) {{
        float v[3] = {{0.f, 0.f, 0.f}}, w[3] = {{0.f, 0.f, 0.f}}, t[3];
        for (int i = 0; i < 7; ++i) {{
            const float d[3] = {{p[0] - o[i][0], p[1] - o[i][1], p[2] - o[i][2]}};
            cross(A[i][2], d, t);
            for (int k = 0; k < 3; ++k) {{ v[k] += qd[i]*t[k]; w[k] += qd[i]*A[i][2][k]; }}
        }}
        for (int k = 0; k < 3; ++k) out[k] = g*v[k];
        out[3] = -0.5f*g*(w[0]*e[1] + w[1]*e[2] + w[2]*e[3]);
        out[4] =  0.5f*g*(w[0]*e[0] + w[1]*e[3] - w[2]*e[2]);
        out[5] =  0.5f*g*(w[1]*e[0] + w[2]*e[1] - w[0]*e[3]);
        out[6] =  0.5f*g*(w[2]*e[0] + w[0]*e[2] - w[1]*e[1]);
    }};
    // Joint accelerations qdd = H^-1 (tau - h(q, qd))
    const float *qd = x + 7, *p_peg = x + 14, *e_peg = x + 17, grip = x[21];
    const float zero[7] = {{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}};
    float h[7], qdd[7];
    carry(grip); kinematics(x); centers();
    inverse_dynamics(qd, zero, h);
    factor_inertia();
    for (int i = 0; i < 7; ++i) qdd[i] = u[i] - h[i];
    solve_inertia(qdd);
"""

DYNAMICS = FUNCTIONS + """
    for (int i = 0; i < 7; ++i) { dx[i] = qd[i]; dx[7 + i] = qdd[i]; }
    peg_rate(qd, p_peg, e_peg, grip, dx + 14);
    dx[21] = u[7];
"""

# d(qdd)/dx = -H^-1 d(tau)/dx at fixed qdd. The torque is quadratic in the speeds and linear in the grip, and peg_rate
# is linear in the speeds and affine in the peg pose, so those differences are exact; the joint angles use central differences.
JACOBIAN = FUNCTIONS + """
    float t0[7], t1[7], r0[7], r1[7], y[7];
    auto torque_column = [&](int c, float scale) {
        for (int i = 0; i < 7; ++i) t1[i] = scale*(t0[i] - t1[i]);
        solve_inertia(t1);
        for (int r = 0; r < 7; ++r) Jx[(7 + r)*NX + c] = t1[r];
    };
    for (int c = 0; c < 7; ++c) {
        Jx[c*NX + 7 + c] = 1.f;
        float e[7] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, v[7], s[7];
        e[c] = 1.f;
        peg_rate(e, p_peg, e_peg, grip, r1);
        solve_inertia(e);
        for (int r = 0; r < 7; ++r) { Ju[(7 + r)*NU_CTRL + c] = e[r]; Jx[(14 + r)*NX + 7 + c] = r1[r]; }
        for (int i = 0; i < 7; ++i) { v[i] = qd[i]; s[i] = p_peg[i]; }
        v[c] += 1.f;  inverse_dynamics(v, qdd, t1);
        v[c] -= 2.f;  inverse_dynamics(v, qdd, t0);
        torque_column(7 + c, 0.5f);
        s[c] += 1.f;  peg_rate(qd, s, s + 3, grip, r1);
        s[c] -= 2.f;  peg_rate(qd, s, s + 3, grip, r0);
        for (int r = 0; r < 7; ++r) Jx[(14 + r)*NX + 14 + c] = 0.5f*(r1[r] - r0[r]);
    }
    peg_rate(qd, p_peg, e_peg, 1.f, r1);
    for (int r = 0; r < 7; ++r) Jx[(14 + r)*NX + 21] = r1[r];
    carry(1.f); centers(); inverse_dynamics(qd, qdd, t1);
    carry(0.f); centers(); inverse_dynamics(qd, qdd, t0);
    torque_column(21, 1.f);
    Ju[21*NU_CTRL + 7] = 1.f;
    carry(grip);
    for (int i = 0; i < 7; ++i) y[i] = x[i];
    for (int c = 0; c < 7; ++c) {
        const float eps = 1e-2f;
        y[c] = x[c] + eps; kinematics(y); centers(); inverse_dynamics(qd, qdd, t1); peg_rate(qd, p_peg, e_peg, grip, r1);
        y[c] = x[c] - eps; kinematics(y); centers(); inverse_dynamics(qd, qdd, t0); peg_rate(qd, p_peg, e_peg, grip, r0);
        y[c] = x[c];
        torque_column(c, 0.5f/eps);
        for (int r = 0; r < 7; ++r) Jx[(14 + r)*NX + c] = (r1[r] - r0[r])/(2.f*eps);
    }
"""

# Offset of the peg from the grasp: position in the axes of the hand (across, across, ahead + AHEAD), rotation vector in the world
GRASP_OFFSET = fr3.KINEMATICS + f"""
    kinematics(w);
    const float t[3] = {fr3._c(fr3.PEG_C)}, *peg = w + 14, *e = w + 17, *off = w + {OFFSET};
    const float B[3][3] = {{                                                                  // axes of the peg
        {{1.f - 2.f*(e[2]*e[2] + e[3]*e[3]), 2.f*(e[1]*e[2] + e[0]*e[3]), 2.f*(e[1]*e[3] - e[0]*e[2])}},
        {{2.f*(e[1]*e[2] - e[0]*e[3]), 1.f - 2.f*(e[1]*e[1] + e[3]*e[3]), 2.f*(e[2]*e[3] + e[0]*e[1])}},
        {{2.f*(e[1]*e[3] + e[0]*e[2]), 2.f*(e[2]*e[3] - e[0]*e[1]), 1.f - 2.f*(e[1]*e[1] + e[2]*e[2])}}}};
    for (int k = 0; k < 3; ++k) {{ g[k] = off[k] + t[k] - (k == 2 ? {AHEAD}f : 0.f); g[3 + k] = off[3 + k]; }}
    for (int j = 0; j < 3; ++j) {{
        float c[3];
        cross(A[6][j], B[j], c);
        for (int k = 0; k < 3; ++k) {{ g[k] -= A[6][k][j]*(peg[j] - o[6][j]); g[3 + k] -= 0.5f*c[k]; }}
    }}
"""


# ---------------- Plant: the arm of franka_peg_in_hole_py.py with a gripper ----------------
def rotation(e):
    w, x, y, z = e / np.linalg.norm(e)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def quaternion(R, near):
    """Unit quaternion of R, with the sign closest to near."""
    K = np.array([[np.trace(R), R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]],
                  [0, R[0, 0] - R[1, 1] - R[2, 2], R[0, 1] + R[1, 0], R[0, 2] + R[2, 0]],
                  [0, 0, R[1, 1] - R[0, 0] - R[2, 2], R[1, 2] + R[2, 1]], [0, 0, 0, R[2, 2] - R[0, 0] - R[1, 1]]])
    e = np.linalg.eigh(K, UPLO="U")[1][:, -1]
    return e if e @ near >= 0 else -e


class Plant:
    """The fingers hold the peg once they have closed (grip > 0.85) with the peg between them, and then it moves rigidly with
    the hand, at the offset it was grasped with. When they open, it stays if it stands on its stand and drops otherwise."""

    def __init__(self, q):
        self.arm, self.grip, self.peg = np.r_[q, np.zeros(7)], 0.0, (PEG_START.copy(), DOWN.copy())
        self.e, self.grasp, self.failed = np.array([0.0, 1.0, 0.0, 0.0]), None, None
        self.gaps = {"peg": np.inf, "hand": np.inf, "fingers": np.inf, "stand": np.inf}      # smallest so far, at every substep

    @property
    def state(self):
        self.e = quaternion(self.peg[1], self.e)
        return np.r_[self.arm, self.peg[0], self.e, self.grip]

    def offset(self):
        p, R = fr3.box_pose(self.arm[:7], fr3.PEG_C)
        E = self.peg[1] @ R.T
        return np.r_[(self.peg[0] - p) @ R + [0, 0, AHEAD], 0.5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])]

    def finger_gap(self):
        """Separation of the open hand from the peg."""
        R, p = fr3.link_frames(self.arm[:7])[6]
        return min(fr3.separation(p + R @ c, R, h, *self.peg, fr3.PEG_H) for c, h in OPEN_HAND)

    def step(self, tau, rate, dt):
        off = self.offset() - np.r_[0, 0, AHEAD, 0, 0, 0]
        if self.grasp is None and self.grip > 0.85 and np.linalg.norm(off[:3]) < 0.004 and np.linalg.norm(off[3:]) < 0.05:
            p, R = fr3.box_pose(self.arm[:7], fr3.PEG_C)
            self.grasp = (R.T @ (self.peg[0] - p), R.T @ self.peg[1])
        elif self.grasp is not None and self.grip <= 0.85:
            self.grasp = None
            if np.linalg.norm(self.peg[0] - PEG_START) > 0.003:
                self.failed = "the peg was dropped"
        for _ in range(4):
            self.arm = fr3.plant_step(self.arm, tau, dt / 4, 1, fr3.LINK7_HAND if self.grasp is None else fr3.LINK7_HAND_PEG)
            if self.grasp is not None:
                p, R = fr3.box_pose(self.arm[:7], fr3.PEG_C)
                self.peg = (p + R @ self.grasp[0], R @ self.grasp[1])
            peg, hand = fr3.wall_clearance(self.arm[:7], self.peg)
            now = {"peg": peg, "hand": hand}
            if self.grasp is None and self.grip == 0.0:
                now["fingers"] = self.finger_gap()
            elif self.grasp is not None:
                now["stand"] = fr3.separation(*self.peg, fr3.PEG_H, STAND_P, np.eye(3), STAND_H)
            self.gaps.update({k: min(self.gaps[k], v) for k, v in now.items()})
        self.grip = float(np.clip(self.grip + np.clip(rate, -GRIP_RATE, GRIP_RATE) * dt, 0.0, 1.0))


# ---------------- MPC ----------------
def make_solver(N=75, dt=0.02, sqp=3, admm=300, sqp_tol=1e-3, verbose=True):
    """The solver with its constant target."""
    model = cuda_mpc.ModelSpec(name="PyFrankaPickAndInsert", nx=NX, nu=NU, dynamics_body=DYNAMICS, jacobian_body=JACOBIAN,
                               exact_rk4_jacobian=True)
    # Obstacles of the peg: the walls, and the stand, lowered so that a peg at rest is within REST_TOL of its clearance
    c = np.array([w[0] for w in fr3.WALLS] + [STAND_P - [0, 0, D_MIN - REST_TOL]])
    h = np.array([w[1] for w in fr3.WALLS] + [STAND_H])
    hand, hand_jacobian = fr3.tool_pose(fr3.HAND_C)
    C, d = np.zeros((3, NX + NU), np.float32), np.ones(3, np.float32)
    C[0, [GRIP, OPEN]] = 1.0
    for k in range(2):                                                        # across_k = (axis k of the block) . (peg - hole)
        C[1 + k, PEG_P], C[1 + k, ACROSS + k] = fr3.BLOCK_R[:, k], -1.0
        d[1 + k] = fr3.BLOCK_R[:, k] @ fr3.BLOCK_P
    constraints = [
        cuda_mpc.Box(),
        cuda_mpc.OBCA3D(n_obs=len(c), pose=list(range(14, 21)), obs_min=(c - h).ravel(), obs_max=(c + h).ravel(),
                        obs_rot=[fr3.BLOCK_R] * len(fr3.WALLS) + [np.eye(3)], ego_g=np.repeat(fr3.PEG_H, 2), d_min=D_MIN),
        cuda_mpc.OBCA3D(n_obs=1, pose=hand, jacobian_body=hand_jacobian, obs_min=fr3.BLOCK_P - fr3.BLOCK_H,
                        obs_max=fr3.BLOCK_P + fr3.BLOCK_H, obs_rot=[fr3.BLOCK_R], ego_g=np.repeat(fr3.HAND_H, 2), d_min=fr3.D_MIN_HAND),
        cuda_mpc.NonlinearEquality(rows=6, g_body=GRASP_OFFSET),
        cuda_mpc.AffineEquality(C=C, d=d),
        cuda_mpc.VanishingQuadratic(is_idx=GRIP, indices=list(range(OFFSET, OFFSET + 6)), center=[0, 0, AHEAD, 0, 0, 0], radius=0.002),
        cuda_mpc.VanishingQuadratic(is_idx=OPEN, indices=[14, 15, 16], center=PEG_START.tolist(), radius=REST_TOL),
        cuda_mpc.SecondOrderCone(iz=OFFSET + 2, ix=[OFFSET, OFFSET + 1], slope=1.2)]
    solver = cuda_mpc.compile_solver(model, N=N, constraints=constraints, verbose=verbose)
    solver.set_options(sqp_iterations=sqp, admm_iterations=admm, dt=dt, exit_tol=1e-3, rel_tol=1e-3, sqp_tol=sqp_tol,
                       initial_guess="hold_state")

    def stage(q, dq, p, e, g, tau_arm, tau_wrist, rate, opened, offset_p, offset_r, across):
        return np.r_[[q] * 7, [dq] * 7, [p] * 3, [e] * 4, g, [tau_arm] * 4, [tau_wrist] * 3, rate, opened, [offset_p] * 3, [offset_r] * 3, [across] * 2]
    big = np.full(7, 1e7)
    W = stage(0.0075, 0.07, 20.0, 20.0, 0.0, 1e-4, 1e-3, 1e-3, 0.0, 40.0, 55.0, 20.0)
    rho = stage(3200.0, 50.0, 3e4, 2500.0, 2000.0, 0.03, 2.5, 10.0, 2000.0, 2000.0, 500.0, 1000.0)
    solver.set_cost_and_bounds(Q=W, Q_terminal=W * stage(175.0, 175.0, 105.0, 105.0, 1.0, 1.0, 1.0, 1.0, 1.0, 5.0, 5.0, 105.0),
                               x_min=np.r_[fr3.Q_MIN, -fr3.DQ_MAX, -big, 0, -fr3.TAU_MAX, -GRIP_RATE, 0, -np.full(8, 1e7)],
                               x_max=np.r_[fr3.Q_MAX, fr3.DQ_MAX, big, 1, fr3.TAU_MAX, GRIP_RATE, 1, np.full(8, 1e7)],
                               rho_x=rho[:NX], rho_u=rho[NX:], slack_rho=65.0, nominal_dt=dt)
    solver.set_constraint_params(constraints)

    p_goal = fr3.BLOCK_P + fr3.BLOCK_R[:, 2] * (fr3.BLOCK_H[2] - fr3.DEPTH + fr3.PEG_H[2])
    q_goal = fr3.ik(p_goal, fr3.BLOCK_R @ DOWN, fr3.Q_HOME)
    e_goal = quaternion(fr3.BLOCK_R @ DOWN, np.array([0.0, 1.0, 0.0, 0.0]))
    solver.set_reference(np.r_[q_goal, np.zeros(7), p_goal, e_goal, 1.0, fr3.gravity_torque(q_goal), 0, 0, 0, 0, AHEAD, 0, 0, 0, 0, 0])
    return solver


def run_franka_pick_and_insert(steps=140, dt=0.02, checks=True, hand_start=HAND_START, **solver_args):
    solver = make_solver(dt=dt, **solver_args)
    plant = Plant(fr3.ik(hand_start, DOWN, fr3.Q_HOME))
    u = np.r_[fr3.gravity_torque(plant.arm[:7]), 0.0, 1.0, plant.offset(), (PEG_START - fr3.BLOCK_P) @ fr3.BLOCK_R[:, :2]]
    log = {k: [] for k in ("times", "states", "torques", "horizons", "freqs", "pegs", "plans", "grips", "held")}
    statuses = []
    for k in range(steps):
        x = plant.state
        u, st = solver.solve(x, u)
        u = u.astype(float)
        tau = np.clip(u[:7], -fr3.TAU_MAX, fr3.TAU_MAX)
        plan = solver.predicted_trajectory()[:, :NX].astype(float)
        for name, value in (("times", k * dt), ("states", x[:14]), ("torques", tau), ("horizons", plan[:, :14]), ("freqs", st["freq_hz"]),
                            ("pegs", plant.peg), ("grips", plant.grip), ("held", plant.grasp is not None),
                            ("plans", [v[PEG_P] + fr3.PEG_H[2] * rotation(v[PEG_Q])[:, 2] for v in plan[::3]])):
            log[name].append(value)
        statuses.append(st["status"])
        plant.step(tau, u[7], dt)
        if plant.failed or not np.all(np.isfinite(plant.arm)):
            break
    pegs = log.pop("pegs")
    log = {name: np.array(values) for name, values in log.items()}
    log["pegs"] = pegs

    peg_gap, hand_gap, finger_gap, stand_gap = (plant.gaps[k] for k in ("peg", "hand", "fingers", "stand"))
    depth, offset = fr3.insertion(None, plant.peg)
    inside = [d > fr3.DEPTH - 0.005 and o < fr3.HOLE_H - fr3.PEG_H[0] for d, o in (fr3.insertion(None, peg) for peg in pegs)]
    t_grasp, t_in = (log["times"][int(np.argmax(v))] if np.any(v) else np.nan for v in (log["held"], inside))
    speed = float(np.max(np.abs(log["states"][:, 7:14]) / fr3.DQ_MAX))
    p99_ms, max_ms = tail_solve_ms(freq_hz=log["freqs"])
    print(f"[py franka pick and insert] steps={len(log['states'])} | med_freq={median_solve_hz(freq_hz=log['freqs']):.1f} Hz | "
          f"p99={p99_ms:.2f} ms max={max_ms:.2f} ms | {status_summary(statuses)} | grasped_at={t_grasp:.2f} s inserted_at={t_in:.2f} s "
          f"depth={1000 * depth:.1f} mm offset={1000 * offset:.2f} mm | min_clearance peg={1000 * peg_gap:.2f} mm "
          f"hand={1000 * hand_gap:.1f} mm fingers={1000 * finger_gap:.1f} mm stand={1000 * stand_gap:.2f} mm | max_speed={100 * speed:.0f}%")

    if checks:
        assert plant.failed is None, plant.failed
        assert np.all(np.isfinite(plant.arm)), "the simulation diverged"
        assert peg_gap > 0.0, f"the peg hit a wall ({1000 * peg_gap:.2f} mm)"
        assert hand_gap > 0.0, f"the hand hit the block ({1000 * hand_gap:.1f} mm)"
        assert finger_gap > 0.0, f"the open hand hit the peg ({1000 * finger_gap:.1f} mm)"
        assert stand_gap > -1e-4, f"the held peg hit its stand ({1000 * stand_gap:.2f} mm)"
        assert abs(depth - fr3.DEPTH) < 0.002 and offset < 0.0015, f"peg not inserted (depth {1000 * depth:.1f} mm, offset {1000 * offset:.2f} mm)"
        assert np.abs(plant.arm[7:]).max() < 0.05, f"arm still moving ({np.abs(plant.arm[7:]).max():.2f} rad/s)"
        assert speed < 1.10, f"joint speed over its limit ({100 * speed:.0f}%)"
    return log


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--gif", default=None, help="write an animation to this path")
    ap.add_argument("--show", action="store_true", help="play the animation in a window instead of saving it")
    ap.add_argument("--no-checks", action="store_true", help="testing: run without failure checks or assertions")
    ap.add_argument("--sqp-tol", type=float, default=1e-3, help="outer SQP early-exit tolerance on max relative trajectory step (0: off)")
    args = ap.parse_args()
    log = run_franka_pick_and_insert(checks=not args.no_checks, sqp_tol=args.sqp_tol)
    if args.gif or args.show:
        fr3.render_gif(args.gif, log, show=args.show, title="Franka FR3 Peg Pick-and-Insert (No Grasp Schedule)",
                       stand=(STAND_P, STAND_H), d_min=D_MIN)


if __name__ == "__main__":
    main()
