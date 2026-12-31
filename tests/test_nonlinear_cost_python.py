#!/usr/bin/env python3
# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/Robora-Lab/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
# B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
# arXiv:2608.03051, 2026.

"""End-to-end Python tests for NonlinearCost, ScalarNonlinearCost, .at_nodes(), runtime updates,
OBCA auto-lifting, and Multi-Branch selection with nonlinear costs."""

import math
import os
import sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "python"))
import cuda_mpc


def two_link_model():
    return cuda_mpc.ModelSpec(
        name="PyTwoLinkArm",
        nx=4,
        nu=2,
        dynamics_body="""
            dx[0] = x[2];
            dx[1] = x[3];
            dx[2] = u[0] - 0.1f * x[2] - 0.2f * sinf(x[0]);
            dx[3] = u[1] - 0.1f * x[3] - 0.1f * sinf(x[0] + x[1]);
        """,
    )


def test_fk_analytic_vs_fd_and_runtime():
    N = 25
    arm = two_link_model()
    r_body = """
        float q1 = x[0], q12 = x[0] + x[1];
        r[0] = p[2] * cosf(q1) + p[3] * cosf(q12) - p[0];
        r[1] = p[2] * sinf(q1) + p[3] * sinf(q12) - p[1];
    """
    j_body = """
        float q1 = x[0], q12 = x[0] + x[1];
        float s1 = sinf(q1), c1 = cosf(q1), s12 = sinf(q12), c12 = cosf(q12);
        J[0 * NX_BAR + 0] = -p[2] * s1 - p[3] * s12;
        J[0 * NX_BAR + 1] = -p[3] * s12;
        J[1 * NX_BAR + 0] =  p[2] * c1 + p[3] * c12;
        J[1 * NX_BAR + 1] =  p[3] * c12;
    """
    c_fd = cuda_mpc.NonlinearCost(rows=2, r_body=r_body, weights=[25.0, 25.0], params=[1.2, 0.7, 1.0, 0.8])
    c_an = cuda_mpc.NonlinearCost(rows=2, r_body=r_body, jacobian_body=j_body, weights=[25.0, 25.0], params=[1.2, 0.7, 1.0, 0.8])
    c_or = cuda_mpc.ScalarNonlinearCost(
        eval_body="cost = p[0] * (1.0f - cosf(x[0] + x[1] - p[1]));",
        grad_body="float s = p[0] * sinf(x[0] + x[1] - p[1]); g[0] = s; g[1] = s;",
        reg=2.0,
        params=[2.0, 0.8],
    ).at_nodes([N])

    s_fd = cuda_mpc.compile_solver(arm, N=N, costs=[c_fd, c_or])
    s_an = cuda_mpc.compile_solver(arm, N=N, costs=[c_an, c_or])
    assert s_fd.num_nonlinear_costs == 2

    for s in (s_fd, s_an):
        s.set_options(sqp_iterations=12, admm_iterations=1200, dt=0.08, rho=15.0, exit_tol=1e-5)
        s.set_cost(Q=[0.0, 0.0, 0.3, 0.3], R=[0.1, 0.1])
        s.set_reference([0.0, 0.0, 0.0, 0.0])

    x0 = [0.2, 0.3, 0.0, 0.0]
    u0 = [0.0, 0.0]
    s_fd.solve(x0, u0)
    s_an.solve(x0, u0)

    t_fd = s_fd.predicted_trajectory()
    t_an = s_an.predicted_trajectory()
    diff = float(np.max(np.abs(t_fd - t_an)))
    q1, q2 = float(t_an[-1, 0]), float(t_an[-1, 1])
    ee_err = math.hypot(math.cos(q1) + 0.8 * math.cos(q1 + q2) - 1.2,
                        math.sin(q1) + 0.8 * math.sin(q1 + q2) - 0.7)
    assert diff < 1e-2, f"FD vs analytic mismatch: {diff}"
    assert ee_err < 0.15, f"FK error too large: {ee_err}"

    # Runtime update via set_cost_params (zero recapture)
    c_an_new = cuda_mpc.NonlinearCost(rows=2, r_body=r_body, jacobian_body=j_body, weights=[25.0, 25.0], params=[0.5, 1.3, 1.0, 0.8])
    s_an.set_cost_params([c_an_new, c_or])
    s_an.solve(x0, u0)
    t2 = s_an.predicted_trajectory()
    q1, q2 = float(t2[-1, 0]), float(t2[-1, 1])
    ee_err2 = math.hypot(math.cos(q1) + 0.8 * math.cos(q1 + q2) - 0.5,
                         math.sin(q1) + 0.8 * math.sin(q1 + q2) - 1.3)
    assert ee_err2 < 0.15, f"Runtime set_cost_params error: {ee_err2}"

    # Fast-path packed per-node stage cost params
    rows = np.empty((N + 1, s_an._n_cost_params), dtype=np.float32)
    for k in range(N + 1):
        a = k / N
        ck = cuda_mpc.NonlinearCost(rows=2, r_body=r_body, jacobian_body=j_body,
                                    weights=[25.0, 25.0], params=[(1 - a) * 1.2 + a * 0.4, (1 - a) * 0.4 + a * 1.2, 1.0, 0.8])
        rows[k] = s_an.pack_cost_params([ck, c_or])
    s_an.set_stage_cost_params(rows)
    s_an.solve(x0, u0)
    t3 = s_an.predicted_trajectory()
    q1, q2 = float(t3[-1, 0]), float(t3[-1, 1])
    ee_err3 = math.hypot(math.cos(q1) + 0.8 * math.cos(q1 + q2) - 0.4,
                         math.sin(q1) + 0.8 * math.sin(q1 + q2) - 1.2)
    assert ee_err3 < 0.15, f"Stage cost params error: {ee_err3}"
    s_an.clear_stage_cost_params()
    s_an.clear_stage_cost_mask()
    print(f"[py 1. FK + Scalar + runtime + stage] diff={diff:.2e} e1={ee_err:.3f} e2={ee_err2:.3f} e3={ee_err3:.3f}  ok")


def test_multi_branch_double_well():
    N, K = 25, 4
    cart = cuda_mpc.ModelSpec(
        name="PyCart1D",
        nx=2,
        nu=1,
        is_lti=True,
        dynamics_body="dx[0] = x[1]; dx[1] = u[0];",
    )
    well = cuda_mpc.ScalarNonlinearCost(
        eval_body="float d = x[0]*x[0] - 4.0f; cost = 0.5f*d*d - 1.5f*x[0] + 3.5f + 0.05f*u[0]*u[0];",
        grad_body="g[0] = 2.0f*x[0]*(x[0]*x[0] - 4.0f) - 1.5f; g[2] = 0.1f*u[0];",
        hessian_body="H[0*NX_BAR + 0] = fmaxf(0.0f, 6.0f*x[0]*x[0] - 8.0f); H[2*NX_BAR + 2] = 0.1f;",
        reg=8.0,
    )
    solver = cuda_mpc.compile_solver(cart, N=N, num_branches=K, costs=well)
    solver.set_options(sqp_iterations=12, admm_iterations=1000, dt=0.08, rho=10.0)
    solver.set_cost(Q=[0.0, 0.05], R=[0.0])
    solver.set_reference([0.0, 0.0])

    for b, tgt in enumerate([-2.0, 2.0, -1.5, 1.5]):
        x_seed = np.zeros((N + 1, 2), dtype=np.float32)
        x_seed[:, 0] = np.linspace(0.0, tgt, N + 1)
        solver.set_branch_seed_trajectory(b, x_seed)

    _, stats = solver.solve([0.0, 0.0], [0.0])
    ms = solver.branch_metrics()
    traj = solver.predicted_trajectory()
    assert traj[-1, 0] > 1.5, f"Expected positive global well, got x_N={traj[-1, 0]}"
    assert ms[1]["cost"] < ms[0]["cost"] - 50.0, f"Nonlinear cost scoring failed: {ms}"
    assert stats["best_branch"] in (1, 3), f"Expected branch 1 or 3 to win, got {stats['best_branch']}"
    print(f"[py 2. Multi-Branch + NL cost       ] winner=B{stats['best_branch']} xN={traj[-1,0]:.3f} J0={ms[0]['cost']:.1f} J1={ms[1]['cost']:.1f}  ok")


def test_obca_lifted_with_nonlinear_cost():
    N = 35
    car = cuda_mpc.ModelSpec(
        name="PyCarNL",
        nx=4,
        nu=2,
        dynamics_body="""
            dx[0] = x[3] * cosf(x[2]);
            dx[1] = x[3] * sinf(x[2]);
            dx[2] = u[1];
            dx[3] = u[0];
        """,
    )
    obca = cuda_mpc.OBCA(
        n_obs=1,
        pose=[0, 1, 2],
        obs_min=[1.6, -0.35],
        obs_max=[2.4, 0.45],
        ego_g=[0.3, 0.3, 0.2, 0.2],
        d_min=0.1,
    )
    pose_cost = cuda_mpc.NonlinearCost(
        rows=3,
        r_body="r[0] = x[0] - p[0]; r[1] = x[1] - p[1]; r[2] = sinf(0.5f * (x[2] - p[2]));",
        weights=[3.0, 3.0, 1.0],
        params=[4.0, 0.0, 0.0],
    )
    solver = cuda_mpc.compile_solver(car, N=N, constraints=[obca], costs=[pose_cost])
    assert solver.n_slack > 0
    solver.set_options(sqp_iterations=8, admm_iterations=1500, dt=0.1, rho=300.0)
    solver.set_cost(Q=[0.0, 0.0, 0.0, 0.2], R=[0.2, 0.2])
    solver.set_reference([0.0, 0.0, 0.0, 0.0])

    init = np.zeros((N + 1, 6), dtype=np.float32)
    a = np.linspace(0.0, 1.0, N + 1)
    init[:, 0] = 4.0 * a
    init[:, 1] = 1.2 * np.sin(np.pi * a)
    init[:, 3] = 1.2
    solver.set_initial_trajectory(init)
    solver.solve([0.0, 0.0, 0.0, 0.5], [0.0, 0.0])
    X = solver.predicted_trajectory()
    dx = np.maximum(0.0, np.abs(X[1:, 0] - 2.0) - 0.4)
    dy = np.maximum(0.0, np.abs(X[1:, 1] - 0.05) - 0.4)
    min_clear = float(np.min(np.hypot(dx, dy)))
    goal_err = float(math.hypot(X[-1, 0] - 4.0, X[-1, 1]))
    assert min_clear > 0.15, f"OBCA clearance violated: {min_clear}"
    assert goal_err < 0.35, f"OBCA goal err too large: {goal_err}"
    print(f"[py 3. OBCA LIFT + NL cost          ] min_clear={min_clear:.3f} goal_err={goal_err:.3f}  ok")


def main():
    test_fk_analytic_vs_fd_and_runtime()
    test_multi_branch_double_well()
    test_obca_lifted_with_nonlinear_cost()
    print("\nPYTHON_NONLINEAR_COST_TEST PASS")


if __name__ == "__main__":
    main()
