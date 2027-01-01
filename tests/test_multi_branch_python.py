#!/usr/bin/env python3
# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/Robora-Lab/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
# B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
# arXiv:2608.03051, 2026.

"""Regression tests for multi-branch GPU MPC (num_branches > 1) in Python."""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
import cuda_mpc


def _point_mass_model():
    return cuda_mpc.ModelSpec(
        name="PyMBPointMass2D",
        nx=4,
        nu=2,
        is_lti=True,
        dynamics_body="dx[0] = x[2]; dx[1] = x[3]; dx[2] = u[0]; dx[3] = u[1];",
        jacobian_body="Jx[0*4+2] = 1.0f; Jx[1*4+3] = 1.0f; Ju[2*2+0] = 1.0f; Ju[3*2+1] = 1.0f;",
    )


def test_solve_batch_matches_single():
    model = cuda_mpc.models.pendulum()
    box = cuda_mpc.Box(u_min=[-30.0], u_max=[30.0])
    N, K = 50, 4
    s_batch = cuda_mpc.compile_solver(model, N=N, constraints=[box], num_branches=K)
    singles = [cuda_mpc.compile_solver(model, N=N, constraints=[box], num_branches=1) for _ in range(K)]

    for s in [s_batch] + singles:
        s.set_options(sqp_iterations=4, admm_iterations=200, dt=0.02, exit_tol=1e-4, rel_tol=1e-4,
                      rho_x=[5000.0, 500.0], rho_u=[0.5])
        s.set_cost(Q=[100.0, 10.0], R=[0.1])
        s.set_reference([0.0, 0.0])

    xs = np.array([[1.1, 0.0], [-0.8, 0.3], [0.4, -0.7], [-1.3, -0.2]], dtype=np.float32)
    us = np.zeros((K, 1), dtype=np.float32)
    u_batch, st_batch = s_batch.solve_batch(xs, us)
    assert u_batch.shape == (K, 1) and len(st_batch) == K
    for b in range(K):
        u_ref, _ = singles[b].solve(xs[b], us[b])
        assert np.allclose(u_batch[b], u_ref, atol=1e-5), f"branch {b}: {u_batch[b]} vs {u_ref}"
    print("[ok] Python solve_batch(K=4) matches 4x K=1")


def test_multi_homotopy_and_metrics():
    model = _point_mass_model()
    box = cuda_mpc.Box(x_min=[-5, -4, -3, -3], x_max=[5, 4, 3, 3], u_min=[-4, -4], u_max=[4, 4])
    obs = cuda_mpc.NonlinearInequality(
        rows=1,
        params=[0.0, -0.35, 1.3],
        g_body="float dx = w[0] - p[0], dy = w[1] - p[1]; g[0] = p[2] * p[2] - (dx * dx + dy * dy);",
    )
    N, K = 40, 4
    solver = cuda_mpc.compile_solver(model, N=N, constraints=[box, obs], num_branches=K)
    solver.set_options(sqp_iterations=6, admm_iterations=250, dt=0.1, exit_tol=1e-4, rel_tol=1e-4, rho=50.0)
    solver.set_cost(Q=[10.0, 10.0, 1.0, 1.0], R=[0.2, 0.2], Q_terminal=[100.0, 100.0, 10.0, 10.0])
    solver.set_reference([3.0, 0.0, 0.0, 0.0])
    solver.set_branch_configs([
        cuda_mpc.BranchConfig(seed="shift_best", rho_scale=1.0),
        cuda_mpc.BranchConfig(seed="seed_trajectory", rho_scale=1.0),
        cuda_mpc.BranchConfig(seed="seed_trajectory", rho_scale=1.0),
        cuda_mpc.BranchConfig(seed="hold_state", rho_scale=1.0),
    ])
    solver.set_branch_selector(switch_margin=0.02)

    a = np.linspace(0.0, 1.0, N + 1, dtype=np.float32)
    for b, peak in ((1, +2.2), (2, -2.6)):
        seed_x = np.zeros((N + 1, 4), dtype=np.float32)
        seed_x[:, 0] = -3.0 + 6.0 * a
        seed_x[:, 1] = peak * np.sin(np.pi * a)
        seed_x[:, 2] = 1.5
        solver.set_branch_seed_trajectory(b, seed_x)

    u, st = solver.solve([-3.0, 0.0, 0.0, 0.0], [0.0, 0.0])
    assert u.shape == (2,) and np.all(np.isfinite(u))
    ms = solver.branch_metrics()
    assert len(ms) == K
    assert ms[1]["feasible"] and ms[2]["feasible"]
    assert ms[1]["cost"] < ms[2]["cost"], f"expected upper < lower: {ms[1]['cost']} vs {ms[2]['cost']}"
    assert st["best_branch"] != 2

    all_tr = solver.all_branch_trajectories()
    assert all_tr.shape == (K, N + 1, 6)
    win_tr = solver.predicted_trajectory()
    b_tr = solver.branch_trajectory(st["best_branch"])
    assert np.allclose(win_tr, b_tr, atol=1e-6)
    print(f"[ok] Python multi-homotopy (best={st['best_branch']}, J_up={ms[1]['cost']:.1f} < J_lo={ms[2]['cost']:.1f})")

    # Verify sqp_grace works via Python set_branch_selector without breaking solution quality
    solver.set_options(sqp_iterations=8, admm_iterations=250, dt=0.1, exit_tol=1e-4, rel_tol=1e-4, sqp_tol=1e-3, rho=50.0)
    solver.set_branch_selector(switch_margin=0.02, sqp_grace=1)
    u2, st2 = solver.solve([-2.85, 0.05, 1.5, 0.1], u)
    assert np.all(np.isfinite(u2)) and st2["best_branch"] != 2
    print(f"[ok] Python sqp_grace=1 (best={st2['best_branch']}, sqp_used={st2['sqp_iters_used']})")


def _obstacle_solver(K, N=40, **options):
    model = _point_mass_model()
    box = cuda_mpc.Box(x_min=[-5, -4, -3, -3], x_max=[5, 4, 3, 3], u_min=[-4, -4], u_max=[4, 4])
    obs = cuda_mpc.NonlinearInequality(
        rows=1, params=[0.0, -0.35, 1.3],
        g_body="float dx = w[0] - p[0], dy = w[1] - p[1]; g[0] = p[2] * p[2] - (dx * dx + dy * dy);")
    s = cuda_mpc.compile_solver(model, N=N, constraints=[box, obs], num_branches=K)
    s.set_options(**{**dict(sqp_iterations=6, admm_iterations=250, dt=0.1, rho=50.0), **options})
    s.set_cost(Q=[10.0, 10.0, 1.0, 1.0], R=[0.2, 0.2], Q_terminal=[100.0, 100.0, 10.0, 10.0])
    s.set_reference([3.0, 0.0, 0.0, 0.0])
    return s


def _detour(peak, N=40):
    a = np.linspace(0.0, 1.0, N + 1)
    return np.stack([-3 + 6 * a, peak * np.sin(np.pi * a), np.full(N + 1, 1.5), np.zeros(N + 1)], axis=1)


X0, U0 = [-3.0, 0.0, 0.0, 0.0], [0.0, 0.0]


def test_switched_off_constraint_does_not_count():
    s = _obstacle_solver(2, admm_iterations=1500, sqp_tol=1e-3, exit_tol=1e-4)
    mask = np.ones((s.N + 1, 2), dtype=bool)
    mask[:, 1] = False  # straight through the obstacle
    s.set_stage_constraint_mask(mask)
    s.solve(X0, U0)
    assert all(m["cons_viol"] == 0.0 and m["feasible"] for m in s.branch_metrics()), s.branch_metrics()
    print("[ok] a constraint switched off by the per-node mask does not count in the selection")


def test_diverged_branch_restarts():
    s = _obstacle_solver(2)
    s.solve(X0, U0)
    s.set_branch_reference(1, np.full((s.N + 1, 4), np.nan))
    s.solve(X0, U0)
    assert not np.isfinite(s.branch_metrics()[1]["cost"])
    s.clear_branch_references()
    u, _ = s.solve(X0, U0)
    assert np.isfinite(u).all() and np.isfinite(s.branch_metrics()[1]["cost"])
    print("[ok] a diverged branch starts afresh in the next solve")


def test_cleared_branch_references_stay_cleared():
    other, goal = [3.0, 1.0, 0.0, 0.0], [2.0, -1.0, 0.0, 0.0]
    used, fresh = _obstacle_solver(3), _obstacle_solver(3)
    for b in range(3):
        used.set_branch_reference(b, np.tile([0.0, 3.0, 0.0, 0.0], (used.N + 1, 1)))
    used.solve(X0, U0)
    used.clear_branch_references()
    used.reset()
    for s in (used, fresh):
        s.set_reference(other)
        s.set_branch_reference(1, np.tile(goal, (s.N + 1, 1)))  # the others follow the shared reference
        s.solve(X0, U0)
    assert np.array_equal(used.all_branch_trajectories(), fresh.all_branch_trajectories())
    print("[ok] cleared branch references do not come back with a new one for another branch")


def test_seeds_hold_without_warm_start():
    s = _obstacle_solver(3, warm_start="off")
    s.set_branch_configs([cuda_mpc.BranchConfig("shift_best")] + 2 * [cuda_mpc.BranchConfig("seed_trajectory")])
    s.set_branch_seed_trajectory(1, _detour(+2.2))
    s.set_branch_seed_trajectory(2, _detour(-2.6))
    for _ in range(3):
        s.solve(X0, U0)
        y = s.all_branch_trajectories()[:, s.N // 4, 1]
        assert y[1] > 0.0 > y[2], y
    print("[ok] seed trajectories are used in every solve, also with warm_start='off'")


def test_batch_uses_given_plan():
    multi, one = _obstacle_solver(2), _obstacle_solver(1)
    for s in (multi, one):
        s.set_initial_trajectory(np.hstack([_detour(+2.2), np.zeros((s.N + 1, 2))]))
    u, _ = one.solve(X0, U0)
    us, _ = multi.solve_batch([X0, X0], [U0, U0])
    assert np.allclose(us, u, atol=1e-5), (us, u)
    print("[ok] solve_batch starts from set_initial_trajectory as solve does")


def test_no_waiting_for_other_branches():
    """sqp_grace = 0: no branch runs more ADMM iterations than the previous winner's, and runs repeat exactly."""
    def drive():
        s = _obstacle_solver(4, sqp_iterations=10, sqp_tol=1e-3, exit_tol=1e-3, rel_tol=1e-3)
        s.set_branch_configs([cuda_mpc.BranchConfig("shift_best"), cuda_mpc.BranchConfig("shift_own"),
                              cuda_mpc.BranchConfig("seed_trajectory"), cuda_mpc.BranchConfig("hold_state")])
        s.set_branch_seed_trajectory(1, _detour(+2.2))
        s.set_branch_seed_trajectory(2, _detour(-2.6))
        x, u, log = np.array(X0), np.array(U0), []
        for k in range(15):
            u, _ = s.solve(x, u)
            iters = [m["iters"] for m in s.branch_metrics()]
            assert k == 0 or max(iters) == iters[0], iters
            log.append(np.concatenate([u, iters, s.all_branch_trajectories().ravel()]))
            x = x + 0.1 * np.concatenate([x[2:], u])
        return np.array(log)
    assert np.array_equal(drive(), drive())
    print("[ok] sqp_grace=0: a solve runs only the previous winner's iterations, and repeats exactly")


def _rectangle_distance(p, half_p, q, half_q):
    """Distance of two rectangles (center x, y and angle), 0 if they overlap (sampled along the edges)."""
    def corners(c, h):
        R = np.array([[np.cos(c[2]), -np.sin(c[2])], [np.sin(c[2]), np.cos(c[2])]])
        return np.array([[h[0], h[1]], [h[0], -h[1]], [-h[0], -h[1]], [-h[0], h[1]]]) @ R.T + c[:2]
    def to_box(points, c, h):
        R = np.array([[np.cos(c[2]), -np.sin(c[2])], [np.sin(c[2]), np.cos(c[2])]])
        return np.linalg.norm(np.maximum(np.abs((points - c[:2]) @ R) - h, 0.0), axis=1).min()
    return min(to_box(corners(p, half_p), q, half_q), to_box(corners(q, half_q), p, half_p))


def test_obca_plans_and_distance():
    """A given plan gets OBCA duals that fit it, so the solve keeps its way around; and the violation reported for
    a plan is the true distance to rotated obstacles."""
    obs = [(4.0, 0.0, 0.4), (9.0, 3.0, -0.7)]
    half = np.array([1.5, 1.0])
    obca = cuda_mpc.OBCA(n_obs=2, pose=[0, 1, 2], obs_min=np.ravel([np.array(o[:2]) - half for o in obs]),
                         obs_max=np.ravel([np.array(o[:2]) + half for o in obs]), obs_theta=[o[2] for o in obs],
                         ego_g=[3.0, 1.0, 0.9, 0.9], d_min=0.3)
    N = 40
    s = cuda_mpc.compile_solver(cuda_mpc.models.bicycle(wheelbase=2.5), N=N, num_branches=2, constraints=[
        cuda_mpc.Box(u_min=[-3.0, -0.6], u_max=[3.0, 0.6]), obca])
    s.set_cost(Q=[0.1, 0.1, 0.1, 0.1], R=[0.1, 1.0], Q_terminal=[50.0, 50.0, 50.0, 5.0])
    s.set_reference([12.0, 0.0, 0.0, 0.0])
    a = np.linspace(0.0, 1.0, N + 1)
    below = np.stack([-4 + 16 * a, -5.0 * np.sin(np.pi * a), 0 * a, np.full(N + 1, 2.0)], axis=1)
    for iters in (3, 400):
        s.reset()
        s.set_options(sqp_iterations=1 if iters == 3 else 15, admm_iterations=iters, dt=0.2, rho=200.0)
        s.set_branch_seed_trajectory(1, below)
        s.solve([-4.0, 0.0, 0.0, 0.0], [0.0, 0.0])
        plans, ms = s.all_branch_trajectories(), s.branch_metrics()
        for b in range(2):
            c, sn = np.cos(plans[b, 1:, 2]), np.sin(plans[b, 1:, 2])  # node 0 is given
            centers = np.stack([plans[b, 1:, 0] + c, plans[b, 1:, 1] + sn, plans[b, 1:, 2]], axis=1)
            dist = min(_rectangle_distance(p, np.array([2.0, 0.9]), np.array(o), half) for p in centers for o in obs)
            if dist > 0.0:
                assert abs(ms[b]["cons_viol"] - max(0.3 - dist, 0.0)) < 2e-3, (b, dist, ms[b])
            else:
                assert ms[b]["cons_viol"] >= 0.3 - 1e-3, (b, dist, ms[b])
    assert ms[1]["feasible"] and plans[1, N // 2, 1] < -1.0, ms[1]
    print("[ok] OBCA: a given plan keeps its way around rotated obstacles, and its violation is the true distance")


def main():
    test_no_waiting_for_other_branches()
    test_obca_plans_and_distance()
    test_switched_off_constraint_does_not_count()
    test_diverged_branch_restarts()
    test_cleared_branch_references_stay_cleared()
    test_seeds_hold_without_warm_start()
    test_batch_uses_given_plan()
    test_solve_batch_matches_single()
    test_multi_homotopy_and_metrics()
    print("\nALL PYTHON MULTI-BRANCH TESTS PASSED")


if __name__ == "__main__":
    main()

