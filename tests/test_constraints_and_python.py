#!/usr/bin/env python3
# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/Robora-Lab/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
# B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
# arXiv:2608.03051, 2026.

"""
Comprehensive GPU mathematical & end-to-end verification of:
  1. All 5 exact closed-form constraint primitives (Box, SecondOrderCone, L2Ball,
     LinearInequality, AffineEquality) under anisotropic ADMM metrics — verified
     directly against an independent SciPy SLSQP exact global optimum!
  2. Runtime constraint parameter updates without recompilation.
  3. Anisotropic 3D SecondOrderCone (DIM_X=2 with distinct radial weights rho_0 != rho_1).
  4. Arbitrary user nonlinear dynamics (unicycle) using automatic GPU central
     finite-difference Jacobians (no hand-written Jacobian!).
  5. Arbitrary N_OBS = 5 OBCA exact per-obstacle slack splitting (COPIES = 2 + N_OBS = 7)
     composed with L2Ball.
"""
import os
import sys
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
import cuda_mpc


def test_all_5_primitives_vs_scipy_optimum(custom_E=None, label="5-primitives vs SciPy", admm_iterations=15000):
    """
    Solve an LTI 2D double-integrator MPC problem simultaneously subject to:
      - Box bounds on states and controls
      - LinearInequality (4 coupled halfspaces: |px + py| <= 1.2, |px - py| <= 1.2)
      - AffineEquality (ax - 0.5 * ay = 0.1)
      - L2Ball on velocity (sqrt(vx^2 + vy^2) <= 0.8) under anisotropic rho_x
      - SecondOrderCone (|py| <= 0.35 * px) under anisotropic rho_x
    Verify exact match against SciPy SLSQP global optimum AND runtime parameter updates!
    With custom_E, the same problem is solved with a non-unit diagonal preconditioner E,
    so every projection must be exact in the metric rho * E^2 of the physical variables.
    """
    model = cuda_mpc.ModelSpec(
        name="PyTestDoubleInt2D",
        nx=4,
        nu=2,
        is_lti=True,
        dynamics_body="""
        dx[0] = x[2];
        dx[1] = x[3];
        dx[2] = u[0];
        dx[3] = u[1];
        """,
        jacobian_body="""
        Jx[0 * NX + 2] = 1.0f;
        Jx[1 * NX + 3] = 1.0f;
        Ju[2 * NU_CTRL + 0] = 1.0f;
        Ju[3 * NU_CTRL + 1] = 1.0f;
        """,
    )

    A_ineq = np.array([
        [ 1.0,  1.0, 0.0, 0.0, 0.0, 0.0],
        [-1.0, -1.0, 0.0, 0.0, 0.0, 0.0],
        [ 1.0, -1.0, 0.0, 0.0, 0.0, 0.0],
        [-1.0,  1.0, 0.0, 0.0, 0.0, 0.0],
    ], dtype=np.float32)
    b_ineq = np.array([1.2, 1.2, 1.2, 1.2], dtype=np.float32)
    A_eq = np.array([[0.0, 0.0, 0.0, 0.0, 1.0, -0.5]], dtype=np.float32)
    b_eq = np.array([0.1], dtype=np.float32)

    constraints = [
        cuda_mpc.Box(),
        cuda_mpc.LinearInequality(A_ineq, b_ineq),
        cuda_mpc.AffineEquality(A_eq, b_eq),
        cuda_mpc.L2Ball(indices=(2, 3), radius=0.8),
        cuda_mpc.SecondOrderCone(iz=0, ix=[1], slope=0.35, offset=0.0),
    ]

    N = 10
    dt = 0.1
    solver = cuda_mpc.compile_solver(model, N=N, constraints=constraints)
    solver.set_options(sqp_iterations=1, admm_iterations=admm_iterations, dt=dt, exit_tol=1e-9, rel_tol=0.0)

    Q = np.array([10.0, 10.0, 1.0, 1.0, 0.5, 0.5], dtype=np.float64)
    QT = np.array([50.0, 50.0, 5.0, 5.0, 0.5, 0.5], dtype=np.float64)
    ref = np.array([2.5, 1.5, 0.0, 0.0, 0.1, 0.0], dtype=np.float64)
    solver.set_cost_and_bounds(
        Q=Q, Q_terminal=QT,
        x_min=[-3.0, -3.0, -2.0, -2.0, -3.0, -3.0],
        x_max=[ 3.0,  3.0,  2.0,  2.0,  3.0,  3.0],
        rho_x=[40.0, 12.0, 30.0, 10.0],
        rho_u=[30.0, 10.0],
        Wdu=[0.0, 0.0],
        nominal_dt=dt,
        custom_E=custom_E,
    )
    solver.set_constraint_params(constraints)
    solver.set_reference(ref)

    x0 = np.array([0.2, 0.0, 0.0, 0.0], dtype=np.float64)
    u_gpu, st = solver.solve(x0, [0.1, 0.0])
    tr = solver.predicted_trajectory()

    # Exact SciPy SLSQP ground truth
    Ad = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)
    Bd = np.array([[0.5 * dt * dt, 0], [0, 0.5 * dt * dt], [dt, 0], [0, dt]], dtype=np.float64)

    def rollout(U_flat):
        U = U_flat.reshape(N, 2)
        X = np.zeros((N + 1, 4))
        X[0] = x0
        for k in range(N):
            X[k + 1] = Ad @ X[k] + Bd @ U[k]
        return X, U

    def obj(U_flat):
        X, U = rollout(U_flat)
        c = 0.0
        for k in range(N):
            w = Q if k < N - 1 else QT
            z = np.concatenate([X[k + 1], U[k]])
            c += 0.5 * np.sum(w * (z - ref) ** 2)
        return c

    cons = []
    for k in range(N):
        cons.append({"type": "eq", "fun": lambda u, k=k: u[2 * k] - 0.5 * u[2 * k + 1] - 0.1})
        cons.append({"type": "ineq", "fun": lambda u, k=k: 1.2 - (rollout(u)[0][k + 1, 0] + rollout(u)[0][k + 1, 1])})
        cons.append({"type": "ineq", "fun": lambda u, k=k: 1.2 + (rollout(u)[0][k + 1, 0] + rollout(u)[0][k + 1, 1])})
        cons.append({"type": "ineq", "fun": lambda u, k=k: 1.2 - (rollout(u)[0][k + 1, 0] - rollout(u)[0][k + 1, 1])})
        cons.append({"type": "ineq", "fun": lambda u, k=k: 1.2 + (rollout(u)[0][k + 1, 0] - rollout(u)[0][k + 1, 1])})
        cons.append({"type": "ineq", "fun": lambda u, k=k: 0.8 ** 2 - (rollout(u)[0][k + 1, 2] ** 2 + rollout(u)[0][k + 1, 3] ** 2)})
        cons.append({"type": "ineq", "fun": lambda u, k=k: 0.35 * rollout(u)[0][k + 1, 0] - rollout(u)[0][k + 1, 1]})
        cons.append({"type": "ineq", "fun": lambda u, k=k: 0.35 * rollout(u)[0][k + 1, 0] + rollout(u)[0][k + 1, 1]})

    res = minimize(obj, np.zeros(2 * N), method="SLSQP", bounds=[(-3.0, 3.0)] * (2 * N), constraints=cons, options={"ftol": 1e-12, "maxiter": 1000})
    assert res.success
    X_sci, U_sci = rollout(res.x)

    cost_gpu = obj(tr[1:N + 1, 4:6].reshape(-1))
    rel_cost_err = abs(cost_gpu - res.fun) / res.fun
    max_x_err = float(np.max(np.abs(tr[1:N + 1, :4] - X_sci[1:])))
    max_eq_viol = float(np.max(np.abs((tr[1:N + 1, 4] - 0.5 * tr[1:N + 1, 5]) - 0.1)))
    max_soc_viol = float(np.max(np.abs(tr[1:N + 1, 1]) - 0.35 * tr[1:N + 1, 0]))

    print(
        f"[{label}]  cost_gpu={cost_gpu:.4f} vs cost_sci={res.fun:.4f} "
        f"(rel={rel_cost_err:.2e}) | max|dX|={max_x_err:.2e} | eq_viol={max_eq_viol:.2e} | soc_viol={max_soc_viol:.2e}"
    )
    assert rel_cost_err < 1e-4, f"Cost mismatch vs SciPy: {rel_cost_err}"
    assert max_x_err < 5e-3, f"State trajectory mismatch vs SciPy: {max_x_err}"
    assert max_eq_viol < 1e-4
    assert max_soc_viol < 1e-4
    if custom_E is not None:
        return

    # Runtime constraint parameter update WITHOUT recompiling
    updated = [
        cuda_mpc.Box(),
        cuda_mpc.LinearInequality(A_ineq, np.array([0.8, 0.8, 0.8, 0.8], dtype=np.float32)),
        cuda_mpc.AffineEquality(A_eq, np.array([-0.15], dtype=np.float32)),
        cuda_mpc.L2Ball(indices=(2, 3), radius=0.3),
        cuda_mpc.SecondOrderCone(iz=0, ix=[1], slope=0.2, offset=0.0),
    ]
    solver.set_constraint_params(updated)
    solver.reset()
    u2, _ = solver.solve(x0, [-0.15, 0.0])
    tr2 = solver.predicted_trajectory()
    eq2 = float(np.max(np.abs((tr2[1:N + 1, 4] - 0.5 * tr2[1:N + 1, 5]) + 0.15)))
    soc2 = float(np.max(np.abs(tr2[1:N + 1, 1]) - 0.2 * tr2[1:N + 1, 0]))
    ball2 = float(np.max(np.hypot(tr2[1:N + 1, 2], tr2[1:N + 1, 3]) - 0.3))
    print(f"[runtime param update]   eq_viol={eq2:.2e} | soc_viol={soc2:.2e} | ball_viol={ball2:.2e} | u0=({u2[0]:.3f},{u2[1]:.3f})")
    assert eq2 < 1e-4 and soc2 < 1e-4 and ball2 < 1e-4


def test_all_5_primitives_preconditioned_vs_scipy_optimum():
    """
    Same problem as above with anisotropic rho AND a non-unit diagonal preconditioner E
    that differs on every component touched by Box, LinearInequality, AffineEquality,
    L2Ball and SecondOrderCone. A projection that ignores E (or uses the wrong metric)
    converges to a different point than the SciPy optimum. This E slows ADMM convergence
    (the error keeps shrinking with iterations: 3.6e-4 at 15k, 2.2e-5 at 60k, 2.1e-6 at
    240k), so the same accuracy thresholds are met with 60k iterations.
    """
    test_all_5_primitives_vs_scipy_optimum(
        custom_E=[2.0, 0.5, 1.7, 0.6, 0.4, 2.5],
        label="5-primitives, non-unit E vs SciPy",
        admm_iterations=60000,
    )


def test_per_node_bounds_vs_scipy_optimum():
    """
    Per-node box bounds (Box parameters per node, set_stage_constraint_params) on the 2D double integrator, checked against
    the SciPy SLSQP optimum for both kernel paths: Box alone (BoxConstraint, no consensus
    copies) and Box + L2Ball (CompositeConstraint, box projected in a consensus copy).
    Row k of the bound arrays is horizon node k = (x_k, u_{k-1}); the px bound tightens along
    the horizon and u_x is limited only on the first three inputs. clear_stage_constraint_params()
    must return to the uniform-bound solution.
    """
    model = cuda_mpc.ModelSpec(
        name="PyTestStageBounds",
        nx=4,
        nu=2,
        is_lti=True,
        dynamics_body="""
        dx[0] = x[2];
        dx[1] = x[3];
        dx[2] = u[0];
        dx[3] = u[1];
        """,
        jacobian_body="""
        Jx[0 * NX + 2] = 1.0f;
        Jx[1 * NX + 3] = 1.0f;
        Ju[2 * NU_CTRL + 0] = 1.0f;
        Ju[3 * NU_CTRL + 1] = 1.0f;
        """,
    )
    N, dt, nxb = 10, 0.1, 6
    x0 = np.array([0.2, 0.0, 0.0, 0.0], dtype=np.float64)
    Q = np.array([10.0, 10.0, 1.0, 1.0, 0.5, 0.5])
    QT = np.array([50.0, 50.0, 5.0, 5.0, 0.5, 0.5])
    ref = np.array([2.5, 1.5, 0.0, 0.0, 0.0, 0.0])
    x_min_u = np.array([-3.0, -3.0, -2.0, -2.0, -3.0, -3.0])
    x_max_u = np.array([ 3.0,  3.0,  2.0,  2.0,  3.0,  3.0])

    lo = np.tile(x_min_u, (N + 1, 1))
    hi = np.tile(x_max_u, (N + 1, 1))
    for k in range(1, N + 1):
        hi[k, 0] = 1.6 - 0.08 * k          # px_k tightens along the horizon
    for k in range(1, 4):
        lo[k, 4], hi[k, 4] = -0.5, 0.5     # |u_x| <= 0.5 for inputs u_0..u_2 only

    Ad = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)
    Bd = np.array([[0.5 * dt * dt, 0], [0, 0.5 * dt * dt], [dt, 0], [0, dt]], dtype=np.float64)

    def rollout(U_flat):
        U = U_flat.reshape(N, 2)
        X = np.zeros((N + 1, 4))
        X[0] = x0
        for k in range(N):
            X[k + 1] = Ad @ X[k] + Bd @ U[k]
        return X, U

    def obj(U_flat, extra=None):
        X, U = rollout(U_flat)
        c = 0.0
        for k in range(N):
            w = Q if k < N - 1 else QT
            z = np.concatenate([X[k + 1], U[k]])
            c += 0.5 * np.sum(w * (z - ref) ** 2)
        return c

    def scipy_opt(lo_b, hi_b, ball=None):
        bnds = [(lo_b[k + 1, 4 + c], hi_b[k + 1, 4 + c]) for k in range(N) for c in range(2)]
        cons = []
        for k in range(N):
            for i in range(4):
                cons.append({"type": "ineq", "fun": lambda u, k=k, i=i: hi_b[k + 1, i] - rollout(u)[0][k + 1, i]})
                cons.append({"type": "ineq", "fun": lambda u, k=k, i=i: rollout(u)[0][k + 1, i] - lo_b[k + 1, i]})
            if ball is not None:
                cons.append({"type": "ineq", "fun": lambda u, k=k: ball ** 2 - (rollout(u)[0][k + 1, 2] ** 2 + rollout(u)[0][k + 1, 3] ** 2)})
        res = minimize(obj, np.zeros(2 * N), method="SLSQP", bounds=bnds, constraints=cons,
                       options={"ftol": 1e-12, "maxiter": 1000})
        assert res.success, res.message
        return res

    for label, constraints, ball in [
        ("Box only", [cuda_mpc.Box()], None),
        ("Box + L2Ball", [cuda_mpc.Box(), cuda_mpc.L2Ball(indices=(2, 3), radius=0.9)], 0.9),
    ]:
        solver = cuda_mpc.compile_solver(model, N=N, constraints=constraints)
        solver.set_options(sqp_iterations=1, admm_iterations=15000, dt=dt, exit_tol=1e-9, rel_tol=0.0)
        solver.set_cost_and_bounds(Q=Q, Q_terminal=QT, x_min=x_min_u, x_max=x_max_u,
                                   rho_x=[40.0, 12.0, 30.0, 10.0], rho_u=[30.0, 10.0],
                                   Wdu=[0.0, 0.0], nominal_dt=dt)
        solver.set_constraint_params(constraints)
        solver.set_reference(ref)

        def gpu_solve():
            solver.reset()
            solver.solve(x0, [0.0, 0.0])
            tr = solver.predicted_trajectory()
            return tr, obj(tr[1:N + 1, 4:6].reshape(-1))

        def per_node(lo_b, hi_b):
            boxes = [cuda_mpc.Box(x_min=lo_b[k, :4], x_max=hi_b[k, :4], u_min=lo_b[k, 4:], u_max=hi_b[k, 4:])
                     for k in range(N + 1)]
            return [[b] + list(constraints[1:]) for b in boxes]

        solver.set_stage_constraint_params(per_node(lo, hi))
        tr, cost_gpu = gpu_solve()
        res = scipy_opt(lo, hi, ball)
        rel = abs(cost_gpu - res.fun) / res.fun
        viol = float(max(np.max(tr[1:] - hi[1:]), np.max(lo[1:] - tr[1:])))
        print(f"[per-node bounds, {label}]  cost_gpu={cost_gpu:.4f} vs cost_sci={res.fun:.4f} "
              f"(rel={rel:.2e}) | max bound viol={viol:.2e}")
        assert rel < 1e-4, f"per-node bounds cost mismatch vs SciPy: {rel}"
        assert viol < 1e-4, f"per-node bounds violated: {viol}"

        solver.clear_stage_constraint_params()
        tr_u, cost_u = gpu_solve()
        res_u = scipy_opt(np.tile(x_min_u, (N + 1, 1)), np.tile(x_max_u, (N + 1, 1)), ball)
        rel_u = abs(cost_u - res_u.fun) / res_u.fun
        print(f"[uniform after clear, {label}]  cost_gpu={cost_u:.4f} vs cost_sci={res_u.fun:.4f} (rel={rel_u:.2e})")
        assert rel_u < 1e-4

    bad = hi.copy()
    bad[5, 0] = lo[5, 0] - 1.0
    try:
        solver.set_stage_constraint_params(per_node(lo, bad))
    except RuntimeError as e:
        assert "x_min > x_max" in str(e)
    else:
        raise AssertionError("a per-node Box with x_min > x_max was accepted")


def test_per_node_cost_vs_scipy_optimum():
    """
    Per-node cost weights (Solver.set_stage_cost) together with per-node bounds, checked against
    the SciPy SLSQP optimum on the 2D double integrator for both Hessian paths: IS_LTI (one host
    factor per stage) and non-LTI (per-stage factors from the on-GPU linearization). Weights ramp
    along the horizon and the terminal row differs; clear_stage_cost() must return to Q / Q_terminal.
    """
    N, dt = 10, 0.1
    x0 = np.array([0.2, 0.0, 0.0, 0.0], dtype=np.float64)
    Q = np.array([10.0, 10.0, 1.0, 1.0, 0.5, 0.5])
    QT = np.array([50.0, 50.0, 5.0, 5.0, 0.5, 0.5])
    ref = np.array([2.5, 1.5, 0.0, 0.0, 0.0, 0.0])
    x_min_u = np.array([-3.0, -3.0, -2.0, -2.0, -3.0, -3.0])
    x_max_u = np.array([ 3.0,  3.0,  2.0,  2.0,  3.0,  3.0])

    Qs = np.zeros((N + 1, 6))
    for k in range(1, N + 1):
        a = k / N
        Qs[k] = [2.0 + 30.0 * a * a, 40.0 * (1.0 - a) + 1.0, 0.5 + 3.0 * a, 1.0, 0.2 + 2.0 * (1.0 - a), 0.8]
    Qs[N] = [120.0, 5.0, 20.0, 0.5, 0.1, 3.0]
    lo = np.tile(x_min_u, (N + 1, 1))
    hi = np.tile(x_max_u, (N + 1, 1))
    for k in range(1, N + 1):
        hi[k, 0] = 1.6 - 0.08 * k

    Ad = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)
    Bd = np.array([[0.5 * dt * dt, 0], [0, 0.5 * dt * dt], [dt, 0], [0, dt]], dtype=np.float64)

    def rollout(U_flat):
        U = U_flat.reshape(N, 2)
        X = np.zeros((N + 1, 4))
        X[0] = x0
        for k in range(N):
            X[k + 1] = Ad @ X[k] + Bd @ U[k]
        return X, U

    def make_obj(W):
        def obj(U_flat):
            X, U = rollout(U_flat)
            return sum(0.5 * np.sum(W[k + 1] * (np.concatenate([X[k + 1], U[k]]) - ref) ** 2) for k in range(N))
        return obj

    def scipy_opt(obj, lo_b, hi_b):
        bnds = [(lo_b[k + 1, 4 + c], hi_b[k + 1, 4 + c]) for k in range(N) for c in range(2)]
        cons = []
        for k in range(N):
            for i in range(4):
                cons.append({"type": "ineq", "fun": lambda u, k=k, i=i: hi_b[k + 1, i] - rollout(u)[0][k + 1, i]})
                cons.append({"type": "ineq", "fun": lambda u, k=k, i=i: rollout(u)[0][k + 1, i] - lo_b[k + 1, i]})
        res = minimize(obj, np.zeros(2 * N), method="SLSQP", bounds=bnds, constraints=cons,
                       options={"ftol": 1e-12, "maxiter": 1000})
        assert res.success, res.message
        return res

    W_default = np.vstack([np.tile(Q, (N, 1)), QT])
    obj_stage, obj_default = make_obj(Qs), make_obj(W_default)
    res_stage = scipy_opt(obj_stage, lo, hi)
    res_default = scipy_opt(obj_default, lo, hi)

    for is_lti in (True, False):
        model = cuda_mpc.ModelSpec(
            name="PyTestStageCost" + ("LTI" if is_lti else "NL"),
            nx=4,
            nu=2,
            is_lti=is_lti,
            dynamics_body="""
            dx[0] = x[2];
            dx[1] = x[3];
            dx[2] = u[0];
            dx[3] = u[1];
            """,
            jacobian_body="""
            Jx[0 * NX + 2] = 1.0f;
            Jx[1 * NX + 3] = 1.0f;
            Ju[2 * NU_CTRL + 0] = 1.0f;
            Ju[3 * NU_CTRL + 1] = 1.0f;
            """,
        )
        constraints = [cuda_mpc.Box()]
        solver = cuda_mpc.compile_solver(model, N=N, constraints=constraints)
        solver.set_options(sqp_iterations=1, admm_iterations=15000, dt=dt, exit_tol=1e-9, rel_tol=0.0)
        solver.set_cost_and_bounds(Q=Q, Q_terminal=QT, x_min=x_min_u, x_max=x_max_u,
                                   rho_x=[40.0, 12.0, 30.0, 10.0], rho_u=[30.0, 10.0],
                                   Wdu=[0.0, 0.0], nominal_dt=dt)
        solver.set_constraint_params(constraints)
        solver.set_reference(ref)
        solver.set_stage_constraint_params([[cuda_mpc.Box(x_min=lo[k, :4], x_max=hi[k, :4], u_min=lo[k, 4:], u_max=hi[k, 4:])]
                                            for k in range(N + 1)])

        def gpu_cost(obj):
            solver.reset()
            solver.solve(x0, [0.0, 0.0])
            tr = solver.predicted_trajectory()
            return obj(tr[1:N + 1, 4:6].reshape(-1))

        tag = "LTI" if is_lti else "non-LTI"
        solver.set_stage_cost(Qs)
        c = gpu_cost(obj_stage)
        rel = abs(c - res_stage.fun) / res_stage.fun
        print(f"[per-node cost, {tag}]  cost_gpu={c:.4f} vs cost_sci={res_stage.fun:.4f} (rel={rel:.2e})")
        assert rel < 1e-4, f"per-node cost mismatch vs SciPy ({tag}): {rel}"

        solver.clear_stage_cost()
        c = gpu_cost(obj_default)
        rel = abs(c - res_default.fun) / res_default.fun
        print(f"[default cost after clear, {tag}]  cost_gpu={c:.4f} vs cost_sci={res_default.fun:.4f} (rel={rel:.2e})")
        assert rel < 1e-4

    bad = Qs.copy()
    bad[3, 1] = -1.0
    try:
        solver.set_stage_cost(bad)
    except RuntimeError as e:
        assert "Q must be >= 0" in str(e)
    else:
        raise AssertionError("set_stage_cost accepted a negative weight")


def test_per_node_constraint_params_vs_scipy_optimum():
    """
    Per-node constraint parameters (Solver.set_stage_constraint_params), one convex primitive at a
    time so each per-node constraint is active, checked against the SciPy SLSQP optimum on the 2D
    double integrator with anisotropic rho:
      - LinearInequality: half-plane a_k^T p <= b_k whose normal a_k rotates along the horizon (per-node A, b)
      - AffineEquality:   u_x - c_k u_y = d_k (per-node C, d)
      - L2Ball:           ||v - center_k|| <= radius_k
      - SecondOrderCone:  |p_y| <= slope_k * p_x
    Per-node parameters equal to the shared ones must reproduce the default solution, and
    clear_stage_constraint_params() must return to it.
    """
    model = cuda_mpc.ModelSpec(
        name="PyTestStageParams",
        nx=4,
        nu=2,
        is_lti=True,
        dynamics_body="""
        dx[0] = x[2];
        dx[1] = x[3];
        dx[2] = u[0];
        dx[3] = u[1];
        """,
        jacobian_body="""
        Jx[0 * NX + 2] = 1.0f;
        Jx[1 * NX + 3] = 1.0f;
        Ju[2 * NU_CTRL + 0] = 1.0f;
        Ju[3 * NU_CTRL + 1] = 1.0f;
        """,
    )
    N, dt = 10, 0.1
    x0 = np.array([0.2, 0.0, 0.0, 0.0], dtype=np.float64)
    Q = np.array([10.0, 10.0, 1.0, 1.0, 0.5, 0.5])
    QT = np.array([50.0, 50.0, 5.0, 5.0, 0.5, 0.5])
    ref = np.array([2.5, 1.5, 0.0, 0.0, 0.0, 0.0])

    Ad = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)
    Bd = np.array([[0.5 * dt * dt, 0], [0, 0.5 * dt * dt], [dt, 0], [0, dt]], dtype=np.float64)

    def rollout(U_flat):
        U = U_flat.reshape(N, 2)
        X = np.zeros((N + 1, 4))
        X[0] = x0
        for k in range(N):
            X[k + 1] = Ad @ X[k] + Bd @ U[k]
        return X, U

    def obj(U_flat):
        X, U = rollout(U_flat)
        return sum(0.5 * np.sum((Q if k < N - 1 else QT) * (np.concatenate([X[k + 1], U[k]]) - ref) ** 2) for k in range(N))

    def z_of(u, k):
        X, U = rollout(u)
        return np.concatenate([X[k + 1], U[k]])

    # Each case: (label, per-node spec builder, per-node SciPy constraints of z, per-node violation of z)
    def lin(k):
        t = 0.15 * k
        a = np.array([[np.cos(t), np.sin(t), 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        return a, np.array([0.25 + 0.01 * k], dtype=np.float32)

    def aff(k):
        C = np.array([[0.0, 0.0, 0.0, 0.0, 1.0, -(0.3 + 0.05 * k)]], dtype=np.float32)
        return C, np.array([0.02 * k], dtype=np.float32)

    def ball(k):
        return (0.02 * k, 0.01 * k), 0.3 + 0.01 * k

    def soc(k):
        return 0.1 + 0.03 * k

    cases = [
        ("LinearInequality A,b",
         lambda k: cuda_mpc.LinearInequality(*lin(k)),
         lambda k: [{"type": "ineq", "fun": lambda u, k=k: float(lin(k + 1)[1][0] - lin(k + 1)[0][0] @ z_of(u, k))}],
         lambda k, z: float(lin(k)[0][0] @ z - lin(k)[1][0])),
        ("AffineEquality C,d",
         lambda k: cuda_mpc.AffineEquality(*aff(k)),
         lambda k: [{"type": "eq", "fun": lambda u, k=k: float(aff(k + 1)[0][0] @ z_of(u, k) - aff(k + 1)[1][0])}],
         lambda k, z: abs(float(aff(k)[0][0] @ z - aff(k)[1][0]))),
        ("L2Ball center,radius",
         lambda k: cuda_mpc.L2Ball(indices=(2, 3), radius=ball(k)[1], center=ball(k)[0]),
         lambda k: [{"type": "ineq", "fun": lambda u, k=k: ball(k + 1)[1] ** 2
                     - ((z_of(u, k)[2] - ball(k + 1)[0][0]) ** 2 + (z_of(u, k)[3] - ball(k + 1)[0][1]) ** 2)}],
         lambda k, z: float(np.hypot(z[2] - ball(k)[0][0], z[3] - ball(k)[0][1]) - ball(k)[1])),
        ("SecondOrderCone slope",
         lambda k: cuda_mpc.SecondOrderCone(iz=0, ix=[1], slope=soc(k), offset=0.0),
         lambda k: [{"type": "ineq", "fun": lambda u, k=k: soc(k + 1) * z_of(u, k)[0] - z_of(u, k)[1]},
                    {"type": "ineq", "fun": lambda u, k=k: soc(k + 1) * z_of(u, k)[0] + z_of(u, k)[1]}],
         lambda k, z: float(abs(z[1]) - soc(k) * z[0])),
    ]

    for label, spec_of, scipy_cons_of, viol_of in cases:
        shared = [cuda_mpc.Box(), spec_of(N // 2)]
        per_node = [[cuda_mpc.Box(), spec_of(k)] for k in range(N + 1)]

        solver = cuda_mpc.compile_solver(model, N=N, constraints=shared)
        solver.set_options(sqp_iterations=1, admm_iterations=30000, dt=dt, exit_tol=1e-9, rel_tol=0.0)
        solver.set_cost_and_bounds(Q=Q, Q_terminal=QT,
                                   x_min=[-3.0, -3.0, -2.0, -2.0, -3.0, -3.0],
                                   x_max=[ 3.0,  3.0,  2.0,  2.0,  3.0,  3.0],
                                   rho_x=[40.0, 12.0, 30.0, 10.0], rho_u=[30.0, 10.0],
                                   Wdu=[0.0, 0.0], nominal_dt=dt)
        solver.set_constraint_params(shared)
        solver.set_reference(ref)

        def gpu_traj():
            solver.reset()
            solver.solve(x0, [0.0, 0.0])
            return solver.predicted_trajectory()

        tr_default = gpu_traj()
        solver.set_stage_constraint_params([shared] * (N + 1))
        same_err = float(np.max(np.abs(gpu_traj() - tr_default)))

        solver.set_stage_constraint_params(per_node)
        tr = gpu_traj()
        cons = []
        for k in range(N):
            cons.extend(scipy_cons_of(k))
            for i, lim in enumerate((3.0, 3.0, 2.0, 2.0)):
                cons.append({"type": "ineq", "fun": lambda u, k=k, i=i, lim=lim: lim - z_of(u, k)[i]})
                cons.append({"type": "ineq", "fun": lambda u, k=k, i=i, lim=lim: lim + z_of(u, k)[i]})
        res = minimize(obj, np.zeros(2 * N), method="SLSQP", bounds=[(-3.0, 3.0)] * (2 * N), constraints=cons,
                       options={"ftol": 1e-12, "maxiter": 1000})
        assert res.success, f"{label}: {res.message}"
        cost_gpu = obj(tr[1:N + 1, 4:6].reshape(-1))
        rel = abs(cost_gpu - res.fun) / res.fun
        viols = [viol_of(k, tr[k]) for k in range(1, N + 1)]
        n_active = sum(v > -1e-3 for v in viols)

        solver.clear_stage_constraint_params()
        back_err = float(np.max(np.abs(gpu_traj() - tr_default)))
        print(f"[per-node {label}]  cost_gpu={cost_gpu:.4f} vs cost_sci={res.fun:.4f} (rel={rel:.2e}) | "
              f"max viol={max(viols):.1e} | active nodes={n_active}/{N} | per-node=shared err={same_err:.1e} | after clear err={back_err:.1e}")
        assert rel < 1e-4, f"{label}: cost mismatch vs SciPy: {rel}"
        assert max(viols) < 1e-4, f"{label}: per-node constraint violated: {max(viols)}"
        assert n_active >= 3, f"{label}: test constraint should be active at several nodes"
        assert same_err < 1e-4 and back_err < 1e-6

    try:
        solver.set_stage_constraint_params([shared] * N)
    except ValueError:
        pass
    else:
        raise AssertionError("set_stage_constraint_params accepted N entries")


def test_per_node_obca_moving_obstacle():
    """
    OBCA with an obstacle that moves along the horizon (per-node obs_min / obs_max). Every predicted
    pose must keep the ego footprint at least d_min (up to ADMM tolerance) away from that node's
    obstacle, measured by an exact polygon-distance QP, while the plan made for the obstacle's
    initial position runs into it; per-node parameters equal to the shared ones must reproduce
    the default solution.
    """
    model = cuda_mpc.models.bicycle(n_obs=1)
    N, dt, d_min = 40, 0.1, 0.1
    ego_g = [1.0, 0.5, 0.4, 0.4]

    def obca(k_center):
        return cuda_mpc.OBCA(n_obs=1, pose=[0, 1, 2], obs_min=[3.0, k_center - 0.6], obs_max=[4.0, k_center + 0.6], ego_g=ego_g, d_min=d_min)

    def center_at(k):
        return 3.0 - 0.14 * k  # slides down onto the path y = 0 when the car passes x = 3..4 (k ~ 21)

    shared = [obca(center_at(0)), cuda_mpc.L2Ball(indices=[4, 5], radius=1.8)]
    per_node = [[obca(center_at(k)), cuda_mpc.L2Ball(indices=[4, 5], radius=1.8)] for k in range(N + 1)]

    solver = cuda_mpc.compile_solver(model, N=N, constraints=shared)
    solver.set_options(sqp_iterations=20, admm_iterations=250, dt=dt, exit_tol=1e-3, rel_tol=1e-3)
    nx_bar = model.nx_bar
    solver.set_cost_and_bounds(
        Q=[1.0, 1.0, 1.0, 0.1] + [0.01, 0.1] + [0.0] * (nx_bar - 6),
        Q_terminal=[50.0, 50.0, 50.0, 1.0] + [0.01, 0.1] + [0.0] * (nx_bar - 6),
        x_min=[-1e7, -1e7, -1e7, -2.0] + [-2.0, -0.6] + [0.0] * (nx_bar - 6),   # OBCA duals >= 0
        x_max=[ 1e7,  1e7,  1e7,  2.0] + [ 2.0,  0.6] + [1e7] * (nx_bar - 6),
        rho_x=[1000.0] * 4, rho_u=[1000.0] * 2,
        Wdu=[0.0] * model.nu, nominal_dt=dt,
    )
    solver.set_constraint_params(shared)
    solver.set_reference([0.0, 0.0, np.pi, 0.0])
    x = np.array([7.0, 0.0, np.pi, 0.0], dtype=np.float32)

    def gpu_traj():
        solver.reset()
        solver.solve(x, np.zeros(2, dtype=np.float32))
        return solver.predicted_trajectory()

    def footprint_dist(px, py, th, omin, omax):
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        def fun(v):
            p = np.array([px, py]) + R @ v[:2]
            return float(np.sum((p - v[2:]) ** 2))
        cons = [{"type": "ineq", "fun": lambda v: np.array([ego_g[0] - v[0], ego_g[1] + v[0], ego_g[2] - v[1], ego_g[3] + v[1]])},
                {"type": "ineq", "fun": lambda v: np.array([v[2] - omin[0], omax[0] - v[2], v[3] - omin[1], omax[1] - v[3]])}]
        v0 = np.array([0.0, 0.0, 0.5 * (omin[0] + omax[0]), 0.5 * (omin[1] + omax[1])])
        res = minimize(fun, v0, method="SLSQP", constraints=cons, options={"ftol": 1e-14, "maxiter": 500})
        return float(np.sqrt(max(res.fun, 0.0)))

    tr_default = gpu_traj()
    solver.set_stage_constraint_params([shared] * (N + 1))
    same_err = float(np.max(np.abs(gpu_traj() - tr_default)))

    solver.set_stage_constraint_params(per_node)
    tr = gpu_traj()
    dists = []
    for k in range(1, N + 1):
        c = center_at(k)
        dists.append(footprint_dist(tr[k, 0], tr[k, 1], tr[k, 2], (3.0, c - 0.6), (4.0, c + 0.6)))
    min_d = min(dists)
    static_d = min(footprint_dist(tr_default[k, 0], tr_default[k, 1], tr_default[k, 2],
                                  (3.0, center_at(k) - 0.6), (4.0, center_at(k) + 0.6)) for k in range(1, N + 1))
    print(f"[per-node OBCA moving obstacle]  min dist to node obstacle={min_d:.3f} (d_min {d_min}) | "
          f"static-obstacle plan vs moving obstacle={static_d:.3f} | per-node=shared err={same_err:.1e}")
    assert same_err < 1e-4
    assert min_d >= d_min - 0.03, f"moving obstacle violated: {min_d}"
    assert static_d < d_min - 0.03, "the plan for the obstacle's initial position should hit the moving obstacle"


def test_obca_rotated_obstacle():
    """
    OBCA with a rotated obstacle (obs_theta): a long thin bar above the straight path that, rotated
    by 0.6 rad about its center, dips across it. The rotated plan must keep the ego footprint at
    least d_min (up to ADMM tolerance) from the rotated polygon, measured by an exact polygon-distance
    QP, while the plan for the unrotated bar runs into it. A box rotated by 90 deg must give the same
    plan as the axis-aligned box with swapped extents.
    """
    model = cuda_mpc.models.bicycle(n_obs=1)
    N, dt, d_min = 40, 0.1, 0.1
    ego_g = [1.0, 0.5, 0.4, 0.4]
    bar_min, bar_max = [1.5, 1.2], [5.5, 1.6]
    phi = -0.6

    def make_solver(spec):
        cs = [spec, cuda_mpc.L2Ball(indices=[4, 5], radius=1.8)]
        solver = cuda_mpc.compile_solver(model, N=N, constraints=cs)
        solver.set_options(sqp_iterations=20, admm_iterations=250, dt=dt, exit_tol=1e-3, rel_tol=1e-3)
        nx_bar = model.nx_bar
        solver.set_cost_and_bounds(
            Q=[1.0, 1.0, 1.0, 0.1] + [0.01, 0.1] + [0.0] * (nx_bar - 6),
            Q_terminal=[50.0, 50.0, 50.0, 1.0] + [0.01, 0.1] + [0.0] * (nx_bar - 6),
            x_min=[-1e7, -1e7, -1e7, -2.0] + [-2.0, -0.6] + [0.0] * (nx_bar - 6),   # OBCA duals >= 0
            x_max=[ 1e7,  1e7,  1e7,  2.0] + [ 2.0,  0.6] + [1e7] * (nx_bar - 6),
            rho_x=[1000.0] * 4, rho_u=[1000.0] * 2,
            Wdu=[0.0] * model.nu, nominal_dt=dt,
        )
        solver.set_constraint_params(cs)
        solver.set_reference([0.0, 0.0, np.pi, 0.0])
        return solver, cs

    def plan(solver):
        solver.reset()
        solver.solve(np.array([7.0, 0.0, np.pi, 0.0], dtype=np.float32), np.zeros(2, dtype=np.float32))
        return solver.predicted_trajectory()

    def obstacle_halfspaces(omin, omax, th):
        c = np.array([0.5 * (omin[0] + omax[0]), 0.5 * (omin[1] + omax[1])])
        h = np.array([0.5 * (omax[0] - omin[0]), 0.5 * (omax[1] - omin[1])])
        r1 = np.array([np.cos(th), np.sin(th)])
        r2 = np.array([-np.sin(th), np.cos(th)])
        A = np.array([r1, -r1, r2, -r2])
        return A, A @ c + np.array([h[0], h[0], h[1], h[1]])

    def footprint_dist(px, py, th, A, b):
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        fun = lambda v: float(np.sum((np.array([px, py]) + R @ v[:2] - v[2:]) ** 2))
        cons = [{"type": "ineq", "fun": lambda v: np.array([ego_g[0] - v[0], ego_g[1] + v[0], ego_g[2] - v[1], ego_g[3] + v[1]])},
                {"type": "ineq", "fun": lambda v: b - A @ v[2:]}]
        res = minimize(fun, np.array([0.0, 0.0, *np.linalg.lstsq(A, b - 0.1, rcond=None)[0]]), method="SLSQP",
                       constraints=cons, options={"ftol": 1e-14, "maxiter": 500})
        return float(np.sqrt(max(res.fun, 0.0)))

    A_rot, b_rot = obstacle_halfspaces(bar_min, bar_max, phi)
    spec_rot = cuda_mpc.OBCA(n_obs=1, pose=[0, 1, 2], obs_min=bar_min, obs_max=bar_max, ego_g=ego_g, d_min=d_min, obs_theta=[phi])
    solver, cs = make_solver(spec_rot)
    tr_rot = plan(solver)
    d_rot = min(footprint_dist(tr_rot[k, 0], tr_rot[k, 1], tr_rot[k, 2], A_rot, b_rot) for k in range(1, N + 1))

    solver.set_constraint_params([cuda_mpc.OBCA(n_obs=1, pose=[0, 1, 2], obs_min=bar_min, obs_max=bar_max, ego_g=ego_g, d_min=d_min),
                                  cs[1]])
    tr_flat = plan(solver)
    d_flat = min(footprint_dist(tr_flat[k, 0], tr_flat[k, 1], tr_flat[k, 2], A_rot, b_rot) for k in range(1, N + 1))

    # 90 deg rotation of [3, 4] x [-0.6, 0.6] about its center == axis-aligned [2.9, 4.1] x [-0.5, 0.5]
    solver.set_constraint_params([cuda_mpc.OBCA(n_obs=1, pose=[0, 1, 2], obs_min=[3.0, -0.6], obs_max=[4.0, 0.6], ego_g=ego_g,
                                                d_min=d_min, obs_theta=[0.5 * np.pi]), cs[1]])
    tr_90 = plan(solver)
    solver.set_constraint_params([cuda_mpc.OBCA(n_obs=1, pose=[0, 1, 2], obs_min=[2.9, -0.5], obs_max=[4.1, 0.5], ego_g=ego_g,
                                                d_min=d_min), cs[1]])
    tr_swap = plan(solver)
    err_90 = float(np.max(np.abs(tr_90[:, :4] - tr_swap[:, :4])))

    print(f"[OBCA rotated obstacle]  min dist rotated plan={d_rot:.3f} (d_min {d_min}) | "
          f"unrotated plan vs rotated bar={d_flat:.3f} | 90deg vs swapped box max|dX|={err_90:.1e}")
    assert d_rot >= d_min - 0.03, f"rotated obstacle violated: {d_rot}"
    assert d_flat < d_min - 0.03, "the plan for the unrotated bar should run into the rotated bar"
    assert err_90 < 1e-2, f"90 deg rotation differs from the swapped axis-aligned box: {err_90}"


def test_anisotropic_3d_soc():
    """Verify exact anisotropic-radial 3D SecondOrderCone (DIM_X=2 with distinct rho_0 != rho_1 != rho_2)."""
    model = cuda_mpc.models.rocket()
    cs = [
        cuda_mpc.Box(),
        cuda_mpc.SecondOrderCone(iz=8, ix=[6, 7], slope=np.tan(np.radians(20.0))),
    ]
    solver = cuda_mpc.compile_solver(model, N=30, constraints=cs)
    solver.set_options(sqp_iterations=1, admm_iterations=6000, dt=0.1, exit_tol=1e-6, rel_tol=0.0)
    solver.set_cost_and_bounds(
        Q=[10, 10, 10, 1, 1, 1, 0.1, 0.1, 0.1],
        Q_terminal=[50, 50, 50, 10, 10, 10, 0.1, 0.1, 0.1],
        x_min=[-100, -100, 0.0, -30, -30, -30, -15, -15, 2.0],
        x_max=[ 100,  100, 200,  30,  30,  30,  15,  15, 20.0],
        rho_x=[30, 30, 30, 15, 15, 15],
        rho_u=[40.0, 10.0, 25.0],  # Deliberately ANISOTROPIC radial weights!
        Wdu=[0.0, 0.0, 0.0],
        nominal_dt=0.1,
    )
    solver.set_constraint_params(cs)
    solver.set_reference([0, 0, 0, 0, 0, 0, 0, 0, 9.81])
    u, st = solver.solve([18.0, -14.0, 40.0, -2.0, 3.0, -5.0], [0.0, 0.0, 9.81])
    tr = solver.predicted_trajectory()
    ux, uy, uz = tr[1:, 6], tr[1:, 7], tr[1:, 8]
    max_tilt_deg = float(np.max(np.degrees(np.arctan2(np.hypot(ux, uy), np.maximum(uz, 1e-6)))))
    print(f"[anisotropic 3D SOC]     iters={st['iters_total']} | max_tilt={max_tilt_deg:.3f} deg (lim 20.000 deg)")
    assert max_tilt_deg <= 20.05, f"Anisotropic 3D SOC violated: {max_tilt_deg} deg"


def test_affine_soc_vs_scipy_optimum():
    """General SOC ||A z + b||_2 <= c^T z + d (non-selection A coupling position and velocity, tilted axis c)
    on an LTI double integrator, lifted onto 3 passive slack inputs; verified against SciPy SLSQP."""
    model = cuda_mpc.ModelSpec(
        name="PyTestDoubleIntASOC",
        nx=4, nu=5, nu_ctrl=2,  # inputs: ax, ay + slacks (t, u0, u1) at z[6..8]
        is_lti=True,
        dynamics_body="dx[0] = x[2]; dx[1] = x[3]; dx[2] = u[0]; dx[3] = u[1];",
        jacobian_body="Jx[0 * NX + 2] = 1.0f; Jx[1 * NX + 3] = 1.0f; Ju[2 * NU + 0] = 1.0f; Ju[3 * NU + 1] = 1.0f;",
    )
    A = np.zeros((2, 9), dtype=np.float32)
    A[0, :4] = [1.0, 0.5, 0.0, 0.0]
    A[1, :4] = [0.0, 2.0, 0.3, 0.0]
    b = np.array([-0.4, 0.0], dtype=np.float32)
    c = np.zeros(9, dtype=np.float32)
    c[:4] = [0.3, 0.0, 0.2, 0.0]
    d = 0.6
    constraints = [cuda_mpc.Box(), cuda_mpc.AffineSecondOrderCone(it=6, iu=[7, 8], A=A, b=b, c=c, d=d)]

    N, dt = 10, 0.1
    solver = cuda_mpc.compile_solver(model, N=N, constraints=constraints)
    solver.set_options(sqp_iterations=1, admm_iterations=20000, dt=dt, exit_tol=1e-9, rel_tol=0.0)
    Q = np.array([10.0, 10.0, 1.0, 1.0, 0.5, 0.5])
    QT = np.array([50.0, 50.0, 5.0, 5.0, 0.5, 0.5])
    ref = np.array([2.5, 1.5, 0.0, 0.0, 0.0, 0.0])
    solver.set_cost_and_bounds(
        Q=Q, Q_terminal=QT,
        x_min=[-3.0, -3.0, -2.0, -2.0, -3.0, -3.0], x_max=[3.0, 3.0, 2.0, 2.0, 3.0, 3.0],
        rho_x=[40.0, 12.0, 30.0, 10.0], rho_u=[30.0, 10.0, 20.0, 20.0, 20.0],
        Wdu=[0.0] * 5, nominal_dt=dt,
    )
    solver.set_constraint_params(constraints)
    solver.set_reference(ref)
    x0 = np.array([0.2, 0.0, 0.0, 0.0])
    solver.solve(x0, [0.0, 0.0])
    tr = solver.predicted_trajectory()

    Ad = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)
    Bd = np.array([[0.5 * dt * dt, 0], [0, 0.5 * dt * dt], [dt, 0], [0, dt]], dtype=np.float64)

    def rollout(U_flat):
        U = U_flat.reshape(N, 2)
        X = np.zeros((N + 1, 4))
        X[0] = x0
        for k in range(N):
            X[k + 1] = Ad @ X[k] + Bd @ U[k]
        return X, U

    def obj(U_flat):
        X, U = rollout(U_flat)
        return sum(0.5 * np.sum((Q if k < N - 1 else QT) * (np.concatenate([X[k + 1], U[k]]) - ref) ** 2) for k in range(N))

    A4, c4 = A[:, :4].astype(np.float64), c[:4].astype(np.float64)

    def cone_margin(X):
        return np.array([c4 @ X[k] + d - np.linalg.norm(A4 @ X[k] + b) for k in range(1, N + 1)])

    res = minimize(obj, np.zeros(2 * N), method="SLSQP", bounds=[(-3.0, 3.0)] * (2 * N),
                   constraints=[{"type": "ineq", "fun": lambda u: cone_margin(rollout(u)[0])}],
                   options={"ftol": 1e-12, "maxiter": 1000})
    assert res.success
    cost_gpu = obj(tr[1:N + 1, 4:6].reshape(-1))
    rel = abs(cost_gpu - res.fun) / res.fun
    viol = float(np.max(-cone_margin(tr[:, :4])))
    unconstrained_viol = float(np.max(-cone_margin(rollout(minimize(obj, np.zeros(2 * N), bounds=[(-3.0, 3.0)] * (2 * N)).x)[0])))
    print(f"[affine SOC vs SciPy]    cost_gpu={cost_gpu:.4f} vs cost_sci={res.fun:.4f} (rel={rel:.2e}) | "
          f"cone_viol={viol:.2e} (unconstrained {unconstrained_viol:.2f})")
    assert unconstrained_viol > 0.1, "test cone is not active"
    assert rel < 1e-3, f"Cost mismatch vs SciPy: {rel}"
    assert viol < 1e-3, f"Affine SOC violated: {viol}"


def _auto_slack_rocket(manual_slacks: int, N: int = 30, extra_kw=None):
    """Rocket with a glideslope cone (slacks hand-placed at 9..11 if manual_slacks >= 3) and a thrust
    tilt cone (hand-placed at 12..14 if manual_slacks == 6), the rest left to compile_solver."""
    nxb = 9 + manual_slacks

    def unit(i, s=1.0):
        e = np.zeros(nxb, np.float32)
        e[i] = s
        return e

    def cones():
        # direct=False: these cones select raw entries, which would otherwise compile as SecondOrderCone
        gs = dict(it=9, iu=[10, 11]) if manual_slacks >= 3 else dict(direct=False)
        tl = dict(it=12, iu=[13, 14]) if manual_slacks == 6 else dict(direct=False)
        return [cuda_mpc.Box(),
                cuda_mpc.AffineSecondOrderCone(**gs, A=np.stack([unit(0), unit(1)]), c=unit(2, np.tan(np.radians(55.0)))),
                cuda_mpc.AffineSecondOrderCone(**tl, A=np.stack([unit(6), unit(7)]), c=unit(8, np.tan(np.radians(25.0)))),
                cuda_mpc.L2Ball(indices=[6, 7, 8], radius=16.0)]

    solver = cuda_mpc.compile_solver(cuda_mpc.models.rocket(n_slack=manual_slacks), N=N, constraints=cones())
    solver.set_options(sqp_iterations=2, admm_iterations=150, dt=0.1, exit_tol=1e-4, rel_tol=1e-4)
    solver.set_cost_and_bounds(
        Q=[10.0] * 3 + [1.0] * 3 + [0.2] * 3, Q_terminal=[200.0] * 3 + [50.0] * 3 + [0.2] * 3,
        x_min=[-200, -200, 0.0, -30, -30, -30, -20, -20, 3.0], x_max=[200, 200, 200, 30, 30, 30, 20, 20, 16.0],
        rho_x=[40.0] * 3 + [25.0] * 3, rho_u=[25.0] * 3 + [200.0] * manual_slacks, Wdu=[0.0] * 3, nominal_dt=0.1, slack_rho=200.0,
        **(extra_kw or {}))
    solver.set_constraint_params(cones())
    solver.set_reference([0, 0, 0, 0, 0, 0, 0, 0, 9.81])
    return solver, cones


def test_auto_slacks_match_manual_slacks():
    """AffineSecondOrderCone without it/iu: compile_solver appends the slacks as hidden passive inputs.
    The result must be bit-identical to placing the same slacks by hand, through closed-loop solves,
    user-width per-node arrays, per-node constraint params and the on/off mask; manual and automatic
    cones can be mixed in one solver."""
    N = 30
    man, man_cones = _auto_slack_rocket(6, N)
    mix, mix_cones = _auto_slack_rocket(3, N)  # glideslope by hand, tilt automatic
    aut, aut_cones = _auto_slack_rocket(0, N)
    assert (aut.nx_bar, aut.nu, aut.n_slack) == (9, 3, 6)
    assert (mix.nx_bar, mix.nu, mix.n_slack) == (12, 6, 3)

    def run(s, steps=6):
        x, u, out = np.array([35.0, -25.0, 60.0, -4.0, 3.0, -8.0]), np.array([0.0, 0.0, 9.81]), []
        for _ in range(steps):
            uo, _ = s.solve(x, u)
            u = uo.astype(np.float64)
            out.append(s.predicted_trajectory(include_slacks=True).copy())
            x = x + 0.1 * np.concatenate([x[3:6], u - [0.0, 0.0, 9.81]])
        return np.array(out)

    def same(tag):
        a, b, c = run(man), run(mix), run(aut)
        assert np.array_equal(a, b) and np.array_equal(a, c), \
            f"{tag}: auto/mixed slacks differ from manual ({np.abs(a - c).max():.3e}, {np.abs(a - b).max():.3e})"
        for s in (man, mix, aut):
            s.reset()
        return c

    base = same("uniform")
    assert aut.predicted_trajectory().shape == (N + 1, 9)
    assert aut.predicted_trajectory(include_slacks=True).shape == (N + 1, 15)
    assert np.max(np.abs(base[:, 1:, 9:])) > 1e-2, "slacks unused: the cones are not lifted"

    # per-node Box bounds at the user's width vs the hand-placed slack inputs' Box (slack bounds open)
    lo = np.tile(np.array([-200, -200, 0.0, -30, -30, -30, -20, -20, 3.0], np.float32), (N + 1, 1))
    hi = np.tile(np.array([200, 200, 200, 30, 30, 30, 20, 20, 16.0], np.float32), (N + 1, 1))
    hi[N // 2:, 8] = 13.0
    pad = lambda a, f, w: np.hstack([a, np.full((N + 1, w - 9), f, np.float32)])

    def boxes(w):
        L, H = pad(lo, -1e7, w), pad(hi, 1e7, w)
        return [cuda_mpc.Box(x_min=L[k, :6], x_max=H[k, :6], u_min=L[k, 6:], u_max=H[k, 6:]) for k in range(N + 1)]
    widths = ((man, man_cones, 15), (mix, mix_cones, 12), (aut, aut_cones, 9))
    for s, fn, w in widths:
        s.set_stage_constraint_params([[b] + fn()[1:] for b in boxes(w)])
    stage_b = same("stage bounds")
    assert np.max(stage_b[:, N // 2 + 1:, 8]) < 13.5 < np.max(base[:, N // 2 + 1:, 8])  # 150 ADMM its: approximate

    # per-node params (tighter glideslope late in the horizon) and mask (thrust ball off for the first 5 nodes)
    def per_node(cones_fn, w):
        rows = []
        for k, b in enumerate(boxes(w)):
            cs = [b] + cones_fn()[1:]
            if k > N // 2:
                cs[1].c = cs[1].c * (np.tan(np.radians(40.0)) / np.tan(np.radians(55.0)))
            rows.append(cs)
        return rows
    mask = np.ones((N + 1, 4), bool)
    mask[:6, 3] = False
    for s, fn, w in widths:
        s.set_stage_constraint_params(per_node(fn, w))
        s.set_stage_constraint_mask(mask)
    stage_p = same("stage params + mask")
    assert not np.array_equal(stage_p, stage_b)

    try:
        aut.set_constraint_params([cuda_mpc.Box(u_min=[0.0, 0.0])] + aut_cones()[1:])
        raise AssertionError("a Box of the wrong width must be rejected")
    except ValueError:
        pass
    print(f"[auto slacks]            manual == mixed == automatic (bit-identical) through closed loop, stage "
          f"bounds, stage params and mask | user width {aut.nx_bar}, hidden slacks {aut.n_slack}")


def test_affine_soc_compiled_as_soc():
    """An AffineSecondOrderCone that only selects entries (common row scale, b = 0, single positive c
    entry) compiles as SecondOrderCone with no slacks: bit-identical to writing the SecondOrderCone,
    including runtime and per-node parameter updates; a non-selection update is rejected."""
    N, nxb = 30, 9

    def unit(i, s=1.0):
        e = np.zeros(nxb, np.float32)
        e[i] = s
        return e

    def affine(deg, tilt_deg=25.0):
        # scaled rows (2x) and an apex offset, to exercise slope = c / a and offset = -d / c
        t = np.tan(np.radians(deg))
        return [cuda_mpc.Box(),
                cuda_mpc.AffineSecondOrderCone(A=np.stack([unit(0, 2.0), unit(1, -2.0)]), c=unit(2, 2.0 * t), d=-2.0 * t * 0.5),
                cuda_mpc.AffineSecondOrderCone(A=np.stack([unit(6), unit(7)]), c=unit(8, np.tan(np.radians(tilt_deg)))),
                cuda_mpc.L2Ball(indices=[6, 7, 8], radius=16.0)]

    def soc(deg, tilt_deg=25.0):
        return [cuda_mpc.Box(),
                cuda_mpc.SecondOrderCone(iz=2, ix=[0, 1], slope=float(np.float32(2.0 * np.tan(np.radians(deg)))) / 2.0,
                                         offset=-float(np.float32(-2.0 * np.tan(np.radians(deg)) * 0.5)) / float(np.float32(2.0 * np.tan(np.radians(deg))))),
                cuda_mpc.SecondOrderCone(iz=8, ix=[6, 7], slope=float(np.float32(np.tan(np.radians(tilt_deg))))),
                cuda_mpc.L2Ball(indices=[6, 7, 8], radius=16.0)]

    def make(cones):
        s = cuda_mpc.compile_solver(cuda_mpc.models.rocket(), N=N, constraints=cones)
        s.set_options(sqp_iterations=2, admm_iterations=150, dt=0.1, exit_tol=1e-4, rel_tol=1e-4)
        s.set_cost_and_bounds(
            Q=[10.0] * 3 + [1.0] * 3 + [0.2] * 3, Q_terminal=[200.0] * 3 + [50.0] * 3 + [0.2] * 3,
            x_min=[-200, -200, 0.0, -30, -30, -30, -20, -20, 3.0], x_max=[200, 200, 200, 30, 30, 30, 20, 20, 16.0],
            rho_x=[40.0] * 3 + [25.0] * 3, rho_u=[25.0] * 3, Wdu=[0.0] * 3, nominal_dt=0.1)
        s.set_constraint_params(cones)
        s.set_reference([0, 0, 0, 0, 0, 0, 0, 0, 9.81])
        return s

    aff, ref = make(affine(55.0)), make(soc(55.0))
    assert aff.n_slack == 0 and aff.nx_bar == 9
    assert [type(c).__name__ for c in aff._constraints] == ["Box", "SecondOrderCone", "SecondOrderCone", "L2Ball"]
    assert abs(aff._constraints[1].slope - np.tan(np.radians(55.0))) < 1e-6 and abs(aff._constraints[1].offset - 0.5) < 1e-6

    def run(s, steps=5):
        x, u, out = np.array([35.0, -25.0, 60.0, -4.0, 3.0, -8.0]), np.array([0.0, 0.0, 9.81]), []
        for _ in range(steps):
            uo, _ = s.solve(x, u)
            u = uo.astype(np.float64)
            out.append(s.predicted_trajectory().copy())
            x = x + 0.1 * np.concatenate([x[3:6], u - [0.0, 0.0, 9.81]])
        s.reset()
        return np.array(out)

    def same(tag):
        a, b = run(aff), run(ref)
        assert np.array_equal(a, b), f"{tag}: compiled-as-SOC differs from SecondOrderCone ({np.abs(a - b).max():.3e})"
        return a

    base = same("uniform")
    aff.set_constraint_params(affine(40.0, 20.0))
    ref.set_constraint_params(soc(40.0, 20.0))
    upd = same("runtime update")
    assert not np.array_equal(upd, base)
    aff.set_stage_constraint_params([affine(55.0) if k <= N // 2 else affine(35.0) for k in range(N + 1)])
    ref.set_stage_constraint_params([soc(55.0) if k <= N // 2 else soc(35.0) for k in range(N + 1)])
    same("per-node params")

    bad = affine(55.0)
    bad[1].A[0, 1] = 0.3  # no longer a selection: the compiled SecondOrderCone cannot hold it
    try:
        aff.set_constraint_params(bad)
        raise AssertionError("a non-selection update of a cone compiled as SecondOrderCone must be rejected")
    except ValueError:
        pass
    # shapes that must stay lifted
    lifted = [cuda_mpc.AffineSecondOrderCone(A=np.stack([unit(0), unit(1)]), b=[0.1, 0.0], c=unit(2)),
              cuda_mpc.AffineSecondOrderCone(A=np.stack([unit(0), unit(1, 2.0)]), c=unit(2)),
              cuda_mpc.AffineSecondOrderCone(A=np.stack([unit(0), unit(1)]), c=unit(2, -1.0)),
              cuda_mpc.AffineSecondOrderCone(A=np.stack([unit(0), unit(1)]), c=unit(2) + unit(3)),
              cuda_mpc.AffineSecondOrderCone(A=np.stack([unit(0), unit(0)]), c=unit(2))]
    assert all(c.compiled_form() is c for c in lifted)
    print(f"[affine SOC -> SOC]      selection cones compile as SecondOrderCone (no slacks, NX_BAR {aff.nx_bar}); "
          f"bit-identical through runtime and per-node updates")


def test_auto_obca_duals_match_model_duals():
    """models.bicycle() (no duals) with OBCA: the solver adds the 16 duals itself (hidden, >= 0); the
    result must be bit-identical to models.bicycle(n_obs=2) with the duals written into the model,
    through closed-loop solves and per-node constraint parameters."""
    N, dt = 40, 0.1
    ego_g = [1.0, 0.5, 0.4, 0.4]

    def obca(dy=0.0):
        return cuda_mpc.OBCA(n_obs=2, pose=[0, 1, 2], obs_min=[3.0, -2.0 + dy, 3.0, 0.7 + dy], obs_max=[4.0, -0.5 + dy, 4.0, 2.0 + dy],
                             ego_g=ego_g, d_min=0.1)

    def make(model):
        cons = [obca(), cuda_mpc.L2Ball(indices=[4, 5], radius=1.8)]
        s = cuda_mpc.compile_solver(model, N=N, constraints=cons)
        s.set_options(sqp_iterations=3, admm_iterations=250, dt=dt, exit_tol=1e-3, rel_tol=1e-3)
        w = model.nx_bar
        s.set_cost_and_bounds(
            Q=[1.0, 1.0, 1.0, 0.1, 0.01, 0.1] + [0.0] * (w - 6),
            Q_terminal=[50.0, 50.0, 50.0, 1.0, 0.01, 0.1] + [0.0] * (w - 6),
            x_min=[-1e7, -1e7, -1e7, -2.0, -2.0, -0.6] + [0.0] * (w - 6),  # model duals >= 0 by hand
            x_max=[1e7, 1e7, 1e7, 2.0, 2.0, 0.6] + [1e7] * (w - 6),
            rho_x=[1000.0] * 4, rho_u=[1000.0] * 2, Wdu=[0.0] * 2, nominal_dt=dt)
        s.set_constraint_params(cons)
        s.set_reference([0.0, 0.0, np.pi, 0.0])
        return s

    man, aut = make(cuda_mpc.models.bicycle(n_obs=2)), make(cuda_mpc.models.bicycle())
    assert (man.nx_bar, man.n_slack) == (22, 0) and (aut.nx_bar, aut.n_slack) == (6, 16)

    def run(s, steps=5):
        x, u, out = np.array([7.0, 0.1, np.pi, 0.0]), np.zeros(2), []
        for _ in range(steps):
            uo, _ = s.solve(x, u)
            u = uo.astype(np.float64)
            out.append(s.predicted_trajectory(include_slacks=True).copy())
            x = x + dt * np.array([x[3] * np.cos(x[2]), x[3] * np.sin(x[2]), x[3] * np.tan(u[1]) / 2.5, u[0]])
        s.reset()
        return np.array(out)

    a, b = run(man), run(aut)
    assert np.array_equal(a, b), f"automatic OBCA duals differ from model duals ({np.abs(a - b).max():.3e})"
    assert aut.predicted_trajectory().shape == (N + 1, 6)
    # duals >= 0 to ADMM accuracy (the plan is the consensus average; the model-dual solver gives the same)
    assert float(b[:, 1:, 6:].max()) > 1e-3 and float(b[:, 1:, 6:].min()) > -0.05, "hidden duals unused or negative"
    for s in (man, aut):
        s.set_stage_constraint_params([[obca(0.02 * k), cuda_mpc.L2Ball(indices=[4, 5], radius=1.8)] for k in range(N + 1)])
    a2, b2 = run(man), run(aut)
    assert np.array_equal(a2, b2) and not np.array_equal(a2, a)
    print("[auto OBCA duals]        models.bicycle() + OBCA == bicycle(n_obs=2) (bit-identical), 16 hidden duals")


def test_auto_slacks_lti_carry():
    """LTI model with an automatic-slack cone: the hidden slacks of node 0 are carried from the previous
    plan (carry_passive_inputs, always on for inputs the solver adds), which matches feeding them back through u_prev by
    hand as LTI models with explicit slacks need, to float rounding."""
    def make(manual):
        nu = 5 if manual else 2
        model = cuda_mpc.ModelSpec(
            name=f"PyTestDoubleIntAuto{nu}", nx=4, nu=nu, nu_ctrl=2, is_lti=True,
            dynamics_body="dx[0] = x[2]; dx[1] = x[3]; dx[2] = u[0]; dx[3] = u[1];",
            jacobian_body="Jx[0 * NX + 2] = 1.0f; Jx[1 * NX + 3] = 1.0f; Ju[2 * NU + 0] = 1.0f; Ju[3 * NU + 1] = 1.0f;",
        )
        w = 4 + nu
        A = np.zeros((2, w), np.float32); A[0, :4] = [1.0, 0.5, 0.0, 0.0]; A[1, :4] = [0.0, 2.0, 0.3, 0.0]
        c = np.zeros(w, np.float32); c[:4] = [0.3, 0.0, 0.2, 0.0]
        kw = dict(it=6, iu=[7, 8]) if manual else {}
        cons = [cuda_mpc.Box(), cuda_mpc.AffineSecondOrderCone(**kw, A=A, b=np.array([-0.4, 0.0], np.float32), c=c, d=0.6)]
        s = cuda_mpc.compile_solver(model, N=15, constraints=cons)
        s.set_options(sqp_iterations=1, admm_iterations=300, dt=0.1, exit_tol=1e-6, rel_tol=1e-6)
        s.set_cost_and_bounds(Q=[10.0, 10.0, 1.0, 1.0, 0.5, 0.5], Q_terminal=[50.0, 50.0, 5.0, 5.0, 0.5, 0.5],
                              x_min=[-3.0, -3.0, -2.0, -2.0, -3.0, -3.0], x_max=[3.0, 3.0, 2.0, 2.0, 3.0, 3.0],
                              rho_x=[40.0, 12.0, 30.0, 10.0], rho_u=[30.0, 10.0] + [20.0] * (3 if manual else 0),
                              Wdu=[0.0] * 2, nominal_dt=0.1, slack_rho=20.0)
        s.set_constraint_params(cons)
        s.set_reference([2.5, 1.5, 0.0, 0.0, 0.0, 0.0])
        return s
    man, aut = make(True), make(False)
    xm = xa = np.array([0.2, 0.0, 0.0, 0.0])
    um, ua = np.zeros(5), np.zeros(2)
    worst = 0.0
    for _ in range(25):
        uo_m, _ = man.solve(xm, um)
        uo_a, _ = aut.solve(xa, ua)
        worst = max(worst, float(np.abs(uo_m - uo_a).max()))
        um = np.concatenate([uo_m, man.predicted_trajectory()[1, 6:9]])  # the manual carry
        ua = uo_a.astype(np.float64)
        step = lambda x, u: x + 0.1 * np.array([x[2], x[3], u[0], u[1]])
        xm, xa = step(xm, uo_m), step(xa, uo_a)
    print(f"[auto slacks LTI carry]  max |u_auto - u_manual| over 25 closed-loop steps = {worst:.2e}")
    assert worst < 1e-4, f"automatic LTI slack carry diverges from the manual carry: {worst}"


def test_custom_nonlinear_dynamics_auto_jacobian():
    """
    Arbitrary user-defined nonlinear unicycle robot [x, y, theta] with NO hand-written
    Jacobian (automatically uses GPU central finite differences via ModelSpec),
    solving closed-loop trajectory stabilization under Box + L2Ball constraints!
    """
    unicycle = cuda_mpc.ModelSpec(
        name="PyCustomUnicycleAutoJac",
        nx=3,
        nu=2,
        is_lti=False,
        dynamics_body="""
        dx[0] = u[0] * cosf(x[2]);
        dx[1] = u[0] * sinf(x[2]);
        dx[2] = u[1];
        """,
        # jacobian_body intentionally omitted -> uses GPU central finite differences!
    )
    cs = [
        cuda_mpc.Box(),
        cuda_mpc.L2Ball(indices=[3, 4], radius=2.2),  # sqrt(v^2 + omega^2) <= 2.2
    ]
    N = 40
    dt = 0.05
    solver = cuda_mpc.compile_solver(unicycle, N=N, constraints=cs)
    solver.set_options(sqp_iterations=3, admm_iterations=300, dt=dt, exit_tol=1e-4, rel_tol=1e-4)
    solver.set_cost_and_bounds(
        Q=[15.0, 15.0, 3.0, 0.2, 0.2],
        Q_terminal=[100.0, 100.0, 20.0, 0.2, 0.2],
        x_min=[-10.0, -10.0, -6.28, -2.0, -2.0],
        x_max=[ 10.0,  10.0,  6.28,  2.0,  2.0],
        rho_x=[30.0, 30.0, 15.0],
        rho_u=[15.0, 15.0],
        Wdu=[0.05, 0.05],
        nominal_dt=dt,
    )
    solver.set_constraint_params(cs)
    solver.set_reference([0.0, 0.0, 0.0, 0.0, 0.0])

    x = np.array([-2.5, 1.5, -0.4], dtype=np.float64)
    u = np.array([0.0, 0.0], dtype=np.float64)
    max_norm = 0.0
    freqs = []
    for _ in range(100):
        u_opt, st = solver.solve(x, u)
        u = u_opt.astype(np.float64)
        max_norm = max(max_norm, float(np.hypot(u[0], u[1])))
        freqs.append(st["freq_hz"])
        # RK4 plant step
        def f(s):
            return np.array([u[0] * np.cos(s[2]), u[0] * np.sin(s[2]), u[1]])
        k1 = f(x); k2 = f(x + 0.5 * dt * k1); k3 = f(x + 0.5 * dt * k2); k4 = f(x + dt * k3)
        x = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    pos_err = float(np.hypot(x[0], x[1]))
    print(
        f"[custom unicycle autoJ]  med_freq={np.median(freqs):.1f} Hz | "
        f"x_end=({x[0]:.3f},{x[1]:.3f},{x[2]:.3f}) | max||u||={max_norm:.3f} (lim 2.200)"
    )
    assert pos_err < 0.05, f"Unicycle failed to converge: pos_err={pos_err}"
    assert max_norm <= 2.22, f"Control L2Ball violated: {max_norm}"


def test_5_obstacle_obca_exact_splitting():
    """Verify OBCAConstraint<BicycleModel<5>, 5, 0, 1, 2> (5 obstacles, pose = the first three states) + L2Ball."""
    obs_min = [-2.0,  1.5, -2.0, -4.5,  4.0,  2.5,  4.0, -5.5, -7.0, -1.5]
    obs_max = [ 2.0,  4.5,  2.0, -1.5,  6.0,  5.5,  6.0, -2.5, -5.0,  1.5]
    model = cuda_mpc.models.bicycle(n_obs=5)
    cs = [
        cuda_mpc.OBCA(n_obs=5, pose=[0, 1, 2], obs_min=obs_min, obs_max=obs_max, d_min=0.05),
        cuda_mpc.L2Ball(indices=[4, 5], radius=1.8),
    ]
    solver = cuda_mpc.compile_solver(model, N=60, constraints=cs)
    solver.set_options(sqp_iterations=5, admm_iterations=500, dt=0.1, exit_tol=1e-4, rel_tol=1e-4)

    nx_bar = model.nx_bar
    Q = [1.0, 1.0, 1.0, 0.1] + [0.01, 0.1] + [0.0] * (nx_bar - 6)
    QT = [50.0, 50.0, 50.0, 1.0] + [0.01, 0.1] + [0.0] * (nx_bar - 6)
    xmin = [-15.0, -15.0, -6.28, -2.0] + [-2.0, -0.6] + [0.0] * (4 * 5) + [-100.0] * (4 * 5)
    xmax = [ 15.0,  15.0,  6.28,  2.0] + [ 2.0,  0.6] + [100.0] * (4 * 5) + [100.0] * (4 * 5)

    solver.set_cost_and_bounds(
        Q=Q, Q_terminal=QT, x_min=xmin, x_max=xmax,
        rho_x=[10.0, 10.0, 10.0, 10.0],
        rho_u=[10.0, 10.0] + [1.0] * (nx_bar - 6),
        Wdu=[0.0] * model.nu,
        nominal_dt=0.1,
    )
    solver.set_constraint_params(cs)
    solver.set_reference([0.0, 0.0, 0.0, 0.0])

    x = np.array([7.5, 0.2, np.pi, 0.0], dtype=np.float32)
    u = np.zeros(2, dtype=np.float32)
    u_opt, st = solver.solve(x, u)
    assert np.all(np.isfinite(u_opt))
    assert float(np.hypot(u_opt[0], u_opt[1])) <= 1.85
    print(f"[5-obs OBCA + L2Ball]    solve_ms={st['solve_ms']:.2f} ms | u=({u_opt[0]:.3f},{u_opt[1]:.3f}) | iters={st['iters_total']}")


def test_stage_constraint_mask_vs_scipy_optimum():
    """
    Per-node constraint on/off mask (Solver.set_stage_constraint_mask / ConstraintSpec.at_nodes) on the
    2D double integrator, checked against the SciPy SLSQP optimum of the problem in which each
    constraint exists only at its nodes:
      - LinearInequality p_x <= 0.4                at nodes 1..6
      - L2Ball           ||u|| <= 1.5              at nodes 1..3
      - AffineEquality   v = 0                     at the terminal node N only
    A mask with every bit on must reproduce the unmasked solution exactly, clear_stage_constraint_mask()
    must return to it, and None entries in set_stage_constraint_params must match at_nodes().
    """
    model = cuda_mpc.ModelSpec(
        name="PyTestStageMask",
        nx=4,
        nu=2,
        is_lti=True,
        dynamics_body="""
        dx[0] = x[2];
        dx[1] = x[3];
        dx[2] = u[0];
        dx[3] = u[1];
        """,
        jacobian_body="""
        Jx[0 * NX + 2] = 1.0f;
        Jx[1 * NX + 3] = 1.0f;
        Ju[2 * NU_CTRL + 0] = 1.0f;
        Ju[3 * NU_CTRL + 1] = 1.0f;
        """,
    )
    N, dt = 10, 0.1
    x0 = np.array([0.2, 0.0, 0.0, 0.0], dtype=np.float64)
    Q = np.array([10.0, 10.0, 1.0, 1.0, 0.5, 0.5])
    QT = np.array([50.0, 50.0, 5.0, 5.0, 0.5, 0.5])
    ref = np.array([2.5, 1.5, 0.0, 0.0, 0.0, 0.0])
    Ad = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)
    Bd = np.array([[0.5 * dt * dt, 0], [0, 0.5 * dt * dt], [dt, 0], [0, dt]], dtype=np.float64)

    def rollout(U_flat):
        U = U_flat.reshape(N, 2)
        X = np.zeros((N + 1, 4))
        X[0] = x0
        for k in range(N):
            X[k + 1] = Ad @ X[k] + Bd @ U[k]
        return X, U

    def obj(U_flat):
        X, U = rollout(U_flat)
        return sum(0.5 * np.sum((Q if k < N - 1 else QT) * (np.concatenate([X[k + 1], U[k]]) - ref) ** 2) for k in range(N))

    def node_z(u, k):  # stage vector w = (x_k, u_{k-1}) of node k = 1..N
        X, U = rollout(u)
        return np.concatenate([X[k], U[k - 1]])

    lin_nodes, ball_nodes, eq_nodes = range(1, 7), range(1, 4), [N]
    A_lin = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    C_eq = np.array([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float32)

    def specs():
        return [cuda_mpc.Box(),
                cuda_mpc.LinearInequality(A=A_lin, b=[0.4]),
                cuda_mpc.L2Ball(indices=(4, 5), radius=1.5),
                cuda_mpc.AffineEquality(C=C_eq, d=[0.0, 0.0])]

    def make(constraints):
        solver = cuda_mpc.compile_solver(model, N=N, constraints=constraints)
        solver.set_options(sqp_iterations=1, admm_iterations=30000, dt=dt, exit_tol=1e-9, rel_tol=0.0)
        solver.set_cost_and_bounds(Q=Q, Q_terminal=QT,
                                   x_min=[-3.0, -3.0, -2.0, -2.0, -3.0, -3.0],
                                   x_max=[ 3.0,  3.0,  2.0,  2.0,  3.0,  3.0],
                                   rho_x=[40.0, 12.0, 30.0, 10.0], rho_u=[30.0, 10.0],
                                   Wdu=[0.0, 0.0], nominal_dt=dt)
        solver.set_constraint_params(constraints)
        solver.set_reference(ref)
        return solver

    def gpu_traj(solver):
        solver.reset()
        solver.solve(x0, [0.0, 0.0])
        return solver.predicted_trajectory()

    # Every bit on reproduces the unmasked solution exactly; clearing returns to it
    plain = make(specs())
    tr_plain = gpu_traj(plain)
    plain.set_stage_constraint_mask(np.ones((N + 1, 4), dtype=bool))
    on_err = float(np.max(np.abs(gpu_traj(plain) - tr_plain)))

    # The masked problem through set_stage_constraint_mask on the same solver ...
    on = np.zeros((N + 1, 4), dtype=bool)
    on[:, 0] = True
    on[list(lin_nodes), 1] = True
    on[list(ball_nodes), 2] = True
    on[eq_nodes, 3] = True
    plain.set_stage_constraint_mask(on)
    tr_mask = gpu_traj(plain)
    plain.clear_stage_constraint_mask()
    back_err = float(np.max(np.abs(gpu_traj(plain) - tr_plain)))

    # ... through at_nodes() at compile time, and through None entries in per-node parameters
    c = specs()
    c[1].at_nodes(lin_nodes)
    c[2].at_nodes(ball_nodes)
    c[3].at_nodes(eq_nodes)
    tr_at = gpu_traj(make(c))
    none_solver = make(specs())
    none_solver.set_stage_constraint_params([[sp if on[k, j] else None for j, sp in enumerate(specs())] for k in range(N + 1)])
    tr_none = gpu_traj(none_solver)

    cons = []
    for k in range(1, N + 1):
        for i, lim in enumerate((3.0, 3.0, 2.0, 2.0)):
            cons.append({"type": "ineq", "fun": lambda u, k=k, i=i, lim=lim: lim - node_z(u, k)[i]})
            cons.append({"type": "ineq", "fun": lambda u, k=k, i=i, lim=lim: lim + node_z(u, k)[i]})
    for k in lin_nodes:
        cons.append({"type": "ineq", "fun": lambda u, k=k: 0.4 - node_z(u, k)[0]})
    for k in ball_nodes:
        cons.append({"type": "ineq", "fun": lambda u, k=k: 1.5 ** 2 - node_z(u, k)[4] ** 2 - node_z(u, k)[5] ** 2})
    for k in eq_nodes:
        cons.append({"type": "eq", "fun": lambda u, k=k: node_z(u, k)[2:4]})
    res = minimize(obj, np.zeros(2 * N), method="SLSQP", bounds=[(-3.0, 3.0)] * (2 * N), constraints=cons,
                   options={"ftol": 1e-12, "maxiter": 1000})
    assert res.success, res.message
    cost_gpu = obj(tr_mask[1:N + 1, 4:6].reshape(-1))
    rel = abs(cost_gpu - res.fun) / res.fun
    px_after = float(tr_mask[max(lin_nodes) + 1:, 0].max())
    u_after = float(np.hypot(tr_mask[max(ball_nodes) + 1:, 4], tr_mask[max(ball_nodes) + 1:, 5]).max())
    v_end = float(np.abs(tr_mask[N, 2:4]).max())
    at_err = float(np.max(np.abs(tr_at - tr_mask)))
    none_err = float(np.max(np.abs(tr_none - tr_mask)))
    print(f"[per-node on/off mask]  cost_gpu={cost_gpu:.4f} vs cost_sci={res.fun:.4f} (rel={rel:.2e}) | "
          f"p_x after node 6={px_after:.3f} (> 0.4) | ||u|| after node 3={u_after:.3f} (> 1.5) | |v_N|={v_end:.1e} | "
          f"all-on err={on_err:.1e} | after clear err={back_err:.1e} | at_nodes err={at_err:.1e} | None err={none_err:.1e}")
    assert rel < 1e-4, f"cost mismatch vs SciPy: {rel}"
    assert float(tr_mask[1:max(lin_nodes) + 1, 0].max()) < 0.4 + 1e-4
    assert float(np.hypot(tr_mask[1:max(ball_nodes) + 1, 4], tr_mask[1:max(ball_nodes) + 1, 5]).max()) < 1.5 + 1e-4
    assert v_end < 1e-4
    assert px_after > 0.45 and u_after > 1.55, "switched-off constraints should not hold where they are off"
    assert on_err == 0.0 and back_err == 0.0
    assert at_err < 1e-6 and none_err < 1e-6

    for bad in (np.ones((N, 4), dtype=bool), np.ones((N + 1, 3), dtype=bool), np.ones(N, dtype=np.int64)):
        try:
            plain.set_stage_constraint_mask(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"set_stage_constraint_mask accepted shape {bad.shape}")
    try:
        make([cuda_mpc.Box(), cuda_mpc.L2Ball(indices=(4, 5), radius=1.5).at_nodes([N + 1])])
    except ValueError:
        pass
    else:
        raise AssertionError("at_nodes accepted a node outside 0..N")


def test_stage_constraint_mask_obca_pairs():
    """
    The on/off mask on a constraint with pair variables (OBCA): with OBCA on at every node the masked
    kernel reproduces the default solution exactly; with OBCA off at every node the plan equals, bit for
    bit, the solver compiled without OBCA (the pair couplings drop out with the constraint).
    """
    model = cuda_mpc.models.bicycle(n_obs=1)
    N, dt, d_min = 30, 0.1, 0.1
    nx_bar = model.nx_bar
    obca = cuda_mpc.OBCA(n_obs=1, pose=[0, 1, 2], obs_min=[3.0, -0.6], obs_max=[4.0, 0.6], ego_g=[1.0, 0.5, 0.4, 0.4], d_min=d_min)
    ball = cuda_mpc.L2Ball(indices=[4, 5], radius=1.8)

    def make(constraints):
        solver = cuda_mpc.compile_solver(model, N=N, constraints=constraints)
        solver.set_options(sqp_iterations=10, admm_iterations=250, dt=dt, exit_tol=1e-3, rel_tol=1e-3)
        solver.set_cost_and_bounds(
            Q=[1.0, 1.0, 1.0, 0.1] + [0.01, 0.1] + [0.0] * (nx_bar - 6),
            Q_terminal=[50.0, 50.0, 50.0, 1.0] + [0.01, 0.1] + [0.0] * (nx_bar - 6),
            x_min=[-1e7, -1e7, -1e7, -2.0] + [-2.0, -0.6] + [0.0] * (nx_bar - 6),
            x_max=[ 1e7,  1e7,  1e7,  2.0] + [ 2.0,  0.6] + [1e7] * (nx_bar - 6),
            rho_x=[1000.0] * 4, rho_u=[1000.0] * 2, Wdu=[0.0] * model.nu, nominal_dt=dt)
        solver.set_constraint_params(constraints)
        solver.set_reference([0.0, 0.0, np.pi, 0.0])
        return solver

    x = np.array([7.0, 0.0, np.pi, 0.0], dtype=np.float32)

    def gpu_traj(solver):
        solver.reset()
        solver.solve(x, np.zeros(2, dtype=np.float32))
        return solver.predicted_trajectory()

    solver = make([obca, ball])
    tr_default = gpu_traj(solver)
    solver.set_stage_constraint_mask(np.full(N + 1, 0b11, dtype=np.int64))
    on_err = float(np.max(np.abs(gpu_traj(solver) - tr_default)))
    solver.set_stage_constraint_mask(np.full(N + 1, 0b10, dtype=np.int64))  # OBCA (bit 0) off everywhere
    tr_off = gpu_traj(solver)
    tr_without = gpu_traj(make([ball]))
    off_err = float(np.max(np.abs(tr_off[:, :6] - tr_without[:, :6])))
    obca_effect = float(np.max(np.abs(tr_default[:, :2] - tr_off[:, :2])))
    print(f"[on/off mask, OBCA pairs]  all-on err={on_err:.1e} | OBCA-off vs compiled-without err={off_err:.1e} | "
          f"max path change from OBCA={obca_effect:.3f}")
    assert on_err == 0.0
    assert off_err == 0.0
    assert obca_effect > 0.05, "OBCA should change the plan where it is on"


# ---------- NonlinearInequality (g(w) <= 0, linearized once per SQP iteration) ----------

def _nl_double_integrator(name):
    return cuda_mpc.ModelSpec(
        name=name, nx=4, nu=2, is_lti=True,
        dynamics_body="dx[0] = x[2]; dx[1] = x[3]; dx[2] = u[0]; dx[3] = u[1];",
        jacobian_body="Jx[0 * NX + 2] = 1.0f; Jx[1 * NX + 3] = 1.0f; Ju[2 * NU_CTRL + 0] = 1.0f; Ju[3 * NU_CTRL + 1] = 1.0f;",
    )


_NL_N, _NL_DT = 30, 0.1
_NL_Q = np.array([5.0, 5.0, 0.5, 0.5, 0.1, 0.1])
_NL_QT = np.array([200.0, 200.0, 5.0, 5.0, 0.1, 0.1])
_NL_REF = np.array([2.0, 0.05, 0.0, 0.0, 0.0, 0.0])
_NL_LO = [-5.0, -5.0, -3.0, -3.0, -4.0, -4.0]
_NL_HI = [5.0, 5.0, 3.0, 3.0, 4.0, 4.0]
# Two keep-out disks on the way to the goal and an input-dependent row a_x * v_x <= amax
_DISKS_G = """
g[0] = sq(p[2]) - sq(x[0] - p[0]) - sq(x[1] - p[1]);
g[1] = sq(p[5]) - sq(x[0] - p[3]) - sq(x[1] - p[4]);
g[2] = u[0] * x[2] - p[6];
"""
_DISKS_J = """
J[0 * NX_BAR + 0] = -2.0f * (x[0] - p[0]); J[0 * NX_BAR + 1] = -2.0f * (x[1] - p[1]);
J[1 * NX_BAR + 0] = -2.0f * (x[0] - p[3]); J[1 * NX_BAR + 1] = -2.0f * (x[1] - p[4]);
J[2 * NX_BAR + 2] = u[0];                  J[2 * NX_BAR + NX + 0] = x[2];
"""
_DISKS_P = [0.8, 0.0, 0.35, 1.5, 0.1, 0.25, 2.0]


def _nl_g(z, prm=_DISKS_P):
    """The three rows of _DISKS_G for stage vectors z (..., 6)."""
    return np.stack([prm[2] ** 2 - (z[..., 0] - prm[0]) ** 2 - (z[..., 1] - prm[1]) ** 2,
                     prm[5] ** 2 - (z[..., 0] - prm[3]) ** 2 - (z[..., 1] - prm[4]) ** 2,
                     z[..., 4] * z[..., 2] - prm[6]], axis=-1)


def _nl_solver(model, constraints, sqp=12, admm=3000, rho=(20.0,) * 6, E=None):
    s = cuda_mpc.compile_solver(model, N=_NL_N, constraints=constraints)
    s.set_options(sqp_iterations=sqp, admm_iterations=admm, dt=_NL_DT, exit_tol=1e-7, rel_tol=0.0)
    s.set_cost_and_bounds(Q=_NL_Q, Q_terminal=_NL_QT, x_min=_NL_LO, x_max=_NL_HI, rho_x=list(rho[:4]),
                          rho_u=list(rho[4:]), Wdu=[0.0, 0.0], nominal_dt=_NL_DT, custom_E=E)
    s.set_constraint_params(constraints)
    s.set_reference(_NL_REF)
    return s


def _nl_plan(s):
    s.reset()
    s.solve(np.zeros(4), [0.0, 0.0])
    return s.predicted_trajectory()


def _nl_lti():
    dt, N = _NL_DT, _NL_N
    Ad = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)
    Bd = np.array([[0.5 * dt * dt, 0], [0, 0.5 * dt * dt], [dt, 0], [0, dt]], dtype=np.float64)

    def stages(U_flat):
        U = U_flat.reshape(N, 2)
        X = np.zeros((N + 1, 4))
        for k in range(N):
            X[k + 1] = Ad @ X[k] + Bd @ U[k]
        return np.concatenate([X[1:], U], axis=1)  # row k-1 = stage vector of node k

    def cost(U_flat):
        Z = stages(U_flat)
        W = np.vstack([np.tile(_NL_Q, (N - 1, 1)), _NL_QT])
        return 0.5 * float(np.sum(W * (Z - _NL_REF) ** 2))

    return stages, cost


def _nl_scipy_polish(stages, cost, U0, g_fun, nodes=None):
    """SLSQP local optimum of the exact nonlinear problem started from the GPU plan U0."""
    N = _NL_N
    sel = np.arange(N) if nodes is None else np.asarray(sorted(nodes)) - 1
    cons = [{"type": "ineq", "fun": lambda U: -g_fun(stages(U)[sel]).ravel()},
            {"type": "ineq", "fun": lambda U: (np.array(_NL_HI[:4]) - stages(U)[:, :4]).ravel()},
            {"type": "ineq", "fun": lambda U: (stages(U)[:, :4] - np.array(_NL_LO[:4])).ravel()}]
    return minimize(cost, U0, method="SLSQP", bounds=[(-4.0, 4.0)] * (2 * N), constraints=cons,
                    options={"ftol": 1e-13, "maxiter": 1000})


def test_nonlinear_inequality_affine_matches_linear_inequality():
    """An affine g (3 rows) linearizes to itself: NonlinearInequality with an analytic or a
    finite-difference Jacobian must reproduce LinearInequality's solution."""
    model = _nl_double_integrator("PyNLAffine")
    A = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.5, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0, 0.3, 0.0]], np.float32)
    b = np.array([1.2, 0.3, 0.9], np.float32)
    g = "for (int r = 0; r < 3; ++r) { float s = -p[18 + r]; for (int c = 0; c < NX_BAR; ++c) s += p[r * 6 + c] * w[c]; g[r] = s; }"
    J = "for (int r = 0; r < 3; ++r) for (int c = 0; c < NX_BAR; ++c) J[r * NX_BAR + c] = p[r * 6 + c];"
    prm = list(A.ravel()) + list(b)
    ref = _nl_plan(_nl_solver(model, [cuda_mpc.Box(), cuda_mpc.LinearInequality(A=A, b=b)], sqp=3))
    for label, jac in (("analytic", J), ("fin-diff", None)):
        tr = _nl_plan(_nl_solver(model, [cuda_mpc.Box(), cuda_mpc.NonlinearInequality(rows=3, g_body=g, jacobian_body=jac, params=prm)], sqp=3))
        err = float(np.max(np.abs(tr - ref)))
        viol = float(np.max(tr[1:] @ A.T - b))
        print(f"[NL affine {label}]  max |traj - LinearInequality traj| = {err:.1e} | max A w - b = {viol:+.1e}")
        assert err < 2e-4, f"{label}: affine NonlinearInequality differs from LinearInequality by {err}"
        assert viol < 1e-4


def test_nonlinear_inequality_keepout_vs_scipy():
    """Nonconvex keep-out disks plus a bilinear input-state row, analytic and finite-difference
    Jacobians, uniform and anisotropic metrics: the GPU plan is a KKT point of the exact nonlinear
    problem (SciPy SLSQP started from it neither lowers the cost nor moves it), every row holds at
    every node, and without the constraint the path crosses the disks."""
    model = _nl_double_integrator("PyNLKeepOut")
    stages, cost = _nl_lti()
    free = _nl_plan(_nl_solver(model, [cuda_mpc.Box()], sqp=1))
    free_g = float(np.max(_nl_g(free[1:])[:, :2]))
    plans = {}
    for label, jac, rho, E in (("analytic", _DISKS_J, (20.0,) * 6, None),
                               ("fin-diff", None, (20.0,) * 6, None),
                               ("aniso   ", _DISKS_J, (15.0, 30.0, 10.0, 25.0, 20.0, 12.0), [1.3, 0.7, 1.0, 1.6, 0.8, 1.2])):
        spec = cuda_mpc.NonlinearInequality(rows=3, g_body=_DISKS_G, jacobian_body=jac, params=_DISKS_P)
        tr = _nl_plan(_nl_solver(model, [cuda_mpc.Box(), spec], rho=rho, E=E))
        plans[label] = tr
        U = tr[1:, 4:6].ravel()
        res = _nl_scipy_polish(stages, cost, U, _nl_g)
        assert res.success, res.message
        c_gpu, viol = cost(U), float(np.max(_nl_g(stages(U))))
        rel = (c_gpu - res.fun) / res.fun
        moved = float(np.max(np.abs(res.x - U)))
        print(f"[NL keep-out {label}]  cost gpu={c_gpu:.5f} vs SciPy polish={res.fun:.5f} (rel {rel:+.1e}) | "
              f"SciPy moved u by {moved:.1e} | max g = {viol:+.1e} (unconstrained path: {free_g:+.3f})")
        assert free_g > 0.1, "the unconstrained path should cross a disk"
        assert viol < 2e-4, f"{label}: nonlinear row violated: {viol}"
        assert abs(rel) < 1e-4, f"{label}: not a local optimum (rel {rel})"
        assert moved < 2e-2, f"{label}: SciPy moved the plan by {moved}"
    fd = float(np.max(np.abs(plans["analytic"] - plans["fin-diff"])))
    print(f"[NL keep-out]  analytic vs finite-difference Jacobian: max |traj diff| = {fd:.1e}")
    assert fd < 1e-3


def test_nonlinear_inequality_concave_iterates_feasible():
    """For concave g (keep-out sets) each linearization is an inner approximation (convex-concave
    procedure): every SQP iterate is feasible and the cost never increases. The QPs are solved tightly
    (30000 ADMM iterations), since the property holds up to the accuracy of each QP solve."""
    model = _nl_double_integrator("PyNLConcave")
    stages, cost = _nl_lti()
    g2 = "g[0] = sq(p[2]) - sq(x[0] - p[0]) - sq(x[1] - p[1]);\ng[1] = sq(p[5]) - sq(x[0] - p[3]) - sq(x[1] - p[4]);"
    costs, viols = [], []
    for sqp in range(1, 9):
        tr = _nl_plan(_nl_solver(model, [cuda_mpc.Box(), cuda_mpc.NonlinearInequality(rows=2, g_body=g2, params=_DISKS_P[:6])],
                                 sqp=sqp, admm=30000))
        U = tr[1:, 4:6].ravel()
        costs.append(cost(U))
        viols.append(float(np.max(_nl_g(stages(U))[:, :2])))
    print(f"[NL concave iterates]  cost per SQP iteration {np.round(costs, 4)} | max g per iteration {np.array(viols).max():+.1e}")
    assert max(viols) < 3e-4, f"an SQP iterate left the feasible set: {viols}"
    assert all(b <= a * (1 + 1e-5) + 1e-6 for a, b in zip(costs, costs[1:])), f"cost increased: {costs}"


def test_nonlinear_inequality_per_node_and_mask():
    """Per-node parameters (a disk that moves along the horizon) and the on/off mask (a disk enforced
    only at some nodes): each matches SciPy's local optimum of the same per-node problem."""
    model = _nl_double_integrator("PyNLPerNode")
    stages, cost = _nl_lti()
    N = _NL_N
    g1, j1 = "g[0] = sq(p[2]) - sq(x[0] - p[0]) - sq(x[1] - p[1]);", "J[0] = -2.0f * (x[0] - p[0]); J[1] = -2.0f * (x[1] - p[1]);"
    cx = lambda k: 1.4 - 0.02 * k
    spec = lambda c: cuda_mpc.NonlinearInequality(rows=1, g_body=g1, jacobian_body=j1, params=[c, 0.0, 0.35])

    s = _nl_solver(model, [cuda_mpc.Box(), spec(cx(0))])
    s.set_stage_constraint_params([[cuda_mpc.Box(), spec(cx(k))] for k in range(N + 1)])
    tr = _nl_plan(s)
    centers = np.array([cx(k) for k in range(1, N + 1)])
    g_moving = lambda Z: (0.35 ** 2 - (Z[:, 0] - centers[: len(Z)]) ** 2 - Z[:, 1] ** 2)[:, None]
    U = tr[1:, 4:6].ravel()
    res = _nl_scipy_polish(stages, cost, U, g_moving)
    rel = (cost(U) - res.fun) / res.fun
    viol = float(np.max(g_moving(stages(U))))
    print(f"[NL per-node moving disk]  rel cost vs SciPy {rel:+.1e} | max g {viol:+.1e}")
    assert res.success and abs(rel) < 1e-4 and viol < 2e-4

    on_nodes = list(range(8, N + 1))   # disk only from node 8 on
    tr = _nl_plan(_nl_solver(model, [cuda_mpc.Box(), spec(0.8).at_nodes(on_nodes)]))
    g_fixed = lambda Z: (0.35 ** 2 - (Z[:, 0] - 0.8) ** 2 - Z[:, 1] ** 2)[:, None]
    U = tr[1:, 4:6].ravel()
    res = _nl_scipy_polish(stages, cost, U, g_fixed, nodes=on_nodes)
    rel = (cost(U) - res.fun) / res.fun
    g_all = g_fixed(stages(U)).ravel()
    print(f"[NL masked disk]  rel cost vs SciPy {rel:+.1e} | max g on its nodes {g_all[np.array(on_nodes) - 1].max():+.1e} | "
          f"max g on the other nodes {g_all[:on_nodes[0] - 1].max():+.2f}")
    assert res.success and abs(rel) < 1e-4
    assert g_all[np.array(on_nodes) - 1].max() < 2e-4


def test_nonlinear_inequality_nonlinear_dynamics():
    """Unicycle (nonlinear dynamics, finite-difference model Jacobian, exact RK4 sensitivities) cruising
    past a keep-out disk on its path: the plan satisfies its own RK4 dynamics, is feasible, and is a KKT
    point of the RK4-discretized nonlinear problem. (The unicycle starts moving: from rest, with near-zero
    heading and turn-rate weights, full-step SQP without a line search falls into a 2-cycle between
    mirror-image paths, with or without the disk; meaningful weights or a warm start avoid it.)"""
    model = cuda_mpc.ModelSpec(
        name="PyNLUnicycle", nx=4, nu=2, exact_rk4_jacobian=True,
        dynamics_body="dx[0] = x[3] * cosf(x[2]); dx[1] = x[3] * sinf(x[2]); dx[2] = u[1]; dx[3] = u[0];",
    )
    N, dt = 30, 0.1
    Q = np.array([0.5, 2.0, 0.5, 1.0, 0.2, 0.2]); QT = np.array([50.0, 50.0, 5.0, 5.0, 0.2, 0.2])
    ref = np.array([3.5, 0.0, 0.0, 1.0, 0.0, 0.0])
    lo, hi = [-10.0, -10.0, -10.0, -2.0, -3.0, -2.0], [10.0, 10.0, 10.0, 2.0, 3.0, 2.0]
    disk = cuda_mpc.NonlinearInequality(rows=1, g_body="g[0] = sq(p[2]) - sq(x[0] - p[0]) - sq(x[1] - p[1]);", params=[1.5, 0.1, 0.4])
    s = cuda_mpc.compile_solver(model, N=N, constraints=[cuda_mpc.Box(), disk])
    s.set_options(sqp_iterations=25, admm_iterations=3000, dt=dt, exit_tol=1e-7, rel_tol=0.0, initial_guess="hold_state")
    s.set_cost_and_bounds(Q=Q, Q_terminal=QT, x_min=lo, x_max=hi, rho_x=[20.0] * 4, rho_u=[20.0] * 2,
                          Wdu=[0.0, 0.0], nominal_dt=dt)
    s.set_constraint_params([cuda_mpc.Box(), disk])
    s.set_reference(ref)
    x0 = np.array([0.0, 0.0, 0.0, 1.0])
    s.reset()
    s.solve(x0, [0.0, 0.0])
    tr = s.predicted_trajectory().astype(np.float64)

    def f(x, u):
        return np.array([x[3] * np.cos(x[2]), x[3] * np.sin(x[2]), u[1], u[0]])

    def stages(U_flat):
        U = U_flat.reshape(N, 2)
        X = np.zeros((N + 1, 4)); X[0] = x0
        for k in range(N):
            k1 = f(X[k], U[k]); k2 = f(X[k] + 0.5 * dt * k1, U[k]); k3 = f(X[k] + 0.5 * dt * k2, U[k]); k4 = f(X[k] + dt * k3, U[k])
            X[k + 1] = X[k] + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        return np.concatenate([X[1:], U], axis=1)

    def cost(U_flat):
        Z = stages(U_flat)
        W = np.vstack([np.tile(Q, (N - 1, 1)), QT])
        return 0.5 * float(np.sum(W * (Z - ref) ** 2))

    gd = lambda Z: 0.16 - (Z[:, 0] - 1.5) ** 2 - (Z[:, 1] - 0.1) ** 2
    U = tr[1:, 4:6].ravel()
    dyn_err = float(np.max(np.abs(stages(U)[:, :4] - tr[1:, :4])))
    cons = [{"type": "ineq", "fun": lambda V: -gd(stages(V))},
            {"type": "ineq", "fun": lambda V: 2.0 - np.abs(stages(V)[:, 3])}]
    res = minimize(cost, U, method="SLSQP", bounds=[(-3.0, 3.0), (-2.0, 2.0)] * N, constraints=cons,
                   options={"ftol": 1e-13, "maxiter": 1000})
    rel = (cost(U) - res.fun) / res.fun
    viol = float(np.max(gd(stages(U))))
    print(f"[NL unicycle]  RK4 rollout vs plan {dyn_err:.1e} | max g {viol:+.1e} | rel cost vs SciPy {rel:+.1e} | "
          f"SciPy moved u by {np.max(np.abs(res.x - U)):.1e}")
    assert res.success, res.message
    assert dyn_err < 1e-3 and viol < 2e-4 and abs(rel) < 1e-4


# ---------- NonlinearEquality (g(w) = 0, linearized once per SQP iteration) ----------

def test_nonlinear_equality_affine_matches_affine_equality():
    """An affine g (2 rows) linearizes to itself: NonlinearEquality with an analytic or a
    finite-difference Jacobian must reproduce AffineEquality's solution."""
    model = _nl_double_integrator("PyNLEqAffine")
    C = np.array([[1.0, -0.5, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0, -0.2, 0.0]], np.float32)
    d = np.array([0.0, 0.1], np.float32)
    g = "for (int r = 0; r < 2; ++r) { float s = -p[12 + r]; for (int c = 0; c < NX_BAR; ++c) s += p[r * 6 + c] * w[c]; g[r] = s; }"
    J = "for (int r = 0; r < 2; ++r) for (int c = 0; c < NX_BAR; ++c) J[r * NX_BAR + c] = p[r * 6 + c];"
    prm = list(C.ravel()) + list(d)
    ref = _nl_plan(_nl_solver(model, [cuda_mpc.Box(), cuda_mpc.AffineEquality(C=C, d=d)], sqp=3, admm=20000))
    ref_viol = float(np.max(np.abs(ref[1:] @ C.T - d)))
    # Both plans are ADMM solutions (AffineEquality's own rows hold to ~7e-4 here); the finite-difference
    # rows differ from C by float32 roundoff, which moves the ADMM iterates within that accuracy
    for label, jac, tol in (("analytic", J, 5e-4), ("fin-diff", None, 2e-3)):
        tr = _nl_plan(_nl_solver(model, [cuda_mpc.Box(), cuda_mpc.NonlinearEquality(rows=2, g_body=g, jacobian_body=jac, params=prm)], sqp=3, admm=20000))
        err = float(np.max(np.abs(tr - ref)))
        viol = float(np.max(np.abs(tr[1:] @ C.T - d)))
        print(f"[NLEq affine {label}]  max |traj - AffineEquality traj| = {err:.1e} | max |C w - d| = {viol:.1e} (AffineEquality: {ref_viol:.1e})")
        assert err < tol, f"{label}: affine NonlinearEquality differs from AffineEquality by {err}"
        assert viol < 1e-3


_CIRCLE_G = "g[0] = sq(x[0]) + sq(x[1]) - sq(p[0]);"
_CIRCLE_J = "J[0 * NX_BAR + 0] = 2.0f * x[0]; J[0 * NX_BAR + 1] = 2.0f * x[1];"


def test_nonlinear_equality_circle_vs_scipy():
    """A curved equality (stay on the circle |p| = r while heading for a goal off it), analytic and
    finite-difference Jacobians: the row holds at every node and the GPU plan is a KKT point of the
    exact nonlinear problem (SciPy SLSQP started from it neither lowers the cost nor moves it)."""
    model = _nl_double_integrator("PyNLEqCircle")
    stages, cost = _nl_lti()
    r = 1.0
    x0 = np.array([r, 0.0, 0.0, 0.0])
    g_fun = lambda Z: (Z[..., 0] ** 2 + Z[..., 1] ** 2 - r * r)[..., None]
    N = _NL_N
    plans = {}
    for label, jac in (("analytic", _CIRCLE_J), ("fin-diff", None)):
        s = _nl_solver(model, [cuda_mpc.Box(), cuda_mpc.NonlinearEquality(rows=1, g_body=_CIRCLE_G, jacobian_body=jac, params=[r])])
        s.set_reference([-0.4, 1.6, 0.0, 0.0, 0.0, 0.0])
        s.reset()
        s.solve(x0, [0.0, 0.0])
        tr = s.predicted_trajectory()
        plans[label] = tr
        U = tr[1:, 4:6].ravel().astype(np.float64)

        def stages0(U_flat):  # the LTI rollout from x0 (not the origin)
            Uk = U_flat.reshape(N, 2)
            dt = _NL_DT
            X = np.zeros((N + 1, 4)); X[0] = x0
            for k in range(N):
                X[k + 1] = X[k] + dt * np.array([X[k, 2], X[k, 3], 0, 0]) + np.array([0.5 * dt * dt * Uk[k, 0], 0.5 * dt * dt * Uk[k, 1], dt * Uk[k, 0], dt * Uk[k, 1]])
            return np.concatenate([X[1:], Uk], axis=1)

        ref = np.array([-0.4, 1.6, 0.0, 0.0, 0.0, 0.0])
        W = np.vstack([np.tile(_NL_Q, (N - 1, 1)), _NL_QT])
        cost0 = lambda U_flat: 0.5 * float(np.sum(W * (stages0(U_flat) - ref) ** 2))
        res = minimize(cost0, U, method="SLSQP", bounds=[(-4.0, 4.0)] * (2 * N),
                       constraints=[{"type": "eq", "fun": lambda Uf: g_fun(stages0(Uf)).ravel()}],
                       options={"ftol": 1e-13, "maxiter": 1000})
        assert res.success, res.message
        viol = float(np.max(np.abs(g_fun(stages0(U)))))
        c_gpu = cost0(U)
        rel = (c_gpu - res.fun) / res.fun
        # The cost is flat along some input directions here, so compare the state paths, not u
        moved = float(np.max(np.abs(stages0(res.x)[:, :2] - stages0(U)[:, :2])))
        print(f"[NLEq circle {label}]  max |g| = {viol:.1e} | cost gpu={c_gpu:.5f} vs SciPy polish={res.fun:.5f} (rel {rel:+.1e}) | SciPy moved the path by {moved:.1e}")
        assert viol < 2e-4, f"{label}: equality violated by {viol}"
        assert abs(rel) < 1e-4, f"{label}: not a local optimum (rel {rel})"
        assert moved < 2e-2, f"{label}: SciPy moved the path by {moved}"
    fd = float(np.max(np.abs(plans["analytic"] - plans["fin-diff"])))
    print(f"[NLEq circle]  analytic vs finite-difference Jacobian: max |traj diff| = {fd:.1e}")
    assert fd < 1e-3


def test_state_input_api_matches_stage_vector_api():
    """set_options(rho=...) + set_cost / Box bounds / set_reference(x_ref, u_ref) and the per-node
    setters with separate state and input arrays give results bit-identical to the stage-vector calls
    they pack into: for a preconditioned model (whose scaling uses SolverOptions.dt, in either call
    order) and for a rocket whose cone gets automatic slacks. Wrong sizes raise ValueError."""
    N, dt = 30, 0.02

    def run(s, x0, u0, step, steps=5):
        x, u, out = np.array(x0, float), np.array(u0, float), []
        for _ in range(steps):
            uo, st = s.solve(x, u)
            assert s.last_stats() == st
            u = uo.astype(np.float64)
            out.append(s.predicted_trajectory(include_slacks=True).copy())
            x = step(x, u)
        s.reset()
        return np.array(out)

    # 1. preconditioned pendulum
    pend = cuda_mpc.models.pendulum()
    step_p = lambda x, u: x + dt * np.array([x[1], -9.81 * np.sin(x[0]) + u[0]])
    old = cuda_mpc.compile_solver(pend, N=N)
    old.set_options(sqp_iterations=2, admm_iterations=100, dt=dt)
    old.set_cost_and_bounds(Q=[10.0, 1.0, 0.1], Q_terminal=[100.0, 10.0, 0.1], x_min=[-1e7, -1e7, -3.0],
                            x_max=[1e7, 1e7, 3.0], rho_x=300.0, rho_u=300.0, Wdu=[0.0], nominal_dt=dt)
    old.set_reference([np.pi, 0.0, 0.0])
    new = cuda_mpc.compile_solver(pend, N=N, constraints=[cuda_mpc.Box(u_min=[-3.0], u_max=[3.0])])
    new.set_cost(Q=[10.0, 1.0], R=[0.1], Q_terminal=[100.0, 10.0])   # before set_options: re-applied
    new.set_reference([np.pi, 0.0])
    new.set_options(sqp_iterations=2, admm_iterations=100, dt=dt, rho=300.0)
    a, b = run(old, [0.3, 0.0], [0.0], step_p), run(new, [0.3, 0.0], [0.0], step_p)
    assert np.array_equal(a, b), f"pendulum: state/input API differs ({np.abs(a - b).max():.3e})"

    # per-node forms
    qx = np.tile([10.0, 1.0], (N + 1, 1)); qx[N // 2:, 0] = 30.0
    rx = np.tile([np.pi, 0.0], (N + 1, 1)); rx[:, 1] = np.linspace(0.0, 0.2, N + 1)
    ulo = np.full((N + 1, 1), -3.0); ulo[N // 2:] = -2.0
    old.set_stage_cost(np.hstack([qx, np.full((N + 1, 1), 0.1)]))
    old.set_trajectory_reference(np.hstack([rx, np.zeros((N + 1, 1))]))
    old.set_stage_constraint_params([[cuda_mpc.Box(u_min=ulo[k], u_max=-ulo[k])] for k in range(N + 1)])
    new.set_stage_cost(qx)                                   # R from set_cost at every node
    new.set_reference_trajectory(rx)                         # u_ref = 0
    new.set_stage_constraint_params([[cuda_mpc.Box(u_min=ulo[k], u_max=-ulo[k])] for k in range(N + 1)])
    a, b = run(old, [0.3, 0.0], [0.0], step_p), run(new, [0.3, 0.0], [0.0], step_p)
    assert np.array_equal(a, b), f"pendulum: per-node state/input setters differ ({np.abs(a - b).max():.3e})"

    for bad in (lambda: new.set_cost(Q=[1.0, 1.0, 1.0]), lambda: new.set_constraint_params([cuda_mpc.Box(u_min=[1.0, 2.0])]),
                lambda: new.set_reference([1.0, 2.0, 3.0], [0.0]), lambda: new.set_stage_cost(qx, np.zeros((N, 1))),
                lambda: new.set_options(dt=dt, rho_u=[1.0, 2.0])):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("wrong size did not raise ValueError")

    # 2. rocket with an automatic-slack cone
    roc = cuda_mpc.models.rocket()
    cone = lambda: cuda_mpc.AffineSecondOrderCone(A=[[1, 0, 0, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0, 0, 0]],
                                                  c=[0, 0, 1.4, 0, 0, 0, 0, 0, 0], direct=False)
    box = cuda_mpc.Box(x_min=[-1e7, -1e7, 0, -1e7, -1e7, -1e7], u_min=[-1e7, -1e7, 3], u_max=[1e7, 1e7, 16])
    cons = lambda b=None: [b or cuda_mpc.Box(), cone(), cuda_mpc.L2Ball(indices=[6, 7, 8], radius=16.0)]
    step_r = lambda x, u: np.concatenate([x[:3] + 0.1 * x[3:], x[3:] + 0.1 * (u - [0, 0, 9.81])])
    old = cuda_mpc.compile_solver(roc, N=N, constraints=cons())
    old.set_options(sqp_iterations=2, admm_iterations=150, dt=0.1)
    old.set_cost_and_bounds(Q=[10] * 3 + [1] * 3 + [0.2] * 3, Q_terminal=[200] * 3 + [50] * 3 + [0.2] * 3,
                            x_min=[-1e7, -1e7, 0] + [-1e7] * 5 + [3], x_max=[1e7] * 8 + [16],
                            rho_x=40.0, rho_u=40.0, Wdu=[1.0] * 3, nominal_dt=0.1)
    old.set_constraint_params(cons())
    old.set_reference([0] * 8 + [9.81])
    new = cuda_mpc.compile_solver(roc, N=N, constraints=cons(box))
    new.set_options(sqp_iterations=2, admm_iterations=150, dt=0.1, rho=40.0)
    new.set_cost(Q=[10] * 3 + [1] * 3, R=[0.2] * 3, Q_terminal=[200] * 3 + [50] * 3, Wdu=[1.0] * 3)
    new.set_reference([0] * 6, u_ref=[0, 0, 9.81])
    assert new.n_slack == 3
    x0, u0 = [30, -20, 50, -4, 3, -8], [0, 0, 9.81]
    a, b = run(old, x0, u0, step_r), run(new, x0, u0, step_r)
    assert np.array_equal(a, b), f"rocket: state/input API differs ({np.abs(a - b).max():.3e})"
    print("[OK] state/input API == stage-vector API (bit-identical; pendulum dt order, per-node, automatic slacks)")


def test_stage_params_mask_packed_rows_and_given_plan():
    """
    set_stage_constraint_params' on/off mask and fast path, and set_initial_trajectory, on the 2D double
    integrator pulled toward p_x = 2.5 past the wall p_x <= 0.4:
      - constraint lists set the whole mask: a call with no None entry after one with a None entry at
        node N switches the wall back on there (and keeps at_nodes() restrictions);
      - packed rows from pack_constraint_params give the same solution as the lists;
      - a plan given with set_initial_trajectory is used as given at the next solve (no shift).
    """
    model = cuda_mpc.ModelSpec(
        name="PyTestStageParamsApi", nx=4, nu=2, is_lti=True,
        dynamics_body="dx[0] = x[2]; dx[1] = x[3]; dx[2] = u[0]; dx[3] = u[1];",
        jacobian_body="Jx[0 * NX + 2] = 1.0f; Jx[1 * NX + 3] = 1.0f; Ju[2 * NU_CTRL + 0] = 1.0f; Ju[3 * NU_CTRL + 1] = 1.0f;",
    )
    N, dt = 10, 0.1
    x0, u0 = np.array([0.3, 0.0, 1.0, 0.0]), np.zeros(2)
    wall = lambda: cuda_mpc.LinearInequality(A=[[1.0, 0, 0, 0, 0, 0]], b=[0.4])
    specs = lambda: [cuda_mpc.Box(u_min=[-3.0, -3.0], u_max=[3.0, 3.0]), wall()]

    def make(constraints, **opts):
        s = cuda_mpc.compile_solver(model, N=N, constraints=constraints)
        s.set_options(**{"sqp_iterations": 1, "admm_iterations": 4000, "dt": dt, "exit_tol": 1e-8, "rel_tol": 0.0, **opts})
        s.set_cost_and_bounds(Q=[10, 10, 1, 1, 0.1, 0.1], Q_terminal=[50, 50, 5, 5, 0.1, 0.1],
                              x_min=[-1e7] * 6, x_max=[1e7] * 6, rho_x=[40.0, 12.0, 30.0, 10.0], rho_u=[30.0, 10.0],
                              Wdu=[0.0, 0.0], nominal_dt=dt)
        s.set_reference([2.5, 1.5, 0.0, 0.0])
        return s

    def plan(s):
        s.reset()
        s.solve(x0, u0)
        return s.predicted_trajectory()

    lists = make(specs())
    lists.set_stage_constraint_params([specs() for _ in range(N + 1)])
    tr_on = plan(lists)
    assert tr_on[1:, 0].max() < 0.4 + 1e-3, "the wall is not enforced"

    # a None entry switches the wall off at node N, the next call without one switches it back on
    toggled = make(specs())
    toggled.set_stage_constraint_params([specs()] * N + [[specs()[0], None]])
    px_off = float(plan(toggled)[N, 0])
    assert px_off > 0.4 + 1e-2, f"test is vacuous: p_x(N) = {px_off:.3f} with the wall off at node N"
    toggled.set_stage_constraint_params([specs()] * (N + 1))
    toggled_err = float(np.abs(plan(toggled) - tr_on).max())
    assert toggled_err < 1e-4, f"the wall stayed off at node N after a call with every entry on: err {toggled_err:.1e}"

    # lists without None keep at_nodes() restrictions
    late = lambda: [specs()[0], wall().at_nodes(range(1, 4))]
    at = make(late())
    tr_at = plan(at)
    at.set_stage_constraint_params([late() for _ in range(N + 1)])
    at_err = float(np.abs(plan(at) - tr_at).max())
    assert at_err == 0.0 and tr_at[N, 0] > 0.4 + 1e-2, f"set_stage_constraint_params dropped at_nodes(): err {at_err:.1e}"

    # packed rows: the same solution as the lists, bit for bit
    packed = make(specs())
    row = packed.pack_constraint_params(specs())
    packed.set_stage_constraint_params(np.tile(row, (N + 1, 1)))
    packed_err = float(np.abs(plan(packed) - tr_on).max())
    assert packed_err == 0.0, f"packed rows differ from the constraint lists: err {packed_err:.1e}"
    try:
        packed.set_stage_constraint_params(np.tile(row[:-1], (N + 1, 1)))
    except ValueError:
        pass
    else:
        raise AssertionError("set_stage_constraint_params accepted packed rows of the wrong width")

    # a given plan is used as given: with no SQP iteration the prediction is the plan (node 0 = x0, u_prev)
    given = make(specs(), sqp_iterations=0, warm_start="off")
    P = np.column_stack([np.linspace(0.3, 0.4, N + 1), np.linspace(0.0, 1.5, N + 1), np.full(N + 1, 0.5),
                         np.zeros(N + 1), np.linspace(-1.0, 1.0, N + 1), np.full(N + 1, 0.25)]).astype(np.float32)
    given.set_initial_trajectory(P)
    given.solve(x0, u0)
    pred = given.predicted_trajectory()
    plan_err = float(np.abs(pred[1:] - P[1:]).max())
    node0_err = float(np.abs(pred[0] - np.concatenate([x0, u0])).max())
    assert plan_err < 1e-5 and node0_err < 1e-6, f"given plan shifted: err {plan_err:.1e}, node 0 err {node0_err:.1e}"
    print(f"[stage params API]  wall off at N: p_x(N)={px_off:.3f} | back on err={toggled_err:.1e} | "
          f"at_nodes kept err={at_err:.1e} | packed rows err={packed_err:.1e} | given plan err={plan_err:.1e}")


def test_static_constraint_data_follows_changes():
    """
    Trajectory-independent constraint data (LinearInequality, AffineEquality) is computed once and
    cached, not per SQP iteration. Changing constraint parameters, rho, or per-node parameters after a
    solve must give exactly the plan of a fresh solver built with the new values (no stale data).
    """
    model = cuda_mpc.ModelSpec(
        name="PyTestStaticConsData", nx=4, nu=2, is_lti=True,
        dynamics_body="dx[0] = x[2]; dx[1] = x[3]; dx[2] = u[0]; dx[3] = u[1];",
        jacobian_body="Jx[0 * NX + 2] = 1.0f; Jx[1 * NX + 3] = 1.0f; Ju[2 * NU_CTRL + 0] = 1.0f; Ju[3 * NU_CTRL + 1] = 1.0f;",
    )
    N, dt = 10, 0.1
    x0, u0 = np.array([0.3, 0.0, 1.0, 0.0]), np.zeros(2)

    def specs(b=0.4):
        return [cuda_mpc.Box(u_min=[-3.0, -3.0], u_max=[3.0, 3.0]),
                cuda_mpc.LinearInequality(A=[[1.0, 0, 0, 0, 0, 0]], b=[b]),
                cuda_mpc.AffineEquality(C=[[0, 1.0, 0, 0, 0, 0]], d=[0.0]).at_nodes([N])]

    def cost(s, rho_x):
        s.set_cost_and_bounds(Q=[10, 10, 1, 1, 0.1, 0.1], Q_terminal=[50, 50, 5, 5, 0.1, 0.1],
                              x_min=[-1e7] * 6, x_max=[1e7] * 6, rho_x=list(rho_x), rho_u=[30.0, 10.0],
                              Wdu=[0.0, 0.0], nominal_dt=dt)

    def make(rho_x=(40.0, 12.0, 30.0, 10.0), b=0.4):
        s = cuda_mpc.compile_solver(model, N=N, constraints=specs(b))
        s.set_options(sqp_iterations=2, admm_iterations=3000, dt=dt, exit_tol=1e-8, rel_tol=0.0)
        cost(s, rho_x)
        s.set_constraint_params(specs(b))
        s.set_reference([2.5, 1.5, 0.0, 0.0])
        return s

    def plan(s):
        s.reset()
        s.solve(x0, u0)
        return s.predicted_trajectory()

    errs = {}
    s = make(); plan(s)
    s.set_constraint_params(specs(b=0.25))
    errs["params"] = float(np.abs(plan(s) - plan(make(b=0.25))).max())
    s = make(); plan(s)
    cost(s, (80.0, 24.0, 60.0, 20.0))
    errs["rho"] = float(np.abs(plan(s) - plan(make(rho_x=(80.0, 24.0, 60.0, 20.0)))).max())
    s = make(); plan(s)
    per = [specs(b=0.4 - 0.02 * k) for k in range(N + 1)]
    s.set_stage_constraint_params(per)
    fresh = make(); fresh.set_stage_constraint_params(per)
    errs["per-node params"] = float(np.abs(plan(s) - plan(fresh)).max())
    s.clear_stage_constraint_params()
    errs["cleared per-node params"] = float(np.abs(plan(s) - plan(make())).max())
    print("[static constraint data]  " + " | ".join(f"{k} err={v:.1e}" for k, v in errs.items()))
    assert all(v == 0.0 for v in errs.values()), f"stale constraint data after a change: {errs}"



def test_obca3d_quadcopter():
    """
    OBCA3D with the pose given as states: a quadcopter (13 states) flies past two rotated boxes to a goal behind them.
    The true distance between its box and the obstacles (accelerated projected gradient) must stay above zero in closed loop,
    and the straight line to the goal must be blocked.
    """
    def rot(q):
        w, a, b, c = q / np.linalg.norm(q)
        return np.array([[1 - 2 * (b * b + c * c), 2 * (a * b - w * c), 2 * (a * c + w * b)],
                         [2 * (a * b + w * c), 1 - 2 * (a * a + c * c), 2 * (b * c - w * a)],
                         [2 * (a * c - w * b), 2 * (b * c + w * a), 1 - 2 * (a * a + b * b)]])

    def dist(pa, Ra, ha, pb, Rb, hb):
        y, z, t, h = np.zeros(6), np.zeros(6), 1.0, np.r_[ha, hb]
        for _ in range(300):
            d = pa + Ra @ y[:3] - pb - Rb @ y[3:]
            new, t1 = np.clip(y - 0.5 * np.r_[Ra.T @ d, -Rb.T @ d], -h, h), (1 + np.sqrt(1 + 4 * t * t)) / 2
            y, z, t = new + (t - 1) / t1 * (new - z), new, t1
        return float(np.linalg.norm(pa + Ra @ z[:3] - pb - Rb @ z[3:]))

    def f(x, u):
        w, a, b, c = x[3:7]
        p, q, r = x[10:13]
        return np.r_[x[7:10], 0.5 * np.array([-a * p - b * q - c * r, w * p + b * r - c * q, w * q - a * r + c * p, w * r + a * q - b * p]),
                     rot(x[3:7])[:, 2] * u[0] - [0, 0, 9.81], u[1:4]]

    dynamics = """
        const float qw = x[3], qx = x[4], qy = x[5], qz = x[6], wx = x[10], wy = x[11], wz = x[12];
        for (int i = 0; i < 3; ++i) { dx[i] = x[7 + i]; dx[10 + i] = u[1 + i]; }
        dx[3] = 0.5f*(-qx*wx - qy*wy - qz*wz);  dx[4] = 0.5f*(qw*wx + qy*wz - qz*wy);
        dx[5] = 0.5f*(qw*wy - qx*wz + qz*wx);   dx[6] = 0.5f*(qw*wz + qx*wy - qy*wx);
        dx[7] = 2.f*(qx*qz + qw*qy)*u[0];       dx[8] = 2.f*(qy*qz - qw*qx)*u[0];
        dx[9] = (1.f - 2.f*(qx*qx + qy*qy))*u[0] - 9.81f;
    """
    c, s = np.cos(0.6), np.sin(0.6)
    centers, halves = np.array([[2.0, 0.2, 1.0], [3.6, -0.3, 1.4]]), np.array([[0.2, 0.9, 0.5], [0.25, 0.25, 1.2]])
    rots = [np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]), np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])]
    body, goal, dt = np.array([0.3, 0.3, 0.08]), np.array([5.0, 0.0, 1.0]), 0.05
    big = 1e7
    solver = cuda_mpc.compile_solver(
        cuda_mpc.ModelSpec(name="Quad3DOBCA", nx=13, nu=4, dynamics_body=dynamics, exact_rk4_jacobian=True), N=60, verbose=False,
        constraints=[cuda_mpc.Box(x_min=[-big] * 7 + [-1.5] * 3 + [-6] * 3, x_max=[big] * 7 + [1.5] * 3 + [6] * 3,
                                  u_min=[2, -20, -20, -8], u_max=[20, 20, 20, 8]),
                     cuda_mpc.OBCA3D(n_obs=2, pose=list(range(7)), obs_min=(centers - halves).ravel(), obs_max=(centers + halves).ravel(),
                                     obs_rot=rots, ego_g=np.repeat(body, 2), d_min=0.05)])
    solver.set_options(sqp_iterations=5, admm_iterations=400, dt=dt, exit_tol=1e-3, rel_tol=1e-3, sqp_tol=1e-3, rho=60.0,
                       initial_guess="hold_state")
    solver.set_cost(Q=[4, 4, 4, 0, 2, 2, 2, 1, 1, 1, 0.3, 0.3, 0.3], R=[0.1, 0.02, 0.02, 0.05],
                    Q_terminal=[20, 20, 20, 0, 5, 5, 5, 4, 4, 4, 1, 1, 1])
    solver.set_reference([*goal, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    x, u = np.zeros(13), np.array([9.81, 0, 0, 0])
    x[2] = x[3] = 1.0
    line = min(dist(x[:3] + a * (goal - x[:3]), np.eye(3), body, centers[0], rots[0], halves[0]) for a in np.linspace(0, 1, 26))
    clearance = np.inf
    for _ in range(120):
        u = np.asarray(solver.solve(x, u)[0], float)
        for _ in range(5):
            h = dt / 5
            k1 = f(x, u); k2 = f(x + h / 2 * k1, u); k3 = f(x + h / 2 * k2, u); k4 = f(x + h * k3, u)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            x[3:7] /= np.linalg.norm(x[3:7])
        clearance = min(clearance, min(dist(x[:3], rot(x[3:7]), body, *o) for o in zip(centers, rots, halves)))
    err = float(np.linalg.norm(x[:3] - goal))
    print(f"[OBCA3D quadcopter]  goal error={err:.3f} m | min true clearance={clearance:.3f} m (d_min 0.05) | straight line={line:.3f} m")
    assert line < 1e-3, "the straight line should be blocked"
    assert clearance > 0.04, f"clearance {clearance:.3f} m"
    assert err < 0.05, f"goal error {err:.3f} m"


if __name__ == "__main__":
    test_all_5_primitives_vs_scipy_optimum()
    test_all_5_primitives_preconditioned_vs_scipy_optimum()
    test_per_node_bounds_vs_scipy_optimum()
    test_per_node_cost_vs_scipy_optimum()
    test_per_node_constraint_params_vs_scipy_optimum()
    test_per_node_obca_moving_obstacle()
    test_stage_constraint_mask_vs_scipy_optimum()
    test_stage_constraint_mask_obca_pairs()
    test_stage_params_mask_packed_rows_and_given_plan()
    test_static_constraint_data_follows_changes()
    test_nonlinear_inequality_affine_matches_linear_inequality()
    test_nonlinear_inequality_keepout_vs_scipy()
    test_nonlinear_inequality_concave_iterates_feasible()
    test_nonlinear_inequality_per_node_and_mask()
    test_nonlinear_inequality_nonlinear_dynamics()
    test_nonlinear_equality_affine_matches_affine_equality()
    test_nonlinear_equality_circle_vs_scipy()
    test_obca_rotated_obstacle()
    test_anisotropic_3d_soc()
    test_affine_soc_vs_scipy_optimum()
    test_auto_slacks_match_manual_slacks()
    test_affine_soc_compiled_as_soc()
    test_auto_obca_duals_match_model_duals()
    test_auto_slacks_lti_carry()
    test_state_input_api_matches_stage_vector_api()
    test_custom_nonlinear_dynamics_auto_jacobian()
    test_5_obstacle_obca_exact_splitting()
    test_obca3d_quadcopter()
    print("\nALL EXACT PROJECTION, CUSTOM DYNAMICS & PYTHON BINDING CHECKS PASSED!")
