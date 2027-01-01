#!/usr/bin/env python3
# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/Robora-Lab/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
# B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
# arXiv:2608.03051, 2026.
"""Python API regression tests for extra optimization variables (n_global and n_aux)."""

import os
import re
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "python"))

import cuda_mpc
from cuda_mpc.compiler import _find_nvcc


def test_free_final_time_python():
    """Minimum-time double integrator (n_global=1) via single-block and multi-block ADMM."""
    model = cuda_mpc.ModelSpec(
        name="PyMinTimeCart",
        nx=2,
        nu=1,
        n_global=1,
        exact_rk4_jacobian=True,
        dynamics_body="""
            const float T = glob[0];
            dx[0] = T * x[1];
            dx[1] = T * u[0];
        """,
        jacobian_body="""
            const float T = glob[0];
            Jx[0 * NX + 1] = T;
            Ju[0 * NU_JAC + 1] = x[1];
            Ju[1 * NU_JAC + 0] = T;
            Ju[1 * NU_JAC + 1] = u[0];
        """,
    )
    assert model.eff_nu_ctrl == 1
    assert model.eff_nu == 2
    assert model.global_idx(0) == 3

    for N in (20, 180):
        C = np.zeros((2, model.nx_bar), dtype=np.float32)
        C[0, 0] = 1.0
        C[1, 1] = 1.0
        d = np.array([1.0, 0.0], dtype=np.float32)

        box = cuda_mpc.Box(u_min=[-1.0], u_max=[1.0], global_min=[0.4], global_max=[10.0])
        term_eq = cuda_mpc.AffineEquality(C=C, d=d).at_nodes([N])
        time_cost = cuda_mpc.ScalarNonlinearCost(
            eval_body="cost = p[0] * glob[0];",
            grad_body="g[GLOBAL_OFFSET] = p[0];",
            reg=0.05 / N,
            params=[1.0 / N],
        )

        scale_N = 20.0 / float(N)
        solver = cuda_mpc.compile_solver(model, N=N, constraints=[box, term_eq], costs=[time_cost])
        solver.set_options(
            dt=1.0 / N,
            sqp_iterations=18,
            admm_iterations=1000 if N > 50 else 400,
            rho=25.0 * (scale_N ** 0.5),
            rho_global=[40.0 * scale_N],
            exit_tol=1e-6,
            rel_tol=1e-6,
        )
        solver.set_cost(Q=[0.0, 0.0], R=[0.02 / N], Q_global=[0.0])
        solver.set_reference([1.0, 0.0])

        init = np.zeros((N + 1, model.nx_bar), dtype=np.float32)
        s = np.linspace(0.0, 1.0, N + 1, dtype=np.float32)
        init[:, 0] = s
        init[:, 1] = 1.0 / 3.0
        init[:, 3] = 3.0
        solver.set_initial_trajectory(init)

        u, st = solver.solve([0.0, 0.0], u_prev=[0.0])
        g = solver.predicted_global()
        plan = solver.predicted_trajectory()

        if N >= 100:
            assert st["admm_blocks"] > 1, f"expected multi-block for N={N}, got {st['admm_blocks']}"

        cons_err = float(np.max(np.abs(plan[1:, 3] - plan[1, 3])))
        assert st["status"] != "non_finite"
        assert u.shape == (1,)
        assert g.shape == (1,)
        assert abs(float(g[0]) - float(plan[1, 3])) < 1e-5
        assert cons_err < 1e-3, f"N={N} consensus err {cons_err}"
        assert abs(float(g[0]) - 2.0) < 0.08, f"N={N} optimal T={g[0]} far from 2.0"
        assert abs(float(plan[N, 0]) - 1.0) < 2e-2 and abs(float(plan[N, 1])) < 2e-2
        print(f"  [Py Test 1 N={N:3d} blocks={st['admm_blocks']}] T={g[0]:.4f}, cons_err={cons_err:.2e}, {st['solve_ms']:.3f} ms")


def test_soft_slacks_and_nonlinear_coupling():
    """Combined n_global=1 + n_aux=1 used in Box, LinearInequality, NonlinearInequality, and NonlinearCost."""
    model = cuda_mpc.ModelSpec(
        name="PyCoupledExtra",
        nx=2,
        nu=1,
        n_global=1,
        n_aux=1,
        exact_rk4_jacobian=True,
        dynamics_body="""
            dx[0] = x[1] + 0.5f * glob[0];
            dx[1] = u[0];
        """,
    )
    assert model.global_idx(0) == 3
    assert model.aux_idx(0) == 4

    N = 25
    # Nonlinear inequality using both glob and aux: x[0] - aux[0] <= 0.35 (softened with slack aux[0] >= 0)
    soft_ineq = cuda_mpc.NonlinearInequality(
        rows=1,
        g_body="g[0] = x[0] - aux[0] - p[0];",
        params=[0.35],
    )
    # Nonlinear cost coupling x[0], glob[0], aux[0]
    nl_cost = cuda_mpc.NonlinearCost(
        rows=1,
        r_body="r[0] = glob[0] - p[0];",
        weights=[4.0 / N],
        params=[0.6],
    )
    box = cuda_mpc.Box(
        u_min=[-2.0], u_max=[2.0],
        global_min=[-1.0], global_max=[2.0],
        aux_min=[0.0], aux_max=[10.0],
    )

    solver = cuda_mpc.compile_solver(model, N=N, constraints=[box, soft_ineq], costs=[nl_cost])
    solver.set_options(
        dt=0.05, sqp_iterations=5, admm_iterations=400,
        rho=20.0, rho_global=[30.0], rho_aux=[40.0],
        exit_tol=1e-6, rel_tol=1e-6,
    )
    solver.set_cost(Q=[2.0, 0.5], R=[0.1], Q_terminal=[5.0, 1.0], Q_global=[1.0], Q_aux=[200.0])
    solver.set_reference([0.0, 0.0], u_ref=[0.0], global_ref=[0.6], aux_ref=[0.0])

    u, st = solver.solve([0.7, 0.0], u_prev=[0.0])
    g = solver.predicted_global()
    aux = solver.predicted_aux()
    plan = solver.predicted_trajectory()

    assert st["status"] != "non_finite"
    assert aux.shape == (N, 1)
    assert float(aux[0, 0]) > 0.2, f"expected active initial slack, got {aux[0, 0]}"
    assert float(aux[-1, 0]) < 0.03, f"expected terminal slack ~0, got {aux[-1, 0]}"
    assert float(np.max(plan[1:, 0] - aux[:, 0] - 0.35)) < 1e-2
    assert float(np.max(np.abs(plan[1:, 3] - g[0]))) < 1e-3
    print(f"  [Py Test 2 Coupled] glob={g[0]:.4f}, aux[0]={aux[0,0]:.4f}, aux[-1]={aux[-1,0]:.4f}, {st['solve_ms']:.3f} ms")


def test_obca_multibranch_and_errors():
    """Auto-lifted OBCA + Multi-Branch with n_global and n_aux, plus argument validation."""
    model = cuda_mpc.ModelSpec(
        name="PyBicExtra",
        nx=4,
        nu=2,
        n_global=1,
        n_aux=1,
        params_struct="float L = 2.5f;",
        dynamics_body="""
            const float ts = glob[0];
            dx[0] = ts * x[3] * cosf(x[2]);
            dx[1] = ts * x[3] * sinf(x[2]);
            dx[2] = ts * (x[3] * tanf(u[1])) / p.L;
            dx[3] = ts * u[0];
        """,
    )
    N, K = 20, 2
    box = cuda_mpc.Box(
        x_min=[-2.0, -5.0, -3.14, -1.0], x_max=[10.0, 5.0, 3.14, 5.0],
        u_min=[-2.0, -0.5], u_max=[2.0, 0.5],
        global_min=[0.5], global_max=[2.0],
        aux_min=[0.0], aux_max=[5.0],
    )
    obca = cuda_mpc.OBCA(
        n_obs=1, pose=[0, 1, 2],
        obs_min=[3.5, -0.8], obs_max=[5.0, 0.8],
        ego_g=[1.5, 0.5, 0.6, 0.6], d_min=0.2,
    )
    A = np.zeros((1, model.nx_bar), dtype=np.float32)
    A[0, 3] = 1.0
    A[0, model.aux_idx(0)] = -1.0
    soft_v = cuda_mpc.LinearInequality(A=A, b=np.array([2.5], dtype=np.float32))

    solver = cuda_mpc.compile_solver(model, N=N, constraints=[box, obca, soft_v], num_branches=K)
    assert solver.n_slack == 8
    solver.set_options(dt=0.1, sqp_iterations=3, admm_iterations=200, rho=15.0, rho_global=[25.0], rho_aux=[20.0])
    solver.set_cost(Q=[1.0, 1.0, 0.2, 0.2], R=[0.2, 0.5], Q_global=[5.0], Q_aux=[100.0])
    solver.set_reference([8.0, 0.0, 0.0, 0.0], global_ref=[1.0])
    solver.set_branch_reference(0, [8.0, 2.0, 0.0, 0.0], global_ref=[1.0])
    solver.set_branch_reference(1, [8.0, -2.0, 0.0, 0.0], global_ref=[1.3])

    u, st = solver.solve([0.0, 0.0, 0.0, 1.5], u_prev=[0.0, 0.0])
    assert st["status"] != "non_finite"
    assert u.shape == (2,)
    g_best = solver.predicted_global()
    g_b = solver.branch_global(st["best_branch"])
    assert np.allclose(g_best, g_b, atol=1e-5)
    assert 0.49 <= float(g_best[0]) <= 2.01
    print(f"  [Py Test 3 OBCA+MultiBranch] best={st['best_branch']}, glob={g_best[0]:.4f}, {st['solve_ms']:.3f} ms")

    # Error checks
    for bad_fn in (
        lambda: model.global_idx(1),
        lambda: model.aux_idx(1),
        lambda: solver.set_cost(Q=[1, 1, 1, 1], Q_global=[1.0, 2.0]),
        lambda: solver.set_cost(Q=[1, 1, 1, 1], Q_aux=[1.0, 2.0]),
        lambda: solver.set_options(rho_global=[1.0, 2.0]),
        lambda: solver.set_options(rho_aux=[1.0, 2.0]),
    ):
        raised = False
        try:
            bad_fn()
        except (ValueError, IndexError):
            raised = True
        assert raised, "Expected validation error was not raised"


def test_global_bounds_per_node():
    """The bounds of a global variable hold when they are set per node: the tightest node counts."""
    model = cuda_mpc.ModelSpec(name="PyGlobalBounds", nx=1, nu=1, n_global=1, dynamics_body="dx[0] = u[0];")
    for N in (20, 180):
        solver = cuda_mpc.compile_solver(model, N=N, constraints=[cuda_mpc.Box(global_min=[0.0], global_max=[5.0])])
        solver.set_options(dt=0.05, sqp_iterations=2, admm_iterations=3000, rho=1.0, exit_tol=1e-6)
        solver.set_cost(Q=[1.0], R=[1.0], Q_global=[float(N)])
        solver.set_reference([0.0], global_ref=[10.0])
        per_node = [[cuda_mpc.Box(global_min=[0.0], global_max=[8.0 if k < N // 2 else 5.0])] for k in range(N + 1)]
        for boxes in (None, per_node):
            if boxes is not None:
                solver.set_stage_constraint_params(boxes)
            solver.solve([1.0], u_prev=[0.0])
            g = float(solver.predicted_global()[0])
            assert abs(g - 5.0) < 0.02, f"N={N}: global variable {g}, upper bound 5"
    print("  [Py Test 4 bounds per node] ok")


def test_docs_snippets():
    """The programs of docs/extra_vars.md give the answers stated there."""
    with open(os.path.join(ROOT, "docs", "extra_vars.md")) as f:
        text = f.read()
    soft, shortest, distance = (c for c in re.findall(r"```python\n(.*?)```", text, re.S) if "solver.solve" in c)
    out = {}
    exec(soft, out)
    assert abs(out["s"][0] - 0.3) < 0.02 and abs(out["s"][-1]) < 0.01, f"docs: s = {out['s']}"
    exec(shortest, out)
    assert abs(float(out["T"]) - 2.0) < 0.02, f"docs: T = {out['T']}"
    exec(distance, out)
    assert abs(float(out["d"]) - 0.7) < 0.02, f"docs: d = {out['d']}"

    programs = re.findall(r"```cpp\n(.*?)```", text, re.S)
    with tempfile.TemporaryDirectory() as tmp:
        builds = []
        for i, code in enumerate(programs):
            with open(os.path.join(tmp, f"{i}.cu"), "w") as f:
                f.write(code)
            builds.append(subprocess.Popen(
                [_find_nvcc(), "-std=c++17", "-O3", "--expt-relaxed-constexpr", "--use_fast_math", "--ftz=true",
                 "-I", os.path.join(ROOT, "include"), f"{i}.cu", "-o", f"{i}.out"], cwd=tmp))
        assert all([b.wait() == 0 for b in builds]), "docs: a C++ program does not compile"
        cpp_soft, cpp_time = (subprocess.run([os.path.join(tmp, f"{i}.out")], stdout=subprocess.PIPE, universal_newlines=True,
                                             check=True).stdout for i in range(len(programs)))
    excess = [float(line.split()[-1]) for line in cpp_soft.splitlines()]
    assert abs(excess[0] - 0.3) < 0.02 and abs(excess[-1]) < 0.01, f"docs, C++: s = {excess}"
    assert abs(float(cpp_time.split()[-1]) - 2.0) < 0.02, f"docs, C++: {cpp_time}"
    print(f"  [Py Test 5 docs] s={out['s'][0]:.3f} .. {out['s'][-1]:.3f}, T={out['T']:.4f}, d={out['d']:.3f}; "
          f"C++: s={excess[0]:.3f} .. {excess[-1]:.3f}, {cpp_time.strip()}")


if __name__ == "__main__":
    print("Running Python extra optimization variable tests...")
    test_free_final_time_python()
    test_soft_slacks_and_nonlinear_coupling()
    test_obca_multibranch_and_errors()
    test_global_bounds_per_node()
    test_docs_snippets()
    print("ALL PYTHON EXTRA OPTIMIZATION VARIABLE TESTS PASSED!")

