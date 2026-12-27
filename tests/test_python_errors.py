#!/usr/bin/env python3
# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/BabakAkbari/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License with Citation Requirement (see LICENSE). Any public work that uses
# this code must cite: B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive
# Control," arXiv:2608.03051, 2026.

"""
Python binding error propagation: C++ exceptions raised inside the CUDA solver (invalid
horizon, horizon that does not fit in one cooperative launch) surface as Python
RuntimeError with the library's message instead of terminating the interpreter, and the
interpreter keeps working afterwards. Constraint parameters of another layout than the compiled
list (other constraints, order or compile-time arguments) raise ValueError instead of being
misread, and the compiled wrapper rejects a parameter array of the wrong length.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
import cuda_mpc


def _model():
    return cuda_mpc.ModelSpec(
        name="PyErrIntegrator",
        nx=2,
        nu=1,
        dynamics_body="""
        dx[0] = x[1];
        dx[1] = u[0];
        """,
        jacobian_body="""
        Jx[0 * NX + 1] = 1.0f;
        Ju[1 * NU_CTRL + 0] = 1.0f;
        """,
    )


def _configure(s):
    s.set_options(sqp_iterations=1, admm_iterations=200, dt=0.05)
    s.set_cost_and_bounds([10.0, 1.0, 0.1], [10.0, 1.0, 0.1], [-1e7, -1e7, -2.0], [1e7, 1e7, 2.0], 50.0, 50.0)
    s.set_reference([0.0, 0.0])


def _expect_runtime_error(name, fn, must_contain):
    try:
        fn()
    except RuntimeError as e:
        ok = must_contain in str(e)
        print(f"[{'ok' if ok else 'FAIL'}] {name:<28} RuntimeError: {e}")
        return ok
    print(f"[FAIL] {name:<28} did not raise")
    return False


def main():
    ok = True
    ok &= _expect_runtime_error("horizon N = 0", lambda: cuda_mpc.compile_solver(_model(), N=0), "horizon N must be >= 1")

    def oversized():
        s = cuda_mpc.compile_solver(_model(), N=4_000_000)
        _configure(s)
        s.solve([1.0, 0.0], [0.0])

    ok &= _expect_runtime_error("oversized horizon", oversized, "does not fit")

    def expect_value_error(name, fn):
        try:
            fn()
        except ValueError as e:
            print(f"[ok] {name:<28} ValueError: {e}")
            return True
        print(f"[FAIL] {name:<28} did not raise")
        return False

    ok &= expect_value_error("NonlinearInequality rows=0",
                             lambda: cuda_mpc.NonlinearInequality(rows=0, g_body="g[0] = x[0];"))
    ok &= expect_value_error("NonlinearInequality n_params",
                             lambda: cuda_mpc.NonlinearInequality(rows=1, g_body="g[0] = x[0];", params=[1, 2], n_params=1))
    ok &= _expect_runtime_error(
        "bad NonlinearInequality g", lambda: cuda_mpc.compile_solver(
            _model(), N=10, constraints=[cuda_mpc.Box(), cuda_mpc.NonlinearInequality(rows=1, g_body="g[0] = undefined_name;")]),
        "nvcc compilation failed")

    # constraint parameters must have the compiled list's layout; only their values can change
    box = lambda: cuda_mpc.Box(u_min=[-2.0], u_max=[2.0])
    ball = lambda idx=(0, 1), r=1.5: cuda_mpc.L2Ball(indices=list(idx), radius=r)
    lin = lambda rows: cuda_mpc.LinearInequality(A=np.ones((rows, 3)), b=np.ones(rows))
    c = cuda_mpc.compile_solver(_model(), N=20, constraints=[box(), ball(), lin(2)])
    _configure(c)
    x0 = [1.0, 0.0]
    c.set_constraint_params([box(), ball(), lin(2)])
    u_ref, _ = c.solve(x0, [0.0]); c.reset()
    for name, lst in [("params: constraint dropped", [ball(), lin(2)]),
                      ("params: order swapped", [ball(), box(), lin(2)]),
                      ("params: constraint added", [box(), ball(), lin(2), ball()]),
                      ("params: other ball indices", [box(), ball(idx=(0,)), lin(2)]),
                      ("params: other row count", [box(), ball(), lin(3)])]:
        ok &= expect_value_error(name, lambda lst=lst: c.set_constraint_params(lst))
        ok &= expect_value_error("per-node " + name[8:], lambda lst=lst: c.set_stage_constraint_params([lst] * 21))
    c.set_constraint_params([box(), ball(r=1.5), lin(2)])  # same layout, a rejected call changed nothing
    u_same, _ = c.solve(x0, [0.0]); c.reset()
    same = bool(np.array_equal(u_ref, u_same))
    print(f"[{'ok' if same else 'FAIL'}] {'params: same layout':<28} accepted, result unchanged")
    ok &= same
    import ctypes
    short = np.zeros(3, np.float32)
    ok &= _expect_runtime_error("wrapper: short array", lambda: c._check(c._lib.cmpc_set_constraint_params(
        c._handle, short.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 3)), "the compiled constraint list has")

    s = cuda_mpc.compile_solver(_model(), N=20)
    _configure(s)
    u, _ = s.solve([1.0, 0.0], [0.0])
    usable = bool(np.isfinite(u[0]) and u[0] < 0.0)
    print(f"[{'ok' if usable else 'FAIL'}] {'solver usable afterwards':<28} u0 = {u[0]:.4f}")
    ok &= usable

    print("PYTHON_ERROR_TEST PASS" if ok else "PYTHON_ERROR_TEST FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
