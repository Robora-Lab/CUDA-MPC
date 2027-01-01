#!/usr/bin/env python3
# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/Robora-Lab/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
# B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
# arXiv:2608.03051, 2026.

"""
Longest horizon that fits on the GPU: all blocks of the ADMM kernel must fit at once, so a kernel
that needs more registers or shared memory lowers the limit. For the solvers of the
examples, checks that the limits in LIMITS still hold.

The limits are per SM and depend on the GPU generation (compute capability); on others than ARCH
the test is skipped. After an intended change, print the new ones with: --measure
"""
import contextlib
import ctypes
import io
import os
import runpy
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path[:0] = [os.path.join(ROOT, "python"), os.path.join(ROOT, "python", "examples")]
import cuda_mpc

ARCH = (8, 6)
# example: (branches, time steps per SM that fit, time steps per SM that fit in the fast shared memory)
LIMITS = {
    "drift_parking": (1, 32, 26),
    "franka_peg_in_hole": (1, 12, 7),
    "franka_pick_and_insert": (1, 6, 3),
    "franka_taskspace_fk": (1, 22, 14),
    "mpcc_racing": (1, 102, 79),
    "orbital_docking": (1, 113, 81),
    "parallel_parking": (1, 34, 28),
    "pendulum": (1, 384, 384),
    "quad_flip_circle": (1, 60, 50),
    "quad_moving_intercept": (1, 73, 32),
    "quad_safety_bubble": (1, 135, 70),
    "reverse_parking_rotated": (1, 46, 43),
    "rocket_landing": (1, 113, 92),
    "u_parking_homotopy": (4, 8, 6),
    "unitree_g1_box_push": (1, 5, 2),
    "unitree_g1_flip": (1, 21, 10),
    "unitree_g1_walk": (1, 8, 3),
}


def gpu():
    """Compute capability and number of SMs of the first GPU."""
    cuda, value = ctypes.CDLL("libcuda.so.1"), ctypes.c_int()

    def attribute(which):
        if cuda.cuDeviceGetAttribute(ctypes.byref(value), which, 0) != 0:
            raise RuntimeError("cuDeviceGetAttribute failed")
        return value.value

    if cuda.cuInit(0) != 0:
        raise RuntimeError("cuInit failed: no usable GPU")
    return (attribute(75), attribute(76)), attribute(16)


class _Problem(Exception):
    """Raised in place of compiling, with the arguments of compile_solver."""


def problem_of(example):
    """Model, constraints and nonlinear costs of an example."""
    if example == "pendulum":  # a C++ example; the smallest model, and the first to notice a few more registers
        return cuda_mpc.models.pendulum(), [cuda_mpc.Box(u_min=[-30.0], u_max=[30.0])], None

    def stop(model, N, constraints=None, **options):
        raise _Problem(model, constraints, options.get("costs"))

    compile_solver, argv = cuda_mpc.compile_solver, sys.argv
    cuda_mpc.compile_solver, sys.argv = stop, [example]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            runpy.run_path(os.path.join(ROOT, "python", "examples", example + "_py.py"), run_name="__main__")
    except _Problem as p:
        return p.args
    finally:
        cuda_mpc.compile_solver, sys.argv = compile_solver, argv
    raise RuntimeError(f"{example} did not call compile_solver")


def fits(model, constraints, costs, branches, N):
    """(the solver runs with horizon N, and in the fast shared memory)"""
    try:
        solver = cuda_mpc.compile_solver(model, N=N, constraints=constraints, costs=costs, num_branches=branches)
        solver.set_options(sqp_iterations=1, admm_iterations=1)
        solver.set_cost(Q=[1.0] * model.nx, R=[1.0] * model.nu)
        _, stats = solver.solve([0.1] * model.nx, [0.0] * model.nu)
    except RuntimeError as e:
        if "does not fit" not in str(e):
            raise
        return False, False
    return True, bool(stats["used_smem_cache"])


def largest(ok, start):
    """The largest n with ok(n), near start."""
    n = start
    while n > 0 and not ok(n):
        n -= 1
    while ok(n + 1):
        n += 1
    return n


def main():
    arch, sms = gpu()
    measure = "--measure" in sys.argv
    if arch != ARCH and not measure:
        print(f"MAX_HORIZON_TEST SKIPPED: limits are for compute capability {ARCH[0]}.{ARCH[1]}, this GPU has {arch[0]}.{arch[1]}")
        return 0

    passed = True
    for example, (branches, *limits) in LIMITS.items():
        problem = problem_of(example)
        for kind, name in enumerate(("fits", "fast memory")):
            def ok(per_sm):
                return fits(*problem, branches, per_sm * sms)[kind]

            limit = limits[kind]
            good = ok(limit) if not measure else True
            now = limit if good and not measure else largest(ok, limit)
            passed &= good
            print(f"[{'ok' if good else 'FAIL'}] {example:<24} {name:<12} N = {now * sms:<6} ({now} per SM"
                  + (")" if good else f", was {limit})"), flush=True)

    print("MAX_HORIZON_TEST PASS" if passed else "MAX_HORIZON_TEST FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
