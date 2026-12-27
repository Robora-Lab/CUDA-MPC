#!/usr/bin/env python3
# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/BabakAkbari/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License with Citation Requirement (see LICENSE). Any public work that uses
# this code must cite: B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive
# Control," arXiv:2608.03051, 2026.

"""End-to-end checks of the complementarity and vanishing constraints through the Python bindings.

Model: a double integrator p'' = a plus an integrator s' = b, state (p, v, s), input (a, b), so the
stage vector is z = (p, v, s, a, b). The cost pulls p and s both up to 1, so each constraint has to
choose a piece at every node; the converged plan must satisfy it at every node 1..N.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
import cuda_mpc  # noqa: E402

P, V, S, A, B, SIG = 0, 1, 2, 3, 4, 5
N = 30


def model(n_passive=0):
    return cuda_mpc.ModelSpec(
        name=f"PyTestCompl{n_passive}", nx=3, nu=2 + n_passive, nu_ctrl=2,
        dynamics_body="dx[0] = x[1]; dx[1] = u[0]; dx[2] = u[1];",
        jacobian_body="Jx[0 * NX + 1] = 1.0f; Ju[1 * NU_CTRL + 0] = 1.0f; Ju[2 * NU_CTRL + 1] = 1.0f;",
    )


def solve(constraints, n_passive=0, steps=4, rho_sig=None):
    solver = cuda_mpc.compile_solver(model(n_passive), N=N, constraints=constraints)
    solver.set_options(sqp_iterations=4, admm_iterations=400, dt=0.1, exit_tol=1e-6, rel_tol=1e-6)
    nb = 5 + n_passive
    solver.set_cost_and_bounds(
        Q=[10.0, 1.0, 10.0, 0.1, 0.1] + [0.0] * n_passive, Q_terminal=[50.0, 5.0, 50.0, 0.1, 0.1] + [0.0] * n_passive,
        x_min=[-1e7] * nb, x_max=[1e7] * nb, rho_x=[100.0, 100.0, 100.0],
        rho_u=[100.0, 100.0] + [rho_sig or 100.0] * n_passive, Wdu=[0.0] * (2 + n_passive), nominal_dt=0.1,
        slack_rho=rho_sig)
    solver.set_constraint_params(constraints)
    solver.set_reference([1.0, 0.0, 1.0])
    x, u = np.array([0.6, 0.0, 0.3]), np.zeros(2 + n_passive)
    plans = []
    for _ in range(steps):
        uo, _ = solver.solve(x, u)
        u = uo.astype(np.float64)
        plans.append(solver.predicted_trajectory(include_slacks=True).copy())
        x = x + 0.1 * np.array([x[1], u[0], u[1]])
    return solver, np.array(plans)


def check(name, viol, tol=2e-3):
    worst = float(np.max(viol))
    assert worst <= tol, f"{name}: worst violation {worst:.3e} > {tol:.0e}"
    print(f"[OK] {name}: worst violation {worst:.2e}")


def test_complementarity():
    _, pl = solve([cuda_mpc.Complementarity(ia=P, ib=S)])
    z = pl[-1, 1:]
    check("Complementarity 0 <= p perp s >= 0", np.maximum.reduce([-z[:, P], -z[:, S], np.minimum(np.abs(z[:, P]), np.abs(z[:, S]))]))


def test_affine_complementarity():
    _, pl = solve([cuda_mpc.AffineComplementarity(is_idx=S, ix=[P], a=[1.0], b=-0.8)])
    z = pl[-1, 1:]
    g = z[:, S] + z[:, P] - 0.8
    check("AffineComplementarity 0 <= s perp s + p - 0.8 >= 0", np.maximum.reduce([-z[:, S], -g, np.abs(z[:, S] * g)]))


def test_switch_complementarity():
    _, pl = solve([cuda_mpc.SwitchComplementarity(is_idx=S, ir=[P])])
    z = pl[-1, 1:]
    check("SwitchComplementarity s >= 0, s * p = 0", np.maximum(-z[:, S], np.minimum(np.abs(z[:, S]), np.abs(z[:, P]))))
    _, pl = solve([cuda_mpc.SwitchComplementarity(is_idx=S, ir=[P], ig=[V], cone_slope=0.5)])
    z = pl[-1, 1:]
    off = np.maximum(np.abs(z[:, S]), np.abs(z[:, V]))
    on = np.maximum(np.abs(z[:, P]), np.maximum(0.0, np.abs(z[:, V]) - 0.5 * z[:, S]))
    check("SwitchComplementarity (s = 0, v = 0) or (p = 0, |v| <= 0.5 s)", np.minimum(off, on))


def test_vanishing_hard():
    _, pl = solve([cuda_mpc.VanishingQuadratic(is_idx=S, indices=[P], radius=0.5)])
    z = pl[-1, 1:]
    check("VanishingQuadratic s >= 0, s (p^2 - 0.25) <= 0", np.maximum(-z[:, S], z[:, S] * (z[:, P] ** 2 - 0.25)))
    _, pl = solve([cuda_mpc.VanishingQuadratic(is_idx=S, indices=[P, V], radius=0.5, direction=[1.0, 0.0])])
    z = pl[-1, 1:]
    check("VanishingQuadratic slab s ((p)^2 - 0.25) <= 0", np.maximum(-z[:, S], z[:, S] * (z[:, P] ** 2 - 0.25)))


def test_vanishing_soft_hidden_slack():
    """The slack is placed by the solver (hidden); a large penalty recovers the hard constraint, a small
    one lets it be violated, and the slack equals the violation max(0, s (p^2 - R^2))."""
    strong, pl = solve([cuda_mpc.VanishingQuadratic(is_idx=S, indices=[P], radius=0.5, penalty=50.0)])
    assert strong.n_slack == 1 and strong.predicted_trajectory().shape == (N + 1, 5)
    z = pl[-1, 1:]
    v = z[:, S] * (z[:, P] ** 2 - 0.25)
    check("soft VanishingQuadratic, penalty 50: hard constraint recovered", np.maximum(-z[:, S], v))
    check("soft VanishingQuadratic, penalty 50: sig >= max(0, violation)", np.maximum(-z[:, SIG], v - z[:, SIG]))

    _, pl = solve([cuda_mpc.VanishingQuadratic(is_idx=S, indices=[P], radius=0.5, penalty=0.01)])
    z = pl[-1, 1:]
    v = z[:, S] * (z[:, P] ** 2 - 0.25)
    assert np.max(v) > 0.05, f"penalty 0.01 should let the constraint be violated (max {np.max(v):.3e})"
    check("soft VanishingQuadratic, penalty 0.01: sig = max(0, violation)",
          np.abs(z[:, SIG] - np.maximum(0.0, v)), tol=5e-3)
    print(f"[OK] soft VanishingQuadratic, penalty 0.01: violated by up to {np.max(v):.3f}, paid through the slack")


def test_soft_slack_auto_matches_manual():
    """The hidden slack gives bit-identical plans to the same slack placed by hand as a passive input."""
    _, auto = solve([cuda_mpc.VanishingQuadratic(is_idx=S, indices=[P], radius=0.5, penalty=2.0)], rho_sig=100.0)
    _, man = solve([cuda_mpc.VanishingQuadratic(is_idx=S, indices=[P], radius=0.5, penalty=2.0, isig=SIG)],
                   n_passive=1, rho_sig=100.0)
    assert auto.shape == man.shape
    assert np.array_equal(auto, man), f"automatic slack differs from the hand-placed one ({np.abs(auto - man).max():.3e})"
    print("[OK] soft VanishingQuadratic: automatic slack == hand-placed slack (bit-identical)")


def test_layout_and_mask():
    """Runtime parameter updates keep the layout (hard and soft are different constraints); a constraint
    switched off at a node leaves that node free."""
    cs = [cuda_mpc.VanishingQuadratic(is_idx=S, indices=[P], radius=0.5)]
    solver, _ = solve(cs, steps=1)
    solver.set_constraint_params([cuda_mpc.VanishingQuadratic(is_idx=S, indices=[P], radius=0.4)])
    try:
        solver.set_constraint_params([cuda_mpc.VanishingQuadratic(is_idx=S, indices=[P], radius=0.4, penalty=1.0)])
        raise AssertionError("switching hard -> soft after compiling must be rejected")
    except ValueError:
        pass
    _, pl = solve([cuda_mpc.Complementarity(ia=P, ib=S).at_nodes(range(N // 2, N + 1))])
    z = pl[-1]
    both = np.minimum(z[1:N // 2, P], z[1:N // 2, S])
    assert np.max(both) > 0.1, "nodes where the constraint is off should have p and s both positive"
    check("Complementarity at nodes N/2..N only", np.minimum(np.abs(z[N // 2:, P]), np.abs(z[N // 2:, S])))


if __name__ == "__main__":
    test_complementarity()
    test_affine_complementarity()
    test_switch_complementarity()
    test_vanishing_hard()
    test_vanishing_soft_hidden_slack()
    test_soft_slack_auto_matches_manual()
    test_layout_and_mask()
    print("\nALL COMPLEMENTARITY PYTHON CHECKS PASSED")
