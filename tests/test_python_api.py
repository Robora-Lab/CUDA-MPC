#!/usr/bin/env python3
# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/Robora-Lab/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
# B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
# arXiv:2608.03051, 2026.

"""
The Python conveniences give exactly what the long form gives: options given as keywords change only those
options, update_constraint / update_cost / set_model_params match the full lists and a recompiled model, solve
without u_prev uses the last input, plan() has the numbers of predicted_trajectory, and names give the indices.
Wrong names and sizes are refused and change nothing.
"""
import os
import sys
import warnings
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
import cuda_mpc

ok = True


def check(name, good, detail=""):
    global ok
    ok &= bool(good)
    print(f"[{'ok' if good else 'FAIL'}] {name:<44} {detail}")


def refused(name, fn, words=""):
    try:
        fn()
    except ValueError as e:
        check(name, words in str(e), str(e)[:150])
    else:
        check(name, False, "did not raise")


def cart(name="ApiCart", m=1.0, drag="0.1f, 0.2f", **kw):
    """A cart in the plane with two drag coefficients; its parameters have several forms."""
    return cuda_mpc.ModelSpec(
        name=name, nx=4, nu=2, state_names=["px", "py", "vx", "vy"], control_names=["Fx", "Fy"],
        params_struct=f"static constexpr int K = 2; float m = {m}f, gain = 1.0f; /* drag; */ float drag[K] = {{{drag}}}; int on = 1;",
        dynamics_body="""
        dx[0] = x[2]; dx[1] = x[3];
        for (int i = 0; i < 2; ++i) dx[2 + i] = p.gain * u[i] / p.m - (float)p.on * p.drag[i] * x[2 + i];
        """, **kw)


X0, GOAL = [0.0, 0.0, 0.0, 0.0], [2.0, 1.0, 0.0, 0.0]


def constraints(w, r=0.4, center=(1.0, 0.6), v=1.5):
    cols = np.zeros((1, 6)); cols[0, w.idx("vx")] = 1.0
    return {
        "limits": cuda_mpc.Box(u_min=[-3.0, -3.0], u_max=[3.0, 3.0]),
        "speed": cuda_mpc.L2Ball(indices=w.idx(["vx", "vy"]), radius=v),
        "disk": cuda_mpc.NonlinearInequality(1, "g[0] = sq(p[2]) - sq(x[0] - p[0]) - sq(x[1] - p[1]);", params=[*center, r]),
        "end": cuda_mpc.LinearInequality(A=cols, b=[0.2]).at_nodes([30]),
    }


def goal(target=(2.0, 1.0), weights=(5.0, 5.0)):
    return {"goal": cuda_mpc.NonlinearCost(2, "r[0] = x[0] - p[0]; r[1] = x[1] - p[1];", weights=weights, params=target),
            "calm": cuda_mpc.ScalarNonlinearCost("cost = p[0] * sq(u[0]);", params=[0.1], reg=0.5)}


def setup(s):
    s.set_options(sqp_iterations=3, admm_iterations=300, dt=0.1, rho=20.0)
    s.set_cost(Q=[1.0, 1.0, 0.1, 0.1], R=[0.1, 0.1])
    s.set_reference(GOAL)
    return s


def drive(s, steps=6):
    """The plans of a few steps, from a cold start."""
    s.reset()
    x, u, out = np.array(X0), np.zeros(2), []
    for _ in range(steps):
        u, _ = s.solve(x, u)
        x = x + 0.1 * np.r_[x[2:], u]
        out.append(s.predicted_trajectory())
    return np.array(out)


def same(name, a, b):
    check(name, np.array_equal(a, b), f"largest difference {np.abs(a - b).max():.1e}")


def test_names(model):
    check("idx of names", model.idx("vy") == 3 and model.idx("Fy") == 5 and model.idx(["Fx", "px"]) == [4, 0])
    extra = cuda_mpc.ModelSpec("ApiNames", 2, 1, "", n_global=1, n_aux=2, global_names=["T"], aux_names=["s1", "s2"])
    check("idx of glob and aux", extra.idx("T") == extra.global_idx(0) and extra.idx(["s1", "s2"]) == [extra.aux_idx(0), extra.aux_idx(1)])
    refused("unknown name", lambda: model.idx("pz"), "'pz'")
    refused("names of another number", lambda: cart(aux_names=["s"]), "aux_names")
    refused("names twice", lambda: cuda_mpc.ModelSpec("A", 2, 1, "", state_names=["a", "b"], control_names=["a"]), "unique")
    check("names leave the compiled code as it is", cart().emit_cpp_struct() ==
          cuda_mpc.ModelSpec("ApiCart", 4, 2, cart().dynamics_body, params_struct=cart().params_struct).emit_cpp_struct())


def test_options(s):
    s.set_options(rho=35.0)
    o = s._opts
    check("set_options keeps the other options", (o.rho, o.dt, o.sqp_iterations, o.admm_iterations) == (35.0, 0.1, 3, 300))
    a = drive(s)
    s.set_options(cuda_mpc.SolverOptions(sqp_iterations=3, admm_iterations=300, dt=0.1, rho=35.0))
    same("the same as giving all of them", a, drive(s))
    refused("a wrong option changes nothing", lambda: s.set_options(rho=1.0, rho_x=[1.0]))
    check("  (rho is still 35)", s._opts.rho == 35.0)
    s.set_options(cuda_mpc.SolverOptions(rho=5.0))
    check("SolverOptions(...) sets every option", s._opts == cuda_mpc.SolverOptions(rho=5.0))
    setup(s)


def test_updates(model, s, named):
    """s: compiled from lists, named: the same from dicts."""
    base = drive(s)
    same("dict and list solve the same", base, drive(named))

    named.update_constraint("disk", params=[1.2, 0.4, 0.5])
    named.update_constraint("speed", radius=1.1)
    named.update_cost("goal", params=[1.8, 1.2], weights=[9.0, 4.0])
    new_cons, new_costs = constraints(model, 0.5, (1.2, 0.4), 1.1), goal((1.8, 1.2), (9.0, 4.0))
    s.set_constraint_params(list(new_cons.values()))
    s.set_cost_params(list(new_costs.values()))
    moved = drive(named)
    same("update_constraint, update_cost", moved, drive(s))
    check("  (and the plan did change)", np.abs(moved - base).max() > 1e-2)
    s.update_constraint(0, u_max=[1.0, 1.0])
    named.update_constraint("limits", u_max=[1.0, 1.0])
    same("a box, by position and by name", drive(s), drive(named))
    check("  (limits kept)", drive(s)[:, 1:, 4:].max() < 1.01 and drive(s)[:, 1:, 4:].min() > -3.01)

    for name, fn, words in (
            ("unknown constraint", lambda: named.update_constraint("dsk", params=[0, 0, 0]), "the names are"),
            ("unknown position", lambda: s.update_constraint(7, radius=1.0), "without names"),
            ("unknown argument", lambda: named.update_constraint("speed", radus=1.0), "'radus'"),
            ("compile-time argument", lambda: named.update_constraint("speed", indices=[0, 1]), "compile-time"),
            ("other number of rows", lambda: named.update_constraint("end", A=np.ones((2, 6)), b=[1, 1]), "compile-time"),
            ("center of another size", lambda: named.update_constraint("speed", center=[0.0]), ""),
            ("unknown cost", lambda: named.update_cost("gaol", params=[0, 0]), "the names are"),
            ("another cost body", lambda: named.update_cost("goal", r_body="r[0] = x[0]; r[1] = x[1];"), "compile-time"),
            ("dict with a name missing", lambda: named.set_constraint_params({"speed": new_cons["speed"]}), "expected"),
            ("dict for a solver without names", lambda: s.set_constraint_params(new_cons), "as a list")):
        refused(name, fn, words)
    same("refused updates change nothing", drive(named), drive(s))

    named.set_constraint_params(dict(reversed(list(constraints(model).items()))))
    named.set_cost_params(goal())
    same("set_constraint_params, set_cost_params of dicts", drive(named), base)
    named.set_stage_constraint_params([constraints(model)] * 31)
    named.set_stage_cost_params([goal()] * 31)
    check("per-node dicts", np.abs(drive(named) - base).max() < 1e-4)
    named.clear_stage_constraint_params(); named.clear_stage_cost_params()
    s.set_constraint_params(list(constraints(model).values())); s.set_cost_params(list(goal().values()))
    setup(s); setup(named)


def test_affine_cone():
    """A cone that is compiled in its cheaper form is updated with its own arguments."""
    A = np.zeros((2, 6)); A[0, 2] = A[1, 3] = 1.0
    c = np.zeros(6); c[0] = 1.0
    cone = lambda d: cuda_mpc.AffineSecondOrderCone(A=A, c=c, d=d)
    a, b = (setup(cuda_mpc.compile_solver(cart(), N=30, constraints=x)) for x in ({"cone": cone(1.0)}, cone(1.0)))
    a.update_constraint("cone", d=0.5)
    b.set_constraint_params([cone(0.5)])
    same("cone compiled as a SecondOrderCone", drive(a), drive(b))


def test_one_after_the_other():
    """Changes of the model, a constraint and a cost between two solves: a GPU kernel may take the parameters of several."""
    for branches in (1, 2):
        plans = []
        for solved in (True, False):
            s = setup(cuda_mpc.compile_solver(cart(), N=30, constraints=constraints(cart()), costs=goal(), num_branches=branches))
            if solved:
                s.solve(X0, [0.0, 0.0])
            s.set_model_params(m=1.5)
            s.update_constraint("disk", params=[1.0, 0.5, 0.3])
            s.update_cost("goal", params=[1.5, 1.0])
            s.reset()
            s.solve(X0, [0.0, 0.0])
            plans.append(s.predicted_trajectory())
        same(f"model, constraint, cost changed after a solve, {branches} branch(es)", *plans)


def test_model_params():
    kw = dict(N=30, constraints=cuda_mpc.Box(u_min=[-3.0, -3.0], u_max=[3.0, 3.0]))
    for what, flags, more in (("", {}, {}), (", linear model", {"is_lti": True}, {}), (", 2 branches", {}, {"num_branches": 2})):
        s = setup(cuda_mpc.compile_solver(cart(**flags), **kw, **more))
        base = drive(s)
        check("model_params" + what, list(s.model_params) == ["m", "gain", "drag", "on"]
              and np.allclose(s.model_params["drag"], [0.1, 0.2]) and s.model_params["m"] == 1.0)
        s.set_model_params(m=1.5)
        s.set_model_params(drag=[0.4, 0.3])
        heavy = setup(cuda_mpc.compile_solver(cart("ApiCart", 1.5, "0.4f, 0.3f", **flags), **kw, **more))
        moved = drive(s)
        same("set_model_params = recompiled model" + what, moved, drive(heavy))
        check("  (and the plan did change)", np.abs(moved - base).max() > 1e-2)
    refused("unknown parameter", lambda: s.set_model_params(mass=2.0), "'mass'")
    refused("array of another size", lambda: s.set_model_params(m=9.0, drag=[1.0]), "2 values")
    same("refused parameters change nothing", drive(s), moved)
    s.set_model_params(m=1.0, drag=[0.1, 0.2])
    same("and back", drive(s), base)
    refused("model without parameters", lambda: cuda_mpc.compile_solver(
        cuda_mpc.ModelSpec("ApiPlain", 2, 1, "dx[0] = x[1]; dx[1] = u[0];"), N=10).set_model_params(g=1.0), "no parameter")


def test_solve_and_plan(s):
    def steps(give):
        s.reset()
        x, u, out = np.array(X0), np.zeros(2), []
        for _ in range(5):
            u, _ = s.solve(x, u) if give else s.solve(x)
            out.append(u.copy())
            x = x + 0.1 * np.r_[x[2:], u]
            if not give:
                u[:] = 99.0  # the caller's array is its own
        return np.array(out)

    s.set_cost(Q=[1.0, 1.0, 0.1, 0.1], R=[0.1, 0.1], Wdu=[2.0, 2.0])  # the plan depends on u_prev
    same("solve without u_prev", steps(True), steps(False))

    w, p = s.predicted_trajectory(), s.plan()
    check("plan()", np.array_equal(p.x, w[:, :4]) and np.array_equal(p.u, w[1:, 4:6]) and p.glob.shape == (0,) and p.aux.shape == (30, 0))
    check("  (views of one copy)", p.x.base is not None and p.x.base is p.u.base)
    before = p.x.copy()
    s.solve([1.0, 0.0, 0.0, 0.0])
    check("  (later solves leave it alone)", np.array_equal(p.x, before))

    soft = cuda_mpc.ModelSpec("ApiSoft", 2, 1, "dx[0] = x[1]; dx[1] = u[0] + 0.0f * glob[0];", n_global=1, n_aux=1)
    e = cuda_mpc.compile_solver(soft, N=20, constraints=[
        cuda_mpc.Box(u_min=[-2.0], u_max=[2.0], aux_min=[0.0], global_min=[1.0], global_max=[2.0]),
        cuda_mpc.NonlinearInequality(rows=1, g_body="g[0] = x[0] - aux[0] - 0.3f;")])
    e.set_options(admm_iterations=800, rho=50.0)
    e.set_cost(Q=[2.0, 0.5], R=[0.1], Q_aux=[200.0], Q_global=[1.0])
    e.solve([0.6, 0.0])
    p = e.plan()
    check("plan() with glob and aux", np.array_equal(p.aux, e.predicted_aux()) and np.allclose(p.glob, e.predicted_global(), atol=1e-3)
          and p.u.shape == (20, 1) and p.aux[0, 0] > 0.2, f"glob {p.glob}, aux[0] {p.aux[0]}")


def test_branches():
    s = setup(cuda_mpc.compile_solver(cart(), N=30, num_branches=2))
    s.set_branch_config(1, seed="hold_state")
    s.set_branch_config(1, rho_scale=3.0)
    check("set_branch_config keeps the other field", s._branch_cfgs[1] == cuda_mpc.BranchConfig("hold_state", 3.0)
          and s._branch_cfgs[0].seed == "shift_best")


def main():
    model = cart()
    cons, costs = constraints(model), goal()
    s = setup(cuda_mpc.compile_solver(model, N=30, constraints=list(cons.values()), costs=list(costs.values())))
    named = setup(cuda_mpc.compile_solver(model, N=30, constraints=cons, costs=costs))
    test_names(model)
    test_options(s)
    test_updates(model, s, named)
    test_affine_cone()
    test_model_params()
    test_solve_and_plan(s)
    test_branches()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s.set_trajectory_reference(np.zeros((31, 6)))
    check("set_trajectory_reference warns", len(w) == 1 and w[0].category is DeprecationWarning)
    print("PYTHON_API_TEST PASS" if ok else "PYTHON_API_TEST FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
