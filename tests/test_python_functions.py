# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/Robora-Lab/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
# B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
# arXiv:2608.03051, 2026.

"""Python functions in place of C++ code: the code written from them has the values of the function and the derivatives of
finite differences, and a solver built from them solves like one built from C++."""

import ctypes
import math
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
import cuda_mpc
from cuda_mpc.functions import dynamics_code, stage_code

failed = 0


def check(name, ok, detail=""):
    global failed
    failed += not ok
    print(f"[{'ok' if ok else 'FAIL'}] {name:<58} {detail}")


def raises(kind, f):
    try:
        f()
    except kind as e:
        return str(e)
    return ""


# ---- The C++ of each function, compiled for the CPU in double precision, against the function itself ----
NX, NU, NG, NA, NP = 4, 2, 1, 1, 3
SIZES = (NX, NU, NG, NA, NX + NU + NG + NA)
R = np.array([[0.6, -0.8, 0], [0.8, 0.6, 0], [0, 0, 1]])


def rotation(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def loop(x):
    y = x[0]
    for _ in range(40):  # a long chain
        y = y + 0.1 * np.sin(y)
    return y


FUNCTIONS = {
    "arithmetic": lambda x, u, p: [x[0] * x[1] - u[0] / (2 + x[2] ** 2), -x[3] ** 3 + 2 * p[0] * x[0], 3 - x[1], 1 / x[3] ** 2],
    "powers": lambda x, p: [abs(x[0]) ** 0.5, abs(x[1]) ** 1.7, (1 + x[2] ** 2) ** x[3], 2.0 ** x[0], np.power(x[1], 4)],
    "trigonometry": lambda x: [np.sin(x[0]) * np.cos(x[1]), np.tan(0.3 * x[2]), np.arctan2(x[0], x[1]), np.arctan(x[3]),
                               np.arcsin(0.2 * x[0]), np.arccos(0.2 * x[1])],
    "exponentials": lambda x: [np.exp(x[0]), np.log(1 + x[1] ** 2), np.sqrt(1 + x[2] ** 2), np.tanh(x[3]), np.sinh(x[0]), np.cosh(x[1])],
    "choices": lambda x, u: [np.maximum(x[0], x[1]), np.minimum(x[2], 0.1), np.where((x[0] > 0) & (x[1] < 0.5), x[0] * x[1], u[1] ** 2),
                             np.abs(x[3]), np.sign(x[0]) * x[1], np.clip(x[2], -0.3, 0.4), np.where(~(x[0] >= x[1]), 1.0, x[2])],
    "whole arrays": lambda x, u, p: np.concatenate([np.maximum(x[:3] * p, 0.2) + u[0], np.sin(x - 1), np.where(x[:2] > u, x[:2], u)]),
    "matrices": lambda x, u: rotation(x[0]) @ R @ np.array([x[1], x[2], u[0]]) + np.cross(x[:3], [1.0, 2.0, 3.0]),
    "norms and sums": lambda x, p: [np.linalg.norm(x[:3] - p), np.linalg.norm(np.array([x[0], 2.0])), np.sum(x ** 2), sum(x), np.max(x),
                                    np.dot(x, x), np.hypot(x[0], x[1]), np.mean(x)],
    "every variable": lambda w, x, u, glob, aux, p: [w[0] * w[-1], x[-1] * u[-1], glob[0] * aux[0], w[4] + u[0], p[-1] * w[6]],
    "a long chain": lambda x: [loop(x)],
    "one value": lambda x, u: x[0] * u[0],
    "constants": lambda x: [0 * x[0] + 2, x[1] - x[1], np.float32(1.5) * x[2], 1e-9 * x[0]],
}


def call(f, w, p):
    x, u, glob, aux = np.split(w, np.cumsum(SIZES[:3]))
    given = dict(w=w, x=x, u=u, glob=glob, aux=aux, p=p)
    return np.array(f(**{k: given[k] for k in f.__code__.co_varnames[:f.__code__.co_argcount]}), dtype=np.float64).reshape(-1)


rng = np.random.default_rng(1)
points = [(rng.uniform(-1.5, 1.5, SIZES[-1]), rng.uniform(0.3, 1.5, NP)) for _ in range(20)]
source, rows = "#include <cmath>\nusing namespace std;\n#define NX_BAR 8\n", {}
for i, f in enumerate(FUNCTIONS.values()):
    rows[i] = len(call(f, *points[0]))
    value, jac = stage_code(f, "g_body", SIZES, NP, rows[i], "g[{r}]", "J[{r} * NX_BAR + {c}]")
    source += (f'extern "C" void f{i}(const float* w, const float* p, float* g, float* J) {{ const float *x = w, *u = w + 4, *glob = w + 6, '
               f"*aux = w + 7;\n{{\n{value}\n}}\n{{\n{jac}\n}}\n}}\n")
source = source.replace("float", "double").replace("fabsf", "fabs")
for name in ("sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh", "exp", "log", "sqrt", "pow", "fmax", "fmin"):
    source = source.replace(f"{name}f(", f"{name}(")
source = __import__("re").sub(r"(?<=[\d.])f\b", "", source)
with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "f.cpp")
    with open(path, "w") as out:
        out.write(source)
    subprocess.run(["g++", "-shared", "-fPIC", "-O1", path, "-o", path + ".so"], check=True)
    lib = ctypes.CDLL(path + ".so")
ptr = lambda a: a.ctypes.data_as(ctypes.c_void_p)
for i, (name, f) in enumerate(FUNCTIONS.items()):
    worst_value = worst_slope = 0.0
    for w, p in points:
        g, J = np.zeros(rows[i]), np.zeros((rows[i], SIZES[-1]))
        getattr(lib, f"f{i}")(ptr(w), ptr(p), ptr(g), ptr(J))
        h = 1e-6
        fd = np.stack([(call(f, w + h * e, p) - call(f, w - h * e, p)) / (2 * h) for e in np.eye(SIZES[-1])], axis=1)
        worst_value = max(worst_value, np.max(np.abs(g - call(f, w, p)) / (1 + np.abs(g))))
        worst_slope = max(worst_slope, np.max(np.abs(J - fd) / (1 + np.abs(J))))
    check(f"{name}: values and derivatives", worst_value < 1e-7 and worst_slope < 1e-6, f"{worst_value:.1e} {worst_slope:.1e}")


# ---- Dynamics: parameters by name, arrays of them, the extra variable of a minimum-time problem ----
def timed(x, u, glob, p):
    return glob[0] * np.array([x[1], p.gain[1] * u[0] - p.drag * x[1] * p.on])


dx, jac = dynamics_code(timed, 2, 1, 1, "float gain[2] = {1, 2}; float drag = 0.1f; int on = 1;", ("gain", "drag", "on"))
check("dynamics: parameters", "(float)p.gain[1]" in dx and "(float)p.on" in dx, dx.split("\n")[-1].strip())
check("dynamics: derivatives by x, u and glob", all(s in jac for s in ("Jx[0 * NX + 1]", "Ju[1 * NU_JAC + 0]", "Ju[1 * NU_JAC + 1]")))

# ---- Solvers ----
STRUCT = "float g = 9.81f; float l = 0.5f;"


def pendulum(x, u, p):
    angle, rate = x
    return [rate, -(p.g / p.l) * np.sin(angle) + u[0]]


def solver(python):
    """The pendulum with a speed limit and two costs, from Python functions or from C++"""
    model = cuda_mpc.ModelSpec(name="TestFunctions", nx=2, nu=1, params_struct=STRUCT,
                               dynamics_body=pendulum if python else "dx[0] = x[1]; dx[1] = -(p.g / p.l) * sinf(x[0]) + u[0];",
                               jacobian_body=None if python else "Jx[1] = 1.0f; Jx[2] = -(p.g / p.l) * cosf(x[0]); Ju[1] = 1.0f;")
    terms = dict(
        constraints={"input": cuda_mpc.Box(u_min=[-12], u_max=[12]),
                     "speed": cuda_mpc.NonlinearInequality(rows=1, params=[3.0], g_body=(lambda x, p: x[1] - p[0]) if python else "g[0] = x[1] - p[0];",
                                                           jacobian_body=None if python else "J[1] = 1.0f;")},
        costs={"up": cuda_mpc.NonlinearCost(rows=1, weights=[20], params=[2.0], r_body=(lambda x, p: np.sin(0.5 * (x[0] - p[0]))) if python else
                                            "r[0] = sinf(0.5f * (x[0] - p[0]));",
                                            jacobian_body=None if python else "J[0] = 0.5f * cosf(0.5f * (x[0] - p[0]));"),
               "calm": cuda_mpc.ScalarNonlinearCost(reg=1.0, params=[0.1], eval_body=(lambda x, p: p[0] * (1 - np.cos(x[1]))) if python else
                                                    "cost = p[0] * (1.0f - cosf(x[1]));",
                                                    grad_body=None if python else "g[1] = p[0] * sinf(x[1]);")})
    s = cuda_mpc.compile_solver(model, N=30, **terms)
    s.set_options(dt=0.05, sqp_iterations=4, admm_iterations=300, rho=20.0)
    s.set_cost(Q=[0, 0.1], R=[0.01])
    return s, terms


(a, _), (b, terms) = solver(False), solver(True)
close = lambda: np.max(np.abs(a.plan().x - b.plan().x))
for s in (a, b):
    s.solve([0.2, 0])
check("solver from functions == solver from C++", close() < 1e-3, f"{close():.1e}")
for s in (a, b):
    s.set_model_params(l=0.8)
    s.update_constraint("speed", params=[1.5])
    s.update_cost("up", params=[1.0], weights=[30])
    s.solve([0.2, 0])
check("new parameters without recompiling", close() < 1e-3 and b.plan().x[:, 1].max() < 1.51, f"{close():.1e}")
before = b.plan().x
terms["constraints"]["speed"].params = [1.5]
terms["costs"]["up"].params, terms["costs"]["up"].weights = [1.0], [30]
b.set_constraint_params(terms["constraints"])
b.set_cost_params(terms["costs"])
b.set_stage_constraint_params([terms["constraints"]] * 31)
a.reset()
b.reset()
for s in (a, b):
    s.solve([0.2, 0])
check("the same functions in set_constraint_params, set_cost_params", close() < 1e-3, f"{close():.1e}")
terms["constraints"]["speed"] = cuda_mpc.NonlinearInequality(rows=1, params=[1.5], g_body=lambda x, p: x[1] - 2 * p[0])
message = raises(ValueError, lambda: b.set_constraint_params(terms["constraints"]))
check("another function needs another solver", "compile-time arguments" in message, message[:80])


# ---- Mistakes ----
def model(f, **kwargs):
    return lambda: cuda_mpc.ModelSpec(name="Wrong", nx=2, nu=1, dynamics_body=f, params_struct="float m = 1.0f;", **kwargs)


def with_if(x, u):
    return [x[1], u[0] if x[0] > 0 else 0.0]


def with_zeros(x, u):
    dx = np.zeros(2)
    dx[0] = x[1]
    return dx


for text, kind, f in [
    ("np.where", TypeError, model(with_if)),
    ("np.sin instead of math.sin", TypeError, model(lambda x, u: [x[1], math.sin(x[0])])),
    ("dtype=object", (TypeError, ValueError), model(with_zeros)),
    ("must return 2 values, got 1", ValueError, model(lambda x, u: [x[1]])),
    ("must return a flat list", ValueError, model(lambda x, u: None)),
    ("unknown argument 'v'", ValueError, model(lambda x, v: [x[1], v[0]])),
    ("no parameter 'mass'", AttributeError, model(lambda x, u, p: [x[1], u[0] / p.mass])),
    ("np.floor is not available", TypeError, model(lambda x, u: [x[1], np.floor(x[0])])),
    ("out of bounds", IndexError, model(lambda x, u: [x[2], u[0]])),
    ("does not fit in a float", ValueError, model(lambda x, u: [x[1], x[0] * 1e60])),
]:
    message = raises(kind, f)
    check(f"error: {text}", text in message, message[:90])

print("PYTHON_FUNCTIONS_TEST " + ("FAIL" if failed else "PASS"))
sys.exit(1 if failed else 0)
