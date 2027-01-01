# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/Robora-Lab/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
# B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
# arXiv:2608.03051, 2026.

"""Neural networks in the solver, and references, seeds and plans in GPU memory, from Python: the same results as the same
functions written by hand and as the calls with CPU arrays. Parts with PyTorch run if it is installed."""

import ctypes
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
import cuda_mpc

cuda = ctypes.CDLL("libcuda.so.1")
failed = 0


def check(name, ok, detail=""):
    global failed
    failed += not ok
    print(f"[{'ok' if ok else 'FAIL'}] {name:<62} {detail}")


def raises(kind, f):
    try:
        f()
    except kind as e:
        return str(e)
    return ""


class GpuArray:
    def __init__(self, values):
        values = np.ascontiguousarray(values, dtype=np.float32)
        self.ptr, self.size = ctypes.c_uint64(), values.nbytes
        assert cuda.cuMemAlloc_v2(ctypes.byref(self.ptr), ctypes.c_size_t(self.size)) == 0
        assert cuda.cuMemcpyHtoD_v2(self.ptr, values.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(self.size)) == 0
        self.__cuda_array_interface__ = dict(shape=values.shape, typestr="<f4", data=(self.ptr.value, False), version=3)

    def get(self):
        out = np.empty(self.__cuda_array_interface__["shape"], dtype=np.float32)
        assert cuda.cuMemcpyDtoH_v2(out.ctypes.data_as(ctypes.c_void_p), self.ptr, ctypes.c_size_t(self.size)) == 0
        return out


def by_hand(net, w, v):
    """The network in NumPy or, for a traced function, in the solver"""
    w = np.asarray(w, dtype=float)
    k, n = 0, net.inputs
    for layer in range(net.layers + 1):
        m = net.hidden if layer < net.layers else net.outputs
        W, b, k = w[k:k + m * n].reshape(m, n), w[k + m * n:k + m * n + m], k + m * n + m
        v = [sum(W[r, c] * v[c] for c in range(n)) + b[r] for r in range(m)]
        if layer < net.layers:
            v = [np.tanh(z) for z in v]
        n = m
    return v


N = 25
rng = np.random.default_rng(1)
x0 = [1.0, -0.8, 0.3, 0.0]


def model(name="Mass", extra=lambda x: [0.0, 0.0]):
    def dynamics(x, u, p):
        d = extra(x)
        return [x[2], x[3], u[0] + d[0], u[1] + d[1]]
    return cuda_mpc.ModelSpec(name=name, nx=4, nu=2, dynamics_body=dynamics, state_names=["px", "py", "vx", "vy"])


def solver(m, **kw):
    s = cuda_mpc.compile_solver(m, N=N, **kw)
    s.set_options(dt=0.1, sqp_iterations=5, admm_iterations=300, rho=10.0)
    s.set_cost(Q=[3, 3, 1, 1], R=[0.3, 0.3])
    s.set_reference([0, 0, 0, 0])
    return s


def plan(s):
    s.reset()
    for _ in range(3):
        s.solve(x0, [0, 0])
    return s.predicted_trajectory().copy()


def close(name, a, b, tol=2e-3):
    d = float(np.abs(a - b).max())
    check(name, d < tol, f"largest difference {d:.1e}")


mass = model()
plain = plan(solver(mass))
w1, w2 = (rng.uniform(-0.6, 0.6, cuda_mpc.TinyMLP(2, 8).num_weights).astype(np.float32) for _ in range(2))

# ---- Cost at the last node, inputs in another order ----
net = cuda_mpc.TinyMLP(2, 8, weights=w1)
cost = cuda_mpc.NeuralCost(net, inputs=mass.idx(["py", "vx"]), scale=4.0, reg=3.0).at_nodes([N])
a = solver(mass, costs={"critic": cost})


def cost_by_hand(w):
    return solver(mass, costs=[cuda_mpc.ScalarNonlinearCost(lambda x: 4.0 * by_hand(net, w, [x[1], x[2]])[0], reg=3.0).at_nodes([N])])


p1, p2 = plan(a), None
close("NeuralCost at the last node", p1, plan(cost_by_hand(w1)))
check("the cost has an effect", np.abs(p1 - plain).max() > 0.02)
a.update_weights(GpuArray(w2))
p2 = plan(a)
close("new weights from the GPU", p2, plan(cost_by_hand(w2)))
check("the new weights have an effect", np.abs(p2 - p1).max() > 0.02)
a.update_weights(w1)
check("weights from the CPU", np.array_equal(plan(a), p1))
a.update_cost("critic", scale=0.0, reg=0.0)
close("update_cost(scale=0, reg=0)", plan(a), plain)

# ---- Two solvers of one library have their own weights ----
b = solver(mass, costs={"critic": cost})
b.update_weights(w2)
check("another solver keeps its weights", np.array_equal(plan(b), p2))
a.update_cost("critic", scale=4.0, reg=3.0)
check("and the first one too", np.array_equal(plan(a), p1))

# ---- Constraint, also in a list and per node ----
dist = cuda_mpc.TinyMLP(2, 8, weights=w1)
far = dict(margin=float(by_hand(dist, w1, [0.5, -0.4])[0]))
c = solver(mass, constraints={"box": cuda_mpc.Box(u_min=[-4, -4], u_max=[4, 4]), "dist": cuda_mpc.NeuralInequality(dist, **far)})
h = solver(mass, constraints=[cuda_mpc.Box(u_min=[-4, -4], u_max=[4, 4]),
                              cuda_mpc.NonlinearInequality(rows=1, g_body=lambda x: [far["margin"] - by_hand(dist, w1, x[:2])[0]])])
p = plan(c)
close("NeuralInequality", p, plan(h))
check("the constraint has an effect", np.abs(p - plain).max() > 0.02)
c.update_constraint("dist", margin=-100.0)
far = dict(margin=-100.0)
q = plan(solver(mass, constraints={"box": cuda_mpc.Box(u_min=[-4, -4], u_max=[4, 4]), "dist": cuda_mpc.NeuralInequality(dist, **far)}))
check("update_constraint(margin=-100)", np.array_equal(plan(c), q) and np.abs(p - q).max() > 0.02)

# ---- Dynamics ----
res = cuda_mpc.TinyMLP(4, 8, outputs=2)
wr = rng.uniform(-0.6, 0.6, res.num_weights).astype(np.float32)
d = solver(cuda_mpc.NeuralDynamics(mass, res, outputs=mass.idx(["vx", "vy"])))
close("NeuralDynamics without weights is the model", plan(d), plain)
d.update_weights(GpuArray(wr))
close("NeuralDynamics", plan(d), plan(solver(model("MassByHand", lambda x: by_hand(res, wr, x)))), 1e-2)

# ---- Mistakes ----
check("wrong number of weights", "expected" in raises(ValueError, lambda: a.update_weights(w1[:-1])))
check("another network", "not one of" in raises(ValueError, lambda: a.update_weights(w1, res)))
check("a spec with another network", "update_weights" in raises(
    ValueError, lambda: a.update_cost("critic", net=dist)))
check("no network", "0 networks" in raises(ValueError, lambda: h.update_weights(w1)))
check("activation", "tanh" in raises(ValueError, lambda: cuda_mpc.TinyMLP(2, activation="relu")))

# ---- References, seeds and plans in GPU memory ----
K = 3
refs = np.cumsum(rng.normal(0, 0.05, (K, N + 1, 6)), axis=1).astype(np.float32)
seeds = rng.normal(0, 0.3, (K, N + 1, 6)).astype(np.float32)
s1, s2 = solver(mass), solver(mass)
s1.set_reference_trajectory(refs[0])
s2.set_reference_device(GpuArray(refs[0]))
p = plan(s1)
check("set_reference_device", np.array_equal(p, plan(s2)) and np.abs(p - plain).max() > 0.02)
out = GpuArray(np.zeros((N + 1, 6)))
check("plan_device", s2.plan_device(out) is out and np.array_equal(out.get(), p))
m1, m2 = solver(mass, num_branches=K), solver(mass, num_branches=K)
for k in range(K):
    m1.set_branch_reference(k, refs[k])
    m1.set_branch_seed_trajectory(k, seeds[k][:, :4], seeds[k][:, 4:])
m2.set_branch_references_device(GpuArray(refs))
m2.set_branch_seeds_device(GpuArray(seeds))
xs, us = np.tile(np.float32(x0), (K, 1)), np.zeros((K, 2))
m1.solve_batch(xs, us)
m2.solve_batch(xs, us)
every = GpuArray(np.zeros((K, N + 1, 6)))
m2.plan_device(out=every)
check("set_branch_references_device, set_branch_seeds_device", np.array_equal(every.get(), m1.all_branch_trajectories()))
check("shape of a reference", "shape" in raises(ValueError, lambda: s2.set_reference_device(GpuArray(refs[0][:-1]))))

try:
    import torch
except ImportError:
    torch = None
if torch is not None and torch.cuda.is_available():
    nn = torch.nn
    for name, act in (("tanh", nn.Tanh), ("silu", nn.SiLU), ("elu", nn.ELU)):
        torch.manual_seed(3)
        module = nn.Sequential(nn.Linear(4, 32), act(), nn.Linear(32, 32), act(), nn.Linear(32, 1)).cuda()
        spec = cuda_mpc.TinyMLP.from_torch(module)
        check(f"from_torch ({name})", (spec.inputs, spec.hidden, spec.layers, spec.outputs, spec.activation) == (4, 32, 2, 1, name))
        t = solver(mass, costs=[cuda_mpc.NeuralCost(spec, scale=3.0, reg=3.0)])
        before = plan(t)
        with torch.no_grad():
            for q in module.parameters():
                q.mul_(1.5)
        t.update_weights(module)
        after = plan(t)
        t.update_weights(torch.nn.utils.parameters_to_vector(module.parameters()).detach())
        check(f"update_weights from PyTorch ({name})", np.array_equal(plan(t), after) and np.abs(after - before).max() > 1e-3)

    # The trainer takes the steps of torch.optim.Adam, and the running average
    for sizes, act, batch in (((2, 64, 64, 1), nn.SiLU, 256), ((5, 24, 3), nn.Tanh, 96), ((3, 30, 30, 30, 2), nn.ELU, 64)):
        torch.manual_seed(5)
        parts = [m for a, b in zip(sizes, sizes[1:]) for m in (nn.Linear(a, b), act())][:-1]
        module = nn.Sequential(*parts).cuda()
        vector = torch.nn.utils.parameters_to_vector
        spec, adam, mean = cuda_mpc.TinyMLP.from_torch(module), torch.optim.Adam(module.parameters(), lr=2e-3), vector(module.parameters()).detach()
        plain, averaged = cuda_mpc.compile_trainer(spec, 2e-3), cuda_mpc.compile_trainer(spec, 2e-3, average=0.9)
        x = torch.randn(20, batch, sizes[0], device="cuda")
        y = torch.sin(x.sum(-1, keepdim=True)).expand(-1, -1, sizes[-1]).contiguous()
        start = vector(module.parameters()).detach()
        for a, b in zip(x, y):
            adam.zero_grad()
            ((module(a) - b) ** 2).mean().backward()
            adam.step()
            mean = 0.9 * mean + 0.1 * vector(module.parameters()).detach()
        want = vector(module.parameters()).detach()
        out, out_mean = torch.empty_like(want), torch.empty_like(want)
        plain.train(x[:7], y[:7], out=out)                  # in two parts
        plain.train(x[7:], y[7:], out=out)
        averaged.train(x, y, out=out_mean)
        e, moved = max((out - want).abs().max().item(), (out_mean - mean).abs().max().item()), (want - start).abs().max().item()
        check(f"compile_trainer {sizes}", e < 0.02 * moved, f"error {e:.1e}, the weights moved by {moved:.1e}")
    check("train: batch size", "multiple of 32" in raises(ValueError, lambda: plain.train(x[:, :5].contiguous(), y[:, :5].contiguous(), out=out)))
    check("from_torch: another layout", "expected Linear" in raises(ValueError, lambda: cuda_mpc.TinyMLP.from_torch(nn.Linear(2, 2))))
else:
    print("PyTorch with CUDA is not installed: its parts are skipped")

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
try:
    import jax
    on_gpu = jax.default_backend() == "gpu"
except ImportError:
    on_gpu = False
if on_gpu:
    # An array that JAX is still computing: the solver waits for it
    jnp, spec = jax.numpy, cuda_mpc.TinyMLP(4, hidden=32, weights=np.random.default_rng(0).normal(0, 0.3, 1249))
    slow = jax.jit(lambda w, m: w * (1.0 + jax.lax.fori_loop(0, 200, lambda _, a: jnp.tanh(a @ a), m).mean()))
    m, same = jnp.ones((1000, 1000)) / 1000, []
    a, b = (solver(mass, costs=[cuda_mpc.NeuralCost(spec, scale=3.0, reg=3.0)]) for _ in range(2))
    for k in range(4):
        w = slow(jnp.asarray(spec.weights) * (1 + k), m)
        a.update_weights(w)
        b.update_weights(np.asarray(w))
        same.append(np.array_equal(plan(a), plan(b)))
    check("update_weights from JAX", all(same))
else:
    print("JAX with CUDA is not installed: its part is skipped")

print("NEURAL_PYTHON_TEST", "FAIL" if failed else "PASS")
sys.exit(bool(failed))
