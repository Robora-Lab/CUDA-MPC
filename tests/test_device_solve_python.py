# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/Robora-Lab/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
# B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
# arXiv:2608.03051, 2026.

"""solve_device and solve_batch_device with GPU arrays give the numbers of solve and solve_batch. Needs no GPU array library:
GpuArray below is the smallest thing with __cuda_array_interface__. PyTorch tensors are tested as well if it is installed."""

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
    print(f"[{'ok' if ok else 'FAIL'}] {name:<58} {detail}")


def raises(kind, f):
    try:
        f()
    except kind as e:
        return str(e)
    return ""


class GpuArray:
    def __init__(self, values, dtype="<f4", **changes):
        values = np.ascontiguousarray(values, dtype=dtype)
        self.ptr, self.size = ctypes.c_uint64(), values.nbytes
        assert cuda.cuMemAlloc_v2(ctypes.byref(self.ptr), ctypes.c_size_t(self.size)) == 0
        assert cuda.cuMemcpyHtoD_v2(self.ptr, values.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(self.size)) == 0
        self.__cuda_array_interface__ = dict(dict(shape=values.shape, typestr=dtype, data=(self.ptr.value, False), version=3), **changes)

    def get(self):
        out = np.empty(self.__cuda_array_interface__["shape"], dtype=np.float32)
        assert cuda.cuMemcpyDtoH_v2(out.ctypes.data_as(ctypes.c_void_p), self.ptr, ctypes.c_size_t(self.size)) == 0
        return out


rocket = cuda_mpc.models.rocket()
i = rocket.idx


def solver(num_branches=1):
    s = cuda_mpc.compile_solver(rocket, N=30, num_branches=num_branches, constraints={
        "limits": cuda_mpc.Box(u_min=[-9, -9, 3], u_max=[9, 9, 16]),
        "tilt": cuda_mpc.SecondOrderCone(iz=i("Tz"), ix=i(["Tx", "Ty"]), slope=0.5)})
    s.set_options(dt=0.1, sqp_iterations=2, admm_iterations=150, rho=40.0, initial_guess="hold_state")
    s.set_cost(Q=[10, 10, 10, 1, 1, 1], R=[0.2] * 3)
    s.set_reference([0] * 6, u_ref=[0, 0, 9.81])
    return s


x0 = np.array([5, -4, 20, -1, 1, -3], dtype=np.float32)
states = [x0 * (1 - 0.05 * k) for k in range(6)]

a, b = solver(), solver()
u, expected = [0, 0, 0], []
for x in states:
    u, stats = a.solve(x, u)
    expected.append(u)
out = GpuArray(np.zeros(3))
got = []
for x in states:
    assert b.solve_device(GpuArray(x), out=out) is out
    got.append(out.get())
check("solve_device == solve", np.array_equal(expected, got))
st = b.wait()
check("wait: statistics", st == {k: v for k, v in stats.items() if k in st} and "status" in st, st["status"])
check("plan() after solve_device", np.array_equal(a.predicted_trajectory(), b.predicted_trajectory()))

b.solve_device(GpuArray(x0 * np.nan), GpuArray([1, 2, 3]), out=out)
check("not finite: out is u_prev", np.array_equal(out.get(), [1, 2, 3]) and b.wait()["status"] == "non_finite")
a.reset()
for s in (a, b):  # b starts cold as well, after the result that was not finite
    s.update_constraint("limits", u_min=[-9, -9, 5])
e, _ = a.solve(x0, [1, 2, 3])
b.solve_device(GpuArray(x0), out=out)
check("new limits reach the GPU", np.array_equal(out.get(), e) and e[2] > 4.9, str(e))

K = 3
c, d = solver(K), solver(K)
ub, out, same = np.zeros((K, 3), dtype=np.float32), GpuArray(np.zeros((K, 3))), True
for x in states:
    xb = np.stack([x, 0.5 * x, 0.2 * x])
    ub, stats = c.solve_batch(xb, ub)
    d.solve_batch_device(GpuArray(xb), out, out=out)
    same &= np.array_equal(ub, out.get())
check("solve_batch_device == solve_batch", same)
check("wait: one dict per problem", [s["iters_total"] for s in d.wait()] == [s["iters_total"] for s in stats])
x = GpuArray(x0)
e, _ = c.solve(x0, [0, 0, 0])
out = GpuArray(np.zeros(3))
d.solve_device(x, GpuArray(np.zeros(3)), out=out)
check("the best of 3 branches, after a batch", np.array_equal(e, out.get()) and c.branch_metrics() == d.branch_metrics())

errors = [
    ("CPU memory", TypeError, lambda: b.solve_device(x0, out=out)),
    ("float32", TypeError, lambda: b.solve_device(GpuArray(x0, "<f8"), out=out)),
    ("expected shape (6,)", ValueError, lambda: b.solve_device(GpuArray(x0[:4]), out=out)),
    ("expected shape (3, 3)", ValueError, lambda: d.solve_batch_device(GpuArray(np.zeros((3, 6))), GpuArray(np.zeros((3, 2))), out=out)),
    ("read-only", ValueError, lambda: b.solve_device(x, out=GpuArray(np.zeros(3), data=(1, True)))),
    ("contiguous", ValueError, lambda: b.solve_device(GpuArray(x0, strides=(8,)), out=out)),
    ("u_prev_batch", ValueError, lambda: d.solve_batch_device(x, None, out=out)),
]
for text, kind, f in errors:
    message = raises(kind, f)
    check(f"error: {text}", text in message, message[:90])

try:
    import torch
    has_torch = torch.cuda.is_available()
except ImportError:
    has_torch = False
if has_torch:
    f = solver()
    out = torch.zeros(3, device="cuda")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):  # no waiting between the simulation, the solve and the next operation
        got = [f.solve_device(torch.from_numpy(x).cuda(non_blocking=True) * 1.0, out=out, stream=stream.cuda_stream).clone()
               for x in states]
    stream.synchronize()
    check("PyTorch tensors, in a stream of their own", np.array_equal(torch.stack(got).cpu().numpy(), expected))

print("DEVICE_SOLVE_PYTHON_TEST " + ("FAIL" if failed else "PASS"))
sys.exit(1 if failed else 0)
