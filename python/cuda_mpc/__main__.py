# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/Robora-Lab/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
# B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
# arXiv:2608.03051, 2026.

"""python -m cuda_mpc: check the GPU, driver and compilers, then compile and solve a small example.
python -m cuda_mpc examples [name] [options]: list the examples, or run one."""

import ctypes
import re
import shutil
import subprocess
import sys
import tempfile

import cuda_mpc
from .compiler import _driver_cuda_version, _find_nvcc, _visible_gpu_archs


def _gpu() -> str:
    archs = _visible_gpu_archs()
    name = ctypes.create_string_buffer(100)
    ctypes.CDLL("libcuda.so.1").cuDeviceGetName(name, 100, 0)
    return f"{name.value.decode()} ({archs}), driver supports CUDA {'.'.join(map(str, _driver_cuda_version()))}"


def _version(command: str, pattern: str) -> str:
    out = subprocess.run([command, "--version"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout
    found = re.search(pattern, out)
    return f"{found.group(1) if found else 'unknown version'} ({command})"


def _nvcc() -> str:
    return "CUDA " + _version(_find_nvcc(), r"release (\d+\.\d+)")


def _host_compiler() -> str:
    gxx = shutil.which("g++")
    if not gxx:
        raise RuntimeError("g++ not found. nvcc needs it, e.g.: sudo apt install g++")
    return _version(gxx, r"(\d+\.\d+\.\d+)")


def _example() -> str:
    """The example of help(cuda_mpc), compiled anew."""
    cart = cuda_mpc.ModelSpec(name="Cart", nx=2, nu=1, dynamics_body="dx[0] = x[1]; dx[1] = u[0];")
    limits = cuda_mpc.Box(u_min=[-2.0], u_max=[2.0])
    with tempfile.TemporaryDirectory() as folder:
        solver = cuda_mpc.compile_solver(cart, N=50, constraints=[limits], cache_dir=folder)
    solver.set_options(dt=0.05, admm_iterations=500, rho=20.0)
    solver.set_cost(Q=[10.0, 1.0], R=[0.1])
    solver.set_reference([1.0, 0.0])
    solver.solve([0.0, 0.0], u_prev=[0.0])
    _, stats = solver.solve([0.0, 0.0], u_prev=[0.0])
    end = solver.predicted_trajectory()[-1, 0]
    if stats["status"] != "converged" or abs(end - 1.0) > 0.05:
        raise RuntimeError(f"wrong result: status {stats['status']}, the cart ends at {end:.3f} m instead of 1 m")
    return f"cart moved to its target, solved in {stats['solve_ms']:.2f} ms"


def _examples(args) -> int:
    from . import examples
    if not args:
        print(examples.__doc__)
        return 0
    try:
        return examples._run_script(args[0], args[1:])
    except ValueError as e:
        print(e)
        return 1


def main() -> int:
    if sys.argv[1:2] == ["examples"]:
        return _examples(sys.argv[2:])
    print(f"cuda_mpc {cuda_mpc.__version__}")
    for name, check in (("GPU", _gpu), ("nvcc", _nvcc), ("g++", _host_compiler), ("example", _example)):
        print(f"  {name:<8} ", end="", flush=True)
        if check is _example:
            print("compiling ... ", end="", flush=True)
        try:
            print(f"ok    {check()}")
        except (RuntimeError, OSError) as e:
            print(f"FAILED\n\n{e}")
            return 1
    print("\nReady. Next: help(cuda_mpc) in Python, or python -m cuda_mpc examples")
    return 0


if __name__ == "__main__":
    sys.exit(main())
