#!/usr/bin/env python3
# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/Robora-Lab/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
# B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
# arXiv:2608.03051, 2026.

"""
Python help: every public class, method and preset has a docstring, help(cuda_mpc) names every
constraint and its example runs, __version__ is the version of pyproject.toml, and
python -m cuda_mpc passes here and explains a missing nvcc.
"""
import inspect
import os
import re
import subprocess
import sys
import textwrap

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "python"))
import cuda_mpc


def _report(name, ok, detail=""):
    print(f"[{'ok' if ok else 'FAIL'}] {name:<34} {detail}")
    return ok


def _missing_docs():
    """Public names without their own docstring (a dataclass without one gets its signature)."""
    public = {n: getattr(cuda_mpc, n) for n in cuda_mpc.__all__ if n != "models"}
    public.update({f"models.{n}": o for n, o in vars(cuda_mpc.models).items()
                   if inspect.isfunction(o) and o.__module__ == cuda_mpc.models.__name__ and n[0] != "_"})
    public.update({f"MPCSolver.{n}": o for n, o in vars(cuda_mpc.MPCSolver).items() if n[0] != "_"})
    return [n for n, o in public.items() if not o.__doc__ or o.__doc__.startswith(f"{n}(")]


def _run_module(**env):
    r = subprocess.run([sys.executable, "-m", "cuda_mpc"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                       env={**os.environ, "PYTHONPATH": os.path.join(ROOT, "python"), **env})
    return r.returncode, r.stdout


def main():
    missing = _missing_docs()
    ok = _report("docstrings", not missing, f"missing: {missing}" if missing else "")

    doc = cuda_mpc.__doc__
    listed = re.findall(r"^    (\w+)  ", doc.split("\nConstraints\n")[1].split("Here w =")[0], re.M)
    specs = [n for n in cuda_mpc.__all__ if inspect.isclass(getattr(cuda_mpc, n))
             and issubclass(getattr(cuda_mpc, n), cuda_mpc.ConstraintSpec) and n != "ConstraintSpec"]
    ok &= _report("help lists every constraint", sorted(listed) == sorted(specs), f"{len(listed)} of {len(specs)}")

    with open(os.path.join(ROOT, "pyproject.toml")) as f:
        version = re.search(r'^version = "(.+)"', f.read(), re.M).group(1)
    ok &= _report("__version__", cuda_mpc.__version__ == version, cuda_mpc.__version__)

    example = {}
    exec(textwrap.dedent(doc[doc.index("    import cuda_mpc"):doc.index("\nConstraints\n")]), example)
    end = example["plan"].x[-1]
    ok &= _report("example of help(cuda_mpc)", example["stats"]["status"] == "converged" and abs(end[0] - 1.0) < 0.05,
                  f"ends at {end[0]:.3f} m")

    code, out = _run_module()
    print(textwrap.indent(out, "    | "))
    ok &= _report("python -m cuda_mpc", code == 0 and "Ready" in out)
    code, out = _run_module(PATH="")
    ok &= _report("python -m cuda_mpc, empty PATH", code == 1 and "FAILED" in out and "not found" in out, out.strip().splitlines()[-1])

    print("PYTHON_HELP_TEST PASS" if ok else "PYTHON_HELP_TEST FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
