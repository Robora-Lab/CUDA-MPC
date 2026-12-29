#!/usr/bin/env python3
# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/Robora-Lab/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
# B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
# arXiv:2608.03051, 2026.

"""
cuda_mpc.examples: its help lists every script of python/examples, run() solves an example and
reports a wrong name or a failing script, copy() gives scripts that run on their own, with
their license, and never overwrites, and import cuda_mpc does not load it.
"""
import contextlib
import io
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "python"))
import cuda_mpc

LOADED_WITH_PACKAGE = "cuda_mpc.examples" in sys.modules
from cuda_mpc import examples


def _report(name, ok, detail=""):
    print(f"[{'ok' if ok else 'FAIL'}] {name:<34} {detail}")
    return ok


def _raises(error, fn):
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            fn()
        except error:
            return True
    return False


def main():
    ok = _report("not loaded by import cuda_mpc", not LOADED_WITH_PACKAGE)

    listed = re.findall(r"^    (\w+)  ", examples.__doc__.split("\nExamples\n")[1].split("The first run")[0], re.M)
    scripts = sorted(f[:-len("_py.py")] for f in os.listdir(os.path.join(ROOT, "python", "examples")) if f.endswith("_py.py"))
    ok &= _report("help lists every example", listed == scripts, f"{len(listed)} of {len(scripts)}")

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        examples.run("rocket_landing", animate=False)
    ok &= _report("run", "[py rocket]" in out.getvalue())
    ok &= _report("run: source and citation", "python/examples/rocket_landing_py.py" in out.getvalue() and "arXiv:2608.03051" in out.getvalue())
    ok &= _report("run: unknown name", _raises(ValueError, lambda: examples.run("nope", animate=False)))
    ok &= _report("run: failing script", _raises(RuntimeError, lambda: examples.run("rocket_landing", "--nope", animate=False)))

    with tempfile.TemporaryDirectory() as tmp:
        folder = examples.copy(os.path.join(tmp, "mine"))
        env = {**os.environ, "PYTHONPATH": os.path.join(ROOT, "python")}
        code = subprocess.run([sys.executable, os.path.join(folder, "python", "examples", "rocket_landing_py.py")], env=env).returncode
        ok &= _report("copy: script runs on its own", code == 0)
        files = [os.path.join(d, f) for d, _, names in os.walk(folder) for f in names if f.endswith(".py")]
        noticed = all("Copyright (c) 2026 Babak Akbari and Melissa Greeff" in open(f).read(600) for f in files)
        ok &= _report("copy: license and notices", noticed and os.path.isfile(os.path.join(folder, "LICENSE")), f"{len(files)} files")
        ok &= _report("copy: never overwrites", _raises(FileExistsError, lambda: examples.copy(folder)))

    print("PYTHON_EXAMPLES_TEST PASS" if ok else "PYTHON_EXAMPLES_TEST FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
