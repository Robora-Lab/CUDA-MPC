#!/usr/bin/env python3
# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/BabakAkbari/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License with Citation Requirement (see LICENSE). Any public work that uses
# this code must cite: B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive
# Control," arXiv:2608.03051, 2026.

"""Build and run the complete cuda_mpc test suite (requires an NVIDIA GPU).

Configures a CMake build with CUDA_MPC_BUILD_TESTS=ON, builds the examples and C++ tests,
then runs everything registered with CTest:
  * C++  : test_layout_paths, test_metric_invariance, test_error_handling
  * Python: test_constraints_and_python.py, test_python_errors.py, the 3 Python examples
  * Examples: verify_examples.py (all 8 C++ examples)
Exits nonzero if any step fails.

Usage: python3 tests/run_all_tests.py [--build-dir build-tests] [--jobs 8] [--skip-python]
                                      [--skip-examples] [--cuda-arch native]
"""

import argparse
import os
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(cmd, cwd=REPO_ROOT):
    print("\n$ " + " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=cwd)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--build-dir", default=os.path.join(REPO_ROOT, "build-tests"))
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--cuda-arch", default=None, help="CMAKE_CUDA_ARCHITECTURES (default: CMake project default)")
    ap.add_argument("--skip-python", action="store_true", help="skip the Python binding tests and examples")
    ap.add_argument("--skip-examples", action="store_true", help="skip running the 8 C++ examples")
    args = ap.parse_args()

    build_dir = os.path.abspath(args.build_dir)
    cfg = ["cmake", "-S", REPO_ROOT, "-B", build_dir, "-DCMAKE_BUILD_TYPE=Release",
           "-DCUDA_MPC_BUILD_TESTS=ON", "-DCUDA_MPC_BUILD_EXAMPLES=ON"]
    if args.cuda_arch:
        cfg.append(f"-DCMAKE_CUDA_ARCHITECTURES={args.cuda_arch}")
    if run(cfg) != 0:
        print("CONFIGURE FAILED")
        return 1
    if run(["cmake", "--build", build_dir, "-j", str(args.jobs)]) != 0:
        print("BUILD FAILED")
        return 1

    excludes = []
    if args.skip_python:
        excludes.append("python_")
    if args.skip_examples:
        excludes.append("verify_examples")
    ctest = ["ctest", "--output-on-failure"]  # run from the build dir (CMake >= 3.18 compatible)
    if excludes:
        ctest += ["-E", "|".join(excludes)]
    rc = run(ctest, cwd=build_dir)
    print("\nALL TESTS PASSED" if rc == 0 else "\nSOME TESTS FAILED")
    return 0 if rc == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
