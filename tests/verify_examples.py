#!/usr/bin/env python3
# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/BabakAkbari/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License with Citation Requirement (see LICENSE). Any public work that uses
# this code must cite: B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive
# Control," arXiv:2608.03051, 2026.

"""Run and verify all 9 standalone cuda_mpc examples on GPU.

Usage: python3 tests/verify_examples.py [--build-dir build] [--log-dir <build-dir>/test_logs]
"""

import argparse
import csv
import math
import os
import statistics
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN_DIR = os.path.join(REPO_ROOT, "build", "examples")
LOG_ROOT = os.path.join(REPO_ROOT, "build", "test_logs")

EXAMPLES = [
    ("pendulum",    "examples/pendulum/config.yaml",    "pendulum_log.csv",    500),
    ("cartpole",    "examples/cartpole/config.yaml",    "cartpole_log.csv",    600),
    ("truck",       "examples/truck/config.yaml",       "truck_log.csv",       550),
    ("truck_parking", "examples/truck_parking/config.yaml", "truck_parking_log.csv", 400),
    ("quadpend",    "examples/quadpend/config.yaml",    "quadpend_log.csv",    300),
    ("car_parking", "examples/car_parking/config.yaml", "car_parking_log.csv", 150),
    ("swarm",       "examples/swarm/config.yaml",       "swarm_log.csv",       100),
    ("rocket",      "examples/rocket/config.yaml",      "rocket_log.csv",      120),
]

def check_example(name, cfg_rel, csv_name, steps):
    exe = os.path.join(BIN_DIR, f"example_{name}")
    cfg = os.path.join(REPO_ROOT, cfg_rel)
    ldir = os.path.join(LOG_ROOT, name)
    os.makedirs(ldir, exist_ok=True)

    proc = subprocess.run(
        [exe, "--config", cfg, "--log-dir", ldir, "--steps", str(steps)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=180,
    )
    if proc.returncode != 0:
        print(f"[FAIL] {name}: exit code {proc.returncode}\n{proc.stdout}")
        return None

    csv_path = os.path.join(ldir, csv_name)
    with open(csv_path, "r") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != steps:
        print(f"[FAIL] {name}: expected {steps} rows, got {len(rows)}")
        return None

    nans = sum(1 for r in rows for v in r.values() if "nan" in v.lower() or "inf" in v.lower())
    if nans > 0:
        print(f"[FAIL] {name}: found {nans} NaN/Inf values")
        return None

    ms = [float(r["solve_ms"]) for r in rows[1:]]
    med_ms = statistics.median(ms)
    med_hz = 1000.0 / med_ms
    end = rows[-1]
    print(proc.stdout.strip())
    return {"name": name, "steps": steps, "med_ms": med_ms, "med_hz": med_hz, "end": end, "rows": rows}

def main():
    global BIN_DIR, LOG_ROOT
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--build-dir", default=os.path.join(REPO_ROOT, "build"),
                    help="CMake build directory containing examples/example_* (default: build)")
    ap.add_argument("--log-dir", default=None, help="CSV log output directory (default: <build-dir>/test_logs)")
    args = ap.parse_args()
    build_dir = os.path.abspath(args.build_dir)
    BIN_DIR = os.path.join(build_dir, "examples")
    LOG_ROOT = os.path.abspath(args.log_dir) if args.log_dir else os.path.join(build_dir, "test_logs")
    os.makedirs(LOG_ROOT, exist_ok=True)
    results = []
    ok = True
    for name, cfg_rel, csv_name, steps in EXAMPLES:
        res = check_example(name, cfg_rel, csv_name, steps)
        if res is None:
            ok = False
        else:
            results.append(res)

    print("\n" + "=" * 78)
    print(f"{'Example':<14} | {'Steps':>5} | {'Median ms':>10} | {'Freq (Hz)':>10} | {'Final State / Metric'}")
    print("-" * 78)
    for r in results:
        e = r["end"]
        name = r["name"]
        if name == "pendulum":
            summary = f"theta={float(e['theta']):.3f}, omega={float(e['omega']):.3f}"
        elif name == "cartpole":
            summary = f"x={float(e['x']):.3f}, theta={float(e['theta']):.3f}"
        elif name == "truck":
            summary = f"x3={float(e['x3']):.2f}, y3={float(e['y3']):.2f}, th3={float(e['theta3']):.2f}"
        elif name == "truck_parking":
            clr = min(min(float(row["clearance_trailer"]), float(row["clearance_cab"])) for row in r["rows"])
            summary = f"x3={float(e['x3']):.2f}, y3={float(e['y3']):.2f}, th3={float(e['theta3']):.2f}, min_clr={clr:.3f}m"
        elif name == "quadpend":
            summary = f"z={float(e['z']):.3f}, rx={float(e['rx']):.4f}, ry={float(e['ry']):.4f}"
        elif name == "car_parking":
            summary = f"x={float(e['x']):.3f}, y={float(e['y']):.3f}, th={float(e['theta']):.3f}"
        elif name == "swarm":
            min_sep = min(float(row["min_sep"]) for row in r["rows"])
            summary = f"goal_err={float(e['mean_goal_err']):.3f}m, min_sep={min_sep:.3f}m"
        elif name == "rocket":
            summary = f"pos=({float(e['px']):.2f},{float(e['py']):.2f},{float(e['pz']):.2f}), vz={float(e['vz']):.2f}"
        else:
            summary = ""
        print(f"{name:<14} | {r['steps']:5d} | {r['med_ms']:10.3f} | {r['med_hz']:10.1f} | {summary}")
    print("=" * 78)

    if ok and len(results) == len(EXAMPLES):
        print(f"ALL {len(EXAMPLES)} EXAMPLES PASSED!")
        sys.exit(0)
    sys.exit(1)

if __name__ == "__main__":
    main()

