#!/usr/bin/env python3
# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/BabakAkbari/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License with Citation Requirement (see LICENSE). Any public work that uses
# this code must cite: B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive
# Control," arXiv:2608.03051, 2026.

"""Run all 8 C++ CUDA MPC examples and render animated GIFs into media/."""

import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

EXAMPLES = [
    ("pendulum",    500, False),
    ("cartpole",    600, False),
    ("truck",       550, False),
    ("truck_parking", 400, True),
    ("quadpend",    300, False),
    ("car_parking", 150, True),
    ("swarm",       100, False),
    ("rocket",      120, True),
]


def run_cmd(cmd):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main():
    p = argparse.ArgumentParser(description="Run CUDA MPC examples and generate animation GIFs")
    p.add_argument("--build-dir", default="build", help="CMake build directory")
    p.add_argument("--log-dir", default="logs", help="Base log directory")
    p.add_argument("--media-dir", default="media", help="Output GIF directory")
    p.add_argument("--only", nargs="*", help="Subset of example names to run")
    p.add_argument("--skip-sim", action="store_true", help="Skip running binaries and only re-render GIFs")
    args = p.parse_args()

    selected = set(args.only) if args.only else {e[0] for e in EXAMPLES}
    os.makedirs(os.path.join(ROOT, args.media_dir), exist_ok=True)

    for name, steps, needs_cfg in EXAMPLES:
        if name not in selected:
            continue
        exe = os.path.join(args.build_dir, "examples", f"example_{name}")
        cfg = os.path.join("examples", name, "config.yaml")
        ldir = os.path.join(args.log_dir, name)
        gif = os.path.join(args.media_dir, f"{name}.gif")
        script = os.path.join("examples", name, "animate.py")

        if not args.skip_sim:
            run_cmd([exe, "--config", cfg, "--log-dir", ldir, "--steps", str(steps)])

        anim_cmd = [sys.executable, script, "--log-dir", ldir, "--output", gif]
        if needs_cfg:
            anim_cmd += ["--config", cfg]
        run_cmd(anim_cmd)

    print("\nAll requested examples simulated and animated successfully.")


if __name__ == "__main__":
    main()

