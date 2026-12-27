#!/usr/bin/env python3
# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/BabakAkbari/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License with Citation Requirement (see LICENSE). Any public work that uses
# this code must cite: B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive
# Control," arXiv:2608.03051, 2026.

"""Animation for the truck_parking example: the truck's animation, with the loading bay's obstacles.
Takes the same arguments as examples/truck/animate.py; the ones given here override its defaults."""

import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
defaults = [
    "--name", "truck_parking",
    "--title", "CUDA MPC: Truck + Trailer Reverse Parking",
    "--log-dir", "logs/truck_parking",
    "--output", "media/truck_parking.gif",
    "--config", os.path.join(HERE, "config.yaml"),
]
sys.argv = [sys.argv[0]] + defaults + sys.argv[1:]  # argparse keeps the last value given
runpy.run_path(os.path.join(HERE, "..", "truck", "animate.py"), run_name="__main__")
