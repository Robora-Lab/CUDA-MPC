# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/Robora-Lab/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
# B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
# arXiv:2608.03051, 2026.

"""Python bindings for cuda_mpc: header-only GPU Model Predictive Control."""

from . import models
from .compiler import MPCSolver, SolverOptions, compile_solver
from .constraints import (
    ConstraintSpec,
    Box,
    LinearInequality,
    AffineEquality,
    L2Ball,
    SecondOrderCone,
    AffineSecondOrderCone,
    NonlinearInequality,
    NonlinearEquality,
    OBCA,
    OBCA3D,
    SwarmCollision,
    Complementarity,
    AffineComplementarity,
    SwitchComplementarity,
    VanishingQuadratic,
)
from .models import ModelSpec

__all__ = [
    "MPCSolver",
    "ModelSpec",
    "SolverOptions",
    "compile_solver",
    "models",
    "ConstraintSpec",
    "Box",
    "LinearInequality",
    "AffineEquality",
    "L2Ball",
    "SecondOrderCone",
    "AffineSecondOrderCone",
    "NonlinearInequality",
    "NonlinearEquality",
    "OBCA",
    "OBCA3D",
    "SwarmCollision",
    "Complementarity",
    "AffineComplementarity",
    "SwitchComplementarity",
    "VanishingQuadratic",
]
