// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/BabakAkbari/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License with Citation Requirement (see LICENSE). Any public work that uses
// this code must cite: B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive
// Control," arXiv:2608.03051, 2026.
//
// Single include for the header-only library: the solver, every constraint and all kernels.

#pragma once

#include "common.cuh"
#include "linalg.cuh"
#include "preconditioning.cuh"
#include "constraints/box_constraint.cuh"
#include "constraints/obca_constraint.cuh"
#include "constraints/swarm_constraint.cuh"
#include "constraints/composite_constraint.cuh"
#include "constraints/nonlinear_constraint.cuh"
#include "constraints/complementarity_constraint.cuh"
#include "kernels/trajectory_kernels.cuh"
#include "kernels/linearization_kernels.cuh"
#include "kernels/admm_kernels.cuh"
#include "solver.cuh"

