// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/Robora-Lab/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
// B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
// arXiv:2608.03051, 2026.
//
// Single include for the header-only library: the solver, every constraint and all kernels.

#pragma once

#include "common.cuh"
#include "linalg.cuh"
#include "preconditioning.cuh"
#include "constraints/box_constraint.cuh"
#include "constraints/linear_inequality_constraint.cuh"
#include "constraints/affine_equality_constraint.cuh"
#include "constraints/l2_ball_constraint.cuh"
#include "constraints/second_order_cone_constraint.cuh"
#include "constraints/nonlinear_constraint.cuh"
#include "constraints/complementarity_constraint.cuh"
#include "constraints/obca_constraint.cuh"
#include "constraints/swarm_constraint.cuh"
#include "constraints/composite_constraint.cuh"
#include "cost.cuh"
#include "neural.cuh"
#include "kernels/trajectory_kernels.cuh"
#include "kernels/linearization_kernels.cuh"
#include "kernels/admm_kernels.cuh"
#include "kernels/branch_kernels.cuh"
#include "kernels/device_io_kernels.cuh"
#include "solver.cuh"

