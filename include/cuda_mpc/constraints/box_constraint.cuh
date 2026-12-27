// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/BabakAkbari/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License with Citation Requirement (see LICENSE). Any public work that uses
// this code must cite: B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive
// Control," arXiv:2608.03051, 2026.
//
// BoxConstraint: elementwise bounds on states and inputs. It needs no consensus copies, so the ADMM
// kernel compiles all consensus logic away when it is the only constraint.

#pragma once

#include "../common.cuh"

namespace cuda_mpc {

// ============================================
//      BOX CONSTRAINT (ZERO-OVERHEAD DEFAULT)
// ============================================
// Simple elementwise bounds XMin[i] <= z[i] <= XMax[i], from its BoxParams.
// With COPIES = 0, the ADMM kernel compiles away all consensus buffers and logic.
template <typename Model, typename P = BoxParams<ModelTraits<Model>::NX, ModelTraits<Model>::NU>>
struct BoxConstraint {
    using Traits = ModelTraits<Model>;
    using Params = P; // the bounds (host only)
    template <typename LM, int, int> using Rebind = BoxConstraint<LM, P>;
    template <typename Q> using WithParams = BoxConstraint<Model, Q>;
    static constexpr bool IS_BOX = true;

    static constexpr int  COPIES    = 0;
    static constexpr int  PAIRS     = 0;
    static constexpr int  DATA_SIZE = 0;
    static constexpr bool MASKED    = false;

    __device__ static constexpr bool in_copy(int /*j*/, int /*i*/) { return false; }

    __device__ static void linearize(
        int /*k*/, const float* /*w*/, const float* /*wp*/,
        const SolverVectors<Traits::NX_BAR, Traits::NU>* /*sv*/,
        const Params& /*p*/, float* /*data*/
    ) {}

    __device__ static float project_elem(
        int /*j*/, int i, float w,
        const SolverVectors<Traits::NX_BAR, Traits::NU>* sv,
        const Params& /*p*/
    ) {
        return fmaxf(sv->XMin[i], fminf(sv->XMax[i], w));
    }

    // Node-aware form used by the solver: honours per-node box bounds (set_stage_constraint_params)
    __device__ static float project_elem(
        int /*j*/, int i, int node, float w,
        const SolverVectors<Traits::NX_BAR, Traits::NU>* sv,
        const Params& /*p*/
    ) {
        return clamp_to_bounds(sv, node, i, w);
    }

    __device__ static void project_stage(
        int /*j*/, float* /*w*/, const float* /*data*/,
        const SolverVectors<Traits::NX_BAR, Traits::NU>* /*sv*/,
        const Params& /*p*/
    ) {}

    __host__ __device__ static void pair_members(int /*p*/, int* a, int* b) { *a = 0; *b = 0; }
    __host__ __device__ static int  pair_of(int /*i*/, int* partner, float* sign) { *partner = -1; *sign = 0.0f; return -1; }
    __device__ static void project_pairs(float* /*s*/, const float* /*data*/, const Params& /*p*/) {}
};

} // namespace cuda_mpc

