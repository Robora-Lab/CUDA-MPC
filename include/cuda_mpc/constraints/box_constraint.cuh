// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/Robora-Lab/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
// B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
// arXiv:2608.03051, 2026.
//
// Elementwise bounds on states and inputs: BoxConstraint on its own (no consensus copies, so the ADMM
// kernel compiles all consensus logic away), BoxSet as a member of a CompositeConstraint (one copy).

#pragma once

#include "../common.cuh"

namespace cuda_mpc {

// ============================================
//      BOX CONSTRAINT (ZERO-OVERHEAD DEFAULT)
// ============================================
// Simple elementwise bounds XMin[i] <= z[i] <= XMax[i], from its BoxParams.
// With COPIES = 0, the ADMM kernel compiles away all consensus buffers and logic.
template <typename Model,
          typename P = BoxParams<ModelTraits<Model>::NX, ModelTraits<Model>::NU,
                                 ModelTraits<Model>::NU_CTRL, ModelTraits<Model>::N_GLOBAL,
                                 ModelTraits<Model>::N_AUX>>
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

// ============================================
//      BOX AS A MEMBER OF A COMPOSITE
// ============================================
// Elementwise box bounds: XMin[i] <= z[i] <= XMax[i]
// The bounds are its BoxParams (host only). Next to a constraint that enforces the box itself
// (OBCA, swarm) it is merged into that one's box, not projected a second time.
template <typename Model,
          typename P = BoxParams<ModelTraits<Model>::NX, ModelTraits<Model>::NU,
                                 ModelTraits<Model>::NU_CTRL, ModelTraits<Model>::N_GLOBAL,
                                 ModelTraits<Model>::N_AUX>>
struct BoxSet {
    using Traits = ModelTraits<Model>;
    using Params = P;
    template <typename LM, int, int> using Rebind = BoxSet<LM, P>;
    template <typename Q> using WithParams = BoxSet<Model, Q>;
    static constexpr bool IS_BOX = true;

    static constexpr int  COPIES            = 1;
    static constexpr int  PAIRS             = 0;
    static constexpr int  DATA_SIZE         = 0;
    static constexpr bool MASKED            = false;
    static constexpr bool HAS_STAGE_PROJECT = false;

    __device__ static constexpr bool in_copy(int /*j*/, int /*i*/) { return true; }

    __device__ static void linearize(
        int, const float*, const float*,
        const SolverVectors<Traits::NX_BAR, Traits::NU>*,
        const Params&, float*
    ) {}

    __device__ static float project_elem(
        int /*j*/, int i, float w,
        const SolverVectors<Traits::NX_BAR, Traits::NU>* sv,
        const Params&
    ) {
        return fmaxf(sv->XMin[i], fminf(sv->XMax[i], w));
    }

    // Node-aware form used by the solver: honours per-node box bounds (set_stage_constraint_params)
    __device__ static float project_elem(
        int /*j*/, int i, int node, float w,
        const SolverVectors<Traits::NX_BAR, Traits::NU>* sv,
        const Params&
    ) {
        return clamp_to_bounds(sv, node, i, w);
    }

    __device__ static void project_stage(
        int, float*, const float*,
        const SolverVectors<Traits::NX_BAR, Traits::NU>*,
        const Params&
    ) {}

    __host__ __device__ static void pair_members(int, int* a, int* b) { *a = 0; *b = 0; }
    __host__ __device__ static int  pair_of(int, int* partner, float* sign) { *partner = -1; *sign = 0.0f; return -1; }
    __device__ static void project_pairs(float*, const float*, const Params&) {}
};

} // namespace cuda_mpc

