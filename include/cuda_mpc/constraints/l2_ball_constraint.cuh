// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/Robora-Lab/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
// B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
// arXiv:2608.03051, 2026.
//
// L2BallSet: a bound on the Euclidean norm of some entries, ||x[IDX...] - center||_2 <= radius.

#pragma once

#include "../common.cuh"
#include "../linalg.cuh"

namespace cuda_mpc {

// ============================================
//      L2 BALL
// ============================================
// Euclidean L2 Ball (Norm Bound / Keep-In Sphere / Thrust or Speed Cap):
//      || x[IDX...] - center ||_2 <= radius
//    Exact closed-form Euclidean projection when isotropic; exact KKT root-find if weights differ.
template <typename Model, int... IDX>
struct L2BallSet {
    using Traits = ModelTraits<Model>;
    static constexpr int DIM = sizeof...(IDX);
    static_assert(DIM >= 1, "L2BallSet requires at least one variable index");
    static_assert(((IDX >= 0 && IDX < Traits::NX_BAR) && ...), "L2BallSet index out of range");
    template <typename LM, int, int> using Rebind = L2BallSet<LM, IDX...>;

    struct Params {
        float radius = 1.0f;
        float center[DIM] = {};
    };

    static constexpr int  COPIES    = 1;
    static constexpr int  PAIRS     = 0;
    static constexpr int  DATA_SIZE = 0;
    static constexpr bool MASKED    = true;

    __device__ static constexpr bool in_copy(int /*j*/, int i) {
        return ((i == IDX) || ...);
    }

    __device__ static void linearize(
        int, const float*, const float*,
        const SolverVectors<Traits::NX_BAR, Traits::NU>*,
        const Params&, float*
    ) {}

    __device__ static float project_elem(
        int, int, float w,
        const SolverVectors<Traits::NX_BAR, Traits::NU>*,
        const Params&
    ) { return w; }

    __device__ static void project_stage(
        int /*j*/, float* w, const float*,
        const SolverVectors<Traits::NX_BAR, Traits::NU>* sv,
        const Params& p
    ) {
        constexpr int idxs[DIM] = {IDX...};
        float d[DIM];
        float wt[DIM];
        float norm2 = 0.0f;
        bool isotropic = true;
        const float wt0 = fmaxf(sv->RhoVec[idxs[0]], 1e-12f) * sv->EVec[idxs[0]] * sv->EVec[idxs[0]];

        #pragma unroll
        for (int k = 0; k < DIM; ++k) {
            d[k] = w[idxs[k]] * sv->EInvVec[idxs[k]] - p.center[k];
            wt[k] = fmaxf(sv->RhoVec[idxs[k]], 1e-12f) * sv->EVec[idxs[k]] * sv->EVec[idxs[k]];
            if (fabsf(wt[k] - wt0) > 1e-4f * fmaxf(wt0, wt[k])) isotropic = false; // relative: weights rho*E^2 can be << 1
            norm2 += d[k] * d[k];
        }
        const float r2 = p.radius * p.radius;
        if (norm2 <= r2 || norm2 < 1e-24f) return;

        if constexpr (DIM == 1) {
            w[idxs[0]] = (p.center[0] + ((d[0] >= 0.0f) ? p.radius : -p.radius)) * sv->EVec[idxs[0]];
        } else if (isotropic) {
            // Exact closed-form Euclidean projection
            const float scale = p.radius / sqrtf(norm2);
            #pragma unroll
            for (int k = 0; k < DIM; ++k) {
                w[idxs[k]] = (p.center[k] + d[k] * scale) * sv->EVec[idxs[k]];
            }
        } else {
            // Exact weighted KKT projection: x_k = wt_k * d_k / (wt_k + lam), sum x_k^2 = R^2
            float lam = 0.0f;
            for (int it = 0; it < 8; ++it) {
                float f = -r2, df = 0.0f;
                #pragma unroll
                for (int k = 0; k < DIM; ++k) {
                    float denom = wt[k] + lam;
                    float xk = (wt[k] * d[k]) / denom;
                    f  += xk * xk;
                    df -= 2.0f * (xk * xk) / denom;
                }
                if (fabsf(f) < 1e-6f * r2 || df >= -1e-20f) break;
                lam = fmaxf(0.0f, lam - f / df);
            }
            #pragma unroll
            for (int k = 0; k < DIM; ++k) {
                float xk = (wt[k] * d[k]) / (wt[k] + lam);
                w[idxs[k]] = (p.center[k] + xk) * sv->EVec[idxs[k]];
            }
        }
    }

    __host__ __device__ static void pair_members(int, int* a, int* b) { *a = 0; *b = 0; }
    __host__ __device__ static int  pair_of(int, int* partner, float* sign) { *partner = -1; *sign = 0.0f; return -1; }
    __device__ static void project_pairs(float*, const float*, const Params&) {}
};

} // namespace cuda_mpc
