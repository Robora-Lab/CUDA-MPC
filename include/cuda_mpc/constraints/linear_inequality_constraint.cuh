// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/Robora-Lab/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
// B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
// arXiv:2608.03051, 2026.
//
// LinearInequalitySet: half-spaces A x <= b, each projected exactly on its own consensus copy.

#pragma once

#include "../common.cuh"
#include "../linalg.cuh"

namespace cuda_mpc {

// ============================================
//      LINEAR INEQUALITIES
// ============================================
// Polytopic / Half-Space Linear Inequalities: A * x_phys <= b (N_ROWS inequalities)
//    Allocates COPIES = N_ROWS dedicated consensus slack copies (one per half-space)
//    so every half-space projects in exact closed form in parallel under the ADMM
//    metric R = diag(RhoVec):
//      w <- w - (max(0, a_s^T w - b_r) / (a_s^T R^-1 a_s)) * R^-1 a_s
//    W: width of the rows of A (default NX_BAR); entries past W have zero coefficients. The solver uses
//    it for appended slack/dual inputs, which keep A at the model's own width.
template <typename Model, int N_ROWS, int W = ModelTraits<Model>::NX_BAR>
struct LinearInequalitySet {
    using Traits = ModelTraits<Model>;
    static constexpr int NX_BAR = Traits::NX_BAR;
    static_assert(N_ROWS >= 1, "LinearInequalitySet requires N_ROWS >= 1");
    static_assert(W >= 1 && W <= NX_BAR, "LinearInequalitySet row width W out of range");
    template <typename LM, int, int W2> using Rebind = LinearInequalitySet<LM, N_ROWS, W2>;

    struct Params {
        float A[N_ROWS * W] = {};
        float b[N_ROWS]     = {};

        __host__ void set_row(int r, const std::vector<float>& row_a, float rhs_b) {
            for (int c = 0; c < W; ++c) {
                A[r * W + c] = (c < (int)row_a.size()) ? row_a[c] : 0.0f;
            }
            b[r] = rhs_b;
        }
    };

    // Per row in `data`: active-column bitmask (MASK_WORDS), rhs b, and packed nonzero (a_s, a_s / (rho * denom)).
    // Precomputed once per parameter/cost update in linearize() so project_stage touches neither Params
    // (no local-memory stack spill) nor divisions, and zero columns drop out of consensus via in_copy(j, i, data).
    static constexpr int MASK_WORDS = (W + 31) / 32;
    static constexpr int OFF_B      = MASK_WORDS;
    static constexpr int OFF_AS     = OFF_B + 1;
    static constexpr int OFF_AR     = OFF_AS + W;
    static constexpr int ROW_DATA   = OFF_AR + W;

    static constexpr int  COPIES         = N_ROWS;
    static constexpr int  PAIRS          = 0;
    static constexpr int  DATA_SIZE      = N_ROWS * ROW_DATA;
    static constexpr bool MASKED         = true;
    static constexpr bool TRAJ_DEPENDENT = false;

    __device__ static constexpr bool in_copy(int /*j*/, int /*i*/) { return true; }

    __device__ static bool in_copy(int j, int i, const float* data) {
        if (j < 0 || j >= N_ROWS || i < 0 || i >= W) return false;
        const unsigned word = detail::load_u32(data + j * ROW_DATA + (i >> 5));
        return ((word >> (i & 31)) & 1u) != 0u;
    }

    __device__ static void linearize(
        int, const float*, const float*,
        const SolverVectors<NX_BAR, Traits::NU>* sv,
        const Params& p, float* data
    ) {
        for (int r = 0; r < N_ROWS; ++r) {
            float* row = data + r * ROW_DATA;
            const float* ar = p.A + r * W;
            unsigned mask[MASK_WORDS];
            #pragma unroll
            for (int mw = 0; mw < MASK_WORDS; ++mw) mask[mw] = 0u;

            float denom = 0.0f;
            int nnz = 0;
            for (int c = 0; c < W; ++c) {
                const float a_s = ar[c] * sv->EInvVec[c];
                if (a_s != 0.0f) {
                    const float inv_r = 1.0f / fmaxf(sv->RhoVec[c], 1e-12f);
                    denom += a_s * a_s * inv_r;
                    row[OFF_AS + nnz] = a_s;
                    row[OFF_AR + nnz] = a_s * inv_r;
                    mask[c >> 5] |= (1u << (c & 31));
                    ++nnz;
                }
            }
            if (denom > 1e-12f && nnz > 0) {
                const float inv_d = 1.0f / denom;
                for (int t = 0; t < nnz; ++t) row[OFF_AR + t] *= inv_d;
            } else {
                #pragma unroll
                for (int mw = 0; mw < MASK_WORDS; ++mw) mask[mw] = 0u;
            }
            #pragma unroll
            for (int mw = 0; mw < MASK_WORDS; ++mw) detail::store_u32(row + mw, mask[mw]);
            row[OFF_B] = p.b[r];
        }
    }

    __device__ static float project_elem(
        int, int, float w,
        const SolverVectors<NX_BAR, Traits::NU>*,
        const Params&
    ) { return w; }

    __device__ static void project_stage(
        int j, float* w, const float* data,
        const SolverVectors<NX_BAR, Traits::NU>*,
        const Params&
    ) {
        if (j < 0 || j >= N_ROWS) return;
        detail::project_packed_halfspace<MASK_WORDS>(data + j * ROW_DATA, OFF_B, OFF_AS, OFF_AR, w);
    }

    __host__ __device__ static void pair_members(int, int* a, int* b) { *a = 0; *b = 0; }
    __host__ __device__ static int  pair_of(int, int* partner, float* sign) { *partner = -1; *sign = 0.0f; return -1; }
    __device__ static void project_pairs(float*, const float*, const Params&) {}
};

} // namespace cuda_mpc
