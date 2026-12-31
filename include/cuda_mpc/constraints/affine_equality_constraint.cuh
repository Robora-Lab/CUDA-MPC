// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/Robora-Lab/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
// B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
// arXiv:2608.03051, 2026.
//
// AffineEqualitySet: linear equalities C x = d, projected exactly onto all rows together.

#pragma once

#include "../common.cuh"
#include "../linalg.cuh"

namespace cuda_mpc {

// ============================================
//      AFFINE EQUALITIES
// ============================================
// Affine Equality Subspace: C * x_phys = d (N_ROWS linear equalities)
//    Exact closed-form projection under the ADMM metric R = diag(RhoVec):
//      w <- w - R^-1 C_s^T (C_s R^-1 C_s^T)^-1 (C_s w - d)
//    W: width of the rows of C (default NX_BAR), as for LinearInequalitySet.
template <typename Model, int N_ROWS, int W = ModelTraits<Model>::NX_BAR>
struct AffineEqualitySet {
    using Traits = ModelTraits<Model>;
    static constexpr int NX_BAR = Traits::NX_BAR;
    static_assert(N_ROWS >= 1, "AffineEqualitySet requires N_ROWS >= 1");
    static_assert(W >= 1 && W <= NX_BAR, "AffineEqualitySet row width W out of range");
    template <typename LM, int, int W2> using Rebind = AffineEqualitySet<LM, N_ROWS, W2>;

    struct Params {
        float C[N_ROWS * W] = {};
        float d[N_ROWS]     = {};

        __host__ void set_row(int r, const std::vector<float>& row_c, float rhs_d) {
            for (int c = 0; c < W; ++c) {
                C[r * W + c] = (c < (int)row_c.size()) ? row_c[c] : 0.0f;
            }
            d[r] = rhs_d;
        }
    };

    // Cached in `data` once per parameter/cost update: active-column bitmask (MASK_WORDS), n_act,
    // active column indices (W), precomputed 1/rho (W), rhs d (N_ROWS),
    // G^-1 = (C_s R^-1 C_s^T)^-1 (N_ROWS^2), and compact column-major scaled matrix C_col (n_act x N_ROWS).
    static constexpr int MASK_WORDS = (W + 31) / 32;
    static constexpr int OFF_NACT   = MASK_WORDS;
    static constexpr int OFF_COL    = OFF_NACT + 1;
    static constexpr int OFF_INVRHO = OFF_COL + W;
    static constexpr int OFF_D      = OFF_INVRHO + W;
    static constexpr int OFF_GINV   = OFF_D + N_ROWS;
    static constexpr int OFF_CCOL   = OFF_GINV + N_ROWS * N_ROWS;

    static constexpr int  COPIES           = 1;
    static constexpr int  PAIRS            = 0;
    static constexpr int  DATA_SIZE        = OFF_CCOL + W * N_ROWS;
    static constexpr bool MASKED           = true;
    static constexpr bool TRAJ_DEPENDENT   = false;
    static constexpr bool HAS_WARP_PROJECT = true;

    __device__ static constexpr bool in_copy(int /*j*/, int /*i*/) { return true; }

    __device__ static bool in_copy(int /*j*/, int i, const float* data) {
        if (i < 0 || i >= W) return false;
        const unsigned word = detail::load_u32(data + (i >> 5));
        return ((word >> (i & 31)) & 1u) != 0u;
    }

    __device__ static void linearize(
        int, const float*, const float*,
        const SolverVectors<NX_BAR, Traits::NU>* sv,
        const Params& p, float* data
    ) {
        unsigned mask[MASK_WORDS];
        #pragma unroll
        for (int mw = 0; mw < MASK_WORDS; ++mw) mask[mw] = 0u;

        int n_act = 0;
        for (int c = 0; c < W; ++c) {
            bool nz = false;
            for (int r = 0; r < N_ROWS; ++r) {
                if (p.C[r * W + c] != 0.0f) { nz = true; break; }
            }
            if (nz) {
                detail::store_i32(data + OFF_COL + n_act, c);
                mask[c >> 5] |= (1u << (c & 31));
                ++n_act;
            }
        }
        #pragma unroll
        for (int mw = 0; mw < MASK_WORDS; ++mw) detail::store_u32(data + mw, mask[mw]);
        detail::store_i32(data + OFF_NACT, n_act);
        for (int r = 0; r < N_ROWS; ++r) data[OFF_D + r] = p.d[r];
        if (n_act == 0) return;

        float* Ccol   = data + OFF_CCOL;
        float* invrho = data + OFF_INVRHO;
        for (int t = 0; t < n_act; ++t) {
            const int col = detail::load_i32(data + OFF_COL + t);
            const float ei = sv->EInvVec[col];
            invrho[t] = __fdiv_rn(1.0f, fmaxf(sv->RhoVec[col], 1e-12f));
            for (int r = 0; r < N_ROWS; ++r) Ccol[t * N_ROWS + r] = p.C[r * W + col] * ei;
        }
        float G[N_ROWS * N_ROWS];
        for (int r = 0; r < N_ROWS; ++r) {
            for (int q = r; q < N_ROWS; ++q) G[r * N_ROWS + q] = (r == q) ? 1e-8f : 0.0f;
        }
        for (int t = 0; t < n_act; ++t) {
            const float ir = invrho[t];
            const float* cc = Ccol + t * N_ROWS;
            for (int r = 0; r < N_ROWS; ++r) {
                const float cr = cc[r];
                if (cr == 0.0f) continue;
                const float cr_ir = cr * ir;
                for (int q = r; q < N_ROWS; ++q) G[r * N_ROWS + q] += cr_ir * cc[q];
            }
        }
        for (int r = 0; r < N_ROWS; ++r) {
            for (int q = r + 1; q < N_ROWS; ++q) G[q * N_ROWS + r] = G[r * N_ROWS + q];
        }
        spd_inverse<N_ROWS>(G, data + OFF_GINV);
    }

    __device__ static float project_elem(
        int, int, float w,
        const SolverVectors<NX_BAR, Traits::NU>*,
        const Params&
    ) { return w; }

    __device__ static void project_stage(
        int /*j*/, float* w, const float* data,
        const SolverVectors<NX_BAR, Traits::NU>*,
        const Params&
    ) {
        detail::project_affine_subspace<N_ROWS>(
            w, detail::load_i32(data + OFF_NACT),
            data + OFF_COL, data + OFF_INVRHO, data + OFF_D, data + OFF_GINV, data + OFF_CCOL
        );
    }

    __device__ static void project_stage_warp(
        int /*j*/, float* w, const float* data,
        const SolverVectors<NX_BAR, Traits::NU>*,
        const Params&, int sub_lane, int G, unsigned group_mask
    ) {
        detail::project_affine_subspace_warp<N_ROWS>(
            w, detail::load_i32(data + OFF_NACT),
            data + OFF_COL, data + OFF_INVRHO, data + OFF_D, data + OFF_GINV, data + OFF_CCOL,
            sub_lane, G, group_mask
        );
    }

    __host__ __device__ static void pair_members(int, int* a, int* b) { *a = 0; *b = 0; }
    __host__ __device__ static int  pair_of(int, int* partner, float* sign) { *partner = -1; *sign = 0.0f; return -1; }
    __device__ static void project_pairs(float*, const float*, const Params&) {}
};

} // namespace cuda_mpc
