// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/Robora-Lab/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
// B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
// arXiv:2608.03051, 2026.
//
// Small dense linear algebra for the kernels: in-register and warp-cooperative Cholesky inverses of
// SPD matrices, warp reductions, and host double-precision helpers.

#pragma once

#include <cuda_runtime.h>
#include <cmath>
#include <vector>
#include <algorithm>

#include "common.cuh"

namespace cuda_mpc {

// ============================================
//      DEVICE LINEAR ALGEBRA HELPERS
// ============================================

// In-register Cholesky inverse of a small SPD matrix (row-major n x n)
template <int n>
__device__ __forceinline__ void spd_inverse(const float* H, float* Hinv) {
    float L[n * n];
    float Li[n * n];

    #pragma unroll
    for (int i = 0; i < n * n; ++i) {
        L[i] = 0.0f;
        Li[i] = 0.0f;
    }

    #pragma unroll
    for (int j = 0; j < n; ++j) {
        float d = H[j * n + j];
        #pragma unroll
        for (int p = 0; p < j; ++p) d -= L[j * n + p] * L[j * n + p];
        float ljj = sqrtf(fmaxf(d, 1e-30f));
        L[j * n + j] = ljj;
        float inv = 1.0f / ljj;

        #pragma unroll
        for (int i = j + 1; i < n; ++i) {
            float sum = H[i * n + j];
            #pragma unroll
            for (int p = 0; p < j; ++p) sum -= L[i * n + p] * L[j * n + p];
            L[i * n + j] = sum * inv;
        }
    }

    #pragma unroll
    for (int j = 0; j < n; ++j) {
        Li[j * n + j] = 1.0f / L[j * n + j];
        #pragma unroll
        for (int i = j + 1; i < n; ++i) {
            float sum = 0.0f;
            #pragma unroll
            for (int p = j; p < i; ++p) sum -= L[i * n + p] * Li[p * n + j];
            Li[i * n + j] = sum / L[i * n + i];
        }
    }

    #pragma unroll
    for (int r = 0; r < n; ++r) {
        #pragma unroll
        for (int c = 0; c < n; ++c) {
            float sum = 0.0f;
            #pragma unroll
            for (int p = 0; p < n; ++p) {
                if (p >= r && p >= c) sum += Li[p * n + r] * Li[p * n + c];
            }
            Hinv[r * n + c] = sum;
        }
    }
}

// Parallel warp-cooperative Cholesky inverse in shared memory (zero stack spill for any n).
// Reads symmetric SPD matrix from H (n x n), uses scratch L (n x n), Li (n x n), piv (1),
// and writes H^-1 into out (may alias H).
__device__ __forceinline__ void warp_spd_inverse(
    const float* H, float* L, float* Li, float* piv, float* out, int n, int lane
) {
    for (int i = lane; i < n * n; i += 32) {
        L[i]  = 0.0f;
        Li[i] = 0.0f;
    }
    __syncwarp();

    for (int j = 0; j < n; ++j) {
        if (lane == 0) {
            float d = H[j * n + j];
            for (int p = 0; p < j; ++p) d -= L[j * n + p] * L[j * n + p];
            float ljj = sqrtf(fmaxf(d, 1e-30f));
            L[j * n + j] = ljj;
            piv[0] = 1.0f / ljj;
        }
        __syncwarp();
        for (int i = j + 1 + lane; i < n; i += 32) {
            float sum = H[i * n + j];
            for (int p = 0; p < j; ++p) sum -= L[i * n + p] * L[j * n + p];
            L[i * n + j] = sum * piv[0];
        }
        __syncwarp();
    }

    for (int j = lane; j < n; j += 32) {
        Li[j * n + j] = 1.0f / L[j * n + j];
        for (int i = j + 1; i < n; ++i) {
            float sum = 0.0f;
            for (int p = j; p < i; ++p) sum -= L[i * n + p] * Li[p * n + j];
            Li[i * n + j] = sum / L[i * n + i];
        }
    }
    __syncwarp();

    for (int r = lane; r < n; r += 32) {
        for (int c = 0; c < n; ++c) {
            float sum = 0.0f;
            for (int p = (r > c ? r : c); p < n; ++p) {
                sum += Li[p * n + r] * Li[p * n + c];
            }
            out[r * n + c] = sum;
        }
    }
    __syncwarp();
}

// Partial-warp-safe sum reduction
__device__ __forceinline__ float warp_reduce_sum(float val) {
    int lane  = threadIdx.x & 31;
    int width = min(32, (int)blockDim.x - (int)(threadIdx.x & ~31u));
    unsigned mask = (width >= 32) ? 0xffffffffu : ((1u << width) - 1u);

    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        float other = __shfl_down_sync(mask, val, offset);
        if (lane + offset < width) val += other;
    }
    return val;
}

namespace detail {

// Exact R^-1-weighted half-space projection from bitmask + packed (a_s, a_r).
// HasDenom = false: a_r = a_s / (rho * denom), scale = viol (LinearInequalitySet).
// HasDenom = true:  a_r = a_s / rho, scale = viol / row[off_b + 1] (NonlinearInequalitySet).
template <int MASK_WORDS, bool HasDenom = false>
__device__ __forceinline__ void project_packed_halfspace(
    const float* row, int off_b, int off_as, int off_ar, float* w
) {
    const float* as = row + off_as;
    const float* ar = row + off_ar;
    float aw = 0.0f;
    int t = 0;
    #pragma unroll
    for (int mw = 0; mw < MASK_WORDS; ++mw) {
        unsigned m = load_u32(row + mw);
        while (m) {
            const int c = (mw << 5) + (__ffs(m) - 1);
            aw += as[t++] * w[c];
            m &= m - 1u;
        }
    }
    if (t == 0) return;
    const float viol = aw - row[off_b];
    if (viol > 0.0f) {
        const float scale = HasDenom ? (viol / row[off_b + 1]) : viol;
        t = 0;
        #pragma unroll
        for (int mw = 0; mw < MASK_WORDS; ++mw) {
            unsigned m = load_u32(row + mw);
            while (m) {
                const int c = (mw << 5) + (__ffs(m) - 1);
                w[c] -= scale * ar[t++];
                m &= m - 1u;
            }
        }
    }
}

// Exact R^-1-weighted affine subspace projection (single thread):
//   w <- w - R^-1 A^T G^-1 (A w - rhs),  with G^-1 = (A R^-1 A^T)^-1 and column-major Acol (n_act x ROWS).
template <int ROWS>
__device__ __forceinline__ void project_affine_subspace(
    float* w, int n_act,
    const float* col, const float* invrho,
    const float* rhs, const float* Ginv, const float* Acol
) {
    if (n_act <= 0) return;
    float res[ROWS], lam[ROWS];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) res[r] = -rhs[r];
    for (int t = 0; t < n_act; ++t) {
        const float wc = w[load_i32(col + t)];
        const float* ac = Acol + t * ROWS;
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) res[r] += ac[r] * wc;
    }
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        float s = 0.0f;
        #pragma unroll
        for (int q = 0; q < ROWS; ++q) s += Ginv[r * ROWS + q] * res[q];
        lam[r] = s;
    }
    for (int t = 0; t < n_act; ++t) {
        const int c = load_i32(col + t);
        const float* ac = Acol + t * ROWS;
        float corr = 0.0f;
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) corr += ac[r] * lam[r];
        w[c] -= corr * invrho[t];
    }
}

// Sub-warp partition of a warp's active lanes into power-of-two G-lane groups (one per stage kl).
struct SubwarpGroup {
    int      G;
    int      num_groups;
    int      group;
    int      sub_lane;
    unsigned mask;

    __device__ __forceinline__ static SubwarpGroup make(int w_lanes, int N_L, int lane) {
        int g = 1;
        while ((g << 1) <= w_lanes && (g << 1) * N_L <= w_lanes) g <<= 1;
        const unsigned m = (g == 32) ? 0xffffffffu : (((1u << g) - 1u) << (lane & ~(g - 1)));
        return {g, w_lanes / g, lane / g, lane & (g - 1), m};
    }
};

// Sub-warp-cooperative affine subspace projection across G (power of 2) lanes of a warp.
// Bit-identical accumulation order to project_affine_subspace: splits rows across G lanes
// (up to 2 rows/lane for ROWS <= 2*G, falling back to 1-lane for larger ROWS) and active
// columns across G lanes for the final write-back.
template <int ROWS>
__device__ __forceinline__ void project_affine_subspace_warp(
    float* w, int n_act,
    const float* col, const float* invrho,
    const float* rhs, const float* Ginv, const float* Acol,
    int sub_lane, int G, unsigned group_mask
) {
    if (G <= 1 || ROWS > 2 * G) {
        if (sub_lane == 0) project_affine_subspace<ROWS>(w, n_act, col, invrho, rhs, Ginv, Acol);
        return;
    }
    if (n_act <= 0) return;

    const int r0 = sub_lane;
    const int r1 = sub_lane + G;
    float my_res0 = (r0 < ROWS) ? -rhs[r0] : 0.0f;
    float my_res1 = (r1 < ROWS) ? -rhs[r1] : 0.0f;
    for (int t = 0; t < n_act; ++t) {
        const float wc = w[load_i32(col + t)];
        const float* ac = Acol + t * ROWS;
        if (r0 < ROWS) my_res0 += ac[r0] * wc;
        if (r1 < ROWS) my_res1 += ac[r1] * wc;
    }

    float my_lam0 = 0.0f, my_lam1 = 0.0f;
    #pragma unroll
    for (int q = 0; q < ROWS; ++q) {
        const float rq = __shfl_sync(group_mask, (q < G) ? my_res0 : my_res1, q & (G - 1), G);
        if (r0 < ROWS) my_lam0 += Ginv[r0 * ROWS + q] * rq;
        if (r1 < ROWS) my_lam1 += Ginv[r1 * ROWS + q] * rq;
    }

    float lam[ROWS];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        lam[r] = __shfl_sync(group_mask, (r < G) ? my_lam0 : my_lam1, r & (G - 1), G);
    }

    // Active column indices col[0..n_act-1] are strictly increasing and unique, so parallel updates are race-free
    for (int t = sub_lane; t < n_act; t += G) {
        const int c = load_i32(col + t);
        const float* ac = Acol + t * ROWS;
        float corr = 0.0f;
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) corr += ac[r] * lam[r];
        w[c] -= corr * invrho[t];
    }
}

} // namespace detail

// ============================================
//      HOST DOUBLE-PRECISION LINEAR ALGEBRA
// ============================================

// Host double-precision Cholesky inverse for SPD matrix H (n x n, row-major)
inline void host_cholesky_inverse(const std::vector<double>& H, std::vector<double>& Hinv, int n) {
    std::vector<double> L((size_t)n * n, 0.0);
    std::vector<double> Li((size_t)n * n, 0.0);
    Hinv.assign((size_t)n * n, 0.0);

    for (int j = 0; j < n; ++j) {
        double d = H[j * n + j];
        for (int p = 0; p < j; ++p) d -= L[j * n + p] * L[j * n + p];
        double ljj = std::sqrt(std::max(d, 1e-30));
        L[j * n + j] = ljj;
        double inv = 1.0 / ljj;
        for (int i = j + 1; i < n; ++i) {
            double s = H[i * n + j];
            for (int p = 0; p < j; ++p) s -= L[i * n + p] * L[j * n + p];
            L[i * n + j] = s * inv;
        }
    }

    for (int j = 0; j < n; ++j) {
        Li[j * n + j] = 1.0 / L[j * n + j];
        for (int i = j + 1; i < n; ++i) {
            double s = 0.0;
            for (int p = j; p < i; ++p) s -= L[i * n + p] * Li[p * n + j];
            Li[i * n + j] = s / L[i * n + i];
        }
    }

    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < n; ++c) {
            double s = 0.0;
            for (int p = std::max(r, c); p < n; ++p) s += Li[p * n + r] * Li[p * n + c];
            Hinv[r * n + c] = s;
        }
    }
}

// Host 4-term Taylor discretization of continuous (Ac, Bc) over step dt
inline void host_discretize_taylor(
    const std::vector<double>& Jx,
    const std::vector<double>& Ju,
    int nx, int nu, double dt,
    std::vector<double>& Ad,
    std::vector<double>& Bd
) {
    Ad.assign((size_t)nx * nx, 0.0);
    Bd.assign((size_t)nx * nu, 0.0);
    std::vector<double> T1((size_t)nx * nx, 0.0), T2((size_t)nx * nx, 0.0);
    std::vector<double> Ac((size_t)nx * nx, 0.0), Bc((size_t)nx * nu, 0.0);

    for (int i = 0; i < nx; ++i) {
        Ad[i * nx + i] = 1.0;
        T1[i * nx + i] = 1.0;
    }
    for (int i = 0; i < nx * nx; ++i) Ac[i] = Jx[i] * dt;
    for (int i = 0; i < nx * nu; ++i) Bc[i] = Ju[i] * dt;

    for (int it = 1; it <= 4; ++it) {
        for (int r = 0; r < nx; ++r) {
            for (int c = 0; c < nx; ++c) {
                double s = 0.0;
                for (int q = 0; q < nx; ++q) s += T1[r * nx + q] * Ac[q * nx + c];
                T2[r * nx + c] = s / (double)it;
            }
            for (int c = 0; c < nu; ++c) {
                double s = 0.0;
                for (int q = 0; q < nx; ++q) s += T1[r * nx + q] * Bc[q * nu + c];
                Bd[r * nu + c] += s / (double)it;
            }
        }
        T1 = T2;
        for (int i = 0; i < nx * nx; ++i) Ad[i] += T2[i];
    }
}

} // namespace cuda_mpc

