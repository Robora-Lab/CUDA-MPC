// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/BabakAkbari/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License with Citation Requirement (see LICENSE). Any public work that uses
// this code must cite: B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive
// Control," arXiv:2608.03051, 2026.
//
// Small dense linear algebra for the kernels: in-register and warp-cooperative Cholesky inverses of
// SPD matrices, warp reductions, and host double-precision helpers.

#pragma once

#include <cuda_runtime.h>
#include <cmath>
#include <vector>
#include <algorithm>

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

