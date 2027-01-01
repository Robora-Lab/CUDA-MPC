// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/Robora-Lab/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
// B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
// arXiv:2608.03051, 2026.
//
// Input and output of solve_device / solve_batch_device: the states and inputs stay in the caller's GPU memory.

#pragma once

#include "../common.cuh"
#include "../constraints/composite_constraint.cuh"
#include "admm_kernels.cuh"

namespace cuda_mpc {

namespace detail {
// Does the constraint fill its hidden entries from a given plan (Constraint::aux_guess, on the CPU)?
template <typename C> struct fills_hidden { static constexpr bool value = has_aux_guess<C>::value && aux_of<C>::value > 0; };
template <typename M, typename... Cs> struct fills_hidden<CompositeConstraint<M, Cs...>> {
    static constexpr bool value = (false || ... || fills_hidden<Cs>::value);
};
} // namespace detail

// (x, u_prev) of each of the n problems, physical and dense, into the scaled rows x0u0 (the other inputs are 0)
template <int NX, int NU, int NU_CTRL>
__global__ void device_input_kernel(
    int n,
    const SolverVectors<NX + NU, NU>* __restrict__ sv,
    const float* __restrict__ x, const float* __restrict__ u_prev,
    float* __restrict__ x0u0
) {
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n * (NX + NU); idx += gridDim.x * blockDim.x) {
        const int b = idx / (NX + NU), i = idx % (NX + NU);
        const float v = (i < NX) ? x[b * NX + i] : (i < NX + NU_CTRL) ? u_prev[b * NU_CTRL + i - NX] : 0.0f;
        x0u0[idx] = v * sv->EVec[i];
    }
}

// n rows of COLS values (references, plans), physical and dense, into the scaled rows of the solver. Its other entries
// (the hidden slacks and duals) are 0.
template <int NX_BAR, int COLS, int NU>
__global__ void rows_in_kernel(
    int n, const SolverVectors<NX_BAR, NU>* __restrict__ sv, const float* __restrict__ src, float* __restrict__ dst
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * NX_BAR) return;
    const int r = idx / NX_BAR, i = idx % NX_BAR;
    dst[idx] = (i < COLS) ? src[r * COLS + i] * sv->EVec[i] : 0.0f;
}

// The other way round. With best, the rows are those of branch *best.
template <int NX_BAR, int COLS, int NU>
__global__ void rows_out_kernel(
    int n, const SolverVectors<NX_BAR, NU>* __restrict__ sv, const int* __restrict__ best,
    const float* __restrict__ src, float* __restrict__ dst
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * COLS) return;
    const int r = idx / COLS + (best ? *best * n : 0), i = idx % COLS;
    dst[idx] = src[r * NX_BAR + i] * sv->EInvVec[i];
}

// What MPCSolverCore::read_output does on the CPU: the physical inputs of the n results, or u_prev where a result is
// not finite. starts (one per branch) gets where each branch starts the next solve: its usual start, or cold if it
// diverged. One thread per branch.
template <int NX, int NU, int NU_CTRL, int N_GLOBAL, int OUT_TOTAL>
__global__ void device_output_kernel(
    int K, int n, // n = K: one problem per branch, n = 1: the winner's result
    const SolverVectors<NX + NU, NU>* __restrict__ sv,
    const float* __restrict__ out,
    const BranchMetrics* __restrict__ metrics, // null with one branch or one problem per branch
    const int* __restrict__ usual_starts, int cold_start, int* __restrict__ starts, int* __restrict__ best_branch,
    const float* u_prev, float* u_out, float* u_last // may overlap; u_last is optional
) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= K) return;
    const float* const o = out + (n > 1 ? b : 0) * OUT_TOTAL;
    bool finite = detail::is_finite_bits(o[2 * NU + 1]);
    for (int i = 0; i < NU_CTRL + N_GLOBAL; ++i) finite = finite && detail::is_finite_bits(o[i] * sv->EInvVec[NX + i]);

    if (b < n) {
        for (int i = 0; i < NU_CTRL; ++i) {
            const float u = finite ? o[i] * sv->EInvVec[NX + i] : u_prev[b * NU_CTRL + i];
            u_out[b * NU_CTRL + i] = u;
            if (u_last) u_last[b * NU_CTRL + i] = u;
        }
        if (n == 1 && !finite) *best_branch = 0;
    }
    const int  usual    = usual_starts[b];
    const bool diverged = !finite || (usual == (int)BranchSeed::ShiftOwn && metrics && !detail::is_finite_bits(metrics[b].cost));
    starts[b] = (diverged && (usual == (int)BranchSeed::ShiftOwn || usual == (int)BranchSeed::ShiftBest)) ? cold_start : usual;
}

} // namespace cuda_mpc
