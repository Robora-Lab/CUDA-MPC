// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/BabakAkbari/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License with Citation Requirement (see LICENSE). Any public work that uses
// this code must cite: B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive
// Control," arXiv:2608.03051, 2026.
//
// Trajectory kernels: initialize and shift the planned trajectory between solves (warm start), gather
// and scatter stage variables, and evaluate constraints along the plan.

#pragma once

#include "../common.cuh"

namespace cuda_mpc {

// Single-pass ping-pong warm-start preparation kernel (replaces separate trajectory shift +
// gather/scatter/copy kernels with one coalesced parallel pass across all SMs, zero barriers).
template <int NX, int NU_FIXED, int NX_BAR, int COPIES, int PAIRS>
__global__ void prep_step_kernel(
    int N,
    detail::TrajPrepMode traj_mode,
    detail::AdmmPrepMode admm_mode,
    const float* __restrict__ x0u0,
    const float* __restrict__ src_traj, float* __restrict__ dst_traj,
    const float* __restrict__ src_admm, float* __restrict__ dst_admm,
    const float* __restrict__ src_W,    float* __restrict__ dst_W,
    const float* __restrict__ src_S,    float* __restrict__ dst_S
) {
    const int tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const int n_traj = (N + 1) * NX_BAR;
    const int n_st   = N * NX_BAR;
    const int n_admm = 5 * n_st;
    const int n_W    = (COPIES > 0) ? (2 * COPIES * n_st) : 0;
    const int n_S    = (COPIES > 0 && PAIRS > 0) ? (2 * N * PAIRS) : 0;
    const int total  = n_traj + n_admm + n_W + n_S;
    const bool zero_admm = (admm_mode == detail::AdmmPrepMode::Zero);

    for (int idx = tid; idx < total; idx += stride) {
        if (idx < n_traj) {
            if (traj_mode == detail::TrajPrepMode::HoldState) {
                dst_traj[idx] = x0u0[idx % NX_BAR];
            } else if (idx < NX + NU_FIXED) {
                dst_traj[idx] = x0u0[idx];
            } else if (traj_mode == detail::TrajPrepMode::Zero) {
                dst_traj[idx] = 0.0f;
            } else if (traj_mode == detail::TrajPrepMode::Copy) {
                dst_traj[idx] = src_traj[idx];
            } else {
                const int src_idx = (idx < n_st) ? (idx + NX_BAR) : idx;
                dst_traj[idx] = src_traj[src_idx];
            }
        } else {
            const int rem = idx - n_traj;
            if (rem < n_admm) {
                if (zero_admm) {
                    dst_admm[rem] = 0.0f;
                } else {
                    const int a = rem / n_st;
                    const int e = rem - a * n_st;
                    const int src_e = (e < n_st - NX_BAR) ? (e + NX_BAR) : e;
                    dst_admm[rem] = src_admm[a * n_st + src_e];
                }
            } else if constexpr (COPIES > 0) {
                const int remW = rem - n_admm;
                if (remW < n_W) {
                    if (zero_admm) {
                        dst_W[remW] = 0.0f;
                    } else {
                        const int g = remW / n_st;
                        const int e = remW - g * n_st;
                        const int src_e = (e < n_st - NX_BAR) ? (e + NX_BAR) : e;
                        dst_W[remW] = src_W[g * n_st + src_e];
                    }
                } else if constexpr (PAIRS > 0) {
                    const int remS = remW - n_W;
                    if (zero_admm) {
                        dst_S[remS] = 0.0f;
                    } else {
                        const int n_p = N * PAIRS;
                        const int g = remS / n_p;
                        const int e = remS - g * n_p;
                        const int src_e = (e < n_p - PAIRS) ? (e + PAIRS) : e;
                        dst_S[remS] = src_S[g * n_p + src_e];
                    }
                }
            }
        }
    }
}

// PerNode = true honours per-node bounds / constraint parameters; false is the uniform default.
// UseMask = true (with PerNode) skips the constraints that are off at the node (stage_mask).
// LinMode: All, StaticOnly (trajectory-independent, skips traj load), or DynamicOnly (per-SQP update).
template <typename Model, typename Constraint, bool PerNode = false, bool UseMask = false,
          detail::LinearizeMode LinMode = detail::LinearizeMode::All>
__global__ void cons_data_kernel(
    int N,
    const float* __restrict__ traj,
    const SolverVectors<ModelTraits<Model>::NX_BAR, ModelTraits<Model>::NU>* __restrict__ sv,
    typename Constraint::Params cp,
    float* __restrict__ cons,
    const typename Constraint::Params* __restrict__ stage_cp = nullptr, // optional, entry k for node k
    const unsigned* __restrict__ stage_mask = nullptr,                  // optional, entry k for node k
    const int* __restrict__ d_sqp_done = nullptr
) {
    if (d_sqp_done && *d_sqp_done) return;

    constexpr int NX_BAR = ModelTraits<Model>::NX_BAR;
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= N) return;

    float xb[NX_BAR];
    float xp[NX_BAR];
    const int kl = k + 1;
    const int kp = (kl > 0) ? (kl - 1) : 0;

    constexpr bool needs_traj = (LinMode != detail::LinearizeMode::StaticOnly);
    if constexpr (needs_traj) {
        for (int i = 0; i < NX_BAR; ++i) {
            if constexpr (PerNode) {
                xb[i] = clamp_to_bounds(sv, kl, i, traj[kl * NX_BAR + i]);
                xp[i] = clamp_to_bounds(sv, kp, i, traj[kp * NX_BAR + i]);
            } else {
                xb[i] = fmaxf(sv->XMin[i], fminf(sv->XMax[i], traj[kl * NX_BAR + i]));
                xp[i] = fmaxf(sv->XMin[i], fminf(sv->XMax[i], traj[kp * NX_BAR + i]));
            }
        }
    }
    const float* xb_ptr = needs_traj ? xb : nullptr;
    const float* xp_ptr = needs_traj ? xp : nullptr;
    if constexpr (PerNode) {
        // Stage k constrains node k + 1: its own parameters when per-node parameters are set
        const typename Constraint::Params& pk = stage_cp ? stage_cp[kl] : cp;
        if constexpr (UseMask) {
            linearize_filtered_masked<Constraint, LinMode>(k, xb_ptr, xp_ptr, sv, pk,
                                                           cons + (size_t)k * Constraint::DATA_SIZE,
                                                           stage_mask ? stage_mask[kl] : ~0u);
        } else {
            linearize_filtered<Constraint, LinMode>(k, xb_ptr, xp_ptr, sv, pk,
                                                    cons + (size_t)k * Constraint::DATA_SIZE);
        }
    } else {
        linearize_filtered<Constraint, LinMode>(k, xb_ptr, xp_ptr, sv, cp,
                                                cons + (size_t)k * Constraint::DATA_SIZE);
    }
}

} // namespace cuda_mpc
