// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/Robora-Lab/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
// B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
// arXiv:2608.03051, 2026.
//
// Trajectory kernels: initialize and shift the planned trajectory between solves (warm start), gather
// and scatter stage variables, and evaluate constraints along the plan.

#pragma once

#include "../common.cuh"

namespace cuda_mpc {

// Warm start of one trajectory and its ADMM state, from one ping-pong bank into the other: the work of
// thread tid out of stride, in one coalesced pass over [traj | V, Z, Theta, Beta, Lambda | W, Phi | S, Mu | Psi]
template <int NX, int NU_FIXED, int NX_BAR, int COPIES, int PAIRS, int N_GLOBAL = 0>
__device__ __forceinline__ void prep_warm_start(
    int tid, int stride, int N,
    detail::TrajPrepMode traj_mode,
    detail::AdmmPrepMode admm_mode,
    const float* __restrict__ x0u0,
    const float* __restrict__ src_traj, float* __restrict__ dst_traj,
    const float* __restrict__ src_admm, float* __restrict__ dst_admm,
    const float* __restrict__ src_W,    float* __restrict__ dst_W,
    const float* __restrict__ src_S,    float* __restrict__ dst_S,
    const float* __restrict__ src_Psi = nullptr, float* __restrict__ dst_Psi = nullptr
) {
    const int n_traj = (N + 1) * NX_BAR;
    const int n_st   = N * NX_BAR;
    const int n_admm = 5 * n_st;
    const int n_W    = (COPIES > 0) ? (2 * COPIES * n_st) : 0;
    const int n_S    = (COPIES > 0 && PAIRS > 0) ? (2 * N * PAIRS) : 0;
    const int n_Psi  = (N_GLOBAL > 0) ? (N * N_GLOBAL) : 0;
    const int total  = n_traj + n_admm + n_W + n_S + n_Psi;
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
            } else {
                const int remW = rem - n_admm;
                if constexpr (COPIES > 0) {
                    if (remW < n_W) {
                        if (zero_admm) {
                            dst_W[remW] = 0.0f;
                        } else {
                            const int g = remW / n_st;
                            const int e = remW - g * n_st;
                            const int src_e = (e < n_st - NX_BAR) ? (e + NX_BAR) : e;
                            dst_W[remW] = src_W[g * n_st + src_e];
                        }
                        continue;
                    }
                    if constexpr (PAIRS > 0) {
                        const int remS = remW - n_W;
                        if (N_GLOBAL == 0 || remS < n_S) {
                            if (zero_admm) {
                                dst_S[remS] = 0.0f;
                            } else {
                                const int n_p = N * PAIRS;
                                const int g = remS / n_p;
                                const int e = remS - g * n_p;
                                const int src_e = (e < n_p - PAIRS) ? (e + PAIRS) : e;
                                dst_S[remS] = src_S[g * n_p + src_e];
                            }
                            continue;
                        }
                    }
                }
                if constexpr (N_GLOBAL > 0) {
                    const int remPsi = remW - n_W - n_S;
                    if (zero_admm) {
                        dst_Psi[remPsi] = 0.0f;
                    } else {
                        const int src_e = (remPsi < n_Psi - N_GLOBAL) ? (remPsi + N_GLOBAL) : remPsi;
                        dst_Psi[remPsi] = src_Psi[src_e];
                    }
                }
            }
        }
    }
}

// Single-pass ping-pong warm-start preparation kernel (replaces separate trajectory shift +
// gather/scatter/copy kernels with one coalesced parallel pass across all SMs, zero barriers).
template <int NX, int NU_FIXED, int NX_BAR, int COPIES, int PAIRS, int N_GLOBAL = 0>
__global__ void prep_step_kernel(
    int N,
    detail::TrajPrepMode traj_mode,
    detail::AdmmPrepMode admm_mode,
    const float* __restrict__ x0u0,
    const float* __restrict__ src_traj, float* __restrict__ dst_traj,
    const float* __restrict__ src_admm, float* __restrict__ dst_admm,
    const float* __restrict__ src_W,    float* __restrict__ dst_W,
    const float* __restrict__ src_S,    float* __restrict__ dst_S,
    const float* __restrict__ src_Psi = nullptr, float* __restrict__ dst_Psi = nullptr
) {
    prep_warm_start<NX, NU_FIXED, NX_BAR, COPIES, PAIRS, N_GLOBAL>(
        blockIdx.x * blockDim.x + threadIdx.x, gridDim.x * blockDim.x, N, traj_mode, admm_mode, x0u0,
        src_traj, dst_traj, src_admm, dst_admm, src_W, dst_W, src_S, dst_S, src_Psi, dst_Psi);
}

// PerNode = true honours per-node bounds / constraint parameters; false is the uniform default.
// UseMask = true (with PerNode) skips the constraints that are off at the node (stage_mask).
// LinMode: All, StaticOnly (trajectory-independent, skips traj load), or DynamicOnly (per-SQP update).
// MultiBranch = true linearizes at the plan of branch blockIdx.y.
template <typename Model, typename Constraint, bool PerNode = false, bool UseMask = false,
          detail::LinearizeMode LinMode = detail::LinearizeMode::All, bool MultiBranch = false>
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
    const int branch = MultiBranch ? (int)blockIdx.y : 0;
    if (d_sqp_done && d_sqp_done[branch]) return;

    constexpr int  NX_BAR     = ModelTraits<Model>::NX_BAR;
    constexpr bool NEEDS_PREV = detail::needs_prev_traj_of<Constraint>::value;
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= N) return;

    if constexpr (MultiBranch) {
        traj += (size_t)branch * (N + 1) * NX_BAR;
        sv   += branch;
        cons += (size_t)branch * N * Constraint::DATA_SIZE;
    }

    float xb[NX_BAR];
    float xp[NEEDS_PREV ? NX_BAR : 1];
    const int kl = k + 1;
    const int kp = (kl > 0) ? (kl - 1) : 0;

    constexpr bool needs_traj = (LinMode != detail::LinearizeMode::StaticOnly);
    if constexpr (needs_traj) {
        for (int i = 0; i < NX_BAR; ++i) {
            if constexpr (PerNode) {
                xb[i] = clamp_to_bounds(sv, kl, i, traj[kl * NX_BAR + i]);
                if constexpr (NEEDS_PREV) xp[i] = clamp_to_bounds(sv, kp, i, traj[kp * NX_BAR + i]);
            } else {
                xb[i] = fmaxf(sv->XMin[i], fminf(sv->XMax[i], traj[kl * NX_BAR + i]));
                if constexpr (NEEDS_PREV) xp[i] = fmaxf(sv->XMin[i], fminf(sv->XMax[i], traj[kp * NX_BAR + i]));
            }
        }
    }
    const float* xb_ptr = needs_traj ? xb : nullptr;
    const float* xp_ptr = (needs_traj && NEEDS_PREV) ? xp : nullptr;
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

// Per-warp shared-memory sizing for warp-cooperative constraint linearization
template <typename Model, typename Constraint>
struct ConsWarpLayout {
    static constexpr int NX_BAR       = ModelTraits<Model>::NX_BAR;
    static constexpr int TRAJ_FLOATS  = detail::needs_prev_traj_of<Constraint>::value ? (2 * NX_BAR) : NX_BAR;
    static constexpr int SCR_FLOATS   = detail::warp_lin_smem_floats_of<Constraint>::value;
    static constexpr int align16(int b) { return (b + 15) & ~15; }
    static constexpr int BYTES        = align16((TRAJ_FLOATS + SCR_FLOATS) * (int)sizeof(float));
    static constexpr int WPB_MAX      = 4;
    static constexpr int DEFAULT_SMEM = 48 * 1024;
    static constexpr int WPB          = (BYTES <= 0) ? 1 :
                                        ((DEFAULT_SMEM / BYTES) < 1 ? 1 :
                                        ((DEFAULT_SMEM / BYTES) > WPB_MAX ? WPB_MAX : (DEFAULT_SMEM / BYTES)));
};

// Warp-per-stage constraint linearization kernel: keeps J/Gm/L/Li in shared memory (zero stack spill)
// and runs Gram assembly + Cholesky inverse (NonlinearEqualitySet) and row packing (NonlinearInequalitySet)
// in 32-lane parallel across each warp.
template <typename Model, typename Constraint, bool PerNode = false, bool UseMask = false,
          detail::LinearizeMode LinMode = detail::LinearizeMode::All, bool MultiBranch = false>
__global__ void __launch_bounds__(32 * ConsWarpLayout<Model, Constraint>::WPB_MAX) cons_data_kernel_warp(
    int N,
    const float* __restrict__ traj,
    const SolverVectors<ModelTraits<Model>::NX_BAR, ModelTraits<Model>::NU>* __restrict__ sv,
    typename Constraint::Params cp,
    float* __restrict__ cons,
    const typename Constraint::Params* __restrict__ stage_cp = nullptr,
    const unsigned* __restrict__ stage_mask = nullptr,
    const int* __restrict__ d_sqp_done = nullptr
) {
    const int branch = MultiBranch ? (int)blockIdx.y : 0;
    if (d_sqp_done && d_sqp_done[branch]) return;

    using Layout = ConsWarpLayout<Model, Constraint>;
    constexpr int  NX_BAR     = ModelTraits<Model>::NX_BAR;
    constexpr bool NEEDS_PREV = detail::needs_prev_traj_of<Constraint>::value;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int wpb  = blockDim.x >> 5;
    const int k    = blockIdx.x * wpb + warp;
    if (k >= N) return;

    if constexpr (MultiBranch) {
        traj += (size_t)branch * (N + 1) * NX_BAR;
        sv   += branch;
        cons += (size_t)branch * N * Constraint::DATA_SIZE;
    }

    extern __shared__ __align__(16) unsigned char cw_raw[];
    float* const xb      = (float*)(cw_raw + warp * Layout::BYTES);
    float* const xp      = NEEDS_PREV ? (xb + NX_BAR) : nullptr;
    float* const scratch = xb + Layout::TRAJ_FLOATS;

    const int kl = k + 1;
    const int kp = (kl > 0) ? (kl - 1) : 0;

    constexpr bool needs_traj = (LinMode != detail::LinearizeMode::StaticOnly);
    if constexpr (needs_traj) {
        for (int i = lane; i < NX_BAR; i += 32) {
            if constexpr (PerNode) {
                xb[i] = clamp_to_bounds(sv, kl, i, traj[kl * NX_BAR + i]);
                if constexpr (NEEDS_PREV) xp[i] = clamp_to_bounds(sv, kp, i, traj[kp * NX_BAR + i]);
            } else {
                xb[i] = fmaxf(sv->XMin[i], fminf(sv->XMax[i], traj[kl * NX_BAR + i]));
                if constexpr (NEEDS_PREV) xp[i] = fmaxf(sv->XMin[i], fminf(sv->XMax[i], traj[kp * NX_BAR + i]));
            }
        }
        __syncwarp();
    }
    const float* xb_ptr = needs_traj ? xb : nullptr;
    const float* xp_ptr = (needs_traj && NEEDS_PREV) ? xp : nullptr;

    if constexpr (PerNode) {
        const typename Constraint::Params& pk = stage_cp ? stage_cp[kl] : cp;
        if constexpr (UseMask) {
            linearize_filtered_masked_warp<Constraint, LinMode>(k, xb_ptr, xp_ptr, sv, pk,
                                                                cons + (size_t)k * Constraint::DATA_SIZE,
                                                                stage_mask ? stage_mask[kl] : ~0u,
                                                                scratch, lane);
        } else {
            linearize_filtered_warp<Constraint, LinMode>(k, xb_ptr, xp_ptr, sv, pk,
                                                         cons + (size_t)k * Constraint::DATA_SIZE,
                                                         scratch, lane);
        }
    } else {
        linearize_filtered_warp<Constraint, LinMode>(k, xb_ptr, xp_ptr, sv, cp,
                                                     cons + (size_t)k * Constraint::DATA_SIZE,
                                                     scratch, lane);
    }
}

} // namespace cuda_mpc
