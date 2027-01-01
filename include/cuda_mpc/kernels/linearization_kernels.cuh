// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/Robora-Lab/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
// B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
// arXiv:2608.03051, 2026.
//
// Linearization kernels: discretize the model at each node (RK2 midpoint with a Taylor expansion, or
// exact RK4 sensitivities) and assemble the velocity-form QP data for ADMM.

#pragma once

#include "../common.cuh"
#include "../linalg.cuh"
#include "../cost.cuh"

namespace cuda_mpc {

// xs = xk + h * k, where the dynamics are evaluated next, by all lanes
template <typename Model>
__device__ __forceinline__ void rk4_stage_point_warp(const float* xk, const float* k, float h, float* xs,
                                                     const typename ModelTraits<Model>::Params& mp, int lane) {
    for (int i = lane; i < ModelTraits<Model>::NX; i += 32) xs[i] = xk[i] + h * k[i];
    __syncwarp();
    if constexpr (ModelTraits<Model>::HAS_STATE_PROJECTION) {
        if (lane == 0) Model::project_state(xs, mp);
        __syncwarp();
    }
}

// ============================================
//      THREAD-PER-STAGE LINEARIZATION KERNEL (SMALL MODELS: NX_BAR <= 8)
// ============================================
// Supports both RK2 midpoint + 4-term Taylor discretization and exact RK4 sensitivity
// propagation via compile-time ModelTraits<Model>::EXACT_RK4_JACOBIAN.
// PerNode = true honours per-node bounds / cost weights (see fused_admm_kernel); false is the uniform default.
// MultiBranch = true linearizes the plan of branch blockIdx.y.
template <typename Model, bool PerNode = false, bool MultiBranch = false, typename Cost = NoNonlinearCost>
__global__ void __launch_bounds__(128) linearization_kernel_thread(
    int N, float dt,
    const float* __restrict__ global_x_traj,
    const SolverVectors<ModelTraits<Model>::NX_BAR, ModelTraits<Model>::NU>* __restrict__ sv,
    typename ModelTraits<Model>::Params mp,
    float* __restrict__ global_A,
    float* __restrict__ global_B,
    float* __restrict__ global_Et,
    float* __restrict__ global_Hi,
    float* __restrict__ global_ATr,
    float* __restrict__ global_JB,
    const int* __restrict__ d_sqp_done = nullptr,
    typename Cost::Params cost_p = {},
    const typename Cost::Params* __restrict__ stage_cost_p = nullptr,
    const unsigned* __restrict__ stage_cost_mask = nullptr,
    float* __restrict__ global_q_nl = nullptr
) {
    const int branch = MultiBranch ? (int)blockIdx.y : 0;
    if (d_sqp_done && d_sqp_done[branch]) return;

    using Traits = ModelTraits<Model>;
    constexpr int NX     = Traits::NX;
    constexpr int NU     = Traits::NU;
    constexpr int NX_BAR = Traits::NX_BAR;
    constexpr int SZ_A   = Traits::SZ_A;
    constexpr int SZ_B   = Traits::SZ_B;
    constexpr int SZ_JB  = Traits::SZ_JB;
    constexpr int SZ_E   = Traits::SZ_E;
    static_assert(!Traits::BLOCK_DIAGONAL_DUALS && !Traits::BIG_LAYOUT,
                  "linearization_kernel_thread writes the full row-major layout only");

    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= N) return;

    if constexpr (MultiBranch) {
        global_x_traj += (size_t)branch * (N + 1) * NX_BAR;
        sv            += branch;
        global_A      += (size_t)branch * N * SZ_A;
        global_B      += (size_t)branch * N * SZ_B;
        global_Et     += (size_t)branch * N * SZ_E;
        global_Hi     += (size_t)branch * N * Traits::SZ_HI;
        global_ATr    += (size_t)branch * N * Traits::SZ_ATR;
        global_JB     += (size_t)branch * N * SZ_JB;
        if constexpr (Cost::HAS_NONLINEAR) {
            global_q_nl += (size_t)branch * N * Cost::WIDTH;
        }
    }

    // 1. Load clamped and unscaled operating point
    float xk[NX], uk[NU];
    #pragma unroll
    for (int i = 0; i < NX; ++i) {
        xk[i] = (PerNode ? clamp_to_bounds(sv, k, i, global_x_traj[k * NX_BAR + i])
                         : fmaxf(sv->XMin[i], fminf(sv->XMax[i], global_x_traj[k * NX_BAR + i]))) * sv->EInvVec[i];
    }
    #pragma unroll
    for (int c = 0; c < NU; ++c) {
        uk[c] = (PerNode ? clamp_to_bounds(sv, k + 1, NX + c, global_x_traj[(k + 1) * NX_BAR + NX + c])
                         : fmaxf(sv->XMin[NX + c], fminf(sv->XMax[NX + c], global_x_traj[(k + 1) * NX_BAR + NX + c]))) * sv->EInvVec[NX + c];
    }

    float Ad[NX * NX], Bd[NX * NU], xn[NX];

    if constexpr (Traits::EXACT_RK4_JACOBIAN) {
        // Exact RK4 sensitivity propagation
        constexpr float h  = 0.5f;
        const float rk_w[4] = {1.0f / 6.0f, 1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 6.0f};
        const float rk_a[4] = {0.0f, h, h, 1.0f};

        float xs[NX], k_st[NX];
        float Jx[NX * NX], Ju[NX * NU];
        float Sx[NX * NX], Su[NX * NU];
        float Kx[NX * NX], Ku[NX * NU];

        #pragma unroll
        for (int i = 0; i < NX; ++i) xn[i] = xk[i];
        #pragma unroll
        for (int i = 0; i < NX * NX; ++i) {
            Ad[i] = (i % (NX + 1) == 0) ? 1.0f : 0.0f;
            Kx[i] = 0.0f;
        }
        #pragma unroll
        for (int i = 0; i < NX * NU; ++i) {
            Bd[i] = 0.0f;
            Ku[i] = 0.0f;
        }

        for (int st = 0; st < 4; ++st) {
            const float a_dt = rk_a[st] * dt;
            #pragma unroll
            for (int i = 0; i < NX; ++i) xs[i] = (st == 0) ? xk[i] : (xk[i] + a_dt * k_st[i]);

            #pragma unroll
            for (int i = 0; i < NX * NX; ++i) {
                float id = (i % (NX + 1) == 0) ? 1.0f : 0.0f;
                Sx[i] = (st == 0) ? id : (id + a_dt * Kx[i]);
            }
            #pragma unroll
            for (int i = 0; i < NX * NU; ++i) {
                Su[i] = (st == 0) ? 0.0f : (a_dt * Ku[i]);
            }

            Model::dynamics(xs, uk, k_st, mp);
            Model::jacobian(xs, uk, Jx, Ju, mp);

            #pragma unroll
            for (int r = 0; r < NX; ++r) {
                #pragma unroll
                for (int c = 0; c < NX; ++c) {
                    float s = 0.0f;
                    #pragma unroll
                    for (int q = 0; q < NX; ++q) s += Jx[r * NX + q] * Sx[q * NX + c];
                    Kx[r * NX + c] = s;
                }
                #pragma unroll
                for (int c = 0; c < NU; ++c) {
                    float s = Ju[r * NU + c];
                    #pragma unroll
                    for (int q = 0; q < NX; ++q) s += Jx[r * NX + q] * Su[q * NU + c];
                    Ku[r * NU + c] = s;
                }
            }

            const float w_dt = rk_w[st] * dt;
            #pragma unroll
            for (int i = 0; i < NX; ++i)      xn[i] += w_dt * k_st[i];
            #pragma unroll
            for (int i = 0; i < NX * NX; ++i) Ad[i] += w_dt * Kx[i];
            #pragma unroll
            for (int i = 0; i < NX * NU; ++i) Bd[i] += w_dt * Ku[i];
        }
    } else {
        // RK2 midpoint Jacobian + 4-term Taylor series + RK4 affine residual
        float k1[NX], k2[NX], k3[NX], k4[NX], xs[NX];
        float Jx[NX * NX], Ju[NX * NU], Ac[NX * NX], Bc[NX * NU], T1[NX * NX], T2[NX * NX], B2[NX * NU];

        Model::dynamics(xk, uk, k1, mp);
        #pragma unroll
        for (int i = 0; i < NX; ++i) xs[i] = xk[i] + 0.5f * dt * k1[i];
        if constexpr (Traits::HAS_STATE_PROJECTION) Model::project_state(xs, mp);
        Model::jacobian(xs, uk, Jx, Ju, mp);

        #pragma unroll
        for (int i = 0; i < NX * NX; ++i) {
            Ac[i] = Jx[i] * dt;
            T1[i] = (i % (NX + 1) == 0) ? 1.0f : 0.0f;
            Ad[i] = T1[i];
        }
        #pragma unroll
        for (int i = 0; i < NX * NU; ++i) {
            Bc[i] = Ju[i] * dt;
            Bd[i] = 0.0f;
        }

        for (int it = 1; it <= 4; ++it) {
            #pragma unroll
            for (int r = 0; r < NX; ++r) {
                #pragma unroll
                for (int c = 0; c < NX; ++c) {
                    float s = 0.0f;
                    #pragma unroll
                    for (int q = 0; q < NX; ++q) s += T1[r * NX + q] * Ac[q * NX + c];
                    T2[r * NX + c] = fmaxf(-1e10f, fminf(1e10f, s / (float)it));
                }
                #pragma unroll
                for (int c = 0; c < NU; ++c) {
                    float sb = 0.0f;
                    #pragma unroll
                    for (int q = 0; q < NX; ++q) sb += T1[r * NX + q] * Bc[q * NU + c];
                    B2[r * NU + c] = sb / (float)it;
                }
            }
            #pragma unroll
            for (int i = 0; i < NX * NX; ++i) { T1[i] = T2[i]; Ad[i] += T2[i]; }
            #pragma unroll
            for (int i = 0; i < NX * NU; ++i) Bd[i] += B2[i];
        }

        Model::dynamics(xs, uk, k2, mp);
        #pragma unroll
        for (int i = 0; i < NX; ++i) xs[i] = xk[i] + 0.5f * dt * k2[i];
        if constexpr (Traits::HAS_STATE_PROJECTION) Model::project_state(xs, mp);
        Model::dynamics(xs, uk, k3, mp);
        #pragma unroll
        for (int i = 0; i < NX; ++i) xs[i] = xk[i] + dt * k3[i];
        if constexpr (Traits::HAS_STATE_PROJECTION) Model::project_state(xs, mp);
        Model::dynamics(xs, uk, k4, mp);
        #pragma unroll
        for (int i = 0; i < NX; ++i) {
            xn[i] = xk[i] + (dt / 6.0f) * (k1[i] + 2.0f * k2[i] + 2.0f * k3[i] + k4[i]);
        }
    }

    if constexpr (Traits::HAS_STATE_PROJECTION) {
        float P[NX * NX], Ad_p[NX * NX], Bd_p[NX * NU];
        Model::project_jacobian(xn, P, mp);
        Model::project_state(xn, mp);
        for (int r = 0; r < NX; ++r) {
            for (int c = 0; c < NX; ++c) {
                float s = 0.0f;
                for (int q = 0; q < NX; ++q) s += P[r * NX + q] * Ad[q * NX + c];
                Ad_p[r * NX + c] = s;
            }
            for (int c = 0; c < NU; ++c) {
                float s = 0.0f;
                for (int q = 0; q < NX; ++q) s += P[r * NX + q] * Bd[q * NU + c];
                Bd_p[r * NU + c] = s;
            }
        }
        for (int i = 0; i < NX * NX; ++i) Ad[i] = Ad_p[i];
        for (int i = 0; i < NX * NU; ++i) Bd[i] = Bd_p[i];
    }

    // 2. Velocity-form extension and diagonal scaling E
    float Ab[NX_BAR * NX_BAR], Bb[NX_BAR * NU], Eb[NX_BAR];
    #pragma unroll
    for (int r = 0; r < NX_BAR; ++r) {
        if (r < NX) {
            float Ax = 0.0f;
            #pragma unroll
            for (int c = 0; c < NX; ++c) {
                Ab[r * NX_BAR + c] = Ad[r * NX + c];
                Ax += Ad[r * NX + c] * xk[c];
            }
            float e = xn[r] - Ax;
            #pragma unroll
            for (int c = 0; c < NU; ++c) {
                Ab[r * NX_BAR + NX + c] = Bd[r * NU + c];
                Bb[r * NU + c]          = Bd[r * NU + c];
                e -= Bd[r * NU + c] * uk[c];
            }
            Eb[r] = e;
        } else {
            #pragma unroll
            for (int c = 0; c < NX_BAR; ++c) Ab[r * NX_BAR + c] = (c == r) ? 1.0f : 0.0f;
            #pragma unroll
            for (int c = 0; c < NU; ++c)     Bb[r * NU + c]     = (c == r - NX) ? 1.0f : 0.0f;
            Eb[r] = 0.0f;
        }
        #pragma unroll
        for (int c = 0; c < NX_BAR; ++c) Ab[r * NX_BAR + c] *= sv->EVec[r] * sv->EInvVec[c];
        #pragma unroll
        for (int c = 0; c < NU; ++c)     Bb[r * NU + c]     *= sv->EVec[r] * sv->EInvVec[NX + c];
        Eb[r] *= sv->EVec[r];
    }

    for (int i = 0; i < SZ_A; ++i) global_A[k * SZ_A + i] = Ab[i];
    for (int i = 0; i < SZ_B; ++i) global_B[k * SZ_B + i] = Bb[i];
    for (int i = 0; i < SZ_E; ++i) global_Et[k * SZ_E + i] = Eb[i];
    for (int r = 0; r < NX_BAR; ++r) {
        for (int c = 0; c < NX_BAR; ++c) {
            global_ATr[k * SZ_A + c * NX_BAR + r] = Ab[r * NX_BAR + c] * sv->RhoVec[r];
        }
    }

    // 3. Per-stage Hessian inverse H^-1 via Cholesky (with optional nonlinear cost quadraticization)
    const int hi = (k > 0) ? (k - 1) : (N - 1);
    const float* qd = PerNode ? stage_cost_weights(sv, hi, N) : ((hi == N - 1) ? sv->QFinal : sv->QDiag);
    const bool useA = (k > 0);

    float H[NX_BAR * NX_BAR], Hinv[NX_BAR * NX_BAR];
    if constexpr (Cost::HAS_NONLINEAR) {
        constexpr int CW = Cost::WIDTH;
        const int node = hi + 1;
        float w_bar[CW], g_nl[CW];
        #pragma unroll
        for (int i = 0; i < CW; ++i) {
            const float raw_v = global_x_traj[node * NX_BAR + i];
            w_bar[i] = (PerNode ? clamp_to_bounds(sv, node, i, raw_v)
                                : fmaxf(sv->XMin[i], fminf(sv->XMax[i], raw_v))) * sv->EInvVec[i];
            g_nl[i] = 0.0f;
        }
        #pragma unroll
        for (int i = 0; i < NX_BAR * NX_BAR; ++i) H[i] = 0.0f;
        const typename Cost::Params& cp_n = stage_cost_p ? stage_cost_p[node] : cost_p;
        const unsigned cmask = stage_cost_mask ? stage_cost_mask[node] : ~0u;
        Cost::accumulate_thread(w_bar, cp_n, cmask, g_nl, H, NX_BAR);
        #pragma unroll
        for (int r = 0; r < CW; ++r) {
            float Hw = 0.0f;
            #pragma unroll
            for (int c = 0; c < CW; ++c) Hw += H[r * NX_BAR + c] * w_bar[c];
            global_q_nl[hi * CW + r] = sv->EInvVec[r] * (Hw - g_nl[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < NX_BAR; ++r) {
        #pragma unroll
        for (int c = 0; c < NX_BAR; ++c) {
            float val = (r == c) ? (qd[r] + sv->RhoVec[r]) : 0.0f;
            if constexpr (Cost::HAS_NONLINEAR) {
                if (r < Cost::WIDTH && c < Cost::WIDTH) {
                    val += H[r * NX_BAR + c] * sv->EInvVec[r] * sv->EInvVec[c];
                }
            }
            if (useA) {
                float dot = 0.0f;
                #pragma unroll
                for (int m = 0; m < NX_BAR; ++m) {
                    dot += Ab[m * NX_BAR + r] * sv->RhoVec[m] * Ab[m * NX_BAR + c];
                }
                val += dot;
            }
            H[r * NX_BAR + c] = val;
        }
    }
    spd_inverse<NX_BAR>(H, Hinv);
    for (int i = 0; i < SZ_A; ++i) global_Hi[hi * SZ_A + i] = Hinv[i];

    // 4. Input gain JB = S^-1 * B_bar^T * R
    float S[NU * NU], Sinv[NU * NU];
    #pragma unroll
    for (int r = 0; r < NU; ++r) {
        #pragma unroll
        for (int c = 0; c < NU; ++c) {
            float v = (r == c) ? sv->WduDiag[r] : 0.0f;
            #pragma unroll
            for (int m = 0; m < NX_BAR; ++m) {
                v += Bb[m * NU + r] * sv->RhoVec[m] * Bb[m * NU + c];
            }
            S[r * NU + c] = v;
        }
    }
    spd_inverse<NU>(S, Sinv);
    for (int r = 0; r < NU; ++r) {
        for (int c = 0; c < NX_BAR; ++c) {
            float sum = 0.0f;
            #pragma unroll
            for (int m = 0; m < NU; ++m) sum += Sinv[r * NU + m] * Bb[c * NU + m];
            global_JB[k * SZ_JB + r * NX_BAR + c] = sum * sv->RhoVec[c];
        }
    }
}

// ============================================
//      WARP-PER-STAGE LINEARIZATION WORKSPACE SIZING (NX_BAR > 8)
// ============================================
// Layout per warp:
//   [persistent: Ab(NBB), Bb(NBU), Eb(NB_EFF)]
//   [overlay:    max(discretization scratch, Cholesky H/L/Li/piv)]
// Discretization buffers are dead once Ab/Bb/Eb are formed in Step 3, so Step 4/5's
// Cholesky workspace reuses the same shared-memory region (nearly halving SMEM per warp).
template <typename Model, typename Cost = NoNonlinearCost>
struct WarpLinLayout {
    using Traits  = ModelTraits<Model>;
    using HLayout = HessianLayout<Model, Cost::HAS_NONLINEAR ? Cost::WIDTH : 0>;
    static constexpr int NX       = Traits::NX;
    static constexpr int NU_EFF   = Traits::BLOCK_DIAGONAL_DUALS ? Traits::NU_DYN : Traits::NU;
    static constexpr int NB_EFF   = Traits::BLOCK_DIAGONAL_DUALS ? Traits::NX_PHYS : Traits::NX_BAR;
    static constexpr int NB_H     = HLayout::NB_H;
    static constexpr int N_DIAG_H = HLayout::N_DIAG_H;
    static constexpr int SZ_HI    = HLayout::SZ_HI;

    static constexpr int NXX   = NX * NX;
    static constexpr int NXU   = NX * NU_EFF;
    static constexpr int NBB   = NB_EFF * NB_EFF;
    static constexpr int NBU   = NB_EFF * NU_EFF;
    static constexpr int NBB_H = NB_H * NB_H;

    static constexpr int PERSIST_FLOATS = NBB + NBU + NB_EFF;
    // Exact RK4 uses J, Ad, T2, Sx (4*NXX; P aliases J after RK4), Ju, Bd, B2, Su (4*NXU), xk/uk/xs/xn/kst (4*NX + NU_EFF).
    // RK2+Taylor uses Ad, T1, T2, Ac (4*NXX; J aliases Ac, P aliases T1), Bd, B2, Bc (3*NXU; Ju aliases Bc),
    // xk/uk/xs/xn/raw/kst[4] (8*NX + NU_EFF).
    static constexpr int DISC_FLOATS = Traits::EXACT_RK4_JACOBIAN
        ? (4 * NXX + 4 * NXU + 4 * NX + NU_EFF)
        : (4 * NXX + 3 * NXU + 8 * NX + NU_EFF);
    static constexpr int CHOL_FLOATS = 3 * NBB_H + 2;
    static_assert(!Cost::HAS_NONLINEAR || Cost::WIDTH <= NB_H,
                  "A nonlinear cost covers state, control, global, and auxiliary variables only (leave hidden constraint duals out)");
    // Cost scratch overlays on (L, Li) right after H before Cholesky: H(NBB_H) + w_bar(W) + g_nl(W) + scratch
    static constexpr int COST_FLOATS = Cost::HAS_NONLINEAR
        ? (NBB_H + 2 * Cost::WIDTH + Cost::WARP_SMEM_FLOATS) : 0;
    static constexpr int PHASE_C_FLOATS = (CHOL_FLOATS > COST_FLOATS) ? CHOL_FLOATS : COST_FLOATS;
    static constexpr int OVERLAY_FLOATS = (DISC_FLOATS > PHASE_C_FLOATS) ? DISC_FLOATS : PHASE_C_FLOATS;

    static constexpr int align16(int b) { return (b + 15) & ~15; }
    static constexpr int OVERLAY_OFF = align16(PERSIST_FLOATS * (int)sizeof(float));
    static constexpr int BYTES       = OVERLAY_OFF + align16(OVERLAY_FLOATS * (int)sizeof(float));
    static constexpr int WPB_MAX = 4;
    static constexpr int DEFAULT_SMEM = 48 * 1024; // per-block dynamic shared memory without opt-in
    static constexpr int MAX_OPTIN_SMEM = 227 * 1024; // largest per-block opt-in of any GPU; the solver checks the device's own
    static constexpr int WPB    = (DEFAULT_SMEM / BYTES) < 1 ? 1 :
                                  ((DEFAULT_SMEM / BYTES) > WPB_MAX ? WPB_MAX : (DEFAULT_SMEM / BYTES));
    static constexpr int SMEM   = WPB * BYTES;      // dynamic shared memory per block
};

// ============================================
//      WARP-PER-STAGE LINEARIZATION KERNEL (MEDIUM/LARGE MODELS: NX_BAR > 8)
// ============================================
template <typename Model, bool PerNode = false, bool MultiBranch = false, typename Cost = NoNonlinearCost>
__global__ void __launch_bounds__(32 * WarpLinLayout<Model, Cost>::WPB_MAX) linearization_kernel_warp(
    int N, float dt,
    const float* __restrict__ global_x_traj,
    const SolverVectors<ModelTraits<Model>::NX_BAR, ModelTraits<Model>::NU>* __restrict__ sv,
    typename ModelTraits<Model>::Params mp,
    float* __restrict__ global_A,
    float* __restrict__ global_B,
    float* __restrict__ global_Et,
    float* __restrict__ global_Hi,
    float* __restrict__ global_ATr,
    float* __restrict__ global_JB,
    const int* __restrict__ d_sqp_done = nullptr,
    typename Cost::Params cost_p = {},
    const typename Cost::Params* __restrict__ stage_cost_p = nullptr,
    const unsigned* __restrict__ stage_cost_mask = nullptr,
    float* __restrict__ global_q_nl = nullptr
) {
    const int branch = MultiBranch ? (int)blockIdx.y : 0;
    if (d_sqp_done && d_sqp_done[branch]) return;

    using Traits = ModelTraits<Model>;
    using Layout = WarpLinLayout<Model, Cost>;
    constexpr int NX       = Traits::NX;
    constexpr int NU_EFF   = Layout::NU_EFF;
    constexpr int NB_EFF   = Layout::NB_EFF;
    constexpr int NB_H     = Layout::NB_H;
    constexpr int N_DIAG_H = Layout::N_DIAG_H;
    constexpr int SZ_HI    = Layout::SZ_HI;
    constexpr int NX_BAR   = Traits::NX_BAR;
    constexpr int N_DUAL   = Traits::N_DUAL;
    static_assert(Layout::BYTES <= Layout::MAX_OPTIN_SMEM,
                  "Per-stage linearization workspace exceeds the shared memory any GPU allows per block (use IS_LTI or a smaller NX_PHYS)");

    extern __shared__ __align__(16) unsigned char lw_raw[];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    const int k = blockIdx.x * Layout::WPB + warp;
    if (k >= N) return;

    if constexpr (MultiBranch) {
        global_x_traj += (size_t)branch * (N + 1) * NX_BAR;
        sv            += branch;
        global_A      += (size_t)branch * N * Traits::SZ_A;
        global_B      += (size_t)branch * N * Traits::SZ_B;
        global_Et     += (size_t)branch * N * Traits::SZ_E;
        global_Hi     += (size_t)branch * N * SZ_HI;
        global_ATr    += (size_t)branch * N * Traits::SZ_ATR;
        global_JB     += (size_t)branch * N * Traits::SZ_JB;
        if constexpr (Cost::HAS_NONLINEAR) {
            global_q_nl += (size_t)branch * N * Cost::WIDTH;
        }
    }

    // Per-warp shared memory workspace: persistent (Ab, Bb, Eb) followed by overlaid
    // Phase-A discretization scratch and Phase-C Cholesky scratch (H, L, Li, piv).
    unsigned char* const w_base = lw_raw + warp * Layout::BYTES;
    float* const Ab = (float*)w_base;          // NB_EFF x NB_EFF
    float* const Bb = Ab + Layout::NBB;        // NB_EFF x NU_EFF
    float* const Eb = Bb + Layout::NBU;        // NB_EFF

    float* const ov = (float*)(w_base + Layout::OVERLAY_OFF);

    // Phase-A pointers (discretization, live through Step 3)
    float* const Ad  = ov;
    float* const T2  = Ad + Layout::NXX;
    float* const J   = T2 + Layout::NXX;       // EXACT_RK4: J (P aliases J after RK4); RK2: aliases Ac
    float* const Ac  = J;
    float* const Sx  = J  + Layout::NXX;       // EXACT_RK4: Sx; RK2: aliases T1 (P aliases T1 after Taylor)
    float* const T1  = Sx;
    float* const P   = Traits::EXACT_RK4_JACOBIAN ? J : T1;

    float* const Bd  = Sx + Layout::NXX;
    float* const B2  = Bd + Layout::NXU;
    float* const Ju  = B2 + Layout::NXU;       // RK2: aliases Bc
    float* const Bc  = Ju;
    float* const Su  = Traits::EXACT_RK4_JACOBIAN ? (Ju + Layout::NXU) : Ju;

    float* const xk  = Traits::EXACT_RK4_JACOBIAN ? (Su + Layout::NXU) : (Bc + Layout::NXU);
    float* const uk  = xk + NX;
    float* const xs  = uk + NU_EFF;
    float* const xn  = xs + NX;
    float* const raw = Traits::EXACT_RK4_JACOBIAN ? xn : (xn + NX);
    float* const kst = Traits::EXACT_RK4_JACOBIAN ? (xn + NX) : (raw + NX);

    // Phase-C pointers (Cholesky H^-1 & S^-1, live in Steps 4-5 after Phase-A is dead)
    float* const H   = ov;
    float* const L   = H  + Layout::NBB_H;
    float* const Li  = L  + Layout::NBB_H;
    float* const piv = Li + Layout::NBB_H;

    // 1. Load clamped and unscaled operating point
    for (int i = lane; i < NX; i += 32) {
        xk[i] = (PerNode ? clamp_to_bounds(sv, k, i, global_x_traj[k * NX_BAR + i])
                         : fmaxf(sv->XMin[i], fminf(sv->XMax[i], global_x_traj[k * NX_BAR + i]))) * sv->EInvVec[i];
    }
    for (int c = lane; c < NU_EFF; c += 32) {
        uk[c] = (PerNode ? clamp_to_bounds(sv, k + 1, NX + c, global_x_traj[(k + 1) * NX_BAR + NX + c])
                         : fmaxf(sv->XMin[NX + c], fminf(sv->XMax[NX + c], global_x_traj[(k + 1) * NX_BAR + NX + c]))) * sv->EInvVec[NX + c];
    }
    __syncwarp();

    // 2. Discretize continuous dynamics
    if constexpr (Traits::EXACT_RK4_JACOBIAN) {
        const float rk_w[4] = {1.0f / 6.0f, 1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 6.0f};
        const float rk_a[4] = {0.0f, 0.5f, 0.5f, 1.0f};

        for (int i = lane; i < NX; i += 32) xn[i] = xk[i];
        for (int i = lane; i < Layout::NXX; i += 32) {
            Ad[i] = (i % (NX + 1) == 0) ? 1.0f : 0.0f;
            T2[i] = 0.0f;
        }
        for (int i = lane; i < Layout::NXU; i += 32) {
            Bd[i] = 0.0f;
            B2[i] = 0.0f;
        }
        __syncwarp();

        for (int st = 0; st < 4; ++st) {
            const float a_dt = rk_a[st] * dt;
            for (int i = lane; i < NX; i += 32) xs[i] = (st == 0) ? xk[i] : (xk[i] + a_dt * kst[i]);
            for (int i = lane; i < Layout::NXX; i += 32) {
                float id = (i % (NX + 1) == 0) ? 1.0f : 0.0f;
                Sx[i] = (st == 0) ? id : (id + a_dt * T2[i]);
            }
            for (int i = lane; i < Layout::NXU; i += 32) Su[i] = (st == 0) ? 0.0f : (a_dt * B2[i]);
            __syncwarp();

            if constexpr (Traits::HAS_WARP_DYNAMICS && Traits::HAS_WARP_JACOBIAN) {
                Model::dynamics_warp(xs, uk, kst, mp, lane);
                Model::jacobian_warp(xs, uk, J, Ju, mp, lane);
            } else if constexpr (Traits::FINITE_DIFF_JACOBIAN) {
                if (lane == 0) Model::dynamics(xs, uk, kst, mp);
                finite_diff_jacobian_warp<Model>(xs, uk, J, Ju, mp, lane);
            } else if constexpr (Traits::HAS_WARP_JACOBIAN) {
                if (lane == 0) Model::dynamics(xs, uk, kst, mp);
                Model::jacobian_warp(xs, uk, J, Ju, mp, lane);
            } else {
                if (lane == 0) {
                    Model::dynamics(xs, uk, kst, mp);
                    Model::jacobian(xs, uk, J, Ju, mp);
                }
            }
            __syncwarp();

            for (int r = lane; r < NX; r += 32) {
                for (int c = 0; c < NX; ++c) {
                    float s = 0.0f;
                    for (int q = 0; q < NX; ++q) s += J[r * NX + q] * Sx[q * NX + c];
                    T2[r * NX + c] = s;
                }
                for (int c = 0; c < NU_EFF; ++c) {
                    float s = Ju[r * NU_EFF + c];
                    for (int q = 0; q < NX; ++q) s += J[r * NX + q] * Su[q * NU_EFF + c];
                    B2[r * NU_EFF + c] = s;
                }
            }
            __syncwarp();

            const float w_dt = rk_w[st] * dt;
            for (int i = lane; i < NX; i += 32)          xn[i] += w_dt * kst[i];
            for (int i = lane; i < Layout::NXX; i += 32) Ad[i] += w_dt * T2[i];
            for (int i = lane; i < Layout::NXU; i += 32) Bd[i] += w_dt * B2[i];
            __syncwarp();
        }
    } else {
        // RK2 midpoint Jacobian + 4-term Taylor discretization + RK4 propagation
        if constexpr (Traits::HAS_WARP_DYNAMICS) {
            Model::dynamics_warp(xk, uk, kst, mp, lane);
            __syncwarp();
            rk4_stage_point_warp<Model>(xk, kst, 0.5f * dt, xs, mp, lane);
            if constexpr (!Traits::FINITE_DIFF_JACOBIAN && !Traits::HAS_WARP_JACOBIAN) {
                if (lane == 0) Model::jacobian(xs, uk, J, Ju, mp);
            }
        } else if (lane == 0) {
            Model::dynamics(xk, uk, kst, mp);
            for (int i = 0; i < NX; ++i) xs[i] = xk[i] + 0.5f * dt * kst[i];
            if constexpr (Traits::HAS_STATE_PROJECTION) Model::project_state(xs, mp);
            if constexpr (!Traits::FINITE_DIFF_JACOBIAN && !Traits::HAS_WARP_JACOBIAN) {
                Model::jacobian(xs, uk, J, Ju, mp);
            }
        }
        __syncwarp();
        if constexpr (Traits::FINITE_DIFF_JACOBIAN) {
            finite_diff_jacobian_warp<Model>(xs, uk, J, Ju, mp, lane);
            __syncwarp();
        } else if constexpr (Traits::HAS_WARP_JACOBIAN) {
            Model::jacobian_warp(xs, uk, J, Ju, mp, lane);
            __syncwarp();
        }

        for (int i = lane; i < Layout::NXX; i += 32) {
            Ac[i] = J[i] * dt;
            T1[i] = (i % (NX + 1) == 0) ? 1.0f : 0.0f;
            Ad[i] = T1[i];
        }
        for (int i = lane; i < Layout::NXU; i += 32) {
            Bc[i] = Ju[i] * dt;
            Bd[i] = 0.0f;
        }
        __syncwarp();

        for (int it = 1; it <= 4; ++it) {
            for (int r = lane; r < NX; r += 32) {
                for (int c = 0; c < NX; ++c) {
                    float sum = 0.0f;
                    for (int q = 0; q < NX; ++q) sum += T1[r * NX + q] * Ac[q * NX + c];
                    T2[r * NX + c] = fmaxf(-1e10f, fminf(1e10f, sum / (float)it));
                }
                for (int c = 0; c < NU_EFF; ++c) {
                    float sb = 0.0f;
                    for (int q = 0; q < NX; ++q) sb += T1[r * NX + q] * Bc[q * NU_EFF + c];
                    B2[r * NU_EFF + c] = sb / (float)it;
                }
            }
            __syncwarp();
            for (int i = lane; i < Layout::NXX; i += 32) { T1[i] = T2[i]; Ad[i] += T2[i]; }
            for (int i = lane; i < Layout::NXU; i += 32) Bd[i] += B2[i];
            __syncwarp();
        }

        if constexpr (Traits::HAS_WARP_DYNAMICS) {
            for (int st = 1; st < 4; ++st) { // k1 is known from the midpoint step
                rk4_stage_point_warp<Model>(xk, kst + (st - 1) * NX, (st == 3) ? dt : 0.5f * dt, xs, mp, lane);
                Model::dynamics_warp(xs, uk, kst + st * NX, mp, lane);
                __syncwarp();
            }
            for (int i = lane; i < NX; i += 32) {
                raw[i] = xk[i] + (dt / 6.0f) * (kst[i] + 2.0f * kst[NX + i] + 2.0f * kst[2 * NX + i] + kst[3 * NX + i]);
                xn[i]  = raw[i];
            }
            if constexpr (Traits::HAS_STATE_PROJECTION) {
                __syncwarp();
                if (lane == 0) {
                    Model::project_state(xn, mp);
                    Model::project_jacobian(raw, P, mp);
                }
            }
        } else if (lane == 0) {
            float* k1 = kst; // already holds Model::dynamics(xk, uk, kst, mp) from midpoint step
            float* k2 = kst + NX;
            float* k3 = kst + 2 * NX;
            float* k4 = kst + 3 * NX;
            for (int i = 0; i < NX; ++i) xs[i] = xk[i] + 0.5f * dt * k1[i];
            if constexpr (Traits::HAS_STATE_PROJECTION) Model::project_state(xs, mp);
            Model::dynamics(xs, uk, k2, mp);
            for (int i = 0; i < NX; ++i) xs[i] = xk[i] + 0.5f * dt * k2[i];
            if constexpr (Traits::HAS_STATE_PROJECTION) Model::project_state(xs, mp);
            Model::dynamics(xs, uk, k3, mp);
            for (int i = 0; i < NX; ++i) xs[i] = xk[i] + dt * k3[i];
            if constexpr (Traits::HAS_STATE_PROJECTION) Model::project_state(xs, mp);
            Model::dynamics(xs, uk, k4, mp);
            for (int i = 0; i < NX; ++i) {
                raw[i] = xk[i] + (dt / 6.0f) * (k1[i] + 2.0f * k2[i] + 2.0f * k3[i] + k4[i]);
                xn[i]  = raw[i];
            }
            if constexpr (Traits::HAS_STATE_PROJECTION) {
                Model::project_state(xn, mp);
                Model::project_jacobian(raw, P, mp);
            }
        }
        __syncwarp();
    }

    if constexpr (Traits::HAS_STATE_PROJECTION) {
        if constexpr (Traits::EXACT_RK4_JACOBIAN) {
            if (lane == 0) {
                Model::project_jacobian(xn, P, mp);
                Model::project_state(xn, mp);
            }
            __syncwarp();
        }
        for (int r = lane; r < NX; r += 32) {
            for (int c = 0; c < NX; ++c) {
                float s = 0.0f;
                for (int q = 0; q < NX; ++q) s += P[r * NX + q] * Ad[q * NX + c];
                T2[r * NX + c] = s;
            }
            for (int c = 0; c < NU_EFF; ++c) {
                float s = 0.0f;
                for (int q = 0; q < NX; ++q) s += P[r * NX + q] * Bd[q * NU_EFF + c];
                B2[r * NU_EFF + c] = s;
            }
        }
        __syncwarp();
        for (int i = lane; i < Layout::NXX; i += 32) Ad[i] = T2[i];
        for (int i = lane; i < Layout::NXU; i += 32) Bd[i] = B2[i];
        __syncwarp();
    }

    // 3. Velocity-form extension and diagonal scaling E
    for (int r = lane; r < NB_EFF; r += 32) {
        if (r < NX) {
            float Ax = 0.0f;
            for (int c = 0; c < NX; ++c) {
                Ab[r * NB_EFF + c] = Ad[r * NX + c];
                Ax += Ad[r * NX + c] * xk[c];
            }
            float e = xn[r] - Ax;
            for (int c = 0; c < NU_EFF; ++c) {
                Ab[r * NB_EFF + NX + c] = Bd[r * NU_EFF + c];
                Bb[r * NU_EFF + c]      = Bd[r * NU_EFF + c];
                e -= Bd[r * NU_EFF + c] * uk[c];
            }
            Eb[r] = e * sv->EVec[r];
        } else {
            for (int c = 0; c < NB_EFF; ++c) Ab[r * NB_EFF + c] = (c == r) ? 1.0f : 0.0f;
            for (int c = 0; c < NU_EFF; ++c) Bb[r * NU_EFF + c] = (c == r - NX) ? 1.0f : 0.0f;
            Eb[r] = 0.0f;
        }
        for (int c = 0; c < NB_EFF; ++c) Ab[r * NB_EFF + c] *= sv->EVec[r] * sv->EInvVec[c];
        for (int c = 0; c < NU_EFF; ++c) Bb[r * NU_EFF + c] *= sv->EVec[r] * sv->EInvVec[NX + c];
    }
    __syncwarp();

    if constexpr (Traits::BLOCK_DIAGONAL_DUALS) {
        for (int i = lane; i < Traits::SZ_A; i += 32)   global_A[k * Traits::SZ_A + i]   = Ab[i];
        for (int i = lane; i < Traits::SZ_B; i += 32)   global_B[k * Traits::SZ_B + i]   = Bb[i];
        for (int i = lane; i < Traits::SZ_E; i += 32)   global_Et[k * Traits::SZ_E + i]  = Eb[i];
        for (int i = lane; i < Traits::SZ_ATR; i += 32) {
            int col = i / NX;
            int row = i % NX;
            global_ATr[k * Traits::SZ_ATR + col * NX + row] = Ab[row * NB_EFF + col] * sv->RhoVec[row];
        }
    } else {
        for (int i = lane; i < Traits::SZ_A; i += 32)   global_A[k * Traits::SZ_A + i]   = Ab[i];
        for (int i = lane; i < Traits::SZ_B; i += 32) {
            // BIG_LAYOUT stores B transposed ([c][r]) for coalesced ADMM reads (matches lti_precompute)
            if constexpr (Traits::BIG_LAYOUT) global_B[k * Traits::SZ_B + (i % NU_EFF) * NX_BAR + (i / NU_EFF)] = Bb[i];
            else                              global_B[k * Traits::SZ_B + i] = Bb[i];
        }
        for (int i = lane; i < Traits::SZ_E; i += 32)   global_Et[k * Traits::SZ_E + i]  = Eb[i];
        for (int i = lane; i < Traits::SZ_ATR; i += 32) {
            int r = i / NX_BAR;
            int c = i % NX_BAR;
            global_ATr[k * Traits::SZ_ATR + c * NX_BAR + r] = Ab[i] * sv->RhoVec[r];
        }
    }

    // 4. Per-stage Hessian inverse H^-1 via parallel warp Cholesky (with optional nonlinear cost)
    const int hi = (k > 0) ? (k - 1) : (N - 1);
    const float* qd = PerNode ? stage_cost_weights(sv, hi, N) : ((hi == N - 1) ? sv->QFinal : sv->QDiag);
    const bool useA = (k > 0);

    if constexpr (Cost::HAS_NONLINEAR) {
        constexpr int CW = Cost::WIDTH;
        const int node = hi + 1;
        float* const w_bar   = H + Layout::NBB_H;
        float* const g_nl    = w_bar + CW;
        float* const scratch = g_nl + CW;
        for (int i = lane; i < Layout::NBB_H; i += 32) H[i] = 0.0f;
        for (int i = lane; i < CW; i += 32) {
            const float raw_v = global_x_traj[node * NX_BAR + i];
            w_bar[i] = (PerNode ? clamp_to_bounds(sv, node, i, raw_v)
                                : fmaxf(sv->XMin[i], fminf(sv->XMax[i], raw_v))) * sv->EInvVec[i];
            g_nl[i] = 0.0f;
        }
        __syncwarp();
        const typename Cost::Params& cp_n = stage_cost_p ? stage_cost_p[node] : cost_p;
        const unsigned cmask = stage_cost_mask ? stage_cost_mask[node] : ~0u;
        Cost::accumulate_warp(w_bar, cp_n, cmask, g_nl, H, NB_H, scratch, lane);
        for (int r = lane; r < CW; r += 32) {
            float Hw = 0.0f;
            for (int c = 0; c < CW; ++c) Hw += H[r * NB_H + c] * w_bar[c];
            global_q_nl[hi * CW + r] = sv->EInvVec[r] * (Hw - g_nl[r]);
        }
        __syncwarp();
    }

    for (int r = lane; r < NB_H; r += 32) {
        for (int c = 0; c < NB_H; ++c) {
            float val = (r == c) ? (qd[r] + sv->RhoVec[r]) : 0.0f;
            if constexpr (Cost::HAS_NONLINEAR) {
                if (r < Cost::WIDTH && c < Cost::WIDTH) {
                    val += H[r * NB_H + c] * sv->EInvVec[r] * sv->EInvVec[c];
                }
            }
            if (useA) {
                if (r < NB_EFF && c < NB_EFF) {
                    float dot = 0.0f;
                    for (int m = 0; m < NB_EFF; ++m) {
                        dot += Ab[m * NB_EFF + r] * sv->RhoVec[m] * Ab[m * NB_EFF + c];
                    }
                    val += dot;
                } else if (r == c) {
                    // Passive aux entries have identity dynamics in A_bar
                    val += sv->RhoVec[r];
                }
            }
            H[r * NB_H + c] = val;
        }
    }
    __syncwarp();

    warp_spd_inverse(H, L, Li, piv, H, NB_H, lane);

    for (int i = lane; i < Layout::NBB_H; i += 32) {
        global_Hi[hi * SZ_HI + i] = H[i];
    }
    if constexpr (Traits::BLOCK_DIAGONAL_DUALS) {
        for (int d = lane; d < N_DIAG_H; d += 32) {
            int idx = NB_H + d;
            float h_diag = qd[idx] + sv->RhoVec[idx] * (useA ? 2.0f : 1.0f);
            global_Hi[hi * SZ_HI + Layout::NBB_H + d] = 1.0f / fmaxf(h_diag, 1e-30f);
        }
    }
    __syncwarp();

    // 5. Input gain JB = S^-1 * B_bar^T * R via parallel warp Cholesky (reusing H, L, Li)
    for (int r = lane; r < NU_EFF; r += 32) {
        for (int c = 0; c < NU_EFF; ++c) {
            float v = (r == c) ? sv->WduDiag[r] : 0.0f;
            for (int m = 0; m < NB_EFF; ++m) {
                v += Bb[m * NU_EFF + r] * sv->RhoVec[m] * Bb[m * NU_EFF + c];
            }
            H[r * NU_EFF + c] = v;
        }
    }
    __syncwarp();

    warp_spd_inverse(H, L, Li, piv, H, NU_EFF, lane);

    for (int i = lane; i < NU_EFF * NB_EFF; i += 32) {
        int r = i / NB_EFF;
        int c = i % NB_EFF;
        float sum = 0.0f;
        for (int m = 0; m < NU_EFF; ++m) sum += H[r * NU_EFF + m] * Bb[c * NU_EFF + m];
        // BIG_LAYOUT stores JB transposed ([c][r]) for coalesced ADMM reads (matches lti_precompute)
        if constexpr (Traits::BIG_LAYOUT && !Traits::BLOCK_DIAGONAL_DUALS) global_JB[k * Traits::SZ_JB + c * NU_EFF + r] = sum * sv->RhoVec[c];
        else                                                              global_JB[k * Traits::SZ_JB + i] = sum * sv->RhoVec[c];
    }
    if constexpr (Traits::BLOCK_DIAGONAL_DUALS) {
        for (int d = lane; d < N_DUAL; d += 32) {
            int u_idx = NU_EFF + d;
            float rho_d = sv->RhoVec[NX + u_idx];
            global_JB[k * Traits::SZ_JB + NU_EFF * NB_EFF + d] = rho_d / fmaxf(sv->WduDiag[u_idx] + rho_d, 1e-30f);
        }
    }
}

// ============================================
//      LTI NONLINEAR COST HESSIAN/GRADIENT UPDATE KERNEL (IS_LTI && Cost::HAS_NONLINEAR)
// ============================================
// For LTI models, A, B, Et, ATr, JB are constant and precomputed once; only H_k^-1 and q_nl change
// per SQP iteration when a nonlinear cost is attached.
template <typename Model, typename Cost>
struct LtiCostLayout {
    using Traits = ModelTraits<Model>;
    static constexpr int NB  = Traits::NX_BAR;
    static constexpr int NBB = NB * NB;
    static constexpr int CHOL_FLOATS = 3 * NBB + 2;
    static constexpr int COST_FLOATS = NBB + 2 * Cost::WIDTH + Cost::WARP_SMEM_FLOATS;
    static constexpr int FLOATS      = (CHOL_FLOATS > COST_FLOATS) ? CHOL_FLOATS : COST_FLOATS;
    static constexpr int align16(int b) { return (b + 15) & ~15; }
    static constexpr int BYTES        = align16(FLOATS * (int)sizeof(float));
    static constexpr int WPB_MAX      = 4;
    static constexpr int DEFAULT_SMEM = 48 * 1024;
    static constexpr int WPB          = (DEFAULT_SMEM / BYTES) < 1 ? 1 :
                                        ((DEFAULT_SMEM / BYTES) > WPB_MAX ? WPB_MAX : (DEFAULT_SMEM / BYTES));
    static constexpr int SMEM         = WPB * BYTES;
};

template <typename Model, typename Cost, bool PerNode = false, bool MultiBranch = false>
__global__ void __launch_bounds__(32 * LtiCostLayout<Model, Cost>::WPB_MAX) nonlinear_cost_lti_kernel(
    int N,
    const float* __restrict__ global_x_traj,
    const SolverVectors<ModelTraits<Model>::NX_BAR, ModelTraits<Model>::NU>* __restrict__ sv,
    const float* __restrict__ global_A, // single constant LTI A_bar (NB x NB)
    float* __restrict__ global_Hi,
    float* __restrict__ global_q_nl,
    const int* __restrict__ d_sqp_done,
    typename Cost::Params cost_p,
    const typename Cost::Params* __restrict__ stage_cost_p,
    const unsigned* __restrict__ stage_cost_mask
) {
    const int branch = MultiBranch ? (int)blockIdx.y : 0;
    if (d_sqp_done && d_sqp_done[branch]) return;

    using Traits = ModelTraits<Model>;
    using Layout = LtiCostLayout<Model, Cost>;
    constexpr int NB = Traits::NX_BAR;
    constexpr int CW = Cost::WIDTH;

    extern __shared__ __align__(16) unsigned char lc_raw[];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int hi   = blockIdx.x * Layout::WPB + warp;
    if (hi >= N) return;

    if constexpr (MultiBranch) {
        global_x_traj += (size_t)branch * (N + 1) * NB;
        sv            += branch;
        global_Hi     += (size_t)branch * N * Traits::SZ_HI;
        global_q_nl   += (size_t)branch * N * CW;
    }

    float* const H       = (float*)(lc_raw + warp * Layout::BYTES);
    float* const L       = H + Layout::NBB;
    float* const Li      = L + Layout::NBB;
    float* const piv     = Li + Layout::NBB;
    float* const w_bar   = H + Layout::NBB;
    float* const g_nl    = w_bar + CW;
    float* const scratch = g_nl + CW;

    const int node = hi + 1;
    for (int i = lane; i < Layout::NBB; i += 32) H[i] = 0.0f;
    for (int i = lane; i < CW; i += 32) {
        const float raw_v = global_x_traj[node * NB + i];
        w_bar[i] = (PerNode ? clamp_to_bounds(sv, node, i, raw_v)
                            : fmaxf(sv->XMin[i], fminf(sv->XMax[i], raw_v))) * sv->EInvVec[i];
        g_nl[i] = 0.0f;
    }
    __syncwarp();

    const typename Cost::Params& cp_n = stage_cost_p ? stage_cost_p[node] : cost_p;
    const unsigned cmask = stage_cost_mask ? stage_cost_mask[node] : ~0u;
    Cost::accumulate_warp(w_bar, cp_n, cmask, g_nl, H, NB, scratch, lane);
    for (int r = lane; r < CW; r += 32) {
        float Hw = 0.0f;
        for (int c = 0; c < CW; ++c) Hw += H[r * NB + c] * w_bar[c];
        global_q_nl[hi * CW + r] = sv->EInvVec[r] * (Hw - g_nl[r]);
    }
    __syncwarp();

    const float* qd = PerNode ? stage_cost_weights(sv, hi, N) : ((hi == N - 1) ? sv->QFinal : sv->QDiag);
    const bool useA = (hi < N - 1);
    for (int r = lane; r < NB; r += 32) {
        for (int c = 0; c < NB; ++c) {
            float val = (r == c) ? (qd[r] + sv->RhoVec[r]) : 0.0f;
            if (r < CW && c < CW) val += H[r * NB + c] * sv->EInvVec[r] * sv->EInvVec[c];
            if (useA) {
                float dot = 0.0f;
                for (int m = 0; m < NB; ++m) dot += global_A[m * NB + r] * sv->RhoVec[m] * global_A[m * NB + c];
                val += dot;
            }
            H[r * NB + c] = val;
        }
    }
    __syncwarp();

    warp_spd_inverse(H, L, Li, piv, H, NB, lane);
    for (int i = lane; i < Layout::NBB; i += 32) global_Hi[hi * Traits::SZ_HI + i] = H[i];
}

} // namespace cuda_mpc

