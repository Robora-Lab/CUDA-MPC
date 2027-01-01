// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/Robora-Lab/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
// B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
// arXiv:2608.03051, 2026.
//
// fused_admm_kernel: one kernel runs all ADMM iterations of a QP subproblem for every horizon node in
// parallel (x-update, constraint-copy projections, consensus z-update and dual updates).

#pragma once

#include "../common.cuh"
#include "../linalg.cuh"

namespace cuda_mpc {

namespace detail {
// Fast-math-safe finiteness test (exponent bits not all 1)
__device__ __forceinline__ bool is_finite_bits(float v) {
    return (__float_as_uint(v) & 0x7f800000u) != 0x7f800000u;
}

// GPU-scope PTX relaxed/release 32-bit global ops for fence-free sentinel handoffs.
// Uses .relaxed.gpu (LDG/STG.E.STRONG.GPU: coherent L2 bypass without L1 CCTL.IVALL flush)
// for sentinel slots and spin polls, matching the P2P halo mailboxes.
__device__ __forceinline__ void st_relaxed_u32(unsigned* p, unsigned v) {
#if __CUDA_ARCH__ >= 700
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    *(volatile unsigned*)p = v;
#endif
}

__device__ __forceinline__ unsigned ld_relaxed_u32(const unsigned* p) {
#if __CUDA_ARCH__ >= 700
    unsigned v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    return *(const volatile unsigned*)p;
#endif
}

// The same for 64-bit words: a float with the iteration it belongs to, so that slots need no reset between iterations
__device__ __forceinline__ void st_relaxed_u64(unsigned long long* p, unsigned long long v) {
#if __CUDA_ARCH__ >= 700
    asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
#else
    *(volatile unsigned long long*)p = v;
#endif
}

__device__ __forceinline__ unsigned long long ld_relaxed_u64(const unsigned long long* p) {
#if __CUDA_ARCH__ >= 700
    unsigned long long v;
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
#else
    return *(const volatile unsigned long long*)p;
#endif
}

__device__ __forceinline__ void st_tagged(unsigned long long* slot, unsigned tag, float v) {
    st_relaxed_u64(slot, ((unsigned long long)tag << 32) | (unsigned long long)__float_as_uint(v));
}

__device__ __forceinline__ float ld_tagged(const unsigned long long* slot, unsigned tag) { // waits for the tag
    unsigned long long word;
    do { word = ld_relaxed_u64(slot); } while ((unsigned)(word >> 32) != tag);
    return __uint_as_float((unsigned)word);
}

// Block 0, warp 0: own + the slots 1 .. n_blocks - 1 of the other blocks, loaded in parallel (sum on lane 0)
__device__ __forceinline__ float gather_tagged_sum(const unsigned long long* slots, int n_blocks, unsigned tag, float own) {
    const int lane = threadIdx.x & 31;
    const int w0   = min(32, (int)blockDim.x);
    float sum = (lane == 0) ? own : 0.0f;
    for (int b = (lane == 0) ? w0 : lane; b < n_blocks; b += w0) sum += ld_tagged(slots + b, tag);
    return warp_reduce_sum(sum);
}

// Encode a non-negative residual for a sentinel slot: non-finite -> -1.0f (never collides with 0xFFFFFFFF)
__device__ __forceinline__ unsigned encode_residual(float v) {
    return __float_as_uint(is_finite_bits(v) ? v : -1.0f);
}

// Block-wide sum into thread 0 using a single 32-float shared scratch array.
// Caller must __syncthreads() before reusing s_warp_sums.
__device__ __forceinline__ float block_reduce_sum(float val, float* s_warp_sums) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    float wsum = warp_reduce_sum(val);
    if (lane == 0) s_warp_sums[wid] = wsum;
    __syncthreads();
    float bsum = 0.0f;
    if (wid == 0) {
        const int num_warps = (blockDim.x + 31) / 32;
        bsum = warp_reduce_sum((lane < num_warps) ? s_warp_sums[lane] : 0.0f);
    }
    return bsum;
}

// Block-0 warp-0 parallel gather of peer blocks' sentinel slots 1..n_blocks-1 (resets each to 0xFFFFFFFF).
// Issues all peer loads concurrently into coherent L2 without L1 invalidation (CCTL.IVALL).
// Returns finite sum (or canonical NaN if any block reported non-finite) on lane 0 of warp 0.
__device__ __forceinline__ float gather_sentinel_slots(unsigned* slots, int n_blocks, float self_val) {
    const int lane = threadIdx.x & 31;
    const int w0   = min(32, (int)blockDim.x);
    const unsigned mask = (w0 >= 32) ? 0xffffffffu : ((1u << w0) - 1u);
    const bool self_fin = (lane == 0) ? is_finite_bits(self_val) : true;
    float lane_sum = (lane == 0 && self_fin) ? self_val : 0.0f;
    int   has_nf   = (lane == 0 && !self_fin) ? 1 : 0;
    for (int b = (lane == 0 ? w0 : lane); b < n_blocks; b += w0) {
        unsigned bits;
        do { bits = ld_relaxed_u32(slots + b); } while (bits == 0xFFFFFFFFu);
        st_relaxed_u32(slots + b, 0xFFFFFFFFu);
        const float v = __uint_as_float(bits);
        if (v < 0.0f) has_nf = 1;
        else          lane_sum += v;
    }
    const float total  = warp_reduce_sum(lane_sum);
    const bool  any_nf = (__any_sync(mask, has_nf) != 0);
    return any_nf ? __int_as_float(0x7fc00000) : total;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, off));
    }
    return val;
}

// Block-wide max into thread 0 reusing s_warp_sums. Caller must __syncthreads() before/after reuse.
__device__ __forceinline__ float block_reduce_max(float val, float* s_warp_sums) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    float wmax = warp_reduce_max(val);
    if (lane == 0) s_warp_sums[wid] = wmax;
    __syncthreads();
    float bmax = 0.0f;
    if (wid == 0) {
        const int num_warps = (blockDim.x + 31) / 32;
        bmax = warp_reduce_max((lane < num_warps) ? s_warp_sums[lane] : 0.0f);
    }
    return bmax;
}

// Block-0 warp-0 parallel max gather of peer blocks' sentinel slots 1..n_blocks-1 (resets to 0xFFFFFFFF).
__device__ __forceinline__ float gather_sentinel_max(unsigned* slots, int n_blocks, float self_val) {
    const int lane = threadIdx.x & 31;
    const int w0   = min(32, (int)blockDim.x);
    const unsigned mask = (w0 >= 32) ? 0xffffffffu : ((1u << w0) - 1u);
    const bool self_fin = (lane == 0) ? is_finite_bits(self_val) : true;
    float lane_max = (lane == 0 && self_fin) ? self_val : 0.0f;
    int   has_nf   = (lane == 0 && !self_fin) ? 1 : 0;
    for (int b = (lane == 0 ? w0 : lane); b < n_blocks; b += w0) {
        unsigned bits;
        do { bits = ld_relaxed_u32(slots + b); } while (bits == 0xFFFFFFFFu);
        st_relaxed_u32(slots + b, 0xFFFFFFFFu);
        const float v = __uint_as_float(bits);
        if (v < 0.0f) has_nf = 1;
        else          lane_max = fmaxf(lane_max, v);
    }
    const float total  = warp_reduce_max(lane_max);
    const bool  any_nf = (__any_sync(mask, has_nf) != 0);
    return any_nf ? __int_as_float(0x7fc00000) : total;
}
} // namespace detail

// Dynamic shared memory requirement (bytes) for fused_admm_kernel
template <typename Model, typename Constraint, int QnlWidth = 0>
constexpr size_t admm_shared_mem_bytes(int N_L, bool cache_mats, bool per_node = false) {
    using Traits  = ModelTraits<Model>;
    using HLayout = HessianLayout<Model, QnlWidth>;
    constexpr int NX_BAR   = Traits::NX_BAR;
    constexpr int NU       = Traits::NU;
    constexpr int N_GLOBAL = Traits::N_GLOBAL;
    constexpr bool CONS_SHARED  = (Constraint::COPIES > 0 && Constraint::DATA_SIZE > 0);
    constexpr bool CONS_UNIFORM = !detail::traj_dependent_of<Constraint>::value;
    constexpr int CONS_SMEM_PER_STAGE =
        (Constraint::COPIES > 0)
            ? (2 * Constraint::COPIES * NX_BAR + 2 * Constraint::PAIRS)
            : 0;
    const size_t global_floats = (N_GLOBAL > 0) ? ((size_t)(N_L + 1) * N_GLOBAL) : 0;
    const size_t base_floats =
        (size_t)5 * (N_L + 1) * NX_BAR +
        (size_t)3 * N_L * NX_BAR +
        (size_t)N_L * NU +
        (size_t)N_L * CONS_SMEM_PER_STAGE +
        global_floats;
    const size_t cons_floats = (cache_mats && CONS_SHARED)
        ? ((CONS_UNIFORM && !per_node) ? (size_t)Constraint::DATA_SIZE : (size_t)N_L * Constraint::DATA_SIZE)
        : 0;
    const size_t mat_floats = cache_mats
        ? ((size_t)N_L * HLayout::SZ_HI + (size_t)N_L * Traits::SZ_JB + cons_floats)
        : 0;
    return (base_floats + mat_floats) * sizeof(float);
}

// ---- Early end of a multi-branch solve (grace: the SqpGrace entries of d_sqp_done) ----
namespace detail {
// At a convergence check after `iters` ADMM iterations, `stop` telling whether the branch ends here by itself: true if
// the incumbent took no more iterations than that. The incumbent itself publishes that it goes on.
__device__ __forceinline__ bool sqp_grace_stop(int* grace, int branch, int sqp_idx, int iters, bool stop) {
    const int incumbent = grace[SqpGrace::INCUMBENT];
    if (incumbent < 0 || grace[SqpGrace::WINDOW] != 0) return false;
    unsigned* const progress = reinterpret_cast<unsigned*>(grace + SqpGrace::PROGRESS);
    const unsigned  here     = (unsigned)SqpGrace::progress(sqp_idx, iters);
    if (branch == incumbent) {
        if (!stop) st_relaxed_u32(progress, here);
        return false;
    }
    if (stop) return false;
    unsigned at;
    do { at = ld_relaxed_u32(progress); } while (at < here); // all blocks of the launch run at once, so this ends
    __threadfence();
    return at == (unsigned)SqpGrace::progress(sqp_idx + 1, 0) && (int)ld_relaxed_u32(reinterpret_cast<unsigned*>(grace + SqpGrace::STOP_ITER)) <= iters;
}

// At the end of a branch's SQP iteration: the incumbent publishes its ADMM iterations, and opens the window once it has
// converged
__device__ __forceinline__ void sqp_grace_finish(int* grace, int branch, int sqp_idx, int iters, bool converged, bool finite) {
    if (branch != grace[SqpGrace::INCUMBENT]) return;
    if (converged) grace[SqpGrace::DEADLINE] = sqp_idx + grace[SqpGrace::WINDOW];
    st_relaxed_u32(reinterpret_cast<unsigned*>(grace + SqpGrace::STOP_ITER), (unsigned)(finite ? iters : SqpGrace::NONE));
    __threadfence();
    st_relaxed_u32(reinterpret_cast<unsigned*>(grace + SqpGrace::PROGRESS),
                   (unsigned)SqpGrace::progress(sqp_idx + 1, 0));
}
} // namespace detail

// ============================================
//      UNIFIED COOPERATIVE MULTI-BLOCK ADMM KERNEL
// ============================================
// Single compile-time-specialized kernel supporting:
//   - Shared-memory matrix cache (CacheMats = true) or global-memory fallback (CacheMats = false)
//   - Nonlinear time-varying models and LTI models (IS_LTI)
//   - Compact block-diagonal physical/dual models (BLOCK_DIAGONAL_DUALS)
//   - High-dimensional coalesced transposed layout (BIG_LAYOUT)
//   - Pure box bounds (COPIES == 0) or general consensus + pair constraints (COPIES > 0)
// PerNode = false compiles the uniform default (same bounds and cost weights at every node);
// PerNode = true honours per-node bounds / cost weights (per-node box parameters / set_stage_cost)
// and is launched only when one of them is set, so the default path pays nothing for them.
// UseMask = true (launched with PerNode, only once Solver::set_stage_constraint_mask is called) reads
// a per-node on/off bit per constraint: a constraint that is off at a node is not projected there,
// its consensus copies and pairs drop out of that node's z-update, duals and residuals.
// Short-circuit copy_on first so a constraint switched off by UseMask never reads uninitialized data
template <typename C, bool MASKED, bool UseMask>
__device__ __forceinline__ bool copy_used(int j, int i, unsigned mk, const float* data) {
    return copy_on<C, UseMask>(j, mk) && (!MASKED || in_copy_at<C>(j, i, data));
}

template <bool CacheMats, typename Model, typename Constraint, bool PerNode = false, bool UseMask = false,
          int MaxTpb = 1024, bool MultiBranch = false, int QnlWidth = 0>
__global__ void __launch_bounds__(MaxTpb, 1) fused_admm_kernel(
    int N,
    int iterations,
    const SolverVectors<ModelTraits<Model>::NX_BAR, ModelTraits<Model>::NU>* __restrict__ sv,
    typename Constraint::Params cp,
    const float* __restrict__ global_target_traj,
    float* global_x_full,
    float* global_V,
    float* global_Z,
    float* global_Theta,
    float* global_Beta,
    float* global_Lambda,
    float* global_Output,
    const float* __restrict__ global_A,
    const float* __restrict__ global_B,
    const float* __restrict__ global_Et,
    const float* __restrict__ global_Hi,
    const float* __restrict__ global_ATr,
    const float* __restrict__ global_JB,
    unsigned* exch_X,
    unsigned* exch_ZVL,
    float exit_tol,
    float rel_tol,
    int* __restrict__ d_converged,
    float* __restrict__ d_block_residuals,
    int sqp_idx,
    float* __restrict__ global_W,
    float* __restrict__ global_S,
    const float* __restrict__ global_cons,
    // Optional per-node constraint parameters (N+1 entries, entry k for horizon node k); nullptr: cp
    // at every node. Read only by the PerNode kernel.
    const typename Constraint::Params* __restrict__ stage_cp,
    // Optional per-node constraint on/off mask (N+1 entries, bit c = constraint c on at node k);
    // nullptr: all on. Read only by the UseMask kernel.
    const unsigned* __restrict__ stage_mask,
    // Optional GPU-side SQP early exit: when sqp_tol > 0 and d_sqp_done != nullptr, sqp_idx > 0
    // skips immediately if d_sqp_done[branch] is set (or past the deadline of detail::SqpGrace);
    // otherwise block 0 updates it on exit.
    float sqp_tol,
    int* __restrict__ d_sqp_done,
    // MultiBranch: offset between the branches' references (0: they share one)
    int ref_stride = 0,
    // Optional per-stage nonlinear cost linear term (K x N x QnlWidth), read once before ADMM loop when QnlWidth > 0
    const float* __restrict__ global_q_nl = nullptr,
    // Global variables (N_GLOBAL > 0): duals of their consensus copies, and per variable a row of one
    // slot per block (slot 0: the average, slot b: the share of block b)
    float* __restrict__ global_Psi = nullptr,
    unsigned long long* __restrict__ glob_share = nullptr
) {
    // MultiBranch: the grid has one row of blocks per branch, each solving its branch on its own copy of every buffer.
    // The pointer arguments stay as they are and accesses add the branch offset (0 otherwise), so no extra pointer is
    // live across the ADMM loop.
    const int branch = MultiBranch ? (int)blockIdx.y : 0;
    if (sqp_idx > 0 && d_sqp_done) {
        if (d_sqp_done[branch]) return;
        if (MultiBranch && sqp_idx > d_sqp_done[gridDim.y + detail::SqpGrace::DEADLINE]) {
            if (blockIdx.x == 0 && threadIdx.x == 0) d_sqp_done[branch] = 1;
            return;
        }
    }

    using Traits  = ModelTraits<Model>;
    using HLayout = HessianLayout<Model, QnlWidth>;
    constexpr int NX            = Traits::NX;
    constexpr int NU_DYN        = Traits::NU_DYN;
    constexpr int N_GLOBAL      = Traits::N_GLOBAL;
    constexpr int GLOBAL_OFFSET = Traits::GLOBAL_OFFSET;
    constexpr int NX_PHYS       = Traits::NX_PHYS;
    constexpr int NB_H          = HLayout::NB_H;
    constexpr int NU            = Traits::NU;
    constexpr int NX_BAR        = Traits::NX_BAR;
    constexpr int SZ_A          = Traits::SZ_A;
    constexpr int SZ_B          = Traits::SZ_B;
    constexpr int SZ_ATR        = Traits::SZ_ATR;
    constexpr int SZ_HI         = HLayout::SZ_HI;
    constexpr int SZ_JB         = Traits::SZ_JB;
    constexpr int SZ_E          = Traits::SZ_E;
    constexpr int COPIES        = Constraint::COPIES;
    constexpr int PAIRS         = Constraint::PAIRS;
    constexpr bool MASKED       = Constraint::MASKED;
    constexpr bool MASK_ANY     = MASKED || UseMask; // some copies skip some entries (or whole nodes)
    constexpr bool CONS_SHARED  = (COPIES > 0 && Constraint::DATA_SIZE > 0);
    constexpr bool CONS_UNIFORM = !detail::traj_dependent_of<Constraint>::value;
    constexpr bool CACHE_CONS   = CacheMats && CONS_SHARED;
    static_assert(!UseMask || PerNode, "fused_admm_kernel: UseMask requires the PerNode variant");

    const auto* __restrict__ sv_b = sv + branch;
    // Where a branch's stage data is: A, B and E do not depend on rho, so LTI models share one copy; ATr and JB do
    const auto lin_slot = [&](int k) { return Traits::IS_LTI ? 0 : branch * N + k; };
    const auto rho_slot = [&](int k) { return Traits::IS_LTI ? branch : branch * N + k; };
    // H^-1 of an LTI model: a shared stage / terminal pair, or one per stage with per-node / nonlinear cost
    const auto hi_slot  = [&](int k) {
        if (Traits::IS_LTI && (QnlWidth == 0) && !(PerNode && sv_b->StageQ)) return 2 * branch + ((k == N - 1) ? 1 : 0);
        return branch * N + k;
    };

    // Redundant register-held du avoids a __syncthreads() barrier on small cached models
    // (row-major JB only: BIG_LAYOUT stores JB transposed and its B*du reads s_DU)
    constexpr bool REDUNDANT_DU = CacheMats && !Traits::BLOCK_DIAGONAL_DUALS && !Traits::BIG_LAYOUT && (NU <= 8);

    const int tid       = threadIdx.x;
    const int block_idx = blockIdx.x;

    const int N_L     = blockDim.x / NX_BAR;
    const int k_local = tid / NX_BAR;
    const int i       = tid % NX_BAR;

    const int k_global = block_idx * N_L + k_local;
    const bool active  = (k_global < N);
    // On/off bits of this stage's node k_global + 1 (all on unless UseMask and a mask is set)
    const unsigned mk  = (UseMask && stage_mask && active) ? stage_mask[k_global + 1] : ~0u;

    const bool is_left_boundary  = (k_local == 0);
    const bool is_right_boundary = (k_local == N_L - 1) || (k_global == N - 1);

    const int curr_local_idx  = k_local * NX_BAR + i;
    const int next_local_idx  = (k_local + 1) * NX_BAR + i;
    const int curr_global_idx = k_global * NX_BAR + i;
    const int next_global_idx = (k_global + 1) * NX_BAR + i;

    // Dynamic shared memory partition
    extern __shared__ float s_mem[];
    float* s_X      = s_mem;
    float* s_V      = s_X      + (N_L + 1) * NX_BAR;
    float* s_Z      = s_V      + (N_L + 1) * NX_BAR;
    float* s_Theta  = s_Z      + (N_L + 1) * NX_BAR;
    float* s_Beta   = s_Theta  + N_L * NX_BAR;
    float* s_Lambda = s_Beta   + N_L * NX_BAR;
    float* s_Q      = s_Lambda + (N_L + 1) * NX_BAR;
    float* s_DU     = s_Q      + N_L * NX_BAR;
    float* s_Hi     = s_DU     + N_L * NU;
    float* s_JB     = CacheMats ? (s_Hi + N_L * SZ_HI) : s_Hi;
    float* s_Cons   = CACHE_CONS ? (s_JB + N_L * SZ_JB) : s_Hi;
    const size_t cons_smem_floats = CACHE_CONS
        ? ((CONS_UNIFORM && !PerNode) ? (size_t)Constraint::DATA_SIZE : (size_t)N_L * Constraint::DATA_SIZE)
        : 0;
    float* s_Rhs    = CacheMats ? (s_JB + N_L * SZ_JB + cons_smem_floats) : s_Hi;

    const int CW  = N_L * NX_BAR;
    const int GW  = N * NX_BAR;
    float* s_W    = s_Rhs + (N_L + 1) * NX_BAR;
    float* s_Phi  = s_W   + COPIES * CW;
    float* s_S    = s_Phi + COPIES * CW;
    float* s_Mu   = s_S   + N_L * PAIRS;
    float* s_Psi  = s_Mu  + N_L * PAIRS;      // global variables: consensus dual of each stage,
    float* s_Pbar = s_Psi + N_L * N_GLOBAL;   // and the value all stages agree on

    const bool is_global = (N_GLOBAL > 0) && (i >= GLOBAL_OFFSET) && (i < GLOBAL_OFFSET + N_GLOBAL);
    const int  g_idx     = is_global ? (i - GLOBAL_OFFSET) : 0;

    float last_du_val = 0.0f;

    // Preload Hi and JB into shared memory when CacheMats is enabled
    if constexpr (CacheMats) {
        for (int idx = tid; idx < N_L * SZ_HI; idx += blockDim.x) {
            int k_idx = idx / SZ_HI;
            int m_idx = idx % SZ_HI;
            int kg = block_idx * N_L + k_idx;
            if (kg < N) {
                s_Hi[idx] = global_Hi[(size_t)hi_slot(kg) * SZ_HI + m_idx];
            }
        }
        for (int idx = tid; idx < N_L * SZ_JB; idx += blockDim.x) {
            int k_idx = idx / SZ_JB;
            int m_idx = idx % SZ_JB;
            int kg = block_idx * N_L + k_idx;
            if (kg < N) {
                s_JB[idx] = global_JB[(size_t)rho_slot(kg) * SZ_JB + m_idx];
            }
        }
        if constexpr (CACHE_CONS) {
            const size_t cons_b_off = (size_t)branch * N * Constraint::DATA_SIZE;
            if constexpr (CONS_UNIFORM && !PerNode) {
                for (int idx = tid; idx < Constraint::DATA_SIZE; idx += blockDim.x) {
                    s_Cons[idx] = global_cons[cons_b_off + idx];
                }
            } else {
                for (int idx = tid; idx < N_L * Constraint::DATA_SIZE; idx += blockDim.x) {
                    int k_idx = idx / Constraint::DATA_SIZE;
                    int m_idx = idx % Constraint::DATA_SIZE;
                    int kg = block_idx * N_L + k_idx;
                    if (kg < N) s_Cons[idx] = global_cons[cons_b_off + (size_t)kg * Constraint::DATA_SIZE + m_idx];
                }
            }
        }
    }

    // Preload per-stage ADMM variables and boundary halos
    if (active) {
        const size_t admm_b = (size_t)branch * 5 * GW;
        const size_t traj_b = (size_t)branch * (N + 1) * NX_BAR;
        const size_t ref_b  = (size_t)branch * ref_stride;
        s_V[curr_local_idx]      = global_V[admm_b + curr_global_idx];
        s_Z[curr_local_idx]      = global_Z[admm_b + curr_global_idx];
        s_Theta[curr_local_idx]  = global_Theta[admm_b + curr_global_idx];
        s_Beta[curr_local_idx]   = global_Beta[admm_b + curr_global_idx];
        s_Lambda[curr_local_idx] = global_Lambda[admm_b + curr_global_idx];

        if constexpr (COPIES > 0) {
            const size_t w_b = (size_t)branch * 2 * COPIES * GW;
            #pragma unroll
            for (int j = 0; j < COPIES; ++j) {
                s_W[j * CW + curr_local_idx]   = global_W[w_b + j * GW + curr_global_idx];
                s_Phi[j * CW + curr_local_idx] = global_W[w_b + (COPIES + j) * GW + curr_global_idx];
                if constexpr (UseMask) {
                    // A copy that is off here restarts cold if it is switched on again later
                    if (!copy_on<Constraint, UseMask>(j, mk)) s_Phi[j * CW + curr_local_idx] = 0.0f;
                }
            }
            if constexpr (PAIRS > 0) {
                if (i < PAIRS) {
                    const size_t s_b = (size_t)branch * 2 * N * PAIRS;
                    s_S[k_local * PAIRS + i]  = global_S[s_b + k_global * PAIRS + i];
                    s_Mu[k_local * PAIRS + i] = global_S[s_b + (N + k_global) * PAIRS + i];
                }
            }
        }

        float q_val         = PerNode ? stage_cost_weights(sv_b, k_global, N)[i]
                                      : ((k_global == N - 1) ? sv_b->QFinal[i] : sv_b->QDiag[i]);
        float q_init        = q_val * global_target_traj[ref_b + next_global_idx];
        if constexpr (QnlWidth > 0) {
            if (i < QnlWidth) q_init += global_q_nl[((size_t)branch * N + (size_t)k_global) * QnlWidth + i];
        }
        s_Q[curr_local_idx] = q_init;
        s_X[curr_local_idx] = global_x_full[traj_b + curr_global_idx];

        if constexpr (N_GLOBAL > 0) {
            if (is_global) {
                s_Psi[k_local * N_GLOBAL + g_idx] = global_Psi[((size_t)branch * N + (size_t)k_global) * N_GLOBAL + g_idx];
            }
        }

        if (is_right_boundary) {
            s_X[next_local_idx] = global_x_full[traj_b + next_global_idx];
            if (k_global < N - 1) {
                s_V[next_local_idx]      = global_V[admm_b + next_global_idx];
                s_Z[next_local_idx]      = global_Z[admm_b + next_global_idx];
                s_Lambda[next_local_idx] = global_Lambda[admm_b + next_global_idx];
            }
        }
    }
    __syncthreads();

    const int mat_k = lin_slot(k_global);
    const float* A_ptr    = active ? (global_A  + (size_t)mat_k * SZ_A) : nullptr;
    const float* B_ptr    = active ? (global_B  + (size_t)mat_k * SZ_B) : nullptr;
    const float* Et_ptr   = active ? (global_Et + (size_t)mat_k * SZ_E) : nullptr;
    const float* cons_ptr = (COPIES > 0 && active)
        ? (CACHE_CONS
            ? ((CONS_UNIFORM && !PerNode) ? s_Cons : (s_Cons + (size_t)k_local * Constraint::DATA_SIZE))
            : ((CONS_UNIFORM && !PerNode)
                ? (global_cons + (size_t)branch * N * Constraint::DATA_SIZE)
                : (global_cons + ((size_t)branch * N + k_global) * Constraint::DATA_SIZE)))
        : nullptr;
    // Constraint parameters of this stage's node k_global + 1 (the shared cp unless PerNode and set)
    const typename Constraint::Params& cpk = (PerNode && stage_cp && active) ? stage_cp[k_global + 1] : cp;

    // Precompute active consensus copy bitmask and count for thread i (constant across all ADMM iters)
    constexpr int COPY_WORDS = (COPIES > 0) ? ((COPIES + 31) / 32) : 1;
    unsigned my_copy_mask[COPY_WORDS] = {};
    int my_cons_count = COPIES;
    if constexpr (COPIES > 0 && MASK_ANY) {
        #pragma unroll
        for (int mw = 0; mw < COPY_WORDS; ++mw) my_copy_mask[mw] = 0u;
        my_cons_count = 0;
        if (active) {
            #pragma unroll
            for (int j = 0; j < COPIES; ++j) {
                if (copy_used<Constraint, MASKED, UseMask>(j, i, mk, cons_ptr)) {
                    my_copy_mask[j >> 5] |= (1u << (j & 31));
                    ++my_cons_count;
                } else {
                    // Inactive copy on entry i: zero dual so re-activation on a later SQP iter starts clean
                    s_Phi[j * CW + curr_local_idx] = 0.0f;
                }
            }
        }
    }
    // Iterate only consensus copies active for thread i (bitmask __ffs when masked, unrolled otherwise)
    auto for_each_copy = [&](auto&& fn) {
        if constexpr (MASK_ANY) {
            #pragma unroll
            for (int mw = 0; mw < COPY_WORDS; ++mw) {
                unsigned m = my_copy_mask[mw];
                while (m) {
                    fn((mw << 5) + (__ffs(m) - 1));
                    m &= m - 1u;
                }
            }
        } else {
            #pragma unroll
            for (int j = 0; j < COPIES; ++j) fn(j);
        }
    };

    __shared__ float s_warp_sums[32];
    __shared__ float s_c_init;
    __shared__ int   s_stop;
    __shared__ int   s_conv_flag; // block 0 only: 0 = not converged, 1 = converged, 2 = non-finite
    if (block_idx == 0 && tid == 0) s_conv_flag = 0;

    // Global variables: the value all stages agree on, and the row of slots of variable g
    auto global_average = [&](int g, float sum) {
        const float avg = sum / (float)N;
        if constexpr (PerNode) return avg; // the bounds may differ per node: z has them
        else return fmaxf(sv_b->XMin[GLOBAL_OFFSET + g], fminf(sv_b->XMax[GLOBAL_OFFSET + g], avg));
    };
    auto share_row = [&](int g) { return glob_share + (size_t)(branch * N_GLOBAL + g) * gridDim.x; };

    for (int iter = 0; iter < iterations; ++iter) {
        // 1. Consensus block-1 elementwise projection: W_j = proj_j(z + Phi_j)
        if constexpr (COPIES > 0) {
            if (active) {
                const float zc = s_Z[curr_local_idx];
                for_each_copy([&](int j) {
                    if constexpr (PerNode) {
                        s_W[j * CW + curr_local_idx] = project_elem_at<Constraint>(j, i, k_global + 1, zc + s_Phi[j * CW + curr_local_idx], sv_b, cpk);
                    } else {
                        s_W[j * CW + curr_local_idx] = Constraint::project_elem(j, i, zc + s_Phi[j * CW + curr_local_idx], sv_b, cp);
                    }
                });
            }
        }

        // 1b. Global variables: p_bar = average of (z + psi) over the horizon, in the bounds. Warp 0 adds up this block's
        // stages and sends the sum to block 0, which averages in step 5: the trip overlaps with steps 2 to 5.
        if constexpr (N_GLOBAL > 0) {
            if ((tid >> 5) == 0) {
                const int w0  = min(32, (int)blockDim.x);
                const int n_k = min(N_L, N - block_idx * N_L);
                #pragma unroll
                for (int g = 0; g < N_GLOBAL; ++g) {
                    float sum = 0.0f;
                    for (int k = tid; k < n_k; k += w0) {
                        sum += s_Z[k * NX_BAR + GLOBAL_OFFSET + g] + s_Psi[k * N_GLOBAL + g];
                    }
                    sum = warp_reduce_sum(sum);
                    if (tid == 0) {
                        if (block_idx == 0) s_Pbar[g] = (gridDim.x == 1) ? global_average(g, sum) : sum;
                        else detail::st_tagged(share_row(g) + block_idx, iter + 1, sum);
                    }
                }
            }
        }

        // Double-buffered block-indexed mailboxes: GPU-scope relaxed PTX (LDG/STG.E.STRONG.GPU,
        // coherent L2 bypass without L1 flush or system-scope PCIe traffic).
        const int buf_stride = (2 * branch + (iter & 1)) * (int)gridDim.x * NX_BAR;
        unsigned* const e_X   = exch_X   + buf_stride;
        unsigned* const e_ZVL = exch_ZVL + 3 * buf_stride;

        // 2. Control increment update du = JB * (v - beta)
        float du_own[REDUNDANT_DU ? NU : 1];
        if constexpr (REDUNDANT_DU) {
            #pragma unroll
            for (int r = 0; r < NU; ++r) {
                float acc = 0.0f;
                if (active) {
                    #pragma unroll
                    for (int j = 0; j < NX_BAR; ++j) {
                        acc += s_JB[k_local * SZ_JB + r * NX_BAR + j] *
                               (s_V[k_local * NX_BAR + j] - s_Beta[k_local * NX_BAR + j]);
                    }
                }
                du_own[r] = acc;
            }
            if (active && k_global == 0 && i < NU) {
                #pragma unroll
                for (int r = 0; r < NU; ++r) {
                    if (r == i) last_du_val = du_own[r];
                }
            }
        } else {
            if (active && i < NU) {
                float acc = 0.0f;
                const int jb_k = rho_slot(k_global);
                if constexpr (Traits::BLOCK_DIAGONAL_DUALS) {
                    const float* jb_stage = CacheMats ? (s_JB + k_local * SZ_JB) : (global_JB + (size_t)jb_k * SZ_JB);
                    if (i < NU_DYN) {
                        const float* jb_row = jb_stage + i * NX_PHYS;
                        for (int j = 0; j < NX_PHYS; ++j) {
                            acc += jb_row[j] * (s_V[k_local * NX_BAR + j] - s_Beta[k_local * NX_BAR + j]);
                        }
                    } else {
                        const int col = NX + i;
                        acc = jb_stage[NU_DYN * NX_PHYS + (i - NU_DYN)] *
                              (s_V[k_local * NX_BAR + col] - s_Beta[k_local * NX_BAR + col]);
                    }
                } else if constexpr (Traits::BIG_LAYOUT) {
                    const float* jb = (CacheMats ? (s_JB + k_local * SZ_JB) : (global_JB + (size_t)jb_k * SZ_JB)) + i; // transposed [j][r]
                    for (int j = 0; j < NX_BAR; ++j) {
                        acc += jb[j * NU] * (s_V[k_local * NX_BAR + j] - s_Beta[k_local * NX_BAR + j]);
                    }
                } else {
                    const float* jb = CacheMats
                        ? (s_JB + k_local * SZ_JB + i * NX_BAR)
                        : (global_JB + (size_t)jb_k * SZ_JB + i * NX_BAR);
                    for (int j = 0; j < NX_BAR; ++j) {
                        acc += jb[j] * (s_V[k_local * NX_BAR + j] - s_Beta[k_local * NX_BAR + j]);
                    }
                }
                s_DU[k_local * NU + i] = acc;
                if (k_global == 0) last_du_val = acc;
            }
            __syncthreads();
        }

        // 3. Build B*du and x_bar right-hand side
        float bu_val = 0.0f;
        float val    = 0.0f;
        if (active) {
            if constexpr (Traits::BLOCK_DIAGONAL_DUALS) {
                if (i < NX) {
                    for (int j = 0; j < NU_DYN; ++j) bu_val += B_ptr[i * NU_DYN + j] * s_DU[k_local * NU + j];
                } else {
                    bu_val = s_DU[k_local * NU + (i - NX)];
                }
            } else if constexpr (Traits::BIG_LAYOUT) {
                for (int j = 0; j < NU; ++j) bu_val += B_ptr[j * NX_BAR + i] * s_DU[k_local * NU + j];
            } else if constexpr (REDUNDANT_DU) {
                #pragma unroll
                for (int j = 0; j < NU; ++j) bu_val += B_ptr[i * NU + j] * du_own[j];
            } else {
                for (int j = 0; j < NU; ++j) bu_val += B_ptr[i * NU + j] * s_DU[k_local * NU + j];
            }

            val = s_Q[curr_local_idx] + sv_b->RhoVec[i] * (s_Z[curr_local_idx] - s_Theta[curr_local_idx]);
            if (k_global < N - 1) {
                const int next_base = (k_local + 1) * NX_BAR;
                const int next_k    = lin_slot(k_global + 1);
                const int atr_next  = rho_slot(k_global + 1);
                if constexpr (Traits::BLOCK_DIAGONAL_DUALS) {
                    if (i >= NX_PHYS) {
                        val += sv_b->RhoVec[i] * (s_Z[next_base + i] - s_V[next_base + i] + s_Lambda[next_base + i]);
                    } else {
                        float diff_accum = 0.0f;
                        const float* Et_next  = global_Et  + (size_t)next_k * SZ_E;
                        const float* ATr_next = global_ATr + (size_t)atr_next * SZ_ATR;
                        for (int j = 0; j < NX; ++j) {
                            float diff = s_Z[next_base + j] - s_V[next_base + j] - Et_next[j] + s_Lambda[next_base + j];
                            diff_accum += ATr_next[i * NX + j] * diff;
                        }
                        if (i >= NX) {
                            diff_accum += sv_b->RhoVec[i] * (s_Z[next_base + i] - s_V[next_base + i] + s_Lambda[next_base + i]);
                        }
                        val += diff_accum;
                    }
                } else {
                    float diff_accum = 0.0f;
                    const float* Et_next = global_Et + (size_t)next_k * SZ_E;
                    if constexpr (Traits::BIG_LAYOUT) {
                        const float* A_next = global_A + (size_t)next_k * SZ_A;
                        for (int j = 0; j < NX_BAR; ++j) {
                            float diff = s_Z[next_base + j] - s_V[next_base + j] - Et_next[j] + s_Lambda[next_base + j];
                            diff_accum += A_next[j * NX_BAR + i] * sv_b->RhoVec[j] * diff;
                        }
                    } else {
                        const float* ATr_next = global_ATr + (size_t)atr_next * SZ_ATR;
                        for (int j = 0; j < NX_BAR; ++j) {
                            float diff = s_Z[next_base + j] - s_V[next_base + j] - Et_next[j] + s_Lambda[next_base + j];
                            diff_accum += ATr_next[i * NX_BAR + j] * diff;
                        }
                    }
                    val += diff_accum;
                }
            }
            s_Rhs[next_local_idx] = val;
        }
        __syncthreads();

        // 4. Whole-vector consensus projections and pair projections (in parallel with x_bar solve)
        float pair_res = 0.0f;
        int   c_partner = -1;
        float c_sign    = 0.0f;
        int   c_pair    = -1;
        float p_th = 0.0f, p_be = 0.0f, p_la = 0.0f, p_phi = 0.0f;

        if constexpr (COPIES > 0) {
            // Warp-per-copy projection: assign each copy c_idx (starting past leading no-op
            // elementwise copies such as BoxSet) to a warp. When a constraint supports
            // warp-cooperative projection and N_L < w_lanes, split each warp into G-lane sub-warps per stage.
            constexpr int  STAGE_COPY_START = detail::stage_copy_start_of<Constraint>::value;
            constexpr bool WARP_PROJ        = detail::has_warp_project_of<Constraint>::value;
            if constexpr (STAGE_COPY_START < COPIES) {
                const int wid       = tid >> 5;
                const int lane      = tid & 31;
                const int num_warps = (blockDim.x + 31) >> 5;
                const int w_lanes   = min(32, (int)blockDim.x - (wid << 5));
                const detail::SubwarpGroup sw = WARP_PROJ
                    ? detail::SubwarpGroup::make(w_lanes, N_L, lane)
                    : detail::SubwarpGroup{1, w_lanes, lane, 0, 0u};
                if (!WARP_PROJ || sw.group < sw.num_groups) {
                    for (int c_idx = STAGE_COPY_START + wid; c_idx < COPIES; c_idx += num_warps) {
                        for (int kl = sw.group; kl < N_L; kl += sw.num_groups) {
                            const int kg = block_idx * N_L + kl;
                            if (kg >= N) continue;
                            if constexpr (UseMask) {
                                const unsigned mk_kl = stage_mask ? stage_mask[kg + 1] : ~0u;
                                if (!copy_on<Constraint, UseMask>(c_idx, mk_kl)) continue;
                            }
                            float* const w_kl = s_W + c_idx * CW + kl * NX_BAR;
                            const float* cptr_kl = CACHE_CONS
                                ? ((CONS_UNIFORM && !PerNode) ? s_Cons : (s_Cons + (size_t)kl * Constraint::DATA_SIZE))
                                : ((CONS_UNIFORM && !PerNode)
                                    ? (global_cons + (size_t)branch * N * Constraint::DATA_SIZE)
                                    : (global_cons + ((size_t)branch * N + kg) * Constraint::DATA_SIZE));
                            const typename Constraint::Params& cpk_kl = (PerNode && stage_cp) ? stage_cp[kg + 1] : cp;
                            if constexpr (WARP_PROJ) {
                                Constraint::project_stage_warp(c_idx, w_kl, cptr_kl, sv_b, cpk_kl, sw.sub_lane, sw.G, sw.mask);
                            } else {
                                Constraint::project_stage(c_idx, w_kl, cptr_kl, sv_b, cpk_kl);
                            }
                        }
                    }
                }
            }
            if constexpr (PAIRS > 0) {
                if (active && i == NX_BAR - 1) {
                    float* sS = s_S  + k_local * PAIRS;
                    float* sM = s_Mu + k_local * PAIRS;
                    float sp[PAIRS];
                    #pragma unroll
                    for (int p = 0; p < PAIRS; ++p) {
                        int a, b;
                        Constraint::pair_members(p, &a, &b);
                        float d = s_Z[k_local * NX_BAR + a] - s_Z[k_local * NX_BAR + b];
                        if (iter > 0 && pair_on<Constraint, UseMask>(p, mk)) {
                            float r = d - sS[p];
                            sM[p] += r;
                            // Pair penalty weight rho_P = RhoVec[a], relative to this thread's RhoVec[i]
                            pair_res += (sv_b->RhoVec[a] == sv_b->RhoVec[i]) ? r * r : (sv_b->RhoVec[a] / sv_b->RhoVec[i]) * r * r;
                        }
                        sp[p] = d + sM[p];
                    }
                    if constexpr (PerNode) Constraint::project_pairs(sp, cons_ptr, cpk);
                    else                   Constraint::project_pairs(sp, cons_ptr, cp);
                    #pragma unroll
                    for (int p = 0; p < PAIRS; ++p) {
                        if (pair_on<Constraint, UseMask>(p, mk)) sS[p] = sp[p];
                    }
                }

                c_pair = active ? Constraint::pair_of(i, &c_partner, &c_sign) : -1;
                if constexpr (UseMask) {
                    if (c_pair >= 0 && !pair_on<Constraint, UseMask>(c_pair, mk)) c_pair = -1;
                }
                if (c_pair >= 0) {
                    const int pl = k_local * NX_BAR + c_partner;
                    p_th = s_Theta[pl];
                    p_be = s_Beta[pl];
                    p_la = s_Lambda[pl];
                    #pragma unroll
                    for (int j = 0; j < COPIES; ++j) {
                        if (copy_used<Constraint, MASKED, UseMask>(j, c_partner, mk, cons_ptr)) p_phi += s_Phi[j * CW + pl];
                    }
                }
            }
        }

        // 5. Solve x_bar_{k+1} = H_k^-1 * rhs
        float x_res = 0.0f;
        if (active) {
            const int next_l_base = (k_local + 1) * NX_BAR;
            const float* hi_stage = CacheMats ? (s_Hi + k_local * SZ_HI) : (global_Hi + (size_t)hi_slot(k_global) * SZ_HI);

            if constexpr (Traits::BLOCK_DIAGONAL_DUALS) {
                if (i < NB_H) {
                    for (int j = 0; j < NB_H; ++j) {
                        x_res += hi_stage[j * NB_H + i] * s_Rhs[next_l_base + j];
                    }
                } else {
                    x_res = hi_stage[NB_H * NB_H + (i - NB_H)] * s_Rhs[next_l_base + i];
                }
            } else {
                #pragma unroll
                for (int j = 0; j < NX_BAR; ++j) {
                    x_res += hi_stage[j * NX_BAR + i] * s_Rhs[next_l_base + j];
                }
            }
            s_X[next_local_idx] = x_res;
        }

        // Forward halo exchange: push X right, poll X from left
        if (active && is_right_boundary && k_global < N - 1) {
            detail::st_relaxed_u32(e_X + (block_idx + 1) * NX_BAR + i, __float_as_uint(s_X[next_local_idx]));
        }
        if (active && is_left_boundary && k_global > 0) {
            const int ex_l = block_idx * NX_BAR + i;
            unsigned poll_bits;
            do {
                poll_bits = detail::ld_relaxed_u32(e_X + ex_l);
            } while (poll_bits == 0xFFFFFFFFu);
            s_X[curr_local_idx] = __uint_as_float(poll_bits);
            detail::st_relaxed_u32(e_X + ex_l, 0xFFFFFFFFu);
        }

        // Global variables: block 0 collects the sums and hands out the average
        if constexpr (N_GLOBAL > 0) {
            if (gridDim.x > 1) {
                if (block_idx == 0 && (tid >> 5) == 0) {
                    #pragma unroll
                    for (int g = 0; g < N_GLOBAL; ++g) {
                        const float sum = detail::gather_tagged_sum(share_row(g), gridDim.x, iter + 1, s_Pbar[g]);
                        if (tid == 0) {
                            const float avg = global_average(g, sum);
                            detail::st_tagged(share_row(g), iter + 1, avg);
                            s_Pbar[g] = avg;
                        }
                    }
                } else if (block_idx > 0 && tid < N_GLOBAL) {
                    s_Pbar[tid] = detail::ld_tagged(share_row(tid), iter + 1);
                }
            }
        }
        __syncthreads();

        // 6. Joint (z, v) update
        float z_val = 0.0f, v_val = 0.0f, la = 0.0f, xn = 0.0f;
        float ax_val = 0.0f, et = 0.0f;

        if (active) {
            const int curr_l_base = k_local * NX_BAR;
            if constexpr (Traits::BLOCK_DIAGONAL_DUALS) {
                if (i < NX) {
                    for (int j = 0; j < NX_PHYS; ++j) ax_val += A_ptr[i * NX_PHYS + j] * s_X[curr_l_base + j];
                    et = Et_ptr[i];
                } else {
                    ax_val = s_X[curr_l_base + i];
                    et = 0.0f;
                }
            } else if constexpr (Traits::BIG_LAYOUT) {
                const float* atr = global_ATr + (size_t)rho_slot(k_global) * SZ_ATR;
                for (int j = 0; j < NX_BAR; ++j) ax_val += atr[j * NX_BAR + i] * s_X[curr_l_base + j];
                ax_val /= sv_b->RhoVec[i];
                et = Et_ptr[i];
            } else {
                for (int j = 0; j < NX_BAR; ++j) ax_val += A_ptr[i * NX_BAR + j] * s_X[curr_l_base + j];
                et = Et_ptr[i];
            }

            const float th = s_Theta[curr_local_idx];
            const float be = s_Beta[curr_local_idx];
            la = s_Lambda[curr_local_idx];
            xn = s_X[next_local_idx];

            const float gamma = bu_val + be - ax_val - et + la;
            const float term  = xn + th + ax_val + et - la;

            if constexpr (COPIES == 0) {
                z_val = (2.0f * term + gamma) * 0.33333333f;
                if constexpr (N_GLOBAL > 0) {
                    if (is_global) {
                        z_val = (2.0f * term + gamma + 2.0f * (s_Pbar[g_idx] - s_Psi[k_local * N_GLOBAL + g_idx])) * 0.2f;
                    }
                }
                if constexpr (PerNode) z_val = clamp_to_bounds(sv_b, k_global + 1, i, z_val);
                else                   z_val = fmaxf(sv_b->XMin[i], fminf(sv_b->XMax[i], z_val));
            } else {
                float cz = 3.0f + 2.0f * (float)my_cons_count;
                float rhs = 2.0f * term + gamma;
                for_each_copy([&](int j) {
                    rhs += 2.0f * (s_W[j * CW + curr_local_idx] - s_Phi[j * CW + curr_local_idx]);
                });
                if constexpr (N_GLOBAL > 0) {
                    if (is_global) {
                        cz  += 2.0f;
                        rhs += 2.0f * (s_Pbar[g_idx] - s_Psi[k_local * N_GLOBAL + g_idx]);
                    }
                }

                if constexpr (PAIRS > 0) {
                    if (c_pair >= 0) {
                        const float sm = s_S[k_local * PAIRS + c_pair] - s_Mu[k_local * PAIRS + c_pair];
                        rhs += 2.0f * c_sign * sm;

                        float axp = 0.0f, bup = 0.0f, etp = 0.0f;
                        if constexpr (Traits::BLOCK_DIAGONAL_DUALS) {
                            axp = s_X[curr_l_base + c_partner];
                            bup = s_DU[k_local * NU + (c_partner - NX)];
                            etp = 0.0f;
                        } else {
                            for (int j = 0; j < NX_BAR; ++j) axp += A_ptr[c_partner * NX_BAR + j] * s_X[curr_l_base + j];
                            for (int j = 0; j < NU; ++j) {
                                float du_j = REDUNDANT_DU ? du_own[j] : s_DU[k_local * NU + j];
                                bup += (Traits::BIG_LAYOUT ? B_ptr[j * NX_BAR + c_partner] : B_ptr[c_partner * NU + j]) * du_j;
                            }
                            etp = Et_ptr[c_partner];
                        }

                        const float gp = bup + p_be - axp - etp + p_la;
                        const float tp = s_X[(k_local + 1) * NX_BAR + c_partner] + p_th + axp + etp - p_la;
                        float rp = 2.0f * tp + gp - 2.0f * c_sign * sm - 2.0f * p_phi;
                        int p_cnt = COPIES;
                        if constexpr (MASK_ANY) {
                            p_cnt = 0;
                            #pragma unroll
                            for (int j = 0; j < COPIES; ++j) {
                                if (copy_used<Constraint, MASKED, UseMask>(j, c_partner, mk, cons_ptr)) {
                                    rp += 2.0f * s_W[j * CW + k_local * NX_BAR + c_partner];
                                    ++p_cnt;
                                }
                            }
                        } else {
                            #pragma unroll
                            for (int j = 0; j < COPIES; ++j) {
                                rp += 2.0f * s_W[j * CW + k_local * NX_BAR + c_partner];
                            }
                        }
                        float czp = 3.0f + 2.0f * (float)p_cnt;
                        if constexpr (N_GLOBAL > 0) {
                            if (c_partner >= GLOBAL_OFFSET && c_partner < GLOBAL_OFFSET + N_GLOBAL) {
                                const int gp_idx = c_partner - GLOBAL_OFFSET;
                                czp += 2.0f;
                                rp  += 2.0f * (s_Pbar[gp_idx] - s_Psi[k_local * N_GLOBAL + gp_idx]);
                            }
                        }
                        z_val = ((czp + 2.0f) * rhs + 2.0f * rp) / ((cz + 2.0f) * (czp + 2.0f) - 4.0f);
                    } else {
                        z_val = rhs / cz;
                    }
                } else {
                    z_val = rhs / cz;
                }
            }
            v_val = 0.5f * (z_val + gamma);
        }

        float d_lambda = 0.0f;
        float la_new   = 0.0f;
        if (active) {
            d_lambda = z_val - ax_val - v_val - et;
            la_new   = la + d_lambda;
        }

        // Backward halo exchange: push Z, V, Lambda left (block-contiguous coalesced planes)
        if (active && is_left_boundary && k_global > 0) {
            unsigned* const dst = e_ZVL + block_idx * 3 * NX_BAR + i;
            detail::st_relaxed_u32(dst,              __float_as_uint(z_val));
            detail::st_relaxed_u32(dst + NX_BAR,     __float_as_uint(v_val));
            detail::st_relaxed_u32(dst + 2 * NX_BAR, __float_as_uint(la_new));
        }

        // 7. Dual updates and primal/dual residual accumulation
        float my_prim_val = 0.0f;
        float my_dual_val = 0.0f;
        if (active) {
            const float d_theta = s_X[next_local_idx] - z_val;
            const float d_beta  = bu_val - v_val;

            s_Theta[curr_local_idx]  = s_Theta[curr_local_idx] + d_theta;
            s_Beta[curr_local_idx]   = s_Beta[curr_local_idx] + d_beta;
            s_Lambda[curr_local_idx] = la_new;

            const float d_z  = z_val - s_Z[curr_local_idx];
            const float d_v  = v_val - s_V[curr_local_idx];
            const float d_zv = d_z - d_v;

            s_Z[curr_local_idx] = z_val;
            s_V[curr_local_idx] = v_val;

            float primal_sq = d_theta * d_theta + d_beta * d_beta + d_lambda * d_lambda;
            float dual_sq   = d_z * d_z + d_v * d_v + d_zv * d_zv;

            if constexpr (COPIES > 0) {
                for_each_copy([&](int j) {
                    const float r = z_val - s_W[j * CW + curr_local_idx];
                    s_Phi[j * CW + curr_local_idx] += r;
                    primal_sq += r * r;
                });
                primal_sq += pair_res;
                dual_sq   += (float)my_cons_count * d_z * d_z;
            }
            if constexpr (N_GLOBAL > 0) {
                if (is_global) {
                    const float p_diff = z_val - s_Pbar[g_idx];
                    s_Psi[k_local * N_GLOBAL + g_idx] += p_diff;
                    primal_sq += p_diff * p_diff;
                    dual_sq   += d_z * d_z;
                }
            }

            my_prim_val = sv_b->RhoVec[i] * primal_sq;
            my_dual_val = sv_b->RhoVec[i] * dual_sq;
        }

        // Backward halo exchange: poll Z, V, Lambda from right
        if (active && is_right_boundary && k_global < N - 1) {
            unsigned* const src = e_ZVL + (block_idx + 1) * 3 * NX_BAR + i;
            unsigned z_b, v_b, l_b;
            do { z_b = detail::ld_relaxed_u32(src);              } while (z_b == 0xFFFFFFFFu);
            do { v_b = detail::ld_relaxed_u32(src + NX_BAR);     } while (v_b == 0xFFFFFFFFu);
            do { l_b = detail::ld_relaxed_u32(src + 2 * NX_BAR); } while (l_b == 0xFFFFFFFFu);

            s_Z[next_local_idx]      = __uint_as_float(z_b);
            s_V[next_local_idx]      = __uint_as_float(v_b);
            s_Lambda[next_local_idx] = __uint_as_float(l_b);

            detail::st_relaxed_u32(src,              0xFFFFFFFFu);
            detail::st_relaxed_u32(src + NX_BAR,     0xFFFFFFFFu);
            detail::st_relaxed_u32(src + 2 * NX_BAR, 0xFFFFFFFFu);
        }
        // 8. Periodic convergence check (iter == 0 and every 5 iterations) via barrier-free
        //    double-buffered sentinels. When do_check || is_last, block_reduce_sum's
        //    __syncthreads() synchronizes Step 7's s_Z/V/L writes before the next iteration
        //    or final store-back reads them.
        const bool check_conv = (exit_tol > 0.0f || rel_tol > 0.0f);
        const bool is_last    = (iter == iterations - 1);
        const bool do_check   = check_conv && (iter == 0 || (iter + 1) % 5 == 0 || is_last);
        if (!do_check && !is_last) __syncthreads();

        if (do_check) {
            const int p = (iter == 0) ? 0 : (((iter + 5) / 5) & 1);
            float total_c = detail::block_reduce_sum(my_prim_val + my_dual_val, s_warp_sums);
            const size_t res_b = (size_t)branch * 5 * gridDim.x;

            if (block_idx == 0 && (tid >> 5) == 0) {
                unsigned* const chk_c = reinterpret_cast<unsigned*>(d_block_residuals) + res_b + p * gridDim.x;
                total_c = detail::gather_sentinel_slots(chk_c, gridDim.x, total_c);
            }
            if (block_idx == 0 && tid == 0) {
                const bool nf = !detail::is_finite_bits(total_c);
                global_Output[(size_t)branch * Traits::OUT_TOTAL + 2 * NU + 1] = nf ? __int_as_float(0x7fc00000) : total_c;
                bool conv = false;
                if (!nf) {
                    if (iter == 0) {
                        s_c_init = total_c;
                        conv = (total_c <= exit_tol);
                    } else {
                        conv = (total_c <= exit_tol + rel_tol * s_c_init);
                    }
                }
                bool stop = nf || is_last || conv;
                if constexpr (MultiBranch) {
                    if (d_sqp_done) stop |= detail::sqp_grace_stop(d_sqp_done + gridDim.y, branch, sqp_idx, iter + 1, stop);
                }
                s_conv_flag = nf ? 2 : (conv ? 1 : 0);
                unsigned* const chk_dec = reinterpret_cast<unsigned*>(d_converged + branch);
                const unsigned token = ((unsigned)(iter + 1) << 1) | (stop ? 1u : 0u);
                detail::st_relaxed_u32(chk_dec, token);
                s_stop = stop ? 1 : 0;
            } else if (tid == 0) {
                unsigned* const chk_c   = reinterpret_cast<unsigned*>(d_block_residuals) + res_b + p * gridDim.x;
                unsigned* const chk_dec = reinterpret_cast<unsigned*>(d_converged + branch);
                detail::st_relaxed_u32(chk_c + block_idx, detail::encode_residual(total_c));
                unsigned dec;
                do { dec = detail::ld_relaxed_u32(chk_dec); } while ((dec >> 1) != (unsigned)(iter + 1));
                s_stop = (int)(dec & 1u);
            }
            __syncthreads();
        }

        // Final diagnostic reduction (once per SQP iteration): primal/dual residuals, plus total_c
        // when check_conv is off. Also resets chk_dec after all blocks exit.
        if ((do_check && s_stop != 0) || is_last) {
            float total_p = detail::block_reduce_sum(my_prim_val, s_warp_sums);
            __syncthreads();
            float total_d = detail::block_reduce_sum(my_dual_val, s_warp_sums);
            const size_t res_b = (size_t)branch * 5 * gridDim.x;

            if (block_idx == 0 && (tid >> 5) == 0) {
                unsigned* const fin_p = reinterpret_cast<unsigned*>(d_block_residuals) + res_b + 2 * gridDim.x;
                unsigned* const fin_d = fin_p + gridDim.x;
                total_p = detail::gather_sentinel_slots(fin_p, gridDim.x, total_p);
                total_d = detail::gather_sentinel_slots(fin_d, gridDim.x, total_d);
                if constexpr (N_GLOBAL > 0) {
                    // No block reads the slots any more: clear them, the next launch starts at iteration 1 again
                    if (gridDim.x > 1) {
                        for (int b = tid; b < N_GLOBAL * (int)gridDim.x; b += min(32, (int)blockDim.x)) {
                            detail::st_relaxed_u64(share_row(0) + b, 0ULL);
                        }
                    }
                }
            }
            if (block_idx == 0 && tid == 0) {
                float* const out_b = global_Output + (size_t)branch * Traits::OUT_TOTAL;
                out_b[2 * NU] = (float)(iter + 1);
                if (!check_conv) {
                    const float tot = total_p + total_d;
                    out_b[2 * NU + 1] = tot;
                    s_conv_flag = detail::is_finite_bits(tot) ? 1 : 2;
                }
                out_b[2 * NU + 2] = total_p;
                out_b[2 * NU + 3] = total_d;
                detail::st_relaxed_u32(reinterpret_cast<unsigned*>(d_converged + branch), 0u);
            } else if (tid == 0) {
                unsigned* const fin_p = reinterpret_cast<unsigned*>(d_block_residuals) + res_b + 2 * gridDim.x;
                unsigned* const fin_d = fin_p + gridDim.x;
                detail::st_relaxed_u32(fin_p + block_idx, detail::encode_residual(total_p));
                detail::st_relaxed_u32(fin_d + block_idx, detail::encode_residual(total_d));
            }
            break;
        }
    }

    float* const out_b = global_Output + (size_t)branch * Traits::OUT_TOTAL;
    if (iterations == 0 && block_idx == 0 && tid == 0) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) out_b[2 * NU + j] = 0.0f;
    }

    // Store consensus variables and finalize deferred pair dual update
    if constexpr (COPIES > 0 && PAIRS > 0) {
        if (active && i == NX_BAR - 1) {
            const size_t s_b = (size_t)branch * 2 * N * PAIRS;
            float* sS = s_S  + k_local * PAIRS;
            float* sM = s_Mu + k_local * PAIRS;
            #pragma unroll
            for (int p = 0; p < PAIRS; ++p) {
                int a, b;
                Constraint::pair_members(p, &a, &b);
                if (iterations > 0 && pair_on<Constraint, UseMask>(p, mk)) {
                    sM[p] += (s_Z[k_local * NX_BAR + a] - s_Z[k_local * NX_BAR + b]) - sS[p];
                }
                global_S[s_b + k_global * PAIRS + p]       = sS[p];
                global_S[s_b + (N + k_global) * PAIRS + p] = sM[p];
            }
        }
    }

    float my_step = 0.0f;
    if (active) {
        const size_t admm_b = (size_t)branch * 5 * GW;
        const size_t traj_b = (size_t)branch * (N + 1) * NX_BAR;
        if constexpr (COPIES > 0) {
            const size_t w_b = (size_t)branch * 2 * COPIES * GW;
            #pragma unroll
            for (int j = 0; j < COPIES; ++j) {
                global_W[w_b + j * GW + curr_global_idx]             = s_W[j * CW + curr_local_idx];
                global_W[w_b + (COPIES + j) * GW + curr_global_idx] = s_Phi[j * CW + curr_local_idx];
            }
        }

        global_V[admm_b + curr_global_idx]      = s_V[curr_local_idx];
        global_Z[admm_b + curr_global_idx]      = s_Z[curr_local_idx];
        global_Theta[admm_b + curr_global_idx]  = s_Theta[curr_local_idx];
        global_Beta[admm_b + curr_global_idx]   = s_Beta[curr_local_idx];
        global_Lambda[admm_b + curr_global_idx] = s_Lambda[curr_local_idx];
        if constexpr (N_GLOBAL > 0) {
            if (is_global) {
                global_Psi[((size_t)branch * N + (size_t)k_global) * N_GLOBAL + g_idx] = s_Psi[k_local * N_GLOBAL + g_idx];
            }
        }

        const float x_new = s_X[next_local_idx];
        if (sqp_tol > 0.0f && iterations > 0) {
            const float x_old = global_x_full[traj_b + next_global_idx];
            if (detail::is_finite_bits(x_new) && detail::is_finite_bits(x_old)) {
                const float e_inv = sv_b->EInvVec[i];
                const float diff  = fabsf(x_new - x_old) * e_inv;
                const float scale = fmaxf(1.0f, fabsf(x_new) * e_inv);
                my_step = diff / scale;
            } else {
                // Propagate non-finite through fmaxf as +Inf -> sentinel -1.0f -> NaN
                my_step = __int_as_float(0x7f800000);
            }
        }
        global_x_full[traj_b + next_global_idx] = x_new;

        if (k_global == 0 && i < NU) {
            out_b[i]      = s_X[NX_BAR + NX + i];
            out_b[NU + i] = last_du_val;
        }
    }

    float sqp_step = 0.0f;
    if (sqp_tol > 0.0f && iterations > 0) {
        // Guard s_warp_sums against the final block_reduce_sum(my_dual_val) still reading it in warp 0
        __syncthreads();
        sqp_step = detail::block_reduce_max(my_step, s_warp_sums);
        const size_t res_b = (size_t)branch * 5 * gridDim.x;
        if (block_idx == 0 && (tid >> 5) == 0) {
            unsigned* const fin_step = reinterpret_cast<unsigned*>(d_block_residuals) + res_b + 4 * gridDim.x;
            sqp_step = detail::gather_sentinel_max(fin_step, gridDim.x, sqp_step);
        } else if (block_idx > 0 && tid == 0) {
            unsigned* const fin_step = reinterpret_cast<unsigned*>(d_block_residuals) + res_b + 4 * gridDim.x;
            detail::st_relaxed_u32(fin_step + block_idx, detail::encode_residual(sqp_step));
        }
    }

    if (block_idx == 0 && tid == 0) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            out_b[Traits::OUT_SQP_OFFSET + sqp_idx * 4 + j] = out_b[2 * NU + j];
        }
        const int sqp_exec = (sqp_idx == 0) ? 1 : ((int)out_b[Traits::OUT_SQP_EXECUTED] + 1);
        out_b[Traits::OUT_SQP_EXECUTED] = (float)sqp_exec;
        out_b[Traits::OUT_SQP_STEP]     = sqp_step;
        if (d_sqp_done) {
            const bool is_nf   = (s_conv_flag == 2);
            const bool is_conv = (s_conv_flag == 1);
            const bool step_ok = (iterations > 0) && detail::is_finite_bits(sqp_step) && (sqp_step <= sqp_tol);
            bool done = is_nf || (is_conv && step_ok);
            if constexpr (MultiBranch) {
                detail::sqp_grace_finish(d_sqp_done + gridDim.y, branch, sqp_idx, (int)out_b[2 * NU], done && !is_nf, !is_nf);
                if (sqp_idx >= d_sqp_done[gridDim.y + detail::SqpGrace::DEADLINE]) done = true; // no need to linearize again
            }
            d_sqp_done[branch] = done ? 1 : 0;
        }
    }
}

} // namespace cuda_mpc

