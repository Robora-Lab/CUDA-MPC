// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/Robora-Lab/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
// B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
// arXiv:2608.03051, 2026.
//
// Multi-branch kernels (K > 1): start every branch, then score them all and pick the winner.
// The branches themselves are solved by the ordinary kernels, launched with blockIdx.y = branch.

#pragma once

#include "../common.cuh"
#include "../cost.cuh"
#include "admm_kernels.cuh"
#include "trajectory_kernels.cuh"

namespace cuda_mpc {

// Warm start of all K branches (blockIdx.y = branch), like prep_step_kernel: starts[b] says where branch b starts.
// Also opens the outer-SQP grace window (see detail::SqpGrace).
template <int NX, int NU_FIXED, int NX_BAR, int COPIES, int PAIRS, int N_GLOBAL = 0>
__global__ void prep_branches_kernel(
    int N,
    const int* __restrict__ starts,        // BranchSeed or detail::BRANCH_GIVEN_PLAN, one per branch
    const int* __restrict__ best_branch,   // winner of the previous solve
    const BranchMetrics* __restrict__ metrics,
    int sqp_grace,
    detail::AdmmPrepMode admm_mode,
    const float* __restrict__ x0u0, int x0u0_stride, // stride 0: every branch starts from the same state
    const float* __restrict__ src_traj, float* __restrict__ dst_traj,
    const float* __restrict__ src_admm, float* __restrict__ dst_admm,
    const float* __restrict__ src_W,    float* __restrict__ dst_W,
    const float* __restrict__ src_S,    float* __restrict__ dst_S,
    const float* __restrict__ seed_traj,
    int* __restrict__ sqp_done,
    const float* __restrict__ src_Psi = nullptr, float* __restrict__ dst_Psi = nullptr
) {
    const int K      = gridDim.y;
    const int branch = blockIdx.y;
    const int tid    = blockIdx.x * blockDim.x + threadIdx.x;

    if (branch == 0 && tid == 0) {
        const int  inc  = detail::incumbent_branch(starts, *best_branch);
        const bool open = sqp_grace >= 0 && metrics[*best_branch].feasible;
        sqp_done[K + detail::SqpGrace::INCUMBENT] = open ? inc : -1;
        sqp_done[K + detail::SqpGrace::WINDOW]    = sqp_grace;
        sqp_done[K + detail::SqpGrace::DEADLINE]  = detail::SqpGrace::NONE;
        sqp_done[K + detail::SqpGrace::PROGRESS]  = 0;
        sqp_done[K + detail::SqpGrace::STOP_ITER] = detail::SqpGrace::NONE;
    }

    const int start = starts[branch];
    detail::TrajPrepMode traj_mode = detail::TrajPrepMode::Shift;
    const float* traj = src_traj;
    int src = branch;
    if (start == (int)BranchSeed::ShiftBest)           src = *best_branch;
    else if (start == (int)BranchSeed::HoldState)      traj_mode = detail::TrajPrepMode::HoldState;
    else if (start == (int)BranchSeed::Zero)           traj_mode = detail::TrajPrepMode::Zero;
    else if (start == (int)BranchSeed::SeedTrajectory) { traj_mode = detail::TrajPrepMode::Copy; traj = seed_traj; }
    else if (start == detail::BRANCH_GIVEN_PLAN)       traj_mode = detail::TrajPrepMode::Copy;
    const bool keeps_admm = start == (int)BranchSeed::ShiftBest || start == (int)BranchSeed::ShiftOwn
                         || start == detail::BRANCH_GIVEN_PLAN;

    const size_t n_traj = (size_t)(N + 1) * NX_BAR;
    const size_t n_admm = (size_t)5 * N * NX_BAR;
    const size_t n_W    = (size_t)2 * COPIES * N * NX_BAR;
    const size_t n_S    = (size_t)2 * N * PAIRS;
    const size_t n_Psi  = (size_t)N * N_GLOBAL;
    prep_warm_start<NX, NU_FIXED, NX_BAR, COPIES, PAIRS, N_GLOBAL>(
        tid, gridDim.x * blockDim.x, N, traj_mode, keeps_admm ? admm_mode : detail::AdmmPrepMode::Zero,
        x0u0 + (size_t)branch * x0u0_stride,
        traj     + src * n_traj, dst_traj + branch * n_traj,
        src_admm + src * n_admm, dst_admm + branch * n_admm,
        src_W    + src * n_W,    dst_W    + branch * n_W,
        src_S    + src * n_S,    dst_S    + branch * n_S,
        (N_GLOBAL > 0) ? (src_Psi + src * n_Psi) : nullptr,
        (N_GLOBAL > 0) ? (dst_Psi + branch * n_Psi) : nullptr
    );
}

// One RK4 step x <- x_{k+1} of the model, as the linearization discretizes it
template <typename Model>
__device__ __forceinline__ void rk4_step(float* x, const float* u, float dt, const typename ModelTraits<Model>::Params& p) {
    constexpr int NX = ModelTraits<Model>::NX;
    float xs[NX], dx[NX], sum[NX];
    for (int i = 0; i < NX; ++i) { xs[i] = x[i]; sum[i] = 0.0f; }
    for (int s = 0; s < 4; ++s) {
        Model::dynamics(xs, u, dx, p);
        const float weight = (s == 0 || s == 3) ? 1.0f : 2.0f;
        const float ahead  = (s < 2) ? 0.5f * dt : dt; // where the next slope is taken
        for (int i = 0; i < NX; ++i) {
            sum[i] += weight * dx[i];
            xs[i] = x[i] + ((s < 3) ? ahead * dx[i] : (dt / 6.0f) * sum[i]);
        }
        if constexpr (ModelTraits<Model>::HAS_STATE_PROJECTION) Model::project_state(xs, p);
    }
    for (int i = 0; i < NX; ++i) x[i] = xs[i];
}

// Score every branch (blockIdx.y) on the problem as posed: the shared reference, the nonlinear dynamics and
// the nonlinear constraints, in physical units. Each thread takes stages k = tid, tid + blockDim, ...: with
// the planned x_k as the start of stage k, the stages are independent of each other.
template <typename Model, typename Constraint, typename Cost = NoNonlinearCost>
__global__ void score_branches_kernel(
    int N,
    float dt,
    const SolverVectors<ModelTraits<Model>::NX_BAR, ModelTraits<Model>::NU>* __restrict__ sv, // branch 0 (base rho)
    typename ModelTraits<Model>::Params mp,
    typename Constraint::Params cp,
    const typename Constraint::Params* __restrict__ stage_cp, // optional, entry k for node k
    const unsigned* __restrict__ stage_mask,                  // optional, entry k for node k
    const float* __restrict__ x0u0,
    const float* __restrict__ ref,
    const float* __restrict__ all_traj,
    const float* __restrict__ all_output,
    const float* __restrict__ rho_scales,
    float rho_sum, // sum of the unscaled RhoVec
    int n_sqp_stats,
    BranchSelectorOptions sel,
    BranchMetrics* __restrict__ metrics,
    typename Cost::Params cost_p = {},
    const typename Cost::Params* __restrict__ stage_cost_p = nullptr,
    const unsigned* __restrict__ stage_cost_mask = nullptr
) {
    using Traits = ModelTraits<Model>;
    constexpr int NX       = Traits::NX;
    constexpr int NU       = Traits::NU;
    constexpr int NU_CTRL  = Traits::NU_CTRL;
    constexpr int N_GLOBAL = Traits::N_GLOBAL;
    constexpr int N_AUX    = Traits::N_AUX;
    constexpr int NX_USER  = NX + NU_CTRL + N_GLOBAL + N_AUX;
    constexpr int NX_BAR   = Traits::NX_BAR;

    const int branch = blockIdx.y;
    const float* const traj = all_traj + (size_t)branch * (N + 1) * NX_BAR;
    __shared__ float s_warp[32];

    float cost = 0.0f, dyn_defect = 0.0f, box_viol = 0.0f, cons_viol = 0.0f;
    bool  finite = true;

    for (int k = threadIdx.x; k < N; k += blockDim.x) {
        const int node = k + 1;
        const float* const row   = traj + (size_t)node * NX_BAR;                         // (x_{k+1}, u_k), scaled
        const float* const prev  = (k > 0) ? traj + (size_t)k * NX_BAR : x0u0;           // (x_k, u_{k-1})
        const float* const r     = ref + (size_t)node * NX_BAR;
        const float* const q     = stage_cost_weights(sv, k, N);

        float w[NX_BAR], x[NX], u[NU];
        for (int i = 0; i < NX_BAR; ++i) {
            finite = finite && detail::is_finite_bits(row[i]);
            w[i] = row[i] * sv->EInvVec[i];
            if (i < NX) x[i] = prev[i] * sv->EInvVec[i];
            else        u[i - NX] = w[i];
            if (i >= NX_USER) continue; // hidden constraint duals: no cost, checked through their constraints

            box_viol = fmaxf(box_viol, fabsf(row[i] - clamp_to_bounds(sv, node, i, row[i])) * sv->EInvVec[i]);
            if constexpr (N_GLOBAL > 0) {
                if (i >= Traits::GLOBAL_OFFSET && i < Traits::GLOBAL_OFFSET + N_GLOBAL) {
                    cons_viol = fmaxf(cons_viol, fabsf(row[i] - traj[NX_BAR + i]) * sv->EInvVec[i]);
                }
            }
            const float e = row[i] - r[i];
            cost += 0.5f * q[i] * e * e;
            if (i >= NX) {
                const float du = row[i] - prev[i];
                cost += 0.5f * sv->WduDiag[i - NX] * du * du;
            }
        }

        rk4_step<Model>(x, u, dt, mp);
        for (int i = 0; i < NX; ++i) {
            finite = finite && detail::is_finite_bits(x[i]);
            dyn_defect = fmaxf(dyn_defect, fabsf(x[i] - w[i]));
        }
        cons_viol = fmaxf(cons_viol, constraint_violation<Constraint>(
            w, stage_cp ? stage_cp[node] : cp, stage_mask ? stage_mask[node] : ~0u));
        if constexpr (Cost::HAS_NONLINEAR) {
            const float c_nl = Cost::eval(w, stage_cost_p ? stage_cost_p[node] : cost_p,
                                          stage_cost_mask ? stage_cost_mask[node] : ~0u);
            finite = finite && detail::is_finite_bits(c_nl);
            cost += c_nl;
        }
    }

    const float inf = __int_as_float(0x7f800000);
    if (!finite) cost = inf;
    cost       = detail::block_reduce_sum(cost, s_warp);       __syncthreads();
    dyn_defect = detail::block_reduce_max(dyn_defect, s_warp); __syncthreads();
    box_viol   = detail::block_reduce_max(box_viol, s_warp);   __syncthreads();
    cons_viol  = detail::block_reduce_max(cons_viol, s_warp);

    if (threadIdx.x == 0) {
        const float* const out = all_output + (size_t)branch * Traits::OUT_TOTAL;
        const float primal = out[2 * NU + 2];

        BranchMetrics m;
        m.primal_residual = primal;
        m.prim_rms   = sqrtf(primal / fmaxf((float)N * rho_sum * rho_scales[branch], 1e-30f));
        m.cost       = cost;
        m.dyn_defect = dyn_defect;
        m.box_viol   = box_viol;
        m.cons_viol  = cons_viol;
        const int n_sqp = min((int)out[Traits::OUT_SQP_EXECUTED], n_sqp_stats);
        for (int sq = 0; sq < n_sqp; ++sq) m.iters += (int)out[Traits::OUT_SQP_OFFSET + 4 * sq];

        // The residual sums every entry's, so it is non-finite if anything in the branch diverged
        if (detail::is_finite_bits(cost) && detail::is_finite_bits(out[2 * NU + 1]) && detail::is_finite_bits(dyn_defect)) {
            m.feasible = m.prim_rms <= sel.max_prim_rms && dyn_defect <= sel.max_dyn_defect
                      && box_viol <= sel.max_box_viol && cons_viol <= sel.max_cons_viol;
        } else {
            m.cost = m.primal_residual = m.prim_rms = m.dyn_defect = m.box_viol = m.cons_viol = inf;
        }
        metrics[branch] = m;
    }
}

// Pick the winner from the scores and copy its output block: the cheapest feasible branch, except that a
// feasible incumbent keeps its place unless it is beaten by switch_margin. One block.
template <int OUT_TOTAL>
__global__ void select_branch_kernel(
    int K,
    const int* __restrict__ starts,
    const BranchMetrics* __restrict__ metrics,
    BranchSelectorOptions sel,
    const float* __restrict__ all_output,
    int* __restrict__ best_branch,
    float* __restrict__ best_output
) {
    __shared__ int s_best;
    if (threadIdx.x == 0) {
        int   feasible = -1, least_bad = 0;
        float least_bad_score = __int_as_float(0x7f800000);
        for (int b = 0; b < K; ++b) {
            const BranchMetrics& m = metrics[b];
            if (!detail::is_finite_bits(m.cost)) continue;
            if (m.feasible && (feasible < 0 || m.cost < metrics[feasible].cost)) feasible = b;
            const float score = m.cost + sel.infeasibility_weight * (m.prim_rms + m.dyn_defect + m.box_viol + m.cons_viol);
            if (score < least_bad_score) { least_bad = b; least_bad_score = score; }
        }
        s_best = (feasible >= 0) ? feasible : least_bad;

        const int inc = detail::incumbent_branch(starts, *best_branch);
        if (feasible >= 0 && metrics[inc].feasible
            && metrics[feasible].cost >= metrics[inc].cost * (1.0f - sel.switch_margin)) s_best = inc;
        *best_branch = s_best;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < OUT_TOTAL; i += blockDim.x) best_output[i] = all_output[(size_t)s_best * OUT_TOTAL + i];
}

} // namespace cuda_mpc
