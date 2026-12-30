// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/Robora-Lab/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
// B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
// arXiv:2608.03051, 2026.
//
// MPCSolver: the SQP solver with parallel-in-horizon consensus ADMM. MPCSolverCore owns the GPU
// buffers, CUDA graph and solve loop (linearize, ADMM, line search, warm start); SolverFrontend
// provides the state/input API (costs, bounds, references, per-node values and constraint masks).

#pragma once

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

#include "common.cuh"
#include "linalg.cuh"
#include "preconditioning.cuh"
#include "constraints/box_constraint.cuh"
#include "kernels/trajectory_kernels.cuh"
#include "kernels/linearization_kernels.cuh"
#include "kernels/admm_kernels.cuh"

namespace cuda_mpc {

// ============================================
//      UNIFIED GPU MPC SOLVER
// ============================================
// MPCSolverCore runs a model whose stage vector already holds every variable; MPCSolver (below) is
// the same solver, plus automatic placement of constraint slacks/duals when the constraints ask for it.
namespace detail {
// SolverOptions' per-entry vectors are empty or have the model's sizes
inline void check_option_sizes(const SolverOptions& o, int nx, int nu) {
    auto check = [](const std::vector<float>& v, int n, const char* what, const char* dim) {
        if (!v.empty() && (int)v.size() != n)
            throw std::invalid_argument(std::string("[cuda_mpc] SolverOptions::") + what + " has " + std::to_string(v.size()) +
                                        " values, expected " + dim + " = " + std::to_string(n));
    };
    check(o.rho_x, nx, "rho_x", "NX");
    check(o.rho_u, nu, "rho_u", "NU");
    check(o.precond_x, nx, "precond_x", "NX");
    check(o.precond_u, nu, "precond_u", "NU");
    check(o.scaling, nx + nu, "scaling", "NX + NU");
    for (float e : o.scaling)
        if (!(e > 0.0f)) throw std::invalid_argument("[cuda_mpc] SolverOptions::scaling must be > 0");
    if (!(o.sqp_tol >= 0.0f))
        throw std::invalid_argument("[cuda_mpc] SolverOptions::sqp_tol must be >= 0");
}
} // namespace detail

template <typename Model, typename Constraint = BoxConstraint<Model>>
class MPCSolverCore {
public:
    using Traits           = ModelTraits<Model>;
    using ModelParams      = typename Traits::Params;
    using ConstraintParams = typename Constraint::Params;

    static constexpr int NX      = Traits::NX;
    static constexpr int NU      = Traits::NU;
    static constexpr int NU_CTRL = Traits::NU_CTRL;
    static constexpr int NX_BAR  = Traits::NX_BAR;

    explicit MPCSolverCore(int horizon_N) : N_(horizon_N) {
        if (N_ < 1) {
            throw std::invalid_argument("[cuda_mpc] horizon N must be >= 1 (got " + std::to_string(N_) + ")");
        }
        // Any failure below releases everything allocated so far before the exception propagates
        try {
            init_resources();
        } catch (...) {
            release();
            throw;
        }
    }

    ~MPCSolverCore() {
        release();
    }

    MPCSolverCore(const MPCSolverCore&) = delete;
    MPCSolverCore& operator=(const MPCSolverCore&) = delete;

private:
    void init_resources() {
        CUDA_MPC_CHECK(cudaGetDevice(&device_));
        CUDA_MPC_CHECK(cudaStreamCreate(&stream_));

        int num_sms = 0, max_bpsm = 0;
        CUDA_MPC_CHECK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, device_));
        CUDA_MPC_CHECK(cudaDeviceGetAttribute(&max_bpsm, cudaDevAttrMaxBlocksPerMultiprocessor, device_));
        num_sms_ = std::max(num_sms, 1);
        const size_t max_exch_blocks = (size_t)std::min(N_, std::max(num_sms_ * std::max(max_bpsm, 1), 1));

        const size_t traj_sz = (size_t)(N_ + 1) * NX_BAR * sizeof(float);
        const size_t sz_vars = (size_t)N_ * NX_BAR * sizeof(float);
        exch_sz_   = (size_t)2 * max_exch_blocks * NX_BAR * sizeof(float);
        res_bytes_ = (size_t)std::max(5 * (int)max_exch_blocks, 256) * sizeof(float);

        for (int b = 0; b < 2; ++b) {
            CUDA_MPC_CHECK(cudaMalloc(&d_X_traj_[b],    traj_sz));
            CUDA_MPC_CHECK(cudaMalloc(&d_admm_bank_[b], 5 * sz_vars));
        }
        CUDA_MPC_CHECK(cudaMalloc(&d_Ref_,    traj_sz));
        CUDA_MPC_CHECK(cudaMalloc(&d_sv_,     sizeof(SolverVectors<NX_BAR, NU>)));

        CUDA_MPC_CHECK(cudaMalloc(&d_Output_, Traits::OUT_TOTAL * sizeof(float)));
        CUDA_MPC_CHECK(cudaMalloc(&d_x0u0_,   (NX + NU) * sizeof(float)));

        const size_t mat_stages = Traits::IS_LTI ? 1 : (size_t)N_;
        const size_t hi_stages  = Traits::IS_LTI ? 2 : (size_t)N_;
        CUDA_MPC_CHECK(cudaMalloc(&d_A_,   mat_stages * Traits::SZ_A   * sizeof(float)));
        CUDA_MPC_CHECK(cudaMalloc(&d_B_,   mat_stages * Traits::SZ_B   * sizeof(float)));
        CUDA_MPC_CHECK(cudaMalloc(&d_ATr_, mat_stages * Traits::SZ_ATR * sizeof(float)));
        CUDA_MPC_CHECK(cudaMalloc(&d_Et_,  mat_stages * Traits::SZ_E   * sizeof(float)));
        CUDA_MPC_CHECK(cudaMalloc(&d_Hi_,  hi_stages  * Traits::SZ_HI  * sizeof(float)));
        CUDA_MPC_CHECK(cudaMalloc(&d_JB_,  mat_stages * Traits::SZ_JB  * sizeof(float)));

        CUDA_MPC_CHECK(cudaMalloc(&d_exch_X_,   exch_sz_));
        CUDA_MPC_CHECK(cudaMalloc(&d_exch_ZVL_, 3 * exch_sz_));
        CUDA_MPC_CHECK(cudaMemset(d_exch_X_,    0xFF, exch_sz_));
        CUDA_MPC_CHECK(cudaMemset(d_exch_ZVL_,  0xFF, 3 * exch_sz_));

        CUDA_MPC_CHECK(cudaMalloc(&d_block_residuals_, res_bytes_));
        CUDA_MPC_CHECK(cudaMemset(d_block_residuals_, 0xFF, res_bytes_));
        CUDA_MPC_CHECK(cudaMalloc(&d_converged_, sizeof(int)));
        CUDA_MPC_CHECK(cudaMemset(d_converged_, 0, sizeof(int)));
        CUDA_MPC_CHECK(cudaMalloc(&d_sqp_done_, sizeof(int)));
        CUDA_MPC_CHECK(cudaMemset(d_sqp_done_, 0, sizeof(int)));

        if constexpr (Constraint::COPIES > 0) {
            const size_t w_sz = (size_t)2 * Constraint::COPIES * N_ * NX_BAR * sizeof(float);
            const size_t s_sz = (size_t)std::max(2 * N_ * Constraint::PAIRS, 1) * sizeof(float);
            for (int b = 0; b < 2; ++b) {
                CUDA_MPC_CHECK(cudaMalloc(&d_W_[b], w_sz));
                CUDA_MPC_CHECK(cudaMalloc(&d_S_[b], s_sz));
            }
            CUDA_MPC_CHECK(cudaMalloc(&d_cons_, (size_t)std::max(N_ * Constraint::DATA_SIZE, 1) * sizeof(float)));
        }

        CUDA_MPC_CHECK(cudaHostAlloc(&h_Output_, Traits::OUT_TOTAL * sizeof(float), cudaHostAllocDefault));
        CUDA_MPC_CHECK(cudaHostAlloc(&h_X_traj_, traj_sz,                           cudaHostAllocDefault));
        CUDA_MPC_CHECK(cudaHostAlloc(&h_x0u0_,   (NX + NU) * sizeof(float),         cudaHostAllocDefault));

        ref_traj_.assign((size_t)(N_ + 1) * NX_BAR, 0.0f);
        ref_unscaled_.assign((size_t)(N_ + 1) * NX_BAR, 0.0f);
        E_vec_.assign(NX_BAR, 1.0f);
        E_inv_vec_.assign(NX_BAR, 1.0f);

        // Configure warp linearization shared memory: opt in when SMEM > 48 KB, and request
        // max shared-memory carveout when SMEM > 16 KB so multiple blocks co-reside per SM.
        if constexpr (Traits::USE_WARP_LIN) {
            using Layout = WarpLinLayout<Model>;
            int max_shared_mem = 0;
            CUDA_MPC_CHECK(cudaDeviceGetAttribute(&max_shared_mem, cudaDevAttrMaxSharedMemoryPerBlockOptin, device_));
            if constexpr (Layout::SMEM > Layout::DEFAULT_SMEM) {
                if (Layout::SMEM > max_shared_mem) {
                    throw std::runtime_error("[cuda_mpc] the linearization of this model needs " + std::to_string(Layout::SMEM) +
                                             " bytes of shared memory per block; this GPU allows " +
                                             std::to_string(max_shared_mem));
                }
                configure_kernel_smem((void*)linearization_kernel_warp<Model, false>, max_shared_mem);
                configure_kernel_smem((void*)linearization_kernel_warp<Model, true>,  max_shared_mem);
            } else if constexpr (Layout::SMEM > 16 * 1024) {
                if (max_shared_mem > Layout::DEFAULT_SMEM) {
                    cudaFuncSetAttribute((void*)linearization_kernel_warp<Model, false>,
                                         cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                    cudaFuncSetAttribute((void*)linearization_kernel_warp<Model, true>,
                                         cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                    cudaGetLastError();
                }
            }
        }

        reset();
    }

    // Frees every resource; safe on a partially constructed solver (all handles start as nullptr).
    // Errors are ignored here: release() runs in the destructor and on the exception path.
    void release() noexcept {
        destroy_graph();
        float** dev_bufs[] = {
            &d_X_traj_[0], &d_X_traj_[1],
            &d_admm_bank_[0], &d_admm_bank_[1],
            &d_Ref_, &d_Output_, &d_x0u0_,
            &d_A_, &d_B_, &d_Et_, &d_Hi_, &d_ATr_, &d_JB_,
            &d_block_residuals_,
            &d_W_[0], &d_W_[1], &d_S_[0], &d_S_[1], &d_cons_,
            &d_stage_xmin_, &d_stage_xmax_, &d_stage_q_
        };
        for (float** p : dev_bufs) {
            if (*p) cudaFree(*p);
            *p = nullptr;
        }
        if (d_exch_X_)    { cudaFree(d_exch_X_);    d_exch_X_    = nullptr; }
        if (d_exch_ZVL_)  { cudaFree(d_exch_ZVL_);  d_exch_ZVL_  = nullptr; }
        if (d_sv_)        { cudaFree(d_sv_);        d_sv_ = nullptr; }
        if (d_stage_cp_)  { cudaFree(d_stage_cp_);  d_stage_cp_ = nullptr; }
        if (d_stage_mask_) { cudaFree(d_stage_mask_); d_stage_mask_ = nullptr; }
        if (d_converged_) { cudaFree(d_converged_); d_converged_ = nullptr; }
        if (d_sqp_done_)  { cudaFree(d_sqp_done_);  d_sqp_done_  = nullptr; }
        float** host_bufs[] = { &h_Output_, &h_X_traj_, &h_x0u0_ };
        for (float** p : host_bufs) {
            if (*p) cudaFreeHost(*p);
            *p = nullptr;
        }
        if (stream_) { cudaStreamDestroy(stream_); stream_ = nullptr; }
    }

public:
    // ---- Configuration API ----
    // Model and constraint parameters can change between any two solves at no extra cost: the
    // captured graph's kernel arguments are updated in place. (The scaling chosen by set_cost /
    // set_cost_and_bounds stays as it was; call set_cost again to recompute it.)
    void set_model_params(const ModelParams& p) {
        model_params_ = p;
        lti_valid_ = false;
        update_graph_params(ParamKind::ModelParams);
    }

    void set_constraint_params(const ConstraintParams& p) {
        constraint_params_ = p;
        cons_dirty_ = true;
        update_graph_params(ParamKind::ConstraintParams);
    }

    void set_options(const SolverOptions& opts) {
        detail::check_option_sizes(opts, NX, NU);
        if (opts.sqp_iterations != opts_.sqp_iterations ||
            opts.admm_iterations != opts_.admm_iterations ||
            opts.dt != opts_.dt ||
            opts.exit_tol != opts_.exit_tol ||
            opts.rel_tol != opts_.rel_tol ||
            opts.sqp_tol != opts_.sqp_tol ||
            opts.warm_start != opts_.warm_start ||
            opts.initial_guess != opts_.initial_guess ||
            opts.carry_passive_inputs != opts_.carry_passive_inputs) {
            destroy_graph();
        }
        const bool cost_inputs_changed =
            opts.dt != opts_.dt || opts.rho != opts_.rho || opts.rho_x != opts_.rho_x || opts.rho_u != opts_.rho_u ||
            opts.preconditioning != opts_.preconditioning || opts.precond_x != opts_.precond_x ||
            opts.precond_u != opts_.precond_u || opts.scaling != opts_.scaling;
        opts_ = opts;
        if (cost_from_options_ && cost_inputs_changed) apply_cost_from_options();
    }

    // Stage-vector cost and bounds (NX + NU values each, Wdu NU) with the ADMM penalty and scaling of
    // SolverOptions (rho, rho_x, rho_u, preconditioning, precond_x, precond_u, scaling, dt). They are
    // re-applied whenever those options or the model parameters change. This is what set_cost and
    // the box's parameters use.
    void set_stage_vector_cost(const std::vector<float>& Q, const std::vector<float>& Q_terminal,
                               const std::vector<float>& x_min, const std::vector<float>& x_max,
                               const std::vector<float>& Wdu = {}) {
        cost_args_ = {Q, Q_terminal, x_min, x_max, Wdu};
        cost_from_options_ = true;
        apply_cost_from_options();
    }

    // Stage-vector cost and bounds with their own ADMM penalty (rho_x, rho_u) and scaling (the model's
    // preconditioner at nominal_dt and (x_nom, u_nom), or custom_E); SolverOptions' rho and scaling
    // are not used
    void set_cost_and_bounds(
        const std::vector<float>& Q,
        const std::vector<float>& Q_terminal,
        const std::vector<float>& x_min,
        const std::vector<float>& x_max,
        const std::vector<float>& rho_x,
        const std::vector<float>& rho_u,
        const std::vector<float>& Wdu = {},
        float nominal_dt = 0.05f,
        const std::vector<float>& x_nom = {},
        const std::vector<float>& u_nom = {},
        const std::vector<float>& custom_E = {}
    ) {
        std::vector<float> E;
        if (!custom_E.empty()) {
            E.assign(NX_BAR, 1.0f);
            for (int i = 0; i < NX_BAR && i < (int)custom_E.size(); ++i) E[i] = custom_E[i];
        } else if constexpr (Traits::USE_PRECONDITIONING) {
            E = compute_diagonal_preconditioner<Model>(nominal_dt, x_nom, u_nom, model_params_);
        } else {
            E.assign(NX_BAR, 1.0f);
        }
        cost_args_ = {Q, Q_terminal, x_min, x_max, Wdu};
        cost_from_options_ = false;
        upload_cost(E, rho_x, rho_u);
    }

private:
    struct CostArgs { std::vector<float> Q, QT, x_min, x_max, Wdu; };

    bool precondition_from_dynamics() const {
        if (!opts_.scaling.empty()) return false;
        return opts_.preconditioning == Preconditioning::Dynamics ||
               (opts_.preconditioning == Preconditioning::Auto && Traits::USE_PRECONDITIONING);
    }

    // The scaling SolverOptions ask for: explicit, the Dynamics preconditioner, or none
    std::vector<float> options_scaling() const {
        if (!opts_.scaling.empty()) return opts_.scaling;
        if (precondition_from_dynamics())
            return compute_diagonal_preconditioner<Model>(opts_.dt, opts_.precond_x, opts_.precond_u, model_params_);
        return std::vector<float>(NX_BAR, 1.0f);
    }

    void apply_cost_from_options() {
        const std::vector<float> rx = opts_.rho_x.empty() ? std::vector<float>(NX, opts_.rho) : opts_.rho_x;
        const std::vector<float> ru = opts_.rho_u.empty() ? std::vector<float>(NU, opts_.rho) : opts_.rho_u;
        upload_cost(options_scaling(), rx, ru);
    }

    // Set the scaling E, then scale and upload the stored cost and bounds with it
    void upload_cost(const std::vector<float>& E, const std::vector<float>& rho_x, const std::vector<float>& rho_u) {
        set_scaling(E);
        const std::vector<float>& Q = cost_args_.Q;
        const std::vector<float>& Q_terminal = cost_args_.QT;
        const std::vector<float>& x_min = cost_args_.x_min;
        const std::vector<float>& x_max = cost_args_.x_max;
        const std::vector<float>& Wdu = cost_args_.Wdu;
        const float rho_mult = rho_u.empty() ? 1.0f : rho_u[0];
        SolverVectors<NX_BAR, NU> sv{};
        for (int i = 0; i < NX_BAR; ++i) {
            const float e  = E_vec_[i];
            const float ei = E_inv_vec_[i];
            const float qi  = (i < (int)Q.size()) ? Q[i] : 0.0f;
            const float qti = (i < (int)Q_terminal.size()) ? Q_terminal[i] : qi;
            const float lo  = (i < (int)x_min.size()) ? x_min[i] : -1e7f;
            const float hi  = (i < (int)x_max.size()) ? x_max[i] :  1e7f;
            sv.QDiag[i]   = qi  * ei * ei;
            sv.QFinal[i]  = qti * ei * ei;
            sv.XMin[i]    = (lo <= -1e4f) ? lo : lo * e;
            sv.XMax[i]    = (hi >=  1e4f) ? hi : hi * e;
            sv.EVec[i]    = e;
            sv.EInvVec[i] = ei;
            sv.RhoVec[i]  = rho_mult;
        }
        for (int i = 0; i < NX && i < (int)rho_x.size(); ++i) sv.RhoVec[i]      = rho_x[i];
        for (int i = 0; i < NU && i < (int)rho_u.size(); ++i) sv.RhoVec[NX + i] = rho_u[i];
        // Pair constraints (z_a - z_b) carry the penalty rho_P = RhoVec[a]; giving both members the
        // same RhoVec keeps the kernel's coupled pair z-update exact for any user RhoVec at no
        // per-iteration cost (the ADMM optimum does not depend on the penalty metric)
        if constexpr (Constraint::PAIRS > 0) {
            for (int p = 0; p < Constraint::PAIRS; ++p) {
                int a, b;
                Constraint::pair_members(p, &a, &b);
                sv.RhoVec[b] = sv.RhoVec[a];
            }
        }
        for (int c = 0; c < NU; ++c) {
            const float w = (c < (int)Wdu.size()) ? Wdu[c] : 0.0f;
            sv.WduDiag[c] = w * E_inv_vec_[NX + c] * E_inv_vec_[NX + c];
        }

        h_sv_ = sv;
        upload_stage_bounds(); // keep previously set per-node bounds and costs consistent with the new scaling E
        upload_stage_cost();
        CUDA_MPC_CHECK(cudaMemcpyAsync(d_sv_, &h_sv_, sizeof(h_sv_), cudaMemcpyHostToDevice, stream_));
        upload_reference(); // keep a previously set reference consistent with the new scaling E
        CUDA_MPC_CHECK(cudaStreamSynchronize(stream_));
        lti_valid_ = false;
        cons_dirty_ = true;
        destroy_graph();
    }

    // Current active ping-pong bank accessors (always point to the most recent plan & ADMM state)
    float* cur_traj() { return d_X_traj_[cur_bank_]; }
    float* cur_admm() { return d_admm_bank_[cur_bank_]; }
    float* cur_W()    { return d_W_[cur_bank_]; }
    float* cur_S()    { return d_S_[cur_bank_]; }

    // Change the scaling E. The current plan is re-expressed in the new scaling; an ADMM state from
    // earlier solves belongs to the old one and is cleared.
    void set_scaling(const std::vector<float>& E) {
        if (E == E_vec_) return;
        const size_t total = (size_t)(N_ + 1) * NX_BAR;
        CUDA_MPC_CHECK(cudaMemcpyAsync(h_X_traj_, cur_traj(), total * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CUDA_MPC_CHECK(cudaStreamSynchronize(stream_));
        for (size_t idx = 0; idx < total; ++idx) h_X_traj_[idx] = h_X_traj_[idx] * E_inv_vec_[idx % NX_BAR] * E[idx % NX_BAR];
        CUDA_MPC_CHECK(cudaMemcpyAsync(cur_traj(), h_X_traj_, total * sizeof(float), cudaMemcpyHostToDevice, stream_));
        if (solved_) clear_admm_state();
        E_vec_ = E;
        E_inv_vec_.resize(NX_BAR);
        for (int i = 0; i < NX_BAR; ++i) E_inv_vec_[i] = 1.0f / E_vec_[i];
    }

    // Zero the active bank's ADMM variables, multipliers and constraint copies (asynchronously)
    void clear_admm_state() {
        const size_t sz_vars = (size_t)N_ * NX_BAR * sizeof(float);
        CUDA_MPC_CHECK(cudaMemsetAsync(cur_admm(), 0, 5 * sz_vars, stream_));
        if constexpr (Constraint::COPIES > 0) {
            CUDA_MPC_CHECK(cudaMemsetAsync(cur_W(), 0, (size_t)2 * Constraint::COPIES * N_ * NX_BAR * sizeof(float), stream_));
            CUDA_MPC_CHECK(cudaMemsetAsync(cur_S(), 0, (size_t)std::max(2 * N_ * Constraint::PAIRS, 1) * sizeof(float), stream_));
        }
    }

    // Back to the cold state of a new solver (asynchronously): zero ADMM state and plan on bank 0,
    // next solve is a first solve
    void cold_state() {
        cur_bank_ = 0;
        clear_admm_state();
        CUDA_MPC_CHECK(cudaMemsetAsync(d_Output_, 0, Traits::OUT_TOTAL * sizeof(float), stream_));
        CUDA_MPC_CHECK(cudaMemsetAsync(cur_traj(), 0, (size_t)(N_ + 1) * NX_BAR * sizeof(float), stream_));
        first_solve_ = true;
    }

public:
    // Per-node box bounds, each of size (N+1) * NX_BAR (unscaled, row k = horizon node k, same layout
    // as set_reference_trajectory). They replace the x_min/x_max of set_cost_and_bounds at every node
    // until clear_stage_bounds(); |values| >= 1e4 mean unbounded. Can be updated between solves.
    void set_stage_bounds(const std::vector<float>& x_min, const std::vector<float>& x_max) {
        const size_t total = (size_t)(N_ + 1) * NX_BAR;
        if (x_min.size() != total || x_max.size() != total) {
            throw std::invalid_argument("cuda_mpc::Solver::set_stage_bounds: x_min and x_max must each have (N+1)*NX_BAR = "
                                        + std::to_string(total) + " entries");
        }
        for (size_t idx = 0; idx < total; ++idx) {
            if (x_min[idx] > x_max[idx]) {
                throw std::invalid_argument("cuda_mpc::Solver::set_stage_bounds: x_min > x_max at node "
                                            + std::to_string(idx / NX_BAR) + ", component " + std::to_string(idx % NX_BAR));
            }
        }
        if (!d_stage_xmin_) {
            CUDA_MPC_CHECK(cudaMalloc(&d_stage_xmin_, total * sizeof(float)));
            CUDA_MPC_CHECK(cudaMalloc(&d_stage_xmax_, total * sizeof(float)));
        }
        const bool was_per_node = per_node_active();
        stage_min_unscaled_ = x_min;
        stage_max_unscaled_ = x_max;
        if (!was_per_node) destroy_graph(); // re-capture with the PerNode ADMM kernel
        upload_stage_bounds();
        CUDA_MPC_CHECK(cudaMemcpyAsync(d_sv_, &h_sv_, sizeof(h_sv_), cudaMemcpyHostToDevice, stream_));
        CUDA_MPC_CHECK(cudaStreamSynchronize(stream_));
    }

    // Return to the uniform x_min/x_max of set_cost_and_bounds at every node
    void clear_stage_bounds() {
        const bool was_per_node = per_node_active();
        stage_min_unscaled_.clear();
        stage_max_unscaled_.clear();
        if (was_per_node != per_node_active()) destroy_graph(); // back to the uniform ADMM kernel
        upload_stage_bounds();
        CUDA_MPC_CHECK(cudaMemcpyAsync(d_sv_, &h_sv_, sizeof(h_sv_), cudaMemcpyHostToDevice, stream_));
        CUDA_MPC_CHECK(cudaStreamSynchronize(stream_));
    }

    // Per-node diagonal cost weights of size (N+1) * NX_BAR (unscaled, row k = horizon node k, same
    // layout as set_reference_trajectory; row 0 is the fixed initial node and is ignored, row N is the
    // terminal weight). They replace Q / Q_terminal of set_cost_and_bounds until clear_stage_cost().
    // IS_LTI models factor one Hessian per stage instead of two on the next solve.
    void set_stage_cost(const std::vector<float>& Q) {
        const size_t total = (size_t)(N_ + 1) * NX_BAR;
        if (Q.size() != total) {
            throw std::invalid_argument("cuda_mpc::Solver::set_stage_cost: Q must have (N+1)*NX_BAR = "
                                        + std::to_string(total) + " entries");
        }
        for (size_t idx = 0; idx < total; ++idx) {
            if (!(Q[idx] >= 0.0f)) {
                throw std::invalid_argument("cuda_mpc::Solver::set_stage_cost: Q must be >= 0 (node "
                                            + std::to_string(idx / NX_BAR) + ", component " + std::to_string(idx % NX_BAR) + ")");
            }
        }
        if (!d_stage_q_) CUDA_MPC_CHECK(cudaMalloc(&d_stage_q_, total * sizeof(float)));
        if constexpr (Traits::IS_LTI) {
            if (!lti_hi_per_stage_ && N_ > 2) {
                // Grow the LTI Hessian buffer from the shared stage/terminal pair to one factor per stage
                float* grown = nullptr;
                CUDA_MPC_CHECK(cudaMalloc(&grown, (size_t)N_ * Traits::SZ_HI * sizeof(float)));
                destroy_graph();
                cudaFree(d_Hi_);
                d_Hi_ = grown;
            }
            lti_hi_per_stage_ = true;
            lti_valid_ = false;
        }
        const bool was_per_node = per_node_active();
        stage_q_unscaled_ = Q;
        if (!was_per_node) destroy_graph(); // re-capture with the PerNode ADMM kernel
        upload_stage_cost();
        CUDA_MPC_CHECK(cudaMemcpyAsync(d_sv_, &h_sv_, sizeof(h_sv_), cudaMemcpyHostToDevice, stream_));
        CUDA_MPC_CHECK(cudaStreamSynchronize(stream_));
    }

    // Return to Q / Q_terminal of set_cost_and_bounds
    void clear_stage_cost() {
        const bool was_per_node = per_node_active();
        stage_q_unscaled_.clear();
        if (was_per_node != per_node_active()) destroy_graph(); // back to the uniform ADMM kernel
        upload_stage_cost();
        if constexpr (Traits::IS_LTI) lti_valid_ = false;  // shared stage/terminal factors again
        CUDA_MPC_CHECK(cudaMemcpyAsync(d_sv_, &h_sv_, sizeof(h_sv_), cudaMemcpyHostToDevice, stream_));
        CUDA_MPC_CHECK(cudaStreamSynchronize(stream_));
    }

    // Per-node constraint parameters: N+1 entries, entry k for horizon node k (entry 0, the fixed
    // initial node, is unused). They replace set_constraint_params' values at every node until
    // clear_stage_constraint_params(), so e.g. obstacles, ball centers, cone slopes, and the A, b /
    // C, d of LinearInequalitySet / AffineEqualitySet can change along the horizon. Every
    // constraint's per-stage precomputation (linearize) and exact projection then use its node's
    // own parameters. Can be updated between solves.
    void set_stage_constraint_params(const std::vector<ConstraintParams>& per_node) {
        static_assert(std::is_trivially_copyable<ConstraintParams>::value,
                      "per-node constraint parameters require a trivially copyable Constraint::Params");
        const size_t total = (size_t)(N_ + 1);
        if (per_node.size() != total) {
            throw std::invalid_argument("cuda_mpc::Solver::set_stage_constraint_params: expected N+1 = "
                                        + std::to_string(total) + " entries, got " + std::to_string(per_node.size()));
        }
        if (!d_stage_cp_) CUDA_MPC_CHECK(cudaMalloc(&d_stage_cp_, total * sizeof(ConstraintParams)));
        CUDA_MPC_CHECK(cudaMemcpy(d_stage_cp_, per_node.data(), total * sizeof(ConstraintParams), cudaMemcpyHostToDevice));
        cons_dirty_ = true;
        if (!stage_cp_set_) {
            stage_cp_set_ = true;
            destroy_graph(); // re-capture with the PerNode ADMM kernel and the per-node parameters
        }
    }

    // Return to set_constraint_params' values at every node
    void clear_stage_constraint_params() {
        if (stage_cp_set_) {
            stage_cp_set_ = false;
            cons_dirty_ = true;
            destroy_graph(); // back to the shared parameters (and the uniform kernel if nothing else is per node)
        }
    }

    // Number of constraints a per-node on/off mask switches: the entries of the CompositeConstraint
    // list (bit c is the constraint returned by Params::get<c>()), or 1 for any other constraint policy
    static constexpr int num_constraints() { return constraint_count<Constraint>(); }

    // Per-node constraint on/off mask: N+1 entries, entry k for horizon node k (entry 0, the fixed
    // initial node, is unused). Bit c of entry k switches constraint c on (1) or off (0) at node k; bits
    // at or above num_constraints() are ignored, so ~0u means all on. A constraint that is off at a node
    // costs nothing there: it is not linearized or projected, and its consensus copies and pairs drop out
    // of that node's z-update, duals and residuals (a copy switched back on restarts from a zero dual).
    // The first call re-captures the graph with the masked kernel; later calls only upload the mask, so
    // it can change between solves (e.g. per landing phase) at no re-capture cost.
    void set_stage_constraint_mask(const std::vector<unsigned>& per_node) {
        const size_t total = (size_t)(N_ + 1);
        if (per_node.size() != total) {
            throw std::invalid_argument("cuda_mpc::Solver::set_stage_constraint_mask: expected N+1 = "
                                        + std::to_string(total) + " entries, got " + std::to_string(per_node.size()));
        }
        if (!d_stage_mask_) CUDA_MPC_CHECK(cudaMalloc(&d_stage_mask_, total * sizeof(unsigned)));
        stage_mask_ = per_node;
        CUDA_MPC_CHECK(cudaMemcpyAsync(d_stage_mask_, stage_mask_.data(), total * sizeof(unsigned),
                                       cudaMemcpyHostToDevice, stream_));
        CUDA_MPC_CHECK(cudaStreamSynchronize(stream_));
        cons_dirty_ = true;
        if (!stage_mask_set_) {
            stage_mask_set_ = true;
            destroy_graph(); // re-capture with the masked (PerNode, UseMask) kernels
        }
    }

    // All constraints on at every node again (back to the unmasked kernels)
    void clear_stage_constraint_mask() {
        if (stage_mask_set_) {
            stage_mask_set_ = false;
            stage_mask_.clear();
            cons_dirty_ = true;
            destroy_graph();
        }
    }

    // The mask set by set_stage_constraint_mask (empty when none is set)
    const std::vector<unsigned>& stage_constraint_mask() const { return stage_mask_; }

    // Set a constant state reference across the entire horizon (uploaded once to GPU)
    void set_constant_reference(const std::vector<float>& x_ref) {
        std::fill(ref_unscaled_.begin(), ref_unscaled_.end(), 0.0f);
        for (int k = 0; k <= N_; ++k) {
            for (int i = 0; i < NX_BAR && i < (int)x_ref.size(); ++i) {
                ref_unscaled_[k * NX_BAR + i] = x_ref[i];
            }
        }
        upload_reference();
    }

    // Set a time-varying reference trajectory (size (N+1) * NX_BAR, unscaled)
    void set_reference_trajectory(const std::vector<float>& unscaled_ref) {
        const size_t total = (size_t)(N_ + 1) * NX_BAR;
        for (size_t idx = 0; idx < total && idx < unscaled_ref.size(); ++idx) {
            ref_unscaled_[idx] = unscaled_ref[idx];
        }
        upload_reference();
    }

    // Seed an explicit initial trajectory (size (N+1) * NX_BAR, unscaled). The next solve starts from it as
    // given: row k at node k (no shift), with node 0 set to x_curr and u_prev
    void set_initial_trajectory(const std::vector<float>& unscaled_traj) {
        const size_t total = (size_t)(N_ + 1) * NX_BAR;
        for (size_t idx = 0; idx < total && idx < unscaled_traj.size(); ++idx) {
            h_X_traj_[idx] = unscaled_traj[idx] * E_vec_[idx % NX_BAR];
        }
        CUDA_MPC_CHECK(cudaMemcpyAsync(cur_traj(), h_X_traj_, total * sizeof(float), cudaMemcpyHostToDevice, stream_));
        CUDA_MPC_CHECK(cudaStreamSynchronize(stream_));
        first_solve_ = false;
        plan_given_  = true;
    }

    void reset() {
        cold_state();
        CUDA_MPC_CHECK(cudaMemsetAsync(d_exch_X_,          0xFF, exch_sz_,     stream_));
        CUDA_MPC_CHECK(cudaMemsetAsync(d_exch_ZVL_,        0xFF, 3 * exch_sz_, stream_));
        CUDA_MPC_CHECK(cudaMemsetAsync(d_block_residuals_, 0xFF, res_bytes_,   stream_));
        CUDA_MPC_CHECK(cudaMemsetAsync(d_converged_,       0,    sizeof(int), stream_));
        CUDA_MPC_CHECK(cudaMemsetAsync(d_sqp_done_,        0,    sizeof(int), stream_));
        CUDA_MPC_CHECK(cudaStreamSynchronize(stream_));
        solved_ = false;
        plan_given_ = false;
    }

    // ---- Main Solve Entry Point ----
    // Returns optimal physical control vector of length NU_CTRL (unscaled).
    std::vector<float> solve(const std::vector<float>& x_curr, const std::vector<float>& u_prev) {
        std::vector<float> u_opt(NU_CTRL);
        solve_into(x_curr, u_prev, u_opt.data());
        return u_opt;
    }

    // The same, writing the NU_CTRL controls into u_out (resized once; no allocation per solve after
    // that). u_out may be u_prev itself: solver.solve(x, u, u).
    void solve(const std::vector<float>& x_curr, const std::vector<float>& u_prev, std::vector<float>& u_out) {
        solve_into(x_curr, u_prev, u_scratch_);
        u_out.assign(u_scratch_, u_scratch_ + NU_CTRL);
    }

private:
    void solve_into(const std::vector<float>& x_curr, const std::vector<float>& u_prev, float* u_opt) {
        if ((int)x_curr.size() < NX) {
            throw std::invalid_argument("[cuda_mpc] solve(): x_curr has " + std::to_string(x_curr.size()) +
                                        " entries, model needs NX = " + std::to_string(NX));
        }
        const auto t0 = std::chrono::high_resolution_clock::now();

        if constexpr (Traits::IS_LTI) {
            if (!lti_valid_ || lti_dt_ != opts_.dt) lti_precompute(opts_.dt);
        }

        for (int i = 0; i < NX; ++i) h_x0u0_[i] = x_curr[i] * E_vec_[i];
        for (int i = 0; i < NU; ++i) {
            float uv = (i < (int)u_prev.size()) ? u_prev[i] : 0.0f;
            h_x0u0_[NX + i] = uv * E_vec_[NX + i];
        }

        if constexpr (Constraint::COPIES > 0 && Constraint::DATA_SIZE > 0 && detail::has_static_data_of<Constraint>::value) {
            if (cons_dirty_) {
                update_static_cons_data();
                cons_dirty_ = false;
            }
        }

        const bool plan_given = plan_given_;
        plan_given_ = false;
        const bool hold_first = first_solve_ && opts_.initial_guess == InitialGuess::HoldState
                             && opts_.warm_start != WarmStart::Off;
        first_solve_ = false;

        const int n_stats = std::min(opts_.sqp_iterations, MAX_SQP_STATS);
        const size_t out_bytes = (size_t)(Traits::OUT_SQP_OFFSET + 4 * n_stats) * sizeof(float);

        if (!plan_given && !hold_first) {
            // Steady-state single-graph solve: H2D(x0, u0) -> parallel ping-pong prep_step -> SQP -> D2H(Output)
            if (!full_graphs_created_) capture_full_graphs();
            const int src_b = cur_bank_;
            CUDA_MPC_CHECK(cudaGraphLaunch(full_instance_[src_b], stream_));
            cur_bank_ = 1 - src_b;
            solved_ = true;
            CUDA_MPC_CHECK(cudaStreamSynchronize(stream_));
        } else {
            // One-time step: HoldState first solve or explicit set_initial_trajectory()
            if (hold_first) {
                for (int k = 0; k <= N_; ++k) {
                    for (int i = 0; i < NX; ++i) h_X_traj_[k * NX_BAR + i]      = h_x0u0_[i];
                    for (int i = 0; i < NU; ++i) h_X_traj_[k * NX_BAR + NX + i] = h_x0u0_[NX + i];
                }
                CUDA_MPC_CHECK(cudaMemcpyAsync(cur_traj(), h_X_traj_, (size_t)(N_ + 1) * NX_BAR * sizeof(float),
                                               cudaMemcpyHostToDevice, stream_));
                if (opts_.warm_start != WarmStart::Full) clear_admm_state();
            } else {
                // plan_given: keep X_traj unshifted (write node 0 = x0, u0) and shift/clear ADMM state
                const int src_b = cur_bank_;
                const int dst_b = 1 - src_b;
                CUDA_MPC_CHECK(cudaMemcpyAsync(d_x0u0_, h_x0u0_, (NX + NU) * sizeof(float), cudaMemcpyHostToDevice, stream_));
                const auto admm_mode = (opts_.warm_start == WarmStart::Full)
                    ? detail::AdmmPrepMode::Shift : detail::AdmmPrepMode::Zero;
                launch_prep_step(src_b, dst_b, detail::TrajPrepMode::Copy, admm_mode);
                cur_bank_ = dst_b;
            }
            if (!sqp_graphs_created_[cur_bank_]) capture_sqp_graph(cur_bank_);
            if (hold_first && !full_graphs_created_) capture_full_graphs();
            CUDA_MPC_CHECK(cudaGraphLaunch(sqp_instance_[cur_bank_], stream_));
            solved_ = true;
            CUDA_MPC_CHECK(cudaMemcpyAsync(h_Output_, d_Output_, out_bytes, cudaMemcpyDeviceToHost, stream_));
            CUDA_MPC_CHECK(cudaStreamSynchronize(stream_));
        }

        const double solve_ms = std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - t0
        ).count();

        // Populate diagnostics (only over actually executed SQP iterations)
        const float* fin     = h_Output_ + 2 * NU;
        const float* sqp_out = h_Output_ + Traits::OUT_SQP_OFFSET;
        const int sqp_used   = (opts_.sqp_iterations > 0)
            ? std::max(0, std::min((int)h_Output_[Traits::OUT_SQP_EXECUTED], opts_.sqp_iterations))
            : 0;
        const int n_exec = std::min(sqp_used, n_stats);
        int iters_total = 0;
        for (int sq = 0; sq < n_exec; ++sq) {
            iters_total += (int)sqp_out[sq * 4];
        }
        stats_.iters_total      = iters_total;
        stats_.residual         = (sqp_used > 0) ? fin[1] : 0.0f;
        stats_.iters_sqp0       = (n_exec > 0) ? (int)sqp_out[0] : 0;
        stats_.res_sqp0         = (n_exec > 0) ? sqp_out[1] : 0.0f;
        stats_.prim_sqp0        = (n_exec > 0) ? sqp_out[2] : 0.0f;
        stats_.dual_sqp0        = (n_exec > 0) ? sqp_out[3] : 0.0f;
        stats_.iters_sqp1       = (n_exec > 1) ? (int)sqp_out[4] : 0;
        stats_.res_sqp1         = (n_exec > 1) ? sqp_out[5] : 0.0f;
        stats_.prim_sqp1        = (n_exec > 1) ? sqp_out[6] : 0.0f;
        stats_.dual_sqp1        = (n_exec > 1) ? sqp_out[7] : 0.0f;
        stats_.solve_ms         = solve_ms;
        stats_.admm_blocks      = admm_blocks_;
        stats_.stages_per_block = admm_N_L_;
        stats_.used_smem_cache  = admm_uses_cache_;
        stats_.sqp_iters_used   = sqp_used;
        stats_.sqp_step         = (sqp_used > 0) ? h_Output_[Traits::OUT_SQP_STEP] : 0.0f;

        // The last executed SQP iteration's ADMM summary [iters, c, prim, dual]
        stats_.primal_residual = (sqp_used > 0) ? fin[2] : 0.0f;
        stats_.dual_residual   = (sqp_used > 0) ? fin[3] : 0.0f;

        bool finite = is_finite(fin[1]); // c sums the residuals of every stage: NaN anywhere shows here
        for (int i = 0; i < NU_CTRL; ++i) {
            u_opt[i] = h_Output_[i] * E_inv_vec_[NX + i];
            finite = finite && is_finite(u_opt[i]);
        }
        if (!finite) {
            // Hold the previous input and start the next solve cold, not from a poisoned warm start
            stats_.status = SolveStatus::NonFinite;
            for (int i = 0; i < NU_CTRL; ++i) u_opt[i] = (i < (int)u_prev.size()) ? u_prev[i] : 0.0f;
            cold_state();
        } else {
            const bool tol_set = opts_.exit_tol > 0.0f || opts_.rel_tol > 0.0f;
            const bool met = tol_set && ((int)fin[0] < opts_.admm_iterations || fin[1] <= opts_.exit_tol);
            stats_.status = met ? SolveStatus::Converged : SolveStatus::IterationLimit;
        }
    }

    // Exponent bits all set = Inf or NaN; independent of -ffast-math, unlike std::isfinite
    static bool is_finite(float v) {
        uint32_t b;
        std::memcpy(&b, &v, sizeof(b));
        return (b & 0x7f800000u) != 0x7f800000u;
    }

public:
    const SolveStats& last_stats() const { return stats_; }

    // Predicted horizon, (N+1) x NX_BAR, unscaled (row-major)
    const float* predicted_trajectory() {
        CUDA_MPC_CHECK(cudaMemcpyAsync(
            h_X_traj_, cur_traj(), (size_t)(N_ + 1) * NX_BAR * sizeof(float),
            cudaMemcpyDeviceToHost, stream_
        ));
        CUDA_MPC_CHECK(cudaStreamSynchronize(stream_));
        for (int k = 0; k <= N_; ++k) {
            for (int d = 0; d < NX_BAR; ++d) {
                h_X_traj_[k * NX_BAR + d] *= E_inv_vec_[d];
            }
        }
        return h_X_traj_;
    }

    // The same as a view: plan(k, i), plan.state(k), plan.input(k), rows(), cols(), to_vector()
    TrajectoryView trajectory() { return TrajectoryView{predicted_trajectory(), N_ + 1, NX_BAR, NX}; }

    int horizon() const { return N_; }

private:
    // Scale the stored physical reference by the current E and upload it
    void upload_reference() {
        const size_t total = (size_t)(N_ + 1) * NX_BAR;
        for (size_t idx = 0; idx < total; ++idx) ref_traj_[idx] = ref_unscaled_[idx] * E_vec_[idx % NX_BAR];
        CUDA_MPC_CHECK(cudaMemcpyAsync(d_Ref_, ref_traj_.data(), total * sizeof(float), cudaMemcpyHostToDevice, stream_));
    }

    static void configure_kernel_smem(void* kfn, int max_shared_mem) {
        cudaFuncAttributes attr;
        CUDA_MPC_CHECK(cudaFuncGetAttributes(&attr, kfn));
        int max_dyn_smem = max_shared_mem - (int)attr.sharedSizeBytes;
        CUDA_MPC_CHECK(cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn_smem));
    }

    // Kernel nodes of the captured graphs that take the model or constraint parameters by value
    enum class ParamKind { ModelParams, ConstraintParams };
    struct ParamNode {
        cudaGraphExec_t      exec;
        cudaGraphNode_t      node;
        cudaKernelNodeParams kp;   // as captured; kp.kernelParams points at args
        std::vector<void*>   args; // the captured argument values (owned by the graph); args[arg] is replaced
        int                  arg;
        ParamKind            kind;
    };

    template <typename... A>
    static constexpr int arity(void (*)(A...)) { return (int)sizeof...(A); }
    // Index of the (only) argument of type T
    template <typename T, typename... A>
    static constexpr int arg_of(void (*)(A...)) {
        constexpr bool m[] = {std::is_same<std::decay_t<A>, T>::value...};
        int found = -1, count = 0;
        for (int i = 0; i < (int)sizeof...(A); ++i) if (m[i]) { found = i; ++count; }
        return count == 1 ? found : -1;
    }

    // The node just captured on stream_ (the signature of cudaStreamGetCaptureInfo depends on the CUDA version)
    cudaGraphNode_t last_captured_node() {
        cudaStreamCaptureStatus st;
        const cudaGraphNode_t* deps = nullptr;
        size_t n_deps = 0;
#if CUDART_VERSION >= 13000
        CUDA_MPC_CHECK(cudaStreamGetCaptureInfo(stream_, &st, nullptr, nullptr, &deps, nullptr, &n_deps));
#elif CUDART_VERSION >= 12000
        CUDA_MPC_CHECK(cudaStreamGetCaptureInfo(stream_, &st, nullptr, nullptr, &deps, &n_deps));
#else
        CUDA_MPC_CHECK(cudaStreamGetCaptureInfo_v2(stream_, &st, nullptr, nullptr, &deps, &n_deps));
#endif
        if (st != cudaStreamCaptureStatusActive || n_deps != 1)
            throw std::runtime_error("[cuda_mpc] could not record a parameter node of the solver graph");
        return deps[0];
    }

    // Remember the node just captured on stream_ as taking parameters of kind at argument arg
    template <typename... A>
    void note_param_node(void (*kfn)(A...), ParamKind kind, int arg) {
        if (arg < 0) throw std::runtime_error("[cuda_mpc] could not record a parameter node of the solver graph");
        add_param_node(last_captured_node(), arity(kfn), arg, kind);
    }

    void add_param_node(cudaGraphNode_t node, int n_args, int arg, ParamKind kind) {
        ParamNode pn{nullptr, node, {}, {}, arg, kind};
        CUDA_MPC_CHECK(cudaGraphKernelNodeGetParams(node, &pn.kp));
        pn.args.assign(pn.kp.kernelParams, pn.kp.kernelParams + n_args);
        pn.kp.extra = nullptr;
        param_nodes_.push_back(std::move(pn));
    }

    // Point the parameter argument of the recorded nodes across all instantiated graphs at current host values
    void update_graph_params(ParamKind kind) {
        if (param_nodes_.empty()) return; // the next capture takes the new values
        void* value = (kind == ParamKind::ModelParams) ? (void*)&model_params_ : (void*)&constraint_params_;
        for (ParamNode& pn : param_nodes_) {
            if (pn.kind != kind || !pn.exec) continue;
            pn.args[pn.arg] = value; // the instance copies the values
            pn.kp.kernelParams = pn.args.data();
            CUDA_MPC_CHECK(cudaGraphExecKernelNodeSetParams(pn.exec, pn.node, &pn.kp));
        }
    }

    void destroy_graph() {
        param_nodes_.clear();
        for (int b = 0; b < 2; ++b) {
            if (full_instance_[b]) { cudaGraphExecDestroy(full_instance_[b]); full_instance_[b] = nullptr; }
            if (full_graph_[b])    { cudaGraphDestroy(full_graph_[b]);        full_graph_[b]    = nullptr; }
            if (sqp_instance_[b])  { cudaGraphExecDestroy(sqp_instance_[b]);  sqp_instance_[b]  = nullptr; }
            if (sqp_graph_[b])     { cudaGraphDestroy(sqp_graph_[b]);         sqp_graph_[b]     = nullptr; }
            sqp_graphs_created_[b] = false;
        }
        full_graphs_created_ = false;
    }

    // Launch one parallel ping-pong warm-start preparation pass (src_b -> dst_b) on stream_
    void launch_prep_step(int src_b, int dst_b, detail::TrajPrepMode traj_mode, detail::AdmmPrepMode admm_mode) {
        constexpr int COPIES = Constraint::COPIES;
        constexpr int PAIRS  = Constraint::PAIRS;
        const size_t n_total = (size_t)(N_ + 1) * NX_BAR
                             + (size_t)5 * N_ * NX_BAR
                             + (COPIES > 0 ? ((size_t)2 * COPIES * N_ * NX_BAR + (size_t)2 * N_ * PAIRS) : 0);
        const int blocks = (int)((n_total + 255) / 256);
        constexpr int NU_FIXED = (Traits::N_DUAL > 0 && !Traits::IS_LTI) ? NU_CTRL : NU;
        if (Traits::IS_LTI && Traits::N_DUAL > 0 && opts_.carry_passive_inputs) {
            prep_step_kernel<NX, NU_CTRL, NX_BAR, COPIES, PAIRS><<<blocks, 256, 0, stream_>>>(
                N_, traj_mode, admm_mode, d_x0u0_,
                d_X_traj_[src_b], d_X_traj_[dst_b],
                d_admm_bank_[src_b], d_admm_bank_[dst_b],
                d_W_[src_b], d_W_[dst_b],
                d_S_[src_b], d_S_[dst_b]
            );
        } else {
            prep_step_kernel<NX, NU_FIXED, NX_BAR, COPIES, PAIRS><<<blocks, 256, 0, stream_>>>(
                N_, traj_mode, admm_mode, d_x0u0_,
                d_X_traj_[src_b], d_X_traj_[dst_b],
                d_admm_bank_[src_b], d_admm_bank_[dst_b],
                d_W_[src_b], d_W_[dst_b],
                d_S_[src_b], d_S_[dst_b]
            );
        }
        CUDA_MPC_CHECK(cudaGetLastError());
    }

    // SM-aware load-balanced block configuration selection
    void select_admm_launch_config(void*& out_kfn, bool& out_cache, int& out_blocks, int& out_nl, size_t& out_smem) {
        int num_sms = 0;
        int max_shared_mem = 0;
        CUDA_MPC_CHECK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, device_));
        CUDA_MPC_CHECK(cudaDeviceGetAttribute(&max_shared_mem, cudaDevAttrMaxSharedMemoryPerBlockOptin, device_));

        const bool per_node = per_node_active();
        const bool masked   = stage_mask_set_; // implies per_node

        auto try_kernel = [&](void* kfn, int max_tpb, bool cache, int& best_nl, int& best_sps, int& best_blks) -> bool {
            configure_kernel_smem(kfn, max_shared_mem);
            cudaFuncAttributes attr;
            CUDA_MPC_CHECK(cudaFuncGetAttributes(&attr, kfn));
            const int max_dyn_smem = max_shared_mem - (int)attr.sharedSizeBytes;
            const int max_allowed  = max_tpb / NX_BAR;

            bool fits = false;
            best_sps  = N_ + 1;
            best_blks = N_ + 1;
            best_nl   = 1;

            for (int cand = std::min(N_, max_allowed); cand >= 1; --cand) {
                const int block_threads = cand * NX_BAR;
                if (block_threads > max_tpb || block_threads <= 0) continue;

                const size_t smem = admm_shared_mem_bytes<Model, Constraint>(cand, cache, per_node);
                if (smem > (size_t)max_dyn_smem) continue;

                int max_active_per_sm = 0;
                cudaError_t err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_active_per_sm, kfn, block_threads, smem);
                if (err != cudaSuccess) {
                    cudaGetLastError();
                    continue;
                }
                const int max_concurrent  = max_active_per_sm * num_sms;
                const int required_blocks = (N_ + cand - 1) / cand;
                if (required_blocks <= max_concurrent) {
                    const int bal_nl = (N_ + required_blocks - 1) / required_blocks;
                    const int bps    = (required_blocks + num_sms - 1) / num_sms;
                    const int sps    = bal_nl * bps;
                    if (!fits || sps < best_sps ||
                        (sps == best_sps && required_blocks < best_blks)) {
                        fits = true;
                        best_nl   = cand;
                        best_sps  = sps;
                        best_blks = required_blocks;
                    }
                }
            }
            return fits;
        };

        // Pick between MaxTpb=512 (up to 128 regs/thread, eliminating register spills) and
        // MaxTpb=1024 (64 regs/thread, required for blocks of 513..1024 threads). Prefer 512
        // whenever it achieves the same or fewer stages per SM (and no more blocks).
        auto pick_tier = [&](void* kfn_1024, void* kfn_512, bool cache, void*& chosen_kfn, int& chosen_nl) -> bool {
            int nl_1024 = 1, sps_1024 = N_ + 1, blks_1024 = N_ + 1;
            const bool fit_1024 = try_kernel(kfn_1024, 1024, cache, nl_1024, sps_1024, blks_1024);

            int nl_512 = 1, sps_512 = N_ + 1, blks_512 = N_ + 1;
            const bool fit_512 = (kfn_512 != nullptr) &&
                                 try_kernel(kfn_512, 512, cache, nl_512, sps_512, blks_512);

            if (fit_512 && (!fit_1024 || sps_512 < sps_1024 ||
                            (sps_512 == sps_1024 && blks_512 <= blks_1024))) {
                chosen_kfn = kfn_512;
                chosen_nl  = nl_512;
                return true;
            }
            if (fit_1024) {
                chosen_kfn = kfn_1024;
                chosen_nl  = nl_1024;
                return true;
            }
            return false;
        };

        // Per-node bounds / cost weights select the PerNode kernel; otherwise the uniform default
        void* const kfn_plain_1024 = masked   ? (void*)fused_admm_kernel<false, Model, Constraint, true, true, 1024>
                                   : per_node ? (void*)fused_admm_kernel<false, Model, Constraint, true, false, 1024>
                                              : (void*)fused_admm_kernel<false, Model, Constraint, false, false, 1024>;
        // With USE_SMEM_CACHE the plain kernel is only the fallback, so its 512 tier is not compiled
        void* kfn_plain_512 = nullptr;
        if constexpr (NX_BAR <= 512 && !Traits::USE_SMEM_CACHE) {
            kfn_plain_512 = masked   ? (void*)fused_admm_kernel<false, Model, Constraint, true, true, 512>
                          : per_node ? (void*)fused_admm_kernel<false, Model, Constraint, true, false, 512>
                                     : (void*)fused_admm_kernel<false, Model, Constraint, false, false, 512>;
        }

        int nl = 1;
        out_kfn   = kfn_plain_1024;
        out_cache = false;

        bool ok = false;
        if constexpr (Traits::USE_SMEM_CACHE) {
            void* const kfn_cache_1024 = masked   ? (void*)fused_admm_kernel<true, Model, Constraint, true, true, 1024>
                                       : per_node ? (void*)fused_admm_kernel<true, Model, Constraint, true, false, 1024>
                                                  : (void*)fused_admm_kernel<true, Model, Constraint, false, false, 1024>;
            void* kfn_cache_512 = nullptr;
            if constexpr (NX_BAR <= 512) {
                kfn_cache_512 = masked   ? (void*)fused_admm_kernel<true, Model, Constraint, true, true, 512>
                              : per_node ? (void*)fused_admm_kernel<true, Model, Constraint, true, false, 512>
                                         : (void*)fused_admm_kernel<true, Model, Constraint, false, false, 512>;
            }
            if (pick_tier(kfn_cache_1024, kfn_cache_512, true, out_kfn, nl)) {
                out_cache = true;
                ok = true;
            }
        }
        if (!ok) {
            if (!pick_tier(kfn_plain_1024, kfn_plain_512, false, out_kfn, nl)) {
                throw std::runtime_error("[cuda_mpc] horizon N = " + std::to_string(N_) + " with NX_BAR = " +
                                         std::to_string(NX_BAR) + " does not fit in one cooperative launch on this GPU "
                                         "(not enough co-resident blocks / shared memory); reduce N or NX_BAR");
            }
        }

        // Load-balance stages evenly across the required blocks: B = ceil(N / M_max), M = ceil(N / B)
        out_blocks = (N_ + nl - 1) / nl;
        out_nl     = (N_ + out_blocks - 1) / out_blocks;
        out_smem   = admm_shared_mem_bytes<Model, Constraint>(out_nl, out_cache, per_node);
    }

    // Capture a single graph into (out_graph, out_exec) and bind newly recorded ParamNodes to out_exec
    template <typename BodyFn>
    void capture_and_instantiate(cudaGraph_t& out_graph, cudaGraphExec_t& out_exec, BodyFn&& body) {
        const size_t pn_start = param_nodes_.size();
        CUDA_MPC_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
        try {
            body();
        } catch (...) {
            param_nodes_.resize(pn_start);
            cudaGraph_t broken = nullptr;
            cudaStreamEndCapture(stream_, &broken);
            if (broken) cudaGraphDestroy(broken);
            cudaGetLastError();
            throw;
        }

        CUDA_MPC_CHECK(cudaStreamEndCapture(stream_, &out_graph));
        const cudaError_t inst_err = cudaGraphInstantiate(&out_exec, out_graph, nullptr, nullptr, 0);
        if (inst_err != cudaSuccess) {
            param_nodes_.resize(pn_start);
            cudaGraphDestroy(out_graph);
            out_graph = nullptr;
            out_exec  = nullptr;
            CUDA_MPC_CHECK(inst_err);
        }
        for (size_t idx = pn_start; idx < param_nodes_.size(); ++idx) {
            param_nodes_[idx].exec = out_exec;
        }
    }

    struct AdmmLaunchConfig {
        void*  kfn               = nullptr;
        size_t smem              = 0;
        int    threads_per_block = 0;
    };

    AdmmLaunchConfig prepare_admm_launch() {
        AdmmLaunchConfig cfg;
        select_admm_launch_config(cfg.kfn, admm_uses_cache_, admm_blocks_, admm_N_L_, cfg.smem);
        cfg.threads_per_block = admm_N_L_ * NX_BAR;
        return cfg;
    }

    // Capture both ping-pong steady-state full-solve graphs together (so step 1 pays zero capture cost):
    // full_graph_[src_b]: H2D(x0u0) -> prep_step(src_b -> 1-src_b) -> SQP(1-src_b) -> D2H(Output)
    void capture_full_graphs() {
        const AdmmLaunchConfig cfg = prepare_admm_launch();
        const auto traj_mode = (opts_.warm_start == WarmStart::Off)
            ? ((opts_.initial_guess == InitialGuess::HoldState)
                ? detail::TrajPrepMode::HoldState : detail::TrajPrepMode::Zero)
            : detail::TrajPrepMode::Shift;
        const auto admm_mode = (opts_.warm_start == WarmStart::Full)
            ? detail::AdmmPrepMode::Shift : detail::AdmmPrepMode::Zero;
        const int n_stats = std::min(opts_.sqp_iterations, MAX_SQP_STATS);
        const size_t out_bytes = (size_t)(Traits::OUT_SQP_OFFSET + 4 * n_stats) * sizeof(float);

        try {
            for (int src_b = 0; src_b < 2; ++src_b) {
                const int dst_b = 1 - src_b;
                capture_and_instantiate(full_graph_[src_b], full_instance_[src_b], [&]() {
                    CUDA_MPC_CHECK(cudaMemcpyAsync(d_x0u0_, h_x0u0_, (NX + NU) * sizeof(float),
                                                   cudaMemcpyHostToDevice, stream_));
                    launch_prep_step(src_b, dst_b, traj_mode, admm_mode);
                    record_sqp_iterations(cfg.kfn, cfg.smem, cfg.threads_per_block, dst_b);
                    CUDA_MPC_CHECK(cudaMemcpyAsync(h_Output_, d_Output_, out_bytes,
                                                   cudaMemcpyDeviceToHost, stream_));
                });
            }
        } catch (...) {
            destroy_graph();
            throw;
        }
        full_graphs_created_ = true;
    }

    // Lazily capture an SQP-only graph for bank b (used only on HoldState step 0 or set_initial_trajectory)
    void capture_sqp_graph(int bank) {
        const AdmmLaunchConfig cfg = prepare_admm_launch();
        capture_and_instantiate(sqp_graph_[bank], sqp_instance_[bank], [&]() {
            record_sqp_iterations(cfg.kfn, cfg.smem, cfg.threads_per_block, bank);
        });
        sqp_graphs_created_[bank] = true;
    }

    // SM-balanced launch geometry for cons_data_kernel so all SMs work in parallel even at small N
    void cons_launch_dims(int& blocks, int& tpb) const {
        tpb    = std::min(32, std::max(1, (N_ + num_sms_ - 1) / num_sms_));
        blocks = (N_ + tpb - 1) / tpb;
    }

    // Precompute trajectory-independent constraint data (e.g. LinearInequality, AffineEquality, AffineSOC,
    // including static members inside a mixed CompositeConstraint) once when parameters, masks, scaling,
    // or rho change instead of every SQP iteration.
    void update_static_cons_data() {
        int blocks = 1, tpb = 32;
        cons_launch_dims(blocks, tpb);
        float* x_traj = cur_traj();
        if (stage_mask_set_) {
            cons_data_kernel<Model, Constraint, true, true, detail::LinearizeMode::StaticOnly><<<blocks, tpb, 0, stream_>>>(
                N_, x_traj, d_sv_, constraint_params_, d_cons_,
                stage_cp_active() ? d_stage_cp_ : nullptr, d_stage_mask_
            );
        } else if (per_node_active()) {
            cons_data_kernel<Model, Constraint, true, false, detail::LinearizeMode::StaticOnly><<<blocks, tpb, 0, stream_>>>(
                N_, x_traj, d_sv_, constraint_params_, d_cons_,
                stage_cp_active() ? d_stage_cp_ : nullptr, nullptr
            );
        } else {
            cons_data_kernel<Model, Constraint, false, false, detail::LinearizeMode::StaticOnly><<<blocks, tpb, 0, stream_>>>(
                N_, x_traj, d_sv_, constraint_params_, d_cons_, nullptr, nullptr
            );
        }
        CUDA_MPC_CHECK(cudaGetLastError());
    }

    // Records opts_.sqp_iterations SQP iterations into the stream currently being captured (on bank)
    void record_sqp_iterations(void* admm_kfn, size_t admm_smem, int threads_per_block, int bank) {
        if (stage_mask_set_)        record_sqp_iterations_impl<true, true>(admm_kfn, admm_smem, threads_per_block, bank);
        else if (per_node_active()) record_sqp_iterations_impl<true>(admm_kfn, admm_smem, threads_per_block, bank);
        else                        record_sqp_iterations_impl<false>(admm_kfn, admm_smem, threads_per_block, bank);
    }

    // PerNode selects the per-node variants of the per-SQP kernels (the ADMM kernel is chosen by the
    // caller); UseMask (with PerNode) their per-node constraint on/off mask
    template <bool PerNode, bool UseMask = false>
    void record_sqp_iterations_impl(void* admm_kfn, size_t admm_smem, int threads_per_block, int bank) {
        const size_t n_st = (size_t)N_ * NX_BAR;
        float* x_traj  = d_X_traj_[bank];
        float* d_V     = d_admm_bank_[bank] + 0 * n_st;
        float* d_Z     = d_admm_bank_[bank] + 1 * n_st;
        float* d_Theta = d_admm_bank_[bank] + 2 * n_st;
        float* d_Beta  = d_admm_bank_[bank] + 3 * n_st;
        float* d_Lam   = d_admm_bank_[bank] + 4 * n_st;
        float* d_W     = d_W_[bank];
        float* d_S     = d_S_[bank];

        const bool use_sqp_exit = (opts_.sqp_tol > 0.0f);
        for (int sq = 0; sq < opts_.sqp_iterations; ++sq) {
            const int* sqp_done_ro = (use_sqp_exit && sq > 0) ? d_sqp_done_ : nullptr;
            if constexpr (!Traits::IS_LTI) {
                if constexpr (Traits::USE_WARP_LIN) {
                    using Layout = WarpLinLayout<Model>;
                    linearization_kernel_warp<Model, PerNode><<<(N_ + Layout::WPB - 1) / Layout::WPB, 32 * Layout::WPB, Layout::SMEM, stream_>>>(
                        N_, opts_.dt, x_traj, d_sv_, model_params_,
                        d_A_, d_B_, d_Et_, d_Hi_, d_ATr_, d_JB_, sqp_done_ro
                    );
                    CUDA_MPC_CHECK(cudaGetLastError());
                    constexpr auto lin = &linearization_kernel_warp<Model, PerNode>;
                    note_param_node(lin, ParamKind::ModelParams, arg_of<ModelParams>(lin));
                } else {
                    constexpr int LIN_THREADS = 128;
                    linearization_kernel_thread<Model, PerNode><<<(N_ + LIN_THREADS - 1) / LIN_THREADS, LIN_THREADS, 0, stream_>>>(
                        N_, opts_.dt, x_traj, d_sv_, model_params_,
                        d_A_, d_B_, d_Et_, d_Hi_, d_ATr_, d_JB_, sqp_done_ro
                    );
                    CUDA_MPC_CHECK(cudaGetLastError());
                    constexpr auto lin = &linearization_kernel_thread<Model, PerNode>;
                    note_param_node(lin, ParamKind::ModelParams, arg_of<ModelParams>(lin));
                }
            }

            if constexpr (Constraint::COPIES > 0 && Constraint::DATA_SIZE > 0 && detail::traj_dependent_of<Constraint>::value) {
                using ConsLayout = ConsWarpLayout<Model, Constraint>;
                constexpr bool USE_WARP_CONS =
                    detail::use_warp_linearize_of<Constraint>::value &&
                    (ConsLayout::BYTES <= ConsLayout::DEFAULT_SMEM);
                if constexpr (USE_WARP_CONS) {
                    const int wpb      = std::min(ConsLayout::WPB, std::max(1, (N_ + num_sms_ - 1) / num_sms_));
                    const int c_blocks = (N_ + wpb - 1) / wpb;
                    const size_t c_smem = (size_t)wpb * ConsLayout::BYTES;
                    cons_data_kernel_warp<Model, Constraint, PerNode, UseMask, detail::LinearizeMode::DynamicOnly>
                        <<<c_blocks, 32 * wpb, c_smem, stream_>>>(
                            N_, x_traj, d_sv_, constraint_params_, d_cons_,
                            stage_cp_active() ? d_stage_cp_ : nullptr,
                            UseMask ? d_stage_mask_ : nullptr, sqp_done_ro
                        );
                    CUDA_MPC_CHECK(cudaGetLastError());
                    constexpr auto cdk = &cons_data_kernel_warp<Model, Constraint, PerNode, UseMask, detail::LinearizeMode::DynamicOnly>;
                    note_param_node(cdk, ParamKind::ConstraintParams, arg_of<ConstraintParams>(cdk));
                } else {
                    int c_blocks = 1, c_tpb = 32;
                    cons_launch_dims(c_blocks, c_tpb);
                    cons_data_kernel<Model, Constraint, PerNode, UseMask, detail::LinearizeMode::DynamicOnly><<<c_blocks, c_tpb, 0, stream_>>>(
                        N_, x_traj, d_sv_, constraint_params_, d_cons_, stage_cp_active() ? d_stage_cp_ : nullptr,
                        UseMask ? d_stage_mask_ : nullptr, sqp_done_ro
                    );
                    CUDA_MPC_CHECK(cudaGetLastError());
                    constexpr auto cdk = &cons_data_kernel<Model, Constraint, PerNode, UseMask, detail::LinearizeMode::DynamicOnly>;
                    note_param_node(cdk, ParamKind::ConstraintParams, arg_of<ConstraintParams>(cdk));
                }
            }

            int sqp_idx   = std::min(sq, MAX_SQP_STATS - 1);
            int admm_iter = opts_.admm_iterations;
            float exit_t  = opts_.exit_tol;
            float rel_t   = opts_.rel_tol;
            float sqp_t   = opts_.sqp_tol;
            int* sqp_done = use_sqp_exit ? d_sqp_done_ : nullptr;
            const ConstraintParams* stage_cp = stage_cp_active() ? d_stage_cp_ : nullptr;
            const unsigned* stage_mask = UseMask ? d_stage_mask_ : nullptr;

            void* kernelArgs[] = {
                (void*)&N_, (void*)&admm_iter,
                (void*)&d_sv_, (void*)&constraint_params_,
                (void*)&d_Ref_,
                (void*)&x_traj,
                (void*)&d_V, (void*)&d_Z, (void*)&d_Theta, (void*)&d_Beta, (void*)&d_Lam,
                (void*)&d_Output_,
                (void*)&d_A_, (void*)&d_B_, (void*)&d_Et_, (void*)&d_Hi_, (void*)&d_ATr_, (void*)&d_JB_,
                (void*)&d_exch_X_, (void*)&d_exch_ZVL_,
                (void*)&exit_t, (void*)&rel_t, (void*)&d_converged_, (void*)&d_block_residuals_,
                (void*)&sqp_idx,
                (void*)&d_W, (void*)&d_S, (void*)&d_cons_,
                (void*)&stage_cp,
                (void*)&stage_mask,
                (void*)&sqp_t,
                (void*)&sqp_done
            };

            CUDA_MPC_CHECK(cudaLaunchCooperativeKernel(
                admm_kfn, admm_blocks_, threads_per_block, kernelArgs, admm_smem, stream_
            ));
            // kernelArgs lists every argument of the ADMM kernel; constraint_params_ is the 4th
            add_param_node(last_captured_node(), (int)(sizeof(kernelArgs) / sizeof(kernelArgs[0])), 3,
                           ParamKind::ConstraintParams);
        }
    }

    // Host double-precision LTI matrix precomputation (for IS_LTI models such as Swarm)
    void lti_precompute(float dt) {
        std::vector<float> x0f(NX, 0.0f), u0f(NU, 0.0f), f0(NX, 0.0f);
        std::vector<float> Jxf((size_t)NX * NX, 0.0f), Juf((size_t)NX * NU, 0.0f);
        Model::dynamics(x0f.data(), u0f.data(), f0.data(), model_params_);
        Model::jacobian(x0f.data(), u0f.data(), Jxf.data(), Juf.data(), model_params_);

        // Affine drift f0 = f(0, 0) is appended as an extra input column so it receives the
        // same 4-term Taylor discretization as B (exact for constant drift up to O(dt^5))
        constexpr int NU_AUG = NU + 1;
        std::vector<double> Jxd((size_t)NX * NX), Jud((size_t)NX * NU_AUG), Ad, Bd;
        for (size_t i = 0; i < Jxd.size(); ++i) Jxd[i] = (double)Jxf[i];
        for (int r = 0; r < NX; ++r) {
            for (int c = 0; c < NU; ++c) Jud[r * NU_AUG + c] = (double)Juf[r * NU + c];
            Jud[r * NU_AUG + NU] = (double)f0[r];
        }
        host_discretize_taylor(Jxd, Jud, NX, NU_AUG, (double)dt, Ad, Bd);

        std::vector<double> Ab((size_t)NX_BAR * NX_BAR, 0.0), Bb((size_t)NX_BAR * NU, 0.0), Eb(NX_BAR, 0.0);
        for (int r = 0; r < NX; ++r) {
            for (int c = 0; c < NX; ++c) Ab[r * NX_BAR + c]      = Ad[r * NX + c];
            for (int c = 0; c < NU; ++c) {
                Ab[r * NX_BAR + NX + c] = Bd[r * NU_AUG + c];
                Bb[r * NU + c]          = Bd[r * NU_AUG + c];
            }
            Eb[r] = Bd[r * NU_AUG + NU];
        }
        for (int r = NX; r < NX_BAR; ++r) {
            Ab[r * NX_BAR + r]        = 1.0;
            Bb[r * NU + (r - NX)]     = 1.0;
        }
        for (int r = 0; r < NX_BAR; ++r) {
            for (int c = 0; c < NX_BAR; ++c) Ab[r * NX_BAR + c] *= (double)E_vec_[r] * (double)E_inv_vec_[c];
            for (int c = 0; c < NU; ++c)     Bb[r * NU + c]     *= (double)E_vec_[r] * (double)E_inv_vec_[NX + c];
            Eb[r] *= (double)E_vec_[r];
        }

        std::vector<double> H((size_t)NX_BAR * NX_BAR, 0.0), HT((size_t)NX_BAR * NX_BAR, 0.0);
        for (int r = 0; r < NX_BAR; ++r) {
            for (int c = 0; c < NX_BAR; ++c) {
                double dot = 0.0;
                for (int m = 0; m < NX_BAR; ++m) dot += Ab[m * NX_BAR + r] * (double)h_sv_.RhoVec[m] * Ab[m * NX_BAR + c];
                H[r * NX_BAR + c]  = dot + ((r == c) ? (double)h_sv_.QDiag[r] + (double)h_sv_.RhoVec[r] : 0.0);
                HT[r * NX_BAR + c] = (r == c) ? (double)h_sv_.QFinal[r] + (double)h_sv_.RhoVec[r] : 0.0;
            }
        }
        std::vector<double> Hi, HiT;
        host_cholesky_inverse(H,  Hi,  NX_BAR);
        host_cholesky_inverse(HT, HiT, NX_BAR);

        // Per-node cost weights: one factor per stage k, H_k = A^T R A (k < N-1) + diag(q_{k+1}) + R
        std::vector<float> fHiStages;
        if (!stage_q_unscaled_.empty()) {
            fHiStages.resize((size_t)N_ * Traits::SZ_HI);
            std::vector<double> Hk((size_t)NX_BAR * NX_BAR), Hik;
            for (int k = 0; k < N_; ++k) {
                for (int r = 0; r < NX_BAR; ++r) {
                    const double q = (double)stage_q_unscaled_[(size_t)(k + 1) * NX_BAR + r]
                                   * (double)E_inv_vec_[r] * (double)E_inv_vec_[r];
                    for (int c = 0; c < NX_BAR; ++c) {
                        // A^T R A part of the shared stage Hessian H (H minus its diagonal Q + R)
                        const double base = (k < N_ - 1)
                            ? (H[r * NX_BAR + c] - ((r == c) ? (double)h_sv_.QDiag[r] + (double)h_sv_.RhoVec[r] : 0.0))
                            : 0.0;
                        Hk[r * NX_BAR + c] = base + ((r == c) ? q + (double)h_sv_.RhoVec[r] : 0.0);
                    }
                }
                host_cholesky_inverse(Hk, Hik, NX_BAR);
                for (int m = 0; m < NX_BAR * NX_BAR; ++m) fHiStages[(size_t)k * Traits::SZ_HI + m] = (float)Hik[m];
            }
        }

        std::vector<double> Sm((size_t)NU * NU, 0.0), Si;
        for (int r = 0; r < NU; ++r) {
            for (int c = 0; c < NU; ++c) {
                double v = (r == c) ? (double)h_sv_.WduDiag[r] : 0.0;
                for (int m = 0; m < NX_BAR; ++m) v += Bb[m * NU + r] * (double)h_sv_.RhoVec[m] * Bb[m * NU + c];
                Sm[r * NU + c] = v;
            }
        }
        host_cholesky_inverse(Sm, Si, NU);

        std::vector<float> fA(Traits::SZ_A), fATr(Traits::SZ_ATR), fHi(2 * (size_t)Traits::SZ_HI);
        std::vector<float> fB(Traits::SZ_B), fE(Traits::SZ_E), fJB(Traits::SZ_JB);

        for (int r = 0; r < NX_BAR; ++r) {
            for (int c = 0; c < NX_BAR; ++c) {
                fA[r * NX_BAR + c]   = (float)Ab[r * NX_BAR + c];
                fATr[c * NX_BAR + r] = (float)(Ab[r * NX_BAR + c] * (double)h_sv_.RhoVec[r]);
                fHi[r * NX_BAR + c]                    = (float)Hi[r * NX_BAR + c];
                fHi[(size_t)Traits::SZ_HI + r * NX_BAR + c] = (float)HiT[r * NX_BAR + c];
            }
            fE[r] = (float)Eb[r];
        }

        for (int r = 0; r < NX_BAR; ++r) {
            for (int c = 0; c < NU; ++c) {
                if constexpr (Traits::BIG_LAYOUT) fB[c * NX_BAR + r] = (float)Bb[r * NU + c];
                else                              fB[r * NU + c]     = (float)Bb[r * NU + c];
            }
        }

        for (int r = 0; r < NU; ++r) {
            for (int c = 0; c < NX_BAR; ++c) {
                double s = 0.0;
                for (int m = 0; m < NU; ++m) s += Si[r * NU + m] * Bb[c * NU + m];
                float val = (float)(s * (double)h_sv_.RhoVec[c]);
                if constexpr (Traits::BIG_LAYOUT) fJB[c * NU + r]     = val;
                else                              fJB[r * NX_BAR + c] = val;
            }
        }

        CUDA_MPC_CHECK(cudaMemcpy(d_A_,   fA.data(),   fA.size()   * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_MPC_CHECK(cudaMemcpy(d_ATr_, fATr.data(), fATr.size() * sizeof(float), cudaMemcpyHostToDevice));
        if (!fHiStages.empty()) {
            CUDA_MPC_CHECK(cudaMemcpy(d_Hi_, fHiStages.data(), fHiStages.size() * sizeof(float), cudaMemcpyHostToDevice));
        } else {
            CUDA_MPC_CHECK(cudaMemcpy(d_Hi_, fHi.data(), fHi.size() * sizeof(float), cudaMemcpyHostToDevice));
        }
        CUDA_MPC_CHECK(cudaMemcpy(d_B_,   fB.data(),   fB.size()   * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_MPC_CHECK(cudaMemcpy(d_Et_,  fE.data(),   fE.size()   * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_MPC_CHECK(cudaMemcpy(d_JB_,  fJB.data(),  fJB.size()  * sizeof(float), cudaMemcpyHostToDevice));

        lti_dt_    = dt;
        lti_valid_ = true;
    }

    cudaStream_t stream_ = nullptr;
    int device_  = 0;
    int num_sms_ = 1;
    int N_ = 0;

    std::vector<ParamNode> param_nodes_; // nodes of sqp_graph_ that take model_params_ / constraint_params_
    ModelParams      model_params_{};
    ConstraintParams constraint_params_{};
    SolverOptions    opts_{};
    SolveStats       stats_{};

    SolverVectors<NX_BAR, NU>  h_sv_{};
    SolverVectors<NX_BAR, NU>* d_sv_ = nullptr;

    float *d_X_traj_[2]    = {nullptr, nullptr};
    float *d_admm_bank_[2] = {nullptr, nullptr}; // [V, Z, Theta, Beta, Lambda] contiguous per bank
    int    cur_bank_       = 0;
    float *d_Ref_          = nullptr;
    float *d_Output_       = nullptr, *d_x0u0_ = nullptr;
    float *d_A_ = nullptr, *d_B_ = nullptr, *d_Et_ = nullptr;
    float *d_Hi_ = nullptr, *d_ATr_ = nullptr, *d_JB_ = nullptr;
    unsigned *d_exch_X_ = nullptr, *d_exch_ZVL_ = nullptr;
    float *d_block_residuals_ = nullptr;
    int   *d_converged_ = nullptr;
    int   *d_sqp_done_  = nullptr;
    size_t exch_sz_ = 0, res_bytes_ = 0;

    float *d_W_[2] = {nullptr, nullptr}, *d_S_[2] = {nullptr, nullptr}, *d_cons_ = nullptr;

    float *h_Output_ = nullptr, *h_X_traj_ = nullptr, *h_x0u0_ = nullptr;

    std::vector<float> ref_traj_, ref_unscaled_;
    std::vector<float> E_vec_, E_inv_vec_;
    CostArgs cost_args_;
    bool     cost_from_options_ = false; // set_stage_vector_cost: re-applied when the options change
    bool     solved_            = false; // an ADMM state from an earlier solve exists
    bool     plan_given_        = false; // set_initial_trajectory since the last solve

    float *d_stage_xmin_ = nullptr, *d_stage_xmax_ = nullptr, *d_stage_q_ = nullptr;
    std::vector<float> stage_min_unscaled_, stage_max_unscaled_, stage_q_unscaled_;
    bool lti_hi_per_stage_ = false; // d_Hi_ holds N factors (allocated by set_stage_cost)

    ConstraintParams* d_stage_cp_ = nullptr;
    bool stage_cp_set_ = false;
    bool cons_dirty_   = true;
    bool stage_cp_active() const { return stage_cp_set_; }

    unsigned* d_stage_mask_ = nullptr;
    std::vector<unsigned> stage_mask_;
    bool stage_mask_set_ = false;

    // True when per-node bounds, cost weights, constraint parameters or an on/off mask are set (selects
    // the PerNode ADMM kernel; the mask also selects its UseMask variant)
    bool per_node_active() const {
        return !stage_min_unscaled_.empty() || !stage_q_unscaled_.empty() || stage_cp_set_ || stage_mask_set_;
    }

    // Scale the per-node cost weights like QDiag (q * E^-2) into the device buffer and point h_sv_
    // at it; with no per-node costs the pointer is null. Caller uploads h_sv_.
    void upload_stage_cost() {
        if (stage_q_unscaled_.empty()) {
            h_sv_.StageQ = nullptr;
            return;
        }
        const size_t total = stage_q_unscaled_.size();
        std::vector<float> q_s(total);
        for (size_t idx = 0; idx < total; ++idx) {
            const float ei = E_inv_vec_[idx % NX_BAR];
            q_s[idx] = stage_q_unscaled_[idx] * ei * ei;
        }
        CUDA_MPC_CHECK(cudaMemcpy(d_stage_q_, q_s.data(), total * sizeof(float), cudaMemcpyHostToDevice));
        h_sv_.StageQ = d_stage_q_;
        if constexpr (Traits::IS_LTI) lti_valid_ = false;
    }

    // Scale the per-node bounds with E (same rule as XMin/XMax) into the device buffers and point
    // h_sv_ at them; with no per-node bounds the pointers are null. Caller uploads h_sv_.
    void upload_stage_bounds() {
        if (stage_min_unscaled_.empty()) {
            h_sv_.StageXMin = nullptr;
            h_sv_.StageXMax = nullptr;
            return;
        }
        const size_t total = stage_min_unscaled_.size();
        std::vector<float> lo_s(total), hi_s(total);
        for (size_t idx = 0; idx < total; ++idx) {
            const float e  = E_vec_[idx % NX_BAR];
            const float lo = stage_min_unscaled_[idx];
            const float hi = stage_max_unscaled_[idx];
            lo_s[idx] = (lo <= -1e4f) ? lo : lo * e;
            hi_s[idx] = (hi >=  1e4f) ? hi : hi * e;
        }
        CUDA_MPC_CHECK(cudaMemcpy(d_stage_xmin_, lo_s.data(), total * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_MPC_CHECK(cudaMemcpy(d_stage_xmax_, hi_s.data(), total * sizeof(float), cudaMemcpyHostToDevice));
        h_sv_.StageXMin = d_stage_xmin_;
        h_sv_.StageXMax = d_stage_xmax_;
    }

    cudaGraph_t     full_graph_[2]    = {nullptr, nullptr};
    cudaGraphExec_t full_instance_[2] = {nullptr, nullptr};
    bool            full_graphs_created_ = false;
    cudaGraph_t     sqp_graph_[2]     = {nullptr, nullptr};
    cudaGraphExec_t sqp_instance_[2]  = {nullptr, nullptr};
    bool            sqp_graphs_created_[2] = {false, false};
    bool first_solve_   = true;
    bool lti_valid_     = false;
    float lti_dt_       = -1.0f;

    int  admm_blocks_     = 0;
    int  admm_N_L_        = 0;
    bool admm_uses_cache_ = false;

    float u_scratch_[NU_CTRL] = {};
};

// ============================================
//      SolverFrontend: COST, BOX BOUNDS AND REFERENCES BY STATE AND INPUT
// ============================================
// set_cost / set_reference and the per-node setters take state (NX) and input (NU)
// arrays separately and pack them into the stage vector z = (x, u) for the stage-vector calls
// (set_cost_and_bounds, set_constant_reference, ...), which keep working unchanged. Stage-vector
// arrays passed to the shared names (set_reference_trajectory, set_stage_cost)
// are recognized by their size and used as given. The cost goes to set_stage_vector_cost, so it
// uses SolverOptions' rho and scaling, whichever order set_options and set_cost come in. The box
// bounds are the box constraint's parameters (BoxParams: x_min, x_max, u_min, u_max), set with the
// other constraint parameters (set_constraint_params, per node set_stage_constraint_params).
namespace detail {
inline void check_nodes(size_t n, int N, const char* what) {
    if (n != (size_t)N + 1)
        throw std::invalid_argument(std::string("cuda_mpc::Solver::") + what + ": expected N+1 = " + std::to_string(N + 1) +
                                    " entries, got " + std::to_string(n));
}

// Box bounds of a constraint list's box (BoxConstraint / BoxSet, or the boxes of a composite,
// intersected) into lo / hi (W values, open where unset); false if the list has no box
template <typename C>
bool box_bounds(const typename C::Params& p, float* lo, float* hi, int W) {
    for (int i = 0; i < W; ++i) { lo[i] = -1e7f; hi[i] = 1e7f; }
    if constexpr (is_box_of<C>::value) return merge_box_of<C>(p, lo, hi, W);
    else if constexpr (composite_of<C>::value) return C::box_bounds(p, lo, hi, W);
    else { (void)p; return false; }
}

template <typename Derived, int NX, int NU>
class SolverFrontend {
public:
    void set_cost(const Cost& c) {
        check(c.Q, NX, "Cost::Q", "NX"); check(c.R, NU, "Cost::R", "NU");
        check(c.Q_terminal, NX, "Cost::Q_terminal", "NX"); check(c.Wdu, NU, "Cost::Wdu", "NU");
        cost_ = c; has_cost_ = true; manual_ = false;
        apply();
    }

    // Constant reference: x_ref (NX values) and u_ref (NU values, default 0). An x_ref of NX + NU
    // values (with no u_ref) is a whole stage vector, as for set_constant_reference.
    void set_reference(const std::vector<float>& x_ref, const std::vector<float>& u_ref = {}) {
        if (u_ref.empty() && x_ref.size() > (size_t)NX) { self().set_constant_reference(x_ref); return; }
        check(x_ref, NX, "set_reference: x_ref", "NX"); check(u_ref, NU, "set_reference: u_ref", "NU");
        self().set_constant_reference(stage(x_ref, u_ref, 0.0f, 0.0f));
    }

    // Per-node reference: x_ref of (N+1) * NX values and u_ref of (N+1) * NU (default 0), row k =
    // horizon node k (whose input is u_{k-1}). (N+1) * (NX + NU) values with no u_ref: stage vectors.
    void set_reference_trajectory(const std::vector<float>& x_ref, const std::vector<float>& u_ref = {}) {
        if (!state_rows(x_ref, u_ref)) { self().front_ref_traj(x_ref); return; }
        self().front_ref_traj(rows(x_ref, u_ref, 0.0f, 0.0f, "set_reference_trajectory"));
    }

    // Per-node weights: Q of (N+1) * NX values and R of (N+1) * NU (default: set_cost's R at every
    // node); row 0 is ignored, row N is terminal. Stage-vector rows of (N+1) * (NX + NU) with no R.
    void set_stage_cost(const std::vector<float>& Q, const std::vector<float>& R = {}) {
        if (!state_rows(Q, R)) { self().front_stage_cost(Q); return; }
        std::vector<float> Rn = R;
        if (Rn.empty()) {
            const size_t n = (size_t)self().horizon() + 1;
            Rn.assign(n * NU, 0.0f);
            if (has_cost_) for (size_t k = 0; k < n; ++k)
                for (int i = 0; i < NU && i < (int)cost_.R.size(); ++i) Rn[k * NU + i] = cost_.R[i];
        }
        self().front_stage_cost(rows(Q, Rn, 0.0f, 0.0f, "set_stage_cost"));
    }

protected:
    static constexpr int W = NX + NU;

    // Called by the solver's set_cost_and_bounds: set_cost's R no longer applies
    void front_manual() { has_cost_ = false; manual_ = true; }

    // Bounds of the constraint list's box (set_constraint_params), applied with the cost when they
    // change; a list without a box leaves every bound open
    template <typename C>
    void front_box(const typename C::Params& p) {
        std::array<float, W> lo, hi; // no allocation: called with every live parameter update
        if (!box_bounds<C>(p, lo.data(), hi.data(), W)) return;
        if (lo == box_lo_ && hi == box_hi_) return;
        box_lo_ = lo; box_hi_ = hi;
        if (!manual_) apply(); // set_cost_and_bounds' own bounds stay until the next set_cost
    }

    // Per-node box bounds (set_stage_constraint_params): per-node stage bounds where a node's box
    // differs from the constant one, none (the default kernels) where every node has the same box
    template <typename C>
    void front_stage_box(const std::vector<typename C::Params>& per_node) {
        const size_t n = per_node.size();
        std::vector<float> lo(n * W), hi(n * W);
        bool varies = false;
        for (size_t k = 0; k < n; ++k) {
            if (!box_bounds<C>(per_node[k], &lo[k * W], &hi[k * W], W)) return;
            for (int i = 0; i < W; ++i) varies |= lo[k * W + i] != box_lo_[i] || hi[k * W + i] != box_hi_[i];
        }
        if (varies) { self().front_stage_bounds(lo, hi); stage_box_ = true; }
        else front_clear_stage_box();
    }
    void front_clear_stage_box() {
        if (stage_box_) { self().front_clear_stage_bounds(); stage_box_ = false; }
    }

    // A mask of your constraint list -> the kernels' (a box merged into OBCA / swarm has no bit there)
    template <typename C>
    std::vector<unsigned> front_mask(const std::vector<unsigned>& per_node) {
        constexpr unsigned merged = merged_box_bits_of<C>();
        check_nodes(per_node.size(), self().horizon(), "set_stage_constraint_mask");
        std::vector<unsigned> dev(per_node.size());
        for (size_t k = 0; k < per_node.size(); ++k) {
            if (merged != 0u && (~per_node[k] & merged))
                throw std::invalid_argument("cuda_mpc::Solver::set_stage_constraint_mask: the box is merged into the OBCA / swarm "
                                            "constraint's own box and cannot be switched off per node (node " + std::to_string(k) +
                                            "); give it open bounds at that node instead");
            dev[k] = device_form<C>::mask(per_node[k]);
        }
        front_mask_ = per_node;
        return dev;
    }
    void front_clear_mask() { front_mask_.clear(); }
    std::vector<unsigned> front_mask_;

private:
    Derived& self() { return static_cast<Derived&>(*this); }

    static void check(const std::vector<float>& v, int n, const char* what, const char* dim) {
        if (!v.empty() && (int)v.size() != n)
            throw std::invalid_argument(std::string("[cuda_mpc] ") + what + " has " + std::to_string(v.size()) +
                                        " values, expected " + dim + " = " + std::to_string(n));
    }

    static std::vector<float> stage(const std::vector<float>& x, const std::vector<float>& u, float fx, float fu) {
        std::vector<float> z(W);
        for (int i = 0; i < NX; ++i) z[i] = i < (int)x.size() ? x[i] : fx;
        for (int i = 0; i < NU; ++i) z[NX + i] = i < (int)u.size() ? u[i] : fu;
        return z;
    }

    // True for the state/input form: x of (N+1) * NX values (an input array, if any, of (N+1) * NU)
    bool state_rows(const std::vector<float>& x, const std::vector<float>& u) {
        const size_t n = (size_t)self().horizon() + 1;
        return x.size() == n * NX || !u.empty();
    }

    std::vector<float> rows(const std::vector<float>& x, const std::vector<float>& u, float fx, float fu, const char* who) {
        const size_t n = (size_t)self().horizon() + 1;
        if (x.size() != n * NX || (!u.empty() && u.size() != n * NU))
            throw std::invalid_argument(std::string("[cuda_mpc] ") + who + ": expected (N+1) * NX = " + std::to_string(n * NX) +
                                        " state values and (N+1) * NU = " + std::to_string(n * NU) + " input values, got " +
                                        std::to_string(x.size()) + " and " + std::to_string(u.size()));
        std::vector<float> z(n * W);
        for (size_t k = 0; k < n; ++k) {
            for (int i = 0; i < NX; ++i) z[k * W + i] = x[k * NX + i];
            for (int i = 0; i < NU; ++i) z[k * W + NX + i] = u.empty() ? fu : u[k * NU + i];
        }
        (void)fx;
        return z;
    }

    void apply() {
        auto put = [](std::vector<float>& z, int off, const std::vector<float>& v) {
            for (size_t i = 0; i < v.size(); ++i) z[off + i] = v[i];
        };
        std::vector<float> Q(W, 0.0f), QT(W, 0.0f), lo(W, -1e7f), hi(W, 1e7f), wdu(NU, 0.0f);
        put(Q, 0, cost_.Q);  put(Q, NX, cost_.R);
        put(QT, 0, cost_.Q_terminal.empty() ? cost_.Q : cost_.Q_terminal); put(QT, NX, cost_.R);
        lo.assign(box_lo_.begin(), box_lo_.end()); hi.assign(box_hi_.begin(), box_hi_.end());
        put(wdu, 0, cost_.Wdu);
        self().set_stage_vector_cost(Q, QT, lo, hi, wdu);
    }

    Cost cost_{};
    std::array<float, W> box_lo_ = filled(-1e7f), box_hi_ = filled(1e7f);
    static std::array<float, W> filled(float v) { std::array<float, W> a; a.fill(v); return a; }
    bool has_cost_ = false, manual_ = false, stage_box_ = false;
};
} // namespace detail

// ============================================
//      MPCSolver: AUTOMATIC SLACK / DUAL PLACEMENT
// ============================================
// MPCSolver<Model, Constraint> runs MPCSolverCore<Model, detail::device_t<Constraint>> (Constraint with
// its box bounds kept on the host, and a box merged into OBCA / swarm dropped) unless some constraint asks for
// slacks/duals to be placed for it (Constraint::AUX > 0, e.g. AffineSecondOrderConeSet<Model, M>, or
// OBCAConstraint / MultiAgentCollisionConstraint on a model without passive inputs). Then the solver
// runs on WithPassiveInputs<Model, AUX> with the constraints rebound onto it, and every array you pass
// or get keeps the model's own size: the appended entries get zero cost, Wdu 0, the bounds their
// constraint declares (e.g. duals >= 0), rho = rho_u[0] unless set_slack_rho() says otherwise, and,
// for LTI models, node 0 keeps them from the previous plan. Constraint parameters are the ones you
// fill for your model (Constraint::Params). predicted_trajectory_full() also returns the hidden entries.
template <typename Model, typename Constraint = BoxConstraint<Model>,
          bool LIFT = (detail::aux_of<Constraint>::value > 0)>
class MPCSolver : public MPCSolverCore<Model, detail::device_t<Constraint>>,
                  public detail::SolverFrontend<MPCSolver<Model, Constraint, LIFT>,
                                                ModelTraits<Model>::NX, ModelTraits<Model>::NU> {
    using Core  = MPCSolverCore<Model, detail::device_t<Constraint>>;
    using Dev   = detail::device_form<Constraint>;
    using Front = detail::SolverFrontend<MPCSolver, ModelTraits<Model>::NX, ModelTraits<Model>::NU>;
    friend Front;

public:
    using Core::Core;
    static constexpr int NUM_HIDDEN = 0; // slack/dual inputs appended by the solver
    using ConstraintParams = typename Constraint::Params; // yours (the kernels get them less the box bounds)

    using Front::set_reference_trajectory;
    using Front::set_stage_cost;

    // Constraint parameters; a box's are its bounds (BoxParams), applied with the cost
    void set_constraint_params(const ConstraintParams& p) {
        Core::set_constraint_params(Dev::params(p));
        this->template front_box<Constraint>(p);
    }
    void set_stage_constraint_params(const std::vector<ConstraintParams>& per_node) {
        detail::check_nodes(per_node.size(), this->horizon(), "set_stage_constraint_params");
        if constexpr (!std::is_same<typename Core::ConstraintParams, EmptyParams>::value) { // a box alone: bounds only
            std::vector<typename Core::ConstraintParams> dev(per_node.size());
            for (size_t k = 0; k < per_node.size(); ++k) dev[k] = Dev::params(per_node[k]);
            Core::set_stage_constraint_params(dev);
        }
        this->template front_stage_box<Constraint>(per_node);
    }
    void clear_stage_constraint_params() {
        Core::clear_stage_constraint_params();
        this->front_clear_stage_box();
    }

    // Per-node on/off mask: bit c is entry c of your constraint list
    static constexpr int num_constraints() { return constraint_count<Constraint>(); }
    void set_stage_constraint_mask(const std::vector<unsigned>& per_node) {
        Core::set_stage_constraint_mask(this->template front_mask<Constraint>(per_node));
    }
    void clear_stage_constraint_mask() { Core::clear_stage_constraint_mask(); this->front_clear_mask(); }
    const std::vector<unsigned>& stage_constraint_mask() const { return this->front_mask_; }

    // Same as predicted_trajectory() / trajectory() (no hidden entries here), for code written for either solver
    const float* predicted_trajectory_full() { return Core::predicted_trajectory(); }
    TrajectoryView trajectory_full() { return Core::trajectory(); }

    // Low-level stage-vector cost and bounds (arrays of NX + NU values, rho given here); its bounds
    // replace the box's until the next set_cost
    void set_cost_and_bounds(
        const std::vector<float>& Q, const std::vector<float>& Q_terminal,
        const std::vector<float>& x_min, const std::vector<float>& x_max,
        const std::vector<float>& rho_x, const std::vector<float>& rho_u,
        const std::vector<float>& Wdu = {}, float nominal_dt = 0.05f,
        const std::vector<float>& x_nom = {}, const std::vector<float>& u_nom = {},
        const std::vector<float>& custom_E = {}) {
        this->front_manual();
        Core::set_cost_and_bounds(Q, Q_terminal, x_min, x_max, rho_x, rho_u, Wdu, nominal_dt, x_nom, u_nom, custom_E);
    }

private:
    // Bounds come from the box's parameters (set_constraint_params / set_stage_constraint_params)
    using Core::set_stage_bounds;
    using Core::clear_stage_bounds;

    void front_ref_traj(const std::vector<float>& r) { Core::set_reference_trajectory(r); }
    void front_stage_bounds(const std::vector<float>& lo, const std::vector<float>& hi) { Core::set_stage_bounds(lo, hi); }
    void front_clear_stage_bounds() { Core::clear_stage_bounds(); }
    void front_stage_cost(const std::vector<float>& q) { Core::set_stage_cost(q); }
};

template <typename Model, typename Constraint>
class MPCSolver<Model, Constraint, true>
    : public detail::SolverFrontend<MPCSolver<Model, Constraint, true>,
                                    ModelTraits<Model>::NX, ModelTraits<Model>::NU> {
    using Front = detail::SolverFrontend<MPCSolver, ModelTraits<Model>::NX, ModelTraits<Model>::NU>;
    friend Front;

public:
    using Traits           = ModelTraits<Model>;
    using ModelParams      = typename Traits::Params;
    using ConstraintParams = typename Constraint::Params;

    static constexpr int NX      = Traits::NX;
    static constexpr int NU      = Traits::NU;
    static constexpr int NU_CTRL = Traits::NU_CTRL;
    static constexpr int NX_BAR  = Traits::NX_BAR;

    static constexpr int NUM_HIDDEN = detail::aux_of<Constraint>::value;
    using LiftedModel      = WithPassiveInputs<Model, NUM_HIDDEN>;
    using LiftedConstraint = typename detail::rebind_of<detail::device_t<Constraint>, LiftedModel, NX_BAR, NX_BAR>::type;
    using Core             = MPCSolverCore<LiftedModel, LiftedConstraint>;
    static constexpr int FULL_NX_BAR = Core::NX_BAR;
    static constexpr int FULL_NU     = Core::NU;

    // Your parameters and the rebound constraint's have the same layout (rows stay NX_BAR wide)
    static_assert(sizeof(typename detail::device_t<Constraint>::Params) == sizeof(typename LiftedConstraint::Params) &&
                  std::is_trivially_copyable<typename detail::device_t<Constraint>::Params>::value,
                  "[cuda_mpc] automatic slack/dual placement requires constraint parameters that do not depend on "
                  "the stage width (rebind width W) and are trivially copyable");

    explicit MPCSolver(int horizon_N) : core_(horizon_N) {
        for (int k = 0; k < NUM_HIDDEN; ++k) detail::aux_bounds_of<Constraint>(k, &aux_lo_[k], &aux_hi_[k]);
        core_.set_options(lift_options(opts_));
    }

    // ---- Configuration API (same as MPCSolverCore, with the model's own sizes) ----
    void set_model_params(const ModelParams& p) { core_.set_model_params(p); }

    void set_constraint_params(const ConstraintParams& p) {
        core_.set_constraint_params(lift_params(p));
        this->template front_box<Constraint>(p);
    }

    // Options with the model's sizes; see lift_options for the hidden entries
    void set_options(const SolverOptions& opts) {
        detail::check_option_sizes(opts, NX, NU);
        opts_ = opts;
        core_.set_options(lift_options(opts_));
    }

    // Stage-vector cost and bounds (NX_BAR values, or already FULL_NX_BAR) with the options' rho and scaling
    void set_stage_vector_cost(const std::vector<float>& Q, const std::vector<float>& Q_terminal,
                               const std::vector<float>& x_min, const std::vector<float>& x_max,
                               const std::vector<float>& Wdu = {}) {
        auto pick = [&](const std::vector<float>& v, int width, int full, float fill, const float* aux) {
            return ((int)v.size() >= full) ? v : widen(v, width, full, fill, aux);
        };
        cost_set_ = false;
        core_.set_stage_vector_cost(pick(Q, NX_BAR, FULL_NX_BAR, 0.0f, nullptr),
                                    Q_terminal.empty() ? Q_terminal : pick(Q_terminal, NX_BAR, FULL_NX_BAR, 0.0f, nullptr),
                                    pick(x_min, NX_BAR, FULL_NX_BAR, -1e7f, aux_lo_),
                                    pick(x_max, NX_BAR, FULL_NX_BAR,  1e7f, aux_hi_),
                                    pick(Wdu, NU, FULL_NU, 0.0f, nullptr));
    }

    void set_cost_and_bounds(
        const std::vector<float>& Q,
        const std::vector<float>& Q_terminal,
        const std::vector<float>& x_min,
        const std::vector<float>& x_max,
        const std::vector<float>& rho_x,
        const std::vector<float>& rho_u,
        const std::vector<float>& Wdu = {},
        float nominal_dt = 0.05f,
        const std::vector<float>& x_nom = {},
        const std::vector<float>& u_nom = {},
        const std::vector<float>& custom_E = {}
    ) {
        this->front_manual();
        cost_ = {Q, Q_terminal, x_min, x_max, rho_x, rho_u, Wdu, nominal_dt, x_nom, u_nom, custom_E};
        cost_set_ = true;
        apply_cost();
    }

    // rho of the hidden slack/dual entries (default: the first input's rho)
    void set_slack_rho(float rho) {
        slack_rho_ = rho;
        core_.set_options(lift_options(opts_)); // re-applies a cost of set_stage_vector_cost
        if (cost_set_) apply_cost();
    }

    void clear_stage_cost() { core_.clear_stage_cost(); }

    void set_stage_constraint_params(const std::vector<ConstraintParams>& per_node) {
        std::vector<typename LiftedConstraint::Params> lifted(per_node.size());
        for (size_t k = 0; k < per_node.size(); ++k) lifted[k] = lift_params(per_node[k]);
        core_.set_stage_constraint_params(lifted);
        this->template front_stage_box<Constraint>(per_node);
    }
    void clear_stage_constraint_params() {
        core_.clear_stage_constraint_params();
        this->front_clear_stage_box();
    }

    static constexpr int num_constraints() { return constraint_count<Constraint>(); }
    void set_stage_constraint_mask(const std::vector<unsigned>& per_node) {
        core_.set_stage_constraint_mask(this->template front_mask<Constraint>(per_node));
    }
    void clear_stage_constraint_mask() { core_.clear_stage_constraint_mask(); this->front_clear_mask(); }
    const std::vector<unsigned>& stage_constraint_mask() const { return this->front_mask_; }

    void set_constant_reference(const std::vector<float>& x_ref) { core_.set_constant_reference(x_ref); }
    // The plan the next solve starts from, as given: row k at node k (node 0 gets x_curr and u_prev)
    void set_initial_trajectory(const std::vector<float>& traj) {
        core_.set_initial_trajectory(widen_rows(traj, 0.0f, false, "set_initial_trajectory", false));
    }

    void reset() { core_.reset(); }

    // Returns the NU_CTRL controls; u_prev has the model's NU entries
    std::vector<float> solve(const std::vector<float>& x_curr, const std::vector<float>& u_prev) {
        return core_.solve(x_curr, u_prev);
    }
    void solve(const std::vector<float>& x_curr, const std::vector<float>& u_prev, std::vector<float>& u_out) {
        core_.solve(x_curr, u_prev, u_out);
    }

    const SolveStats& last_stats() const { return core_.last_stats(); }

    // Predicted horizon, (N+1) x NX_BAR, unscaled (the hidden entries left out)
    const float* predicted_trajectory() {
        const float* full = core_.predicted_trajectory();
        const int N = core_.horizon();
        traj_.resize((size_t)(N + 1) * NX_BAR);
        for (int k = 0; k <= N; ++k)
            for (int d = 0; d < NX_BAR; ++d) traj_[(size_t)k * NX_BAR + d] = full[(size_t)k * FULL_NX_BAR + d];
        return traj_.data();
    }
    // The same with the hidden slack/dual entries, (N+1) x FULL_NX_BAR
    const float* predicted_trajectory_full() { return core_.predicted_trajectory(); }
    // Views of the two: plan(k, i), plan.state(k), plan.input(k), rows(), cols(), to_vector()
    TrajectoryView trajectory() { return TrajectoryView{predicted_trajectory(), core_.horizon() + 1, NX_BAR, NX}; }
    TrajectoryView trajectory_full() { return core_.trajectory(); }

    int horizon() const { return core_.horizon(); }

    Core&       core()       { return core_; }
    const Core& core() const { return core_; }

private:
    // Stage-vector forms used by SolverFrontend (rows of NX_BAR, or already FULL_NX_BAR wide)
    void front_ref_traj(const std::vector<float>& ref) {
        core_.set_reference_trajectory(widen_rows(ref, 0.0f, false, "set_reference_trajectory", false));
    }
    void front_stage_bounds(const std::vector<float>& x_min, const std::vector<float>& x_max) {
        core_.set_stage_bounds(widen_rows(x_min, -1e7f, true, "set_stage_bounds"),
                               widen_rows(x_max,  1e7f, false, "set_stage_bounds"));
    }
    void front_clear_stage_bounds() { core_.clear_stage_bounds(); }
    void front_stage_cost(const std::vector<float>& Q) { core_.set_stage_cost(widen_rows(Q, 0.0f, false, "set_stage_cost", false)); }

    struct CostArgs {
        std::vector<float> Q, QT, x_min, x_max, rho_x, rho_u, Wdu;
        float nominal_dt = 0.05f;
        std::vector<float> x_nom, u_nom, custom_E;
    };

    static typename LiftedConstraint::Params lift_params(const ConstraintParams& p) {
        typename LiftedConstraint::Params out;
        const auto& dev = detail::device_form<Constraint>::params(p);
        std::memcpy(static_cast<void*>(&out), static_cast<const void*>(&dev), sizeof(out));
        return out;
    }

    // The options for the core: LTI models carry the hidden entries of node 0 over from the previous
    // plan; the hidden entries get rho = slack_rho (default: the first input's rho), scaling 1 and
    // preconditioning point 0
    SolverOptions lift_options(SolverOptions o) const {
        if (Traits::IS_LTI) o.carry_passive_inputs = true;
        if (!o.rho_u.empty() || slack_rho_ > 0.0f) {
            const float base = o.rho_u.empty() ? o.rho : o.rho_u[0];
            std::vector<float> ru = o.rho_u.empty() ? std::vector<float>(NU, o.rho) : o.rho_u;
            ru.resize(FULL_NU, slack_rho_ > 0.0f ? slack_rho_ : base);
            o.rho_u = ru;
        }
        if (!o.scaling.empty()) o.scaling.resize(FULL_NX_BAR, 1.0f);
        if (!o.precond_u.empty()) o.precond_u.resize(FULL_NU, 0.0f);
        return o;
    }

    // Model-sized vector (first NX_BAR entries) followed by the hidden entries
    std::vector<float> widen(const std::vector<float>& v, int width, int full, float fill, const float* aux) const {
        std::vector<float> out(full, fill);
        for (int i = 0; i < width && i < (int)v.size(); ++i) out[i] = v[i];
        if (aux) for (int k = 0; k < NUM_HIDDEN; ++k) out[width + k] = aux[k];
        return out;
    }

    // (N+1) rows of NX_BAR, or already FULL_NX_BAR wide, to (N+1) rows of FULL_NX_BAR
    std::vector<float> widen_rows(const std::vector<float>& v, float fill, bool lower, const char* who, bool bounds = true) const {
        const size_t rows = (size_t)core_.horizon() + 1;
        if (v.size() == rows * FULL_NX_BAR) return v;
        if (v.size() != rows * NX_BAR) {
            throw std::invalid_argument(std::string("cuda_mpc::Solver::") + who + ": expected (N+1) * NX_BAR = "
                                        + std::to_string(rows * NX_BAR) + " entries, got " + std::to_string(v.size()));
        }
        std::vector<float> out(rows * FULL_NX_BAR, fill);
        for (size_t k = 0; k < rows; ++k) {
            for (int d = 0; d < NX_BAR; ++d) out[k * FULL_NX_BAR + d] = v[k * NX_BAR + d];
            if (bounds) for (int a = 0; a < NUM_HIDDEN; ++a) out[k * FULL_NX_BAR + NX_BAR + a] = lower ? aux_lo_[a] : aux_hi_[a];
        }
        return out;
    }

    void apply_cost() {
        const CostArgs& c = cost_;
        // Already full-size arrays are used as given
        auto pick = [&](const std::vector<float>& v, int width, int full, float fill, const float* aux) {
            return ((int)v.size() >= full) ? v : widen(v, width, full, fill, aux);
        };
        std::vector<float> rho_u = c.rho_u;
        if ((int)rho_u.size() < FULL_NU) {
            const float base = rho_u.empty() ? 1.0f : rho_u[0];
            rho_u = widen(c.rho_u, NU, FULL_NU, base, nullptr);
            for (int i = (int)c.rho_u.size(); i < NU; ++i) rho_u[i] = base;
            for (int k = 0; k < NUM_HIDDEN; ++k) rho_u[NU + k] = (slack_rho_ > 0.0f) ? slack_rho_ : base;
        }
        const std::vector<float> custom_E = c.custom_E.empty() ? c.custom_E : pick(c.custom_E, NX_BAR, FULL_NX_BAR, 1.0f, nullptr);
        core_.set_cost_and_bounds(
            pick(c.Q,  NX_BAR, FULL_NX_BAR, 0.0f, nullptr),
            c.QT.empty() ? c.QT : pick(c.QT, NX_BAR, FULL_NX_BAR, 0.0f, nullptr),
            pick(c.x_min, NX_BAR, FULL_NX_BAR, -1e7f, aux_lo_),
            pick(c.x_max, NX_BAR, FULL_NX_BAR,  1e7f, aux_hi_),
            c.rho_x, rho_u,
            pick(c.Wdu, NU, FULL_NU, 0.0f, nullptr),
            c.nominal_dt, c.x_nom, c.u_nom, custom_E);
    }

    Core     core_;
    SolverOptions opts_{};
    CostArgs cost_;
    bool     cost_set_  = false; // a set_cost_and_bounds cost (re-applied by set_slack_rho)
    float    slack_rho_ = 0.0f;
    float    aux_lo_[NUM_HIDDEN] = {};
    float    aux_hi_[NUM_HIDDEN] = {};
    std::vector<float> traj_;
};

} // namespace cuda_mpc
