// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/Robora-Lab/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
// B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
// arXiv:2608.03051, 2026.
//
// Tests of the extra optimization variables:
//   - global variables (N_GLOBAL > 0): one value for the whole horizon
//   - auxiliary variables (N_AUX > 0): one value per time step
//   - both together with NonlinearCost, ScalarNonlinearCost, LinearInequality, OBCA auto-lifting (LIFT = true),
//     and Multi-Branch MPC (K > 1).

#include <cmath>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <cuda_mpc/cuda_mpc.cuh>

using namespace cuda_mpc;

static int g_failures = 0;

#define CHECK(cond, msg, ...)                                                    \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__,  \
                         ##__VA_ARGS__);                                         \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

// ============================================================
// Model 1: Free-final-time double integrator (NX=2, NU_CTRL=1, N_GLOBAL=1)
//   Normalized time tau in [0, 1], dt = 1 / N.
//   dx/dtau = T * [v, u], where T = u[1] = glob[0] is shared across all stages.
// ============================================================
struct MinTimeCartModel {
    static constexpr int NX       = 2;
    static constexpr int NU_CTRL  = 1;
    static constexpr int N_GLOBAL = 1;
    static constexpr int NU       = 2;
    static constexpr bool EXACT_RK4_JACOBIAN  = true;
    static constexpr bool USE_PRECONDITIONING = false;

    struct Params { int _unused = 0; };

    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params&) {
        const float T = u[1];
        dx[0] = T * x[1];
        dx[1] = T * u[0];
    }

    __host__ __device__ static void jacobian(const float* x, const float* u, float* Jx, float* Ju, const Params&) {
        const float T = u[1];
        Jx[0] = 0.0f; Jx[1] = T;
        Jx[2] = 0.0f; Jx[3] = 0.0f;
        Ju[0] = 0.0f; Ju[1] = x[1];
        Ju[2] = T;    Ju[3] = u[0];
    }
};

// Exact linear time cost per stage: L_k(w) = (weight / N) * T  =>  sum_k L_k = weight * T
struct LinearTimeCost {
    struct Params {
        float w_per_stage = 0.0f;
        float reg_val     = 0.0f;
    };
    __host__ __device__ static float reg(const Params& p) { return p.reg_val; }
    __host__ __device__ static float eval(const float* w, const Params& p) {
        return p.w_per_stage * w[ModelTraits<MinTimeCartModel>::GLOBAL_OFFSET];
    }
    __host__ __device__ static void gradient(const float* /*w*/, const Params& p, float* g) {
        g[ModelTraits<MinTimeCartModel>::GLOBAL_OFFSET] = p.w_per_stage;
    }
};

// Test 1: Free-final-time minimum-time double integrator (multi-block AND single-block!)
// Analytical solution for x0 = [0, 0] -> x_N = [1, 0], |u| <= 1: bang-bang T* = 2.000 s.
static void test_free_final_time(int N) {
    using CostPol = ScalarNonlinearCost<MinTimeCartModel, LinearTimeCost>;
    using Cons    = CompositeConstraint<MinTimeCartModel,
                                        BoxSet<MinTimeCartModel>,
                                        AffineEqualitySet<MinTimeCartModel, 2>>;

    MPCSolver<MinTimeCartModel, Cons, false, CostPol> solver(N);

    const float scale_N = 20.0f / (float)N; // keep dt-consistent regularization & global consensus stiffness across N
    SolverOptions opts;
    opts.dt              = 1.0f / (float)N;
    opts.sqp_iterations  = 18;
    opts.admm_iterations = (N > 50) ? 1000 : 400;
    opts.rho             = 25.0f * std::sqrt(scale_N);
    opts.rho_global      = {40.0f * scale_N};
    opts.exit_tol        = 1e-6f;
    opts.rel_tol         = 1e-6f;
    opts.warm_start      = WarmStart::Full;
    solver.set_options(opts);

    Cost cost;
    cost.Q          = {0.0f, 0.0f};
    cost.Q_terminal = {0.0f, 0.0f};
    cost.R          = {0.02f / (float)N};
    cost.Q_global   = {0.0f};
    solver.set_cost(cost);
    solver.set_reference({1.0f, 0.0f});

    typename Cons::Params cp{};
    cp.template get<0>().set_u_min({-1.0f});
    cp.template get<0>().set_u_max({ 1.0f});
    cp.template get<0>().set_global_min({0.4f});
    cp.template get<0>().set_global_max({10.0f});

    // Terminal equality constraint: x_N = [1.0, 0.0] at node N only
    auto& eq = cp.template get<1>();
    eq.C[0 * 4 + 0] = 1.0f; eq.d[0] = 1.0f;
    eq.C[1 * 4 + 1] = 1.0f; eq.d[1] = 0.0f;
    solver.set_constraint_params(cp);

    std::vector<unsigned> mask((size_t)(N + 1), 1u); // bit 0 (Box) on everywhere, bit 1 (terminal eq) at node N only
    mask[N] = 3u;
    solver.set_stage_constraint_mask(mask);

    LinearTimeCost::Params cost_p;
    cost_p.w_per_stage = 1.0f / (float)N;
    cost_p.reg_val     = 0.05f / (float)N;
    solver.set_cost_params(cost_p);

    // Warm-start with a rough smooth trajectory at T = 3.0 s
    std::vector<float> init((size_t)(N + 1) * 4, 0.0f);
    for (int k = 0; k <= N; ++k) {
        float s = (float)k / (float)N;
        init[k * 4 + 0] = s;
        init[k * 4 + 1] = 1.0f / 3.0f;
        init[k * 4 + 2] = 0.0f;
        init[k * 4 + 3] = 3.0f;
    }
    solver.set_initial_trajectory(init);

    auto u = solver.solve({0.0f, 0.0f}, {0.0f});
    const auto st = solver.last_stats();
    const auto g  = solver.predicted_global();
    const auto tr = solver.trajectory();

    if (N >= 100) {
        CHECK(st.admm_blocks > 1, "N=%d expected multi-block ADMM (got %d blocks)", N, st.admm_blocks);
    }

    float max_consensus_err = 0.0f;
    const float T1 = tr(1, 3);
    for (int k = 1; k <= N; ++k) {
        max_consensus_err = std::max(max_consensus_err, std::fabs(tr(k, 3) - T1));
    }
    const float pN = tr(N, 0);
    const float vN = tr(N, 1);

    std::printf("  [Test 1 N=%3d blocks=%2d] T=%.4f (exact=2.000), max|T_k-T_1|=%.2e, x_N=[%.4f, %.4f], u0=%.3f, %.3f ms\n",
                N, st.admm_blocks, g[0], max_consensus_err, pN, vN, u[0], st.solve_ms);

    CHECK(st.status != SolveStatus::NonFinite, "N=%d solve returned NonFinite", N);
    CHECK(std::fabs(g[0] - T1) < 1e-5f, "predicted_global mismatch: %.6f vs %.6f", g[0], T1);
    CHECK(std::fabs(tr.global()[0] - T1) < 1e-5f, "TrajectoryView::global() mismatch");
    CHECK(max_consensus_err < 1e-3f, "N=%d global consensus violation too large: %.3e", N, max_consensus_err);
    CHECK(std::fabs(g[0] - 2.0f) < 0.08f, "N=%d optimal T=%.4f far from analytical T*=2.0", N, g[0]);
    CHECK(std::fabs(pN - 1.0f) < 2e-2f && std::fabs(vN) < 2e-2f,
          "N=%d terminal state [%.4f, %.4f] missed [1, 0]", N, pN, vN);
}

// Test 1b: Specifically exercise gridDim.x == 1 (pure on-chip SMEM global consensus path)
// across N = 16 coupled stages by launching K = num_sms branches (1 block per branch).
static void test_free_final_time_single_block() {
    int dev = 0, num_sms = 1;
    CUDA_MPC_CHECK(cudaGetDevice(&dev));
    CUDA_MPC_CHECK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev));
    const int K = std::max(num_sms, 2);
    const int N = 16;

    using CostPol = ScalarNonlinearCost<MinTimeCartModel, LinearTimeCost>;
    using Cons    = CompositeConstraint<MinTimeCartModel,
                                        BoxSet<MinTimeCartModel>,
                                        AffineEqualitySet<MinTimeCartModel, 2>>;

    MultiBranchMPCSolver<MinTimeCartModel, Cons, CostPol> solver(N, K);
    SolverOptions opts;
    opts.dt              = 1.0f / (float)N;
    opts.sqp_iterations  = 18;
    opts.admm_iterations = 400;
    opts.rho             = 25.0f;
    opts.rho_global      = {40.0f};
    opts.exit_tol        = 1e-6f;
    opts.rel_tol         = 1e-6f;
    solver.set_options(opts);

    Cost cost;
    cost.Q = {0.0f, 0.0f}; cost.Q_terminal = {0.0f, 0.0f}; cost.R = {0.02f / (float)N};
    solver.set_cost(cost);
    solver.set_reference({1.0f, 0.0f});

    typename Cons::Params cp{};
    cp.template get<0>().set_u_min({-1.0f});
    cp.template get<0>().set_u_max({ 1.0f});
    cp.template get<0>().set_global_min({0.4f});
    cp.template get<0>().set_global_max({10.0f});
    auto& eq = cp.template get<1>();
    eq.C[0 * 4 + 0] = 1.0f; eq.d[0] = 1.0f;
    eq.C[1 * 4 + 1] = 1.0f; eq.d[1] = 0.0f;
    solver.set_constraint_params(cp);
    std::vector<unsigned> mask((size_t)(N + 1), 1u);
    mask[N] = 3u;
    solver.set_stage_constraint_mask(mask);

    LinearTimeCost::Params cost_p;
    cost_p.w_per_stage = 1.0f / (float)N;
    cost_p.reg_val     = 0.05f / (float)N;
    solver.set_cost_params(cost_p);

    std::vector<float> init((size_t)(N + 1) * 4, 0.0f);
    for (int k = 0; k <= N; ++k) {
        float s = (float)k / (float)N;
        init[k * 4 + 0] = s;
        init[k * 4 + 1] = 1.0f / 3.0f;
        init[k * 4 + 3] = 3.0f;
    }
    solver.set_initial_trajectory(init);

    solver.solve({0.0f, 0.0f}, {0.0f});
    const auto st = solver.last_stats();
    const auto g  = solver.predicted_global();
    const auto tr = solver.trajectory();
    float max_cons = 0.0f;
    for (int k = 1; k <= N; ++k) max_cons = std::max(max_cons, std::fabs(tr(k, 3) - tr(1, 3)));

    std::printf("  [Test 1b SingleBlock N=%d K=%d blocks=%d] T=%.4f (exact=2.000), max|T_k-T_1|=%.2e, %.3f ms\n",
                N, K, st.admm_blocks, g[0], max_cons, st.solve_ms);

    CHECK(st.admm_blocks == 1, "Expected single-block ADMM (got %d blocks)", st.admm_blocks);
    CHECK(st.status != SolveStatus::NonFinite, "Single-block solve returned NonFinite");
    CHECK(max_cons < 1e-3f, "Single-block global consensus err %.3e", max_cons);
    CHECK(std::fabs(g[0] - 2.0f) < 0.08f, "Single-block optimal T=%.4f far from 2.0", g[0]);
}

// ============================================================
// Model 2: Coupled (x, u, glob, aux) with BLOCK_DIAGONAL_DUALS + NonlinearCost
//   NX=2, NU_CTRL=1, N_GLOBAL=1, N_AUX=1 => NU=3, NX_BAR=5, BLOCK_DIAGONAL_DUALS=true
//   Dynamics: dx[0] = x[1] + 0.5 * glob[0], dx[1] = u[0]   (aux[0] never enters dynamics)
// ============================================================
struct CoupledExtraModel {
    static constexpr int NX       = 2;
    static constexpr int NU_CTRL  = 1;
    static constexpr int N_GLOBAL = 1;
    static constexpr int N_AUX    = 1;
    static constexpr int NU       = 3;
    static constexpr bool EXACT_RK4_JACOBIAN  = true;
    static constexpr bool USE_PRECONDITIONING = false;

    struct Params { int _unused = 0; };

    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params&) {
        dx[0] = x[1] + 0.5f * u[1]; // u[1] is glob[0]
        dx[1] = u[0];
    }

    __host__ __device__ static void jacobian(const float*, const float*, float* Jx, float* Ju, const Params&) {
        // BLOCK_DIAGONAL_DUALS = true => NU_JAC = NU_DYN = 2
        Jx[0] = 0.0f; Jx[1] = 1.0f;
        Jx[2] = 0.0f; Jx[3] = 0.0f;
        Ju[0] = 0.0f; Ju[1] = 0.5f;
        Ju[2] = 1.0f; Ju[3] = 0.0f;
    }
};

// Nonlinear least-squares cost coupling (x[0], glob[0], aux[0]):
//   r[0] = aux[0] - (x[0] + 0.5 * glob[0])
//   r[1] = glob[0] - target_p
// At the optimum (with Q_aux = 0), aux_k MUST equal x_k[0] + 0.5 * glob_k at every stage k!
struct AuxCouplingResidual {
    static constexpr int ROWS = 2;
    struct Params {
        float w_aux   = 4.0f;
        float w_glob  = 2.0f;
        float p_tgt   = 0.8f;
    };
    __host__ __device__ static float weight(int r, const Params& p) { return r == 0 ? p.w_aux : p.w_glob; }
    __host__ __device__ static void residual(const float* w, const Params& p, float* r) {
        using Tr = ModelTraits<CoupledExtraModel>;
        r[0] = w[Tr::AUX_OFFSET] - (w[0] + 0.5f * w[Tr::GLOBAL_OFFSET]);
        r[1] = w[Tr::GLOBAL_OFFSET] - p.p_tgt;
    }
};

// Test 2: Exact KKT & scaling invariance with BOTH N_GLOBAL + N_AUX + NonlinearCost under BLOCK_DIAGONAL_DUALS
static void test_kkt_and_scaling_invariance() {
    static_assert(ModelTraits<CoupledExtraModel>::BLOCK_DIAGONAL_DUALS, "Expected BLOCK_DIAGONAL_DUALS=true");
    static_assert(ModelTraits<CoupledExtraModel>::NU_DYN == 2, "Expected NU_DYN=2");
    static_assert(ModelTraits<CoupledExtraModel>::GLOBAL_OFFSET == 3, "Expected GLOBAL_OFFSET=3");
    static_assert(ModelTraits<CoupledExtraModel>::AUX_OFFSET == 4, "Expected AUX_OFFSET=4");

    using CostPol = NonlinearLeastSquaresCost<CoupledExtraModel, AuxCouplingResidual>;
    static_assert(HessianLayout<CoupledExtraModel, CostPol::WIDTH>::NB_H == 5,
                  "Expected NB_H to expand to Cost::WIDTH = 5 for N_AUX nonlinear cost coupling");

    constexpr int N = 25;
    auto run_with_scaling = [&](const std::vector<float>& scaling, std::vector<float>& traj_out, float& g_out) {
        MPCSolver<CoupledExtraModel, BoxConstraint<CoupledExtraModel>, false, CostPol> solver(N);
        SolverOptions opts;
        opts.dt              = 0.05f;
        opts.sqp_iterations  = 6;
        opts.admm_iterations = 2000;
        opts.rho             = 15.0f;
        opts.rho_global      = {25.0f};
        opts.rho_aux         = {10.0f};
        opts.exit_tol        = 1e-10f;
        opts.rel_tol         = 1e-10f;
        opts.scaling         = scaling;
        solver.set_options(opts);

        Cost cost;
        cost.Q          = {2.0f, 0.5f};
        cost.Q_terminal = {5.0f, 1.0f};
        cost.R          = {0.2f};
        cost.Q_global   = {1.0f};
        cost.Q_aux      = {0.0f};
        solver.set_cost(cost);
        solver.set_reference({1.0f, 0.0f}, {0.0f}, {0.4f}, {0.0f});

        typename BoxConstraint<CoupledExtraModel>::Params bp;
        bp.set_u_min({-3.0f});
        bp.set_u_max({ 3.0f});
        bp.set_global_min({-2.0f});
        bp.set_global_max({ 2.0f});
        bp.set_aux_min({-5.0f});
        bp.set_aux_max({ 5.0f});
        solver.set_constraint_params(bp);

        AuxCouplingResidual::Params cp;
        cp.w_aux  = 6.0f;
        cp.w_glob = 3.0f / (float)N;
        cp.p_tgt  = 0.8f;
        solver.set_cost_params(cp);

        solver.solve({0.0f, 0.0f}, {0.0f});
        const auto st = solver.last_stats();
        CHECK(st.status != SolveStatus::NonFinite, "CoupledExtraModel returned NonFinite");
        g_out = solver.predicted_global()[0];
        traj_out = solver.trajectory().to_vector();
    };

    std::vector<float> tr_id, tr_aniso;
    float g_id = 0.0f, g_aniso = 0.0f;
    run_with_scaling({1.0f, 1.0f, 1.0f, 1.0f, 1.0f}, tr_id, g_id);
    run_with_scaling({1.5f, 0.7f, 2.0f, 0.5f, 1.3f}, tr_aniso, g_aniso);

    float max_aux_kkt = 0.0f, max_cons_err = 0.0f, max_scale_diff = 0.0f;
    for (int k = 1; k <= N; ++k) {
        const float x0   = tr_aniso[k * 5 + 0];
        const float glob = tr_aniso[k * 5 + 3];
        const float aux  = tr_aniso[k * 5 + 4];
        max_aux_kkt  = std::max(max_aux_kkt, std::fabs(aux - (x0 + 0.5f * glob)));
        max_cons_err = std::max(max_cons_err, std::fabs(glob - g_aniso));
        for (int d = 0; d < 5; ++d) {
            max_scale_diff = std::max(max_scale_diff, std::fabs(tr_aniso[k * 5 + d] - tr_id[k * 5 + d]));
        }
    }

    std::printf("  [Test 2 KKT+Scaling] g_id=%.5f g_aniso=%.5f, max|aux-(x0+0.5g)|=%.2e, max_cons=%.2e, max_E_diff=%.2e\n",
                g_id, g_aniso, max_aux_kkt, max_cons_err, max_scale_diff);

    CHECK(max_aux_kkt < 2e-3f, "Aux KKT coupling error too large: %.3e", max_aux_kkt);
    CHECK(max_cons_err < 1e-3f, "Global consensus error too large: %.3e", max_cons_err);
    CHECK(max_scale_diff < 5e-3f, "Solution changed under anisotropic scaling E: max diff %.3e", max_scale_diff);
}

// ============================================================
// Model 3: Per-stage N_AUX soft-constraint slacks (LTI and Nonlinear)
// ============================================================
template <bool Lti>
struct SoftSlackCartModel {
    static constexpr int NX      = 2;
    static constexpr int NU_CTRL = 1;
    static constexpr int N_AUX   = 1;
    static constexpr int NU      = 2;
    static constexpr bool IS_LTI = Lti;
    static constexpr bool USE_PRECONDITIONING = false;

    struct Params { int _unused = 0; };

    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params&) {
        dx[0] = x[1];
        dx[1] = u[0];
    }

    __host__ __device__ static void jacobian(const float*, const float*, float* Jx, float* Ju, const Params&) {
        constexpr int NU_J = ModelTraits<SoftSlackCartModel>::NU_JAC;
        Jx[0] = 0.0f; Jx[1] = 1.0f;
        Jx[2] = 0.0f; Jx[3] = 0.0f;
        for (int i = 0; i < NX * NU_J; ++i) Ju[i] = 0.0f;
        Ju[1 * NU_J + 0] = 1.0f;
    }
};

template <bool Lti>
static void test_soft_slacks(const char* label) {
    using M    = SoftSlackCartModel<Lti>;
    using Cons = CompositeConstraint<M, BoxSet<M>, LinearInequalitySet<M, 1>>;

    constexpr int N = 30;
    MPCSolver<M, Cons> solver(N);
    SolverOptions opts;
    opts.dt              = 0.05f;
    opts.sqp_iterations  = 3;
    opts.admm_iterations = 500;
    opts.rho             = 20.0f;
    opts.rho_aux         = {40.0f};
    opts.exit_tol        = 1e-6f;
    opts.rel_tol         = 1e-6f;
    solver.set_options(opts);

    Cost cost;
    cost.Q          = {2.0f, 0.5f};
    cost.Q_terminal = {5.0f, 1.0f};
    cost.R          = {0.1f};
    cost.Q_aux      = {200.0f};
    solver.set_cost(cost);
    solver.set_reference({0.0f, 0.0f});

    // Soft constraint: x[0] - s <= 0.3, s >= 0. Initial state x0 = [0.6, 0.0] violates x[0] <= 0.3!
    typename Cons::Params cp{};
    cp.template get<0>().set_u_min({-2.0f});
    cp.template get<0>().set_u_max({ 2.0f});
    cp.template get<0>().set_aux_min({0.0f});
    cp.template get<0>().set_aux_max({10.0f});
    auto& li = cp.template get<1>();
    li.A[0] = 1.0f;  // x[0]
    li.A[3] = -1.0f; // -aux[0]
    li.b[0] = 0.3f;
    solver.set_constraint_params(cp);

    solver.solve({0.6f, 0.0f}, {0.0f});
    const auto st = solver.last_stats();
    const auto tr = solver.trajectory();

    float max_soft_viol = 0.0f, min_s = 1e9f;
    for (int k = 1; k <= N; ++k) {
        const float p = tr(k, 0);
        const float s = tr.aux(k)[0];
        max_soft_viol = std::max(max_soft_viol, p - s - 0.3f);
        min_s = std::min(min_s, s);
    }
    const float s1 = tr.aux(1)[0];
    const float sN = tr.aux(N)[0];

    std::printf("  [Test 3 %s SoftSlack] s1=%.4f (expect >0.2), sN=%.4f (expect ~0), max(x0-s-0.3)=%.2e, min_s=%.2e\n",
                label, s1, sN, max_soft_viol, min_s);

    CHECK(st.status != SolveStatus::NonFinite, "%s soft slack returned NonFinite", label);
    CHECK(s1 > 0.15f, "%s expected positive initial slack s1=%.4f", label, s1);
    CHECK(sN < 0.02f, "%s expected terminal slack ~0, got sN=%.4f", label, sN);
    CHECK(max_soft_viol < 5e-3f, "%s soft inequality violated: %.3e", label, max_soft_viol);
    CHECK(min_s > -2e-3f, "%s slack went negative: %.3e", label, min_s);
}

// ============================================================
// Model 4: Bicycle + N_GLOBAL=1 (time-scale) + N_AUX=1 (soft speed slack)
//          + Auto-lifted OBCA (LIFT=true, 8 hidden duals) + Multi-Branch (K=3)
// ============================================================
struct BicycleExtraModel {
    static constexpr int NX       = 4;
    static constexpr int NU_CTRL  = 2;
    static constexpr int N_GLOBAL = 1;
    static constexpr int N_AUX    = 1;
    static constexpr int NU       = 4;
    static constexpr bool USE_PRECONDITIONING = false;

    struct Params { float L = 2.5f; };

    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params& p) {
        const float ts = u[2]; // glob[0] time-scale multiplier
        dx[0] = ts * x[3] * cosf(x[2]);
        dx[1] = ts * x[3] * sinf(x[2]);
        dx[2] = ts * (x[3] * tanf(u[1])) / p.L;
        dx[3] = ts * u[0];
    }

    __host__ __device__ static void jacobian(const float* x, const float* u, float* Jx, float* Ju, const Params& p) {
        finite_diff_jacobian<BicycleExtraModel>(x, u, Jx, Ju, p);
    }
};

static void test_obca_lifted_and_multibranch() {
    using Cons = CompositeConstraint<BicycleExtraModel,
                                     BoxSet<BicycleExtraModel>,
                                     OBCAConstraint<BicycleExtraModel, 1, 0, 1, 2>,
                                     LinearInequalitySet<BicycleExtraModel, 1>>;

    constexpr int N = 25;
    constexpr int K = 3;
    MultiBranchMPCSolver<BicycleExtraModel, Cons> solver(N, K);
    static_assert(MultiBranchMPCSolver<BicycleExtraModel, Cons>::NUM_HIDDEN == 8,
                  "Expected 8 auto-lifted OBCA hidden duals");

    SolverOptions opts;
    opts.dt              = 0.1f;
    opts.sqp_iterations  = 4;
    opts.admm_iterations = 250;
    opts.rho             = 15.0f;
    opts.rho_global      = {30.0f};
    opts.rho_aux         = {20.0f};
    opts.exit_tol        = 1e-4f;
    opts.rel_tol         = 1e-4f;
    solver.set_options(opts);

    Cost cost;
    cost.Q          = {1.0f, 1.0f, 0.2f, 0.2f};
    cost.Q_terminal = {5.0f, 5.0f, 1.0f, 0.5f};
    cost.R          = {0.2f, 0.5f};
    cost.Q_global   = {10.0f};
    cost.Q_aux      = {100.0f};
    solver.set_cost(cost);
    solver.set_reference({8.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f}, {1.0f}, {0.0f});

    typename Cons::Params cp{};
    auto& box = cp.template get<0>();
    box.set_x_min({-2.0f, -6.0f, -3.14f, -1.0f});
    box.set_x_max({12.0f,  6.0f,  3.14f,  5.0f});
    box.set_u_min({-2.0f, -0.5f});
    box.set_u_max({ 2.0f,  0.5f});
    box.set_global_min({0.5f});
    box.set_global_max({2.0f});
    box.set_aux_min({0.0f});
    box.set_aux_max({5.0f});

    auto& obca = cp.template get<1>();
    obca.obs_min[0] = 3.5f; obca.obs_min[1] = -0.8f;
    obca.obs_max[0] = 5.0f; obca.obs_max[1] =  0.8f;
    obca.ego_g[0] = 1.5f; obca.ego_g[1] = 0.5f; obca.ego_g[2] = 0.6f; obca.ego_g[3] = 0.6f;
    obca.d_min = 0.2f;

    // Soft speed limit: x[3] - aux[0] <= 2.5
    auto& li = cp.template get<2>();
    li.A[3] = 1.0f;
    li.A[ModelTraits<BicycleExtraModel>::AUX_OFFSET] = -1.0f;
    li.b[0] = 2.5f;
    solver.set_constraint_params(cp);

    // Seed 3 branches: pass left (y=+2), pass right (y=-2), and a slower time-scale variant
    std::vector<BranchConfig> cfgs(K);
    cfgs[0] = {BranchSeed::ShiftBest, 1.0f};
    cfgs[1] = {BranchSeed::ShiftOwn,  1.0f};
    cfgs[2] = {BranchSeed::ShiftOwn,  1.5f};
    solver.set_branch_configs(cfgs);

    auto make_seed = [&](float y_mid, float ts) {
        std::vector<float> s((size_t)(N + 1) * 8, 0.0f);
        for (int k = 0; k <= N; ++k) {
            float a = (float)k / (float)N;
            s[k * 8 + 0] = 8.0f * a;
            s[k * 8 + 1] = y_mid * sinf(3.14159265f * a);
            s[k * 8 + 3] = 2.0f;
            s[k * 8 + 6] = ts; // glob[0]
        }
        return s;
    };
    solver.set_branch_seed_trajectory(0, make_seed( 2.2f, 1.0f));
    solver.set_branch_seed_trajectory(1, make_seed(-2.2f, 1.2f));
    solver.set_branch_seed_trajectory(2, make_seed( 2.5f, 0.8f));

    // Run 6 warm-started closed-loop solves to verify CUDA Graph replay & ping-pong d_Psi_ shift
    std::vector<float> x = {0.0f, 0.1f, 0.0f, 1.5f};
    std::vector<float> u = {0.0f, 0.0f};
    for (int step = 0; step < 6; ++step) {
        u = solver.solve(x, u);
        const auto st = solver.last_stats();
        CHECK(st.status != SolveStatus::NonFinite, "OBCA+MultiBranch step %d NonFinite", step);
        const auto g_best = solver.predicted_global();
        const auto g_br   = solver.branch_global(st.best_branch);
        CHECK(std::fabs(g_best[0] - g_br[0]) < 1e-5f, "step %d predicted_global != branch_global(best)", step);
        CHECK(g_best[0] >= 0.49f && g_best[0] <= 2.01f, "step %d global out of bounds: %.4f", step, g_best[0]);

        // Advance simple Euler step
        x[0] += 0.1f * x[3] * cosf(x[2]);
        x[1] += 0.1f * x[3] * sinf(x[2]);
        x[2] += 0.1f * x[3] * tanf(u[1]) / 2.5f;
        x[3] += 0.1f * u[0];
    }

    const auto st = solver.last_stats();
    const auto g_win = solver.predicted_global();
    const auto tr = solver.trajectory();
    float max_cons = 0.0f;
    for (int k = 1; k <= N; ++k) {
        max_cons = std::max(max_cons, std::fabs(tr(k, 6) - tr(1, 6)));
    }
    std::printf("  [Test 4 OBCA+MultiBranch] best=%d, glob=%.4f, max_cons=%.2e, %.3f ms\n",
                st.best_branch, g_win[0], max_cons, st.solve_ms);
    CHECK(max_cons < 5e-3f, "OBCA+MultiBranch global consensus err %.3e", max_cons);
}

int main() {
    std::printf("Running extra optimization variable tests...\n");
    test_free_final_time(20);          // multi-block (1 stage/block)
    test_free_final_time(200);         // multi-block (many stages/block + multi-block PTX handoff)
    test_free_final_time_single_block(); // single-block (gridDim.x == 1 SMEM-only consensus)
    test_kkt_and_scaling_invariance(); // coupled (x, u, glob, aux) + NonlinearCost + BLOCK_DIAGONAL_DUALS + E != I
    test_soft_slacks<true>("LTI");
    test_soft_slacks<false>("Nonlinear");
    test_obca_lifted_and_multibranch();

    if (g_failures == 0) {
        std::printf("ALL EXTRA OPTIMIZATION VARIABLE TESTS PASSED!\n");
        return 0;
    }
    std::fprintf(stderr, "FAILED with %d errors.\n", g_failures);
    return 1;
}

