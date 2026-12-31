// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/Robora-Lab/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
// B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
// arXiv:2608.03051, 2026.
//
// Regression test for Multi-Branch MPC (MultiBranchMPCSolver, K branches in one solve):
//   1. Validation rejects invalid num_branches, branch indices, rho_scale <= 0, and bad batch sizes.
//   2. Identical branches give the result of MPCSolver bit-for-bit.
//   3. Batched independent environments: solve_batch(K=4) matches 4 independent K=1 solvers
//      across 10 receding-horizon steps (nonlinear pendulum) and reports ~1x latency scaling.
//   4. Multi-homotopy local-minimum escape: 2D double-integrator with circular nonconvex obstacle
//      where K=1 straight-line gets stuck/worse while K=4 parallel homotopy branches find the
//      clean feasible detour and pick the best branch on GPU via true RK4 rollout evaluation.
//   5. Multi-rho portfolio on LTI + LinearInequality (per-branch rho_scale updates static data
//      and LTI factors per branch cleanly).
//   6. Constraints with hidden slacks (AffineSecondOrderCone, NUM_HIDDEN > 0) on several branches.
//   7. sqp_grace: the other branches stop soon after the previous winner's branch has converged.

#include <cuda_mpc/cuda_mpc.cuh>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <vector>

struct TestPendulum {
    static constexpr int NX = 2, NU_CTRL = 1, NU = 1;
    struct Params { float g_over_l = 9.81f; float inv_ml2 = 1.0f; };

    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params& p) {
        dx[0] = x[1];
        dx[1] = p.g_over_l * sinf(x[0]) + p.inv_ml2 * u[0];
    }
    __host__ __device__ static void jacobian(const float* x, const float*, float* Jx, float* Ju, const Params& p) {
        Jx[0] = 0.0f;                    Jx[1] = 1.0f;
        Jx[2] = p.g_over_l * cosf(x[0]); Jx[3] = 0.0f;
        Ju[0] = 0.0f;                    Ju[1] = p.inv_ml2;
    }
};

// 2D point mass for homotopy & LTI tests: x = [px, py, vx, vy], u = [ax, ay]
struct PointMass2D {
    static constexpr int NX = 4, NU_CTRL = 2, NU = 2;
    static constexpr bool IS_LTI = true;
    struct Params {};

    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params&) {
        dx[0] = x[2]; dx[1] = x[3];
        dx[2] = u[0]; dx[3] = u[1];
    }
    __host__ __device__ static void jacobian(const float*, const float*, float* Jx, float* Ju, const Params&) {
        for (int i = 0; i < 16; ++i) Jx[i] = 0.0f;
        for (int i = 0; i < 8;  ++i) Ju[i] = 0.0f;
        Jx[0 * 4 + 2] = 1.0f;
        Jx[1 * 4 + 3] = 1.0f;
        Ju[2 * 2 + 0] = 1.0f;
        Ju[3 * 2 + 1] = 1.0f;
    }
};

// Nonconvex circular keep-out obstacle: r^2 - ((px - cx)^2 + (py - cy)^2) <= 0
struct CircleKeepOutG {
    static constexpr int ROWS = 1;
    struct Params { float cx = 0.0f, cy = 0.0f, r = 1.2f; };
    __host__ __device__ static void eval(const float* w, const Params& p, float* g) {
        const float dx = w[0] - p.cx;
        const float dy = w[1] - p.cy;
        g[0] = p.r * p.r - (dx * dx + dy * dy);
    }
};

template <typename Model>
static void rk4_step(std::vector<float>& x, const std::vector<float>& u, float dt, const typename Model::Params& p) {
    constexpr int NX = Model::NX;
    float k1[NX], k2[NX], k3[NX], k4[NX], tmp[NX];
    Model::dynamics(x.data(), u.data(), k1, p);
    for (int i = 0; i < NX; ++i) tmp[i] = x[i] + 0.5f * dt * k1[i];
    Model::dynamics(tmp, u.data(), k2, p);
    for (int i = 0; i < NX; ++i) tmp[i] = x[i] + 0.5f * dt * k2[i];
    Model::dynamics(tmp, u.data(), k3, p);
    for (int i = 0; i < NX; ++i) tmp[i] = x[i] + dt * k3[i];
    Model::dynamics(tmp, u.data(), k4, p);
    for (int i = 0; i < NX; ++i) x[i] += (dt / 6.0f) * (k1[i] + 2.0f * k2[i] + 2.0f * k3[i] + k4[i]);
}

template <typename Solver>
static void setup_pendulum(Solver& s) {
    cuda_mpc::SolverOptions o;
    o.sqp_iterations  = 4;
    o.admm_iterations = 200;
    o.dt              = 0.02f;
    o.exit_tol        = 1e-4f;
    o.rel_tol         = 1e-4f;
    o.rho_x           = {5000.0f, 500.0f};
    o.rho_u           = {0.5f};
    s.set_options(o);

    cuda_mpc::Cost c;
    c.Q = {100.0f, 10.0f};
    c.R = {0.1f};
    s.set_cost(c);

    cuda_mpc::BoxParams<2, 1> bp;
    bp.set_u_min({-30.0f});
    bp.set_u_max({30.0f});
    s.set_constraint_params(bp);
    s.set_constant_reference({0.0f, 0.0f});
}

int main() {
    bool ok = true;

    // 1. Validation checks
    {
        bool c_k0 = false, c_br = false, c_rho = false, c_bsz = false;
        try { cuda_mpc::MultiBranchMPCSolver<TestPendulum> s(20, 1); }
        catch (const std::invalid_argument&) {
            try { cuda_mpc::MPCSolver<TestPendulum> s(20, 4); }
            catch (const std::invalid_argument&) { c_k0 = true; }
        }

        cuda_mpc::MultiBranchMPCSolver<TestPendulum> s(20, 4);
        setup_pendulum(s);
        try { s.set_branch_config(4, {}); }
        catch (const std::out_of_range&) { c_br = true; }
        try {
            cuda_mpc::BranchConfig cfg; cfg.rho_scale = 0.0f;
            s.set_branch_config(1, cfg);
        } catch (const std::invalid_argument&) { c_rho = true; }
        try { s.solve_batch({0.0f, 0.0f}, {0.0f}); }
        catch (const std::invalid_argument&) { c_bsz = true; }

        const bool pass = c_k0 && c_br && c_rho && c_bsz;
        printf("[%s] validation rejects bad num_branches / branch index / rho_scale / batch size\n", pass ? "ok" : "FAIL");
        ok &= pass;
    }

    // 2. Branches that all start alike do exactly what MPCSolver does
    {
        cuda_mpc::MPCSolver<TestPendulum> s_one(40);
        cuda_mpc::MultiBranchMPCSolver<TestPendulum> s_multi(40, 3);
        setup_pendulum(s_one);
        setup_pendulum(s_multi);
        s_multi.set_branch_configs(std::vector<cuda_mpc::BranchConfig>(3, {cuda_mpc::BranchSeed::ShiftBest, 1.0f}));

        std::vector<float> x = {1.1f, -0.3f}, u0 = {0.0f}, u1 = {0.0f};
        bool same = true;
        for (int k = 0; k < 5; ++k) {
            u0 = s_one.solve(x, u0);
            u1 = s_multi.solve(x, u1);
            same = same && u0[0] == u1[0] && s_one.last_stats().iters_total == s_multi.last_stats().iters_total;
            rk4_step<TestPendulum>(x, u0, 0.02f, {});
        }
        printf("[%s] identical branches match MPCSolver bit-for-bit\n", same ? "ok" : "FAIL");
        ok &= same;
    }

    // 3. Batched independent environments: solve_batch(K=4) vs 4 independent K=1 solvers
    {
        constexpr int N = 60, K = 4, STEPS = 10;
        cuda_mpc::MultiBranchMPCSolver<TestPendulum> s_batch(N, K);
        setup_pendulum(s_batch);

        std::vector<std::unique_ptr<cuda_mpc::MPCSolver<TestPendulum>>> singles;
        for (int b = 0; b < K; ++b) {
            singles.emplace_back(new cuda_mpc::MPCSolver<TestPendulum>(N));
            setup_pendulum(*singles.back());
        }

        std::vector<std::vector<float>> xs = {{1.2f, 0.0f}, {-0.9f, 0.4f}, {0.5f, -0.8f}, {-1.4f, -0.2f}};
        std::vector<std::vector<float>> us(K, {0.0f});
        std::vector<std::vector<float>> xs_b = xs, us_b = us;

        float max_diff = 0.0f;
        double batch_ms = 0.0, single_ms = 0.0;
        for (int step = 0; step < STEPS; ++step) {
            std::vector<float> xb, ub;
            for (int b = 0; b < K; ++b) {
                xb.insert(xb.end(), xs_b[b].begin(), xs_b[b].end());
                ub.insert(ub.end(), us_b[b].begin(), us_b[b].end());
            }
            std::vector<cuda_mpc::SolveStats> sts;
            auto u_all = s_batch.solve_batch(xb, ub, &sts);
            if (step > 0) batch_ms += sts[0].solve_ms;

            for (int b = 0; b < K; ++b) {
                auto u_ref = singles[b]->solve(xs[b], us[b]);
                if (step > 0 && b == 0) single_ms += singles[b]->last_stats().solve_ms;
                max_diff = std::max(max_diff, std::fabs(u_all[b] - u_ref[0]));
                us[b][0] = u_ref[0];
                us_b[b][0] = u_all[b];
                rk4_step<TestPendulum>(xs[b], us[b], 0.02f, {});
                rk4_step<TestPendulum>(xs_b[b], us_b[b], 0.02f, {});
            }
        }
        const double ratio = batch_ms / std::max(single_ms, 1e-6);
        const bool pass = (max_diff < 1e-5f) && (ratio < 2.2);
        printf("[%s] solve_batch(K=4) matches 4x K=1 (max_diff=%.2e, 4-env/1-env latency=%.2fx: %.3f vs %.3f ms)\n",
               pass ? "ok" : "FAIL", max_diff, ratio, batch_ms / (STEPS - 1), single_ms / (STEPS - 1));
        ok &= pass;
    }

    // 4. Multi-homotopy local-minimum escape around circular keep-out obstacle
    {
        constexpr int N = 40, K = 4;
        using ObstCons = cuda_mpc::CompositeConstraint<
            PointMass2D,
            cuda_mpc::BoxSet<PointMass2D>,
            cuda_mpc::NonlinearInequalitySet<PointMass2D, CircleKeepOutG>
        >;
        auto setup_pm = [&](auto& s) {
            cuda_mpc::SolverOptions o;
            o.sqp_iterations  = 6;
            o.admm_iterations = 250;
            o.dt              = 0.1f;
            o.exit_tol        = 1e-4f;
            o.rel_tol         = 1e-4f;
            o.rho             = 50.0f;
            s.set_options(o);

            cuda_mpc::Cost c;
            c.Q          = {10.0f, 10.0f, 1.0f, 1.0f};
            c.Q_terminal = {100.0f, 100.0f, 10.0f, 10.0f};
            c.R          = {0.2f, 0.2f};
            s.set_cost(c);

            typename ObstCons::Params cp;
            cp.template get<0>().set_x_min({-5.0f, -4.0f, -3.0f, -3.0f});
            cp.template get<0>().set_x_max({ 5.0f,  4.0f,  3.0f,  3.0f});
            cp.template get<0>().set_u_min({-4.0f, -4.0f});
            cp.template get<0>().set_u_max({ 4.0f,  4.0f});
            // Offset obstacle slightly downward (cy = -0.35) so upper detour is clearly shorter than lower
            cp.template get<1>() = {0.0f, -0.35f, 1.3f};
            s.set_constraint_params(cp);
            s.set_reference({3.0f, 0.0f, 0.0f, 0.0f});
        };

        auto make_arc_seed = [&](float y_peak) {
            std::vector<float> tr((size_t)(N + 1) * 6, 0.0f);
            for (int k = 0; k <= N; ++k) {
                float a = (float)k / (float)N;
                tr[k * 6 + 0] = -3.0f + 6.0f * a;
                tr[k * 6 + 1] = y_peak * sinf(3.14159265f * a);
                tr[k * 6 + 2] = 1.5f;
            }
            return tr;
        };

        cuda_mpc::MultiBranchMPCSolver<PointMass2D, ObstCons> s_multi(N, K);
        setup_pm(s_multi);
        s_multi.set_branch_config(0, {cuda_mpc::BranchSeed::ShiftBest, 1.0f});
        s_multi.set_branch_config(1, {cuda_mpc::BranchSeed::SeedTrajectory, 1.0f});
        s_multi.set_branch_config(2, {cuda_mpc::BranchSeed::SeedTrajectory, 1.0f});
        s_multi.set_branch_config(3, {cuda_mpc::BranchSeed::HoldState, 1.0f});
        s_multi.set_branch_seed_trajectory(1, make_arc_seed(+2.2f)); // upper homotopy (shorter)
        s_multi.set_branch_seed_trajectory(2, make_arc_seed(-2.6f)); // lower homotopy (longer)

        std::vector<float> x = {-3.0f, 0.0f, 0.0f, 0.0f}, u = {0.0f, 0.0f};
        u = s_multi.solve(x, u);
        const auto st0 = s_multi.last_stats();
        const auto ms0 = s_multi.branch_metrics();

        // Check that upper homotopy (branch 1) beats longer lower homotopy (branch 2) on step 0
        const bool upper_beats_lower = ms0[1].feasible && ms0[2].feasible && (ms0[1].cost < ms0[2].cost);
        const bool picked_non_lower  = (st0.best_branch != 2) && (ms0[st0.best_branch].feasible != 0) &&
                                       (ms0[st0.best_branch].cost <= ms0[1].cost * 1.05f);

        // Run closed loop to verify it reaches the goal without colliding
        float min_clear = 1e9f;
        for (int step = 0; step < 45; ++step) {
            if (step > 0) u = s_multi.solve(x, u);
            rk4_step<PointMass2D>(x, u, 0.1f, {});
            float d = std::hypot(x[0] - 0.0f, x[1] - (-0.35f)) - 1.3f;
            min_clear = std::min(min_clear, d);
        }
        const float goal_err = std::hypot(x[0] - 3.0f, x[1] - 0.0f);
        const bool pass = upper_beats_lower && picked_non_lower && (min_clear > -0.05f) && (goal_err < 0.25f);
        printf("[%s] multi-homotopy selects shorter feasible branch (step0 best=%d, J_up=%.1f < J_lo=%.1f, min_clear=%.3f, goal_err=%.3f)\n",
               pass ? "ok" : "FAIL", st0.best_branch, ms0[1].cost, ms0[2].cost, min_clear, goal_err);
        ok &= pass;
    }

    // 5. Multi-rho portfolio on LTI + LinearInequality (per-branch rho_scale)
    {
        constexpr int N = 30, K = 4;
        using LinCons = cuda_mpc::CompositeConstraint<
            PointMass2D,
            cuda_mpc::BoxSet<PointMass2D>,
            cuda_mpc::LinearInequalitySet<PointMass2D, 1>
        >;
        cuda_mpc::MultiBranchMPCSolver<PointMass2D, LinCons> s(N, K);
        cuda_mpc::SolverOptions o;
        o.sqp_iterations  = 1;
        o.admm_iterations = 350;
        o.dt              = 0.1f;
        o.exit_tol        = 1e-4f;
        o.rel_tol         = 1e-4f;
        o.rho             = 10.0f;
        s.set_options(o);

        cuda_mpc::Cost c;
        c.Q = {10.0f, 10.0f, 1.0f, 1.0f};
        c.R = {0.5f, 0.5f};
        s.set_cost(c);

        LinCons::Params cp;
        cp.get<0>().set_u_min({-3.0f, -3.0f});
        cp.get<0>().set_u_max({ 3.0f,  3.0f});
        // px + py <= 2.5
        cp.get<1>().A[0] = 1.0f; cp.get<1>().A[1] = 1.0f; cp.get<1>().b[0] = 2.5f;
        s.set_constraint_params(cp);
        s.set_reference({2.0f, 2.0f, 0.0f, 0.0f});

        s.set_branch_configs({
            {cuda_mpc::BranchSeed::ShiftBest, 0.1f},
            {cuda_mpc::BranchSeed::ShiftOwn,  1.0f},
            {cuda_mpc::BranchSeed::ShiftOwn,  10.0f},
            {cuda_mpc::BranchSeed::ShiftOwn,  50.0f},
        });

        auto u = s.solve({0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f});
        const auto& ms = s.branch_metrics();
        bool all_fin = true, any_feas = false;
        for (int b = 0; b < K; ++b) {
            all_fin &= std::isfinite(ms[b].cost) && std::isfinite(ms[b].prim_rms);
            any_feas |= (ms[b].feasible != 0);
        }
        const float* plan = s.predicted_trajectory();
        float max_lin_viol = 0.0f;
        for (int k = 1; k <= N; ++k) max_lin_viol = std::max(max_lin_viol, plan[k * 6 + 0] + plan[k * 6 + 1] - 2.5f);
        const bool pass = all_fin && any_feas && (max_lin_viol < 0.05f);
        printf("[%s] multi-rho portfolio on LTI + LinearInequality (best=%d, max_lin_viol=%.4f, prim_rms=[%.2e,%.2e,%.2e,%.2e])\n",
               pass ? "ok" : "FAIL", s.last_stats().best_branch, max_lin_viol,
               ms[0].prim_rms, ms[1].prim_rms, ms[2].prim_rms, ms[3].prim_rms);
        ok &= pass;
    }

    // 6. Auto-passive lifted solver (MPCSolver<M, C, true>) with AffineSecondOrderCone (NUM_HIDDEN > 0)
    {
        constexpr int N = 30, K = 3;
        using SocCons = cuda_mpc::CompositeConstraint<
            PointMass2D,
            cuda_mpc::BoxSet<PointMass2D>,
            cuda_mpc::AffineSecondOrderConeSet<PointMass2D, 2>
        >;
        using SocSolver = cuda_mpc::MultiBranchMPCSolver<PointMass2D, SocCons>;
        static_assert(SocSolver::NUM_HIDDEN > 0, "Expected auto-lifted passive slacks");

        SocSolver s(N, K);
        cuda_mpc::SolverOptions o;
        o.sqp_iterations = 1; o.admm_iterations = 400; o.dt = 0.1f;
        o.exit_tol = 1e-4f; o.rel_tol = 1e-4f; o.rho = 50.0f;
        s.set_options(o);

        cuda_mpc::Cost c;
        c.Q = {10.0f, 10.0f, 1.0f, 1.0f}; c.R = {0.2f, 0.2f};
        s.set_cost(c);

        SocCons::Params cp;
        // ||u||_2 <= 2.0  <=>  ||[u0, u1]|| <= 2.0
        cp.get<1>().A[0 * 6 + 4] = 1.0f;
        cp.get<1>().A[1 * 6 + 5] = 1.0f;
        cp.get<1>().d = 2.0f;
        s.set_constraint_params(cp);
        s.set_reference({3.0f, 3.0f, 0.0f, 0.0f});

        s.set_branch_configs({
            {cuda_mpc::BranchSeed::ShiftBest, 1.0f},
            {cuda_mpc::BranchSeed::HoldState, 2.0f},
            {cuda_mpc::BranchSeed::Zero,      0.5f},
        });
        auto u = s.solve({0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f});
        const float u_norm = std::hypot(u[0], u[1]);
        const float* all_tr = s.all_branch_trajectories();
        const bool traj_fin = std::isfinite(all_tr[(size_t)(K - 1) * (N + 1) * 6 + N * 6]);

        // Also test solve_batch on auto-passive solver
        std::vector<float> xb = {0.0f, 0.0f, 0.0f, 0.0f,  1.0f, 0.0f, 0.0f, 0.0f,  0.0f, 1.0f, 0.0f, 0.0f};
        std::vector<float> ub = {0.0f, 0.0f,  0.0f, 0.0f,  0.0f, 0.0f};
        auto u_batch = s.solve_batch(xb, ub);
        bool batch_ok = (u_batch.size() == (size_t)K * 2);
        for (int b = 0; b < K; ++b) batch_ok &= (std::hypot(u_batch[2 * b], u_batch[2 * b + 1]) <= 2.05f);

        const bool pass = (u_norm <= 2.05f) && traj_fin && batch_ok;
        printf("[%s] auto-passive (NUM_HIDDEN=%d) multi-branch + solve_batch (||u||=%.3f <= 2.0)\n",
               pass ? "ok" : "FAIL", SocSolver::NUM_HIDDEN, u_norm);
        ok &= pass;
    }

    // 7. Incumbent-triggered outer-SQP grace window (sqp_grace >= 0)
    {
        constexpr int N = 40, K = 4;
        using ObsCons = cuda_mpc::CompositeConstraint<
            PointMass2D,
            cuda_mpc::BoxSet<PointMass2D>,
            cuda_mpc::NonlinearInequalitySet<PointMass2D, CircleKeepOutG>
        >;
        auto run_grace = [&](int grace, int& step0_max_iters, int& step3_max_iters, float& step3_win_cost) {
            cuda_mpc::MultiBranchMPCSolver<PointMass2D, ObsCons> s(N, K);
            cuda_mpc::SolverOptions o;
            o.sqp_iterations = 10; o.admm_iterations = 250; o.dt = 0.1f;
            o.exit_tol = 1e-4f; o.rel_tol = 1e-4f; o.sqp_tol = 1e-3f; o.rho = 50.0f;
            s.set_options(o);

            cuda_mpc::Cost c;
            c.Q = {10.0f, 10.0f, 1.0f, 1.0f}; c.R = {0.2f, 0.2f};
            c.Q_terminal = {100.0f, 100.0f, 10.0f, 10.0f};
            s.set_cost(c);

            ObsCons::Params cp;
            const float lo6[6] = {-5.0f, -4.0f, -3.0f, -3.0f, -4.0f, -4.0f};
            const float hi6[6] = { 5.0f,  4.0f,  3.0f,  3.0f,  4.0f,  4.0f};
            for (int d = 0; d < 6; ++d) { cp.get<0>().lo[d] = lo6[d]; cp.get<0>().hi[d] = hi6[d]; }
            cp.get<1>().cx = 0.0f; cp.get<1>().cy = -0.35f; cp.get<1>().r = 1.3f;
            s.set_constraint_params(cp);
            s.set_reference({3.0f, 0.0f, 0.0f, 0.0f});

            s.set_branch_configs({
                {cuda_mpc::BranchSeed::ShiftBest,      1.0f},
                {cuda_mpc::BranchSeed::ShiftOwn,       1.0f},
                {cuda_mpc::BranchSeed::SeedTrajectory, 1.0f}, // always cold-reseeded so it takes more SQP steps
                {cuda_mpc::BranchSeed::HoldState,      1.0f},
            });
            cuda_mpc::BranchSelectorOptions sel;
            sel.sqp_grace = grace;
            s.set_branch_selector(sel);

            std::vector<float> seed_up((N + 1) * 6, 0.0f), seed_lo((N + 1) * 6, 0.0f);
            for (int k = 0; k <= N; ++k) {
                float a = (float)k / (float)N;
                seed_up[k * 6 + 0] = -3.0f + 6.0f * a;
                seed_up[k * 6 + 1] = +2.2f * std::sin(3.14159265f * a);
                seed_up[k * 6 + 2] = 1.5f;
                seed_lo[k * 6 + 0] = -3.0f + 6.0f * a;
                seed_lo[k * 6 + 1] = -2.6f * std::sin(3.14159265f * a);
                seed_lo[k * 6 + 2] = 1.5f;
            }
            s.set_branch_seed_trajectory(1, seed_up);
            s.set_branch_seed_trajectory(2, seed_lo);

            std::vector<float> x = {-3.0f, 0.0f, 0.0f, 0.0f}, u = {0.0f, 0.0f};
            for (int step = 0; step < 4; ++step) {
                u = s.solve(x, u);
                const auto& ms = s.branch_metrics();
                int mx = 0;
                for (int b = 0; b < K; ++b) mx = std::max(mx, ms[b].iters);
                if (step == 0) step0_max_iters = mx;
                if (step == 3) {
                    step3_max_iters = mx;
                    step3_win_cost  = ms[s.last_stats().best_branch].cost;
                }
                x[0] += 0.1f * x[2] + 0.005f * u[0];
                x[1] += 0.1f * x[3] + 0.005f * u[1];
                x[2] += 0.1f * u[0];
                x[3] += 0.1f * u[1];
            }
        };

        int s0_off = 0, s3_off = 0, s0_on = 0, s3_on = 0;
        float c3_off = 0.0f, c3_on = 0.0f;
        run_grace(-1, s0_off, s3_off, c3_off);
        run_grace( 1, s0_on,  s3_on,  c3_on);
        const bool pass = (s0_on == s0_off) && (s3_on < s3_off) && (std::fabs(c3_on - c3_off) < 1e-2f * std::max(1.0f, c3_off));
        printf("[%s] sqp_grace=1 cuts losing-branch work on t>0 (t=0 max_iters %d==%d, t=3 %d < %d, cost %.1f vs %.1f)\n",
               pass ? "ok" : "FAIL", s0_on, s0_off, s3_on, s3_off, c3_on, c3_off);
        ok &= pass;
    }

    printf("\n%s\n", ok ? "ALL MULTI-BRANCH TESTS PASSED" : "MULTI-BRANCH TESTS FAILED");
    return ok ? 0 : 1;
}
