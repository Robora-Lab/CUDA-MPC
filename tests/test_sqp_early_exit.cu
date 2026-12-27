// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/BabakAkbari/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License with Citation Requirement (see LICENSE). Any public work that uses
// this code must cite: B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive
// Control," arXiv:2608.03051, 2026.
//
// Regression test for GPU-side SQP early exit (SolverOptions::sqp_tol):
//   1. Validation rejects negative / NaN sqp_tol.
//   2. Default sqp_tol == 0 runs all sqp_iterations and reports sqp_iters_used == sqp_iterations.
//   3. Nonlinear closed-loop accuracy + speedup: sqp_tol = 1e-4 matches fixed-SQP cost within
//      0.05% while skipping >50% of SQP iterations and respecting sqp_step <= sqp_tol.
//   4. Inner-ADMM convergence gate: an unconverged inner QP never triggers SQP early exit, even
//      when sqp_tol is arbitrarily large.
//   5. Live parameter updates (set_model_params) work seamlessly with sqp_tol > 0.
//   6. Non-finite divergence aborts remaining SQP iterations on sqp_iters_used == 1.

#include <cuda_mpc/cuda_mpc.cuh>
#include <cmath>
#include <cstdio>
#include <limits>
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

using Solver = cuda_mpc::MPCSolver<TestPendulum>;

static void rk4_step(std::vector<float>& x, float u, float dt, const TestPendulum::Params& p) {
    auto f = [&](const float s[2], float d[2]) { TestPendulum::dynamics(s, &u, d, p); };
    float k1[2], k2[2], k3[2], k4[2], tmp[2];
    f(x.data(), k1);
    for (int i = 0; i < 2; ++i) tmp[i] = x[i] + 0.5f * dt * k1[i];
    f(tmp, k2);
    for (int i = 0; i < 2; ++i) tmp[i] = x[i] + 0.5f * dt * k2[i];
    f(tmp, k3);
    for (int i = 0; i < 2; ++i) tmp[i] = x[i] + dt * k3[i];
    f(tmp, k4);
    for (int i = 0; i < 2; ++i) x[i] += (dt / 6.0f) * (k1[i] + 2.0f * k2[i] + 2.0f * k3[i] + k4[i]);
}

static void setup_pendulum(Solver& s, float sqp_tol, int sqp_iters, int admm_iters,
                           float exit_tol, float rel_tol, cuda_mpc::Preconditioning pre = cuda_mpc::Preconditioning::Off) {
    cuda_mpc::SolverOptions o;
    o.sqp_iterations  = sqp_iters;
    o.admm_iterations = admm_iters;
    o.dt              = 0.02f;
    o.exit_tol        = exit_tol;
    o.rel_tol         = rel_tol;
    o.sqp_tol         = sqp_tol;
    o.preconditioning = pre;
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

    // 1. Validation: negative and NaN sqp_tol rejected
    {
        Solver s(40);
        bool caught_neg = false, caught_nan = false;
        try {
            cuda_mpc::SolverOptions o; o.sqp_tol = -1e-3f;
            s.set_options(o);
        } catch (const std::invalid_argument&) { caught_neg = true; }
        try {
            cuda_mpc::SolverOptions o; o.sqp_tol = std::numeric_limits<float>::quiet_NaN();
            s.set_options(o);
        } catch (const std::invalid_argument&) { caught_nan = true; }
        const bool pass = caught_neg && caught_nan;
        printf("[%s] validation rejects negative/NaN sqp_tol\n", pass ? "ok" : "FAIL");
        ok &= pass;
    }

    // 2 & 3. Closed-loop accuracy and SQP iteration savings: sqp_tol = 0 vs 1e-4
    {
        constexpr int N = 120, STEPS = 60, SQP_MAX = 20;
        const float dt = 0.02f;
        TestPendulum::Params mp{};

        auto run = [&](float sqp_tol, cuda_mpc::Preconditioning pre) {
            Solver s(N);
            setup_pendulum(s, sqp_tol, SQP_MAX, 400, 1e-4f, 1e-4f, pre);
            std::vector<float> x = {1.2f, 0.0f}, u = {0.0f};
            double cost = 0.0, ms_sum = 0.0;
            int total_sqp = 0;
            bool step_invariant_ok = true;
            for (int k = 0; k < STEPS; ++k) {
                s.solve(x, u, u);
                const auto& st = s.last_stats();
                total_sqp += st.sqp_iters_used;
                if (k > 0) ms_sum += st.solve_ms;
                if (sqp_tol == 0.0f) {
                    if (st.sqp_iters_used != SQP_MAX || st.sqp_step != 0.0f) step_invariant_ok = false;
                } else if (st.sqp_iters_used < SQP_MAX) {
                    if (st.status != cuda_mpc::SolveStatus::Converged || !(st.sqp_step <= sqp_tol))
                        step_invariant_ok = false;
                }
                cost += (100.0 * x[0] * x[0] + 10.0 * x[1] * x[1] + 0.1 * u[0] * u[0]) * dt;
                rk4_step(x, u[0], dt, mp);
            }
            struct Res { double cost, ms; int total_sqp; std::vector<float> x_end; bool inv_ok; };
            return Res{cost, ms_sum, total_sqp, x, step_invariant_ok};
        };

        auto base   = run(0.0f,  cuda_mpc::Preconditioning::Off);
        auto early  = run(1e-4f, cuda_mpc::Preconditioning::Off);
        auto pre_on = run(1e-4f, cuda_mpc::Preconditioning::Dynamics);

        const double rel_cost = std::abs(early.cost - base.cost) / std::max(base.cost, 1e-9);
        const double rel_pre  = std::abs(pre_on.cost - base.cost) / std::max(base.cost, 1e-9);
        const float  end_err  = std::max(std::abs(early.x_end[0] - base.x_end[0]),
                                         std::abs(early.x_end[1] - base.x_end[1]));
        const bool pass = base.inv_ok && early.inv_ok && pre_on.inv_ok &&
                          rel_cost < 5e-4 && rel_pre < 5e-4 && end_err < 1e-3f &&
                          early.total_sqp < base.total_sqp / 2 &&
                          pre_on.total_sqp < base.total_sqp / 2;
        printf("[%s] closed-loop accuracy & savings: cost_gap=%.5f%% pre_gap=%.5f%% end_err=%.2e sqp=%d->%d (pre=%d) ms=%.2f->%.2f\n",
               pass ? "ok" : "FAIL", rel_cost * 100.0, rel_pre * 100.0, end_err,
               base.total_sqp, early.total_sqp, pre_on.total_sqp, base.ms, early.ms);
        ok &= pass;
    }

    // 4. Inner-ADMM convergence gate: never early-exit when inner ADMM hits iteration limit
    {
        Solver s(40);
        // admm_iterations=1 with tight exit_tol=1e-9 -> ADMM does not converge; huge sqp_tol=1e6
        setup_pendulum(s, 1e6f, 8, 1, 1e-9f, 0.0f);
        s.solve({1.5f, 0.0f}, {0.0f});
        const auto& st = s.last_stats();
        const bool pass = (st.status == cuda_mpc::SolveStatus::IterationLimit) && (st.sqp_iters_used == 8);
        printf("[%s] inner-ADMM convergence gate: status=%d sqp_iters_used=%d (expected 8)\n",
               pass ? "ok" : "FAIL", (int)st.status, st.sqp_iters_used);
        ok &= pass;
    }

    // 5. Live model parameter update with sqp_tol > 0 (updates captured graph in place)
    {
        Solver s(60);
        setup_pendulum(s, 1e-4f, 15, 300, 1e-4f, 1e-4f);
        auto u1 = s.solve({0.5f, 0.0f}, {0.0f});
        s.set_model_params(TestPendulum::Params{19.62f, 1.0f}); // double gravity
        auto u2 = s.solve({0.5f, 0.0f}, {0.0f});
        const bool pass = std::isfinite(u1[0]) && std::isfinite(u2[0]) && (u2[0] < u1[0] - 1.0f);
        printf("[%s] live-params with sqp_tol>0: u1=%.3f u2=%.3f sqp_used=%d\n",
               pass ? "ok" : "FAIL", u1[0], u2[0], s.last_stats().sqp_iters_used);
        ok &= pass;
    }

    // 6. Non-finite divergence aborts remaining SQP iterations on sqp_iters_used == 1
    {
        Solver s(40);
        setup_pendulum(s, 1e-3f, 12, 50, 1e-4f, 1e-4f);
        s.solve({std::numeric_limits<float>::quiet_NaN(), 0.0f}, {0.0f});
        const auto& st = s.last_stats();
        const bool pass = (st.status == cuda_mpc::SolveStatus::NonFinite) && (st.sqp_iters_used == 1);
        printf("[%s] non-finite aborts SQP on iter 1: status=%d sqp_iters_used=%d\n",
               pass ? "ok" : "FAIL", (int)st.status, st.sqp_iters_used);
        ok &= pass;
    }

    return ok ? 0 : 1;
}

