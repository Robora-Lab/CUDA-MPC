// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/BabakAkbari/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License with Citation Requirement (see LICENSE). Any public work that uses
// this code must cite: B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive
// Control," arXiv:2608.03051, 2026.
//
// Inverted Pendulum Swing-Up
//
// Problem:     swing a torque-limited pendulum from hanging down up to upright and hold it there.
// Model:       pendulum, theta'' = -(g / l) sin(theta) + torque / (m l^2), RK4-discretized.
//              State   x = [theta, omega]  (NX = 2)
//              Control u = [torque]        (NU = 1)
// Cost:        quadratic tracking of the upright state (Q, R, Wdu in config.yaml).
// Constraints: none.
// Scenario:    starts at theta = pi (hanging), target theta = 0, omega = 0.
// Usage:       ./build/examples/example_pendulum [--config FILE] [--log-dir DIR] [--steps N]
//              python3 examples/pendulum/animate.py   (renders media/pendulum.gif from the logs)

#include <cuda_mpc/cuda_mpc.cuh>
#include "../common/simple_yaml.hpp"
#include "../common/sim_utils.hpp"

struct PendulumModel {
    static constexpr int  NX = 2;
    static constexpr int  NU = 1;
    static constexpr bool USE_PRECONDITIONING = true;

    struct Params {
        float m = 1.0f;
        float l = 1.0f;
        float g = 9.81f;
    };

    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params& p) {
        dx[0] = x[1];
        dx[1] = -(p.g / p.l) * sinf(x[0]) + u[0] / (p.m * p.l * p.l);
    }

    __host__ __device__ static void jacobian(const float* x, const float* /*u*/, float* Jx, float* Ju, const Params& p) {
        Jx[0] = 0.0f;
        Jx[1] = 1.0f;
        Jx[2] = -(p.g / p.l) * cosf(x[0]);
        Jx[3] = 0.0f;

        Ju[0] = 0.0f;
        Ju[1] = 1.0f / (p.m * p.l * p.l);
    }
};

int main(int argc, char** argv) {
    auto args = sim::parse_args(argc, argv, "examples/pendulum/config.yaml", "logs/pendulum");
    sim::SimpleYaml y;
    y.load(args.config_path);

    const int   N   = y.get_int("N", 480);
    const float dt  = y.get_float("dt", 0.01f);
    const auto  Q_s = y.get_float_vec("Q", {100.0f, 10.0f});
    const auto  R_s = y.get_float_vec("R", {0.1f});
    const auto  Wdu = y.get_float_vec("Wdu", {0.0f});

    cuda_mpc::SolverOptions opts;
    opts.sqp_iterations  = y.get_int("sqp_iterations", 2);
    opts.admm_iterations = y.get_int("admm_iterations", 500);
    opts.dt              = dt;
    opts.exit_tol        = y.get_float("exit_tol", 0.001f);
    opts.rel_tol         = y.get_float("rel_tol", 0.001f);
    opts.sqp_tol         = y.get_float("sqp_tol", 0.0f);
    opts.rho_x           = y.get_float_vec("rho_x", {10000.0f, 1000.0f});
    opts.rho_u           = y.get_float_vec_sized("rho_u", 1, 0.1f);

    cuda_mpc::Cost cost;
    cost.Q = Q_s; cost.R = R_s; cost.Wdu = Wdu; // Q_terminal defaults to Q

    PendulumModel::Params mp{};
    cuda_mpc::MPCSolver<PendulumModel> solver(N);
    solver.set_model_params(mp);
    solver.set_options(opts);
    solver.set_cost(cost);
    solver.set_reference({0.0f, 0.0f});

    std::vector<float> x = y.get_float_vec("start", {3.14159f, 0.0f}); // hanging down
    std::vector<float> u = {0.0f};
    const int steps = (args.max_steps > 0) ? args.max_steps : y.get_int("steps", 500);

    std::vector<double> solve_ms;
    sim::StatusCounts status;
    solve_ms.reserve(steps);
    struct StepRec { float t, x0, x1, u0; double ms; int iters; float res; double sc, cc; };
    std::vector<StepRec> recs;
    recs.reserve(steps);
    std::vector<float> pred_buf;
    pred_buf.reserve((size_t)steps * (N + 1) * 2);

    double cum_cost = 0.0;
    std::vector<float> u_next; // new controls from solve (filled without allocating after the first step)
    for (int k = 0; k < steps; ++k) {
        const auto t_start = std::chrono::high_resolution_clock::now();
        solver.solve(x, u, u_next);
        const auto t_end = std::chrono::high_resolution_clock::now();
        const double cpu_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        u = u_next;

        const auto& st = solver.last_stats();
        const auto plan = solver.trajectory(); // plan(k, i): entry i of node k
        solve_ms.push_back(cpu_ms);
        status.add(st);

        double sc = Q_s[0] * x[0] * x[0] + Q_s[1] * x[1] * x[1] + R_s[0] * u[0] * u[0];
        cum_cost += sc * dt;

        recs.push_back({k * dt, x[0], x[1], u[0], cpu_ms, st.iters_total, st.residual, sc, cum_cost});
        for (int j = 0; j <= N; ++j) {
            pred_buf.push_back(plan(j, 0));
            pred_buf.push_back(plan(j, 1));
        }

        sim::rk4_step<PendulumModel>(x, u, dt, mp);
    }

    std::filesystem::create_directories(args.log_dir);
    std::ofstream log(args.log_dir + "/pendulum_log.csv");
    log << "time,theta,omega,tau,solve_ms,freq_hz,iters_total,residual,stage_cost,cum_cost\n";
    for (const auto& r : recs) {
        double fhz = (r.ms > 1e-6) ? (1000.0 / r.ms) : 0.0;
        log << std::fixed << std::setprecision(6)
            << r.t << "," << r.x0 << "," << r.x1 << "," << r.u0 << ","
            << r.ms << "," << fhz << "," << r.iters << "," << r.res << ","
            << r.sc << "," << r.cc << "\n";
    }

    std::ofstream hlog(args.log_dir + "/pendulum_horizon_log.csv");
    hlog << "time";
    for (int j = 0; j <= N; ++j) hlog << ",theta_" << j << ",omega_" << j;
    hlog << "\n";
    for (int k = 0; k < steps; ++k) {
        hlog << std::fixed << std::setprecision(4) << recs[k].t;
        const size_t base = (size_t)k * (N + 1) * 2;
        for (int j = 0; j <= N; ++j) {
            hlog << "," << pred_buf[base + j * 2 + 0] << "," << pred_buf[base + j * 2 + 1];
        }
        hlog << "\n";
    }

    sim::print_summary("pendulum", steps, solve_ms, status, solver.last_stats(), x, cum_cost);
    return 0;
}

