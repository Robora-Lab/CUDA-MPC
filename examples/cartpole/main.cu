// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/BabakAkbari/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License with Citation Requirement (see LICENSE). Any public work that uses
// this code must cite: B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive
// Control," arXiv:2608.03051, 2026.
//
// Cart-Pole Swing-Up
//
// Problem:     swing the pole of a cart-pole from hanging down to upright and balance it, with the cart
//              back at the origin.
// Model:       cart-pole (cart mass M, point-mass pole m on a massless rod of length l).
//              State   x = [pos, vel, theta, omega]  (NX = 4)
//              Control u = [force]                   (NU = 1)
// Cost:        quadratic tracking of the upright state at the origin (Q, R, Wdu in config.yaml).
// Constraints: none.
// Scenario:    starts at rest with the pole hanging (theta = pi); target is the origin, pole upright.
// Usage:       ./build/examples/example_cartpole [--config FILE] [--log-dir DIR] [--steps N]
//              python3 examples/cartpole/animate.py   (renders media/cartpole.gif from the logs)

#include <cuda_mpc/cuda_mpc.cuh>
#include "../common/simple_yaml.hpp"
#include "../common/sim_utils.hpp"

struct CartPoleModel {
    static constexpr int  NX = 4;
    static constexpr int  NU = 1;
    static constexpr bool EXACT_RK4_JACOBIAN  = true;
    static constexpr bool USE_PRECONDITIONING = true;

    struct Params {
        float M = 1.0f;
        float m = 0.1f;
        float l = 5.0f;
        float g = 9.81f;
    };

    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params& p) {
        const float v = x[1], theta = x[2], omega = x[3], force = u[0];
        const float st = sinf(theta), ct = cosf(theta), st2 = st * st;
        const float denom = p.M + p.m * st2;

        dx[0] = v;
        dx[1] = (force + p.m * p.l * omega * omega * st - p.m * p.g * st * ct) / denom;
        dx[2] = omega;
        dx[3] = ((p.M + p.m) * p.g * st - ct * (force + p.m * p.l * omega * omega * st)) / (p.l * denom);
    }

    __host__ __device__ static void jacobian(const float* x, const float* u, float* Jx, float* Ju, const Params& p) {
        const float theta = x[2], omega = x[3], force = u[0];
        const float st = sinf(theta), ct = cosf(theta), st2 = st * st, ct2 = ct * ct;
        const float denom = p.M + p.m * st2;
        const float denom2 = denom * denom;

        for (int i = 0; i < NX * NX; ++i) Jx[i] = 0.0f;
        Jx[0 * NX + 1] = 1.0f;
        Jx[2 * NX + 3] = 1.0f;

        const float t1x = p.m * p.l * omega * omega * ct - p.m * p.g * (ct2 - st2);
        const float t2x = force + p.m * p.l * omega * omega * st - p.m * p.g * st * ct;
        Jx[1 * NX + 2] = (t1x * denom - t2x * (2.0f * p.m * st * ct)) / denom2;
        Jx[1 * NX + 3] = (2.0f * p.m * p.l * omega * st) / denom;

        const float t1t = (p.M + p.m) * p.g * ct + force * st - p.m * p.l * omega * omega * (ct2 - st2);
        const float t2t = (p.M + p.m) * p.g * st - force * ct - p.m * p.l * omega * omega * st * ct;
        Jx[3 * NX + 2] = (t1t * denom - t2t * (2.0f * p.m * st * ct)) / (p.l * denom2);
        Jx[3 * NX + 3] = (-2.0f * p.m * omega * st * ct) / denom;

        Ju[0] = 0.0f;
        Ju[1] = 1.0f / denom;
        Ju[2] = 0.0f;
        Ju[3] = -ct / (p.l * denom);
    }
};

int main(int argc, char** argv) {
    auto args = sim::parse_args(argc, argv, "examples/cartpole/config.yaml", "logs/cartpole");
    sim::SimpleYaml y;
    y.load(args.config_path);

    const int   N   = y.get_int("N", 480);
    const float dt  = y.get_float("dt", 0.01f);
    const auto  Q_s = y.get_float_vec("Q", {10.0f, 0.1f, 100.0f, 10.0f});
    const auto  R_s = y.get_float_vec("R", {0.5f});
    const auto  Wdu = y.get_float_vec("Wdu", {0.0f});

    cuda_mpc::SolverOptions opts;
    opts.sqp_iterations   = y.get_int("sqp_iterations", 20);
    opts.admm_iterations  = y.get_int("admm_iterations", 500);
    opts.dt               = dt;
    opts.exit_tol         = y.get_float("exit_tol", 0.0001f);
    opts.rel_tol          = y.get_float("rel_tol", 0.0001f);
    opts.sqp_tol          = y.get_float("sqp_tol", 0.0f);
    opts.rho_x            = y.get_float_vec("rho_x", {10000.0f, 10000.0f, 10000.0f, 10000.0f});
    opts.rho_u            = y.get_float_vec_sized("rho_u", 1, 0.05f);

    cuda_mpc::Cost cost;
    cost.Q = Q_s; cost.R = R_s; cost.Wdu = Wdu; // Q_terminal defaults to Q

    CartPoleModel::Params mp{};
    cuda_mpc::MPCSolver<CartPoleModel> solver(N);
    solver.set_model_params(mp);
    solver.set_options(opts);
    solver.set_cost(cost);
    solver.set_reference({0.0f, 0.0f, 0.0f, 0.0f});

    std::vector<float> x = y.get_float_vec("start", {0.0f, 0.0f, 3.14159f, 0.0f}); // pole hanging down
    std::vector<float> u = {0.0f};
    const int steps = (args.max_steps > 0) ? args.max_steps : y.get_int("steps", 600);

    std::vector<double> solve_ms;
    sim::StatusCounts status;
    solve_ms.reserve(steps);
    struct StepRec { float t, x0, x1, x2, x3, u0; double ms; int iters; float res; double sc, cc; };
    std::vector<StepRec> recs;
    recs.reserve(steps);
    std::vector<float> pred_buf;
    pred_buf.reserve((size_t)steps * (N + 1) * 4);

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

        double sc = R_s[0] * u[0] * u[0];
        for (int i = 0; i < 4; ++i) sc += Q_s[i] * x[i] * x[i];
        cum_cost += sc * dt;

        recs.push_back({k * dt, x[0], x[1], x[2], x[3], u[0], cpu_ms, st.iters_total, st.residual, sc, cum_cost});
        for (int j = 0; j <= N; ++j)
            for (int d = 0; d < 4; ++d) pred_buf.push_back(plan(j, d));

        sim::rk4_step<CartPoleModel>(x, u, dt, mp);
    }

    std::filesystem::create_directories(args.log_dir);
    std::ofstream log(args.log_dir + "/cartpole_log.csv");
    log << "time,x,v,theta,omega,force,solve_ms,freq_hz,iters_total,residual,stage_cost,cum_cost\n";
    for (const auto& r : recs) {
        double fhz = (r.ms > 1e-6) ? (1000.0 / r.ms) : 0.0;
        log << std::fixed << std::setprecision(6)
            << r.t << "," << r.x0 << "," << r.x1 << "," << r.x2 << "," << r.x3 << ","
            << r.u0 << "," << r.ms << "," << fhz << "," << r.iters << "," << r.res << ","
            << r.sc << "," << r.cc << "\n";
    }

    std::ofstream hlog(args.log_dir + "/cartpole_horizon_log.csv");
    hlog << "time";
    for (int j = 0; j <= N; ++j) hlog << ",x_" << j << ",v_" << j << ",theta_" << j << ",omega_" << j;
    hlog << "\n";
    for (int k = 0; k < steps; ++k) {
        hlog << std::fixed << std::setprecision(4) << recs[k].t;
        const size_t base = (size_t)k * (N + 1) * 4;
        for (int j = 0; j <= N; ++j) {
            hlog << "," << pred_buf[base + j * 4 + 0] << "," << pred_buf[base + j * 4 + 1]
                 << "," << pred_buf[base + j * 4 + 2] << "," << pred_buf[base + j * 4 + 3];
        }
        hlog << "\n";
    }

    sim::print_summary("cartpole", steps, solve_ms, status, solver.last_stats(), x, cum_cost);
    return 0;
}

