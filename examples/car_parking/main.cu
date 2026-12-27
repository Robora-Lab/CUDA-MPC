// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/BabakAkbari/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License with Citation Requirement (see LICENSE). Any public work that uses
// this code must cite: B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive
// Control," arXiv:2608.03051, 2026.
//
// Kinematic Bicycle Parking with 2-Obstacle OBCA Collision Avoidance
//
// Problem:     park a car in the gap between two parked cars, keeping clear of both.
// Model:       kinematic bicycle about the rear axle.
//              State   x = [px, py, theta, v]  (NX = 4)
//              Control u = [accel, steer]      (NU = 2); the solver adds the 16 OBCA dual multipliers
//                                              itself (hidden, >= 0)
// Cost:        quadratic tracking of the parking pose (Q, Q_terminal, R, Wdu in config.yaml).
// Constraints: box (steering and other limits in config.yaml) + OBCA: the car's footprint keeps at
//              least d_min from both obstacles. OBCA enforces the box itself, so the listed box only
//              gives the bounds.
// Scenario:    from (4.5, 3.5, 0), at rest, into the gap at the origin.
// Usage:       ./build/examples/example_car_parking [--config FILE] [--log-dir DIR] [--steps N]
//              python3 examples/car_parking/animate.py   (renders media/car_parking.gif from the logs)

#include <cuda_mpc/cuda_mpc.cuh>
#include "../common/simple_yaml.hpp"
#include "../common/sim_utils.hpp"

struct BicycleOBCAModel {
    static constexpr int NX = 4;
    static constexpr int NU = 2; // just the controls: MPCSolver adds the OBCA duals

    struct Params {
        float L = 2.5f;
    };

    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params& p) {
        dx[0] = x[3] * cosf(x[2]);
        dx[1] = x[3] * sinf(x[2]);
        dx[2] = (x[3] * tanf(u[1])) / p.L;
        dx[3] = u[0];
    }

    // Jacobian (NX x NX and NX x NU)
    __host__ __device__ static void jacobian(const float* x, const float* u, float* Jx, float* Ju, const Params& p) {
        for (int i = 0; i < NX * NX; ++i) Jx[i] = 0.0f;
        for (int i = 0; i < NX * NU; ++i) Ju[i] = 0.0f;

        const float st = sinf(x[2]);
        const float ct = cosf(x[2]);
        const float cd = cosf(u[1]);

        Jx[0 * NX + 2] = -x[3] * st;
        Jx[0 * NX + 3] =  ct;
        Jx[1 * NX + 2] =  x[3] * ct;
        Jx[1 * NX + 3] =  st;
        Jx[2 * NX + 3] =  tanf(u[1]) / p.L;

        Ju[2 * NU + 1] = x[3] / (p.L * cd * cd);
        Ju[3 * NU + 0] = 1.0f;
    }
};

// Box bounds + collision avoidance with 2 obstacles (OBCA enforces the box itself, so the
// listed box adds no projection of its own: it only gives the bounds)
using Limits    = cuda_mpc::BoxSet<BicycleOBCAModel>;
using Obstacles = cuda_mpc::OBCAConstraint<BicycleOBCAModel, 2, 0, 1, 2>;
using BicycleConstraint = cuda_mpc::CompositeConstraint<BicycleOBCAModel, Limits, Obstacles>;

int main(int argc, char** argv) {
    auto args = sim::parse_args(argc, argv, "examples/car_parking/config.yaml", "logs/car_parking");
    sim::SimpleYaml y;
    y.load(args.config_path);

    const int   N    = y.get_int("N", 1000);
    const float dt   = y.get_float("dt", 0.1f);
    const auto  Q_s  = y.get_float_vec("Q", {3.0f, 3.0f, 100.0f, 0.0f});
    const auto  QT_s = y.get_float_vec("Q_terminal", {10.0f, 10.0f, 100.0f, 0.1f});
    const auto  R_s  = y.get_float_vec("R", {1.0f, 5.0f});
    const auto  Wdu  = y.get_float_vec("Wdu", {0.0f, 0.0f});

    cuda_mpc::SolverOptions opts;
    opts.sqp_iterations  = y.get_int("sqp_iterations", 20);
    opts.admm_iterations = y.get_int("admm_iterations", 200);
    opts.dt              = dt;
    opts.exit_tol        = y.get_float("exit_tol", 0.001f);
    opts.rel_tol         = y.get_float("rel_tol", 0.001f);
    opts.sqp_tol         = y.get_float("sqp_tol", 0.0f);
    opts.rho_x           = y.get_float_vec_sized("rho_x", 4, y.get_float("rho", 200.0f));
    opts.rho_u           = y.get_float_vec_sized("rho_u", 2, y.get_float("rho", 200.0f));

    cuda_mpc::Cost cost;
    cost.Q = Q_s; cost.Q_terminal = QT_s; cost.R = R_s; cost.Wdu = Wdu;

    BicycleConstraint::Params params{};
    auto& box = params.get<Limits>();
    constexpr float DEG2RAD = 3.14159265359f / 180.0f;
    const float steer_max = y.get_float("steer_max_deg", 34.37747f) * DEG2RAD; // 0.6 rad
    box.set_u_min({-1e7f, -steer_max}); box.set_u_max({1e7f, steer_max}); // steering limit

    auto& cp = params.get<Obstacles>();
    auto obs_min = y.get_float_vec("obs_min", {-2.0f, 1.5f, -2.0f, -4.5f});
    auto obs_max = y.get_float_vec("obs_max", { 2.0f, 4.5f,  2.0f, -1.5f});
    for (int i = 0; i < 4; ++i) { cp.obs_min[i] = obs_min[i]; cp.obs_max[i] = obs_max[i]; }
    auto obs_theta = y.get_float_vec("obs_theta", {0.0f, 0.0f}); // optional rotation of each obstacle (rad)
    for (int i = 0; i < 2 && i < (int)obs_theta.size(); ++i) cp.obs_theta[i] = obs_theta[i];
    cp.ego_g[0] = 3.5f; cp.ego_g[1] = 1.0f; cp.ego_g[2] = 1.0f; cp.ego_g[3] = 1.0f;
    cp.d_min    = y.get_float("d_min", 0.25f);

    BicycleOBCAModel::Params mp{};
    cuda_mpc::MPCSolver<BicycleOBCAModel, BicycleConstraint> solver(N);
    solver.set_model_params(mp);
    solver.set_constraint_params(params);
    solver.set_options(opts);
    solver.set_cost(cost);
    solver.set_reference(y.get_float_vec("target", {0.0f, 0.0f, 0.0f, 0.0f}));

    std::vector<float> x = y.get_float_vec("start", {4.5f, 3.5f, 0.0f, 0.0f});
    std::vector<float> u = {0.0f, 0.0f};
    const int steps = (args.max_steps > 0) ? args.max_steps : y.get_int("steps", 150);

    std::vector<double> solve_ms;
    sim::StatusCounts status;
    solve_ms.reserve(steps);
    struct StepRec { float t, x[4], u[2]; double ms; int iters; float res; double sc, cc; };
    std::vector<StepRec> recs;
    recs.reserve(steps);
    std::vector<float> pred_buf;
    pred_buf.reserve((size_t)steps * (N + 1) * 6);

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

        double sc = 0.0;
        for (int i = 0; i < 4; ++i) sc += Q_s[i] * x[i] * x[i];
        for (int i = 0; i < 2; ++i) sc += R_s[i] * u[i] * u[i];
        cum_cost += sc * dt;

        recs.push_back({k * dt, {x[0],x[1],x[2],x[3]}, {u[0],u[1]}, cpu_ms, st.iters_total, st.residual, sc, cum_cost});
        for (int j = 0; j <= N; ++j)
            for (int d = 0; d < 6; ++d) pred_buf.push_back(plan(j, d));

        sim::rk4_step<BicycleOBCAModel>(x, u, dt, mp);
    }

    std::filesystem::create_directories(args.log_dir);
    std::ofstream log(args.log_dir + "/car_parking_log.csv");
    log << "time,x,y,theta,v,a,delta,solve_ms,freq_hz,iters_total,residual,stage_cost,cum_cost\n";
    for (const auto& r : recs) {
        double fhz = (r.ms > 1e-6) ? (1000.0 / r.ms) : 0.0;
        log << std::fixed << std::setprecision(6)
            << r.t << "," << r.x[0] << "," << r.x[1] << "," << r.x[2] << "," << r.x[3] << ","
            << r.u[0] << "," << r.u[1] << "," << r.ms << "," << fhz << "," << r.iters << ","
            << r.res << "," << r.sc << "," << r.cc << "\n";
    }

    std::ofstream hlog(args.log_dir + "/car_parking_horizon_log.csv");
    hlog << "time";
    for (int j = 0; j <= N; ++j) {
        hlog << ",x_" << j << ",y_" << j << ",theta_" << j << ",v_" << j << ",a_" << j << ",steer_" << j;
    }
    hlog << "\n";
    for (int k = 0; k < steps; ++k) {
        hlog << std::fixed << std::setprecision(4) << recs[k].t;
        const size_t base = (size_t)k * (N + 1) * 6;
        for (int j = 0; j <= N; ++j) {
            const size_t b = base + j * 6;
            hlog << "," << pred_buf[b + 0] << "," << pred_buf[b + 1] << "," << pred_buf[b + 2]
                 << "," << pred_buf[b + 3] << "," << pred_buf[b + 4] << "," << pred_buf[b + 5];
        }
        hlog << "\n";
    }

    sim::print_summary("car_parking", steps, solve_ms, status, solver.last_stats(), x, cum_cost);
    return 0;
}

