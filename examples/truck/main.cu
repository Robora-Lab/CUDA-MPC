// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/BabakAkbari/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License with Citation Requirement (see LICENSE). Any public work that uses
// this code must cite: B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive
// Control," arXiv:2608.03051, 2026.
//
// Articulated Truck + Trailer Backing Maneuver
//
// Problem:     reverse a truck with a dolly and a semitrailer to a target pose without jackknifing.
// Model:       kinematic truck + drawbar trailer (truck_model.hpp), exact RK4 Jacobians.
//              State   x = [x3, y3, theta3, beta3, beta2, v]  (NX = 6): (x3, y3, theta3) the
//                      semitrailer's axle pose, beta3 and beta2 the articulation angles, v the speed
//              Control u = [accel, steering_angle]            (NU = 2)
// Cost:        quadratic tracking of the target pose (Q, Q_terminal, R, Wdu in config.yaml).
// Constraints: box: steering, acceleration, speed and both articulation angles (limits in config.yaml).
// Scenario:    from (3, 2, 0) with the trailer articulated, reverse to (-10, 0, -pi), turning 180 deg.
// Usage:       ./build/examples/example_truck [--config FILE] [--log-dir DIR] [--steps N]
//              python3 examples/truck/animate.py   (renders media/truck.gif from the logs)

#include <cuda_mpc/cuda_mpc.cuh>
#include "../common/simple_yaml.hpp"
#include "../common/sim_utils.hpp"
#include "truck_model.hpp"

int main(int argc, char** argv) {
    auto args = sim::parse_args(argc, argv, "examples/truck/config.yaml", "logs/truck");
    sim::SimpleYaml y;
    y.load(args.config_path);

    const int   N   = y.get_int("N", 240);
    const float dt  = y.get_float("dt", 0.1f);
    const auto  Q_s = y.get_float_vec("Q", {0.1f, 0.1f, 500.0f, 500.0f, 500.0f, 0.1f});
    const auto  QT_s = y.get_float_vec("Q_terminal", {1000.0f, 1000.0f, 1000.0f, 1000.0f, 1000.0f, 0.1f});
    const auto  R_s = y.get_float_vec("R", {1.0f, 1.0f});
    const auto  Wdu = y.get_float_vec("Wdu", {0.0f, 0.0f});

    cuda_mpc::SolverOptions opts;
    opts.sqp_iterations   = y.get_int("sqp_iterations", 20);
    opts.admm_iterations  = y.get_int("admm_iterations", 200);
    opts.dt               = dt;
    opts.exit_tol         = y.get_float("exit_tol", 0.0001f);
    opts.rel_tol          = y.get_float("rel_tol", 0.0001f);
    opts.sqp_tol          = y.get_float("sqp_tol", 0.0f);
    opts.initial_guess = cuda_mpc::InitialGuess::HoldState;
    opts.rho              = y.get_float("rho", 1500.0f);

    cuda_mpc::Cost cost;
    cost.Q = Q_s; cost.Q_terminal = QT_s; cost.R = R_s; cost.Wdu = Wdu;

    constexpr float DEG2RAD = 3.14159265359f / 180.0f;
    const float beta3_max = y.get_float("beta3_max_deg", 45.0f) * DEG2RAD; // drawbar-trailer angle at the dolly
    const float beta2_max = y.get_float("beta2_max_deg", 20.0f) * DEG2RAD; // truck-drawbar angle at the hitch
    const float v_max     = y.get_float("v_max", 3.0f);
    const float accel_max = y.get_float("accel_max", 1.0f);
    const float steer_max = y.get_float("steer_max_deg", 45.0f) * DEG2RAD;
    cuda_mpc::BoxConstraint<TruckModel>::Params box; // box bounds, the solver's default constraint
    box.set_x_min({-1e7f, -1e7f, -1e7f, -beta3_max, -beta2_max, -v_max});
    box.set_x_max({ 1e7f,  1e7f,  1e7f,  beta3_max,  beta2_max,  v_max});
    box.set_u_min({-accel_max, -steer_max});
    box.set_u_max({ accel_max,  steer_max});

    TruckModel::Params mp{};
    cuda_mpc::MPCSolver<TruckModel> solver(N);
    solver.set_model_params(mp);
    solver.set_constraint_params(box);
    solver.set_options(opts);
    solver.set_cost(cost);

    std::vector<float> x_ref = y.get_float_vec("target", {-10.0f, 0.0f, -3.141592654f, 0.0f, 0.0f, 0.0f});
    solver.set_reference(x_ref);

    std::vector<float> x = y.get_float_vec("start", {3.0f, 2.0f, 0.0f, -0.75f, 0.32f, 0.0f});
    std::vector<float> u = {0.0f, 0.0f};
    const int steps = (args.max_steps > 0) ? args.max_steps : y.get_int("steps", 550);

    std::vector<double> solve_ms;
    sim::StatusCounts status;
    solve_ms.reserve(steps);
    struct StepRec { float t, x[6], u[2]; double ms; int iters; float res; double sc, cc; };
    std::vector<StepRec> recs;
    recs.reserve(steps);
    std::vector<float> pred_buf;
    pred_buf.reserve((size_t)steps * (N + 1) * 8);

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
        for (int i = 0; i < 6; ++i) { double e = x[i] - x_ref[i]; sc += Q_s[i] * e * e; }
        for (int i = 0; i < 2; ++i) sc += R_s[i] * u[i] * u[i];
        cum_cost += sc * dt;

        StepRec r{k * dt, {x[0],x[1],x[2],x[3],x[4],x[5]}, {u[0],u[1]}, cpu_ms, st.iters_total, st.residual, sc, cum_cost};
        recs.push_back(r);
        pred_buf.insert(pred_buf.end(), plan.data(), plan.data() + plan.rows() * plan.cols());

        sim::rk4_step<TruckModel>(x, u, dt, mp);
    }

    std::filesystem::create_directories(args.log_dir);
    std::ofstream log(args.log_dir + "/truck_log.csv");
    log << "time,x3,y3,theta3,beta3,beta2,v,a,delta,solve_ms,freq_hz,iters_total,residual,stage_cost,cum_cost\n";
    for (const auto& r : recs) {
        double fhz = (r.ms > 1e-6) ? (1000.0 / r.ms) : 0.0;
        log << std::fixed << std::setprecision(6)
            << r.t << "," << r.x[0] << "," << r.x[1] << "," << r.x[2] << ","
            << r.x[3] << "," << r.x[4] << "," << r.x[5] << "," << r.u[0] << "," << r.u[1] << ","
            << r.ms << "," << fhz << "," << r.iters << "," << r.res << ","
            << r.sc << "," << r.cc << "\n";
    }

    std::ofstream hlog(args.log_dir + "/truck_horizon_log.csv");
    hlog << "time";
    for (int j = 0; j <= N; ++j) {
        hlog << ",x3_" << j << ",y3_" << j << ",theta3_" << j << ",beta3_" << j
             << ",beta2_" << j << ",v_" << j << ",a_" << j << ",delta_" << j;
    }
    hlog << "\n";
    for (int k = 0; k < steps; ++k) {
        hlog << std::fixed << std::setprecision(4) << recs[k].t;
        const size_t base = (size_t)k * (N + 1) * 8;
        for (int j = 0; j <= N; ++j) {
            const size_t b = base + j * 8;
            hlog << "," << pred_buf[b + 0] << "," << pred_buf[b + 1] << "," << pred_buf[b + 2] << "," << pred_buf[b + 3]
                 << "," << pred_buf[b + 4] << "," << pred_buf[b + 5] << "," << pred_buf[b + 6] << "," << pred_buf[b + 7];
        }
        hlog << "\n";
    }

    sim::print_summary("truck", steps, solve_ms, status, solver.last_stats(), x, cum_cost);
    return 0;
}

