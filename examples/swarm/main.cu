// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/BabakAkbari/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License with Citation Requirement (see LICENSE). Any public work that uses
// this code must cite: B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive
// Control," arXiv:2608.03051, 2026.
//
// 10-Agent Swarm Antipodal Swap with Pairwise Collision Avoidance
//
// Problem:     10 planar agents start on a circle and each must reach the opposite point, without any
//              two coming closer than 2 * radius + epsilon.
// Model:       10 double integrators (LTI, precomputed on the host in double precision).
//              State   x = 10 x [px, py, vx, vy]              (NX = 40)
//              Control u = 10 x [ax, ay] + 45 x [lx, ly, mu]  (NU_CTRL = 20, NU = 155, NX_BAR = 195)
// Cost:        quadratic tracking of each agent's antipodal goal (Q, Q_terminal, R, Wdu in config.yaml).
// Constraints: box (acceleration limit in config.yaml) + MultiAgentCollisionConstraint on all 45
//              pairs. The collision constraint enforces the box itself, so the listed box only gives
//              the bounds.
// Scenario:    antipodal swap through the center of the circle.
// Usage:       ./build/examples/example_swarm [--config FILE] [--log-dir DIR] [--steps N]
//              python3 examples/swarm/animate.py   (renders media/swarm.gif from the logs)

#include <cuda_mpc/cuda_mpc.cuh>
#include "../common/simple_yaml.hpp"
#include "../common/sim_utils.hpp"

template <int N_AGENTS>
struct SwarmModel {
    static constexpr int N_PAIRS = N_AGENTS * (N_AGENTS - 1) / 2;
    static constexpr int NX      = 4 * N_AGENTS;
    static constexpr int NU_CTRL = 2 * N_AGENTS;
    static constexpr int NU      = NU_CTRL + 3 * N_PAIRS;

    static constexpr bool IS_LTI              = true;
    static constexpr bool USE_PRECONDITIONING = true;
    static constexpr bool BIG_LAYOUT          = true;
    static constexpr bool USE_SMEM_CACHE      = false;

    using Params = cuda_mpc::EmptyParams;

    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params&) {
        for (int a = 0; a < N_AGENTS; ++a) {
            dx[a * 4 + 0] = x[a * 4 + 2];
            dx[a * 4 + 1] = x[a * 4 + 3];
            dx[a * 4 + 2] = u[a * 2 + 0];
            dx[a * 4 + 3] = u[a * 2 + 1];
        }
    }

    __host__ __device__ static void jacobian(const float*, const float*, float* Jx, float* Ju, const Params&) {
        for (int i = 0; i < NX * NX; ++i) Jx[i] = 0.0f;
        for (int i = 0; i < NX * NU; ++i) Ju[i] = 0.0f;
        for (int a = 0; a < N_AGENTS; ++a) {
            Jx[(a * 4 + 0) * NX + (a * 4 + 2)] = 1.0f;
            Jx[(a * 4 + 1) * NX + (a * 4 + 3)] = 1.0f;
            Ju[(a * 4 + 2) * NU + (a * 2 + 0)] = 1.0f;
            Ju[(a * 4 + 3) * NU + (a * 2 + 1)] = 1.0f;
        }
    }
};

constexpr int NUM_AGENTS = 10;
using Swarm10      = SwarmModel<NUM_AGENTS>;
// Box bounds + pairwise collision avoidance (the collision constraint enforces the box itself, so
// the listed box adds no projection of its own: it only gives the bounds)
using Limits      = cuda_mpc::BoxSet<Swarm10>;
using Collisions  = cuda_mpc::MultiAgentCollisionConstraint<Swarm10, NUM_AGENTS, 3>;
using SwarmCons10 = cuda_mpc::CompositeConstraint<Swarm10, Limits, Collisions>;

int main(int argc, char** argv) {
    auto args = sim::parse_args(argc, argv, "examples/swarm/config.yaml", "logs/swarm");
    sim::SimpleYaml y;
    y.load(args.config_path);

    constexpr int NX      = Swarm10::NX;
    constexpr int NU_CTRL = Swarm10::NU_CTRL;
    constexpr int N_PAIRS = Swarm10::N_PAIRS;
    constexpr int NX_BAR  = cuda_mpc::ModelTraits<Swarm10>::NX_BAR;

    const int   N    = y.get_int("N", 100);
    const float dt   = y.get_float("dt", 0.1f);
    const auto  Qa   = y.get_float_vec("Q", {100.0f, 100.0f, 100.0f, 100.0f});
    const auto  QTa  = y.get_float_vec("Q_terminal", Qa);
    const auto  Ra   = y.get_float_vec("R", {0.001f, 0.001f});
    const auto  Wdua = y.get_float_vec("Wdu", {0.1f, 0.1f});

    cuda_mpc::SolverOptions opts;
    opts.sqp_iterations  = y.get_int("sqp_iterations", 2);
    opts.admm_iterations = y.get_int("admm_iterations", 50);
    opts.dt              = dt;
    opts.exit_tol        = y.get_float("exit_tol", 0.001f);
    opts.rel_tol         = y.get_float("rel_tol", 0.001f);
    opts.sqp_tol         = y.get_float("sqp_tol", 0.0f);
    opts.rho             = y.get_float("rho", 2325.0f);

    // Inputs: the agents' accelerations, then the pair duals (placed here to warm-start them via u_prev)
    cuda_mpc::Cost cost;
    cost.Q.assign(NX, 0.0f); cost.Q_terminal.assign(NX, 0.0f);
    cost.R.assign(Swarm10::NU, 0.0f); cost.Wdu.assign(Swarm10::NU, 0.0f);
    const float accel_max = y.get_float("accel_max", 5.0f); // per axis
    std::vector<float> u_min(Swarm10::NU, -1e7f), u_max(Swarm10::NU, 1e7f);
    for (int a = 0; a < NUM_AGENTS; ++a) {
        for (int j = 0; j < 4; ++j) {
            cost.Q[a * 4 + j]          = Qa[j];
            cost.Q_terminal[a * 4 + j] = QTa[j];
        }
        for (int j = 0; j < 2; ++j) {
            cost.R[a * 2 + j]       = Ra[j];
            cost.Wdu[a * 2 + j]     = Wdua[j];
            u_min[a * 2 + j] = -accel_max; u_max[a * 2 + j] = accel_max;
        }
    }
    for (int c = 0; c < N_PAIRS; ++c) {
        u_min[NU_CTRL + c * 3 + 2] = 0.0f; // pair multiplier mu in [0, 1]
        u_max[NU_CTRL + c * 3 + 2] = 1.0f;
    }

    SwarmCons10::Params params{};
    params.get<Limits>().set_u_min(u_min);
    params.get<Limits>().set_u_max(u_max);
    auto& cp = params.get<Collisions>();
    cp.radius  = y.get_float("agent_radius", 0.5f);
    cp.epsilon = y.get_float("collision_epsilon", 0.6f);

    // Circle antipodal swap: 10 agents on R = 5 m swapping to opposite side
    std::vector<float> x(NX, 0.0f), x_ref(NX, 0.0f), u(NU_CTRL, 0.0f);
    const float R_RING = y.get_float("ring_radius", 5.0f);
    constexpr float PI = 3.14159265359f;
    for (int a = 0; a < NUM_AGENTS; ++a) {
        float th = 2.0f * PI * (float)a / (float)NUM_AGENTS;
        x[a * 4 + 0]     = R_RING * std::cos(th);
        x[a * 4 + 1]     = R_RING * std::sin(th);
        x_ref[a * 4 + 0] = R_RING * std::cos(th + PI);
        x_ref[a * 4 + 1] = R_RING * std::sin(th + PI);
    }

    // Exact [A_bar, B_bar] column-norm diagonal preconditioner
    const float h2 = 0.5f * dt * dt;
    opts.scaling.assign(NX_BAR, 1.0f);
    for (int a = 0; a < NUM_AGENTS; ++a) {
        opts.scaling[a * 4 + 0] = 1.0f;
        opts.scaling[a * 4 + 1] = 1.0f;
        opts.scaling[a * 4 + 2] = std::sqrt(1.0f + dt * dt);
        opts.scaling[a * 4 + 3] = std::sqrt(1.0f + dt * dt);
        float eu = std::sqrt(2.0f + 2.0f * (h2 * h2 + dt * dt));
        opts.scaling[NX + a * 2 + 0] = eu;
        opts.scaling[NX + a * 2 + 1] = eu;
    }

    auto compute_pair_multipliers = [&](const std::vector<float>& xs, float* out) {
        int pair = 0;
        for (int a1 = 0; a1 < NUM_AGENTS; ++a1) {
            for (int a2 = a1 + 1; a2 < NUM_AGENTS; ++a2, ++pair) {
                float dx = xs[a1 * 4] - xs[a2 * 4], dy = xs[a1 * 4 + 1] - xs[a2 * 4 + 1];
                float n = std::sqrt(dx * dx + dy * dy);
                if (n > 1e-5f) { dx /= n; dy /= n; }
                out[3 * pair + 0] = dx;
                out[3 * pair + 1] = dy;
                out[3 * pair + 2] = 1.0f;
            }
        }
    };

    cuda_mpc::MPCSolver<Swarm10, SwarmCons10> solver(N);
    solver.set_constraint_params(params);
    solver.set_options(opts);
    solver.set_cost(cost);
    solver.set_reference(x_ref);

    // Seed initial trajectory with starting positions and unit separation normals
    std::vector<float> init_traj((size_t)(N + 1) * NX_BAR, 0.0f);
    std::vector<float> pm(3 * N_PAIRS, 0.0f);
    compute_pair_multipliers(x, pm.data());
    for (int k = 0; k <= N; ++k) {
        for (int i = 0; i < NX; ++i)          init_traj[k * NX_BAR + i] = x[i];
        for (int i = 0; i < 3 * N_PAIRS; ++i) init_traj[k * NX_BAR + NX + NU_CTRL + i] = pm[i];
    }
    solver.set_initial_trajectory(init_traj);

    const int steps = (args.max_steps > 0) ? args.max_steps : y.get_int("steps", 100);

    std::vector<double> solve_ms;
    sim::StatusCounts status;
    solve_ms.reserve(steps);
    struct StepRec { float t, min_sep, mean_err; double ms; int iters; float res; double sc, cc; };
    std::vector<StepRec> recs;
    recs.reserve(steps);
    std::vector<float> x_buf;
    x_buf.reserve((size_t)steps * NX);
    const int n_hpts = (N / 5) + 1;
    std::vector<float> pred_buf;
    pred_buf.reserve((size_t)steps * n_hpts * NUM_AGENTS * 2);

    double cum_cost = 0.0;
    float global_min_sep = 1e9f;
    Swarm10::Params mp{};

    std::vector<float> u_full(Swarm10::NU, 0.0f);
    for (int k = 0; k < steps; ++k) {
        for (int i = 0; i < NU_CTRL; ++i) u_full[i] = u[i];
        compute_pair_multipliers(x, u_full.data() + NU_CTRL);

        const auto t_start = std::chrono::high_resolution_clock::now();
        solver.solve(x, u_full, u); // u_full: controls + pair duals in, controls out (no allocation)
        const auto t_end = std::chrono::high_resolution_clock::now();
        const double cpu_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

        const auto& st = solver.last_stats();
        const auto plan = solver.trajectory(); // plan(k, i): entry i of node k
        solve_ms.push_back(cpu_ms);
        status.add(st);

        float min_sep = 1e9f;
        for (int a1 = 0; a1 < NUM_AGENTS; ++a1) {
            for (int a2 = a1 + 1; a2 < NUM_AGENTS; ++a2) {
                float d = std::hypot(x[a1 * 4] - x[a2 * 4], x[a1 * 4 + 1] - x[a2 * 4 + 1]);
                min_sep = std::min(min_sep, d);
            }
        }
        global_min_sep = std::min(global_min_sep, min_sep);

        float mean_err = 0.0f;
        double sc = 0.0;
        for (int a = 0; a < NUM_AGENTS; ++a) {
            mean_err += std::hypot(x[a * 4] - x_ref[a * 4], x[a * 4 + 1] - x_ref[a * 4 + 1]);
            for (int j = 0; j < 4; ++j) {
                double e = x[a * 4 + j] - x_ref[a * 4 + j];
                sc += Qa[j] * e * e;
            }
            for (int j = 0; j < 2; ++j) sc += Ra[j] * u[a * 2 + j] * u[a * 2 + j];
        }
        mean_err /= (float)NUM_AGENTS;
        cum_cost += sc * dt;

        recs.push_back({k * dt, min_sep, mean_err, cpu_ms, st.iters_total, st.residual, sc, cum_cost});
        x_buf.insert(x_buf.end(), x.begin(), x.end());
        for (int j = 0; j <= N; j += 5) {
            for (int a = 0; a < NUM_AGENTS; ++a) {
                pred_buf.push_back(plan.state(j)[a * 4 + 0]);
                pred_buf.push_back(plan.state(j)[a * 4 + 1]);
            }
        }

        sim::rk4_step<Swarm10>(x, u, dt, mp);
    }

    std::filesystem::create_directories(args.log_dir);
    std::ofstream log(args.log_dir + "/swarm_log.csv");
    log << "time,min_sep,mean_goal_err,solve_ms,freq_hz,iters_total,residual,stage_cost,cum_cost\n";
    for (const auto& r : recs) {
        const double freq_hz = (r.ms > 1e-6) ? (1000.0 / r.ms) : 0.0;
        log << std::fixed << std::setprecision(6)
            << r.t << "," << r.min_sep << "," << r.mean_err << ","
            << r.ms << "," << freq_hz << "," << r.iters << "," << r.res << ","
            << r.sc << "," << r.cc << "\n";
    }

    std::ofstream hlog(args.log_dir + "/swarm_state_log.csv");
    hlog << "time,freq_hz";
    for (int a = 0; a < NUM_AGENTS; ++a) hlog << ",x" << a << ",y" << a << ",vx" << a << ",vy" << a;
    for (int a = 0; a < NUM_AGENTS; ++a) hlog << ",ref_x" << a << ",ref_y" << a;
    for (int j = 0; j <= N; j += 5) {
        for (int a = 0; a < NUM_AGENTS; ++a) hlog << ",px" << a << "_" << j << ",py" << a << "_" << j;
    }
    hlog << "\n";
    for (int k = 0; k < steps; ++k) {
        const double freq_hz = (recs[k].ms > 1e-6) ? (1000.0 / recs[k].ms) : 0.0;
        hlog << std::fixed << std::setprecision(4) << recs[k].t << "," << freq_hz;
        const size_t xbase = (size_t)k * NX;
        for (int a = 0; a < NUM_AGENTS; ++a) {
            hlog << "," << x_buf[xbase + a * 4 + 0] << "," << x_buf[xbase + a * 4 + 1]
                 << "," << x_buf[xbase + a * 4 + 2] << "," << x_buf[xbase + a * 4 + 3];
        }
        for (int a = 0; a < NUM_AGENTS; ++a) hlog << "," << x_ref[a * 4 + 0] << "," << x_ref[a * 4 + 1];
        const size_t pbase = (size_t)k * n_hpts * NUM_AGENTS * 2;
        for (int h = 0; h < n_hpts * NUM_AGENTS; ++h) {
            hlog << "," << pred_buf[pbase + h * 2 + 0] << "," << pred_buf[pbase + h * 2 + 1];
        }
        hlog << "\n";
    }

    float final_err = 0.0f;
    for (int a = 0; a < NUM_AGENTS; ++a) {
        final_err += std::hypot(x[a * 4] - x_ref[a * 4], x[a * 4 + 1] - x_ref[a * 4 + 1]);
    }
    final_err /= (float)NUM_AGENTS;
    sim::print_summary("swarm", steps, solve_ms, status, solver.last_stats(), {final_err, global_min_sep}, cum_cost);
    std::cout << "[swarm] final_mean_goal_err=" << final_err << " m | global_min_agent_sep=" << global_min_sep << " m\n";
    return 0;
}

