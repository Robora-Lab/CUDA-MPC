// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/BabakAkbari/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License with Citation Requirement (see LICENSE). Any public work that uses
// this code must cite: B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive
// Control," arXiv:2608.03051, 2026.
//
// 3D Rocket Powered-Descent Soft Landing
//
// Problem:     land a rocket softly on the pad, from an offset approach, while respecting the
//              glideslope, thrust and speed limits.
// Model:       3D point mass under gravity with a thrust-per-mass input.
//              State   x = [px, py, pz, vx, vy, vz]  (NX = 6)
//              Control u = [Tx, Ty, Tz]              (NU = 3)
// Cost:        quadratic tracking of the pad at rest (Q, Q_terminal, R in config.yaml).
//              Settings, limits and start match python/examples/rocket_landing_py.py.
// Constraints: five convex sets composed in one CompositeConstraint (limits in config.yaml):
//                1. BoxSet             altitude floor pz >= 0, thrust_min_z <= Tz <= thrust_max,
//                                      loose position, velocity and lateral-thrust bounds
//                2. SecondOrderConeSet glideslope funnel  ||(px, py)||_2 <= tan(55 deg) pz
//                3. SecondOrderConeSet thrust tilt cone   ||(Tx, Ty)||_2 <= tan(tilt_max) Tz
//                4. L2BallSet          maximum thrust     ||(Tx, Ty, Tz)||_2 <= thrust_max
//                5. L2BallSet          maximum speed      ||(vx, vy, vz)||_2 <= v_max
//              Both cones act on entries of z, so SecondOrderConeSet projects them in closed form with
//              no extra variables; for a cone on general combinations, ||A x + b||_2 <= c^T x + d, use
//              AffineSecondOrderConeSet, whose slacks the solver adds itself. Each constraint is named
//              by a struct derived from it, so cp.get<Name>() finds its parameters in any list order.
// Scenario:    from (35, -25, 60) m, moving at (-4, 3, -8) m/s, to the pad at the origin.
// Usage:       ./build/examples/example_rocket [--config FILE] [--log-dir DIR] [--steps N]
//              python3 examples/rocket/animate.py   (renders media/rocket.gif from the logs)

#include <cuda_mpc/cuda_mpc.cuh>
#include "../common/simple_yaml.hpp"
#include "../common/sim_utils.hpp"

struct RocketModel {
    static constexpr int NX = 6;
    static constexpr int NU = 3;

    struct Params {
        float g  = 9.81f;
        float cd = 0.005f; // quadratic aerodynamic drag coefficient
    };

    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params& p) {
        const float vx = x[3], vy = x[4], vz = x[5];
        const float speed = sqrtf(vx * vx + vy * vy + vz * vz + 1e-8f);
        dx[0] = vx;
        dx[1] = vy;
        dx[2] = vz;
        dx[3] = u[0] - p.cd * speed * vx;
        dx[4] = u[1] - p.cd * speed * vy;
        dx[5] = u[2] - p.g - p.cd * speed * vz;
    }

    __host__ __device__ static void jacobian(const float* x, const float* /*u*/, float* Jx, float* Ju, const Params& p) {
        for (int i = 0; i < NX * NX; ++i) Jx[i] = 0.0f;
        for (int i = 0; i < NX * NU; ++i) Ju[i] = 0.0f;

        Jx[0 * NX + 3] = 1.0f;
        Jx[1 * NX + 4] = 1.0f;
        Jx[2 * NX + 5] = 1.0f;

        const float v[3] = {x[3], x[4], x[5]};
        const float speed = sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + 1e-8f);
        const float inv_s = 1.0f / speed;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                float d = (r == c) ? speed : 0.0f;
                Jx[(3 + r) * NX + (3 + c)] = -p.cd * (d + v[r] * v[c] * inv_s);
            }
            Ju[(3 + r) * NU + r] = 1.0f;
        }
    }
};

constexpr int NX_BAR = RocketModel::NX + RocketModel::NU; // 9

// Compose 5 constraints cleanly in one declaration (Box + 2 Second-Order Cones + 2 L2 Balls).
// Each constraint gets a name, a struct derived from it, so cp.get<Name>() finds its parameters
// whatever the list order (also when two constraints are of the same kind).
struct Glideslope : cuda_mpc::SecondOrderConeSet<RocketModel, 2, 0, 1> {}; // ||(px, py)|| <= slope * pz
struct TiltCone   : cuda_mpc::SecondOrderConeSet<RocketModel, 8, 6, 7> {}; // ||(Tx, Ty)|| <= slope * Tz
struct MaxThrust  : cuda_mpc::L2BallSet<RocketModel, 6, 7, 8> {};      // ||(Tx, Ty, Tz)||_2 <= T_max
struct MaxSpeed   : cuda_mpc::L2BallSet<RocketModel, 3, 4, 5> {};      // ||(vx, vy, vz)||_2 <= v_max
using RocketConstraints = cuda_mpc::CompositeConstraint<
    RocketModel,
    cuda_mpc::BoxSet<RocketModel>, // pz >= 0, thrust_min_z <= Tz <= thrust_max
    Glideslope, TiltCone, MaxThrust, MaxSpeed>;

int main(int argc, char** argv) {
    auto args = sim::parse_args(argc, argv, "examples/rocket/config.yaml", "logs/rocket");
    sim::SimpleYaml y;
    y.load(args.config_path);

    constexpr float DEG2RAD = 3.14159265359f / 180.0f;
    const int   N    = y.get_int("N", 100);
    const float dt   = y.get_float("dt", 0.1f);
    const auto  Q_s  = y.get_float_vec("Q", {10.0f, 10.0f, 10.0f, 1.0f, 1.0f, 1.0f});
    const auto  QT_s = y.get_float_vec("Q_terminal", {200.0f, 200.0f, 200.0f, 50.0f, 50.0f, 50.0f});
    const auto  R_s  = y.get_float_vec("R", {0.2f, 0.2f, 0.2f});

    const float gs_deg    = y.get_float("glideslope_deg", 55.0f);
    const float tilt_deg  = y.get_float("tilt_max_deg", 25.0f);
    const float t_min_z   = y.get_float("thrust_min_z", 3.0f);
    const float t_max     = y.get_float("thrust_max", 16.0f);
    const float v_max     = y.get_float("v_max", 18.0f);
    const float p_box     = y.get_float("pos_max", 200.0f);
    const float v_box     = y.get_float("vel_max", 30.0f);
    const float txy_box   = y.get_float("thrust_xy_max", 20.0f);

    cuda_mpc::SolverOptions opts;
    opts.sqp_iterations  = y.get_int("sqp_iterations", 3);
    opts.admm_iterations = y.get_int("admm_iterations", 250);
    opts.dt              = dt;
    opts.exit_tol        = y.get_float("exit_tol", 1e-4f);
    opts.rel_tol         = y.get_float("rel_tol", 1e-4f);
    opts.sqp_tol         = y.get_float("sqp_tol", 0.0f);
    opts.rho_x           = y.get_float_vec("rho_x", {40.0f, 40.0f, 40.0f, 25.0f, 25.0f, 25.0f});
    opts.rho_u           = y.get_float_vec("rho_u", {25.0f, 25.0f, 25.0f});

    cuda_mpc::Cost cost;
    cost.Q = Q_s; cost.Q_terminal = QT_s; cost.R = R_s;

    // Composite constraint parameters
    RocketConstraints::Params cp{};
    auto& box = cp.get<cuda_mpc::BoxSet<RocketModel>>();
    box.set_x_min({-p_box, -p_box, 0.0f, -v_box, -v_box, -v_box}); // altitude pz >= 0
    box.set_x_max({ p_box,  p_box, p_box, v_box, v_box, v_box});
    box.set_u_min({-txy_box, -txy_box, t_min_z});                 // minimum vertical thrust
    box.set_u_max({ txy_box,  txy_box, t_max});                   // maximum vertical thrust
    cp.get<Glideslope>().slope = std::tan(gs_deg * DEG2RAD);   // glideslope half-angle
    cp.get<TiltCone>().slope   = std::tan(tilt_deg * DEG2RAD); // thrust tilt half-angle
    cp.get<MaxThrust>().radius = t_max;
    cp.get<MaxSpeed>().radius  = v_max;

    RocketModel::Params mp{};
    cuda_mpc::MPCSolver<RocketModel, RocketConstraints> solver(N);
    solver.set_model_params(mp);
    solver.set_constraint_params(cp);
    solver.set_options(opts);
    solver.set_cost(cost);

    // Pinpoint soft-landing reference (pad at origin, hover thrust = [0, 0, g])
    const std::vector<float> u_ref = {0.0f, 0.0f, mp.g};
    solver.set_reference(std::vector<float>(6, 0.0f), u_ref);

    // Initial state: elevated lateral offset, moving toward the pad and descending
    std::vector<float> x = y.get_float_vec("start", {35.0f, -25.0f, 60.0f, -4.0f, 3.0f, -8.0f});
    std::vector<float> u = {0.0f, 0.0f, mp.g};

    const int steps = (args.max_steps > 0) ? args.max_steps : y.get_int("steps", 120);
    std::vector<double> solve_ms;
    sim::StatusCounts status;
    solve_ms.reserve(steps);
    struct StepRec {
        float t, x[6], u[3];
        double ms; int iters; float res; double sc, cc;
    };
    std::vector<StepRec> recs;
    recs.reserve(steps);
    std::vector<float> pred_buf;
    pred_buf.reserve((size_t)steps * (N + 1) * NX_BAR);

    double cum_cost = 0.0;
    float max_tilt_deg = 0.0f, max_thrust = 0.0f, max_speed = 0.0f, max_gs_deg = 0.0f;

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
        for (int i = 0; i < 6; ++i) sc += Q_s[i] * x[i] * x[i];
        for (int i = 0; i < 3; ++i) { double e = u[i] - u_ref[i]; sc += R_s[i] * e * e; }
        cum_cost += sc * dt;

        const float thrust_norm = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
        const float tilt = std::atan2(std::hypot(u[0], u[1]), std::max(u[2], 1e-6f)) / DEG2RAD;
        const float speed = std::sqrt(x[3] * x[3] + x[4] * x[4] + x[5] * x[5]);
        const float gs = (x[2] > 0.5f) ? (std::atan2(std::hypot(x[0], x[1]), x[2]) / DEG2RAD) : 0.0f;
        max_tilt_deg = std::max(max_tilt_deg, tilt);
        max_thrust   = std::max(max_thrust, thrust_norm);
        max_speed    = std::max(max_speed, speed);
        max_gs_deg   = std::max(max_gs_deg, gs);

        recs.push_back({
            k * dt, {x[0], x[1], x[2], x[3], x[4], x[5]}, {u[0], u[1], u[2]},
            cpu_ms, st.iters_total, st.residual, sc, cum_cost
        });
        pred_buf.insert(pred_buf.end(), plan.data(), plan.data() + plan.rows() * plan.cols());

        sim::rk4_step<RocketModel>(x, u, dt, mp);
    }

    std::filesystem::create_directories(args.log_dir);
    std::ofstream log(args.log_dir + "/rocket_log.csv");
    log << "time,px,py,pz,vx,vy,vz,Tx,Ty,Tz,solve_ms,freq_hz,iters_total,residual,stage_cost,cum_cost\n";
    for (const auto& r : recs) {
        const double fhz = (r.ms > 1e-6) ? (1000.0 / r.ms) : 0.0;
        log << std::fixed << std::setprecision(6)
            << r.t << "," << r.x[0] << "," << r.x[1] << "," << r.x[2] << ","
            << r.x[3] << "," << r.x[4] << "," << r.x[5] << ","
            << r.u[0] << "," << r.u[1] << "," << r.u[2] << ","
            << r.ms << "," << fhz << "," << r.iters << "," << r.res << ","
            << r.sc << "," << r.cc << "\n";
    }

    std::ofstream hlog(args.log_dir + "/rocket_horizon_log.csv");
    hlog << "time";
    for (int j = 0; j <= N; ++j) {
        hlog << ",px_" << j << ",py_" << j << ",pz_" << j
             << ",Tx_" << j << ",Ty_" << j << ",Tz_" << j;
    }
    hlog << "\n";
    for (int k = 0; k < steps; ++k) {
        hlog << std::fixed << std::setprecision(4) << recs[k].t;
        const size_t base = (size_t)k * (N + 1) * NX_BAR;
        for (int j = 0; j <= N; ++j) {
            const size_t b = base + j * NX_BAR;
            hlog << "," << pred_buf[b + 0] << "," << pred_buf[b + 1] << "," << pred_buf[b + 2]
                 << "," << pred_buf[b + 6] << "," << pred_buf[b + 7] << "," << pred_buf[b + 8];
        }
        hlog << "\n";
    }

    sim::print_summary("rocket", steps, solve_ms, status, solver.last_stats(), x, cum_cost);
    std::cout << "[rocket] max_tilt=" << max_tilt_deg << " deg (lim " << tilt_deg
              << ") | max_gs=" << max_gs_deg << " deg (lim " << gs_deg
              << ") | max_thrust=" << max_thrust << " m/s^2 (lim " << t_max
              << ") | max_speed=" << max_speed << " m/s (lim " << v_max << ")\n";
    return 0;
}

