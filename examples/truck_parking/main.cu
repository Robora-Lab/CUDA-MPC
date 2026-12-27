// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/BabakAkbari/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License with Citation Requirement (see LICENSE). Any public work that uses
// this code must cite: B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive
// Control," arXiv:2608.03051, 2026.
//
// Truck + Trailer Reversing into a Narrow Loading Bay, with OBCA Collision Avoidance
//
// Problem:     pull forward, then reverse a truck and its trailer into a bay between two rows of
//              parked trailers; both the trailer and the cab must stay clear of both rows.
// Model:       the truck model of truck_model.hpp with the cab's pose as three more states.
//              State   x = [x3, y3, theta3, beta3, beta2, v, x1, y1, theta1]  (NX = 9): the semitrailer's
//                      axle pose, articulation angles, speed, and the truck's rear-axle pose
//              Control u = [accel, steering_angle]  (NU = 2); the solver adds the 32 OBCA dual
//                                                   multipliers itself (hidden, >= 0)
// Cost:        quadratic tracking of the bay pose (Q, Q_terminal, R, Wdu in config.yaml).
// Constraints: box (steering, acceleration, speed and articulation limits in config.yaml) + one
//              OBCAConstraint per body (semitrailer: states 0..2, cab: states 6..8), each keeping at
//              least d_min from both rows. OBCA enforces the box itself, so the listed box only gives
//              the bounds.
// Scenario:    from above the bay, along the aisle, into the bay at (0, -7.6, pi/2); the scene can be
//              tilted (scene_rotation_deg). The summary reports the clearance each body kept.
// Usage:       ./build/examples/example_truck_parking [--config FILE] [--log-dir DIR] [--steps N]
//              python3 examples/truck_parking/animate.py   (renders media/truck_parking.gif from the logs)

#include <cuda_mpc/cuda_mpc.cuh>
#include "../common/simple_yaml.hpp"
#include "../common/sim_utils.hpp"
#include "../truck/truck_model.hpp"

#include <array>

namespace {

constexpr int N_OBS = 2;

// Bodies as drawn by the animation: the semitrailer's box around its axle (x3, y3) and the cab's
// box around the truck's rear axle
constexpr float TRAILER_FRONT = 5.6f, TRAILER_REAR = 1.4f, TRAILER_HALF_W = 0.9f;
constexpr float CAB_FRONT = 2.2f, CAB_REAR = 0.3f, CAB_HALF_W = 0.75f;

using Poly = std::array<std::array<float, 2>, 4>;

Poly body(float x, float y, float th, float front, float rear, float half_w) {
    const float c = std::cos(th), s = std::sin(th);
    const float pts[4][2] = {{front, half_w}, {front, -half_w}, {-rear, -half_w}, {-rear, half_w}};
    Poly p;
    for (int i = 0; i < 4; ++i) p[i] = {x + c * pts[i][0] - s * pts[i][1], y + s * pts[i][0] + c * pts[i][1]};
    return p;
}

Poly obstacle(const float* lo, const float* hi, float th) {
    const float cx = 0.5f * (lo[0] + hi[0]), cy = 0.5f * (lo[1] + hi[1]);
    const float hx = 0.5f * (hi[0] - lo[0]), hy = 0.5f * (hi[1] - lo[1]);
    return body(cx, cy, th, hx, hx, hy);
}

float seg_point_dist(const std::array<float, 2>& a, const std::array<float, 2>& b, const std::array<float, 2>& p) {
    const float dx = b[0] - a[0], dy = b[1] - a[1];
    const float t = std::clamp(((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy), 0.0f, 1.0f);
    return std::hypot(a[0] + t * dx - p[0], a[1] + t * dy - p[1]);
}

// Separating-axis test for two convex quadrilaterals
bool overlap(const Poly& a, const Poly& b) {
    for (const Poly* P : {&a, &b}) {
        for (int i = 0; i < 4; ++i) {
            const auto& p0 = (*P)[i];
            const auto& p1 = (*P)[(i + 1) % 4];
            const float nx = p0[1] - p1[1], ny = p1[0] - p0[0];
            float amin = 1e30f, amax = -1e30f, bmin = 1e30f, bmax = -1e30f;
            for (int k = 0; k < 4; ++k) {
                const float pa = a[k][0] * nx + a[k][1] * ny, pb = b[k][0] * nx + b[k][1] * ny;
                amin = std::min(amin, pa); amax = std::max(amax, pa);
                bmin = std::min(bmin, pb); bmax = std::max(bmax, pb);
            }
            if (amax < bmin || bmax < amin) return false;
        }
    }
    return true;
}

// Distance between two convex quadrilaterals (negative: they overlap)
float distance(const Poly& a, const Poly& b) {
    if (overlap(a, b)) return -1.0f;
    float d = 1e30f;
    for (int i = 0; i < 4; ++i)
        for (int k = 0; k < 4; ++k) {
            d = std::min(d, seg_point_dist(a[i], a[(i + 1) % 4], b[k]));
            d = std::min(d, seg_point_dist(b[i], b[(i + 1) % 4], a[k]));
        }
    return d;
}

} // namespace

// The truck model with the cab's pose as three more states: x = [x3, y3, theta3, beta3, beta2, v, x1, y1,
// theta1], (x1, y1, theta1) the truck's rear-axle pose. Its rate is the time derivative of the hitch
// geometry, cab = p3 + L3 e(theta3) + L2 e(theta2) - M1 e(theta1) with theta2 = theta3 + beta3 and
// theta1 = theta2 + beta2, so a plan that starts consistent stays consistent. Both bodies' poses being
// states, each gets an OBCAConstraint.
struct TruckCabModel {
    static constexpr int  NX = 9;
    static constexpr int  NU = 2;
    static constexpr bool EXACT_RK4_JACOBIAN = true;
    using Params = TruckModel::Params;

    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params& p) {
        TruckModel::dynamics(x, u, dx, p);
        const float th3 = x[2], th2 = th3 + x[3], th1 = th2 + x[4];
        const float w3 = dx[2], w2 = w3 + dx[3], w1 = w2 + dx[4];
        dx[6] = dx[0] - p.L3 * w3 * sinf(th3) - p.L2 * w2 * sinf(th2) + p.M1 * w1 * sinf(th1);
        dx[7] = dx[1] + p.L3 * w3 * cosf(th3) + p.L2 * w2 * cosf(th2) - p.M1 * w1 * cosf(th1);
        dx[8] = w1;
    }
    __host__ __device__ static void jacobian(const float* x, const float* u, float* Jx, float* Ju, const Params& p) {
        cuda_mpc::finite_diff_jacobian<TruckCabModel>(x, u, Jx, Ju, p);
    }

    // The cab's pose (x1, y1, theta1) for the truck state x (the first 6 entries)
    static void cab_pose(const float* x, const Params& p, float* pose) {
        const float th2 = x[2] + x[3], th1 = th2 + x[4];
        pose[0] = x[0] + p.L3 * std::cos(x[2]) + p.L2 * std::cos(th2) - p.M1 * std::cos(th1);
        pose[1] = x[1] + p.L3 * std::sin(x[2]) + p.L2 * std::sin(th2) - p.M1 * std::sin(th1);
        pose[2] = th1;
    }
};

// Box bounds and collision avoidance for both bodies: the semitrailer's pose is states 0..2, the cab's
// states 6..8 (OBCA enforces the box itself, so the listed box adds no projection of its own: it only
// gives the bounds)
using Limits       = cuda_mpc::BoxSet<TruckCabModel>;
using TrailerClear = cuda_mpc::OBCAConstraint<TruckCabModel, N_OBS, 0, 1, 2>;
using CabClear     = cuda_mpc::OBCAConstraint<TruckCabModel, N_OBS, 6, 7, 8>;
using Constraint   = cuda_mpc::CompositeConstraint<TruckCabModel, Limits, TrailerClear, CabClear>;

int main(int argc, char** argv) {
    auto args = sim::parse_args(argc, argv, "examples/truck_parking/config.yaml", "logs/truck_parking");
    sim::SimpleYaml y;
    y.load(args.config_path);

    const int   N    = y.get_int("N", 600);
    const float dt   = y.get_float("dt", 0.1f);
    auto Q_s  = y.get_float_vec("Q", {1.0f, 1.0f, 50.0f, 50.0f, 50.0f, 0.1f});
    auto QT_s = y.get_float_vec("Q_terminal", {100.0f, 100.0f, 1000.0f, 500.0f, 500.0f, 1.0f});
    Q_s.resize(9, 0.0f); QT_s.resize(9, 0.0f); // no cost on the cab's pose: it follows from the rest
    const auto  R_s  = y.get_float_vec("R", {50.0f, 50.0f});
    const auto  Wdu  = y.get_float_vec("Wdu", {0.0f, 50.0f});

    cuda_mpc::SolverOptions opts;
    opts.sqp_iterations  = y.get_int("sqp_iterations", 30);
    opts.admm_iterations = y.get_int("admm_iterations", 250);
    opts.dt              = dt;
    opts.exit_tol        = y.get_float("exit_tol", 0.0001f);
    opts.rel_tol         = y.get_float("rel_tol", 0.0001f);
    opts.sqp_tol         = y.get_float("sqp_tol", 0.0f);
    opts.initial_guess   = cuda_mpc::InitialGuess::HoldState;
    // ADMM penalty per state (9) and input (2), like car_parking; rho_u[0] is also the hidden OBCA duals' rho
    opts.rho_x           = y.get_float_vec_sized("rho_x", 9, 4000.0f);
    opts.rho_u           = y.get_float_vec_sized("rho_u", 2, 3000.0f);

    cuda_mpc::Cost cost;
    cost.Q = Q_s; cost.Q_terminal = QT_s; cost.R = R_s; cost.Wdu = Wdu;

    constexpr float DEG2RAD = 3.14159265359f / 180.0f;
    const float beta3_max = y.get_float("beta3_max_deg", 45.0f) * DEG2RAD; // drawbar-trailer angle at the dolly
    const float beta2_max = y.get_float("beta2_max_deg", 20.0f) * DEG2RAD; // truck-drawbar angle at the hitch
    const float v_max     = y.get_float("v_max", 1.5f);
    const float accel_max = y.get_float("accel_max", 1.0f);
    const float steer_max = y.get_float("steer_max_deg", 45.0f) * DEG2RAD;
    Constraint::Params params{};
    auto& box = params.get<Limits>();
    box.set_x_min({-1e7f, -1e7f, -1e7f, -beta3_max, -beta2_max, -v_max, -1e7f, -1e7f, -1e7f});
    box.set_x_max({ 1e7f,  1e7f,  1e7f,  beta3_max,  beta2_max,  v_max,  1e7f,  1e7f,  1e7f});
    box.set_u_min({-accel_max, -steer_max});
    box.set_u_max({ accel_max,  steer_max});

    // Rows of parked trailers on both sides of the bay, as [x0, y0, x1, y1] corners
    auto obs_min = y.get_float_vec("obs_min", {-7.0f, -9.5f, 1.5f, -9.5f});
    auto obs_max = y.get_float_vec("obs_max", {-1.5f, -2.5f, 12.0f, -2.5f});
    if ((int)obs_min.size() != 2 * N_OBS || (int)obs_max.size() != 2 * N_OBS) {
        std::cerr << "obs_min and obs_max need " << 2 * N_OBS << " values each\n";
        return 1;
    }
    // The scene (both rows and the target) turns counter-clockwise by scene_rotation_deg about the origin:
    // each row's center moves, and the row itself turns by the same angle about that center
    const float rot = y.get_float("scene_rotation_deg", 15.0f) * DEG2RAD;
    const float cr = std::cos(rot), sr = std::sin(rot);
    for (int m = 0; m < N_OBS; ++m) {
        const float cx = 0.5f * (obs_min[2 * m] + obs_max[2 * m]), cy = 0.5f * (obs_min[2 * m + 1] + obs_max[2 * m + 1]);
        const float dx = cr * cx - sr * cy - cx, dy = sr * cx + cr * cy - cy;
        obs_min[2 * m] += dx; obs_max[2 * m] += dx; obs_min[2 * m + 1] += dy; obs_max[2 * m + 1] += dy;
    }
    const float d_min  = y.get_float("d_min", 0.20f);
    auto& trailer_obca = params.get<TrailerClear>();
    auto& cab_obca     = params.get<CabClear>();
    for (int i = 0; i < 2 * N_OBS; ++i) {
        trailer_obca.obs_min[i] = cab_obca.obs_min[i] = obs_min[i];
        trailer_obca.obs_max[i] = cab_obca.obs_max[i] = obs_max[i];
    }
    for (int m = 0; m < N_OBS; ++m) trailer_obca.obs_theta[m] = cab_obca.obs_theta[m] = rot;
    trailer_obca.ego_g[0] = TRAILER_FRONT; trailer_obca.ego_g[1] = TRAILER_REAR; // around the semitrailer's axle
    trailer_obca.ego_g[2] = trailer_obca.ego_g[3] = TRAILER_HALF_W;
    cab_obca.ego_g[0] = CAB_FRONT; cab_obca.ego_g[1] = CAB_REAR;                 // around the truck's rear axle
    cab_obca.ego_g[2] = cab_obca.ego_g[3] = CAB_HALF_W;
    trailer_obca.d_min = cab_obca.d_min = d_min;

    TruckModel::Params mp{};
    cuda_mpc::MPCSolver<TruckCabModel, Constraint> solver(N);
    solver.set_model_params(mp);
    solver.set_constraint_params(params);
    solver.set_options(opts);
    solver.set_cost(cost);

    std::vector<float> x_ref = y.get_float_vec("target", {0.0f, -7.6f, 1.5707963f, 0.0f, 0.0f, 0.0f});
    x_ref.resize(9);
    {   // the target turns with the scene
        const float tx = x_ref[0], ty = x_ref[1];
        x_ref[0] = cr * tx - sr * ty; x_ref[1] = sr * tx + cr * ty; x_ref[2] += rot;
    }
    TruckCabModel::cab_pose(x_ref.data(), mp, &x_ref[6]);
    solver.set_reference(x_ref);

    std::vector<float> x = y.get_float_vec("start", {0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f}); // the truck's state
    std::vector<float> xs(9);                                                               // with the cab's pose
    std::vector<float> u = {0.0f, 0.0f};
    const int steps = (args.max_steps > 0) ? args.max_steps : y.get_int("steps", 400);

    std::array<Poly, N_OBS> obs;
    for (int i = 0; i < N_OBS; ++i) obs[i] = obstacle(&obs_min[2 * i], &obs_max[2 * i], rot);

    std::vector<double> solve_ms;
    sim::StatusCounts status;
    solve_ms.reserve(steps);
    struct StepRec { float t, x[6], u[2]; double ms; int iters; float res; double sc, cc; float clr_trailer, clr_cab; };
    std::vector<StepRec> recs;
    recs.reserve(steps);
    std::vector<float> pred_buf;
    pred_buf.reserve((size_t)steps * (N + 1) * 8);

    double cum_cost = 0.0;
    float min_clr_trailer = 1e9f, min_clr_cab = 1e9f;
    std::vector<float> u_next; // new controls from solve (filled without allocating after the first step)
    for (int k = 0; k < steps; ++k) {
        const auto t_start = std::chrono::high_resolution_clock::now();
        std::copy(x.begin(), x.end(), xs.begin());
        TruckCabModel::cab_pose(x.data(), mp, &xs[6]); // measured cab pose
        solver.solve(xs, u, u_next);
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

        // Clearance of the semitrailer and of the cab from the obstacles
        const float th2 = x[2] + x[3], th_truck = th2 + x[4];
        const float hx = x[0] + mp.L3 * std::cos(x[2]) + mp.L2 * std::cos(th2);
        const float hy = x[1] + mp.L3 * std::sin(x[2]) + mp.L2 * std::sin(th2);
        const float ax = hx - mp.M1 * std::cos(th_truck), ay = hy - mp.M1 * std::sin(th_truck);
        const Poly trailer = body(x[0], x[1], x[2], TRAILER_FRONT, TRAILER_REAR, TRAILER_HALF_W);
        const Poly cab     = body(ax, ay, th_truck, CAB_FRONT, CAB_REAR, CAB_HALF_W);
        float clr_trailer = 1e9f, clr_cab = 1e9f;
        for (const Poly& o : obs) {
            clr_trailer = std::min(clr_trailer, distance(trailer, o));
            clr_cab     = std::min(clr_cab, distance(cab, o));
        }
        min_clr_trailer = std::min(min_clr_trailer, clr_trailer);
        min_clr_cab     = std::min(min_clr_cab, clr_cab);

        recs.push_back({k * dt, {x[0], x[1], x[2], x[3], x[4], x[5]}, {u[0], u[1]}, cpu_ms, st.iters_total,
                        st.residual, sc, cum_cost, clr_trailer, clr_cab});
        for (int j = 0; j < plan.rows(); ++j) { // the truck's states and the inputs of each node
            pred_buf.insert(pred_buf.end(), plan.state(j), plan.state(j) + 6);
            pred_buf.insert(pred_buf.end(), plan.input(j), plan.input(j) + 2);
        }

        sim::rk4_step<TruckModel>(x, u, dt, mp);
    }

    std::filesystem::create_directories(args.log_dir);
    std::ofstream log(args.log_dir + "/truck_parking_log.csv");
    log << "time,x3,y3,theta3,beta3,beta2,v,a,delta,solve_ms,freq_hz,iters_total,residual,stage_cost,cum_cost,"
           "clearance_trailer,clearance_cab\n";
    for (const auto& r : recs) {
        double fhz = (r.ms > 1e-6) ? (1000.0 / r.ms) : 0.0;
        log << std::fixed << std::setprecision(6)
            << r.t << "," << r.x[0] << "," << r.x[1] << "," << r.x[2] << ","
            << r.x[3] << "," << r.x[4] << "," << r.x[5] << "," << r.u[0] << "," << r.u[1] << ","
            << r.ms << "," << fhz << "," << r.iters << "," << r.res << ","
            << r.sc << "," << r.cc << "," << r.clr_trailer << "," << r.clr_cab << "\n";
    }

    std::ofstream hlog(args.log_dir + "/truck_parking_horizon_log.csv");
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

    sim::print_summary("truck_parking", steps, solve_ms, status, solver.last_stats(), x, cum_cost);
    std::cout << "[truck_parking] min clearance: semitrailer " << std::fixed << std::setprecision(3)
              << min_clr_trailer << " m, cab " << min_clr_cab << " m (d_min " << d_min << ")\n";
    return 0;
}
