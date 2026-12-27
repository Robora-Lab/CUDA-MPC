// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/BabakAkbari/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License with Citation Requirement (see LICENSE). Any public work that uses
// this code must cite: B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive
// Control," arXiv:2608.03051, 2026.
//
// 3D Quadrotor with a Suspended Pendulum (Quaternion Manifold)
//
// Problem:     stabilize a quadrotor balancing an inverted pendulum on top, from a tilted pole back to
//              hover with the pole upright.
// Model:       rigid-body quadrotor with a unit-quaternion attitude (kept on the manifold by a state
//              projection) and a pendulum whose tip position (rx, ry) is relative to the vehicle.
//              State   x = [px,py,pz, qw,qx,qy,qz, vx,vy,vz, wx,wy,wz, rx,ry, vpx,vpy]  (NX = 17)
//              Control u = [thrust, tau_x, tau_y, tau_z]                              (NU = 4)
// Cost:        quadratic tracking of hover at the origin, thrust = g (Q, Q_terminal, R, Wdu in config.yaml).
// Constraints: none.
// Scenario:    starts at hover with the pole displaced to (rx, ry) = (0.149, 0.149) m.
// Usage:       ./build/examples/example_quadpend [--config FILE] [--log-dir DIR] [--steps N]
//              python3 examples/quadpend/animate.py   (renders media/quadpend.gif from the logs)

#include <cuda_mpc/cuda_mpc.cuh>
#include "../common/simple_yaml.hpp"
#include "../common/sim_utils.hpp"

struct QuadPendModel {
    static constexpr int  NX = 17;
    static constexpr int  NU = 4;
    static constexpr bool HAS_STATE_PROJECTION = true;

    struct Params {
        float Jx = 0.029125f;
        float Jy = 0.029125f;
        float Jz = 0.055225f;
        float L  = 0.5f;
        float g  = 9.8066f;
        float damping = 0.0f;
    };

    __host__ __device__ static void project_state(float* x, const Params& /*p*/) {
        float n = sqrtf(x[3] * x[3] + x[4] * x[4] + x[5] * x[5] + x[6] * x[6]);
        if (n > 1e-6f) {
            x[3] /= n; x[4] /= n; x[5] /= n; x[6] /= n;
        }
    }

    __host__ __device__ static void project_jacobian(const float* x, float* P, const Params& /*p*/) {
        for (int i = 0; i < NX * NX; ++i) P[i] = 0.0f;
        for (int i = 0; i < NX; ++i) P[i * NX + i] = 1.0f;
        const float n = sqrtf(x[3] * x[3] + x[4] * x[4] + x[5] * x[5] + x[6] * x[6]);
        if (n > 1e-6f) {
            const float inv_n = 1.0f / n;
            const float q[4] = {x[3] * inv_n, x[4] * inv_n, x[5] * inv_n, x[6] * inv_n};
            for (int r = 0; r < 4; ++r) {
                for (int c = 0; c < 4; ++c) {
                    P[(3 + r) * NX + (3 + c)] = ((r == c ? 1.0f : 0.0f) - q[r] * q[c]) * inv_n;
                }
            }
        }
    }

    __host__ __device__ static void dynamics(const float* x, const float* u, float* f, const Params& p) {
        const float qw = x[3], qx = x[4], qy = x[5], qz = x[6];
        const float vx = x[7], vy = x[8], vz = x[9];
        const float wx = x[10], wy = x[11], wz = x[12];
        float rx = x[13], ry = x[14];
        const float vpx = x[15], vpy = x[16];
        const float thrust = u[0];

        f[0] = vx; f[1] = vy; f[2] = vz;
        f[3] = 0.5f * (-qx * wx - qy * wy - qz * wz);
        f[4] = 0.5f * ( qw * wx + qy * wz - qz * wy);
        f[5] = 0.5f * ( qw * wy - qx * wz + qz * wx);
        f[6] = 0.5f * ( qw * wz + qx * wy - qy * wx);

        const float dot_vx = -2.0f * (qx * qz + qy * qw) * thrust;
        const float dot_vy = -2.0f * (qy * qz - qx * qw) * thrust;
        const float dot_vz = -(1.0f - 2.0f * (qx * qx + qy * qy)) * thrust + p.g;

        f[7]  = dot_vx;
        f[8]  = dot_vy;
        f[9]  = dot_vz;
        f[10] = (u[1] - (wy * wz * (p.Jz - p.Jy))) / p.Jx;
        f[11] = (u[2] - (wx * wz * (p.Jx - p.Jz))) / p.Jy;
        f[12] = (u[3] - (wx * wy * (p.Jy - p.Jx))) / p.Jz;

        const float L2 = p.L * p.L;
        float r_norm2 = rx * rx + ry * ry;
        const float max_r2 = L2 * 0.95f;
        if (r_norm2 > max_r2) {
            float scale = sqrtf(max_r2 / r_norm2);
            rx *= scale; ry *= scale; r_norm2 = max_r2;
        }
        const float zp2 = fmaxf(1e-6f, L2 - r_norm2);
        const float zp  = sqrtf(zp2);
        const float vp_norm2  = vpx * vpx + vpy * vpy;
        const float rp_dot_vp = rx * vpx + ry * vpy;
        const float gamma     = zp * (p.g - dot_vz) - vp_norm2 - (rp_dot_vp * rp_dot_vp) / zp2;

        f[13] = vpx;
        f[14] = vpy;
        f[15] = -(1.0f - (rx * rx) / L2) * dot_vx + (rx * ry / L2) * dot_vy + (gamma / L2) * rx - p.damping * vpx;
        f[16] =  (rx * ry / L2) * dot_vx - (1.0f - (ry * ry) / L2) * dot_vy + (gamma / L2) * ry - p.damping * vpy;
    }

    __host__ __device__ static void jacobian(const float* x, const float* u, float* Jx, float* Ju, const Params& p) {
        for (int i = 0; i < NX * NX; ++i) Jx[i] = 0.0f;
        for (int i = 0; i < NX * NU; ++i) Ju[i] = 0.0f;

        const float qw = x[3], qx = x[4], qy = x[5], qz = x[6];
        const float wx = x[10], wy = x[11], wz = x[12];
        float rx = x[13], ry = x[14];
        const float vpx = x[15], vpy = x[16];
        const float thrust = u[0];

        Jx[0 * NX + 7] = 1.0f; Jx[1 * NX + 8] = 1.0f; Jx[2 * NX + 9] = 1.0f;

        Jx[3 * NX + 4]  = -wx * 0.5f; Jx[3 * NX + 5]  = -wy * 0.5f; Jx[3 * NX + 6]  = -wz * 0.5f;
        Jx[3 * NX + 10] = -qx * 0.5f; Jx[3 * NX + 11] = -qy * 0.5f; Jx[3 * NX + 12] = -qz * 0.5f;

        Jx[4 * NX + 3]  =  wx * 0.5f; Jx[4 * NX + 6]  = -wy * 0.5f; Jx[4 * NX + 5]  =  wz * 0.5f;
        Jx[4 * NX + 10] =  qw * 0.5f; Jx[4 * NX + 12] =  qy * 0.5f; Jx[4 * NX + 11] = -qz * 0.5f;

        Jx[5 * NX + 3]  =  wy * 0.5f; Jx[5 * NX + 6]  =  wx * 0.5f; Jx[5 * NX + 4]  = -wz * 0.5f;
        Jx[5 * NX + 11] =  qw * 0.5f; Jx[5 * NX + 12] = -qx * 0.5f; Jx[5 * NX + 10] =  qz * 0.5f;

        Jx[6 * NX + 3]  =  wz * 0.5f; Jx[6 * NX + 5]  = -wx * 0.5f; Jx[6 * NX + 4]  =  wy * 0.5f;
        Jx[6 * NX + 12] =  qw * 0.5f; Jx[6 * NX + 11] =  qx * 0.5f; Jx[6 * NX + 10] = -qy * 0.5f;

        Jx[7 * NX + 3] = -2 * thrust * qy; Jx[7 * NX + 4] = -2 * thrust * qz; Jx[7 * NX + 5] = -2 * thrust * qw; Jx[7 * NX + 6] = -2 * thrust * qx;
        Jx[8 * NX + 3] =  2 * thrust * qx; Jx[8 * NX + 4] =  2 * thrust * qw; Jx[8 * NX + 5] = -2 * thrust * qz; Jx[8 * NX + 6] = -2 * thrust * qy;
        Jx[9 * NX + 3] = -2 * thrust * qw; Jx[9 * NX + 4] =  2 * thrust * qx; Jx[9 * NX + 5] =  2 * thrust * qy; Jx[9 * NX + 6] = -2 * thrust * qz;

        Jx[10 * NX + 11] = ((p.Jy - p.Jz) * wz) / p.Jx; Jx[10 * NX + 12] = ((p.Jy - p.Jz) * wy) / p.Jx;
        Jx[11 * NX + 10] = ((p.Jz - p.Jx) * wz) / p.Jy; Jx[11 * NX + 12] = ((p.Jz - p.Jx) * wx) / p.Jy;
        Jx[12 * NX + 10] = ((p.Jx - p.Jy) * wy) / p.Jz; Jx[12 * NX + 11] = ((p.Jx - p.Jy) * wx) / p.Jz;

        Ju[7 * NU + 0]  = -2 * (qw * qy + qx * qz);
        Ju[8 * NU + 0]  = -2 * (qy * qz - qw * qx);
        Ju[9 * NU + 0]  = -(1 - 2 * (qx * qx + qy * qy));
        Ju[10 * NU + 1] = 1.0f / p.Jx;
        Ju[11 * NU + 2] = 1.0f / p.Jy;
        Ju[12 * NU + 3] = 1.0f / p.Jz;

        Jx[13 * NX + 15] = 1.0f; Jx[14 * NX + 16] = 1.0f;

        const float L2 = p.L * p.L;
        float r_norm2 = rx * rx + ry * ry;
        const float max_r2 = L2 * 0.95f;
        if (r_norm2 > max_r2) {
            float scale = sqrtf(max_r2 / r_norm2);
            rx *= scale; ry *= scale; r_norm2 = max_r2;
        }
        const float zp2 = fmaxf(1e-6f, L2 - r_norm2);
        const float zp  = sqrtf(zp2);

        const float dot_vx = -2.0f * (qx * qz + qy * qw) * thrust;
        const float dot_vy = -2.0f * (qy * qz - qx * qw) * thrust;
        const float dot_vz = -(1.0f - 2.0f * (qx * qx + qy * qy)) * thrust + p.g;

        const float vp_norm2  = vpx * vpx + vpy * vpy;
        const float rp_dot_vp = rx * vpx + ry * vpy;
        const float gamma     = zp * (p.g - dot_vz) - vp_norm2 - (rp_dot_vp * rp_dot_vp) / zp2;

        float dfp[2][3];
        dfp[0][0] = (rx * rx - L2) / L2; dfp[0][1] = (rx * ry) / L2;      dfp[0][2] = -(rx * zp) / L2;
        dfp[1][0] = (rx * ry) / L2;      dfp[1][1] = (ry * ry - L2) / L2; dfp[1][2] = -(ry * zp) / L2;

        for (int c = 3; c <= 6; ++c) {
            Jx[15 * NX + c] = dfp[0][0] * Jx[7 * NX + c] + dfp[0][1] * Jx[8 * NX + c] + dfp[0][2] * Jx[9 * NX + c];
            Jx[16 * NX + c] = dfp[1][0] * Jx[7 * NX + c] + dfp[1][1] * Jx[8 * NX + c] + dfp[1][2] * Jx[9 * NX + c];
        }
        Ju[15 * NU + 0] = dfp[0][0] * Ju[7 * NU + 0] + dfp[0][1] * Ju[8 * NU + 0] + dfp[0][2] * Ju[9 * NU + 0];
        Ju[16 * NU + 0] = dfp[1][0] * Ju[7 * NU + 0] + dfp[1][1] * Ju[8 * NU + 0] + dfp[1][2] * Ju[9 * NU + 0];

        const float term_vp  = rp_dot_vp / zp2;
        const float term_vp2 = term_vp * term_vp;
        Jx[15 * NX + 15] = -(2.0f / L2) * rx * (vpx + term_vp * rx) - p.damping;
        Jx[15 * NX + 16] = -(2.0f / L2) * rx * (vpy + term_vp * ry);
        Jx[16 * NX + 15] = -(2.0f / L2) * ry * (vpx + term_vp * rx);
        Jx[16 * NX + 16] = -(2.0f / L2) * ry * (vpy + term_vp * ry) - p.damping;

        const float dgamma_drx = -((p.g - dot_vz) / zp + 2.0f * term_vp2) * rx - 2.0f * term_vp * vpx;
        const float dgamma_dry = -((p.g - dot_vz) / zp + 2.0f * term_vp2) * ry - 2.0f * term_vp * vpy;
        const float S_term = rx * dot_vx + ry * dot_vy + gamma;

        Jx[15 * NX + 13] = (S_term + rx * (dot_vx + dgamma_drx)) / L2;
        Jx[15 * NX + 14] = (rx * (dot_vy + dgamma_dry)) / L2;
        Jx[16 * NX + 13] = (ry * (dot_vx + dgamma_drx)) / L2;
        Jx[16 * NX + 14] = (S_term + ry * (dot_vy + dgamma_dry)) / L2;

        // Tangent-space projection for quaternion columns
        const float qv[4] = {qw, qx, qy, qz};
        for (int i = 3; i < NX; ++i) {
            float dot = Jx[i * NX + 3] * qv[0] + Jx[i * NX + 4] * qv[1] + Jx[i * NX + 5] * qv[2] + Jx[i * NX + 6] * qv[3];
            Jx[i * NX + 3] -= dot * qv[0];
            Jx[i * NX + 4] -= dot * qv[1];
            Jx[i * NX + 5] -= dot * qv[2];
            Jx[i * NX + 6] -= dot * qv[3];
        }
    }
};

int main(int argc, char** argv) {
    auto args = sim::parse_args(argc, argv, "examples/quadpend/config.yaml", "logs/quadpend");
    sim::SimpleYaml y;
    y.load(args.config_path);

    const int   N  = y.get_int("N", 240);
    const float dt = y.get_float("dt", 0.01f);
    const auto Q_s  = y.get_float_vec("Q", {50,50,50, 50,50,50,50, 1,1,1, 0.1f,0.1f,0.1f, 100,100, 10,10});
    const auto QT_s = y.get_float_vec("Q_terminal", Q_s);
    const auto R_s  = y.get_float_vec("R", {1, 1, 1, 1});
    const auto Wdu  = y.get_float_vec("Wdu", {0, 0, 0, 0});

    cuda_mpc::SolverOptions opts;
    opts.sqp_iterations  = y.get_int("sqp_iterations", 2);
    opts.admm_iterations = y.get_int("admm_iterations", 200);
    opts.dt              = dt;
    opts.exit_tol        = y.get_float("exit_tol", 0.001f);
    opts.rel_tol         = y.get_float("rel_tol", 0.001f);
    opts.sqp_tol         = y.get_float("sqp_tol", 0.0f);
    opts.rho_x           = y.get_float_vec("rho_x", {5000,5000,5000, 5000,5000,5000,5000, 100,100,100, 10,10,10, 10000,10000, 1000,1000});
    opts.rho_u           = y.get_float_vec("rho_u", {1, 1, 1, 1});

    cuda_mpc::Cost cost;
    cost.Q = Q_s; cost.Q_terminal = QT_s; cost.R = R_s; cost.Wdu = Wdu;

    QuadPendModel::Params mp{};
    cuda_mpc::MPCSolver<QuadPendModel> solver(N);
    solver.set_model_params(mp);
    solver.set_options(opts);
    solver.set_cost(cost);

    // Hover reference and hover initial trajectory (qw = 1, thrust = g)
    std::vector<float> x_ref(17, 0.0f), u_ref = {mp.g, 0.0f, 0.0f, 0.0f};
    x_ref[3] = 1.0f;
    solver.set_reference(x_ref, u_ref);

    std::vector<float> init_traj((size_t)(N + 1) * 21, 0.0f);
    for (int k = 0; k <= N; ++k) {
        init_traj[k * 21 + 3]  = 1.0f;
        init_traj[k * 21 + 17] = mp.g;
    }
    solver.set_initial_trajectory(init_traj);

    // Initial state: tilted inverted pendulum (rx = ry = 0.149 m)
    std::vector<float> x = y.get_float_vec("start", {0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.149f, 0.149f, 0, 0});
    std::vector<float> u = {mp.g, 0, 0, 0};
    const int steps = (args.max_steps > 0) ? args.max_steps : y.get_int("steps", 300);

    std::vector<double> solve_ms;
    sim::StatusCounts status;
    solve_ms.reserve(steps);
    struct StepRec { float t, px, py, pz, rx, ry, u[4]; double ms; int iters; float res; double sc, cc; };
    std::vector<StepRec> recs;
    recs.reserve(steps);
    std::vector<float> pred_buf;
    pred_buf.reserve((size_t)steps * (N + 1) * 9);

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
        for (int i = 0; i < 17; ++i) { double e = x[i] - x_ref[i]; sc += Q_s[i] * e * e; }
        for (int i = 0; i < 4; ++i)  { double e = u[i] - u_ref[i]; sc += R_s[i] * e * e; }
        cum_cost += sc * dt;

        recs.push_back({k * dt, x[0], x[1], x[2], x[13], x[14], {u[0],u[1],u[2],u[3]}, cpu_ms, st.iters_total, st.residual, sc, cum_cost});
        for (int j = 0; j <= N; ++j) // position, attitude, pendulum (rx, ry)
            for (int d : {0, 1, 2, 3, 4, 5, 6, 13, 14}) pred_buf.push_back(plan(j, d));

        sim::rk4_step<QuadPendModel>(x, u, dt, mp);
    }

    std::filesystem::create_directories(args.log_dir);
    std::ofstream log(args.log_dir + "/quadpend_log.csv");
    log << "time,x,y,z,rx,ry,thrust,taux,tauy,tauz,solve_ms,freq_hz,iters_total,residual,stage_cost,cum_cost\n";
    for (const auto& r : recs) {
        double fhz = (r.ms > 1e-6) ? (1000.0 / r.ms) : 0.0;
        log << std::fixed << std::setprecision(6)
            << r.t << "," << r.px << "," << r.py << "," << r.pz << ","
            << r.rx << "," << r.ry << "," << r.u[0] << "," << r.u[1] << "," << r.u[2] << "," << r.u[3] << ","
            << r.ms << "," << fhz << "," << r.iters << "," << r.res << ","
            << r.sc << "," << r.cc << "\n";
    }

    std::ofstream hlog(args.log_dir + "/quadpend_horizon_log.csv");
    hlog << "time";
    for (int j = 0; j <= N; ++j) {
        hlog << ",x_" << j << ",y_" << j << ",z_" << j
             << ",qw_" << j << ",qx_" << j << ",qy_" << j << ",qz_" << j
             << ",rx_" << j << ",ry_" << j;
    }
    hlog << "\n";
    for (int k = 0; k < steps; ++k) {
        hlog << std::fixed << std::setprecision(4) << recs[k].t;
        const size_t base = (size_t)k * (N + 1) * 9;
        for (int j = 0; j <= N; ++j) {
            const size_t b = base + j * 9;
            hlog << "," << pred_buf[b + 0] << "," << pred_buf[b + 1] << "," << pred_buf[b + 2]
                 << "," << pred_buf[b + 3] << "," << pred_buf[b + 4] << "," << pred_buf[b + 5] << "," << pred_buf[b + 6]
                 << "," << pred_buf[b + 7] << "," << pred_buf[b + 8];
        }
        hlog << "\n";
    }

    sim::print_summary("quadpend", steps, solve_ms, status, solver.last_stats(), {x[0], x[1], x[2], x[13], x[14], x[15]}, cum_cost);
    return 0;
}

