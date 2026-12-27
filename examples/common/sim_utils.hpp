// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/BabakAkbari/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License with Citation Requirement (see LICENSE). Any public work that uses
// this code must cite: B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive
// Control," arXiv:2608.03051, 2026.
//
// Shared helpers for the C++ examples: command-line arguments, RK4 closed-loop simulation and the
// summary every example prints (median solve time, p99, convergence counts).

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>
#include <cuda_mpc/cuda_mpc.cuh>

namespace sim {

struct RunArgs {
    std::string config_path;
    std::string log_dir;
    int max_steps = 0; // 0 = use example default
};

inline RunArgs parse_args(int argc, char** argv, const std::string& default_cfg, const std::string& default_log_dir) {
    RunArgs a;
    a.config_path = std::getenv("CONFIG_PATH") ? std::string(std::getenv("CONFIG_PATH")) : default_cfg;
    a.log_dir     = std::getenv("LOG_DIR")     ? std::string(std::getenv("LOG_DIR"))     : default_log_dir;
    if (const char* s = std::getenv("MPC_MAX_STEPS")) a.max_steps = std::atoi(s);

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if ((arg == "--config" || arg == "-c") && i + 1 < argc) {
            a.config_path = argv[++i];
        } else if ((arg == "--log-dir" || arg == "-o") && i + 1 < argc) {
            a.log_dir = argv[++i];
        } else if ((arg == "--steps" || arg == "-n") && i + 1 < argc) {
            a.max_steps = std::atoi(argv[++i]);
        }
    }
    return a;
}

// Standard host RK4 integrator for any Model::dynamics(x, u, dx, params)
template <typename Model>
inline void rk4_step(
    std::vector<float>& x,
    const std::vector<float>& u,
    float dt,
    const typename cuda_mpc::ModelTraits<Model>::Params& mp,
    int substeps = 1
) {
    using Traits = cuda_mpc::ModelTraits<Model>;
    constexpr int NX = Traits::NX;
    const float h = dt / (float)substeps;
    float k1[NX], k2[NX], k3[NX], k4[NX], xt[NX];

    for (int s = 0; s < substeps; ++s) {
        Model::dynamics(x.data(), u.data(), k1, mp);
        for (int i = 0; i < NX; ++i) xt[i] = x[i] + 0.5f * h * k1[i];
        if constexpr (Traits::HAS_STATE_PROJECTION) Model::project_state(xt, mp);
        Model::dynamics(xt, u.data(), k2, mp);
        for (int i = 0; i < NX; ++i) xt[i] = x[i] + 0.5f * h * k2[i];
        if constexpr (Traits::HAS_STATE_PROJECTION) Model::project_state(xt, mp);
        Model::dynamics(xt, u.data(), k3, mp);
        for (int i = 0; i < NX; ++i) xt[i] = x[i] + h * k3[i];
        if constexpr (Traits::HAS_STATE_PROJECTION) Model::project_state(xt, mp);
        Model::dynamics(xt, u.data(), k4, mp);
        for (int i = 0; i < NX; ++i) {
            x[i] += (h / 6.0f) * (k1[i] + 2.0f * k2[i] + 2.0f * k3[i] + k4[i]);
        }
        if constexpr (Traits::HAS_STATE_PROJECTION) Model::project_state(x.data(), mp);
    }
}

// How many solves ended in each cuda_mpc::SolveStatus
struct StatusCounts {
    int converged = 0, iteration_limit = 0, non_finite = 0;
    void add(const cuda_mpc::SolveStats& st) {
        switch (st.status) {
            case cuda_mpc::SolveStatus::Converged:      ++converged; break;
            case cuda_mpc::SolveStatus::IterationLimit: ++iteration_limit; break;
            case cuda_mpc::SolveStatus::NonFinite:      ++non_finite; break;
        }
    }
};

inline void print_summary(
    const std::string& name,
    int steps,
    const std::vector<double>& solve_ms,
    const StatusCounts& status,
    const cuda_mpc::SolveStats& last,
    const std::vector<float>& x_final,
    double cum_cost
) {
    std::vector<double> s(solve_ms.size() > 1 ? solve_ms.begin() + 1 : solve_ms.begin(), solve_ms.end());
    std::sort(s.begin(), s.end());
    const double med_ms  = s.empty() ? 0.0 : (s.size() % 2 ? s[s.size() / 2] : 0.5 * (s[s.size() / 2 - 1] + s[s.size() / 2]));
    const double mean_ms = s.empty() ? 0.0 : std::accumulate(s.begin(), s.end(), 0.0) / (double)s.size();
    const double med_hz  = (med_ms > 0.0) ? (1000.0 / med_ms) : 0.0;
    // Tail latency (nearest rank): what a real-time loop has to budget for
    const double p99_ms  = s.empty() ? 0.0 : s[(size_t)std::ceil(0.99 * (double)s.size()) - 1];
    const double max_ms  = s.empty() ? 0.0 : s.back();

    std::cout << "[" << name << "] steps=" << steps
              << " | blocks=" << last.admm_blocks << " (M=" << last.stages_per_block
              << ", " << (last.used_smem_cache ? "smem-cache" : "global") << ")"
              << " | solve_ms med=" << std::fixed << std::setprecision(3) << med_ms
              << " mean=" << mean_ms << " p99=" << p99_ms << " max=" << max_ms << " (" << std::setprecision(1) << med_hz << " Hz)"
              << " | converged " << status.converged << "/" << solve_ms.size()
              << " (iteration limit " << status.iteration_limit << ", non-finite " << status.non_finite << ")"
              << " | cum_cost=" << std::setprecision(2) << cum_cost
              << " | x_end=[";
    const int n_show = std::min((int)x_final.size(), 6);
    for (int i = 0; i < n_show; ++i) {
        if (i) std::cout << ", ";
        std::cout << std::setprecision(3) << x_final[i];
    }
    if ((int)x_final.size() > n_show) std::cout << ", ...";
    std::cout << "]" << std::endl;
}

} // namespace sim

