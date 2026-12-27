// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/BabakAkbari/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License with Citation Requirement (see LICENSE). Any public work that uses
// this code must cite: B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive
// Control," arXiv:2608.03051, 2026.
//
// Diagonal preconditioning of the stage vector: column norms of the nominal velocity-form dynamics
// give the scaling E that ADMM works in (results are always returned unscaled).

#pragma once

#include <cmath>
#include <vector>
#include "common.cuh"
#include "linalg.cuh"

namespace cuda_mpc {

// Compute column-norm diagonal preconditioner E from nominal velocity-form A_bar:
//   E[c] = ||A_bar[:, c]||_2  (clamped to 1.0 if < 1e-4)
template <typename Model>
inline std::vector<float> compute_diagonal_preconditioner(
    float nominal_dt,
    const std::vector<float>& x_nom,
    const std::vector<float>& u_nom,
    const typename ModelTraits<Model>::Params& mp
) {
    using Traits = ModelTraits<Model>;
    constexpr int NX     = Traits::NX;
    constexpr int NU     = Traits::NU;
    constexpr int NU_EFF = Traits::BLOCK_DIAGONAL_DUALS ? Traits::NU_CTRL : NU;
    constexpr int NX_BAR = Traits::NX_BAR;

    std::vector<float> x0(NX, 0.0f), u0(NU, 0.0f);
    for (int i = 0; i < NX && i < (int)x_nom.size(); ++i) x0[i] = x_nom[i];
    for (int i = 0; i < NU && i < (int)u_nom.size(); ++i) u0[i] = u_nom[i];

    std::vector<float> Jxf(NX * NX, 0.0f), Juf(NX * NU_EFF, 0.0f);
    Model::jacobian(x0.data(), u0.data(), Jxf.data(), Juf.data(), mp);

    std::vector<double> Jxd(NX * NX), Jud(NX * NU_EFF), Ad, Bd;
    for (int i = 0; i < NX * NX; ++i) Jxd[i] = (double)Jxf[i];
    for (int i = 0; i < NX * NU_EFF; ++i) Jud[i] = (double)Juf[i];
    host_discretize_taylor(Jxd, Jud, NX, NU_EFF, (double)nominal_dt, Ad, Bd);

    std::vector<double> A_bar((size_t)NX_BAR * NX_BAR, 0.0);
    for (int r = 0; r < NX; ++r) {
        for (int c = 0; c < NX; ++c)     A_bar[r * NX_BAR + c]      = Ad[r * NX + c];
        for (int c = 0; c < NU_EFF; ++c) A_bar[r * NX_BAR + NX + c] = Bd[r * NU_EFF + c];
    }
    for (int r = NX; r < NX_BAR; ++r) A_bar[r * NX_BAR + r] = 1.0;

    std::vector<float> E(NX_BAR, 1.0f);
    for (int c = 0; c < NX_BAR; ++c) {
        double norm_sq = 0.0;
        for (int r = 0; r < NX_BAR; ++r) norm_sq += A_bar[r * NX_BAR + c] * A_bar[r * NX_BAR + c];
        float e = (float)std::sqrt(norm_sq);
        E[c] = (e < 1e-4f) ? 1.0f : e;
    }
    return E;
}

} // namespace cuda_mpc

