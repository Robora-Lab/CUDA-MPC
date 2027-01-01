// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/Robora-Lab/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
// B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
// arXiv:2608.03051, 2026.
//
// Unit & end-to-end GPU tests for the general (affine) second-order cone
//   ||A x + b||_2 <= c^T x + d
// lifted by AffineSecondOrderConeSet onto slack entries (t, u) with two consensus copies:
//   1. Copy 0 (lifting equalities u = A x + b, t = c^T x + d) vs a double-precision reference
//      projection under random anisotropic rho and non-unit E
//   2. Copy 1 (unit Lorentz cone on the slacks) is feasible and touches only the slack entries
//   3. End-to-end MPC (2D double integrator + 3 slack inputs): the predicted trajectory satisfies the
//      cone at every node, while the same problem without it violates the cone; uniform and anisotropic metrics

#include <cuda_mpc/cuda_mpc.cuh>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <type_traits>
#include <vector>

// p = (px, py), v = (vx, vy); inputs (ax, ay) + slacks (t, u0, u1) at NX_BAR indices 6, 7, 8
struct PointMass {
    static constexpr int NX = 4, NU_CTRL = 2, NU = 5; // NX_BAR = 9
    using Params = cuda_mpc::EmptyParams;
    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params&) {
        dx[0] = x[2]; dx[1] = x[3]; dx[2] = u[0]; dx[3] = u[1];
    }
    __host__ __device__ static void jacobian(const float*, const float*, float* Jx, float* Ju, const Params&) {
        for (int i = 0; i < NX * NX; ++i) Jx[i] = 0.0f;
        for (int i = 0; i < NX * NU_CTRL; ++i) Ju[i] = 0.0f; // block-diagonal duals: Ju is NX x NU_CTRL
        Jx[0 * NX + 2] = 1.0f; Jx[1 * NX + 3] = 1.0f;
        Ju[2 * NU_CTRL + 0] = 1.0f; Ju[3 * NU_CTRL + 1] = 1.0f;
    }
};

constexpr int NXB = PointMass::NX + PointMass::NU;
using SV   = cuda_mpc::SolverVectors<NXB, PointMass::NU>;
using ASOC = cuda_mpc::AffineSecondOrderConeSet<PointMass, 6, 7, 8>;
constexpr int IT = 6, IU0 = 7, IU1 = 8;

__global__ void k_lin_proj(int n, int copy, float* w, float* data, const SV* sv, const ASOC::Params* p) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    float* dt = data + (size_t)t * ASOC::DATA_SIZE;
    ASOC::linearize(0, w + (size_t)t * NXB, w + (size_t)t * NXB, sv + t, p[t], dt);
    ASOC::project_stage(copy, w + (size_t)t * NXB, dt, sv + t, p[t]);
}

static void run_proj(int copy, std::vector<float>& w, const std::vector<SV>& sv, const std::vector<ASOC::Params>& p) {
    const int T = (int)sv.size();
    float *dw, *dd; SV* dsv; ASOC::Params* dp;
    CUDA_MPC_CHECK(cudaMalloc(&dw, w.size() * sizeof(float)));
    CUDA_MPC_CHECK(cudaMalloc(&dd, (size_t)T * ASOC::DATA_SIZE * sizeof(float)));
    CUDA_MPC_CHECK(cudaMalloc(&dsv, sv.size() * sizeof(SV)));
    CUDA_MPC_CHECK(cudaMalloc(&dp, p.size() * sizeof(ASOC::Params)));
    CUDA_MPC_CHECK(cudaMemcpy(dw, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_MPC_CHECK(cudaMemcpy(dsv, sv.data(), sv.size() * sizeof(SV), cudaMemcpyHostToDevice));
    CUDA_MPC_CHECK(cudaMemcpy(dp, p.data(), p.size() * sizeof(ASOC::Params), cudaMemcpyHostToDevice));
    k_lin_proj<<<(T + 127) / 128, 128>>>(T, copy, dw, dd, dsv, dp);
    CUDA_MPC_CHECK(cudaGetLastError());
    CUDA_MPC_CHECK(cudaMemcpy(w.data(), dw, w.size() * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(dw); cudaFree(dd); cudaFree(dsv); cudaFree(dp);
}

// Host physical lifting-row coefficient (mirrors ASOC::coef)
static double coef_h(int r, int j, const ASOC::Params& p) {
    const bool slack = (j == IT || j == IU0 || j == IU1);
    if (r < 2) return (j == IU0 + r) ? 1.0 : (slack ? 0.0 : -(double)p.A[r * NXB + j]);
    return (j == IT) ? 1.0 : (slack ? 0.0 : -(double)p.c[j]);
}

static void make_random(int T, std::vector<SV>& sv, std::vector<float>& w, std::vector<ASOC::Params>& p, std::mt19937& rng) {
    std::uniform_real_distribution<float> ur(0.2f, 8.0f), ue(0.4f, 2.5f), uy(-2.0f, 2.0f), ua(-1.5f, 1.5f);
    sv.assign(T, SV{}); w.resize((size_t)T * NXB); p.assign(T, ASOC::Params{});
    for (int t = 0; t < T; ++t) {
        const bool uniform = (t % 10 == 0);
        for (int i = 0; i < NXB; ++i) {
            sv[t].RhoVec[i]  = uniform ? 2.5f : ur(rng);
            sv[t].EVec[i]    = uniform ? 1.0f : ue(rng);
            sv[t].EInvVec[i] = 1.0f / sv[t].EVec[i];
            w[(size_t)t * NXB + i] = uy(rng) * sv[t].EVec[i];
        }
        for (int r = 0; r < 2; ++r) {
            for (int j = 0; j < NXB; ++j) p[t].A[r * NXB + j] = ua(rng);
            p[t].b[r] = uy(rng);
        }
        for (int j = 0; j < NXB; ++j) p[t].c[j] = ua(rng);
        p[t].d = uy(rng);
    }
}

// Copy 0 must equal the exact R-weighted projection onto the lifting equalities (double reference)
static bool test_lifting_projection(std::mt19937& rng) {
    constexpr int T = 4000;
    std::vector<SV> sv; std::vector<float> w; std::vector<ASOC::Params> p;
    make_random(T, sv, w, p, rng);
    const std::vector<float> y = w;
    run_proj(0, w, sv, p);

    double worst_feas = 0.0, worst_dev = 0.0;
    for (int t = 0; t < T; ++t) {
        const auto& v = sv[t];
        double Cs[3][NXB], res[3], G[3][3];
        for (int r = 0; r < 3; ++r) {
            res[r] = -((r < 2) ? p[t].b[r] : p[t].d);
            for (int j = 0; j < NXB; ++j) { Cs[r][j] = coef_h(r, j, p[t]) / v.EVec[j]; res[r] += Cs[r][j] * y[t * NXB + j]; }
        }
        for (int r = 0; r < 3; ++r)
            for (int q = 0; q < 3; ++q) {
                G[r][q] = 0.0;
                for (int j = 0; j < NXB; ++j) G[r][q] += Cs[r][j] * Cs[q][j] / v.RhoVec[j];
            }
        // Solve G lam = res (3x3 Cramer)
        const double det = G[0][0] * (G[1][1] * G[2][2] - G[1][2] * G[2][1]) - G[0][1] * (G[1][0] * G[2][2] - G[1][2] * G[2][0])
                         + G[0][2] * (G[1][0] * G[2][1] - G[1][1] * G[2][0]);
        double lam[3];
        for (int col = 0; col < 3; ++col) {
            double M[3][3];
            for (int r = 0; r < 3; ++r) for (int q = 0; q < 3; ++q) M[r][q] = (q == col) ? res[r] : G[r][q];
            lam[col] = (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
                      + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])) / det;
        }
        double scale = 1.0;
        for (int j = 0; j < NXB; ++j) scale = std::max(scale, std::abs((double)y[t * NXB + j]));
        for (int j = 0; j < NXB; ++j) {
            double corr = 0.0;
            for (int r = 0; r < 3; ++r) corr += Cs[r][j] * lam[r];
            const double ref = y[t * NXB + j] - corr / v.RhoVec[j];
            worst_dev = std::max(worst_dev, std::abs(ref - w[t * NXB + j]) / scale);
        }
        for (int r = 0; r < 3; ++r) {
            double s = -((r < 2) ? p[t].b[r] : p[t].d);
            for (int j = 0; j < NXB; ++j) s += Cs[r][j] * w[t * NXB + j];
            worst_feas = std::max(worst_feas, std::abs(s) / scale);
        }
    }
    const bool ok = worst_feas < 1e-4 && worst_dev < 1e-4;
    printf("[proj] AffineSOC copy 0 (lifting)  feas=%.2e  dev_vs_ref=%.2e  %s\n", worst_feas, worst_dev, ok ? "ok" : "FAIL");
    return ok;
}

// Copy 1 must land in the unit cone and leave every non-slack entry untouched
static bool test_cone_copy(std::mt19937& rng) {
    constexpr int T = 4000;
    std::vector<SV> sv; std::vector<float> w; std::vector<ASOC::Params> p;
    make_random(T, sv, w, p, rng);
    const std::vector<float> y = w;
    run_proj(1, w, sv, p);
    double worst_feas = 0.0, worst_touch = 0.0;
    for (int t = 0; t < T; ++t) {
        const auto& v = sv[t];
        const double tt = w[t * NXB + IT] / v.EVec[IT];
        const double u0 = w[t * NXB + IU0] / v.EVec[IU0], u1 = w[t * NXB + IU1] / v.EVec[IU1];
        worst_feas = std::max(worst_feas, std::sqrt(u0 * u0 + u1 * u1) - tt);
        for (int j = 0; j < IT; ++j) worst_touch = std::max(worst_touch, (double)std::abs(w[t * NXB + j] - y[t * NXB + j]));
    }
    const bool ok = worst_feas < 1e-4 && worst_touch == 0.0;
    printf("[proj] AffineSOC copy 1 (unit cone) feas=%.2e  non_slack_change=%.1e  %s\n", worst_feas, worst_touch, ok ? "ok" : "FAIL");
    return ok;
}

// Cone in position space with a non-selection A and a tilted axis c:
//   || [[1, 0.5], [0, 2]] p + (-1, 0) ||_2 <= 0.3 px + 1.5
static void set_cone(ASOC::Params& cp) {
    cp.set_A_row(0, {1.0f, 0.5f}, -1.0f);
    cp.set_A_row(1, {0.0f, 2.0f},  0.0f);
    cp.set_c({0.3f, 0.0f}, 1.5f);
}

static double cone_violation(const float* xb) {
    const double px = xb[0], py = xb[1];
    const double u0 = px + 0.5 * py - 1.0, u1 = 2.0 * py;
    return std::sqrt(u0 * u0 + u1 * u1) - (0.3 * px + 1.5);
}

template <typename C>
static double run_mpc(bool anisotropic, bool set_params, double* goal_dist) {
    constexpr int N = 30;
    cuda_mpc::MPCSolver<PointMass, C> s(N);
    if constexpr (!std::is_same_v<C, cuda_mpc::BoxConstraint<PointMass>>) {
        typename C::Params cp;
        if (set_params) set_cone(cp.template get<1>());
        s.set_constraint_params(cp);
    }
    cuda_mpc::SolverOptions o; o.exit_tol = o.rel_tol = 0.0f; o.sqp_iterations = 2; o.admm_iterations = 1500; o.dt = 0.1f;
    s.set_options(o);
    std::vector<float> Q(NXB, 0.0f), Qf(NXB, 0.0f);
    Q[0] = Q[1] = 10.0f; Q[2] = Q[3] = 1.0f; Q[4] = Q[5] = 0.05f;
    Qf = Q; Qf[0] = Qf[1] = 50.0f;
    std::vector<float> xmin(NXB, -1e7f), xmax(NXB, 1e7f);
    xmin[4] = xmin[5] = -4.0f; xmax[4] = xmax[5] = 4.0f;
    std::vector<float> rho_x(4, 5.0f), rho_u(5, 5.0f), E;
    if (anisotropic) {
        rho_x = {3.0f, 7.0f, 2.0f, 9.0f};
        rho_u = {4.0f, 6.0f, 5.0f, 3.0f, 8.0f}; // unequal slack weights: exact Newton cone branch
        E = {1.3f, 0.7f, 1.0f, 1.6f, 0.8f, 1.2f, 0.6f, 1.4f, 0.9f};
    }
    std::vector<float> Wdu(5, 0.01f); Wdu[2] = Wdu[3] = Wdu[4] = 1e-4f; // slacks: no cost, tiny rate penalty
    s.set_cost_and_bounds(Q, Qf, xmin, xmax, rho_x, rho_u, Wdu, 0.1f, {}, {}, E);
    std::vector<float> ref(NXB, 0.0f); ref[0] = 4.0f; ref[1] = 3.0f; // goal far outside the cone
    s.set_constant_reference(ref);
    const std::vector<float> x0 = {0.0f, 0.0f, 0.0f, 0.0f};
    const std::vector<float> u_prev(5, 0.0f);
    for (int k = 0; k < 4; ++k) s.solve(x0, u_prev);
    const float* X = s.predicted_trajectory();
    double worst = -1e30;
    for (int k = 1; k <= N; ++k) worst = std::max(worst, cone_violation(X + k * NXB));
    const float* xe = X + N * NXB;
    *goal_dist = std::hypot(xe[0] - 4.0, xe[1] - 3.0);
    return worst;
}

int main() {
    std::mt19937 rng(7);
    bool ok = true;
    ok &= test_lifting_projection(rng);
    ok &= test_cone_copy(rng);

    using Cons = cuda_mpc::CompositeConstraint<PointMass, cuda_mpc::BoxSet<PointMass>, ASOC>;
    double g_free, g_iso, g_ani;
    const double v_free = run_mpc<cuda_mpc::BoxConstraint<PointMass>>(false, false, &g_free);
    const double v_iso  = run_mpc<Cons>(false, true, &g_iso);
    const double v_ani  = run_mpc<Cons>(true,  true, &g_ani);
    printf("[mpc]  unconstrained        max cone violation = %+.4f  (goal dist %.3f)\n", v_free, g_free);
    printf("[mpc]  AffineSOC uniform    max cone violation = %+.4f  (goal dist %.3f)\n", v_iso, g_iso);
    printf("[mpc]  AffineSOC aniso      max cone violation = %+.4f  (goal dist %.3f)\n", v_ani, g_ani);
    const bool mpc_ok = v_free > 0.5 && v_iso < 2e-2 && v_ani < 2e-2 && std::isfinite(g_iso) && std::isfinite(g_ani);
    printf("[mpc]  %s\n", mpc_ok ? "ok" : "FAIL");
    ok &= mpc_ok;

    printf("%s\n", ok ? "AFFINE_SOC_TEST PASS" : "AFFINE_SOC_TEST FAIL");
    return ok ? 0 : 1;
}
