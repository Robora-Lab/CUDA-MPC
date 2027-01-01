// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/Robora-Lab/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
// B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
// arXiv:2608.03051, 2026.
//
// Unit & end-to-end GPU tests for NonlinearInequalitySet<Model, G>: g(w) <= 0, linearized per SQP iteration
//   1. linearize + project_stage vs a double-precision reference: the half-space J (w - w_bar) + g(w_bar) <= 0
//      (J analytic, and central finite differences) projected under random anisotropic rho and non-unit E;
//      feasible points are left unchanged, projected points land on the half-space
//   2. End-to-end MPC (2D double integrator) with a keep-out disk between start and goal and a second,
//      input-dependent row: the predicted trajectory keeps out of the disk at every node, analytic and
//      finite-difference Jacobians agree, uniform and anisotropic metrics; without the constraint the
//      path crosses the disk

#include <cuda_mpc/cuda_mpc.cuh>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

struct PointMass {
    static constexpr int NX = 4, NU_CTRL = 2, NU = 2; // NX_BAR = 6: (px, py, vx, vy, ax, ay)
    using Params = cuda_mpc::EmptyParams;
    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params&) {
        dx[0] = x[2]; dx[1] = x[3]; dx[2] = u[0]; dx[3] = u[1];
    }
    __host__ __device__ static void jacobian(const float*, const float*, float* Jx, float* Ju, const Params&) {
        for (int i = 0; i < NX * NX; ++i) Jx[i] = 0.0f;
        for (int i = 0; i < NX * NU_CTRL; ++i) Ju[i] = 0.0f;
        Jx[0 * NX + 2] = 1.0f; Jx[1 * NX + 3] = 1.0f;
        Ju[2 * NU_CTRL + 0] = 1.0f; Ju[3 * NU_CTRL + 1] = 1.0f;
    }
};

constexpr int NXB = PointMass::NX + PointMass::NU;
using SV = cuda_mpc::SolverVectors<NXB, PointMass::NU>;

// Row 0: outside the disk |p - c| >= r (nonconvex).  Row 1: a_x * v_x <= amax (bilinear in state and input).
struct KeepOutFD {
    static constexpr int ROWS = 2;
    struct Params { float cx = 2.0f, cy = 0.0f, r = 0.6f, amax = 1.5f; };
    __host__ __device__ static void eval(const float* w, const Params& p, float* g) {
        const float dx = w[0] - p.cx, dy = w[1] - p.cy;
        g[0] = p.r * p.r - dx * dx - dy * dy;
        g[1] = w[4] * w[2] - p.amax;
    }
};
struct KeepOutAnalytic : KeepOutFD {
    __host__ __device__ static void jacobian(const float* w, const Params& p, float* J) {
        J[0 * NXB + 0] = -2.0f * (w[0] - p.cx);
        J[0 * NXB + 1] = -2.0f * (w[1] - p.cy);
        J[1 * NXB + 2] = w[4];
        J[1 * NXB + 4] = w[2];
    }
};

using NLFD = cuda_mpc::NonlinearInequalitySet<PointMass, KeepOutFD>;
using NLAN = cuda_mpc::NonlinearInequalitySet<PointMass, KeepOutAnalytic>;
static_assert(!NLFD::ANALYTIC_JACOBIAN && NLAN::ANALYTIC_JACOBIAN, "Jacobian detection");
static_assert(NLFD::COPIES == 2 && NLFD::DATA_SIZE == 2 * NLFD::ROW_DATA, "layout");

template <typename NL>
__global__ void k_lin_proj(int n, int row, const float* wbar, float* w, float* data, const SV* sv, typename NL::Params p) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    float* d = data + (size_t)t * NL::DATA_SIZE;
    NL::linearize(0, wbar + (size_t)t * NXB, wbar + (size_t)t * NXB, sv + t, p, d);
    NL::project_stage(row, w + (size_t)t * NXB, d, sv + t, p);
}

// Double-precision reference: half-space of `row` linearized at w_bar (physical), metric projection of w (scaled)
static void reference(int row, const double* wb_phys, const float* w_s, const SV& sv, const KeepOutFD::Params& p, double* out) {
    double g, J[NXB] = {0};
    if (row == 0) {
        const double dx = wb_phys[0] - p.cx, dy = wb_phys[1] - p.cy;
        g = (double)p.r * p.r - dx * dx - dy * dy;
        J[0] = -2.0 * dx; J[1] = -2.0 * dy;
    } else {
        g = wb_phys[4] * wb_phys[2] - p.amax;
        J[2] = wb_phys[4]; J[4] = wb_phys[2];
    }
    double b = -g, aw = 0.0, den = 0.0, a_s[NXB];
    for (int c = 0; c < NXB; ++c) {
        b += J[c] * wb_phys[c];
        a_s[c] = J[c] * sv.EInvVec[c];
        aw += a_s[c] * w_s[c];
        den += a_s[c] * a_s[c] / sv.RhoVec[c];
    }
    const double viol = aw - b;
    for (int c = 0; c < NXB; ++c) out[c] = w_s[c] - ((viol > 0 && den > 1e-12) ? viol / den * a_s[c] / sv.RhoVec[c] : 0.0);
}

template <typename NL>
static bool test_projection(std::mt19937& rng, const char* label, double tol) {
    constexpr int T = 4096;
    std::uniform_real_distribution<float> U(-3.0f, 3.0f), Rh(0.5f, 20.0f), Es(0.5f, 2.0f);
    std::vector<SV> sv(T);
    std::vector<float> wbar((size_t)T * NXB), w((size_t)T * NXB);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < NXB; ++c) {
            const float e = Es(rng);
            sv[t].EVec[c] = e; sv[t].EInvVec[c] = 1.0f / e; sv[t].RhoVec[c] = Rh(rng);
            wbar[(size_t)t * NXB + c] = U(rng) * e;   // scaled
            w[(size_t)t * NXB + c]    = U(rng) * e;
        }
    }
    typename NL::Params p;
    float *dwb, *dw, *dd; SV* dsv;
    CUDA_MPC_CHECK(cudaMalloc(&dwb, wbar.size() * sizeof(float)));
    CUDA_MPC_CHECK(cudaMalloc(&dw, w.size() * sizeof(float)));
    CUDA_MPC_CHECK(cudaMalloc(&dd, (size_t)T * NL::DATA_SIZE * sizeof(float)));
    CUDA_MPC_CHECK(cudaMalloc(&dsv, sv.size() * sizeof(SV)));
    CUDA_MPC_CHECK(cudaMemcpy(dwb, wbar.data(), wbar.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_MPC_CHECK(cudaMemcpy(dsv, sv.data(), sv.size() * sizeof(SV), cudaMemcpyHostToDevice));
    bool ok = true;
    for (int row = 0; row < 2; ++row) {
        std::vector<float> out = w;
        CUDA_MPC_CHECK(cudaMemcpy(dw, out.data(), out.size() * sizeof(float), cudaMemcpyHostToDevice));
        k_lin_proj<NL><<<(T + 127) / 128, 128>>>(T, row, dwb, dw, dd, dsv, p);
        CUDA_MPC_CHECK(cudaGetLastError());
        CUDA_MPC_CHECK(cudaMemcpy(out.data(), dw, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        double worst = 0.0, worst_feas = 0.0;
        int moved = 0, untouched_changed = 0;
        for (int t = 0; t < T; ++t) {
            double wb_phys[NXB], ref[NXB];
            for (int c = 0; c < NXB; ++c) wb_phys[c] = wbar[(size_t)t * NXB + c] * (double)sv[t].EInvVec[c];
            reference(row, wb_phys, &w[(size_t)t * NXB], sv[t], p, ref);
            double scale = 1.0, dchange = 0.0;
            for (int c = 0; c < NXB; ++c) {
                scale = std::max(scale, std::fabs(ref[c]));
                worst = std::max(worst, std::fabs(out[(size_t)t * NXB + c] - ref[c]));
                dchange = std::max(dchange, std::fabs(ref[c] - w[(size_t)t * NXB + c]));
            }
            if (dchange > 0.0) {
                ++moved;
                // the projected point lies on the (reference) half-space boundary
                double g = 0, J[NXB] = {0};
                if (row == 0) { g = p.r * p.r - std::pow(wb_phys[0] - p.cx, 2) - std::pow(wb_phys[1] - p.cy, 2);
                                J[0] = -2 * (wb_phys[0] - p.cx); J[1] = -2 * (wb_phys[1] - p.cy); }
                else          { g = wb_phys[4] * wb_phys[2] - p.amax; J[2] = wb_phys[4]; J[4] = wb_phys[2]; }
                double lhs = g;
                for (int c = 0; c < NXB; ++c) lhs += J[c] * (out[(size_t)t * NXB + c] * (double)sv[t].EInvVec[c] - wb_phys[c]);
                worst_feas = std::max(worst_feas, lhs / scale);
            } else {
                for (int c = 0; c < NXB; ++c) untouched_changed += (out[(size_t)t * NXB + c] != w[(size_t)t * NXB + c]);
            }
        }
        const bool r_ok = worst < tol && worst_feas < tol && untouched_changed == 0 && moved > T / 10;
        printf("[proj %-9s row %d]  max |gpu - ref| = %.2e | max half-space violation after = %.2e | "
               "projected %d/%d | feasible points changed = %d  %s\n",
               label, row, worst, worst_feas, moved, T, untouched_changed, r_ok ? "ok" : "FAIL");
        ok &= r_ok;
    }
    cudaFree(dwb); cudaFree(dw); cudaFree(dd); cudaFree(dsv);
    return ok;
}

template <typename C>
static void run_mpc(bool anisotropic, std::vector<float>& traj) {
    constexpr int N = 40;
    cuda_mpc::MPCSolver<PointMass, C> s(N);
    s.set_constraint_params(typename C::Params{});
    cuda_mpc::SolverOptions o; o.exit_tol = o.rel_tol = 0.0f; o.sqp_iterations = 8; o.admm_iterations = 3000; o.dt = 0.1f;
    o.exit_tol = 1e-6f;
    s.set_options(o);
    std::vector<float> Q(NXB, 0.0f), Qf(NXB, 0.0f);
    Q[0] = Q[1] = 2.0f; Q[2] = Q[3] = 0.5f; Q[4] = Q[5] = 0.1f;
    Qf = Q; Qf[0] = Qf[1] = 100.0f; Qf[2] = Qf[3] = 10.0f;
    std::vector<float> xmin(NXB, -1e7f), xmax(NXB, 1e7f);
    xmin[4] = xmin[5] = -3.0f; xmax[4] = xmax[5] = 3.0f;
    std::vector<float> rho_x(4, 20.0f), rho_u(2, 20.0f), E;
    if (anisotropic) {
        rho_x = {15.0f, 30.0f, 10.0f, 25.0f};
        rho_u = {20.0f, 12.0f};
        E = {1.3f, 0.7f, 1.0f, 1.6f, 0.8f, 1.2f};
    }
    std::vector<float> Wdu(2, 0.0f);
    s.set_cost_and_bounds(Q, Qf, xmin, xmax, rho_x, rho_u, Wdu, 0.1f, {}, {}, E);
    std::vector<float> ref(NXB, 0.0f); ref[0] = 4.0f; ref[1] = 0.05f; // straight through the disk at (2, 0)
    s.set_constant_reference(ref);
    const std::vector<float> x0 = {0.0f, 0.0f, 0.0f, 0.0f}, u_prev(2, 0.0f);
    s.solve(x0, u_prev);
    traj.assign(s.predicted_trajectory(), s.predicted_trajectory() + (N + 1) * NXB);
}

static void metrics(const std::vector<float>& X, double* min_dist, double* max_row1, double* goal) {
    const int N = (int)X.size() / NXB - 1;
    *min_dist = 1e30; *max_row1 = -1e30;
    for (int k = 1; k <= N; ++k) {
        const float* w = &X[(size_t)k * NXB];
        *min_dist = std::min(*min_dist, std::hypot(w[0] - 2.0, (double)w[1]));
        *max_row1 = std::max(*max_row1, (double)w[4] * w[2] - 1.5);
    }
    *goal = std::hypot(X[(size_t)N * NXB] - 4.0, X[(size_t)N * NXB + 1] - 0.05);
}

template <int ROWS>
__global__ void k_warp_affine_eq(
    float* w_ref, float* w_warp, int W, int n_act,
    const float* col, const float* invrho,
    const float* rhs, const float* Ginv, const float* Acol,
    int N_L, int w_lanes
) {
    const int lane = threadIdx.x & 31;
    if (lane == 0) {
        for (int kl = 0; kl < N_L; ++kl) {
            cuda_mpc::detail::project_affine_subspace<ROWS>(
                w_ref + kl * W, n_act, col, invrho, rhs, Ginv, Acol
            );
        }
    }
    __syncthreads();
    if (lane < w_lanes) {
        const auto sw = cuda_mpc::detail::SubwarpGroup::make(w_lanes, N_L, lane);
        if (sw.group < sw.num_groups) {
            for (int kl = sw.group; kl < N_L; kl += sw.num_groups) {
                cuda_mpc::detail::project_affine_subspace_warp<ROWS>(
                    w_warp + kl * W, n_act, col, invrho, rhs, Ginv, Acol,
                    sw.sub_lane, sw.G, sw.mask
                );
            }
        }
    }
}

template <int ROWS>
static bool test_warp_affine_case(std::mt19937& rng, int N_L, int w_lanes) {
    constexpr int W = 64, n_act = 40;
    std::uniform_real_distribution<float> U(-1.0f, 1.0f);
    std::vector<float> h_w((size_t)N_L * W), h_col(W), h_ir(W), h_rhs(ROWS), h_Ginv(ROWS * ROWS), h_Acol(n_act * ROWS);
    for (float& v : h_w) v = U(rng);
    for (int t = 0; t < n_act; ++t) {
        int c = t + 2;
        std::memcpy(&h_col[t], &c, sizeof(int));
        h_ir[t] = 0.5f + std::fabs(U(rng));
    }
    for (float& v : h_rhs) v = U(rng);
    for (float& v : h_Ginv) v = U(rng) * 0.1f;
    for (float& v : h_Acol) v = U(rng);

    float *d_ref, *d_warp, *d_col, *d_ir, *d_rhs, *d_Ginv, *d_Acol;
    CUDA_MPC_CHECK(cudaMalloc(&d_ref,  h_w.size() * sizeof(float)));
    CUDA_MPC_CHECK(cudaMalloc(&d_warp, h_w.size() * sizeof(float)));
    CUDA_MPC_CHECK(cudaMalloc(&d_col,  W * sizeof(float)));
    CUDA_MPC_CHECK(cudaMalloc(&d_ir,   W * sizeof(float)));
    CUDA_MPC_CHECK(cudaMalloc(&d_rhs,  ROWS * sizeof(float)));
    CUDA_MPC_CHECK(cudaMalloc(&d_Ginv, ROWS * ROWS * sizeof(float)));
    CUDA_MPC_CHECK(cudaMalloc(&d_Acol, n_act * ROWS * sizeof(float)));
    CUDA_MPC_CHECK(cudaMemcpy(d_ref,  h_w.data(),    h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_MPC_CHECK(cudaMemcpy(d_warp, h_w.data(),    h_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_MPC_CHECK(cudaMemcpy(d_col,  h_col.data(),  W * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_MPC_CHECK(cudaMemcpy(d_ir,   h_ir.data(),   W * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_MPC_CHECK(cudaMemcpy(d_rhs,  h_rhs.data(),  ROWS * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_MPC_CHECK(cudaMemcpy(d_Ginv, h_Ginv.data(), ROWS * ROWS * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_MPC_CHECK(cudaMemcpy(d_Acol, h_Acol.data(), n_act * ROWS * sizeof(float), cudaMemcpyHostToDevice));

    k_warp_affine_eq<ROWS><<<1, 32>>>(d_ref, d_warp, W, n_act, d_col, d_ir, d_rhs, d_Ginv, d_Acol, N_L, w_lanes);
    CUDA_MPC_CHECK(cudaDeviceSynchronize());

    std::vector<float> o_ref(h_w.size()), o_warp(h_w.size());
    CUDA_MPC_CHECK(cudaMemcpy(o_ref.data(),  d_ref,  h_w.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_MPC_CHECK(cudaMemcpy(o_warp.data(), d_warp, h_w.size() * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(d_ref); cudaFree(d_warp); cudaFree(d_col); cudaFree(d_ir); cudaFree(d_rhs); cudaFree(d_Ginv); cudaFree(d_Acol);

    float max_err = 0.0f;
    for (size_t i = 0; i < o_ref.size(); ++i) max_err = std::max(max_err, std::fabs(o_ref[i] - o_warp[i]));
    return max_err == 0.0f;
}

int main() {
    std::mt19937 rng(11);
    bool ok = true;
    ok &= test_projection<NLAN>(rng, "analytic", 2e-4);
    ok &= test_projection<NLFD>(rng, "fin-diff", 2e-3);

    bool warp_ok = true;
    for (int nl : {1, 2, 3, 5, 17}) {
        warp_ok &= test_warp_affine_case<4>(rng, nl, 32);
        warp_ok &= test_warp_affine_case<7>(rng, nl, 32);
        warp_ok &= test_warp_affine_case<9>(rng, nl, 32);
        warp_ok &= test_warp_affine_case<15>(rng, nl, 32);
    }
    warp_ok &= test_warp_affine_case<4>(rng, 2, 4);
    warp_ok &= test_warp_affine_case<15>(rng, 2, 18);
    printf("[warp] affine subspace warp vs 1-lane (bit-identical): %s\n", warp_ok ? "ok" : "FAIL");
    ok &= warp_ok;

    using Free = cuda_mpc::BoxConstraint<PointMass>;
    using CAN  = cuda_mpc::CompositeConstraint<PointMass, cuda_mpc::BoxSet<PointMass>, NLAN>;
    using CFD  = cuda_mpc::CompositeConstraint<PointMass, cuda_mpc::BoxSet<PointMass>, NLFD>;
    std::vector<float> tf, ta, tfd, taa;
    run_mpc<Free>(false, tf);
    run_mpc<CAN>(false, ta);
    run_mpc<CFD>(false, tfd);
    run_mpc<CAN>(true, taa);
    double d, r1, g;
    metrics(tf, &d, &r1, &g);
    printf("[mpc]  unconstrained          min dist to disk center = %.4f (r 0.6)\n", d);
    const bool crosses = d < 0.3;
    bool mpc_ok = crosses;
    for (auto* t : {&ta, &tfd, &taa}) {
        metrics(*t, &d, &r1, &g);
        const char* name = (t == &ta) ? "analytic, uniform" : (t == &tfd) ? "fin-diff, uniform" : "analytic, aniso  ";
        const bool row_ok = d > 0.6 - 2e-3 && r1 < 2e-3 && g < 0.2;
        printf("[mpc]  %s      min dist = %.4f (r 0.6) | max a_x v_x - 1.5 = %+.2e | goal dist %.3f  %s\n",
               name, d, r1, g, row_ok ? "ok" : "FAIL");
        mpc_ok &= row_ok;
    }
    double fd_vs_an = 0.0;
    for (size_t i = 0; i < ta.size(); ++i) fd_vs_an = std::max(fd_vs_an, (double)std::fabs(ta[i] - tfd[i]));
    printf("[mpc]  analytic vs finite-difference Jacobian: max |traj diff| = %.2e\n", fd_vs_an);
    mpc_ok &= fd_vs_an < 5e-3;
    printf("[mpc]  %s\n", mpc_ok ? "ok" : "FAIL");
    ok &= mpc_ok;

    printf("%s\n", ok ? "NONLINEAR_INEQUALITY_TEST PASS" : "NONLINEAR_INEQUALITY_TEST FAIL");
    return ok ? 0 : 1;
}
