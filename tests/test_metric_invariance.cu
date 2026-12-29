// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/Robora-Lab/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
// B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
// arXiv:2608.03051, 2026.
//
// Regression test: constraint projections must be exact in the ADMM metric R = diag(RhoVec)
// for ANY (anisotropic) RhoVec and preconditioner E.
//
//  1. Projection unit tests (random anisotropic RhoVec, non-unit E): every projection P(y)
//     onto a convex set C must be feasible and satisfy the variational inequality
//     (y - P)^T R (x - P) <= 0 for feasible x (checked along sampled feasible directions).
//     Covers OBCA pair disks, the joint projection of 3D OBCA, swarm truncated dual cones and swarm Hildreth half-spaces.
//  2. OBCA end-to-end: an exact ADMM converges to the same QP optimum for any RhoVec, so a
//     uniform and an anisotropic dual RhoVec must agree up to the float32 floor of this
//     degenerate problem (~2e-2; two uniform RhoVec scales differ by ~1.4e-2). A biased pair
//     update converges to a different point (~0.95 before the fix).

#include <cuda_mpc/cuda_mpc.cuh>
#include <cstdio>
#include <cmath>
#include <random>

// ============================================================
//  Models
// ============================================================
struct BicycleOBCA {
    static constexpr int NX = 4, NU_CTRL = 2, NU = NU_CTRL + 2 * 8;
    struct Params { float L = 2.5f; };
    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params& p) {
        dx[0] = x[3] * cosf(x[2]); dx[1] = x[3] * sinf(x[2]);
        dx[2] = (x[3] * tanf(u[1])) / p.L; dx[3] = u[0];
    }
    __host__ __device__ static void jacobian(const float* x, const float* u, float* Jx, float* Ju, const Params& p) {
        for (int i = 0; i < NX * NX; ++i) Jx[i] = 0.0f;
        for (int i = 0; i < NX * NU_CTRL; ++i) Ju[i] = 0.0f;
        const float st = sinf(x[2]), ct = cosf(x[2]), cd = cosf(u[1]);
        Jx[0 * NX + 2] = -x[3] * st; Jx[0 * NX + 3] = ct;
        Jx[1 * NX + 2] =  x[3] * ct; Jx[1 * NX + 3] = st;
        Jx[2 * NX + 3] = tanf(u[1]) / p.L;
        Ju[2 * NU_CTRL + 1] = x[3] / (p.L * cd * cd); Ju[3 * NU_CTRL + 0] = 1.0f;
    }
};

template <int NA>
struct Swarm {
    static constexpr int NP = NA * (NA - 1) / 2;
    static constexpr int NX = 4 * NA, NU_CTRL = 2 * NA, NU = NU_CTRL + 3 * NP;
    static constexpr bool IS_LTI = true;
    using Params = cuda_mpc::EmptyParams;
    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params&) {
        for (int a = 0; a < NA; ++a) {
            dx[a * 4] = x[a * 4 + 2]; dx[a * 4 + 1] = x[a * 4 + 3];
            dx[a * 4 + 2] = u[a * 2]; dx[a * 4 + 3] = u[a * 2 + 1];
        }
    }
    __host__ __device__ static void jacobian(const float*, const float*, float* Jx, float* Ju, const Params&) {
        for (int i = 0; i < NX * NX; ++i) Jx[i] = 0.0f;
        for (int i = 0; i < NX * NU; ++i) Ju[i] = 0.0f;
    }
};

using OBCA2   = cuda_mpc::OBCAConstraint<BicycleOBCA, 2, 0, 1, 2>;
using SwM     = Swarm<3>;
using SwCons  = cuda_mpc::MultiAgentCollisionConstraint<SwM, 3, 4000>;
constexpr int SW_NXB = SwM::NX + SwM::NU;
using SwSV    = cuda_mpc::SolverVectors<SW_NXB, SwM::NU>;

// ============================================================
//  Device drivers (one thread per random trial)
// ============================================================
__global__ void k_obca_pairs(int n, float* s, const float* data, OBCA2::Params p) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    OBCA2::project_pairs(s + t * OBCA2::PAIRS, data + (size_t)t * OBCA2::DATA_SIZE, p);
}

__global__ void k_swarm(int n, int copy, float* w, const float* data, const SwSV* sv, SwCons::Params p) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    SwCons::project_stage(copy, w + (size_t)t * SW_NXB, data + (size_t)t * SwCons::DATA_SIZE, sv + t, p);
}

// ============================================================
//  Host variational-inequality checker
// ============================================================
// P must be feasible, and for random feasible perturbations x = P + eps * d the normalized
// metric inner product cos = (y - P)^T W (x - P) / (||y - P||_W ||x - P||_W) must be <= ~0.
template <typename Feasible>
static void vi_check(int dim, const std::vector<double>& y, const std::vector<double>& P,
                     const std::vector<double>& W, Feasible feasible, std::mt19937& rng,
                     double& worst_cos, double& worst_viol) {
    std::normal_distribution<double> nd(0.0, 1.0);
    worst_viol = std::max(worst_viol, feasible(P.data()));
    double ny = 0.0;
    for (int i = 0; i < dim; ++i) ny += W[i] * (y[i] - P[i]) * (y[i] - P[i]);
    ny = std::sqrt(ny);
    if (ny < 1e-6) return; // y already feasible: P == y
    std::vector<double> x(dim);
    for (int s = 0; s < 400; ++s) {
        const double eps = (s % 4 == 0) ? 1e-1 : ((s % 4 == 1) ? 1e-2 : ((s % 4 == 2) ? 1e-3 : 3e-1));
        double nd2 = 0.0, dot = 0.0;
        for (int i = 0; i < dim; ++i) x[i] = P[i] + eps * nd(rng);
        if (feasible(x.data()) > 0.0) continue;
        for (int i = 0; i < dim; ++i) {
            dot += (y[i] - P[i]) * W[i] * (x[i] - P[i]);
            nd2 += W[i] * (x[i] - P[i]) * (x[i] - P[i]);
        }
        worst_cos = std::max(worst_cos, dot / (ny * std::sqrt(nd2) + 1e-30));
    }
}

static bool test_obca_pairs(std::mt19937& rng) {
    constexpr int T = 4000, PR = OBCA2::PAIRS, DS = OBCA2::DATA_SIZE;
    std::uniform_real_distribution<float> uw(0.1f, 10.0f), uy(-3.0f, 3.0f);
    std::vector<float> s(T * PR), data((size_t)T * DS, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int p = 0; p < PR; ++p) {
            s[t * PR + p] = uy(rng);
            data[(size_t)t * DS + OBCA2::CD_RP + p] = (t % 8 == 0) ? 2.0f : uw(rng); // include uniform weights
        }
    }
    const std::vector<float> y = s;
    float *ds, *dd;
    CUDA_MPC_CHECK(cudaMalloc(&ds, s.size() * sizeof(float)));
    CUDA_MPC_CHECK(cudaMalloc(&dd, data.size() * sizeof(float)));
    CUDA_MPC_CHECK(cudaMemcpy(ds, s.data(), s.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_MPC_CHECK(cudaMemcpy(dd, data.data(), data.size() * sizeof(float), cudaMemcpyHostToDevice));
    k_obca_pairs<<<(T + 127) / 128, 128>>>(T, ds, dd, OBCA2::Params{});
    CUDA_MPC_CHECK(cudaMemcpy(s.data(), ds, s.size() * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(ds); cudaFree(dd);

    double worst_cos = -1.0, worst_viol = 0.0;
    auto feas = [](const double* v) { return std::sqrt(v[0] * v[0] + v[1] * v[1]) - 1.0; };
    for (int t = 0; t < T; ++t) {
        for (int m = 0; m < PR / 2; ++m) {
            std::vector<double> Y = {y[t * PR + 2 * m], y[t * PR + 2 * m + 1]};
            std::vector<double> P = {s[t * PR + 2 * m], s[t * PR + 2 * m + 1]};
            std::vector<double> W = {data[(size_t)t * DS + OBCA2::CD_RP + 2 * m], data[(size_t)t * DS + OBCA2::CD_RP + 2 * m + 1]};
            vi_check(2, Y, P, W, feas, rng, worst_cos, worst_viol);
        }
    }
    const bool ok = worst_cos < 2e-3 && worst_viol < 2e-5;
    printf("[proj] OBCA pair disk (weighted)           worst VI cos = %+.2e  worst infeasibility = %.2e  %s\n",
           worst_cos, worst_viol, ok ? "ok" : "FAIL");
    return ok;
}

static bool test_swarm(std::mt19937& rng, int copy) {
    constexpr int T = 1500, NXB = SW_NXB, DS = SwCons::DATA_SIZE, NP = SwM::NP, D0 = SwM::NX + SwM::NU_CTRL;
    std::uniform_real_distribution<float> ur(0.2f, 8.0f), ue(0.4f, 2.5f), uy(-2.0f, 2.0f), uang(0.0f, 6.2831853f);
    std::vector<float> w((size_t)T * NXB), data((size_t)T * DS);
    std::vector<SwSV> sv(T);
    for (int t = 0; t < T; ++t) {
        const bool uniform = (t % 10 == 0);
        for (int i = 0; i < NXB; ++i) {
            sv[t].RhoVec[i]  = uniform ? 3.0f : ur(rng);
            sv[t].EVec[i]    = uniform ? 1.0f : ue(rng);
            sv[t].EInvVec[i] = 1.0f / sv[t].EVec[i];
            sv[t].XMin[i] = -1e7f; sv[t].XMax[i] = 1e7f;
            w[(size_t)t * NXB + i] = uy(rng) * sv[t].EVec[i];
        }
        for (int c = 0; c < NP; ++c) {
            const float a = uang(rng);
            float* d = &data[(size_t)t * DS + 5 * c];
            d[0] = cosf(a); d[1] = sinf(a); d[2] = uy(rng); d[3] = uy(rng); d[4] = uy(rng);
        }
    }
    const std::vector<float> y = w;
    SwCons::Params p; p.radius = 0.5f; p.hildreth_tol = 0.0f;
    float *dw, *dd; SwSV* dsv;
    CUDA_MPC_CHECK(cudaMalloc(&dw, w.size() * sizeof(float)));
    CUDA_MPC_CHECK(cudaMalloc(&dd, data.size() * sizeof(float)));
    CUDA_MPC_CHECK(cudaMalloc(&dsv, sv.size() * sizeof(SwSV)));
    CUDA_MPC_CHECK(cudaMemcpy(dw, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_MPC_CHECK(cudaMemcpy(dd, data.data(), data.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_MPC_CHECK(cudaMemcpy(dsv, sv.data(), sv.size() * sizeof(SwSV), cudaMemcpyHostToDevice));
    k_swarm<<<(T + 63) / 64, 64>>>(T, copy, dw, dd, dsv, p);
    CUDA_MPC_CHECK(cudaMemcpy(w.data(), dw, w.size() * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(dw); cudaFree(dd); cudaFree(dsv);

    double worst_cos = -1.0, worst_viol = 0.0;
    for (int t = 0; t < T; ++t) {
        const SwSV& v = sv[t];
        std::vector<double> Y(NXB), P(NXB), W(NXB);
        for (int i = 0; i < NXB; ++i) { Y[i] = y[(size_t)t * NXB + i]; P[i] = w[(size_t)t * NXB + i]; W[i] = v.RhoVec[i]; }
        const float* dt = &data[(size_t)t * DS];
        if (copy == 2) {
            // {||lambda_phys|| <= mu_phys <= 1} for every pair, in scaled coordinates
            auto feas = [&](const double* x) {
                double worst = -1e30;
                for (int c = 0; c < NP; ++c) {
                    const int db = D0 + 3 * c;
                    const double lx = x[db] / v.EVec[db], ly = x[db + 1] / v.EVec[db + 1], mu = x[db + 2] / v.EVec[db + 2];
                    worst = std::max(worst, std::max(std::sqrt(lx * lx + ly * ly) - mu, mu - 1.0));
                }
                return worst;
            };
            vi_check(NXB, Y, P, W, feas, rng, worst_cos, worst_viol);
        } else {
            // Linearized pair half-spaces g_c^T x >= d4_c in physical coordinates
            auto feas = [&](const double* x) {
                double worst = -1e30;
                int c = 0;
                for (int ai = 0; ai < 3; ++ai) for (int aj = ai + 1; aj < 3; ++aj, ++c) {
                    const int db = D0 + 3 * c;
                    const float* d = dt + 5 * c;
                    const double gx = d[0] * (x[ai * 4] / v.EVec[ai * 4] - x[aj * 4] / v.EVec[aj * 4]);
                    const double gy = d[1] * (x[ai * 4 + 1] / v.EVec[ai * 4 + 1] - x[aj * 4 + 1] / v.EVec[aj * 4 + 1]);
                    const double gl = d[2] * x[db] / v.EVec[db] + d[3] * x[db + 1] / v.EVec[db + 1]
                                    - 2.0 * p.radius * x[db + 2] / v.EVec[db + 2];
                    worst = std::max(worst, (double)d[4] - (gx + gy + gl));
                }
                return worst;
            };
            vi_check(NXB, Y, P, W, feas, rng, worst_cos, worst_viol);
        }
    }
    const bool ok = worst_cos < 2e-3 && worst_viol < 2e-4;
    printf("[proj] Swarm %-31s worst VI cos = %+.2e  worst infeasibility = %.2e  %s\n",
           copy == 2 ? "truncated dual cone (weighted)" : "Hildreth half-spaces (weighted)", worst_cos, worst_viol, ok ? "ok" : "FAIL");
    return ok;
}

// ============================================================
//  3D OBCA: joint projection of an obstacle copy, pose Jacobian
// ============================================================
struct Body3D {
    static constexpr int NX = 13, NU_CTRL = 4, NU = 4 + 24;
    struct Params {};
    __host__ __device__ static void dynamics(const float*, const float*, float*, const Params&) {}
    __host__ __device__ static void jacobian(const float*, const float*, float*, float*, const Params&) {}
};
using Quat = cuda_mpc::QuaternionPose<13, 0, 1, 2, 3, 4, 5, 6>;
struct QuatFD { // the same pose without its analytic Jacobian: finite differences
    using Params = Quat::Params;
    __host__ __device__ static void eval(const float* x, const Params& p, float* pos, float* R) { Quat::eval(x, p, pos, R); }
};
using OB3 = cuda_mpc::OBCA3DConstraint<Body3D, 2, Quat>;
constexpr int NB3 = OB3::NX_BAR;
using SV3 = cuda_mpc::SolverVectors<NB3, Body3D::NU>;

__global__ void k_obca3d(int n, const float* wbar, float* w, float* data, const SV3* sv, OB3::Params p) {
    const int t = blockIdx.x;
    if (t >= n || threadIdx.x != 0) return;
    float* d = data + (size_t)t * OB3::DATA_SIZE;
    OB3::linearize(0, wbar + t * NB3, wbar + t * NB3, sv, p, d);
    OB3::project_stage(1 + t % 2, w + t * NB3, d, sv, p);
}

// The 4 constraint functions of obstacle m, from their definition: G^T mu + R^T A^T lambda, and the distance
static void obca3d_rows(const std::vector<double>& z, int m, const OB3::Params& p, double out[4]) {
    const double w = z[3], a = z[4], b = z[5], c = z[6], s = 2 / (w * w + a * a + b * b + c * c);
    const double R[9] = {1 - s * (b * b + c * c), s * (a * b - w * c), s * (a * c + w * b), s * (a * b + w * c), 1 - s * (a * a + c * c),
                         s * (b * c - w * a), s * (a * c - w * b), s * (b * c + w * a), 1 - s * (a * a + b * b)};
    const double *l = &z[17 + 12 * m], *mu = l + 6;
    const float* Ro = p.obs_rot + 9 * m;
    double L[3];
    for (int i = 0; i < 3; ++i) L[i] = Ro[3 * i] * (l[0] - l[1]) + Ro[3 * i + 1] * (l[2] - l[3]) + Ro[3 * i + 2] * (l[4] - l[5]);
    out[3] = 0;
    for (int r = 0; r < 3; ++r) {
        out[r] = mu[2 * r] - mu[2 * r + 1] + R[r] * L[0] + R[3 + r] * L[1] + R[6 + r] * L[2];
        out[3] += L[r] * (z[r] - p.obs_center[3 * m + r]) - p.obs_half[3 * m + r] * (l[2 * r] + l[2 * r + 1])
                - p.ego_g[2 * r] * mu[2 * r] - p.ego_g[2 * r + 1] * mu[2 * r + 1];
    }
}

// The projected point satisfies the KKT conditions of min ||w - w0||_R over the linearized constraints
static bool test_obca3d(std::mt19937& rng) {
    constexpr int T = 2000;
    std::uniform_real_distribution<float> U(-1.0f, 1.0f);
    OB3::Params p;
    for (int m = 0; m < 2; ++m) {
        float x[13] = {}, pos[3];
        for (int i = 3; i < 7; ++i) x[i] = U(rng);
        Quat::eval(x, {}, pos, p.obs_rot + 9 * m);
        for (int i = 0; i < 3; ++i) { p.obs_center[3 * m + i] = U(rng); p.obs_half[3 * m + i] = 0.6f + 0.4f * U(rng); }
    }
    for (float& g : p.ego_g) g = 0.3f + 0.2f * U(rng);

    SV3 sv{};
    for (int i = 0; i < NB3; ++i) { sv.EVec[i] = std::exp(0.5f * U(rng)); sv.EInvVec[i] = 1.0f / sv.EVec[i]; sv.RhoVec[i] = std::exp(2.0f * U(rng)); }
    std::vector<float> wb((size_t)T * NB3), w0(wb.size()), w1(wb.size());
    for (float& v : wb) v = U(rng);
    for (float& v : w0) v = 2.0f * U(rng);
    float *d_wb, *d_w, *d_data;
    SV3* d_sv;
    CUDA_MPC_CHECK(cudaMalloc(&d_wb, wb.size() * sizeof(float)));
    CUDA_MPC_CHECK(cudaMalloc(&d_w, w0.size() * sizeof(float)));
    CUDA_MPC_CHECK(cudaMalloc(&d_data, (size_t)T * OB3::DATA_SIZE * sizeof(float)));
    CUDA_MPC_CHECK(cudaMalloc(&d_sv, sizeof(SV3)));
    CUDA_MPC_CHECK(cudaMemcpy(d_wb, wb.data(), wb.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_MPC_CHECK(cudaMemcpy(d_w, w0.data(), w0.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_MPC_CHECK(cudaMemcpy(d_sv, &sv, sizeof(SV3), cudaMemcpyHostToDevice));
    k_obca3d<<<T, 32>>>(T, d_wb, d_w, d_data, d_sv, p);
    CUDA_MPC_CHECK(cudaDeviceSynchronize());
    CUDA_MPC_CHECK(cudaMemcpy(w1.data(), d_w, w1.size() * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(d_wb); cudaFree(d_w); cudaFree(d_data); cudaFree(d_sv);

    double feas = 0, stat = 0, comp = 0;
    int n_act = 0;
    for (int t = 0; t < T; ++t) {
        std::vector<double> z(NB3), J[4], g(NB3);
        double res[4], gn = 0;
        for (int i = 0; i < NB3; ++i) z[i] = (double)wb[t * NB3 + i] * sv.EInvVec[i];
        for (auto& r : J) r.assign(NB3, 0.0);
        obca3d_rows(z, t % 2, p, res);
        res[3] -= p.d_min;
        for (int i = 0; i < NB3; ++i) {
            const double z0 = z[i], h = 1e-5;
            double fp[4], fm[4];
            z[i] = z0 + h; obca3d_rows(z, t % 2, p, fp);
            z[i] = z0 - h; obca3d_rows(z, t % 2, p, fm);
            z[i] = z0;
            for (int r = 0; r < 4; ++r) {
                J[r][i] = (fp[r] - fm[r]) / (2 * h) * sv.EInvVec[i];
                res[r] += J[r][i] * ((double)w1[t * NB3 + i] - wb[t * NB3 + i]); // linearized rows at the projection
            }
            g[i] = sv.RhoVec[i] * ((double)w1[t * NB3 + i] - w0[t * NB3 + i]);
            gn  += g[i] * g[i];
        }
        // R (w1 - w0) = J^T y with y_3 >= 0 and y_3 * distance = 0: y by least squares, then the residual
        double A[4][5] = {}, y[4], rr = 0;
        for (int r = 0; r < 4; ++r)
            for (int i = 0; i < NB3; ++i) {
                for (int q = 0; q < 4; ++q) A[r][q] += J[r][i] * J[q][i];
                A[r][4] += J[r][i] * g[i];
            }
        for (int c = 0; c < 4; ++c)
            for (int r = 0; r < 4; ++r) {
                const double k = A[r][c] / A[c][c];
                if (r != c) for (int q = c; q < 5; ++q) A[r][q] -= k * A[c][q];
            }
        for (int r = 0; r < 4; ++r) y[r] = A[r][4] / A[r][r];
        for (int i = 0; i < NB3; ++i) {
            double v = g[i];
            for (int r = 0; r < 4; ++r) v -= J[r][i] * y[r];
            rr += v * v;
        }
        gn = std::sqrt(gn) + 1e-6;
        feas = std::max({feas, std::fabs(res[0]), std::fabs(res[1]), std::fabs(res[2]), -res[3]});
        stat = std::max(stat, std::sqrt(rr) / gn);
        comp = std::max({comp, -y[3] / gn, std::fabs(y[3] * res[3]) / gn});
        n_act += res[3] < 1e-3;
    }

    double jerr = 0;
    for (int t = 0; t < 200; ++t) {
        float x[13], pos[3], R[9], J[2][39], F[2][39], n2 = 0;
        for (float& v : x) v = U(rng);
        for (int i = 3; i < 7; ++i) n2 += x[i] * x[i];
        for (int i = 3; i < 7; ++i) x[i] /= std::sqrt(n2);
        Quat::eval(x, {}, pos, R);
        OB3::pose_jacobian(x, {}, R, J[0], J[1]);
        cuda_mpc::OBCA3DConstraint<Body3D, 2, QuatFD>::pose_jacobian(x, {}, R, F[0], F[1]);
        for (int i = 0; i < 39; ++i) jerr = std::max({jerr, (double)std::fabs(J[0][i] - F[0][i]), (double)std::fabs(J[1][i] - F[1][i])});
    }
    // {lambda >= 0, ||A^T lambda|| <= 1}: (l0 - l) / r = nu * (+-d) - m with nu, m >= 0, m . l = 0, nu (||d|| - 1) = 0
    double nerr = 0;
    int n_norm = 0;
    for (int t = 0; t < 20000; ++t) {
        float l[6], l0[6], r[6];
        const float size = (t % 5 == 0) ? 30.0f : 2.0f;
        for (int i = 0; i < 6; ++i) { l0[i] = l[i] = size * U(rng); r[i] = (t % 4 == 0) ? 0.5f : std::exp(2.0f * U(rng)); }
        cuda_mpc::detail::project_obca_normal<1>(l, r);
        double d[3], dn = 0, num = 0, den = 1e-12;
        for (int i = 0; i < 3; ++i) { d[i] = (double)l[2 * i] - l[2 * i + 1]; dn += d[i] * d[i]; }
        dn = std::sqrt(dn);
        for (int i = 0; i < 6; ++i) {
            const double c = (i & 1) ? -d[i / 2] : d[i / 2];
            if (l[i] > 0) { num += c * ((double)l0[i] - l[i]) / r[i]; den += c * c; }
        }
        const double nu = num / den, scale = size / 0.13; // largest gradient size: |l0| / r
        nerr = std::max({nerr, dn - 1.0, -nu / scale, dn < 1.0 - 1e-4 ? std::fabs(nu) / scale : 0.0});
        for (int i = 0; i < 6; ++i) {
            const double g = ((double)l0[i] - l[i]) / r[i] - nu * ((i & 1) ? -d[i / 2] : d[i / 2]);
            nerr = std::max({nerr, -(double)l[i], (l[i] > 0 ? std::fabs(g) : g) / scale});
        }
        n_norm += nu > 1e-3;
    }
    const bool ok = feas < 2e-3 && stat < 2e-3 && comp < 2e-3 && n_act > T / 10 && n_act < 9 * T / 10 && jerr < 2e-3 && nerr < 1e-4;
    printf("[proj] 3D OBCA joint projection            infeasibility %.1e  stationarity %.1e  complementarity %.1e  (%d of %d active)  "
           "pose Jacobian %.1e  dual norm %.1e (%d of 20000 active)  %s\n", feas, stat, comp, n_act, T, jerr, nerr, n_norm, ok ? "ok" : "FAIL");
    return ok;
}

// ============================================================
//  OBCA end-to-end metric invariance
// ============================================================
static std::vector<float> solve_obca(bool anisotropic, std::vector<float>& traj_out) {
    constexpr int NXB = 22, N = 30;
    cuda_mpc::MPCSolver<BicycleOBCA, OBCA2> s(N);
    OBCA2::Params cp;
    const float omin[4] = {-2.0f, 1.5f, -2.0f, -4.5f}, omax[4] = {2.0f, 4.5f, 2.0f, -1.5f};
    for (int i = 0; i < 4; ++i) { cp.obs_min[i] = omin[i]; cp.obs_max[i] = omax[i]; }
    cp.ego_g[0] = 3.5f; cp.ego_g[1] = 1.0f; cp.ego_g[2] = 1.0f; cp.ego_g[3] = 1.0f; cp.d_min = 0.25f;
    s.set_constraint_params(cp);

    std::vector<float> Q(NXB, 0.0f), QT(NXB, 0.0f), xmin(NXB, -1e7f), xmax(NXB, 1e7f);
    const float q[4] = {3, 3, 100, 0}, qt[4] = {10, 10, 100, 0.1f};
    for (int i = 0; i < 4; ++i) { Q[i] = q[i]; QT[i] = qt[i]; }
    Q[4] = QT[4] = 1.0f; Q[5] = QT[5] = 5.0f;
    xmin[5] = -0.6f; xmax[5] = 0.6f;
    for (int i = 6; i < NXB; ++i) xmin[i] = 0.0f;

    std::vector<float> rx(4, 1000.0f), ru(18, 1000.0f);
    if (anisotropic) {
        for (int i = 2; i < 18; ++i) ru[i] = 300.0f + 397.0f * (float)((i * 7) % 11); // distinct per dual
    }
    s.set_cost_and_bounds(Q, QT, xmin, xmax, rx, ru, {0.0f, 0.0f}, 0.1f);
    cuda_mpc::SolverOptions o;
    o.sqp_iterations = 1; o.admm_iterations = 240000; o.dt = 0.1f;
    o.exit_tol = 0.0f; o.rel_tol = 0.0f; o.initial_guess = cuda_mpc::InitialGuess::HoldState;
    s.set_options(o);
    s.set_constant_reference({0.0f, 0.0f, 0.0f, 0.0f});

    // Car's top-left corner sits diagonally below-right of the upper box's corner, so the
    // separating direction is diagonal and BOTH pair differences of obstacle 0 are nonzero.
    // Obstacle 0: lambda on its +x and -y faces, ego mu on -x and +y. Obstacle 1 (below): +y face.
    std::vector<float> x = {3.2f, 0.3f, 0.0f, -2.0f};
    const float h = 0.70710678f;
    std::vector<float> u(18, 0.0f);
    u[2 + 0] = h; u[2 + 3] = h; u[2 + 4 + 1] = h; u[2 + 4 + 2] = h;
    u[10 + 2] = 1.0f; u[10 + 4 + 3] = 1.0f;
    auto uo = s.solve(x, u);
    const float* tr = s.predicted_trajectory();
    traj_out.assign(tr, tr + (size_t)(N + 1) * NXB);
    return uo;
}

int main() {
    std::mt19937 rng(1234);
    bool ok = true;
    ok &= test_obca_pairs(rng);
    ok &= test_obca3d(rng);
    ok &= test_swarm(rng, 2);
    ok &= test_swarm(rng, 1);

    std::vector<float> ta, tb;
    auto ua = solve_obca(false, ta);
    auto ub = solve_obca(true, tb);
    float d = 0.0f;
    for (size_t k = 0; k * 22 < ta.size(); ++k)
        for (int i = 0; i < 6; ++i) d = fmaxf(d, fabsf(ta[k * 22 + i] - tb[k * 22 + i]));
    const bool ok_e2e = std::isfinite(d) && d < 0.1f;
    printf("[e2e]  OBCA uniform u=(%.4f, %.4f) | anisotropic u=(%.4f, %.4f) | max |d x,u| = %.3e  %s\n",
           ua[0], ua[1], ub[0], ub[1], d, ok_e2e ? "ok" : "FAIL");
    ok &= ok_e2e;

    printf("%s\n", ok ? "METRIC_INVARIANCE_TEST PASS" : "METRIC_INVARIANCE_TEST FAIL");
    return ok ? 0 : 1;
}
