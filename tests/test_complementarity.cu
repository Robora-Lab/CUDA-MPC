// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/BabakAkbari/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License with Citation Requirement (see LICENSE). Any public work that uses
// this code must cite: B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive
// Control," arXiv:2608.03051, 2026.
//
// Complementarity & vanishing constraint projections vs an independent brute-force reference.
// Each projection's output must be feasible and as close (in the ADMM metric rho * E^2) as the best
// point a float64 grid + compass search finds, for random points, weights rho in [0.2, 8] and
// [1e-2, 1e3], scalings E in [0.4, 2.5] and [0.1, 10], cone slopes, radii, slab directions and penalties.

#include <cuda_mpc/cuda_mpc.cuh>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <vector>

struct DummyModel {
    static constexpr int NX = 4, NU = 4;
    using Params = cuda_mpc::EmptyParams;
    __host__ __device__ static void dynamics(const float*, const float*, float* dx, const Params&) { for (int i = 0; i < NX; ++i) dx[i] = 0; }
    __host__ __device__ static void jacobian(const float*, const float*, float* Jx, float* Ju, const Params&) {
        for (int i = 0; i < NX * NX; ++i) Jx[i] = 0; for (int i = 0; i < NX * NU; ++i) Ju[i] = 0; }
};
constexpr int NXB = 8;
using SV = cuda_mpc::SolverVectors<NXB, 4>;
using Sw   = cuda_mpc::SwitchComplementaritySet<DummyModel, 0, 2, 2, 1, 2, 3, 4>;
using Sw0  = cuda_mpc::SwitchComplementaritySet<DummyModel, 0, 0, 2, 3, 4>;
using VanS = cuda_mpc::SoftVanishingQuadraticSlackSet<DummyModel, 3, 0, 1, 2>;
using VanH = cuda_mpc::VanishingQuadraticSet<DummyModel, 0, 1, 2>;
using Aff  = cuda_mpc::AffineComplementaritySet<DummyModel, 2, 0, 1>;
using Cmp  = cuda_mpc::ComplementaritySet<DummyModel, 0, 1>;

template <typename C>
__global__ void k(int n, float* w, const SV* sv, const typename C::Params* p) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n) C::project_stage(0, w + (size_t)t * NXB, nullptr, sv + t, p[t]);
}
template <typename C>
std::vector<float> run(const std::vector<float>& w, const std::vector<SV>& sv, const std::vector<typename C::Params>& p) {
    int T = (int)sv.size(); float* dw; SV* ds; typename C::Params* dp;
    cudaMalloc(&dw, w.size() * 4); cudaMalloc(&ds, T * sizeof(SV)); cudaMalloc(&dp, T * sizeof(typename C::Params));
    cudaMemcpy(dw, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(ds, sv.data(), T * sizeof(SV), cudaMemcpyHostToDevice);
    cudaMemcpy(dp, p.data(), T * sizeof(typename C::Params), cudaMemcpyHostToDevice);
    k<C><<<(T + 127) / 128, 128>>>(T, dw, ds, dp);
    std::vector<float> out(w.size()); cudaMemcpy(out.data(), dw, w.size() * 4, cudaMemcpyDeviceToHost);
    cudaFree(dw); cudaFree(ds); cudaFree(dp); return out;
}

// Minimize f over a box by grid then compass search; returns min value.
double minimize(int D, const std::vector<double>& lo, const std::vector<double>& hi, std::function<double(const double*)> f, int G) {
    std::vector<double> best(D), x(D); double fb = 1e300;
    std::vector<int> idx(D, 0);
    while (true) {
        for (int d = 0; d < D; ++d) x[d] = lo[d] + (hi[d] - lo[d]) * idx[d] / (G - 1);
        double v = f(x.data()); if (v < fb) { fb = v; best = x; }
        int d = 0; while (d < D && ++idx[d] == G) { idx[d] = 0; ++d; } if (d == D) break;
    }
    // multi-start compass from the best few would be better; refine best with shrinking steps
    std::vector<double> step(D); for (int d = 0; d < D; ++d) step[d] = (hi[d] - lo[d]) / (G - 1);
    for (int it = 0; it < 4000; ++it) {
        bool imp = false;
        for (int d = 0; d < D; ++d) for (int sgn = -1; sgn <= 1; sgn += 2) {
            x = best; x[d] = std::min(hi[d], std::max(lo[d], x[d] + sgn * step[d]));
            double v = f(x.data()); if (v < fb) { fb = v; best = x; imp = true; }
        }
        if (!imp) { bool tiny = true; for (int d = 0; d < D; ++d) { step[d] *= 0.5; if (step[d] > 1e-12 * (1 + std::abs(hi[d] - lo[d]))) tiny = false; } if (tiny) break; }
    }
    return fb;
}

struct Stat { double feas = 0, excess = 0; int bad = 0, n = 0; double worst_rel = 0; };
// Feasible to 1e-5; no case 0.1 % costlier than the reference with moderate weights; with weight
// ratios up to 1e7 (float32 limit) at most 0.5 % of the cases, none 2 % costlier
static bool g_ok = true;
static bool g_extreme = false;
void report(const char* name, const Stat& s) {
    const bool ok = s.feas < 1e-5 && (g_extreme ? (s.bad <= s.n / 200 && s.worst_rel < 2e-2) : s.bad == 0);
    printf("[proj] %-30s %-8s n=%d  infeas=%.1e  worst_opt_excess=%.1e  cases>1e-3: %d  %s\n", name,
           g_extreme ? "extreme" : "moderate", s.n, s.feas, s.worst_rel, s.bad, ok ? "ok" : "FAIL");
    g_ok = g_ok && ok;
}

static int run_suite(bool extreme, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> U(0, 1);
    auto logu = [&](double a, double b) { return a * std::pow(b / a, U(rng)); };
    const int T = 600;
    std::vector<SV> sv(T); std::vector<float> w(T * NXB);
    for (int t = 0; t < T; ++t) for (int i = 0; i < NXB; ++i) {
        sv[t].RhoVec[i] = extreme ? logu(1e-2, 1e3) : logu(0.2, 8);
        sv[t].EVec[i] = extreme ? logu(0.1, 10) : logu(0.4, 2.5);
        sv[t].EInvVec[i] = 1.0f / sv[t].EVec[i];
        w[t * NXB + i] = (float)((U(rng) * 4 - 2) * sv[t].EVec[i]);
    }
    auto wt = [&](int t, int i) { return (double)sv[t].RhoVec[i] * sv[t].EVec[i] * sv[t].EVec[i]; };
    auto phys = [&](const std::vector<float>& v, int t, int i) { return (double)v[t * NXB + i] / sv[t].EVec[i]; };
    auto rel = [](double jg, double jb) { return (jg - jb) / std::max(std::abs(jb), 1e-6); };

    // ---- Switch with N_G=2 (SOC), several slopes
    for (float M : {0.3f, 1.0f, 5.0f, 1e4f}) {
        std::vector<Sw::Params> p(T); for (auto& q : p) q.cone_slope = M;
        auto out = run<Sw>(w, sv, p); Stat st;
        for (int t = 0; t < T; ++t) {
            double s0 = phys(w, t, 0), g0[2] = {phys(w, t, 1), phys(w, t, 2)}, r0[2] = {phys(w, t, 3), phys(w, t, 4)};
            double ws = wt(t, 0), wg[2] = {wt(t, 1), wt(t, 2)}, wr[2] = {wt(t, 3), wt(t, 4)};
            double s = phys(out, t, 0), g[2] = {phys(out, t, 1), phys(out, t, 2)}, r[2] = {phys(out, t, 3), phys(out, t, 4)};
            // feasibility: mode0 (s=0,g=0) or mode1 (r=0, ||g||<=M s)
            double f0 = std::max(std::abs(s), std::hypot(g[0], g[1]));
            double f1 = std::max(std::hypot(r[0], r[1]), std::max(0.0, std::hypot(g[0], g[1]) - M * s));
            st.feas = std::max(st.feas, std::min(f0, f1) / (1 + std::abs(s0) + std::hypot(g0[0], g0[1])));
            double jg = ws * (s - s0) * (s - s0); for (int k2 = 0; k2 < 2; ++k2) jg += wg[k2] * (g[k2] - g0[k2]) * (g[k2] - g0[k2]) + wr[k2] * (r[k2] - r0[k2]) * (r[k2] - r0[k2]);
            double j0 = ws * s0 * s0 + wg[0] * g0[0] * g0[0] + wg[1] * g0[1] * g0[1];
            double jr = wr[0] * r0[0] * r0[0] + wr[1] * r0[1] * r0[1];
            double jc;
            if (s0 >= 0 && std::hypot(g0[0], g0[1]) <= M * s0) jc = 0;
            else {
                double rmax = std::hypot(g0[0], g0[1]) + M * std::abs(s0) + 1;
                jc = minimize(2, {0, -M_PI}, {rmax, M_PI}, [&](const double* x) {
                    double t_ = x[0] / M, a = x[0] * cos(x[1]), b = x[0] * sin(x[1]);
                    return ws * (t_ - s0) * (t_ - s0) + wg[0] * (a - g0[0]) * (a - g0[0]) + wg[1] * (b - g0[1]) * (b - g0[1]); }, 81);
            }
            double jb = std::min(j0, jr + jc);
            double e = rel(jg, jb); st.worst_rel = std::max(st.worst_rel, e); st.bad += e > 1e-3; st.n++;
        }
        char nm[64]; snprintf(nm, 64, "Switch N_G=2 slope=%g", M); report(nm, st);
    }
    // ---- Switch N_G=0
    {
        std::vector<Sw0::Params> p(T); auto out = run<Sw0>(w, sv, p); Stat st;
        for (int t = 0; t < T; ++t) {
            double s0 = phys(w, t, 0), r0[2] = {phys(w, t, 3), phys(w, t, 4)};
            double s = phys(out, t, 0), r[2] = {phys(out, t, 3), phys(out, t, 4)};
            double ws = wt(t, 0), wr[2] = {wt(t, 3), wt(t, 4)};
            st.feas = std::max(st.feas, std::max(-s, std::min(std::abs(s), std::hypot(r[0], r[1]))));
            double jg = ws * (s - s0) * (s - s0) + wr[0] * (r[0] - r0[0]) * (r[0] - r0[0]) + wr[1] * (r[1] - r0[1]) * (r[1] - r0[1]);
            double sp = std::max(0.0, s0);
            double jb = std::min(ws * s0 * s0, ws * (sp - s0) * (sp - s0) + wr[0] * r0[0] * r0[0] + wr[1] * r0[1] * r0[1]);
            double e = rel(jg, jb); st.worst_rel = std::max(st.worst_rel, e); st.bad += e > 1e-3; st.n++;
        }
        report("Switch N_G=0", st);
    }
    // ---- Vanishing soft & hard, ball and rank-1
    std::uniform_real_distribution<double> Ur(0.2, 1.5), Uc(-0.5, 0.5), Ud(-1.5, 1.5);
    for (int hard = 0; hard <= 1; ++hard) for (int rank1 = 0; rank1 <= 1; ++rank1) {
        std::vector<VanS::Params> p(T);
        for (auto& q : p) { q.penalty = (U(rng) < 0.3) ? 0.0f : (float)(2.0 * U(rng)); q.radius = Ur(rng); q.center[0] = Uc(rng); q.center[1] = Uc(rng); if (rank1) { q.dir[0] = Ud(rng); q.dir[1] = Ud(rng); } }
        std::vector<float> out;
        if (hard) { std::vector<VanH::Params> ph(T); for (int t = 0; t < T; ++t) { ph[t].radius = p[t].radius; for (int d = 0; d < 2; ++d) { ph[t].center[d] = p[t].center[d]; ph[t].dir[d] = p[t].dir[d]; } } out = run<VanH>(w, sv, ph); }
        else out = run<VanS>(w, sv, p);
        Stat st;
        for (int t = 0; t < T; ++t) {
            const auto& q = p[t];
            double s0 = phys(w, t, 0), u0[2] = {phys(w, t, 1) - q.center[0], phys(w, t, 2) - q.center[1]}, sg0 = phys(w, t, 3);
            double ws = wt(t, 0), wu[2] = {wt(t, 1), wt(t, 2)}, wsg = wt(t, 3);
            double s = phys(out, t, 0), u[2] = {phys(out, t, 1) - q.center[0], phys(out, t, 2) - q.center[1]}, sg = phys(out, t, 3);
            auto phi = [&](const double* uu) { double v = rank1 ? std::pow(q.dir[0] * uu[0] + q.dir[1] * uu[1], 2) : uu[0] * uu[0] + uu[1] * uu[1]; return v - (double)q.radius * q.radius; };
            double viol = std::max(-s, s * phi(u) - (hard ? 0.0 : sg)); if (!hard) viol = std::max(viol, -sg);
            st.feas = std::max(st.feas, viol / (1 + std::abs(s0)));
            double jg = ws * (s - s0) * (s - s0) + wu[0] * (u[0] - u0[0]) * (u[0] - u0[0]) + wu[1] * (u[1] - u0[1]) * (u[1] - u0[1]);
            if (!hard) jg += wsg * (sg - sg0) * (sg - sg0) + 2.0 * q.penalty * sg;
            // brute: minimize over (s, u1, u2)
            double smax = std::max(0.0, s0) * 1.05 + 1e-9;
            double ub = std::max(std::abs(u0[0]), std::abs(u0[1])) + 3.0;
            auto J = [&](const double* x) {
                double ss = x[0], uu[2] = {x[1], x[2]};
                double c = ws * (ss - s0) * (ss - s0) + wu[0] * (uu[0] - u0[0]) * (uu[0] - u0[0]) + wu[1] * (uu[1] - u0[1]) * (uu[1] - u0[1]);
                double pv = ss * phi(uu);
                if (hard) { if (pv > 0) c += 1e9 * pv + 1e9; }  // infeasible
                else { double sgs = std::max({sg0 - q.penalty / wsg, 0.0, pv}); c += wsg * (sgs - sg0) * (sgs - sg0) + 2.0 * q.penalty * sgs; }
                return c; };
            double jb;
            if (hard) {
                // exact via decomposition: s=0 (u free) vs s=max(0,s0) with u in set (brute 2D)
                double sp = std::max(0.0, s0);
                double jin = minimize(2, {-ub, -ub}, {ub, ub}, [&](const double* uu) {
                    double c = wu[0] * (uu[0] - u0[0]) * (uu[0] - u0[0]) + wu[1] * (uu[1] - u0[1]) * (uu[1] - u0[1]);
                    return phi(uu) > 0 ? c + 1e9 * (1 + phi(uu)) : c; }, 101);
                jb = std::min(ws * s0 * s0, ws * (sp - s0) * (sp - s0) + jin);
            } else jb = minimize(3, {0, -ub, -ub}, {smax, ub, ub}, J, 41);
            double e = rel(jg, jb); st.worst_rel = std::max(st.worst_rel, e); st.bad += e > 1e-3; st.n++;
        }
        char nm[64]; snprintf(nm, 64, "Vanishing %s %s", hard ? "hard" : "soft", rank1 ? "rank-1" : "ball"); report(nm, st);
    }
    // ---- Affine complementarity (brute over x in 2D per branch)
    {
        std::vector<Aff::Params> p(T); std::uniform_real_distribution<double> Ua(-4, 4), Ub(-2, 2);
        for (auto& q : p) { q.a[0] = Ua(rng); q.a[1] = Ua(rng); q.b = Ub(rng); }
        auto out = run<Aff>(w, sv, p); Stat st;
        for (int t = 0; t < T; ++t) {
            const auto& q = p[t];
            double x0[2] = {phys(w, t, 0), phys(w, t, 1)}, s0 = phys(w, t, 2), wx[2] = {wt(t, 0), wt(t, 1)}, ws = wt(t, 2);
            double x[2] = {phys(out, t, 0), phys(out, t, 1)}, s = phys(out, t, 2);
            double ph = q.a[0] * x[0] + q.a[1] * x[1] + q.b;
            st.feas = std::max(st.feas, std::max({-s, -(s + ph), std::abs(s * (s + ph))}) / (1 + std::abs(s0)));
            double jg = ws * (s - s0) * (s - s0) + wx[0] * (x[0] - x0[0]) * (x[0] - x0[0]) + wx[1] * (x[1] - x0[1]) * (x[1] - x0[1]);
            double B = 6;
            auto cx = [&](const double* xx) { return wx[0] * (xx[0] - x0[0]) * (xx[0] - x0[0]) + wx[1] * (xx[1] - x0[1]) * (xx[1] - x0[1]); };
            double j1 = ws * s0 * s0 + minimize(2, {x0[0] - B, x0[1] - B}, {x0[0] + B, x0[1] + B}, [&](const double* xx) {
                double f = q.a[0] * xx[0] + q.a[1] * xx[1] + q.b; return cx(xx) + (f < 0 ? 1e9 * (1 - f) : 0); }, 101);
            double j2 = minimize(2, {x0[0] - B, x0[1] - B}, {x0[0] + B, x0[1] + B}, [&](const double* xx) {
                double f = q.a[0] * xx[0] + q.a[1] * xx[1] + q.b; double ss = -f; return cx(xx) + ws * (ss - s0) * (ss - s0) + (ss < 0 ? 1e9 * (1 - ss) : 0); }, 101);
            double jb = std::min(j1, j2);
            double e = rel(jg, jb); st.worst_rel = std::max(st.worst_rel, e); st.bad += e > 1e-3; st.n++;
        }
        report("AffineComplementarity", st);
    }
    // ---- Plain complementarity
    {
        std::vector<Cmp::Params> p(T); auto out = run<Cmp>(w, sv, p); Stat st;
        for (int t = 0; t < T; ++t) {
            double a0 = w[t * NXB], b0 = w[t * NXB + 1], a = out[t * NXB], b = out[t * NXB + 1];
            double ra = sv[t].RhoVec[0], rb = sv[t].RhoVec[1];
            st.feas = std::max(st.feas, std::max({-a, -b, std::abs(a * b)}));
            double jg = ra * (a - a0) * (a - a0) + rb * (b - b0) * (b - b0);
            double jb = std::min(ra * std::pow(std::max(0.0, a0) - a0, 2) + rb * b0 * b0, ra * a0 * a0 + rb * std::pow(std::max(0.0, b0) - b0, 2));
            double e = rel(jg, jb); st.worst_rel = std::max(st.worst_rel, e); st.bad += e > 1e-3; st.n++;
        }
        report("Complementarity", st);
    }
    return 0;
}

int main() {
    for (unsigned seed : {7u, 11u}) {
        g_extreme = false; run_suite(false, seed);
        g_extreme = true;  run_suite(true, seed);
    }
    printf(g_ok ? "COMPLEMENTARITY_TEST PASS\n" : "COMPLEMENTARITY_TEST FAIL\n");
    return g_ok ? 0 : 1;
}
