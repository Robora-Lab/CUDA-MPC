// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/Robora-Lab/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
// B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
// arXiv:2608.03051, 2026.
//
// Complementarity and vanishing constraints (ComplementaritySet, AffineComplementaritySet,
// SwitchComplementaritySet, VanishingQuadraticSet, SoftVanishingQuadraticSet), e.g. for contact and
// mode switching. The sets are nonconvex; each projection returns the closest point among the set's
// pieces in the ADMM metric.

#pragma once

#include "../common.cuh"

namespace cuda_mpc {

// ============================================
//      COMPLEMENTARITY & VANISHING CONSTRAINTS
// ============================================
// Constraints of mathematical programs with complementarity constraints (MPCCs), e.g. contact,
// friction or mode switches. Each is a consensus-ADMM copy projected under the ADMM metric
// R = diag(RhoVec) in scaled coordinates w = E * x_phys (physical weights wt_k = rho_k * E_k^2).
// All indices are positions in the stage vector z = (x_k, u_{k-1}). The sets are nonconvex, so the
// projections pick the cheapest of the set's pieces, each solved exactly (in closed form, or by a
// safeguarded 1-D root search), and SQP/ADMM converges to a local solution.
//
//   1. ComplementaritySet<Model, IA, IB>                     0 <= z[IA]  perp  z[IB] >= 0
//   2. AffineComplementaritySet<Model, IS, IX...>            0 <= z[IS]  perp  (z[IS] + a^T z[IX...] + b) >= 0
//   3. SwitchComplementaritySet<Model, IS, N_G, N_R, IDX...> (z[IS] = 0, g = 0, r free) U (r = 0, ||g||_2 <= M z[IS])
//   4. VanishingQuadraticSet<Model, IS, IDX...>              z[IS] >= 0, z[IS] * (||z[IDX...] - c||^2 - R^2) <= 0
//   5. SoftVanishingQuadraticSet<Model, IS, IDX...>          the same, softened by a slack sig >= 0:
//                                                            z[IS] * (...) <= sig, with cost penalty * sig
//      (the solver places sig itself; SoftVanishingQuadraticSlackSet<Model, ISIG, IS, IDX...> if you place it)
//   4 and 5 use the rank-1 slab (dir^T (z[IDX...] - c))^2 - R^2 when Params::dir is nonzero.

namespace detail {

// Weighted Lorentz-cone projection, case "on the boundary": the unique root gamma > 0 of
//   g(gamma) = (1 - c*gamma) * r(gamma) - s*t0,  r(gamma) = ||(wt_k x0_k / (wt_k + gamma))_k||_2,  c = s^2 / wt_t,
// which is strictly decreasing. For t0 > 0 the root lies in (0, 1/c), for t0 <= 0 above 1/c.
template <int DIM>
__device__ __forceinline__ float soc_weighted_gamma(const float* x0, const float* wt, float c, float s, float t0, float r0) {
    // Newton from the convex side: t0 > 0 starts at 0 (g convex and decreasing on (0, 1/c), so the
    // iterates increase monotonically to the root); t0 <= 0 starts at 2/c and a step below the known
    // lower bound 1/c is replaced by the midpoint, so no iterate leaves the root's bracket.
    const float lo = (t0 > 0.0f) ? 0.0f : 1.0f / c;
    float gam = (t0 > 0.0f) ? 0.0f : (2.0f / c);
    for (int it = 0; it < 30; ++it) {
        float r2 = 0.0f, dg_num = 0.0f;
        #pragma unroll
        for (int k = 0; k < DIM; ++k) {
            const float denom = wt[k] + gam;
            const float xk = (wt[k] * x0[k]) / denom;
            r2 += xk * xk;
            dg_num += (xk * xk) * (1.0f + c * wt[k]) / denom;
        }
        const float r = sqrtf(fmaxf(r2, 1e-24f));
        const float g = (1.0f - c * gam) * r - s * t0;
        const float dg = -dg_num / r;
        if (fabsf(g) < 1e-6f * fmaxf(r0, 1.0f) || dg >= -1e-20f) break;
        float gam_new = gam - g / dg;
        if (gam_new < lo) gam_new = 0.5f * (lo + gam);
        gam = gam_new;
    }
    return gam;
}


// Weighted projection of u0[0..DIM-1] onto Euclidean ball { ||u||_2 <= R } under metric diag(wt)
template <int DIM>
__device__ __forceinline__ void project_ball_weighted_local(
    const float* u0, const float* wt, float R, float* u_out
) {
    if (R <= 0.0f) {
        #pragma unroll
        for (int k = 0; k < DIM; ++k) u_out[k] = 0.0f;
        return;
    }
    float norm2 = 0.0f;
    bool isotropic = true;
    const float wt0 = wt[0];
    #pragma unroll
    for (int k = 0; k < DIM; ++k) {
        norm2 += u0[k] * u0[k];
        if (fabsf(wt[k] - wt0) > 1e-4f * fmaxf(wt0, wt[k])) isotropic = false; // relative: weights rho*E^2 can be << 1
    }
    const float r2 = R * R;
    if (norm2 <= r2 || norm2 < 1e-24f) {
        #pragma unroll
        for (int k = 0; k < DIM; ++k) u_out[k] = u0[k];
        return;
    }
    if constexpr (DIM == 1) {
        u_out[0] = (u0[0] >= 0.0f) ? R : -R;
        return;
    } else {
        if (isotropic) {
            const float sc = R / sqrtf(norm2);
            #pragma unroll
            for (int k = 0; k < DIM; ++k) u_out[k] = u0[k] * sc;
            return;
        }
        // Exact weighted KKT root-find: u_k(lam) = wt_k * u0_k / (wt_k + lam), sum u_k^2 = R^2
        // Start at lower bound lam0 = wt_min * (||u0|| / R - 1) <= lam* so convex decreasing f converges monotonically.
        float wt_min = wt[0];
        #pragma unroll
        for (int k = 1; k < DIM; ++k) wt_min = fminf(wt_min, wt[k]);
        float lam = fmaxf(0.0f, wt_min * (sqrtf(norm2) / R - 1.0f));
        for (int it = 0; it < 24; ++it) {
            float f = -r2, df = 0.0f;
            #pragma unroll
            for (int k = 0; k < DIM; ++k) {
                const float den = wt[k] + lam;
                const float uk  = (wt[k] * u0[k]) / den;
                f  += uk * uk;
                df -= 2.0f * (uk * uk) / den;
            }
            if (fabsf(f) < 1e-7f * r2 || df >= -1e-24f) break;
            lam = fmaxf(0.0f, lam - f / df);
        }
        float fin2 = 0.0f;
        #pragma unroll
        for (int k = 0; k < DIM; ++k) {
            u_out[k] = (wt[k] * u0[k]) / (wt[k] + lam);
            fin2 += u_out[k] * u_out[k];
        }
        if (fin2 > r2) {
            const float sc = R / sqrtf(fin2);
            #pragma unroll
            for (int k = 0; k < DIM; ++k) u_out[k] *= sc;
        }
    }
}

// Weighted projection of (t0, x0[0..DIM-1]) onto Lorentz cone { ||x||_2 <= slope * t }
// under physical metric diag(wt_t, wt_x[0..DIM-1]).
template <int DIM>
__device__ __forceinline__ void project_soc_weighted_local(
    float t0, const float* x0, float wt_t, const float* wt_x, float slope,
    float& t_out, float* x_out
) {
    const float s_phys = fmaxf(slope, 1e-6f);
    float r0_sq = 0.0f;
    bool isotropic = true;
    const float wt0 = wt_x[0];
    #pragma unroll
    for (int k = 0; k < DIM; ++k) {
        r0_sq += x0[k] * x0[k];
        if constexpr (DIM >= 2) {
            if (fabsf(wt_x[k] - wt0) > 1e-4f * fmaxf(wt0, wt_x[k])) isotropic = false; // relative: weights rho*E^2 can be << 1
        }
    }
    const float r0 = sqrtf(r0_sq);

    // Already inside cone
    if (t0 >= 0.0f && r0 <= s_phys * t0) {
        t_out = t0;
        #pragma unroll
        for (int k = 0; k < DIM; ++k) x_out[k] = x0[k];
        return;
    }

    if (DIM == 1 || isotropic) {
        const float alpha_z = sqrtf(wt_t);
        const float alpha_x = sqrtf(wt0);
        const float r = r0 * alpha_x;
        const float t = t0 * alpha_z;
        const float s = s_phys * (alpha_x / fmaxf(alpha_z, 1e-12f));
        const float dot = s * r + t;
        if (dot <= 0.0f) {
            t_out = 0.0f;
            #pragma unroll
            for (int k = 0; k < DIM; ++k) x_out[k] = 0.0f;
            return;
        }
        const float alpha = dot / (s * s + 1.0f);
        const float scale = (alpha * s) / fmaxf(r, 1e-12f);
        t_out = alpha / alpha_z;
        #pragma unroll
        for (int k = 0; k < DIM; ++k) x_out[k] = x0[k] * scale;
        return;
    }

    if constexpr (DIM >= 2) {
        // Polar cone check: s * ||W_x x0||_2 + wt_t * t0 <= 0
        float wx_sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < DIM; ++k) wx_sq += (wt_x[k] * x0[k]) * (wt_x[k] * x0[k]);
        if (s_phys * sqrtf(wx_sq) + wt_t * t0 <= 0.0f) {
            t_out = 0.0f;
            #pragma unroll
            for (int k = 0; k < DIM; ++k) x_out[k] = 0.0f;
            return;
        }

        // Unique root gamma > 0 of g(gamma) = (1 - c*gamma)*r(gamma) - s*t0 = 0
        const float c = (s_phys * s_phys) / wt_t;
        const float gam = soc_weighted_gamma<DIM>(x0, wt_x, c, s_phys, t0, r0);
        float r2_fin = 0.0f;
        #pragma unroll
        for (int k = 0; k < DIM; ++k) {
            const float xk = (wt_x[k] * x0[k]) / (wt_x[k] + gam);
            x_out[k] = xk;
            r2_fin += xk * xk;
        }
        t_out = sqrtf(r2_fin) / s_phys;
    }
}

// Metric-weighted projection onto the (nonconvex) soft vanishing quadratic set
//   { (s, u, sig) : s >= 0, sig >= 0, s * (||u||_2^2 - R^2) <= sig }
// under diagonal physical weights (ws, wu[0..DIM-1], wsig). Candidates: the orthant point if feasible,
// the face s = 0, the face sig = 0 with u in the ball, and the active boundary s * phi(u) = sig. The
// boundary is the curve alpha -> (s(alpha), u(alpha), s * phi) of KKT points without the s-stationarity
// condition; every point on it is feasible. Its best point is found two ways and the cheapest wins:
// the exact roots of the s-stationarity residual (sign changes on a log grid, bisected), and a direct
// minimization of the objective along the curve (log grid, fine grid where s -> s0, golden section),
// which still finds the optimum where two roots share a grid cell or lie at the top end of the range.
template <int DIM>
__device__ __forceinline__ void project_vanishing_quad_soft(
    float s0, const float* u0, float sig0,
    float ws, const float* wu, float wsig, float R,
    float& s_out, float* u_out, float& sig_out
) {
    const float s_u   = fmaxf(0.0f, s0);
    const float sig_u = fmaxf(0.0f, sig0);
    const float r2    = R * R;

    float r0_sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < DIM; ++k) r0_sq += u0[k] * u0[k];

    // Already feasible at the nonnegative orthant projection
    if (s_u * (r0_sq - r2) <= sig_u) {
        s_out   = s_u;
        sig_out = sig_u;
        #pragma unroll
        for (int k = 0; k < DIM; ++k) u_out[k] = u0[k];
        return;
    }

    // Candidate A: s = 0 (switch off)
    float best_s   = 0.0f;
    float best_sig = sig_u;
    float best_u[DIM];
    #pragma unroll
    for (int k = 0; k < DIM; ++k) best_u[k] = u0[k];
    float best_j = ws * s0 * s0 + wsig * (sig_u - sig0) * (sig_u - sig0);

    // Candidate B: sig = 0, s = s_u, ||u||_2 <= R
    float u_b[DIM];
    project_ball_weighted_local<DIM>(u0, wu, R, u_b);
    float j_b = wsig * sig0 * sig0;
    #pragma unroll
    for (int k = 0; k < DIM; ++k) {
        const float du = u_b[k] - u0[k];
        j_b += wu[k] * du * du;
    }
    if (j_b < best_j) {
        best_s   = s_u;
        best_sig = 0.0f;
        best_j   = j_b;
        #pragma unroll
        for (int k = 0; k < DIM; ++k) best_u[k] = u_b[k];
    }

    // Candidate C: s > 0, sig > 0, active boundary s * phi(alpha) = sig with alpha = mu * s > 0.
    // Every stationary root lies in (0, alpha_hi) where:
    //   1) G_s0(alpha) = phi(alpha) * s0^2 - sig0 * s0 - alpha / wsig = 0 (s(alpha) = s0)
    //   2) phi(alpha) > 0 (when R > 0, alpha < alpha_R where phi(alpha_R) = 0).
    auto eval_phi = [&](float alpha) -> float {
        float sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < DIM; ++k) {
            const float uk = (wu[k] * u0[k]) / (wu[k] + 2.0f * alpha);
            sq += uk * uk;
        }
        return sq - r2;
    };

    auto eval_F = [&](float alpha, float& s_val, float& phi_val) -> bool {
        phi_val = eval_phi(alpha);
        if (phi_val <= 1e-24f) return false;
        const float disc = sig0 * sig0 + 4.0f * phi_val * alpha / wsig;
        const float sq   = sqrtf(fmaxf(disc, 0.0f));
        s_val = (sig0 >= 0.0f)
            ? ((sig0 + sq) / (2.0f * phi_val))
            : ((2.0f * alpha / wsig) / fmaxf(-sig0 + sq, 1e-24f));
        return true;
    };

    // Upper bound alpha_s0 from strictly decreasing G_s0(alpha)
    float a_lo = 0.0f;
    float a_hi = fmaxf(1e-6f, wsig * fmaxf(0.0f, (r0_sq - r2) * s0 * s0 - sig0 * s0));
    if (R > 0.0f) {
        float w_max = wu[0];
        #pragma unroll
        for (int k = 1; k < DIM; ++k) w_max = fmaxf(w_max, wu[k]);
        const float a_R_ub = 0.5f * w_max * fmaxf(sqrtf(r0_sq) / R - 1.0f, 0.0f);
        if (a_R_ub < a_hi) a_hi = a_R_ub;
    }
    for (int it = 0; it < 20; ++it) {
        const float g = eval_phi(a_hi) * s0 * s0 - sig0 * s0 - a_hi / wsig;
        if (g <= 0.0f || (R > 0.0f && eval_phi(a_hi) <= 0.0f)) break;
        a_hi *= 2.0f;
    }
    for (int it = 0; it < 24; ++it) {
        const float mid = 0.5f * (a_lo + a_hi);
        const float phi_m = eval_phi(mid);
        const float g_m   = phi_m * s0 * s0 - sig0 * s0 - mid / wsig;
        if (phi_m > 0.0f && g_m > 0.0f) a_lo = mid;
        else                            a_hi = mid;
    }
    const float alpha_hi = a_lo;

    // Candidate C: every alpha in (0, a_end) with phi(alpha) > 0 gives a feasible point on the active boundary
    // (s(alpha), u(alpha), sig = s * phi); minimize the true objective J along this curve:
    // log grid over (0, a_end), then golden-section refinement around the best grid point.
    const float a_end = fmaxf(alpha_hi, 1e-12f) * 1.02f;  // roots lie below alpha_s0 ~ alpha_hi; margin for float error
    auto eval_J = [&](float alpha, float& s_val, float& phi_val) -> float {
        if (!eval_F(alpha, s_val, phi_val)) return 3.0e38f;
        const float sig = s_val * phi_val;
        float j = ws * (s_val - s0) * (s_val - s0) + wsig * (sig - sig0) * (sig - sig0);
        #pragma unroll
        for (int k = 0; k < DIM; ++k) {
            const float du = (wu[k] * u0[k]) / (wu[k] + 2.0f * alpha) - u0[k];
            j += wu[k] * du * du;
        }
        return j;
    };
    if (alpha_hi > 1e-12f) {
        constexpr int N_GRID = 48;
        const float a_min = fmaxf(1e-11f, a_end * 1e-7f);
        const float ratio = powf(a_end / a_min, 1.0f / (float)(N_GRID - 1));
        float a = a_min, best_a = -1.0f, jbest_grid = 3.0e38f, sv, pv, blo = 0.0f, bhi = 0.0f;
        for (int g_idx = 0; g_idx < N_GRID; ++g_idx) {
            const float jj = eval_J(a, sv, pv);
            if (jj < jbest_grid) { jbest_grid = jj; best_a = a; blo = a / ratio; bhi = fminf(a * ratio, a_end); }
            a *= ratio;
        }
        // Fine linear grid near the top, where s(alpha) -> s0 and the optimum can be very narrow
        constexpr int N_TOP = 24;
        const float t_lo = 0.85f * alpha_hi, t_step = (a_end - t_lo) / (float)(N_TOP - 1);
        for (int g_idx = 0; g_idx < N_TOP; ++g_idx) {
            const float at = t_lo + t_step * g_idx;
            const float jj = eval_J(at, sv, pv);
            if (jj < jbest_grid) { jbest_grid = jj; best_a = at; blo = fmaxf(at - t_step, 0.0f); bhi = fminf(at + t_step, a_end); }
        }
        if (best_a > 0.0f) {
            float lo = blo, hi = bhi;
            const float gr = 0.381966f;
            float m1 = lo + gr * (hi - lo), m2 = hi - gr * (hi - lo);
            float j1 = eval_J(m1, sv, pv), j2 = eval_J(m2, sv, pv);
            for (int it = 0; it < 40; ++it) {
                if (j1 < j2) { hi = m2; m2 = m1; j2 = j1; m1 = lo + gr * (hi - lo); j1 = eval_J(m1, sv, pv); }
                else         { lo = m1; m1 = m2; j1 = j2; m2 = hi - gr * (hi - lo); j2 = eval_J(m2, sv, pv); }
            }
            float a_star = (j1 < j2) ? m1 : m2;
            float j_c = fminf(j1, j2);
            if (jbest_grid < j_c) { a_star = best_a; j_c = jbest_grid; }
            float s_star = 0.0f, phi_star = 0.0f;
            if (j_c < best_j && eval_F(a_star, s_star, phi_star)) {
                best_s = s_star; best_sig = s_star * phi_star; best_j = j_c;
                #pragma unroll
                for (int k = 0; k < DIM; ++k) best_u[k] = (wu[k] * u0[k]) / (wu[k] + 2.0f * a_star);
            }
        }
    }

    // Exact KKT roots (sign changes of the s-stationarity residual), kept alongside the curve search
    if (alpha_hi > 1e-12f) {
        // Scan log-spaced brackets on (0, alpha_hi) so multiple KKT roots are all captured
        constexpr int N_GRID = 32;
        const float a_min = fmaxf(1e-11f, alpha_hi * 1e-6f);
        const float a_max = alpha_hi * (1.0f - 1e-5f);
        const float ratio = powf(a_max / a_min, 1.0f / (float)(N_GRID - 1));

        float prev_a = a_min;
        float prev_s = 0.0f, prev_phi = 0.0f;
        bool  prev_ok = eval_F(prev_a, prev_s, prev_phi);
        float prev_f  = prev_ok ? (ws * prev_s * (prev_s - s0) + prev_a * prev_phi) : 0.0f;

        float cur_a = a_min;
        for (int g_idx = 1; g_idx < N_GRID; ++g_idx) {
            cur_a = (g_idx == N_GRID - 1) ? a_max : (cur_a * ratio);
            float cur_s = 0.0f, cur_phi = 0.0f;
            bool  cur_ok = eval_F(cur_a, cur_s, cur_phi);
            float cur_f  = cur_ok ? (ws * cur_s * (cur_s - s0) + cur_a * cur_phi) : 0.0f;

            if (prev_ok && cur_ok && prev_f * cur_f <= 0.0f) {
                float lo = prev_a, hi = cur_a, flo = prev_f;
                for (int it = 0; it < 22; ++it) {
                    const float m = 0.5f * (lo + hi);
                    float ms = 0.0f, mphi = 0.0f;
                    if (!eval_F(m, ms, mphi)) { hi = m; continue; }
                    const float fm = ws * ms * (ms - s0) + m * mphi;
                    if (flo * fm <= 0.0f) hi = m;
                    else                  { lo = m; flo = fm; }
                }
                const float a_star = 0.5f * (lo + hi);
                float s_star = 0.0f, phi_star = 0.0f;
                if (eval_F(a_star, s_star, phi_star)) {
                    const float sig_star = s_star * phi_star;
                    float j_c = ws * (s_star - s0) * (s_star - s0)
                              + wsig * (sig_star - sig0) * (sig_star - sig0);
                    float u_c[DIM];
                    #pragma unroll
                    for (int k = 0; k < DIM; ++k) {
                        u_c[k] = (wu[k] * u0[k]) / (wu[k] + 2.0f * a_star);
                        const float du = u_c[k] - u0[k];
                        j_c += wu[k] * du * du;
                    }
                    if (j_c < best_j) {
                        best_s   = s_star;
                        best_sig = sig_star;
                        best_j   = j_c;
                        #pragma unroll
                        for (int k = 0; k < DIM; ++k) best_u[k] = u_c[k];
                    }
                }
            }
            prev_a  = cur_a;
            prev_f  = cur_f;
            prev_ok = cur_ok;
        }
    }

    // Candidate D: the reduced objective f(s) = ws (s - s0)^2 + dist^2 of (u0, sig0) to the convex set
    // { sig >= s * (||u||^2 - R^2) } for fixed s, which is a well-conditioned 1-D root (no 1/phi
    // cancellation as in the alpha curve where s ~ s0 and phi ~ 0). Minimized over s in (0, s0] on a grid
    // plus golden section, and evaluated at the best s found so far (polishing it).
    if (s0 > 0.0f) {
        auto inner = [&](float s, float* u_o, float& sig_o) -> float {
            // projection of (u0, sig0) onto { sig >= s * (||u||^2 - R^2) }: u = wu u0 / (wu + 2 mu s),
            // sig = sig0 + mu / wsig, root mu >= 0 of the decreasing h(mu) = s * phi(u(mu)) - sig(mu)
            auto h = [&](float mu) {
                float sq = 0.0f;
                #pragma unroll
                for (int k = 0; k < DIM; ++k) { const float uk = (wu[k] * u0[k]) / (wu[k] + 2.0f * mu * s); sq += uk * uk; }
                return s * (sq - r2) - sig0 - mu / wsig;
            };
            float lo = 0.0f, hi = fmaxf(wsig * (s * (r0_sq - r2) - sig0), 0.0f);
            if (h(0.0f) > 0.0f) {
                for (int it = 0; it < 40; ++it) {
                    const float m = 0.5f * (lo + hi);
                    if (h(m) > 0.0f) lo = m; else hi = m;
                }
            } else { hi = 0.0f; }
            const float mu = hi; // h(mu) <= 0: feasible side
            sig_o = sig0 + mu / wsig;
            float j = wsig * (sig_o - sig0) * (sig_o - sig0);
            #pragma unroll
            for (int k = 0; k < DIM; ++k) {
                u_o[k] = (wu[k] * u0[k]) / (wu[k] + 2.0f * mu * s);
                j += wu[k] * (u_o[k] - u0[k]) * (u_o[k] - u0[k]);
            }
            if (sig_o < 0.0f) return 3.0e38f; // the face sig = 0 is candidate B
            return j + ws * (s - s0) * (s - s0);
        };
        float u_t[DIM], sig_t;
        auto consider = [&](float s) {
            const float j = inner(s, u_t, sig_t);
            if (j < best_j) {
                best_j = j; best_s = s; best_sig = sig_t;
                #pragma unroll
                for (int k = 0; k < DIM; ++k) best_u[k] = u_t[k];
            }
            return j;
        };
        if (best_s > 0.0f) consider(best_s);
        consider(s0);
        constexpr int N_S = 16;
        float sb = s0, jb = 3.0e38f;
        for (int g = 1; g <= N_S; ++g) {
            const float sg = s0 * (float)g / (float)N_S;
            const float j = consider(sg);
            if (j < jb) { jb = j; sb = sg; }
        }
        float lo = fmaxf(sb - s0 / N_S, 1e-12f), hi = fminf(sb + s0 / N_S, s0);
        const float gr = 0.381966f;
        float m1 = lo + gr * (hi - lo), m2 = hi - gr * (hi - lo);
        float j1 = consider(m1), j2 = consider(m2);
        for (int it = 0; it < 30; ++it) {
            if (j1 < j2) { hi = m2; m2 = m1; j2 = j1; m1 = lo + gr * (hi - lo); j1 = consider(m1); }
            else         { lo = m1; m1 = m2; j1 = j2; m2 = hi - gr * (hi - lo); j2 = consider(m2); }
        }
    }

    s_out   = best_s;
    sig_out = best_sig;
    #pragma unroll
    for (int k = 0; k < DIM; ++k) u_out[k] = best_u[k];
}

} // namespace detail

// 1. Complementarity: 0 <= z[IA]  perp  z[IB] >= 0
template <typename Model, int IA, int IB>
struct ComplementaritySet {
    using Traits = ModelTraits<Model>;
    static_assert(IA >= 0 && IA < Traits::NX_BAR, "ComplementaritySet IA out of range");
    static_assert(IB >= 0 && IB < Traits::NX_BAR && IB != IA, "ComplementaritySet IB out of range or equal to IA");
    template <typename LM, int, int> using Rebind = ComplementaritySet<LM, IA, IB>;

    struct Params {};

    static constexpr int  COPIES    = 1;
    static constexpr int  PAIRS     = 0;
    static constexpr int  DATA_SIZE = 0;
    static constexpr bool MASKED    = true;

    __device__ static constexpr bool in_copy(int /*j*/, int i) { return (i == IA) || (i == IB); }

    __device__ static void linearize(int, const float*, const float*,
                                     const SolverVectors<Traits::NX_BAR, Traits::NU>*, const Params&, float*) {}

    __device__ static float project_elem(int, int, float w,
                                         const SolverVectors<Traits::NX_BAR, Traits::NU>*, const Params&) { return w; }

    __device__ static void project_stage(
        int /*j*/, float* w, const float*,
        const SolverVectors<Traits::NX_BAR, Traits::NU>* sv,
        const Params&
    ) {
        // Signs and a zero product are invariant under the positive scaling E, so project in scaled
        // coordinates, whose metric is diag(RhoVec[IA], RhoVec[IB]): keep the entry whose zeroing costs more
        const float wa = fmaxf(sv->RhoVec[IA], 1e-12f);
        const float wb = fmaxf(sv->RhoVec[IB], 1e-12f);
        const float ap = fmaxf(0.0f, w[IA]);
        const float bp = fmaxf(0.0f, w[IB]);
        if (wa * ap * ap >= wb * bp * bp) { w[IA] = ap;   w[IB] = 0.0f; }
        else                              { w[IA] = 0.0f; w[IB] = bp;   }
    }

    __host__ __device__ static void pair_members(int, int* a, int* b) { *a = 0; *b = 0; }
    __host__ __device__ static int  pair_of(int, int* partner, float* sign) { *partner = -1; *sign = 0.0f; return -1; }
    __device__ static void project_pairs(float*, const float*, const Params&) {}
};

// 2. Affine complementarity: 0 <= z[IS]  perp  (z[IS] + a^T z[IX...] + b) >= 0,
//    i.e. z[IS] = max(0, -(a^T z[IX...] + b)) (e.g. a contact force and an affine gap)
template <typename Model, int IS, int... IX>
struct AffineComplementaritySet {
    using Traits = ModelTraits<Model>;
    static constexpr int DIM = sizeof...(IX);
    static_assert(DIM >= 1, "AffineComplementaritySet requires at least one index IX");
    static_assert(IS >= 0 && IS < Traits::NX_BAR, "AffineComplementaritySet IS out of range");
    static_assert(((IX >= 0 && IX < Traits::NX_BAR && IX != IS) && ...), "AffineComplementaritySet IX out of range or equal to IS");
    template <typename LM, int, int> using Rebind = AffineComplementaritySet<LM, IS, IX...>;

    struct Params {
        float a[DIM] = {};
        float b      = 0.0f;
    };

    static constexpr int  COPIES    = 1;
    static constexpr int  PAIRS     = 0;
    static constexpr int  DATA_SIZE = 0;
    static constexpr bool MASKED    = true;

    __device__ static constexpr bool in_copy(int /*j*/, int i) { return (i == IS) || ((i == IX) || ...); }

    __device__ static void linearize(int, const float*, const float*,
                                     const SolverVectors<Traits::NX_BAR, Traits::NU>*, const Params&, float*) {}

    __device__ static float project_elem(int, int, float w,
                                         const SolverVectors<Traits::NX_BAR, Traits::NU>*, const Params&) { return w; }

    __device__ static void project_stage(
        int /*j*/, float* w, const float*,
        const SolverVectors<Traits::NX_BAR, Traits::NU>* sv,
        const Params& p
    ) {
        constexpr int idxs[DIM] = {IX...};
        const float s0   = w[IS] * sv->EInvVec[IS];
        const float wt_s = fmaxf(sv->RhoVec[IS], 1e-12f) * sv->EVec[IS] * sv->EVec[IS];

        float x0[DIM], wt_x[DIM];
        float phi0 = p.b, inv_a = 0.0f;
        #pragma unroll
        for (int k = 0; k < DIM; ++k) {
            const int idx = idxs[k];
            x0[k]   = w[idx] * sv->EInvVec[idx];
            wt_x[k] = fmaxf(sv->RhoVec[idx], 1e-12f) * sv->EVec[idx] * sv->EVec[idx];
            phi0   += p.a[k] * x0[k];
            inv_a  += (p.a[k] * p.a[k]) / wt_x[k];
        }
        if (inv_a <= 1e-24f) { // a = 0: 0 <= s perp s + b >= 0  ->  s = max(0, -b)
            w[IS] = fmaxf(0.0f, -p.b) * sv->EVec[IS];
            return;
        }
        // Piece 1: s = 0, a^T x + b >= 0 (half-space projection of x)
        const float j1 = wt_s * s0 * s0 + ((phi0 < 0.0f) ? (phi0 * phi0 / inv_a) : 0.0f);
        // Piece 2: s >= 0, s + a^T x + b = 0 (hyperplane projection of (s, x)); if its s < 0, the best
        // point of the piece has s = 0 and lies in piece 1, which is then no worse
        const float r0     = s0 + phi0;
        const float denom2 = 1.0f / wt_s + inv_a;
        const float lam2   = r0 / denom2;
        const float s_hyp  = s0 - lam2 / wt_s;
        if (s_hyp >= 0.0f && (r0 * r0 / denom2) < j1) {
            w[IS] = s_hyp * sv->EVec[IS];
            #pragma unroll
            for (int k = 0; k < DIM; ++k) w[idxs[k]] = (x0[k] - lam2 * (p.a[k] / wt_x[k])) * sv->EVec[idxs[k]];
            return;
        }
        w[IS] = 0.0f;
        if (phi0 < 0.0f) {
            const float lam1 = -phi0 / inv_a;
            #pragma unroll
            for (int k = 0; k < DIM; ++k) w[idxs[k]] = (x0[k] + lam1 * (p.a[k] / wt_x[k])) * sv->EVec[idxs[k]];
        }
    }

    __host__ __device__ static void pair_members(int, int* a, int* b) { *a = 0; *b = 0; }
    __host__ __device__ static int  pair_of(int, int* partner, float* sign) { *partner = -1; *sign = 0.0f; return -1; }
    __device__ static void project_pairs(float*, const float*, const Params&) {}
};

// 3. Mode switch (vector-scalar complementarity):
//      mode off: z[IS] = 0, g = 0, r free
//      mode on:  r = 0, ||g||_2 <= cone_slope * z[IS]   (cone_slope <= 0: z[IS] >= 0, g free)
//    IDX... lists the N_G entries of g first, then the N_R entries of r. With N_G = 0 it is
//    s >= 0, s * r = 0 (r a vector).
template <typename Model, int IS, int N_G, int N_R, int... IDX>
struct SwitchComplementaritySet {
    using Traits = ModelTraits<Model>;
    static_assert(N_G >= 0 && N_R >= 1, "SwitchComplementaritySet requires N_G >= 0 and N_R >= 1");
    static_assert(sizeof...(IDX) == N_G + N_R, "SwitchComplementaritySet: give N_G + N_R indices");
    static_assert(IS >= 0 && IS < Traits::NX_BAR, "SwitchComplementaritySet IS out of range");
    static_assert(((IDX >= 0 && IDX < Traits::NX_BAR && IDX != IS) && ...), "SwitchComplementaritySet IDX out of range or equal to IS");
    template <typename LM, int, int> using Rebind = SwitchComplementaritySet<LM, IS, N_G, N_R, IDX...>;

    struct Params {
        float cone_slope = 1e4f; // bound M on ||g||_2 / z[IS] in mode on; <= 0: g unconstrained
    };

    static constexpr int  COPIES    = 1;
    static constexpr int  PAIRS     = 0;
    static constexpr int  DATA_SIZE = 0;
    static constexpr bool MASKED    = true;

    __device__ static constexpr bool in_copy(int /*j*/, int i) { return (i == IS) || ((i == IDX) || ...); }

    __device__ static void linearize(int, const float*, const float*,
                                     const SolverVectors<Traits::NX_BAR, Traits::NU>*, const Params&, float*) {}

    __device__ static float project_elem(int, int, float w,
                                         const SolverVectors<Traits::NX_BAR, Traits::NU>*, const Params&) { return w; }

    __device__ static void project_stage(
        int /*j*/, float* w, const float*,
        const SolverVectors<Traits::NX_BAR, Traits::NU>* sv,
        const Params& p
    ) {
        constexpr int all_idx[N_G + N_R] = {IDX...};
        const float s0   = w[IS] * sv->EInvVec[IS];
        const float wt_s = fmaxf(sv->RhoVec[IS], 1e-12f) * sv->EVec[IS] * sv->EVec[IS];

        // Cost of zeroing r (mode on); rho * w^2 = wt * r_phys^2
        float j_r_zero = 0.0f;
        #pragma unroll
        for (int k = 0; k < N_R; ++k) {
            const float rk = w[all_idx[N_G + k]];
            j_r_zero += fmaxf(sv->RhoVec[all_idx[N_G + k]], 1e-12f) * rk * rk;
        }

        if constexpr (N_G == 0) {
            const float sp = fmaxf(0.0f, s0);
            if (wt_s * sp * sp > j_r_zero) {
                w[IS] = sp * sv->EVec[IS];
                #pragma unroll
                for (int k = 0; k < N_R; ++k) w[all_idx[k]] = 0.0f;
            } else {
                w[IS] = 0.0f;
            }
        } else {
            float g0[N_G], wt_g[N_G];
            float j0 = wt_s * s0 * s0;
            #pragma unroll
            for (int k = 0; k < N_G; ++k) {
                const int idx = all_idx[k];
                g0[k]   = w[idx] * sv->EInvVec[idx];
                wt_g[k] = fmaxf(sv->RhoVec[idx], 1e-12f) * sv->EVec[idx] * sv->EVec[idx];
                j0     += wt_g[k] * g0[k] * g0[k];
            }
            float s1 = 0.0f, g1[N_G];
            float j1 = j_r_zero;
            if (p.cone_slope > 0.0f) {
                detail::project_soc_weighted_local<N_G>(s0, g0, wt_s, wt_g, p.cone_slope, s1, g1);
                j1 += wt_s * (s1 - s0) * (s1 - s0);
                #pragma unroll
                for (int k = 0; k < N_G; ++k) j1 += wt_g[k] * (g1[k] - g0[k]) * (g1[k] - g0[k]);
            } else {
                s1 = fmaxf(0.0f, s0);
                j1 += wt_s * (s1 - s0) * (s1 - s0);
                #pragma unroll
                for (int k = 0; k < N_G; ++k) g1[k] = g0[k];
            }
            if (j1 < j0) {
                w[IS] = s1 * sv->EVec[IS];
                #pragma unroll
                for (int k = 0; k < N_G; ++k) w[all_idx[k]] = g1[k] * sv->EVec[all_idx[k]];
                #pragma unroll
                for (int k = 0; k < N_R; ++k) w[all_idx[N_G + k]] = 0.0f;
            } else {
                w[IS] = 0.0f;
                #pragma unroll
                for (int k = 0; k < N_G; ++k) w[all_idx[k]] = 0.0f;
            }
        }
    }

    __host__ __device__ static void pair_members(int, int* a, int* b) { *a = 0; *b = 0; }
    __host__ __device__ static int  pair_of(int, int* partner, float* sign) { *partner = -1; *sign = 0.0f; return -1; }
    __device__ static void project_pairs(float*, const float*, const Params&) {}
};

namespace detail {
template <int DIM>
struct VanishingParams {
    float radius      = 0.0f;
    float center[DIM] = {};
    float dir[DIM]    = {}; // all zero: ||z - c||^2 - R^2; nonzero: rank-1 slab (dir^T (z - c))^2 - R^2
};
template <int DIM>
struct SoftVanishingParams : VanishingParams<DIM> {
    float penalty = 1.0f; // linear cost on the slack sig (physical units)
};

// Vanishing quadratic constraint on z[IS] and z[IDX...]; ISIG >= 0: softened by the slack z[ISIG] with
// linear cost penalty * z[ISIG], ISIG < 0: hard.
template <typename Model, int ISIG, int IS, int... IDX>
struct VanishingImpl {
    using Traits = ModelTraits<Model>;
    static constexpr int DIM = sizeof...(IDX);
    static constexpr bool SOFT = (ISIG >= 0);
    static_assert(DIM >= 1, "VanishingQuadraticSet requires at least one index");
    static_assert(IS >= 0 && IS < Traits::NX_BAR, "VanishingQuadraticSet IS out of range");
    static_assert(ISIG < Traits::NX_BAR && ISIG != IS, "VanishingQuadraticSet slack index out of range or equal to IS");
    static_assert(((IDX >= 0 && IDX < Traits::NX_BAR && IDX != IS && IDX != ISIG) && ...),
                  "VanishingQuadraticSet index out of range or equal to IS / the slack");

    using Params = std::conditional_t<SOFT, SoftVanishingParams<DIM>, VanishingParams<DIM>>;

    static constexpr int  COPIES    = 1;
    static constexpr int  PAIRS     = 0;
    static constexpr int  DATA_SIZE = 0;
    static constexpr bool MASKED    = true;

    __device__ static constexpr bool in_copy(int /*j*/, int i) {
        return (i == IS) || (SOFT && i == ISIG) || ((i == IDX) || ...);
    }

    __device__ static void linearize(int, const float*, const float*,
                                     const SolverVectors<Traits::NX_BAR, Traits::NU>*, const Params&, float*) {}

    __device__ static float project_elem(int, int, float w,
                                         const SolverVectors<Traits::NX_BAR, Traits::NU>*, const Params&) { return w; }

    __device__ static void project_stage(
        int /*j*/, float* w, const float*,
        const SolverVectors<Traits::NX_BAR, Traits::NU>* sv,
        const Params& p
    ) {
        constexpr int idxs[DIM] = {IDX...};
        const float s0 = w[IS] * sv->EInvVec[IS];
        if constexpr (!SOFT) {
            if (fmaxf(0.0f, s0) == 0.0f) { w[IS] = 0.0f; return; }
        }
        const float wt_s = fmaxf(sv->RhoVec[IS], 1e-12f) * sv->EVec[IS] * sv->EVec[IS];

        float u0[DIM], wt_u[DIM];
        float dir_norm2 = 0.0f;
        #pragma unroll
        for (int k = 0; k < DIM; ++k) {
            const int idx = idxs[k];
            u0[k]   = w[idx] * sv->EInvVec[idx] - p.center[k];
            wt_u[k] = fmaxf(sv->RhoVec[idx], 1e-12f) * sv->EVec[idx] * sv->EVec[idx];
            dir_norm2 += p.dir[k] * p.dir[k];
        }
        const bool rank1 = (dir_norm2 > 1e-24f);

        if constexpr (!SOFT) {
            // (s = 0, z free) U (s >= 0, z in the ball / slab): keep s if moving z into the set is cheaper
            // s0 > 0 is guaranteed here (s_pos == 0 returned early above).
            const float s_pos = s0;
            if (rank1) {
                float d0 = 0.0f, inv_d = 0.0f;
                #pragma unroll
                for (int k = 0; k < DIM; ++k) {
                    d0    += p.dir[k] * u0[k];
                    inv_d += (p.dir[k] * p.dir[k]) / wt_u[k];
                }
                const float excess = fmaxf(0.0f, fabsf(d0) - p.radius);
                if (excess == 0.0f) { w[IS] = s_pos * sv->EVec[IS]; return; }
                if ((excess * excess) / inv_d <= wt_s * s_pos * s_pos) {
                    const float lam = (((d0 >= 0.0f) ? p.radius : -p.radius) - d0) / inv_d;
                    w[IS] = s_pos * sv->EVec[IS];
                    #pragma unroll
                    for (int k = 0; k < DIM; ++k)
                        w[idxs[k]] = (p.center[k] + u0[k] + lam * (p.dir[k] / wt_u[k])) * sv->EVec[idxs[k]];
                } else {
                    w[IS] = 0.0f;
                }
            } else {
                float u_b[DIM];
                project_ball_weighted_local<DIM>(u0, wt_u, p.radius, u_b);
                float j_on = 0.0f;
                #pragma unroll
                for (int k = 0; k < DIM; ++k) j_on += wt_u[k] * (u_b[k] - u0[k]) * (u_b[k] - u0[k]);
                if (j_on <= wt_s * s_pos * s_pos) {
                    w[IS] = s_pos * sv->EVec[IS];
                    #pragma unroll
                    for (int k = 0; k < DIM; ++k) w[idxs[k]] = (p.center[k] + u_b[k]) * sv->EVec[idxs[k]];
                } else {
                    w[IS] = 0.0f;
                }
            }
        } else {
            constexpr int JS = SOFT ? ISIG : 0;
            const float wt_sig = fmaxf(sv->RhoVec[JS], 1e-12f) * sv->EVec[JS] * sv->EVec[JS];
            // The copy's update is the prox of penalty * sig + indicator(set): by completing the square,
            // exactly the projection of the point with sig shifted by -penalty / wt_sig
            const float sig0 = w[JS] * sv->EInvVec[JS] - p.penalty / wt_sig;
            if (rank1) {
                // Only d = dir^T u enters the set: a 1-D problem with weight 1 / (dir^T W^-1 dir)
                float d0 = 0.0f, inv_d = 0.0f;
                #pragma unroll
                for (int k = 0; k < DIM; ++k) {
                    d0    += p.dir[k] * u0[k];
                    inv_d += (p.dir[k] * p.dir[k]) / wt_u[k];
                }
                const float wt_1d = 1.0f / fmaxf(inv_d, 1e-24f);
                float u0_1[1] = {d0}, wt_1[1] = {wt_1d};
                float s_star = 0.0f, u_star[1] = {d0}, sig_star = 0.0f;
                project_vanishing_quad_soft<1>(s0, u0_1, sig0, wt_s, wt_1, wt_sig, p.radius, s_star, u_star, sig_star);
                w[IS] = s_star   * sv->EVec[IS];
                w[JS] = sig_star * sv->EVec[JS];
                const float lam = (u_star[0] - d0) * wt_1d;
                #pragma unroll
                for (int k = 0; k < DIM; ++k)
                    w[idxs[k]] = (p.center[k] + u0[k] + lam * (p.dir[k] / wt_u[k])) * sv->EVec[idxs[k]];
            } else {
                float s_star = 0.0f, u_star[DIM], sig_star = 0.0f;
                project_vanishing_quad_soft<DIM>(s0, u0, sig0, wt_s, wt_u, wt_sig, p.radius, s_star, u_star, sig_star);
                w[IS] = s_star   * sv->EVec[IS];
                w[JS] = sig_star * sv->EVec[JS];
                #pragma unroll
                for (int k = 0; k < DIM; ++k) w[idxs[k]] = (p.center[k] + u_star[k]) * sv->EVec[idxs[k]];
            }
        }
    }

    __host__ __device__ static void pair_members(int, int* a, int* b) { *a = 0; *b = 0; }
    __host__ __device__ static int  pair_of(int, int* partner, float* sign) { *partner = -1; *sign = 0.0f; return -1; }
    __device__ static void project_pairs(float*, const float*, const Params&) {}
};
} // namespace detail

// 4. Vanishing quadratic (hard): z[IS] >= 0, z[IS] * (||z[IDX...] - center||^2 - radius^2) <= 0,
//    i.e. z[IDX...] must lie in the ball (or slab) wherever z[IS] > 0
template <typename Model, int IS, int... IDX>
struct VanishingQuadraticSet : detail::VanishingImpl<Model, -1, IS, IDX...> {
    template <typename LM, int, int> using Rebind = VanishingQuadraticSet<LM, IS, IDX...>;
};

// 5. Soft vanishing quadratic with the slack sig placed by you (a passive input at ISIG):
//    z[IS] >= 0, sig >= 0, z[IS] * (||z[IDX...] - center||^2 - radius^2) <= sig, cost penalty * sig
template <typename Model, int ISIG, int IS, int... IDX>
struct SoftVanishingQuadraticSlackSet : detail::VanishingImpl<Model, ISIG, IS, IDX...> {
    static_assert(ISIG >= 0, "SoftVanishingQuadraticSlackSet: ISIG is the slack's index");
    template <typename LM, int, int> using Rebind = SoftVanishingQuadraticSlackSet<LM, ISIG, IS, IDX...>;
};

// 5. Soft vanishing quadratic whose slack sig the solver places itself (hidden, like the slacks of
//    AffineSecondOrderConeSet<Model, M>). Use it like any constraint.
template <typename Model, int IS, int... IDX>
struct SoftVanishingQuadraticSet {
    using Params = detail::SoftVanishingParams<(int)sizeof...(IDX)>;
    static constexpr int AUX = 1;
    template <typename LM, int OFF, int W> using Rebind = SoftVanishingQuadraticSlackSet<LM, OFF, IS, IDX...>;
    __host__ static void aux_bounds(int, float* lo, float* hi) { *lo = 0.0f; *hi = 1e7f; }
    // Placeholders: only the rebound type is run (MPCSolver does this whenever AUX > 0)
    static constexpr int  COPIES = 0, PAIRS = 0, DATA_SIZE = 0;
    static constexpr bool MASKED = false;
};

} // namespace cuda_mpc
