// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/Robora-Lab/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
// B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
// arXiv:2608.03051, 2026.
//
// MultiAgentCollisionConstraint: pairwise collision avoidance for a swarm of planar agents, through
// pair dual variables and Hildreth projection onto the linearized half-spaces.

#pragma once

#include "../common.cuh"

namespace cuda_mpc {

// ============================================
//      MULTI-AGENT COLLISION AVOIDANCE CONSTRAINT (MASKED 3-COPY CONSENSUS)
// ============================================
// Generalized pairwise collision avoidance for N_AGENTS planar agents:
//   State per agent a: [px_a, py_a, vx_a, vy_a]  (NX = 4 * N_AGENTS)
//   Physical input:    [ax_a, ay_a]              (NU_CTRL = 2 * N_AGENTS)
//   Pair dual vars:    [lx_c, ly_c, mu_c]        (3 * N_PAIRS, where N_PAIRS = N_AGENTS*(N_AGENTS-1)/2)
//                      With a model that has only the physical inputs (NU = 2 * N_AGENTS), MPCSolver
//                      places them itself (hidden, 0 <= mu <= 1); a model may also carry them as its
//                      passive inputs (NU = 2 * N_AGENTS + 3 * N_PAIRS), as before. DUAL0 >= 0 fixes
//                      where they start (used by the solver).
//
// Enforces ||p_i - p_j||_2 >= 2 * radius + epsilon via dual formulation:
//   lambda_c^T (p_i - p_j) - 2 * radius * mu_c >= epsilon
//   ||lambda_c||_2 <= mu_c <= 1
//
// Masked Consensus Copies (COPIES = 3, MASKED = true):
//   Copy 0: elementwise box bounds [XMin, XMax] on all NX_BAR variables
//   Copy 1: Hildreth projection onto N_PAIRS linearized halfspaces (agent positions + pair duals)
//           in the ADMM metric R = diag(RhoVec); stops after HILDRETH_SWEEPS sweeps or when the
//           largest step falls below Params::hildreth_tol
//   Copy 2: Exact projection onto truncated second-order cone {||lambda||_2 <= mu <= 1} (pair duals)
//           in the ADMM metric rho * E^2 of the physical duals

template <typename Model, int N_AGENTS, int HILDRETH_SWEEPS = 3, int DUAL0 = -1>
struct MultiAgentCollisionConstraint {
    using Traits = ModelTraits<Model>;
    static constexpr int N_PAIRS  = N_AGENTS * (N_AGENTS - 1) / 2;
    static constexpr int NX       = 4 * N_AGENTS;
    static constexpr int NU_CTRL  = 2 * N_AGENTS;
    static constexpr int NX_USER  = NX + NU_CTRL + Traits::N_GLOBAL + Traits::N_AUX;
    static constexpr int SW_DUAL0 = (DUAL0 >= 0) ? DUAL0 : NX_USER;
    static constexpr int SW_END   = SW_DUAL0 + 3 * N_PAIRS; // one past the last pair dual
    static constexpr int NX_BAR   = Traits::NX_BAR;
    static constexpr int NU       = Traits::NU;

    static_assert(Traits::NX == NX, "MultiAgentCollisionConstraint requires NX == 4 * N_AGENTS");
    static_assert(Traits::NU_CTRL == NU_CTRL, "MultiAgentCollisionConstraint requires NU_CTRL == 2 * N_AGENTS");
    static_assert(DUAL0 >= 0 ? (SW_DUAL0 >= NX_USER && SW_END <= NX_BAR)
                             : (Traits::N_PASSIVE_MANUAL == 0 || Traits::N_PASSIVE_MANUAL == 3 * N_PAIRS),
                  "MultiAgentCollisionConstraint requires no manual passive inputs (the solver adds the pair duals) "
                  "or exactly 3 * N_PAIRS of them");

    // Pair duals placed by the solver when the model has none
    static constexpr int AUX = (DUAL0 < 0 && Traits::N_PASSIVE_MANUAL == 0) ? 3 * N_PAIRS : 0;
    template <typename LM, int OFF, int>
    using Rebind = MultiAgentCollisionConstraint<LM, N_AGENTS, HILDRETH_SWEEPS, (AUX > 0) ? OFF : SW_DUAL0>;
    __host__ static void aux_bounds(int k, float* lo, float* hi) {
        if (k % 3 == 2) { *lo = 0.0f; *hi = 1.0f; } // 0 <= mu <= 1; lx, ly free
    }
    // i is a pair dual (folds to i >= SW_DUAL0 when the duals end the stage vector)
    __host__ __device__ static constexpr bool is_dual(int i) { return i >= SW_DUAL0 && (SW_END == NX_BAR || i < SW_END); }

    static constexpr int  COPIES    = 3;
    static constexpr bool BUILT_IN_BOX = true; // copy 0 projects onto the box bounds (a listed box merges into it)
    static constexpr int  PAIRS     = 0;
    static constexpr int  CD_UNIFORM = 5 * N_PAIRS;      // 1 if the Euclidean projections are exact (uniform metric)
    static constexpr int  DATA_SIZE  = CD_UNIFORM + 1;   // per pair c: [lx, ly, dpx, dpy, rhs], then the flag
    static constexpr bool MASKED    = true;
    static constexpr bool NEEDS_PREV_TRAJ = false;

    struct Params {
        float radius       = 0.35f;
        float epsilon      = 0.05f;
        float hildreth_tol = 1e-7f; // early-exit threshold on the largest metric-scaled Hildreth step
    };

    __device__ static constexpr bool in_copy(int j, int i) {
        if (j == 0) return true;
        if (j == 1) return (i < NX && (i % 4) < 2) || is_dual(i);
        return is_dual(i);
    }

    // Largest violation of the pair distances at w (physical)
    __device__ static float violation(const float* w, const Params& p) {
        float worst = 0.0f;
        for (int ai = 0; ai < N_AGENTS; ++ai) {
            for (int aj = ai + 1; aj < N_AGENTS; ++aj) {
                const float dx = w[4 * ai] - w[4 * aj], dy = w[4 * ai + 1] - w[4 * aj + 1];
                worst = fmaxf(worst, 2.0f * p.radius + p.epsilon - sqrtf(dx * dx + dy * dy));
            }
        }
        return worst;
    }

    __device__ static void linearize(
        int /*k*/, const float* w, const float* /*wp*/,
        const SolverVectors<NX_BAR, NU>* sv,
        const Params& p, float* data
    ) {
        int c = 0;
        for (int ai = 0; ai < N_AGENTS; ++ai) {
            for (int aj = ai + 1; aj < N_AGENTS; ++aj) {
                const float dpx = w[ai * 4]     * sv->EInvVec[ai * 4]     - w[aj * 4]     * sv->EInvVec[aj * 4];
                const float dpy = w[ai * 4 + 1] * sv->EInvVec[ai * 4 + 1] - w[aj * 4 + 1] * sv->EInvVec[aj * 4 + 1];
                const float n   = sqrtf(dpx * dpx + dpy * dpy);
                const float lx  = (n > 1e-5f) ? dpx / n : 1.0f;
                const float ly  = (n > 1e-5f) ? dpy / n : 0.0f;
                float* d = data + 5 * c;
                d[0] = lx;
                d[1] = ly;
                d[2] = dpx;
                d[3] = dpy;
                d[4] = p.epsilon + lx * dpx + ly * dpy;
                ++c;
            }
        }

        // Uniform metric: one RhoVec value everywhere and unit scaling on the pair duals
        // (independent loads, no short-circuit, so the scan pipelines)
        const float rho0 = sv->RhoVec[0];
        int mismatch = 0;
        #pragma unroll 8
        for (int i = 1; i < NX_BAR; ++i) mismatch |= (sv->RhoVec[i] != rho0) ? 1 : 0;
        #pragma unroll 8
        for (int i = SW_DUAL0; i < SW_END; ++i) mismatch |= (sv->EVec[i] != 1.0f) ? 1 : 0;
        data[CD_UNIFORM] = mismatch ? 0.0f : 1.0f;
    }

    __device__ static float project_elem(
        int j, int i, float w,
        const SolverVectors<NX_BAR, NU>* sv,
        const Params& /*p*/
    ) {
        return (j == 0) ? fmaxf(sv->XMin[i], fminf(sv->XMax[i], w)) : w;
    }

    // Node-aware form used by the solver: honours per-node box bounds (set_stage_constraint_params)
    __device__ static float project_elem(
        int j, int i, int node, float w,
        const SolverVectors<NX_BAR, NU>* sv,
        const Params& /*p*/
    ) {
        return (j == 0) ? clamp_to_bounds(sv, node, i, w) : w;
    }

    // Exact projection of (vx, vy, m) onto the cone {||(vx, vy)|| <= m} under the metric
    // diag(wx, wy, wm) (physical coordinates); mirrors SecondOrderConeSet with slope 1.
    __device__ static void project_cone_weighted(float& vx, float& vy, float& m, float wx, float wy, float wm) {
        const float n = sqrtf(vx * vx + vy * vy);
        if (n <= m) return;
        if (wx == wy) {
            const float ax = sqrtf(wx), az = sqrtf(wm);
            const float r = n * ax, t = m * az, sl = ax / az;
            const float dot = sl * r + t;
            if (dot <= 0.0f) { vx = 0.0f; vy = 0.0f; m = 0.0f; return; }
            const float alpha = dot / (sl * sl + 1.0f);
            const float scale = (alpha * sl) / fmaxf(r, 1e-12f);
            vx *= scale; vy *= scale; m = alpha / az;
            return;
        }
        if (sqrtf((wx * vx) * (wx * vx) + (wy * vy) * (wy * vy)) + wm * m <= 0.0f) { vx = 0.0f; vy = 0.0f; m = 0.0f; return; }
        // Unique root gamma > 0 of g(gamma) = (1 - c * gamma) * r(gamma) - m, c = 1 / wm
        const float c = 1.0f / wm;
        float gam = (m > 0.0f) ? (0.5f / c) : (2.0f / c);
        for (int it = 0; it < 20; ++it) {
            const float dx = wx + gam, dy = wy + gam;
            const float xx = wx * vx / dx, xy = wy * vy / dy;
            const float r  = sqrtf(fmaxf(xx * xx + xy * xy, 1e-24f));
            const float g  = (1.0f - c * gam) * r - m;
            const float dg = -((xx * xx) * (1.0f + c * wx) / dx + (xy * xy) * (1.0f + c * wy) / dy) / r;
            if (fabsf(g) < 1e-7f * fmaxf(n, 1.0f) || dg >= -1e-20f) break;
            float gn = gam - g / dg;
            if (gn < 0.0f) gn = 0.5f * gam;
            gam = gn;
        }
        vx = wx * vx / (wx + gam);
        vy = wy * vy / (wy + gam);
        m  = sqrtf(vx * vx + vy * vy);
    }

    // Uniform metric (RhoVec constant, unit E on the duals): plain Euclidean projections
    __device__ static void project_stage_uniform(
        int j, float* w, const float* data,
        const SolverVectors<NX_BAR, NU>* sv,
        const Params& p
    ) {
        if (j == 1) {
            // Hildreth projection onto N_PAIRS pairwise collision halfspaces
            float y[N_PAIRS];
            for (int c = 0; c < N_PAIRS; ++c) y[c] = 0.0f;

            for (int sweep = 0; sweep < HILDRETH_SWEEPS; ++sweep) {
                float max_step = 0.0f;
                int c = 0;
                for (int ai = 0; ai < N_AGENTS; ++ai) {
                    for (int aj = ai + 1; aj < N_AGENTS; ++aj) {
                        const int db = SW_DUAL0 + 3 * c;
                        const float* d = data + 5 * c;

                        const float gxi =  d[0] * sv->EInvVec[ai * 4];
                        const float gxj = -d[0] * sv->EInvVec[aj * 4];
                        const float gyi =  d[1] * sv->EInvVec[ai * 4 + 1];
                        const float gyj = -d[1] * sv->EInvVec[aj * 4 + 1];
                        const float gm  = -2.0f * p.radius;

                        const float aw = gxi * w[ai * 4] + gxj * w[aj * 4] +
                                         gyi * w[ai * 4 + 1] + gyj * w[aj * 4 + 1] +
                                         d[2] * w[db] + d[3] * w[db + 1] + gm * w[db + 2];
                        const float nn = gxi * gxi + gxj * gxj + gyi * gyi + gyj * gyj +
                                         d[2] * d[2] + d[3] * d[3] + gm * gm + 1e-12f;
                        const float step = fmaxf(-y[c], (d[4] - aw) / nn);
                        if (step != 0.0f) {
                            y[c] += step;
                            w[ai * 4]     += step * gxi;
                            w[aj * 4]     += step * gxj;
                            w[ai * 4 + 1] += step * gyi;
                            w[aj * 4 + 1] += step * gyj;
                            w[db]         += step * d[2];
                            w[db + 1]     += step * d[3];
                            w[db + 2]     += step * gm;
                            max_step = fmaxf(max_step, fabsf(step) * sqrtf(nn));
                        }
                        ++c;
                    }
                }
                if (max_step < p.hildreth_tol) break;
            }
        } else if (j == 2) {
            // Exact projection onto truncated second-order cone {||lambda||_2 <= mu <= 1}
            for (int c = 0; c < N_PAIRS; ++c) {
                float* t = w + SW_DUAL0 + 3 * c;
                float vx = t[0], vy = t[1], m = t[2];
                const float n = sqrtf(vx * vx + vy * vy);
                if (n <= m) {
                    // Inside the cone
                } else if (n <= -m) {
                    vx = 0.0f;
                    vy = 0.0f;
                    m  = 0.0f;
                } else {
                    const float s = 0.5f * (n + m);
                    vx *= s / n;
                    vy *= s / n;
                    m   = s;
                }
                if (m > 1.0f) {
                    const float n2 = sqrtf(t[0] * t[0] + t[1] * t[1]);
                    const float sc = (n2 > 1.0f) ? 1.0f / n2 : 1.0f;
                    vx = t[0] * sc;
                    vy = t[1] * sc;
                    m  = 1.0f;
                }
                t[0] = vx;
                t[1] = vy;
                t[2] = m;
            }
        }
    }

    // General metric: R-weighted Hildreth and R-weighted truncated cone of the physical duals
    __device__ static void project_stage_weighted(
        int j, float* w, const float* data,
        const SolverVectors<NX_BAR, NU>* sv,
        const Params& p
    ) {
        if (j == 1) {
            // Hildreth projection onto N_PAIRS pairwise collision halfspaces in the ADMM metric:
            // relative inverse weights ri[c] = rho_ref / rho_c (identically 1 for uniform RhoVec)
            const float rho_ref = fmaxf(sv->RhoVec[0], 1e-12f);
            float y[N_PAIRS];
            for (int c = 0; c < N_PAIRS; ++c) y[c] = 0.0f;

            for (int sweep = 0; sweep < HILDRETH_SWEEPS; ++sweep) {
                float max_step = 0.0f;
                int c = 0;
                for (int ai = 0; ai < N_AGENTS; ++ai) {
                    for (int aj = ai + 1; aj < N_AGENTS; ++aj) {
                        const int db = SW_DUAL0 + 3 * c;
                        const float* d = data + 5 * c;

                        // Halfspace normal in scaled coordinates (physical coefficient * E^-1)
                        const float gxi =  d[0] * sv->EInvVec[ai * 4];
                        const float gxj = -d[0] * sv->EInvVec[aj * 4];
                        const float gyi =  d[1] * sv->EInvVec[ai * 4 + 1];
                        const float gyj = -d[1] * sv->EInvVec[aj * 4 + 1];
                        const float glx =  d[2] * sv->EInvVec[db];
                        const float gly =  d[3] * sv->EInvVec[db + 1];
                        const float gm  = -2.0f * p.radius * sv->EInvVec[db + 2];

                        auto rel = [rho_ref](float rho_c) { return rho_ref / fmaxf(rho_c, 1e-12f); };
                        const float r_xi = rel(sv->RhoVec[ai * 4]);
                        const float r_xj = rel(sv->RhoVec[aj * 4]);
                        const float r_yi = rel(sv->RhoVec[ai * 4 + 1]);
                        const float r_yj = rel(sv->RhoVec[aj * 4 + 1]);
                        const float r_lx = rel(sv->RhoVec[db]);
                        const float r_ly = rel(sv->RhoVec[db + 1]);
                        const float r_m  = rel(sv->RhoVec[db + 2]);

                        const float aw = gxi * w[ai * 4] + gxj * w[aj * 4] +
                                         gyi * w[ai * 4 + 1] + gyj * w[aj * 4 + 1] +
                                         glx * w[db] + gly * w[db + 1] + gm * w[db + 2];
                        const float nn = gxi * gxi * r_xi + gxj * gxj * r_xj + gyi * gyi * r_yi + gyj * gyj * r_yj +
                                         glx * glx * r_lx + gly * gly * r_ly + gm * gm * r_m + 1e-12f;
                        const float step = fmaxf(-y[c], (d[4] - aw) / nn);
                        if (step != 0.0f) {
                            y[c] += step;
                            w[ai * 4]     += step * gxi * r_xi;
                            w[aj * 4]     += step * gxj * r_xj;
                            w[ai * 4 + 1] += step * gyi * r_yi;
                            w[aj * 4 + 1] += step * gyj * r_yj;
                            w[db]         += step * glx * r_lx;
                            w[db + 1]     += step * gly * r_ly;
                            w[db + 2]     += step * gm  * r_m;
                            max_step = fmaxf(max_step, fabsf(step) * sqrtf(nn));
                        }
                        ++c;
                    }
                }
                if (max_step < p.hildreth_tol) break;
            }
        } else if (j == 2) {
            // Exact projection onto truncated second-order cone {||lambda||_2 <= mu <= 1} of the
            // physical duals (lambda, mu) = w / E under the metric wt = rho * E^2
            for (int c = 0; c < N_PAIRS; ++c) {
                const int db = SW_DUAL0 + 3 * c;
                float* t = w + db;
                const float ex = sv->EVec[db], ey = sv->EVec[db + 1], em = sv->EVec[db + 2];
                const float wx = fmaxf(sv->RhoVec[db], 1e-12f) * ex * ex;
                const float wy = fmaxf(sv->RhoVec[db + 1], 1e-12f) * ey * ey;
                const float wm = fmaxf(sv->RhoVec[db + 2], 1e-12f) * em * em;
                const float px = t[0] * sv->EInvVec[db], py = t[1] * sv->EInvVec[db + 1], pm = t[2] * sv->EInvVec[db + 2];
                float vx = px, vy = py, m = pm;

                if (wx == wy && wy == wm) {
                    // Uniform metric: Euclidean closed form
                    const float n = sqrtf(vx * vx + vy * vy);
                    if (n <= m) {
                        // Inside the cone
                    } else if (n <= -m) {
                        vx = 0.0f;
                        vy = 0.0f;
                        m  = 0.0f;
                    } else {
                        const float s = 0.5f * (n + m);
                        vx *= s / n;
                        vy *= s / n;
                        m   = s;
                    }
                    if (m > 1.0f) {
                        const float n2 = sqrtf(px * px + py * py);
                        const float sc = (n2 > 1.0f) ? 1.0f / n2 : 1.0f;
                        vx = px * sc;
                        vy = py * sc;
                        m  = 1.0f;
                    }
                } else {
                    project_cone_weighted(vx, vy, m, wx, wy, wm);
                    if (m > 1.0f) {
                        // Cap face mu = 1: weighted projection of (px, py) onto the unit disk
                        vx = px; vy = py; m = 1.0f;
                        if (px * px + py * py > 1.0f) {
                            float lam = 0.0f;
                            for (int it = 0; it < 30; ++it) {
                                const float dx = wx + lam, dy = wy + lam;
                                const float sx = wx * px / dx, sy = wy * py / dy;
                                const float f  = sx * sx + sy * sy - 1.0f;
                                const float df = -2.0f * (sx * sx / dx + sy * sy / dy);
                                if (fabsf(f) < 1e-7f || df >= -1e-30f) break;
                                lam = fmaxf(0.0f, lam - f / df);
                            }
                            vx = wx * px / (wx + lam);
                            vy = wy * py / (wy + lam);
                            const float n3 = fmaxf(1.0f, sqrtf(vx * vx + vy * vy));
                            vx /= n3;
                            vy /= n3;
                        }
                    }
                }
                t[0] = vx * ex;
                t[1] = vy * ey;
                t[2] = m * em;
            }
        }
    }

    __device__ static void project_stage(
        int j, float* w, const float* data,
        const SolverVectors<NX_BAR, NU>* sv,
        const Params& p
    ) {
        // Metric flag precomputed once per SQP iteration in linearize()
        if (data[CD_UNIFORM] != 0.0f) project_stage_uniform(j, w, data, sv, p);
        else                          project_stage_weighted(j, w, data, sv, p);
    }

    __host__ __device__ static void pair_members(int /*p*/, int* a, int* b) { *a = 0; *b = 0; }
    __host__ __device__ static int  pair_of(int /*i*/, int* partner, float* sign) { *partner = -1; *sign = 0.0f; return -1; }
    __device__ static void project_pairs(float* /*s*/, const float* /*data*/, const Params& /*p*/) {}
};

} // namespace cuda_mpc
