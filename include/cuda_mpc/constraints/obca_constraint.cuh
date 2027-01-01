// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/Robora-Lab/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
// B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
// arXiv:2608.03051, 2026.
//
// Optimization-based collision avoidance (OBCA) through dual multipliers the solver places itself:
//   OBCAConstraint:   planar, a rectangular vehicle (or several bodies of one model) and rectangular obstacles
//   OBCA3DConstraint: 3D, a box-shaped body (a quadcopter, a robot's gripper or tool) and rotated box obstacles

#pragma once

#include <algorithm>
#include <cmath>
#include <type_traits>
#include <utility>

#include "../common.cuh"
#include "../linalg.cuh"

namespace cuda_mpc {

// ============================================
//      GENERALIZED N-OBSTACLE OBCA CONSTRAINT
// ============================================
// Optimization-Based Collision Avoidance (OBCA) consensus layer for a planar
// rigid body with pose (x, y, theta) = (w[IX], w[IY], w[ITHETA]), three of the model's states, avoiding N_OBS rectangular
// obstacles. Obstacle m is the box [obs_min, obs_max] rotated by obs_theta[m]
// (radians, counter-clockwise) about its center; obs_theta = 0 is axis-aligned.
//
// Uses 8 * N_OBS dual multipliers (>= 0) in the stage vector, from index D0 on:
//   for each obstacle m in [0, N_OBS):
//     lambda_m[0..3] at indices D0 + 8*m + 0..3
//     mu_m[0..3]     at indices D0 + 8*m + 4..7
// With a model that has no passive inputs (NU_CTRL = NU), MPCSolver places them itself (hidden,
// bounded >= 0). A model may also carry them itself as its passive inputs (NU = NU_CTRL + 8 * N_OBS,
// D0 = NX + NU_CTRL), as before. DUAL0 >= 0 fixes D0 explicitly (used by the solver).
// Several bodies of one model (e.g. a truck and its trailer, each pose a state) can each have their own
// OBCAConstraint in a CompositeConstraint.
//
// Consensus copies (COPIES = 3):
//   Copy 0: elementwise box bounds [XMin, XMax] (inputs & lambda, mu >= 0)
//   Copy 1: exact projection onto {F_m w >= fb_m, m = 0..N_OBS-1}
//   Copy 2: exact affine projection onto {E w = cb} (2*N_OBS equations)
// Pair constraints (PAIRS = 2 * N_OBS):
//   ||A_m^T lambda_m||_2 = ||(lambda_m[0]-lambda_m[1], lambda_m[2]-lambda_m[3])||_2 <= 1
//   (A_m's rows are +-r1, +-r2 with r1, r2 orthonormal, so this holds for any obs_theta)
//   projected exactly under the ADMM pair weights rho_P = RhoVec[pair member a] (any RhoVec;
//   the solver gives both members of a pair the same RhoVec, so the coupled z-update stays exact)

template <typename Model, int N_OBS, int IX, int IY, int ITHETA, int DUAL0 = -1>
struct OBCAConstraint {
    using Traits = ModelTraits<Model>;
    static constexpr int NX      = Traits::NX;
    static constexpr int NU_CTRL = Traits::NU_CTRL;
    static constexpr int NX_USER = NX + NU_CTRL + Traits::N_GLOBAL + Traits::N_AUX;
    static constexpr int NX_BAR  = Traits::NX_BAR;
    static constexpr int NU      = Traits::NU;
    static constexpr int D0      = (DUAL0 >= 0) ? DUAL0 : NX_USER;

    static_assert(N_OBS >= 1, "OBCAConstraint requires N_OBS >= 1");
    static_assert(IX >= 0 && IX < NX && IY >= 0 && IY < NX && ITHETA >= 0 && ITHETA < NX,
                  "OBCAConstraint: the pose indices IX, IY, ITHETA must be states (0 .. NX - 1)");
    static_assert(IX != IY && IX != ITHETA && IY != ITHETA, "OBCAConstraint: IX, IY and ITHETA must differ");
    static_assert(DUAL0 >= 0 ? (D0 >= NX_USER && D0 + 8 * N_OBS <= NX_BAR)
                             : (Traits::N_PASSIVE_MANUAL == 0 || Traits::N_PASSIVE_MANUAL == 8 * N_OBS),
                  "OBCAConstraint: give the model no manual passive inputs (the solver adds the 8 * N_OBS duals) "
                  "or exactly 8 * N_OBS of them");

    // Duals placed by the solver when the model has none
    static constexpr int AUX = (DUAL0 < 0 && Traits::N_PASSIVE_MANUAL == 0) ? 8 * N_OBS : 0;
    template <typename LM, int OFF, int> using Rebind = OBCAConstraint<LM, N_OBS, IX, IY, ITHETA, (AUX > 0) ? OFF : D0>;
    __host__ static void aux_bounds(int, float* lo, float*) { *lo = 0.0f; } // lambda, mu >= 0

    static constexpr int  COPIES    = (N_OBS <= 3) ? 3 : (2 + N_OBS);
    static constexpr bool BUILT_IN_BOX = true; // copy 0 projects onto the box bounds (a listed box merges into it)
    static constexpr int  PAIRS     = 2 * N_OBS;
    static constexpr bool MASKED    = false;

    static constexpr int N_EQ  = 2 * N_OBS;
    static constexpr int CD_F  = 0;
    static constexpr int CD_FB = N_OBS * NX_BAR;
    static constexpr int CD_FG = CD_FB + N_OBS;
    static constexpr int CD_E  = CD_FG + N_OBS * N_OBS;
    static constexpr int CD_CB = CD_E + N_EQ * NX_BAR;
    static constexpr int CD_EI = CD_CB + N_EQ;
    static constexpr int CD_RP = CD_EI + N_EQ * N_EQ; // per-pair ADMM penalty weights rho_P
    static constexpr int DATA_SIZE = CD_RP + PAIRS;

    struct Params {
        float obs_min[2 * N_OBS]; // [x_min0, y_min0, x_min1, y_min1, ...]
        float obs_max[2 * N_OBS]; // [x_max0, y_max0, x_max1, y_max1, ...]
        float ego_g[4];           // [front, rear, left, right] half-extents of ego box
        float d_min;              // minimum safety distance (meters)
        float obs_theta[N_OBS];   // rotation of each obstacle about its center (radians, CCW; 0 = axis-aligned)

        __host__ Params() : d_min(0.1f) {
            for (int m = 0; m < N_OBS; ++m) {
                obs_theta[m] = 0.0f;
                obs_min[2 * m + 0] = 100.0f;
                obs_min[2 * m + 1] = 100.0f;
                obs_max[2 * m + 0] = 101.0f;
                obs_max[2 * m + 1] = 101.0f;
            }
            ego_g[0] = 2.0f; ego_g[1] = 1.0f; ego_g[2] = 1.0f; ego_g[3] = 1.0f;
        }
    };

    // Duals of a pose the user gives: for each obstacle, the direction (a side of either rectangle) that separates
    // the two most. With zero duals the first linearization would not see the obstacle.
    __host__ static void aux_guess(const float* w, const Params& p, float* aux) {
        for (int m = 0; m < N_OBS; ++m, aux += 8) {
            const float hx = 0.5f * (p.obs_max[2 * m] - p.obs_min[2 * m]), hy = 0.5f * (p.obs_max[2 * m + 1] - p.obs_min[2 * m + 1]);
            const float dx = w[IX] - 0.5f * (p.obs_min[2 * m] + p.obs_max[2 * m]);
            const float dy = w[IY] - 0.5f * (p.obs_min[2 * m + 1] + p.obs_max[2 * m + 1]);
            const float co = std::cos(p.obs_theta[m]), so = std::sin(p.obs_theta[m]);
            const float px = co * dx + so * dy, py = -so * dx + co * dy; // body pose in the obstacle's frame
            const float c = std::cos(w[ITHETA] - p.obs_theta[m]), s = std::sin(w[ITHETA] - p.obs_theta[m]);
            const float dirs[8][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {c, s}, {-c, -s}, {-s, c}, {s, -c}};
            float best = -1e30f;
            for (const auto& n : dirs) {
                const float bx = -(c * n[0] + s * n[1]), by = s * n[0] - c * n[1]; // -n in the body's frame
                const float dual[8] = {std::max(n[0], 0.0f), std::max(-n[0], 0.0f), std::max(n[1], 0.0f), std::max(-n[1], 0.0f),
                                       std::max(bx, 0.0f),   std::max(-bx, 0.0f),   std::max(by, 0.0f),   std::max(-by, 0.0f)};
                float gap = n[0] * px + n[1] * py - hx * std::fabs(n[0]) - hy * std::fabs(n[1]);
                for (int i = 0; i < 4; ++i) gap -= p.ego_g[i] * dual[4 + i];
                if (gap > best) { best = gap; std::copy(dual, dual + 8, aux); }
            }
        }
    }

    __device__ static constexpr bool in_copy(int /*j*/, int /*i*/) { return true; }

    // Largest violation of the distance d_min at w (physical), from the pose alone: the distance of two
    // rectangles is that of a corner of one to the other; if they overlap, minus the smallest penetration
    __device__ static float violation(const float* w, const Params& p) {
        const float c = cosf(w[ITHETA]), s = sinf(w[ITHETA]);
        float worst = 0.0f;
        for (int m = 0; m < N_OBS; ++m) {
            const float co = cosf(p.obs_theta[m]), so = sinf(p.obs_theta[m]);
            const float hx = 0.5f * (p.obs_max[2 * m] - p.obs_min[2 * m]), hy = 0.5f * (p.obs_max[2 * m + 1] - p.obs_min[2 * m + 1]);
            const float dx = w[IX] - 0.5f * (p.obs_min[2 * m] + p.obs_max[2 * m]);
            const float dy = w[IY] - 0.5f * (p.obs_min[2 * m + 1] + p.obs_max[2 * m + 1]);
            // Body pose in the obstacle's frame
            const float px = co * dx + so * dy, py = -so * dx + co * dy;
            const float cr = co * c + so * s,   sr = co * s - so * c;

            float dist2 = 1e30f; // smallest corner distance, squared
            float lo[4] = {1e30f, 1e30f, 1e30f, 1e30f}, hi[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
            for (int j = 0; j < 4; ++j) {
                const float sx = (j & 1) ? -1.0f : 1.0f, sy = (j & 2) ? -1.0f : 1.0f;
                // corner j of the body in the obstacle's frame, and of the obstacle in the body's
                const float bx = (j & 1) ? -p.ego_g[1] : p.ego_g[0], by = (j & 2) ? -p.ego_g[3] : p.ego_g[2];
                const float qx = px + cr * bx - sr * by, qy = py + sr * bx + cr * by;
                const float ox = sx * hx - px, oy = sy * hy - py;
                const float rx = cr * ox + sr * oy, ry = -sr * ox + cr * oy;
                const float ex = fmaxf(fabsf(qx) - hx, 0.0f), ey = fmaxf(fabsf(qy) - hy, 0.0f);
                const float fx = fmaxf(fmaxf(rx - p.ego_g[0], -p.ego_g[1] - rx), 0.0f);
                const float fy = fmaxf(fmaxf(ry - p.ego_g[2], -p.ego_g[3] - ry), 0.0f);
                dist2 = fminf(dist2, fminf(ex * ex + ey * ey, fx * fx + fy * fy));
                const float along[4] = {qx, qy, rx, ry};
                for (int a = 0; a < 4; ++a) { lo[a] = fminf(lo[a], along[a]); hi[a] = fmaxf(hi[a], along[a]); }
            }
            float gap = fmaxf(fmaxf(lo[0] - hx, -hx - hi[0]), fmaxf(lo[1] - hy, -hy - hi[1]));
            gap = fmaxf(gap, fmaxf(fmaxf(lo[2] - p.ego_g[0], -p.ego_g[1] - hi[2]), fmaxf(lo[3] - p.ego_g[2], -p.ego_g[3] - hi[3])));
            worst = fmaxf(worst, p.d_min - ((gap > 0.0f) ? sqrtf(dist2) : gap));
        }
        return worst;
    }

    // Obstacle m as {p : A_m p <= b_m}: rows +-r1, +-r2 with r1 = (cos phi, sin phi), r2 = (-sin phi, cos phi),
    // b_j = a_j . c + h_j for center c and half-extents h of [obs_min, obs_max]. phi = 0 keeps the
    // axis-aligned form exactly (b = [x_max, -x_min, y_max, -y_min]).
    __device__ static void build_obstacle_matrices(int obs_idx, const Params& p, float A_m[8], float b_m[4]) {
        const int off = obs_idx * 2;
        const float phi = p.obs_theta[obs_idx];
        if (phi == 0.0f) {
            A_m[0] =  1.0f; A_m[1] =  0.0f;
            A_m[2] = -1.0f; A_m[3] =  0.0f;
            A_m[4] =  0.0f; A_m[5] =  1.0f;
            A_m[6] =  0.0f; A_m[7] = -1.0f;
            b_m[0] =  p.obs_max[off];
            b_m[1] = -p.obs_min[off];
            b_m[2] =  p.obs_max[off + 1];
            b_m[3] = -p.obs_min[off + 1];
            return;
        }
        const float cp = cosf(phi), sp = sinf(phi);
        const float cx = 0.5f * (p.obs_min[off] + p.obs_max[off]);
        const float cy = 0.5f * (p.obs_min[off + 1] + p.obs_max[off + 1]);
        const float hx = 0.5f * (p.obs_max[off] - p.obs_min[off]);
        const float hy = 0.5f * (p.obs_max[off + 1] - p.obs_min[off + 1]);
        A_m[0] =  cp; A_m[1] =  sp;
        A_m[2] = -cp; A_m[3] = -sp;
        A_m[4] = -sp; A_m[5] =  cp;
        A_m[6] =  sp; A_m[7] = -cp;
        const float r1c = cp * cx + sp * cy;
        const float r2c = cp * cy - sp * cx;
        b_m[0] =  r1c + hx;
        b_m[1] = -r1c + hx;
        b_m[2] =  r2c + hy;
        b_m[3] = -r2c + hy;
    }

    // Linearize OBCA constraints at w = x_bar_{k+1} using previous-stage multipliers wp = x_bar_k
    __device__ static void linearize(
        int /*k*/, const float* w, const float* wp,
        const SolverVectors<NX_BAR, NU>* sv,
        const Params& p, float* data
    ) {
        constexpr float G_ego[4][2] = {{1.0f, 0.0f}, {-1.0f, 0.0f}, {0.0f, 1.0f}, {0.0f, -1.0f}};

        float* F  = data + CD_F;
        float* fb = data + CD_FB;
        float* FG = data + CD_FG;
        float* E  = data + CD_E;
        float* cb = data + CD_CB;

        constexpr int PX = IX, PY = IY, PT = ITHETA;
        const float wx0   = w[PX] * sv->EInvVec[PX];
        const float wx1   = w[PY] * sv->EInvVec[PY];
        const float theta = w[PT] * sv->EInvVec[PT];
        const float ct = cosf(theta);
        const float st = sinf(theta);
        const float R_T[2][2]       = {{ ct, st}, {-st,  ct}};
        const float R_theta_T[2][2] = {{-st, ct}, {-ct, -st}};

        for (int j = 0; j < N_OBS * NX_BAR; ++j) F[j] = 0.0f;
        for (int j = 0; j < N_EQ * NX_BAR; ++j)  E[j] = 0.0f;

        for (int m = 0; m < N_OBS; ++m) {
            float A_m[8], b_m[4];
            build_obstacle_matrices(m, p, A_m, b_m);
            const int lambda_idx = D0 + m * 8;
            const int mu_idx     = lambda_idx + 4;

            float lb[4];
            for (int j = 0; j < 4; ++j) lb[j] = wp[lambda_idx + j] * sv->EInvVec[lambda_idx + j];

            float* Fm = F + m * NX_BAR;
            Fm[PX] = (lb[0] * A_m[0] + lb[1] * A_m[2] + lb[2] * A_m[4] + lb[3] * A_m[6]) * sv->EInvVec[PX];
            Fm[PY] = (lb[0] * A_m[1] + lb[1] * A_m[3] + lb[2] * A_m[5] + lb[3] * A_m[7]) * sv->EInvVec[PY];
            for (int j = 0; j < 4; ++j) Fm[lambda_idx + j] = ((A_m[j * 2] * wx0 + A_m[j * 2 + 1] * wx1) - b_m[j]) * sv->EInvVec[lambda_idx + j];
            for (int j = 0; j < 4; ++j) Fm[mu_idx + j]     = (-p.ego_g[j]) * sv->EInvVec[mu_idx + j];

            float margin = 0.0f;
            for (int j = 0; j < 4; ++j) margin += lb[j] * (A_m[j * 2] * wx0 + A_m[j * 2 + 1] * wx1);
            fb[m] = p.d_min + margin;

            // L = A_m^T lambda_m (= (lambda0 - lambda1, lambda2 - lambda3) for an axis-aligned obstacle)
            float L_x, L_y;
            if (p.obs_theta[m] == 0.0f) {
                L_x = lb[0] - lb[1];
                L_y = lb[2] - lb[3];
            } else {
                L_x = A_m[0] * (lb[0] - lb[1]) + A_m[4] * (lb[2] - lb[3]);
                L_y = A_m[1] * (lb[0] - lb[1]) + A_m[5] * (lb[2] - lb[3]);
            }
            const float V_theta[2] = {
                R_theta_T[0][0] * L_x + R_theta_T[0][1] * L_y,
                R_theta_T[1][0] * L_x + R_theta_T[1][1] * L_y
            };
            for (int row = 0; row < 2; ++row) {
                float* Er = E + (m * 2 + row) * NX_BAR;
                Er[PT] = V_theta[row] * sv->EInvVec[PT];
                for (int j = 0; j < 4; ++j) Er[lambda_idx + j] = (R_T[row][0] * A_m[j * 2] + R_T[row][1] * A_m[j * 2 + 1]) * sv->EInvVec[lambda_idx + j];
                for (int j = 0; j < 4; ++j) Er[mu_idx + j]     = G_ego[j][row] * sv->EInvVec[mu_idx + j];
                cb[m * 2 + row] = V_theta[row] * theta;
            }
        }

        // Normalized inverse ADMM metric weights r_inv[c] = rho_0 / rho_c
        // (equals 1.0 identically when RhoVec is uniform; exact R^-1 metric when anisotropic)
        const float rho_ref = fmaxf(sv->RhoVec[0], 1e-12f);

        // Precompute weighted Gram matrix G = F R_rel^-1 F^T + 1e-8 * I once per SQP iteration
        for (int m = 0; m < N_OBS; ++m) {
            for (int n = 0; n < N_OBS; ++n) {
                float g = (m == n) ? 1e-8f : 0.0f;
                for (int c = 0; c < NX_BAR; ++c) {
                    const float ri = rho_ref / fmaxf(sv->RhoVec[c], 1e-12f);
                    g += F[m * NX_BAR + c] * F[n * NX_BAR + c] * ri;
                }
                FG[m * N_OBS + n] = g;
            }
        }

        // Precompute (E R_rel^-1 E^T)^-1 via Cholesky
        float EEt[N_EQ * N_EQ];
        for (int r = 0; r < N_EQ; ++r) {
            for (int c = 0; c < N_EQ; ++c) {
                float sum = 0.0f;
                for (int j = 0; j < NX_BAR; ++j) {
                    const float ri = rho_ref / fmaxf(sv->RhoVec[j], 1e-12f);
                    sum += E[r * NX_BAR + j] * E[c * NX_BAR + j] * ri;
                }
                EEt[r * N_EQ + c] = sum;
            }
        }
        spd_inverse<N_EQ>(EEt, data + CD_EI);

        // Pair penalty weights rho_P = RhoVec[a] used by the ADMM pair update (see fused_admm_kernel)
        for (int pp = 0; pp < PAIRS; ++pp) {
            int a, b;
            pair_members(pp, &a, &b);
            data[CD_RP + pp] = fmaxf(sv->RhoVec[a], 1e-12f);
        }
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

    __device__ static void project_stage(
        int j, float* w, const float* data,
        const SolverVectors<NX_BAR, NU>* sv,
        const Params& /*p*/
    ) {
        const float rho_ref = fmaxf(sv->RhoVec[0], 1e-12f);
        if constexpr (N_OBS <= 3) {
            if (j == 1) {
                const float* F  = data + CD_F;
                const float* fb = data + CD_FB;
                const float* FG = data + CD_FG;

                float viol[N_OBS];
                bool any_viol = false;
                for (int m = 0; m < N_OBS; ++m) {
                    float aw = 0.0f;
                    for (int c = 0; c < NX_BAR; ++c) aw += F[m * NX_BAR + c] * w[c];
                    viol[m] = fb[m] - aw;
                    if (viol[m] > 0.0f) any_viol = true;
                }
                if (!any_viol) return;

                if constexpr (N_OBS == 1) {
                    const float t0 = viol[0] / FG[0];
                    for (int c = 0; c < NX_BAR; ++c) w[c] += (t0 * F[c]) * (rho_ref / fmaxf(sv->RhoVec[c], 1e-12f));
                } else if constexpr (N_OBS == 2) {
                    const float g00 = FG[0], g01 = FG[1], g11 = FG[3];
                    float t0 = 0.0f, t1 = 0.0f;
                    bool done = false;
                    if (viol[0] > 0.0f) {
                        float t = viol[0] / g00;
                        if (viol[1] - t * g01 <= 0.0f) { t0 = t; done = true; }
                    }
                    if (!done && viol[1] > 0.0f) {
                        float t = viol[1] / g11;
                        if (viol[0] - t * g01 <= 0.0f) { t1 = t; done = true; }
                    }
                    if (!done) {
                        const float det = g00 * g11 - g01 * g01;
                        t0 = fmaxf(0.0f, (g11 * viol[0] - g01 * viol[1]) / det);
                        t1 = fmaxf(0.0f, (g00 * viol[1] - g01 * viol[0]) / det);
                    }
                    for (int c = 0; c < NX_BAR; ++c) {
                        const float ri = rho_ref / fmaxf(sv->RhoVec[c], 1e-12f);
                        w[c] += (t0 * F[c] + t1 * F[NX_BAR + c]) * ri;
                    }
                } else {
                    const float g00 = FG[0], g01 = FG[1], g02 = FG[2];
                    const float g11 = FG[4], g12 = FG[5], g22 = FG[8];
                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;
                    bool done = false;

                    if (viol[0] > 0.0f) {
                        float ta = viol[0] / g00;
                        if (viol[1] - ta * g01 <= 0.0f && viol[2] - ta * g02 <= 0.0f) { t0 = ta; done = true; }
                    }
                    if (!done && viol[1] > 0.0f) {
                        float ta = viol[1] / g11;
                        if (viol[0] - ta * g01 <= 0.0f && viol[2] - ta * g12 <= 0.0f) { t1 = ta; done = true; }
                    }
                    if (!done && viol[2] > 0.0f) {
                        float ta = viol[2] / g22;
                        if (viol[0] - ta * g02 <= 0.0f && viol[1] - ta * g12 <= 0.0f) { t2 = ta; done = true; }
                    }
                    if (!done) {
                        float det = g00 * g11 - g01 * g01;
                        if (det > 1e-12f) {
                            float ta = (g11 * viol[0] - g01 * viol[1]) / det;
                            float tb = (g00 * viol[1] - g01 * viol[0]) / det;
                            if (ta >= 0.0f && tb >= 0.0f && (viol[2] - ta * g02 - tb * g12 <= 0.0f)) {
                                t0 = ta; t1 = tb; done = true;
                            }
                        }
                    }
                    if (!done) {
                        float det = g00 * g22 - g02 * g02;
                        if (det > 1e-12f) {
                            float ta = (g22 * viol[0] - g02 * viol[2]) / det;
                            float tb = (g00 * viol[2] - g02 * viol[0]) / det;
                            if (ta >= 0.0f && tb >= 0.0f && (viol[1] - ta * g01 - tb * g12 <= 0.0f)) {
                                t0 = ta; t2 = tb; done = true;
                            }
                        }
                    }
                    if (!done) {
                        float det = g11 * g22 - g12 * g12;
                        if (det > 1e-12f) {
                            float ta = (g22 * viol[1] - g12 * viol[2]) / det;
                            float tb = (g11 * viol[2] - g12 * viol[1]) / det;
                            if (ta >= 0.0f && tb >= 0.0f && (viol[0] - ta * g01 - tb * g02 <= 0.0f)) {
                                t1 = ta; t2 = tb; done = true;
                            }
                        }
                    }
                    if (!done) {
                        float l00 = sqrtf(fmaxf(g00, 1e-12f));
                        float l10 = g01 / l00;
                        float l20 = g02 / l00;
                        float l11 = sqrtf(fmaxf(g11 - l10 * l10, 1e-12f));
                        float l21 = (g12 - l20 * l10) / l11;
                        float l22 = sqrtf(fmaxf(g22 - l20 * l20 - l21 * l21, 1e-12f));
                        float y0 = viol[0] / l00;
                        float y1 = (viol[1] - l10 * y0) / l11;
                        float y2 = (viol[2] - l20 * y0 - l21 * y1) / l22;
                        t2 = fmaxf(0.0f, y2 / l22);
                        t1 = fmaxf(0.0f, (y1 - l21 * t2) / l11);
                        t0 = fmaxf(0.0f, (y0 - l10 * t1 - l20 * t2) / l00);
                    }
                    for (int c = 0; c < NX_BAR; ++c) {
                        const float ri = rho_ref / fmaxf(sv->RhoVec[c], 1e-12f);
                        w[c] += (t0 * F[c] + t1 * F[NX_BAR + c] + t2 * F[2 * NX_BAR + c]) * ri;
                    }
                }
            } else if (j == 2) {
                const float* E  = data + CD_E;
                const float* cb = data + CD_CB;
                const float* EI = data + CD_EI;
                float res[N_EQ], lam[N_EQ];
                for (int r = 0; r < N_EQ; ++r) {
                    float v = 0.0f;
                    for (int c = 0; c < NX_BAR; ++c) v += E[r * NX_BAR + c] * w[c];
                    res[r] = v - cb[r];
                }
                for (int r = 0; r < N_EQ; ++r) {
                    float v = 0.0f;
                    for (int c = 0; c < N_EQ; ++c) v += EI[r * N_EQ + c] * res[c];
                    lam[r] = v;
                }
                for (int c = 0; c < NX_BAR; ++c) {
                    float corr = 0.0f;
                    for (int r = 0; r < N_EQ; ++r) corr += E[r * NX_BAR + c] * lam[r];
                    w[c] -= corr * (rho_ref / fmaxf(sv->RhoVec[c], 1e-12f));
                }
            }
        } else {
            // General N_OBS >= 4: one dedicated consensus slack copy per obstacle half-space
            // (copies 1..N_OBS -> exact closed-form single-halfspace projection in parallel),
            // plus copy (N_OBS + 1) -> exact affine equality projection via (E R_rel^-1 E^T)^-1.
            if (j >= 1 && j <= N_OBS) {
                const int m = j - 1;
                const float* Fm = data + CD_F + m * NX_BAR;
                const float fbm = data[CD_FB + m];
                const float gmm = data[CD_FG + m * N_OBS + m];
                float aw = 0.0f;
                for (int c = 0; c < NX_BAR; ++c) aw += Fm[c] * w[c];
                const float viol = fbm - aw;
                if (viol > 0.0f && gmm > 1e-12f) {
                    const float tm = viol / gmm;
                    for (int c = 0; c < NX_BAR; ++c) w[c] += (tm * Fm[c]) * (rho_ref / fmaxf(sv->RhoVec[c], 1e-12f));
                }
            } else if (j == N_OBS + 1) {
                const float* E  = data + CD_E;
                const float* cb = data + CD_CB;
                const float* EI = data + CD_EI;
                float res[N_EQ], lam[N_EQ];
                for (int r = 0; r < N_EQ; ++r) {
                    float v = 0.0f;
                    for (int c = 0; c < NX_BAR; ++c) v += E[r * NX_BAR + c] * w[c];
                    res[r] = v - cb[r];
                }
                for (int r = 0; r < N_EQ; ++r) {
                    float v = 0.0f;
                    for (int c = 0; c < N_EQ; ++c) v += EI[r * N_EQ + c] * res[c];
                    lam[r] = v;
                }
                for (int c = 0; c < NX_BAR; ++c) {
                    float corr = 0.0f;
                    for (int r = 0; r < N_EQ; ++r) corr += E[r * NX_BAR + c] * lam[r];
                    w[c] -= corr * (rho_ref / fmaxf(sv->RhoVec[c], 1e-12f));
                }
            }
        }
    }

    __host__ __device__ static void pair_members(int p, int* a, int* b) {
        *a = D0 + (p / 2) * 8 + 2 * (p % 2);
        *b = *a + 1;
    }

    __host__ __device__ static int pair_of(int i, int* partner, float* sign) {
        const int r = i - D0;
        if (r < 0) return -1;
        const int m = r / 8;
        if (m >= N_OBS) return -1;
        const int off = r % 8;
        if (off >= 4) return -1;
        *partner = i + ((off % 2 == 0) ? 1 : -1);
        *sign    = (off % 2 == 0) ? 1.0f : -1.0f;
        return 2 * m + off / 2;
    }

    // Exact projection of each obstacle's (s_2m, s_2m+1) onto the unit disk in the pair metric
    // diag(rho_P(2m), rho_P(2m+1)): closed form when the weights match, monotone KKT Newton otherwise.
    __device__ static void project_pairs(float* s, const float* data, const Params& /*p*/) {
        const float* rp = data + CD_RP;
        for (int m = 0; m < N_OBS; ++m) {
            const float w0 = rp[2 * m], w1 = rp[2 * m + 1];
            const float y0 = s[2 * m], y1 = s[2 * m + 1];
            if (w0 == w1) {
                const float n = fmaxf(1.0f, sqrtf(y0 * y0 + y1 * y1));
                s[2 * m]     /= n;
                s[2 * m + 1] /= n;
                continue;
            }
            if (y0 * y0 + y1 * y1 <= 1.0f) continue;
            // s_k = w_k y_k / (w_k + lam), find lam >= 0 with s_0^2 + s_1^2 = 1 (f convex, decreasing)
            float lam = 0.0f;
            for (int it = 0; it < 30; ++it) {
                const float d0 = w0 + lam, d1 = w1 + lam;
                const float s0 = w0 * y0 / d0, s1 = w1 * y1 / d1;
                const float f  = s0 * s0 + s1 * s1 - 1.0f;
                const float df = -2.0f * (s0 * s0 / d0 + s1 * s1 / d1);
                if (fabsf(f) < 1e-7f || df >= -1e-30f) break;
                lam = fmaxf(0.0f, lam - f / df);
            }
            float s0 = w0 * y0 / (w0 + lam), s1 = w1 * y1 / (w1 + lam);
            const float n = fmaxf(1.0f, sqrtf(s0 * s0 + s1 * s1)); // guard last-ulp infeasibility
            s[2 * m]     = s0 / n;
            s[2 * m + 1] = s1 / n;
        }
    }
};

// ============================================
//      3D OBCA: BOX-SHAPED BODY VS. BOX OBSTACLES
// ============================================
// The body is the box {pos + R y : G y <= g} with pose (pos, R) = Pose(x); obstacle m is {q : A_m q <= b_m}.
// They are at least d_min apart iff there are lambda_m, mu_m >= 0 (6 each) with
//     (A_m pos - b_m)^T lambda_m - g^T mu_m >= d_min,    G^T mu_m + R^T A_m^T lambda_m = 0,    ||A_m^T lambda_m|| <= 1.
//
// Pose is a user struct, evaluated once per stage and SQP iteration at the current state x (physical units):
//     struct Pose {
//         struct Params { ... };                                       // trivially copyable; may be empty
//         __host__ __device__ static void eval(const float* x, const Params& p, float* pos, float* R);
//                                                                      // pos[3], R[9] row-major, body to world
//         // Optional geometric Jacobian, row-major 3 x NX (pre-zeroed): d(pos) = Jv dx and the world-frame
//         // rotation increment Jw dx. Without it central finite differences of eval are used.
//         __host__ __device__ static void jacobian(const float* x, const Params& p, float* Jv, float* Jw);
//     };
// QuaternionPose below is the one of a free rigid body; a robot arm gives its forward kinematics. Several
// bodies of one model can each have their own OBCA3DConstraint in a CompositeConstraint.
//
// Uses 12 * N_OBS dual multipliers (>= 0) from index D0 on: lambda_m at D0 + 12 m + 0..5, mu_m at D0 + 12 m + 6..11,
// each ordered (+axis 0, -axis 0, +axis 1, -axis 1, +axis 2, -axis 2). The solver places them itself (hidden) for a model
// without passive inputs, or the model carries them (NU = NU_CTRL + 12 * N_OBS), as for OBCAConstraint.
//
// Consensus copies (COPIES = 1 + N_OBS, no pair constraints):
//   Copy 0:     box bounds [XMin, XMax] (inputs & mu >= 0), and exactly {lambda_m >= 0, ||A_m^T lambda_m|| <= 1} on each
//               lambda_m, where A_m^T lambda_m = (lambda_0 - lambda_1, lambda_2 - lambda_3, lambda_4 - lambda_5) in the obstacle's axes
//   Copy 1 + m: exact joint projection onto obstacle m's linearized distance half-space and 3 alignment equations;
//               it holds only the pose states and obstacle m's own duals

namespace detail {

template <typename Pose, typename P, typename = void>
struct has_pose_jacobian : std::false_type {};
template <typename Pose, typename P>
struct has_pose_jacobian<Pose, P, std::void_t<decltype(Pose::jacobian(
    static_cast<const float*>(nullptr), std::declval<const P&>(), static_cast<float*>(nullptr), static_cast<float*>(nullptr)))>>
    : std::true_type {};

// Exact projection of l = (l0+, l0-, l1+, l1-, l2+, l2-) onto {l >= 0, ||(l0+ - l0-, l1+ - l1-, l2+ - l2-)|| <= 1} in the metric
// diag(1 / r), r[STRIDE * t] the inverse weight of entry t. For a multiplier nu >= 0 of the norm the axes separate, each in
// closed form (a pair pulled together, or one entry at 0); nu solves ||d(nu)|| = 1, found by Newton on 1 / ||d|| (nearly linear in nu),
// with bisection where a step leaves the bracket.
template <int STRIDE>
__host__ __device__ __forceinline__ void project_obca_normal(float* l, const float* r) {
    const float l0[6] = {l[0], l[1], l[2], l[3], l[4], l[5]};
    float nu = 0.0f, lo = 0.0f, hi = 1e30f;
    for (int it = 0; it < 12; ++it) {
        float dd = 0.0f, dg = 0.0f; // ||d||^2 and -d . d'(nu)
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            const float ra = r[STRIDE * 2 * i], rb = r[STRIDE * (2 * i + 1)], a0 = l0[2 * i], b0 = l0[2 * i + 1];
            float ri = ra + rb, q = 1.0f / (1.0f + nu * ri), d = (a0 - b0) * q;
            float a = a0 - nu * ra * d, b = b0 + nu * rb * d;
            if (b0 < 0.0f && b < 0.0f)      { ri = ra; q = 1.0f / (1.0f + nu * ra); a = fmaxf(a0 * q, 0.0f); b = 0.0f; d = a; }
            else if (a0 < 0.0f && a < 0.0f) { ri = rb; q = 1.0f / (1.0f + nu * rb); b = fmaxf(b0 * q, 0.0f); a = 0.0f; d = -b; }
            l[2 * i] = a;
            l[2 * i + 1] = b;
            dd += d * d;
            dg += d * d * ri * q;
        }
        if ((nu == 0.0f && dd <= 1.0f) || fabsf(dd - 1.0f) < 2e-6f) return;
        if (dd > 1.0f) lo = nu; else hi = nu;
        nu += (sqrtf(dd) - 1.0f) * dd / dg;
        if (!(nu > lo && nu < hi)) nu = 0.5f * (lo + hi);
    }
}

} // namespace detail

// Pose of a free rigid body (e.g. a quadcopter): position x[IX], x[IY], x[IZ] and unit quaternion x[QW], x[QX], x[QY], x[QZ]
template <int NX, int IX, int IY, int IZ, int QW, int QX, int QY, int QZ>
struct QuaternionPose {
    static_assert(IX >= 0 && IX < NX && IY >= 0 && IY < NX && IZ >= 0 && IZ < NX && QW >= 0 && QW < NX
                  && QX >= 0 && QX < NX && QY >= 0 && QY < NX && QZ >= 0 && QZ < NX,
                  "QuaternionPose: the pose indices must be states (0 .. NX - 1)");
    struct Params {};

    __host__ __device__ static void eval(const float* x, const Params&, float* pos, float* R) {
        pos[0] = x[IX]; pos[1] = x[IY]; pos[2] = x[IZ];
        const float s = 2.0f / (x[QW] * x[QW] + x[QX] * x[QX] + x[QY] * x[QY] + x[QZ] * x[QZ]);
        const float w = x[QW], a = x[QX], b = x[QY], c = x[QZ];
        R[0] = 1.0f - s * (b * b + c * c); R[1] = s * (a * b - w * c);        R[2] = s * (a * c + w * b);
        R[3] = s * (a * b + w * c);        R[4] = 1.0f - s * (a * a + c * c); R[5] = s * (b * c - w * a);
        R[6] = s * (a * c - w * b);        R[7] = s * (b * c + w * a);        R[8] = 1.0f - s * (a * a + b * b);
    }

    __host__ __device__ static void jacobian(const float* x, const Params&, float* Jv, float* Jw) {
        Jv[IX] = 1.0f; Jv[NX + IY] = 1.0f; Jv[2 * NX + IZ] = 1.0f;
        const float s = 2.0f / (x[QW] * x[QW] + x[QX] * x[QX] + x[QY] * x[QY] + x[QZ] * x[QZ]);
        const float w = s * x[QW], a = s * x[QX], b = s * x[QY], c = s * x[QZ];
        Jw[QW] = -a;          Jw[QX] = w;           Jw[QY] = -c;          Jw[QZ] = b;
        Jw[NX + QW] = -b;     Jw[NX + QX] = c;      Jw[NX + QY] = w;      Jw[NX + QZ] = -a;
        Jw[2 * NX + QW] = -c; Jw[2 * NX + QX] = -b; Jw[2 * NX + QY] = a;  Jw[2 * NX + QZ] = w;
    }
};

template <typename Model, int N_OBS, typename Pose, int DUAL0 = -1>
struct OBCA3DConstraint {
    using Traits = ModelTraits<Model>;
    static constexpr int NX      = Traits::NX;
    static constexpr int NU_CTRL = Traits::NU_CTRL;
    static constexpr int NX_USER = NX + NU_CTRL + Traits::N_GLOBAL + Traits::N_AUX;
    static constexpr int NX_BAR  = Traits::NX_BAR;
    static constexpr int NU      = Traits::NU;
    static constexpr int N_DUAL  = 12;             // per obstacle
    static constexpr int D0      = (DUAL0 >= 0) ? DUAL0 : NX_USER;

    static_assert(N_OBS >= 1, "OBCA3DConstraint requires N_OBS >= 1");
    static_assert(DUAL0 >= 0 ? (D0 >= NX_USER && D0 + N_DUAL * N_OBS <= NX_BAR)
                             : (Traits::N_PASSIVE_MANUAL == 0 || Traits::N_PASSIVE_MANUAL == N_DUAL * N_OBS),
                  "OBCA3DConstraint: give the model no manual passive inputs (the solver adds the 12 * N_OBS duals) "
                  "or exactly 12 * N_OBS of them");

    // Duals placed by the solver when the model has none
    static constexpr int AUX = (DUAL0 < 0 && Traits::N_PASSIVE_MANUAL == 0) ? N_DUAL * N_OBS : 0;
    template <typename LM, int OFF, int> using Rebind = OBCA3DConstraint<LM, N_OBS, Pose, (AUX > 0) ? OFF : D0>;
    __host__ static void aux_bounds(int, float* lo, float*) { *lo = 0.0f; } // lambda, mu >= 0

    static constexpr int  COPIES       = 1 + N_OBS;
    static constexpr int  PAIRS        = 0;
    static constexpr bool MASKED       = true;
    static constexpr bool NEEDS_PREV_TRAJ  = false;
    static constexpr bool HAS_WARP_PROJECT = true;
    static constexpr bool BUILT_IN_BOX = true; // copy 0 projects onto the box bounds (a listed box merges into it)

    // Per obstacle, cached once per SQP iteration: bitmask of the pose states in use, their number n and indices, then
    // for the n + 12 active columns c (the pose states, then the duals): R^-1_c, E_c (3 rows), and f_c, the distance row
    // made R^-1-orthogonal to E; right-hand sides e (3) and h; (E R^-1 E^T)^-1; 1 / (f R^-1 f^T)
    static constexpr int MASK_WORDS = (NX + 31) / 32;
    static constexpr int MAX_COLS   = NX + N_DUAL;
    static constexpr int OFF_N      = MASK_WORDS;
    static constexpr int OFF_IDX    = OFF_N + 1;
    static constexpr int OFF_COL    = OFF_IDX + NX;
    static constexpr int COL_DATA   = 5;               // R^-1, E (3), f
    static constexpr int OFF_E      = OFF_COL + COL_DATA * MAX_COLS;
    static constexpr int OFF_H      = OFF_E + 3;
    static constexpr int OFF_GINV   = OFF_H + 1;
    static constexpr int OFF_FINV   = OFF_GINV + 9;
    static constexpr int OBS_DATA   = OFF_FINV + 1;
    static constexpr int DATA_SIZE  = N_OBS * OBS_DATA;

    struct Params {
        float obs_center[3 * N_OBS];   // obstacle centers (world)
        float obs_half[3 * N_OBS];     // half-extents along the obstacle's own axes
        float obs_rot[9 * N_OBS];      // rotations, row-major, obstacle to world
        float ego_g[6];                // the body box from its reference point: extents along +x, -x, +y, -y, +z, -z
        float d_min;                   // minimum distance (m)
        typename Pose::Params pose;

        __host__ Params() : ego_g{0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f}, d_min(0.1f), pose{} {
            for (int i = 0; i < 3 * N_OBS; ++i) { obs_center[i] = 100.0f; obs_half[i] = 0.5f; }
            for (int i = 0; i < 9 * N_OBS; ++i) obs_rot[i] = (i % 9 % 4 == 0) ? 1.0f : 0.0f;
        }
    };

    __host__ __device__ static constexpr bool is_lambda(int i) {
        return i >= D0 && i < D0 + N_DUAL * N_OBS && (i - D0) % N_DUAL < 6;
    }

    __device__ static constexpr bool in_copy(int j, int i) {
        return j == 0 || i < NX || (i >= D0 + N_DUAL * (j - 1) && i < D0 + N_DUAL * j);
    }

    __device__ static bool in_copy(int j, int i, const float* data) {
        if (j == 0) return true;
        if (i >= NX) return i >= D0 + N_DUAL * (j - 1) && i < D0 + N_DUAL * j;
        return ((detail::load_u32(data + (j - 1) * OBS_DATA + (i >> 5)) >> (i & 31)) & 1u) != 0u;
    }

    // Geometric Jacobian of the pose at x, by central differences if Pose has none
    __host__ __device__ static void pose_jacobian(const float* x, const typename Pose::Params& p, const float* R, float* Jv, float* Jw) {
        for (int i = 0; i < 3 * NX; ++i) { Jv[i] = 0.0f; Jw[i] = 0.0f; }
        if constexpr (detail::has_pose_jacobian<Pose, typename Pose::Params>::value) {
            Pose::jacobian(x, p, Jv, Jw);
        } else {
            constexpr float eps = 1e-2f;
            float xt[NX], p0[3], p1[3], R0[9], R1[9];
            for (int i = 0; i < NX; ++i) xt[i] = x[i];
            for (int c = 0; c < NX; ++c) {
                xt[c] = x[c] + eps; Pose::eval(xt, p, p1, R1);
                xt[c] = x[c] - eps; Pose::eval(xt, p, p0, R0);
                xt[c] = x[c];
                for (int i = 0; i < 3; ++i) Jv[i * NX + c] = (p1[i] - p0[i]) / (2.0f * eps);
                float S[9]; // dR R^T, skew-symmetric to first order
                for (int i = 0; i < 3; ++i)
                    for (int j = 0; j < 3; ++j) {
                        S[i * 3 + j] = 0.0f;
                        for (int k = 0; k < 3; ++k) S[i * 3 + j] += (R1[i * 3 + k] - R0[i * 3 + k]) * R[j * 3 + k];
                    }
                Jw[c]          = (S[7] - S[5]) / (4.0f * eps);
                Jw[NX + c]     = (S[2] - S[6]) / (4.0f * eps);
                Jw[2 * NX + c] = (S[3] - S[1]) / (4.0f * eps);
            }
        }
    }

    // Largest violation at w (physical), with the plan's own multipliers: how far the distance they prove is below
    // d_min, and the residual of G^T mu + R^T A^T lambda = 0
    __device__ static float violation(const float* w, const Params& p) {
        float pos[3], R[9], worst = 0.0f;
        Pose::eval(w, p.pose, pos, R);
        for (int m = 0; m < N_OBS; ++m) {
            const float* const Ro  = p.obs_rot + 9 * m;
            const float* const lam = w + D0 + N_DUAL * m;
            const float* const mu  = lam + 6;
            float dist = 0.0f, L[3] = {0.0f, 0.0f, 0.0f};
            for (int i = 0; i < 3; ++i) {
                float off = 0.0f;
                for (int r = 0; r < 3; ++r) {
                    off  += Ro[3 * r + i] * (pos[r] - p.obs_center[3 * m + r]);
                    L[r] += Ro[3 * r + i] * (lam[2 * i] - lam[2 * i + 1]);
                }
                dist += (off - p.obs_half[3 * m + i]) * lam[2 * i] + (-off - p.obs_half[3 * m + i]) * lam[2 * i + 1]
                      - p.ego_g[2 * i] * mu[2 * i] - p.ego_g[2 * i + 1] * mu[2 * i + 1];
            }
            worst = fmaxf(worst, p.d_min - dist);
            for (int r = 0; r < 3; ++r) {
                worst = fmaxf(worst, fabsf(mu[2 * r] - mu[2 * r + 1] + R[r] * L[0] + R[3 + r] * L[1] + R[6 + r] * L[2]));
            }
        }
        return worst;
    }

    __device__ static void linearize(
        int /*k*/, const float* w, const float* /*wp*/,
        const SolverVectors<NX_BAR, NU>* sv,
        const Params& p, float* data
    ) {
        float x[NX], pos[3], R[9], Jv[3 * NX], Jw[3 * NX];
        for (int i = 0; i < NX; ++i) x[i] = w[i] * sv->EInvVec[i];
        Pose::eval(x, p.pose, pos, R);
        pose_jacobian(x, p.pose, R, Jv, Jw);

        for (int m = 0; m < N_OBS; ++m) {
            float* d = data + m * OBS_DATA;
            const float* Ro = p.obs_rot + 9 * m;
            const int l0 = D0 + N_DUAL * m;

            // Normal L = A^T lambda, the obstacle-frame offset of the body, and L in the body frame's axes
            float dl[3], L[3];
            for (int i = 0; i < 3; ++i) dl[i] = w[l0 + 2 * i] * sv->EInvVec[l0 + 2 * i] - w[l0 + 2 * i + 1] * sv->EInvVec[l0 + 2 * i + 1];
            for (int i = 0; i < 3; ++i) L[i] = Ro[3 * i] * dl[0] + Ro[3 * i + 1] * dl[1] + Ro[3 * i + 2] * dl[2];

            float e[3] = {0.0f, 0.0f, 0.0f}, h = p.d_min;
            unsigned mask[MASK_WORDS] = {};
            int n = 0;
            float* col = d + OFF_COL;

            // Pose states: d(distance) = L . Jv dx,  d(R^T L) = R^T (L x Jw dx)
            for (int c = 0; c < NX; ++c) {
                const float v0 = Jv[c], v1 = Jv[NX + c], v2 = Jv[2 * NX + c];
                const float w0 = Jw[c], w1 = Jw[NX + c], w2 = Jw[2 * NX + c];
                if (v0 == 0.0f && v1 == 0.0f && v2 == 0.0f && w0 == 0.0f && w1 == 0.0f && w2 == 0.0f) continue;
                const float t0 = L[1] * w2 - L[2] * w1, t1 = L[2] * w0 - L[0] * w2, t2 = L[0] * w1 - L[1] * w0;
                const float ei = sv->EInvVec[c];
                col[0] = 1.0f / fmaxf(sv->RhoVec[c], 1e-12f);
                for (int r = 0; r < 3; ++r) {
                    const float ec = R[r] * t0 + R[3 + r] * t1 + R[6 + r] * t2;
                    e[r] += ec * x[c];
                    col[1 + r] = ec * ei;
                }
                const float fc = L[0] * v0 + L[1] * v1 + L[2] * v2;
                h += fc * x[c];
                col[4] = fc * ei;
                detail::store_i32(d + OFF_IDX + n, c);
                mask[c >> 5] |= (1u << (c & 31));
                ++n;
                col += COL_DATA;
            }
            for (int mw = 0; mw < MASK_WORDS; ++mw) detail::store_u32(d + mw, mask[mw]);
            detail::store_i32(d + OFF_N, n);

            // Duals: lambda_(+-i) has the obstacle's normal +-a_i, mu_(+-r) the body's normal +-r
            for (int t = 0; t < N_DUAL; ++t, col += COL_DATA) {
                const int  i  = (t % 6) / 2;
                const float s = (t & 1) ? -1.0f : 1.0f, ei = sv->EInvVec[l0 + t];
                col[0] = 1.0f / fmaxf(sv->RhoVec[l0 + t], 1e-12f);
                if (t < 6) {
                    const float a0 = Ro[i], a1 = Ro[3 + i], a2 = Ro[6 + i];
                    for (int r = 0; r < 3; ++r) col[1 + r] = s * (R[r] * a0 + R[3 + r] * a1 + R[6 + r] * a2) * ei;
                    const float off = a0 * (pos[0] - p.obs_center[3 * m]) + a1 * (pos[1] - p.obs_center[3 * m + 1])
                                    + a2 * (pos[2] - p.obs_center[3 * m + 2]);
                    col[4] = (s * off - p.obs_half[3 * m + i]) * ei;
                } else {
                    for (int r = 0; r < 3; ++r) col[1 + r] = (r == i) ? s * ei : 0.0f;
                    col[4] = -p.ego_g[t - 6] * ei;
                }
            }

            // G = E R^-1 E^T and f <- f - (f R^-1 E^T) G^-1 E, so the two projections decouple
            const int nc = n + N_DUAL;
            float G[9] = {1e-8f, 0.0f, 0.0f, 0.0f, 1e-8f, 0.0f, 0.0f, 0.0f, 1e-8f}, fE[3] = {0.0f, 0.0f, 0.0f};
            col = d + OFF_COL;
            for (int t = 0; t < nc; ++t, col += COL_DATA)
                for (int r = 0; r < 3; ++r) {
                    const float a = col[0] * col[1 + r];
                    for (int q = 0; q < 3; ++q) G[3 * r + q] += a * col[1 + q];
                    fE[r] += a * col[4];
                }
            float* Gi = d + OFF_GINV;
            spd_inverse<3>(G, Gi);
            float y[3], ff = 0.0f;
            for (int r = 0; r < 3; ++r) y[r] = Gi[3 * r] * fE[0] + Gi[3 * r + 1] * fE[1] + Gi[3 * r + 2] * fE[2];
            col = d + OFF_COL;
            for (int t = 0; t < nc; ++t, col += COL_DATA) {
                col[4] -= y[0] * col[1] + y[1] * col[2] + y[2] * col[3];
                ff += col[0] * col[4] * col[4];
            }
            for (int r = 0; r < 3; ++r) d[OFF_E + r] = e[r];
            d[OFF_H]    = h - (y[0] * e[0] + y[1] * e[1] + y[2] * e[2]);
            d[OFF_FINV] = (ff > 1e-12f) ? 1.0f / ff : 0.0f;
        }
    }

    __device__ static float project_elem(int j, int i, float w, const SolverVectors<NX_BAR, NU>* sv, const Params&) {
        return (j == 0 && !is_lambda(i)) ? fmaxf(sv->XMin[i], fminf(sv->XMax[i], w)) : w;
    }

    // Node-aware form used by the solver: honours per-node box bounds (set_stage_constraint_params)
    __device__ static float project_elem(int j, int i, int node, float w, const SolverVectors<NX_BAR, NU>* sv, const Params&) {
        return (j == 0 && !is_lambda(i)) ? clamp_to_bounds(sv, node, i, w) : w;
    }

    // Exact metric projection of copy j onto {E w = e, f w >= h} of obstacle j - 1. With f R^-1 E^T = 0 the step onto
    // the subspace leaves f w unchanged, so both steps follow from one pass over the active columns. The G lanes of a
    // sub-warp (G a power of two) share the columns; G = 1 is the single-lane form.
    __device__ __forceinline__ static void project_obstacle(int m, float* w, const float* data, int sub_lane, int G, unsigned group_mask) {
        const float* d  = data + m * OBS_DATA;
        const int    n  = detail::load_i32(d + OFF_N);
        const int    l0 = D0 + N_DUAL * m;

        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, fw = 0.0f;
        for (int t = sub_lane; t < n + N_DUAL; t += G) {
            const float* col = d + OFF_COL + COL_DATA * t;
            const float  v   = w[(t < n) ? detail::load_i32(d + OFF_IDX + t) : l0 + t - n];
            r0 += col[1] * v;
            r1 += col[2] * v;
            r2 += col[3] * v;
            fw += col[4] * v;
        }
        for (int o = G >> 1; o > 0; o >>= 1) {
            r0 += __shfl_xor_sync(group_mask, r0, o);
            r1 += __shfl_xor_sync(group_mask, r1, o);
            r2 += __shfl_xor_sync(group_mask, r2, o);
            fw += __shfl_xor_sync(group_mask, fw, o);
        }
        r0 -= d[OFF_E]; r1 -= d[OFF_E + 1]; r2 -= d[OFF_E + 2];

        const float* Gi = d + OFF_GINV;
        const float y0 = Gi[0] * r0 + Gi[1] * r1 + Gi[2] * r2;
        const float y1 = Gi[3] * r0 + Gi[4] * r1 + Gi[5] * r2;
        const float y2 = Gi[6] * r0 + Gi[7] * r1 + Gi[8] * r2;
        const float yf = fmaxf(d[OFF_H] - fw, 0.0f) * d[OFF_FINV];
        for (int t = sub_lane; t < n + N_DUAL; t += G) { // distinct columns: the lanes never write the same entry
            const float* col = d + OFF_COL + COL_DATA * t;
            const int    c   = (t < n) ? detail::load_i32(d + OFF_IDX + t) : l0 + t - n;
            w[c] += col[0] * (yf * col[4] - y0 * col[1] - y1 * col[2] - y2 * col[3]);
        }
    }

    // Sets of copy j; obstacles of copy 0 and columns of the others are shared by the G lanes of a sub-warp
    __device__ static void project_stage_warp(
        int j, float* w, const float* data, const SolverVectors<NX_BAR, NU>*, const Params&, int sub_lane, int G, unsigned group_mask
    ) {
        if (j == 0) {
            for (int m = sub_lane; m < N_OBS; m += G) {
                const float* d = data + m * OBS_DATA;
                detail::project_obca_normal<COL_DATA>(w + D0 + N_DUAL * m, d + OFF_COL + COL_DATA * detail::load_i32(d + OFF_N));
            }
        } else if (j <= N_OBS) {
            project_obstacle(j - 1, w, data, sub_lane, G, group_mask);
        }
    }

    __device__ static void project_stage(int j, float* w, const float* data, const SolverVectors<NX_BAR, NU>* sv, const Params& p) {
        project_stage_warp(j, w, data, sv, p, 0, 1, 0u);
    }

    __host__ __device__ static void pair_members(int, int* a, int* b) { *a = 0; *b = 0; }
    __host__ __device__ static int  pair_of(int, int* partner, float* sign) { *partner = -1; *sign = 0.0f; return -1; }
    __device__ static void project_pairs(float*, const float*, const Params&) {}
};

} // namespace cuda_mpc
