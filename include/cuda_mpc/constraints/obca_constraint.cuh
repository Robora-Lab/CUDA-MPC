// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/BabakAkbari/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License with Citation Requirement (see LICENSE). Any public work that uses
// this code must cite: B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive
// Control," arXiv:2608.03051, 2026.
//
// OBCAConstraint: optimization-based collision avoidance between a rectangular vehicle (or several
// bodies of one model) and rectangular obstacles, through dual multipliers the solver places itself.

#pragma once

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
    static constexpr int NX_BAR  = Traits::NX_BAR;
    static constexpr int NU      = Traits::NU;
    static constexpr int D0      = (DUAL0 >= 0) ? DUAL0 : NX + NU_CTRL;

    static_assert(N_OBS >= 1, "OBCAConstraint requires N_OBS >= 1");
    static_assert(IX >= 0 && IX < NX && IY >= 0 && IY < NX && ITHETA >= 0 && ITHETA < NX,
                  "OBCAConstraint: the pose indices IX, IY, ITHETA must be states (0 .. NX - 1)");
    static_assert(IX != IY && IX != ITHETA && IY != ITHETA, "OBCAConstraint: IX, IY and ITHETA must differ");
    static_assert(DUAL0 >= 0 ? (D0 >= NX + NU_CTRL && D0 + 8 * N_OBS <= NX_BAR)
                             : (Traits::N_DUAL == 0 || Traits::N_DUAL == 8 * N_OBS),
                  "OBCAConstraint: give the model no passive inputs (the solver adds the 8 * N_OBS duals) "
                  "or exactly NU - NU_CTRL = 8 * N_OBS of them");

    // Duals placed by the solver when the model has none
    static constexpr int AUX = (DUAL0 < 0 && Traits::N_DUAL == 0) ? 8 * N_OBS : 0;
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

    __device__ static constexpr bool in_copy(int /*j*/, int /*i*/) { return true; }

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

} // namespace cuda_mpc

