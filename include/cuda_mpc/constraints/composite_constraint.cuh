// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/Robora-Lab/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
// B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
// arXiv:2608.03051, 2026.
//
// CompositeConstraint and its convex primitives (BoxSet, LinearInequalitySet, AffineEqualitySet,
// L2BallSet, SecondOrderConeSet, AffineSecondOrderConeSet), each projected exactly in the ADMM metric.
// Any list of sets combines into one constraint, and their slacks are placed automatically.

#pragma once

#include <tuple>

#include "../common.cuh"
#include "../linalg.cuh"

namespace cuda_mpc {

// ============================================
//      REUSABLE CONSTRAINT SET PRIMITIVES
// ============================================
// Every primitive allocates the exact consensus slack copies (COPIES) needed so
// that EVERY projection is solved in exact closed form under the true ADMM
// diagonal metric R = diag(RhoVec) in scaled coordinates w = E * x_phys.
//
// Supported primitives (all freely composable via CompositeConstraint<Model, Sets...>):
//   1. BoxSet<Model>                      : XMin <= w <= XMax (exact closed form)
//   2. SecondOrderConeSet<Model, IZ, IX...> : ||x_rad||_2 <= slope * (x_z - offset)
//                                           (exact metric-weighted closed-form SOC projection)
//   3. L2BallSet<Model, IDX...>           : ||x[IDX...] - center||_2 <= radius
//                                           (exact closed form; weighted ellipsoid Newton fallback if anisotropic)
//   4. LinearInequalitySet<Model, N_ROWS> : A * x <= b
//                                           (COPIES = N_ROWS slack copies, each projected in exact
//                                            closed form under R = diag(RhoVec) in parallel)
//   5. AffineEqualitySet<Model, N_ROWS>   : C * x = d
//                                           (exact R^-1-weighted closed-form Cholesky projection)
//   6. AffineSecondOrderConeSet<Model, IT, IU...> : ||A x + b||_2 <= c^T x + d
//                                           (lifted onto slack entries t = x[IT], u = x[IU...]:
//                                            copy 0 = exact affine projection onto {u = A x + b, t = c^T x + d},
//                                            copy 1 = closed-form unit Lorentz cone projection ||u||_2 <= t)
//   7. NonlinearInequalitySet<Model, G>   : g(x) <= 0 for a user function g (constraints/nonlinear_constraint.cuh;
//                                           linearized once per SQP iteration, each row's half-space
//                                           projected in exact closed form like LinearInequalitySet)

// 1. Elementwise box bounds: XMin[i] <= z[i] <= XMax[i]
// The bounds are its BoxParams (host only). Next to a constraint that enforces the box itself
// (OBCA, swarm) it is merged into that one's box, not projected a second time.
template <typename Model, typename P = BoxParams<ModelTraits<Model>::NX, ModelTraits<Model>::NU>>
struct BoxSet {
    using Traits = ModelTraits<Model>;
    using Params = P;
    template <typename LM, int, int> using Rebind = BoxSet<LM, P>;
    template <typename Q> using WithParams = BoxSet<Model, Q>;
    static constexpr bool IS_BOX = true;

    static constexpr int  COPIES            = 1;
    static constexpr int  PAIRS             = 0;
    static constexpr int  DATA_SIZE         = 0;
    static constexpr bool MASKED            = false;
    static constexpr bool HAS_STAGE_PROJECT = false;

    __device__ static constexpr bool in_copy(int /*j*/, int /*i*/) { return true; }

    __device__ static void linearize(
        int, const float*, const float*,
        const SolverVectors<Traits::NX_BAR, Traits::NU>*,
        const Params&, float*
    ) {}

    __device__ static float project_elem(
        int /*j*/, int i, float w,
        const SolverVectors<Traits::NX_BAR, Traits::NU>* sv,
        const Params&
    ) {
        return fmaxf(sv->XMin[i], fminf(sv->XMax[i], w));
    }

    // Node-aware form used by the solver: honours per-node box bounds (set_stage_constraint_params)
    __device__ static float project_elem(
        int /*j*/, int i, int node, float w,
        const SolverVectors<Traits::NX_BAR, Traits::NU>* sv,
        const Params&
    ) {
        return clamp_to_bounds(sv, node, i, w);
    }

    __device__ static void project_stage(
        int, float*, const float*,
        const SolverVectors<Traits::NX_BAR, Traits::NU>*,
        const Params&
    ) {}

    __host__ __device__ static void pair_members(int, int* a, int* b) { *a = 0; *b = 0; }
    __host__ __device__ static int  pair_of(int, int* partner, float* sign) { *partner = -1; *sign = 0.0f; return -1; }
    __device__ static void project_pairs(float*, const float*, const Params&) {}
};

// 2. Second-Order (Lorentz / Friction / Glideslope / Tilt) Cone:
//      || [x[IX_0], x[IX_1], ...] ||_2 <= slope * (x[IZ] - offset)
//    Exact closed-form projection in the whitened ADMM metric q_k = sqrt(rho_k) * w_k.
template <typename Model, int IZ, int... IX>
struct SecondOrderConeSet {
    using Traits = ModelTraits<Model>;
    static constexpr int DIM_X = sizeof...(IX);
    static_assert(DIM_X >= 1, "SecondOrderConeSet requires at least one radial index");
    static_assert(IZ >= 0 && IZ < Traits::NX_BAR, "SecondOrderConeSet IZ out of range");
    static_assert(((IX >= 0 && IX < Traits::NX_BAR && IX != IZ) && ...), "SecondOrderConeSet IX out of range or equal to IZ");
    template <typename LM, int, int> using Rebind = SecondOrderConeSet<LM, IZ, IX...>;

    struct Params {
        float slope  = 1.0f; // cone half-angle tangent (e.g. tan(theta_max) or friction mu)
        float offset = 0.0f; // apex offset along IZ in physical coordinates
    };

    static constexpr int  COPIES    = 1;
    static constexpr int  PAIRS     = 0;
    static constexpr int  DATA_SIZE = 0;
    static constexpr bool MASKED    = true;

    __device__ static constexpr bool in_copy(int /*j*/, int i) {
        return (i == IZ) || ((i == IX) || ...);
    }

    __device__ static void linearize(
        int, const float*, const float*,
        const SolverVectors<Traits::NX_BAR, Traits::NU>*,
        const Params&, float*
    ) {}

    __device__ static float project_elem(
        int, int, float w,
        const SolverVectors<Traits::NX_BAR, Traits::NU>*,
        const Params&
    ) { return w; }

    __device__ static void project_stage(
        int /*j*/, float* w, const float*,
        const SolverVectors<Traits::NX_BAR, Traits::NU>* sv,
        const Params& p
    ) {
        constexpr int idxs[DIM_X] = {IX...};

        // Whitened metric weights in physical coordinates: wt_k = rho_k * E_k^2
        const float wt_z = fmaxf(sv->RhoVec[IZ], 1e-12f) * sv->EVec[IZ] * sv->EVec[IZ];
        const float s_phys = fmaxf(p.slope, 1e-6f);
        const float t0 = w[IZ] * sv->EInvVec[IZ] - p.offset;

        float x0[DIM_X];
        float wt[DIM_X];
        float r0_sq = 0.0f;
        bool isotropic_radial = true;
        const float wt0 = fmaxf(sv->RhoVec[idxs[0]], 1e-12f) * sv->EVec[idxs[0]] * sv->EVec[idxs[0]];
        #pragma unroll
        for (int k = 0; k < DIM_X; ++k) {
            x0[k] = w[idxs[k]] * sv->EInvVec[idxs[k]];
            wt[k] = fmaxf(sv->RhoVec[idxs[k]], 1e-12f) * sv->EVec[idxs[k]] * sv->EVec[idxs[k]];
            if constexpr (DIM_X >= 2) {
                if (fabsf(wt[k] - wt0) > 1e-4f * fmaxf(wt0, wt[k])) isotropic_radial = false; // relative: weights rho*E^2 can be << 1
            }
            r0_sq += x0[k] * x0[k];
        }
        const float r0 = sqrtf(r0_sq);

        // Case 1: already inside cone (r0 <= slope * t0)
        if (t0 >= 0.0f && r0 <= s_phys * t0) return;

        if (DIM_X == 1 || isotropic_radial) {
            // Exact 0-iteration closed-form projection in whitened metric q_k = sqrt(wt_k) * x_k
            const float alpha_z = sqrtf(wt_z);
            const float alpha_x = sqrtf(wt0);
            const float r = r0 * alpha_x;
            const float t = t0 * alpha_z;
            const float s = s_phys * (alpha_x / fmaxf(alpha_z, 1e-12f));

            const float dot = s * r + t;
            if (dot <= 0.0f) {
                #pragma unroll
                for (int k = 0; k < DIM_X; ++k) w[idxs[k]] = 0.0f;
                w[IZ] = p.offset * sv->EVec[IZ];
                return;
            }
            const float alpha = dot / (s * s + 1.0f);
            const float scale = (alpha * s) / fmaxf(r, 1e-12f);
            #pragma unroll
            for (int k = 0; k < DIM_X; ++k) {
                w[idxs[k]] = (x0[k] * scale) * sv->EVec[idxs[k]];
            }
            w[IZ] = (p.offset + alpha / alpha_z) * sv->EVec[IZ];
            return;
        }

        if constexpr (DIM_X >= 2) {
            // General anisotropic radial weights (DIM_X >= 2):
            // Case 2: polar cone check in metric W = diag(wt_z, wt_0, ...): s * ||W_x x0|| + wt_z * t0 <= 0
            float wx_sq = 0.0f;
            #pragma unroll
            for (int k = 0; k < DIM_X; ++k) wx_sq += (wt[k] * x0[k]) * (wt[k] * x0[k]);
            if (s_phys * sqrtf(wx_sq) + wt_z * t0 <= 0.0f) {
                #pragma unroll
                for (int k = 0; k < DIM_X; ++k) w[idxs[k]] = 0.0f;
                w[IZ] = p.offset * sv->EVec[IZ];
                return;
            }

            // Case 3: unique root gamma > 0 of strictly decreasing g(gamma) = (1 - c*gamma)*r(gamma) - s*t0 = 0
            // where c = s^2 / wt_z, x_k(gamma) = wt_k * x0_k / (wt_k + gamma).
            const float c = (s_phys * s_phys) / wt_z;
            float gam = (t0 > 0.0f) ? (0.5f / c) : (2.0f / c);
            for (int it = 0; it < 12; ++it) {
                float r2 = 0.0f, dg_num = 0.0f;
                #pragma unroll
                for (int k = 0; k < DIM_X; ++k) {
                    const float denom = wt[k] + gam;
                    const float xk = (wt[k] * x0[k]) / denom;
                    r2 += xk * xk;
                    dg_num += (xk * xk) * (1.0f + c * wt[k]) / denom;
                }
                const float r = sqrtf(fmaxf(r2, 1e-24f));
                const float g = (1.0f - c * gam) * r - s_phys * t0;
                const float dg = -dg_num / r;
                if (fabsf(g) < 1e-6f * fmaxf(r0, 1.0f) || dg >= -1e-20f) break;
                float gam_new = gam - g / dg;
                if (gam_new < 0.0f) gam_new = 0.5f * gam;
                gam = gam_new;
            }
            float r2_fin = 0.0f;
            #pragma unroll
            for (int k = 0; k < DIM_X; ++k) {
                const float xk = (wt[k] * x0[k]) / (wt[k] + gam);
                w[idxs[k]] = xk * sv->EVec[idxs[k]];
                r2_fin += xk * xk;
            }
            w[IZ] = (p.offset + sqrtf(r2_fin) / s_phys) * sv->EVec[IZ];
        }
    }

    __host__ __device__ static void pair_members(int, int* a, int* b) { *a = 0; *b = 0; }
    __host__ __device__ static int  pair_of(int, int* partner, float* sign) { *partner = -1; *sign = 0.0f; return -1; }
    __device__ static void project_pairs(float*, const float*, const Params&) {}
};

// 3. Euclidean L2 Ball (Norm Bound / Keep-In Sphere / Thrust or Speed Cap):
//      || x[IDX...] - center ||_2 <= radius
//    Exact closed-form Euclidean projection when isotropic; exact KKT root-find if weights differ.
template <typename Model, int... IDX>
struct L2BallSet {
    using Traits = ModelTraits<Model>;
    static constexpr int DIM = sizeof...(IDX);
    static_assert(DIM >= 1, "L2BallSet requires at least one variable index");
    static_assert(((IDX >= 0 && IDX < Traits::NX_BAR) && ...), "L2BallSet index out of range");
    template <typename LM, int, int> using Rebind = L2BallSet<LM, IDX...>;

    struct Params {
        float radius = 1.0f;
        float center[DIM] = {};
    };

    static constexpr int  COPIES    = 1;
    static constexpr int  PAIRS     = 0;
    static constexpr int  DATA_SIZE = 0;
    static constexpr bool MASKED    = true;

    __device__ static constexpr bool in_copy(int /*j*/, int i) {
        return ((i == IDX) || ...);
    }

    __device__ static void linearize(
        int, const float*, const float*,
        const SolverVectors<Traits::NX_BAR, Traits::NU>*,
        const Params&, float*
    ) {}

    __device__ static float project_elem(
        int, int, float w,
        const SolverVectors<Traits::NX_BAR, Traits::NU>*,
        const Params&
    ) { return w; }

    __device__ static void project_stage(
        int /*j*/, float* w, const float*,
        const SolverVectors<Traits::NX_BAR, Traits::NU>* sv,
        const Params& p
    ) {
        constexpr int idxs[DIM] = {IDX...};
        float d[DIM];
        float wt[DIM];
        float norm2 = 0.0f;
        bool isotropic = true;
        const float wt0 = fmaxf(sv->RhoVec[idxs[0]], 1e-12f) * sv->EVec[idxs[0]] * sv->EVec[idxs[0]];

        #pragma unroll
        for (int k = 0; k < DIM; ++k) {
            d[k] = w[idxs[k]] * sv->EInvVec[idxs[k]] - p.center[k];
            wt[k] = fmaxf(sv->RhoVec[idxs[k]], 1e-12f) * sv->EVec[idxs[k]] * sv->EVec[idxs[k]];
            if (fabsf(wt[k] - wt0) > 1e-4f * fmaxf(wt0, wt[k])) isotropic = false; // relative: weights rho*E^2 can be << 1
            norm2 += d[k] * d[k];
        }
        const float r2 = p.radius * p.radius;
        if (norm2 <= r2 || norm2 < 1e-24f) return;

        if constexpr (DIM == 1) {
            w[idxs[0]] = (p.center[0] + ((d[0] >= 0.0f) ? p.radius : -p.radius)) * sv->EVec[idxs[0]];
        } else if (isotropic) {
            // Exact closed-form Euclidean projection
            const float scale = p.radius / sqrtf(norm2);
            #pragma unroll
            for (int k = 0; k < DIM; ++k) {
                w[idxs[k]] = (p.center[k] + d[k] * scale) * sv->EVec[idxs[k]];
            }
        } else {
            // Exact weighted KKT projection: x_k = wt_k * d_k / (wt_k + lam), sum x_k^2 = R^2
            float lam = 0.0f;
            for (int it = 0; it < 8; ++it) {
                float f = -r2, df = 0.0f;
                #pragma unroll
                for (int k = 0; k < DIM; ++k) {
                    float denom = wt[k] + lam;
                    float xk = (wt[k] * d[k]) / denom;
                    f  += xk * xk;
                    df -= 2.0f * (xk * xk) / denom;
                }
                if (fabsf(f) < 1e-6f * r2 || df >= -1e-20f) break;
                lam = fmaxf(0.0f, lam - f / df);
            }
            #pragma unroll
            for (int k = 0; k < DIM; ++k) {
                float xk = (wt[k] * d[k]) / (wt[k] + lam);
                w[idxs[k]] = (p.center[k] + xk) * sv->EVec[idxs[k]];
            }
        }
    }

    __host__ __device__ static void pair_members(int, int* a, int* b) { *a = 0; *b = 0; }
    __host__ __device__ static int  pair_of(int, int* partner, float* sign) { *partner = -1; *sign = 0.0f; return -1; }
    __device__ static void project_pairs(float*, const float*, const Params&) {}
};

// 4. Polytopic / Half-Space Linear Inequalities: A * x_phys <= b (N_ROWS inequalities)
//    Allocates COPIES = N_ROWS dedicated consensus slack copies (one per half-space)
//    so every half-space projects in exact closed form in parallel under the ADMM
//    metric R = diag(RhoVec):
//      w <- w - (max(0, a_s^T w - b_r) / (a_s^T R^-1 a_s)) * R^-1 a_s
//    W: width of the rows of A (default NX_BAR); entries past W have zero coefficients. The solver uses
//    it for appended slack/dual inputs, which keep A at the model's own width.
template <typename Model, int N_ROWS, int W = ModelTraits<Model>::NX_BAR>
struct LinearInequalitySet {
    using Traits = ModelTraits<Model>;
    static constexpr int NX_BAR = Traits::NX_BAR;
    static_assert(N_ROWS >= 1, "LinearInequalitySet requires N_ROWS >= 1");
    static_assert(W >= 1 && W <= NX_BAR, "LinearInequalitySet row width W out of range");
    template <typename LM, int, int W2> using Rebind = LinearInequalitySet<LM, N_ROWS, W2>;

    struct Params {
        float A[N_ROWS * W] = {};
        float b[N_ROWS]     = {};

        __host__ void set_row(int r, const std::vector<float>& row_a, float rhs_b) {
            for (int c = 0; c < W; ++c) {
                A[r * W + c] = (c < (int)row_a.size()) ? row_a[c] : 0.0f;
            }
            b[r] = rhs_b;
        }
    };

    // Per row in `data`: active-column bitmask (MASK_WORDS), rhs b, and packed nonzero (a_s, a_s / (rho * denom)).
    // Precomputed once per parameter/cost update in linearize() so project_stage touches neither Params
    // (no local-memory stack spill) nor divisions, and zero columns drop out of consensus via in_copy(j, i, data).
    static constexpr int MASK_WORDS = (W + 31) / 32;
    static constexpr int OFF_B      = MASK_WORDS;
    static constexpr int OFF_AS     = OFF_B + 1;
    static constexpr int OFF_AR     = OFF_AS + W;
    static constexpr int ROW_DATA   = OFF_AR + W;

    static constexpr int  COPIES         = N_ROWS;
    static constexpr int  PAIRS          = 0;
    static constexpr int  DATA_SIZE      = N_ROWS * ROW_DATA;
    static constexpr bool MASKED         = true;
    static constexpr bool TRAJ_DEPENDENT = false;

    __device__ static constexpr bool in_copy(int /*j*/, int /*i*/) { return true; }

    __device__ static bool in_copy(int j, int i, const float* data) {
        if (j < 0 || j >= N_ROWS || i < 0 || i >= W) return false;
        const unsigned word = detail::load_u32(data + j * ROW_DATA + (i >> 5));
        return ((word >> (i & 31)) & 1u) != 0u;
    }

    __device__ static void linearize(
        int, const float*, const float*,
        const SolverVectors<NX_BAR, Traits::NU>* sv,
        const Params& p, float* data
    ) {
        for (int r = 0; r < N_ROWS; ++r) {
            float* row = data + r * ROW_DATA;
            const float* ar = p.A + r * W;
            unsigned mask[MASK_WORDS];
            #pragma unroll
            for (int mw = 0; mw < MASK_WORDS; ++mw) mask[mw] = 0u;

            float denom = 0.0f;
            int nnz = 0;
            for (int c = 0; c < W; ++c) {
                const float a_s = ar[c] * sv->EInvVec[c];
                if (a_s != 0.0f) {
                    const float inv_r = 1.0f / fmaxf(sv->RhoVec[c], 1e-12f);
                    denom += a_s * a_s * inv_r;
                    row[OFF_AS + nnz] = a_s;
                    row[OFF_AR + nnz] = a_s * inv_r;
                    mask[c >> 5] |= (1u << (c & 31));
                    ++nnz;
                }
            }
            if (denom > 1e-12f && nnz > 0) {
                const float inv_d = 1.0f / denom;
                for (int t = 0; t < nnz; ++t) row[OFF_AR + t] *= inv_d;
            } else {
                #pragma unroll
                for (int mw = 0; mw < MASK_WORDS; ++mw) mask[mw] = 0u;
            }
            #pragma unroll
            for (int mw = 0; mw < MASK_WORDS; ++mw) detail::store_u32(row + mw, mask[mw]);
            row[OFF_B] = p.b[r];
        }
    }

    __device__ static float project_elem(
        int, int, float w,
        const SolverVectors<NX_BAR, Traits::NU>*,
        const Params&
    ) { return w; }

    __device__ static void project_stage(
        int j, float* w, const float* data,
        const SolverVectors<NX_BAR, Traits::NU>*,
        const Params&
    ) {
        if (j < 0 || j >= N_ROWS) return;
        detail::project_packed_halfspace<MASK_WORDS>(data + j * ROW_DATA, OFF_B, OFF_AS, OFF_AR, w);
    }

    __host__ __device__ static void pair_members(int, int* a, int* b) { *a = 0; *b = 0; }
    __host__ __device__ static int  pair_of(int, int* partner, float* sign) { *partner = -1; *sign = 0.0f; return -1; }
    __device__ static void project_pairs(float*, const float*, const Params&) {}
};

// 5. Affine Equality Subspace: C * x_phys = d (N_ROWS linear equalities)
//    Exact closed-form projection under the ADMM metric R = diag(RhoVec):
//      w <- w - R^-1 C_s^T (C_s R^-1 C_s^T)^-1 (C_s w - d)
//    W: width of the rows of C (default NX_BAR), as for LinearInequalitySet.
template <typename Model, int N_ROWS, int W = ModelTraits<Model>::NX_BAR>
struct AffineEqualitySet {
    using Traits = ModelTraits<Model>;
    static constexpr int NX_BAR = Traits::NX_BAR;
    static_assert(N_ROWS >= 1, "AffineEqualitySet requires N_ROWS >= 1");
    static_assert(W >= 1 && W <= NX_BAR, "AffineEqualitySet row width W out of range");
    template <typename LM, int, int W2> using Rebind = AffineEqualitySet<LM, N_ROWS, W2>;

    struct Params {
        float C[N_ROWS * W] = {};
        float d[N_ROWS]     = {};

        __host__ void set_row(int r, const std::vector<float>& row_c, float rhs_d) {
            for (int c = 0; c < W; ++c) {
                C[r * W + c] = (c < (int)row_c.size()) ? row_c[c] : 0.0f;
            }
            d[r] = rhs_d;
        }
    };

    // Cached in `data` once per parameter/cost update: active-column bitmask (MASK_WORDS), n_act,
    // active column indices (W), precomputed 1/rho (W), rhs d (N_ROWS),
    // G^-1 = (C_s R^-1 C_s^T)^-1 (N_ROWS^2), and compact column-major scaled matrix C_col (n_act x N_ROWS).
    static constexpr int MASK_WORDS = (W + 31) / 32;
    static constexpr int OFF_NACT   = MASK_WORDS;
    static constexpr int OFF_COL    = OFF_NACT + 1;
    static constexpr int OFF_INVRHO = OFF_COL + W;
    static constexpr int OFF_D      = OFF_INVRHO + W;
    static constexpr int OFF_GINV   = OFF_D + N_ROWS;
    static constexpr int OFF_CCOL   = OFF_GINV + N_ROWS * N_ROWS;

    static constexpr int  COPIES           = 1;
    static constexpr int  PAIRS            = 0;
    static constexpr int  DATA_SIZE        = OFF_CCOL + W * N_ROWS;
    static constexpr bool MASKED           = true;
    static constexpr bool TRAJ_DEPENDENT   = false;
    static constexpr bool HAS_WARP_PROJECT = true;

    __device__ static constexpr bool in_copy(int /*j*/, int /*i*/) { return true; }

    __device__ static bool in_copy(int /*j*/, int i, const float* data) {
        if (i < 0 || i >= W) return false;
        const unsigned word = detail::load_u32(data + (i >> 5));
        return ((word >> (i & 31)) & 1u) != 0u;
    }

    __device__ static void linearize(
        int, const float*, const float*,
        const SolverVectors<NX_BAR, Traits::NU>* sv,
        const Params& p, float* data
    ) {
        unsigned mask[MASK_WORDS];
        #pragma unroll
        for (int mw = 0; mw < MASK_WORDS; ++mw) mask[mw] = 0u;

        int n_act = 0;
        for (int c = 0; c < W; ++c) {
            bool nz = false;
            for (int r = 0; r < N_ROWS; ++r) {
                if (p.C[r * W + c] != 0.0f) { nz = true; break; }
            }
            if (nz) {
                detail::store_i32(data + OFF_COL + n_act, c);
                mask[c >> 5] |= (1u << (c & 31));
                ++n_act;
            }
        }
        #pragma unroll
        for (int mw = 0; mw < MASK_WORDS; ++mw) detail::store_u32(data + mw, mask[mw]);
        detail::store_i32(data + OFF_NACT, n_act);
        for (int r = 0; r < N_ROWS; ++r) data[OFF_D + r] = p.d[r];
        if (n_act == 0) return;

        float* Ccol   = data + OFF_CCOL;
        float* invrho = data + OFF_INVRHO;
        for (int t = 0; t < n_act; ++t) {
            const int col = detail::load_i32(data + OFF_COL + t);
            const float ei = sv->EInvVec[col];
            invrho[t] = __fdiv_rn(1.0f, fmaxf(sv->RhoVec[col], 1e-12f));
            for (int r = 0; r < N_ROWS; ++r) Ccol[t * N_ROWS + r] = p.C[r * W + col] * ei;
        }
        float G[N_ROWS * N_ROWS];
        for (int r = 0; r < N_ROWS; ++r) {
            for (int q = r; q < N_ROWS; ++q) G[r * N_ROWS + q] = (r == q) ? 1e-8f : 0.0f;
        }
        for (int t = 0; t < n_act; ++t) {
            const float ir = invrho[t];
            const float* cc = Ccol + t * N_ROWS;
            for (int r = 0; r < N_ROWS; ++r) {
                const float cr = cc[r];
                if (cr == 0.0f) continue;
                const float cr_ir = cr * ir;
                for (int q = r; q < N_ROWS; ++q) G[r * N_ROWS + q] += cr_ir * cc[q];
            }
        }
        for (int r = 0; r < N_ROWS; ++r) {
            for (int q = r + 1; q < N_ROWS; ++q) G[q * N_ROWS + r] = G[r * N_ROWS + q];
        }
        spd_inverse<N_ROWS>(G, data + OFF_GINV);
    }

    __device__ static float project_elem(
        int, int, float w,
        const SolverVectors<NX_BAR, Traits::NU>*,
        const Params&
    ) { return w; }

    __device__ static void project_stage(
        int /*j*/, float* w, const float* data,
        const SolverVectors<NX_BAR, Traits::NU>*,
        const Params&
    ) {
        detail::project_affine_subspace<N_ROWS>(
            w, detail::load_i32(data + OFF_NACT),
            data + OFF_COL, data + OFF_INVRHO, data + OFF_D, data + OFF_GINV, data + OFF_CCOL
        );
    }

    __device__ static void project_stage_warp(
        int /*j*/, float* w, const float* data,
        const SolverVectors<NX_BAR, Traits::NU>*,
        const Params&, int sub_lane, int G, unsigned group_mask
    ) {
        detail::project_affine_subspace_warp<N_ROWS>(
            w, detail::load_i32(data + OFF_NACT),
            data + OFF_COL, data + OFF_INVRHO, data + OFF_D, data + OFF_GINV, data + OFF_CCOL,
            sub_lane, G, group_mask
        );
    }

    __host__ __device__ static void pair_members(int, int* a, int* b) { *a = 0; *b = 0; }
    __host__ __device__ static int  pair_of(int, int* partner, float* sign) { *partner = -1; *sign = 0.0f; return -1; }
    __device__ static void project_pairs(float*, const float*, const Params&) {}
};

// 6. General (Affine) Second-Order Cone: ||A x_phys + b||_2 <= c^T x_phys + d   (A: M x NX_BAR)
//    The metric projection onto this set has no closed form for general (A, c), so the constraint is
//    lifted onto M + 1 slack entries of the stage vector, t = x[IT] and u = x[IU_0..IU_{M-1}] (usually
//    extra passive inputs: NU_CTRL < NU, zero cost and no dynamics), and split into two consensus copies:
//      copy 0: exact affine projection onto  { u = A x + b,  t = c^T x + d }  (all entries,
//              cached (C_s R^-1 C_s^T)^-1 as in AffineEqualitySet)
//      copy 1: projection of (t, u) onto the unit Lorentz cone { ||u||_2 <= t } (slack entries only):
//              closed form when the slack weights rho * E^2 of u are equal, exact Newton otherwise
//    Consensus between the copies equates both sides, so any ADMM fixed point satisfies the original cone.
//    A and c may involve any entry except the slacks themselves (their columns there are ignored).
namespace detail {
template <int M, int W>
struct AffineSOCParams {
    float A[M * W] = {}; // row-major, physical coordinates
    float b[M]     = {};
    float c[W]     = {};
    float d        = 0.0f;

    __host__ void set_A_row(int r, const std::vector<float>& row_a, float rhs_b) {
        for (int j = 0; j < W; ++j) A[r * W + j] = (j < (int)row_a.size()) ? row_a[j] : 0.0f;
        b[r] = rhs_b;
    }
    __host__ void set_c(const std::vector<float>& vec_c, float rhs_d) {
        for (int j = 0; j < W; ++j) c[j] = (j < (int)vec_c.size()) ? vec_c[j] : 0.0f;
        d = rhs_d;
    }
};

// W: width of A's rows and c (the model's NX_BAR, or the user's when slacks/duals are appended)
template <typename Model, int W, int IT, int... IU>
struct AffineSOCImpl {
    using Traits = ModelTraits<Model>;
    static constexpr int NX_BAR = Traits::NX_BAR;
    static constexpr int M      = sizeof...(IU);
    static constexpr int N_EQ   = M + 1;
    static_assert(M >= 1, "AffineSecondOrderConeSet requires at least one radial slack index IU");
    static_assert(IT >= 0 && IT < NX_BAR, "AffineSecondOrderConeSet IT out of range");
    static_assert(((IU >= 0 && IU < NX_BAR && IU != IT) && ...), "AffineSecondOrderConeSet IU out of range or equal to IT");

    static_assert(W >= 1 && W <= NX_BAR, "AffineSecondOrderConeSet row width W out of range");
    template <typename LM, int, int W2> using Rebind = AffineSOCImpl<LM, W2, IT, IU...>;

    using Cone   = SecondOrderConeSet<Model, IT, IU...>;
    using Params = AffineSOCParams<M, W>;

    // Copy 0 lifting equalities cached in `data` (compact column-major C_col + G^-1, across
    // NX_BAR columns so appended slacks past W are included): avoids reading Params in project_stage
    // and masks out zero columns of A and c.
    static constexpr int MASK_WORDS = (NX_BAR + 31) / 32;
    static constexpr int OFF_NACT   = MASK_WORDS;
    static constexpr int OFF_COL    = OFF_NACT + 1;
    static constexpr int OFF_INVRHO = OFF_COL + NX_BAR;
    static constexpr int OFF_RHS    = OFF_INVRHO + NX_BAR;
    static constexpr int OFF_GINV   = OFF_RHS + N_EQ;
    static constexpr int OFF_CCOL   = OFF_GINV + N_EQ * N_EQ;

    static constexpr int  COPIES           = 2;
    static constexpr int  PAIRS            = 0;
    static constexpr int  DATA_SIZE        = OFF_CCOL + NX_BAR * N_EQ;
    static constexpr bool MASKED           = true;
    static constexpr bool TRAJ_DEPENDENT   = false;
    static constexpr bool HAS_WARP_PROJECT = true;

    __host__ __device__ static constexpr bool is_slack(int j) {
        return (j == IT) || ((j == IU) || ...);
    }

    __device__ static constexpr bool in_copy(int j, int i) {
        return (j == 0) ? true : is_slack(i);
    }

    __device__ static bool in_copy(int j, int i, const float* data) {
        if (j == 1) return is_slack(i);
        if (j != 0 || i < 0 || i >= NX_BAR) return false;
        const unsigned word = detail::load_u32(data + (i >> 5));
        return ((word >> (i & 31)) & 1u) != 0u;
    }

    // Physical coefficient of entry j in lifting row r:  row r < M: u_r - A_r x = b_r,  row M: t - c^T x = d
    __device__ static float coef(int r, int j, const Params& p) {
        constexpr int iu[M] = {IU...};
        if (r < M) return (j == iu[r]) ? 1.0f : ((is_slack(j) || (W < NX_BAR && j >= W)) ? 0.0f : -p.A[r * W + j]);
        return (j == IT) ? 1.0f : ((is_slack(j) || (W < NX_BAR && j >= W)) ? 0.0f : -p.c[j]);
    }

    __device__ static float rhs(int r, const Params& p) { return (r < M) ? p.b[r] : p.d; }

    __device__ static void linearize(
        int, const float*, const float*,
        const SolverVectors<NX_BAR, Traits::NU>* sv,
        const Params& p, float* data
    ) {
        unsigned mask[MASK_WORDS];
        #pragma unroll
        for (int mw = 0; mw < MASK_WORDS; ++mw) mask[mw] = 0u;

        int n_act = 0;
        for (int c = 0; c < NX_BAR; ++c) {
            bool nz = false;
            for (int r = 0; r < N_EQ; ++r) {
                if (coef(r, c, p) != 0.0f) { nz = true; break; }
            }
            if (nz) {
                detail::store_i32(data + OFF_COL + n_act, c);
                mask[c >> 5] |= (1u << (c & 31));
                ++n_act;
            }
        }
        #pragma unroll
        for (int mw = 0; mw < MASK_WORDS; ++mw) detail::store_u32(data + mw, mask[mw]);
        detail::store_i32(data + OFF_NACT, n_act);
        for (int r = 0; r < N_EQ; ++r) data[OFF_RHS + r] = rhs(r, p);
        if (n_act == 0) return;

        float* Ccol   = data + OFF_CCOL;
        float* invrho = data + OFF_INVRHO;
        for (int t = 0; t < n_act; ++t) {
            const int col = detail::load_i32(data + OFF_COL + t);
            const float ei = sv->EInvVec[col];
            invrho[t] = __fdiv_rn(1.0f, fmaxf(sv->RhoVec[col], 1e-12f));
            for (int r = 0; r < N_EQ; ++r) Ccol[t * N_EQ + r] = coef(r, col, p) * ei;
        }
        float G[N_EQ * N_EQ];
        for (int r = 0; r < N_EQ; ++r) {
            for (int q = r; q < N_EQ; ++q) G[r * N_EQ + q] = (r == q) ? 1e-8f : 0.0f;
        }
        for (int t = 0; t < n_act; ++t) {
            const float ir = invrho[t];
            const float* cc = Ccol + t * N_EQ;
            for (int r = 0; r < N_EQ; ++r) {
                const float cr = cc[r];
                if (cr == 0.0f) continue;
                const float cr_ir = cr * ir;
                for (int q = r; q < N_EQ; ++q) G[r * N_EQ + q] += cr_ir * cc[q];
            }
        }
        for (int r = 0; r < N_EQ; ++r) {
            for (int q = r + 1; q < N_EQ; ++q) G[q * N_EQ + r] = G[r * N_EQ + q];
        }
        spd_inverse<N_EQ>(G, data + OFF_GINV);
    }

    __device__ static float project_elem(
        int, int, float w,
        const SolverVectors<NX_BAR, Traits::NU>*,
        const Params&
    ) { return w; }

    __device__ static void project_stage(
        int j, float* w, const float* data,
        const SolverVectors<NX_BAR, Traits::NU>* sv,
        const Params&
    ) {
        if (j == 1) {
            Cone::project_stage(0, w, nullptr, sv, typename Cone::Params{}); // slope 1, offset 0
            return;
        }
        if (j != 0) return;
        detail::project_affine_subspace<N_EQ>(
            w, detail::load_i32(data + OFF_NACT),
            data + OFF_COL, data + OFF_INVRHO, data + OFF_RHS, data + OFF_GINV, data + OFF_CCOL
        );
    }

    __device__ static void project_stage_warp(
        int j, float* w, const float* data,
        const SolverVectors<NX_BAR, Traits::NU>* sv,
        const Params&, int sub_lane, int G, unsigned group_mask
    ) {
        if (j == 1) {
            if (sub_lane == 0) Cone::project_stage(0, w, nullptr, sv, typename Cone::Params{});
            return;
        }
        if (j != 0) return;
        detail::project_affine_subspace_warp<N_EQ>(
            w, detail::load_i32(data + OFF_NACT),
            data + OFF_COL, data + OFF_INVRHO, data + OFF_RHS, data + OFF_GINV, data + OFF_CCOL,
            sub_lane, G, group_mask
        );
    }

    __host__ __device__ static void pair_members(int, int* a, int* b) { *a = 0; *b = 0; }
    __host__ __device__ static int  pair_of(int, int* partner, float* sign) { *partner = -1; *sign = 0.0f; return -1; }
    __device__ static void project_pairs(float*, const float*, const Params&) {}
};

template <typename LM, int W, int OFF, typename Seq> struct affine_soc_auto;
template <typename LM, int W, int OFF, int... I>
struct affine_soc_auto<LM, W, OFF, std::integer_sequence<int, I...>> {
    using type = AffineSOCImpl<LM, W, OFF, (OFF + 1 + I)...>;
};
} // namespace detail

// Slacks placed by you: t at IT, u at IU... (passive inputs of the model)
template <typename Model, int IT, int... IU>
struct AffineSecondOrderConeSet : detail::AffineSOCImpl<Model, ModelTraits<Model>::NX_BAR, IT, IU...> {};

// AffineSecondOrderConeSet<Model, M>: an M-row cone whose M + 1 slacks the solver places itself.
// Use it like any constraint; MPCSolver appends the slacks to the model and keeps them hidden.
template <typename Model, int M>
struct AffineSecondOrderConeSet<Model, M> {
    static_assert(M >= 1, "AffineSecondOrderConeSet<Model, M> requires M >= 1 rows");
    using Params = detail::AffineSOCParams<M, ModelTraits<Model>::NX_BAR>;
    static constexpr int AUX = M + 1;
    template <typename LM, int OFF, int W>
    using Rebind = typename detail::affine_soc_auto<LM, W, OFF, std::make_integer_sequence<int, M>>::type;
    // Placeholders: only the rebound type is run (MPCSolver does this whenever AUX > 0)
    static constexpr int  COPIES = 0, PAIRS = 0, DATA_SIZE = 0;
    static constexpr bool MASKED = false;
};

// ============================================
//      COMPOSITE CONSTRAINT COMBINATOR
// ============================================
// Composes ANY list of constraint policies (BoxSet, SecondOrderConeSet, L2BallSet,
// LinearInequalitySet, AffineEqualitySet, OBCAConstraint<Model, N_OBS, IX, IY, ITHETA>,
// MultiAgentCollisionConstraint, or custom user structs) into a single
// zero-overhead consensus ADMM constraint policy.

// Constraints are found by type: Params::get<T>() and CompositeConstraint::bit<T>(). To name a
// constraint, derive a struct from it; the struct is a type of its own, so two constraints of the
// same kind can be told apart:
//   struct Glideslope : AffineSecondOrderConeSet<M, 2> {};
//   struct Tilt       : AffineSecondOrderConeSet<M, 2> {};
//   CompositeConstraint<M, BoxSet<M>, Glideslope, Tilt>   ->   cp.get<Tilt>()

namespace detail {

template <typename T, typename... Cs>
constexpr int count_named() { return (0 + ... + (std::is_same<T, Cs>::value ? 1 : 0)); }

template <typename T, typename... Cs>
constexpr int index_named() {
    int i = 0, found = -1;
    ((found = (found < 0 && std::is_same<T, Cs>::value) ? i : found, ++i), ...);
    return found;
}

template <typename T, typename... Cs>
constexpr int checked_index() {
    static_assert(count_named<T, Cs...>() > 0, "[cuda_mpc] get<T>() / bit<T>(): T is not a constraint of this CompositeConstraint");
    static_assert(count_named<T, Cs...>() < 2, "[cuda_mpc] get<T>() / bit<T>(): T is more than one constraint of the list; name each one with "
                                               "a struct derived from it (struct Name : Constraint {};) and use get<Name>()");
    return index_named<T, Cs...>();
}

template <int Idx, typename... Cs>
struct ParamPack;

template <int Idx>
struct ParamPack<Idx> {};

template <int Idx, typename Head, typename... Tail>
struct ParamPack<Idx, Head, Tail...> {
    typename Head::Params head{};
    ParamPack<Idx + 1, Tail...> tail{};

    template <int Target>
    __host__ __device__ auto& get() {
        if constexpr (Target == Idx) return head;
        else return tail.template get<Target>();
    }

    template <int Target>
    __host__ __device__ const auto& get() const {
        if constexpr (Target == Idx) return head;
        else return tail.template get<Target>();
    }

    // By constraint type (or name, a struct derived from it): a compile error if no entry or more
    // than one entry of the list matches, so reordering the list cannot silently pick another one
    template <typename T>
    __host__ __device__ auto& get() { return get<Idx + checked_index<T, Head, Tail...>()>(); }

    template <typename T>
    __host__ __device__ const auto& get() const { return get<Idx + checked_index<T, Head, Tail...>()>(); }
};

template <int CopyOff, int PairOff, int DataOff, int Idx, typename... Cs>
struct CompositeDispatch;

template <int CopyOff, int PairOff, int DataOff, int Idx>
struct CompositeDispatch<CopyOff, PairOff, DataOff, Idx> {
    __device__ static constexpr bool in_copy(int, int) { return false; }
    __device__ static bool in_copy(int, int, const float*) { return false; }

    template <typename SV, typename P>
    __device__ static void linearize(int, const float*, const float*, const SV*, const P&, float*) {}

    template <typename SV, typename P>
    __device__ static float project_elem(int, int, float w, const SV*, const P&) { return w; }

    template <typename SV, typename P>
    __device__ static float project_elem(int, int, int, float w, const SV*, const P&) { return w; }

    template <typename SV, typename P>
    __device__ static void project_stage(int, float*, const float*, const SV*, const P&) {}

    template <typename SV, typename P>
    __device__ static void project_stage_warp(int, float*, const float*, const SV*, const P&, int, int, unsigned) {}

    __host__ __device__ static void pair_members(int, int* a, int* b) { *a = 0; *b = 0; }
    __host__ __device__ static int  pair_of(int, int* partner, float* sign) { *partner = -1; *sign = 0.0f; return -1; }

    template <typename P>
    __device__ static void project_pairs(float*, const float*, const P&) {}

    __host__ __device__ static constexpr int copy_owner(int) { return 0; }
    __host__ __device__ static constexpr int pair_owner(int) { return 0; }

    template <typename SV, typename P>
    __device__ static void linearize(int, const float*, const float*, const SV*, const P&, float*, unsigned) {}

    template <LinearizeMode Mode, typename SV, typename P>
    __device__ static void linearize_mode(int, const float*, const float*, const SV*, const P&, float*) {}

    template <LinearizeMode Mode, typename SV, typename P>
    __device__ static void linearize_mode(int, const float*, const float*, const SV*, const P&, float*, unsigned) {}

    template <LinearizeMode Mode, typename SV, typename P>
    __device__ static void linearize_mode_warp(int, const float*, const float*, const SV*, const P&, float*, float*, int) {}

    template <LinearizeMode Mode, typename SV, typename P>
    __device__ static void linearize_mode_warp(int, const float*, const float*, const SV*, const P&, float*, unsigned, float*, int) {}
};

template <int CopyOff, int PairOff, int DataOff, int Idx, typename Head, typename... Tail>
struct CompositeDispatch<CopyOff, PairOff, DataOff, Idx, Head, Tail...> {
    using Next = CompositeDispatch<
        CopyOff + Head::COPIES,
        PairOff + Head::PAIRS,
        DataOff + Head::DATA_SIZE,
        Idx + 1,
        Tail...
    >;

    __device__ static constexpr bool in_copy(int j, int i) {
        if (j >= CopyOff && j < CopyOff + Head::COPIES) {
            return Head::MASKED ? Head::in_copy(j - CopyOff, i) : true;
        }
        return Next::in_copy(j, i);
    }

    __device__ static bool in_copy(int j, int i, const float* data) {
        if (j >= CopyOff && j < CopyOff + Head::COPIES) {
            return Head::MASKED ? in_copy_at<Head>(j - CopyOff, i, data + DataOff) : true;
        }
        return Next::in_copy(j, i, data);
    }

    template <typename SV, typename P>
    __device__ static void linearize(int k, const float* w, const float* wp, const SV* sv, const P& p, float* data) {
        if constexpr (Head::DATA_SIZE > 0) {
            Head::linearize(k, w, wp, sv, p.template get<Idx>(), data + DataOff);
        }
        Next::linearize(k, w, wp, sv, p, data);
    }

    template <typename SV, typename P>
    __device__ static float project_elem(int j, int i, float w, const SV* sv, const P& p) {
        if (j >= CopyOff && j < CopyOff + Head::COPIES) {
            return Head::project_elem(j - CopyOff, i, w, sv, p.template get<Idx>());
        }
        return Next::project_elem(j, i, w, sv, p);
    }

    template <typename SV, typename P>
    __device__ static float project_elem(int j, int i, int node, float w, const SV* sv, const P& p) {
        if (j >= CopyOff && j < CopyOff + Head::COPIES) {
            return project_elem_at<Head>(j - CopyOff, i, node, w, sv, p.template get<Idx>());
        }
        return Next::project_elem(j, i, node, w, sv, p);
    }

    template <typename SV, typename P>
    __device__ static void project_stage(int j, float* w, const float* data, const SV* sv, const P& p) {
        if (j >= CopyOff && j < CopyOff + Head::COPIES) {
            Head::project_stage(j - CopyOff, w, data + DataOff, sv, p.template get<Idx>());
            return;
        }
        Next::project_stage(j, w, data, sv, p);
    }

    template <typename SV, typename P>
    __device__ static void project_stage_warp(
        int j, float* w, const float* data, const SV* sv, const P& p,
        int sub_lane, int G, unsigned group_mask
    ) {
        if (j >= CopyOff && j < CopyOff + Head::COPIES) {
            if constexpr (has_warp_project_of<Head>::value) {
                Head::project_stage_warp(j - CopyOff, w, data + DataOff, sv, p.template get<Idx>(), sub_lane, G, group_mask);
            } else {
                if (sub_lane == 0) Head::project_stage(j - CopyOff, w, data + DataOff, sv, p.template get<Idx>());
            }
            return;
        }
        Next::project_stage_warp(j, w, data, sv, p, sub_lane, G, group_mask);
    }

    __host__ __device__ static void pair_members(int pair_idx, int* a, int* b) {
        if constexpr (Head::PAIRS > 0) {
            if (pair_idx >= PairOff && pair_idx < PairOff + Head::PAIRS) {
                Head::pair_members(pair_idx - PairOff, a, b);
                return;
            }
        }
        Next::pair_members(pair_idx, a, b);
    }

    __host__ __device__ static int pair_of(int i, int* partner, float* sign) {
        if constexpr (Head::PAIRS > 0) {
            int p_local = Head::pair_of(i, partner, sign);
            if (p_local >= 0) return PairOff + p_local;
        }
        return Next::pair_of(i, partner, sign);
    }

    template <typename P>
    __device__ static void project_pairs(float* s, const float* data, const P& p) {
        if constexpr (Head::PAIRS > 0) {
            Head::project_pairs(s + PairOff, data + DataOff, p.template get<Idx>());
        }
        Next::project_pairs(s, data, p);
    }

    // Index (position in the composite list) of the constraint that owns copy j / pair p
    __host__ __device__ static constexpr int copy_owner(int j) {
        return (j >= CopyOff && j < CopyOff + Head::COPIES) ? Idx : Next::copy_owner(j);
    }
    __host__ __device__ static constexpr int pair_owner(int p) {
        return (p >= PairOff && p < PairOff + Head::PAIRS) ? Idx : Next::pair_owner(p);
    }

    // linearize of the constraints whose bit is set in mask (per-node on/off mask)
    template <typename SV, typename P>
    __device__ static void linearize(int k, const float* w, const float* wp, const SV* sv, const P& p, float* data, unsigned mask) {
        if constexpr (Head::DATA_SIZE > 0) {
            if ((mask >> Idx) & 1u) Head::linearize(k, w, wp, sv, p.template get<Idx>(), data + DataOff);
        }
        Next::linearize(k, w, wp, sv, p, data, mask);
    }

    // Mode-filtered linearize: All, StaticOnly (!TRAJ_DEPENDENT), or DynamicOnly (TRAJ_DEPENDENT)
    template <LinearizeMode Mode, typename SV, typename P>
    __device__ static void linearize_mode(int k, const float* w, const float* wp, const SV* sv, const P& p, float* data) {
        if constexpr (Head::DATA_SIZE > 0) {
            constexpr bool is_dyn = traj_dependent_of<Head>::value;
            if constexpr (Mode == LinearizeMode::All ||
                          (Mode == LinearizeMode::StaticOnly && !is_dyn) ||
                          (Mode == LinearizeMode::DynamicOnly && is_dyn)) {
                Head::linearize(k, w, wp, sv, p.template get<Idx>(), data + DataOff);
            }
        }
        Next::template linearize_mode<Mode>(k, w, wp, sv, p, data);
    }

    template <LinearizeMode Mode, typename SV, typename P>
    __device__ static void linearize_mode(int k, const float* w, const float* wp, const SV* sv, const P& p, float* data, unsigned mask) {
        if constexpr (Head::DATA_SIZE > 0) {
            constexpr bool is_dyn = traj_dependent_of<Head>::value;
            if constexpr (Mode == LinearizeMode::All ||
                          (Mode == LinearizeMode::StaticOnly && !is_dyn) ||
                          (Mode == LinearizeMode::DynamicOnly && is_dyn)) {
                if ((mask >> Idx) & 1u) Head::linearize(k, w, wp, sv, p.template get<Idx>(), data + DataOff);
            }
        }
        Next::template linearize_mode<Mode>(k, w, wp, sv, p, data, mask);
    }

    template <LinearizeMode Mode, typename SV, typename P>
    __device__ static void linearize_mode_warp(int k, const float* w, const float* wp, const SV* sv, const P& p, float* data, float* scratch, int lane) {
        if constexpr (Head::DATA_SIZE > 0) {
            constexpr bool is_dyn = traj_dependent_of<Head>::value;
            if constexpr (Mode == LinearizeMode::All ||
                          (Mode == LinearizeMode::StaticOnly && !is_dyn) ||
                          (Mode == LinearizeMode::DynamicOnly && is_dyn)) {
                if constexpr (has_warp_linearize_of<Head>::value) {
                    Head::linearize_warp(k, w, wp, sv, p.template get<Idx>(), data + DataOff, scratch, lane);
                } else {
                    if (lane == 0) Head::linearize(k, w, wp, sv, p.template get<Idx>(), data + DataOff);
                    __syncwarp();
                }
            }
        }
        Next::template linearize_mode_warp<Mode>(k, w, wp, sv, p, data, scratch, lane);
    }

    template <LinearizeMode Mode, typename SV, typename P>
    __device__ static void linearize_mode_warp(int k, const float* w, const float* wp, const SV* sv, const P& p, float* data, unsigned mask, float* scratch, int lane) {
        if constexpr (Head::DATA_SIZE > 0) {
            constexpr bool is_dyn = traj_dependent_of<Head>::value;
            if constexpr (Mode == LinearizeMode::All ||
                          (Mode == LinearizeMode::StaticOnly && !is_dyn) ||
                          (Mode == LinearizeMode::DynamicOnly && is_dyn)) {
                if ((mask >> Idx) & 1u) {
                    if constexpr (has_warp_linearize_of<Head>::value) {
                        Head::linearize_warp(k, w, wp, sv, p.template get<Idx>(), data + DataOff, scratch, lane);
                    } else {
                        if (lane == 0) Head::linearize(k, w, wp, sv, p.template get<Idx>(), data + DataOff);
                        __syncwarp();
                    }
                }
            }
        }
        Next::template linearize_mode_warp<Mode>(k, w, wp, sv, p, data, mask, scratch, lane);
    }
};

} // namespace detail

template <typename Model, typename... Cs>
struct CompositeConstraint;

namespace detail {
template <typename...> struct type_list {};

// Rebind every member onto LM, giving each its slice of the appended slack/dual block in list order
template <typename LM, int OFF, int W, typename Done, typename... Rest> struct composite_rebind;
template <typename LM, int OFF, int W, typename... Done>
struct composite_rebind<LM, OFF, W, type_list<Done...>> { using type = CompositeConstraint<LM, Done...>; };
template <typename LM, int OFF, int W, typename... Done, typename H, typename... T>
struct composite_rebind<LM, OFF, W, type_list<Done...>, H, T...>
    : composite_rebind<LM, OFF + aux_of<H>::value, W, type_list<Done..., typename rebind_of<H, LM, OFF, W>::type>, T...> {};

template <bool MERGE, int I>
constexpr unsigned merged_box_bits() { return 0u; }
template <bool MERGE, int I, typename H, typename... T>
constexpr unsigned merged_box_bits() {
    return ((MERGE && is_box_of<H>::value) ? (1u << I) : 0u) | merged_box_bits<MERGE, I + 1, T...>();
}

template <typename... Cs> struct composite_aux_bounds;
template <> struct composite_aux_bounds<> { __host__ static void get(int, float*, float*) {} };
template <typename H, typename... T>
struct composite_aux_bounds<H, T...> {
    __host__ static void get(int k, float* lo, float* hi) {
        if (k < aux_of<H>::value) aux_bounds_of<H>(k, lo, hi);
        else composite_aux_bounds<T...>::get(k - aux_of<H>::value, lo, hi);
    }
};

template <typename... Cs> struct leading_noop_copies;
template <> struct leading_noop_copies<> { static constexpr int value = 0; };
template <typename H, typename... T>
struct leading_noop_copies<H, T...> {
    static constexpr int value = has_stage_project_of<H>::value
        ? 0
        : (H::COPIES + leading_noop_copies<T...>::value);
};

template <typename... Cs> struct max_warp_lin_smem;
template <> struct max_warp_lin_smem<> { static constexpr int value = 0; };
template <typename H, typename... T>
struct max_warp_lin_smem<H, T...> {
    static constexpr int head_v = warp_lin_smem_floats_of<H>::value;
    static constexpr int tail_v = max_warp_lin_smem<T...>::value;
    static constexpr int value  = (head_v > tail_v) ? head_v : tail_v;
};
} // namespace detail

template <typename Model, typename... Cs>
struct CompositeConstraint {
    using Traits = ModelTraits<Model>;
    using Params = detail::ParamPack<0, Cs...>;
    using Impl   = detail::CompositeDispatch<0, 0, 0, 0, Cs...>;
    static constexpr bool IS_COMPOSITE = true;
    // A listed box is merged into a member that enforces the box itself (OBCA, swarm), if any: the
    // solver runs the list without it (detail::device_form), its bounds go to that member's box, and
    // it cannot be switched off per node (MERGED_BOX_BITS, 0 when nothing is merged)
    static constexpr bool MERGES_BOX = (false || ... || detail::builtin_box_of<Cs>::value);
    static constexpr unsigned MERGED_BOX_BITS = detail::merged_box_bits<MERGES_BOX, 0, Cs...>();

    // Slacks/duals the members need placed (see common.cuh); they are appended in list order
    static constexpr int AUX = (0 + ... + detail::aux_of<Cs>::value);
    template <typename LM, int OFF, int W>
    using Rebind = typename detail::composite_rebind<LM, OFF, W, detail::type_list<>, Cs...>::type;
    __host__ static void aux_bounds(int k, float* lo, float* hi) { detail::composite_aux_bounds<Cs...>::get(k, lo, hi); }

    // Box bounds of the listed boxes (intersected) into lo / hi (W values); false if the list has none
    __host__ static bool box_bounds(const Params& p, float* lo, float* hi, int W) {
        return box_bounds_of(p, lo, hi, W, std::make_index_sequence<sizeof...(Cs)>{});
    }
    template <size_t... I>
    __host__ static bool box_bounds_of(const Params& p, float* lo, float* hi, int W, std::index_sequence<I...>) {
        bool any = false;
        ((any = detail::merge_box_of<Cs>(p.template get<(int)I>(), lo, hi, W) || any), ...);
        return any;
    }

    static constexpr int  COPIES               = (0 + ... + Cs::COPIES);
    static constexpr int  PAIRS                = (0 + ... + Cs::PAIRS);
    static constexpr int  DATA_SIZE            = (0 + ... + Cs::DATA_SIZE);
    static constexpr bool MASKED               = (false || ... || Cs::MASKED);
    static constexpr bool TRAJ_DEPENDENT       = (false || ... || detail::traj_dependent_of<Cs>::value);
    static constexpr bool HAS_STATIC_DATA      = (false || ... || (Cs::DATA_SIZE > 0 && !detail::traj_dependent_of<Cs>::value));
    static constexpr bool HAS_WARP_PROJECT     = (false || ... || detail::has_warp_project_of<Cs>::value);
    static constexpr int  STAGE_COPY_START     = detail::leading_noop_copies<Cs...>::value;
    static constexpr bool NEEDS_PREV_TRAJ      = (false || ... || detail::needs_prev_traj_of<Cs>::value);
    static constexpr bool HAS_WARP_LINEARIZE   = (false || ... || detail::has_warp_linearize_of<Cs>::value);
    static constexpr bool USE_WARP_LINEARIZE   = (false || ... || detail::use_warp_linearize_of<Cs>::value);
    static constexpr int  WARP_LIN_SMEM_FLOATS = detail::max_warp_lin_smem<Cs...>::value;
    // Number of constraints in the list: bit i of a per-node on/off mask (Solver::set_stage_constraint_mask)
    // switches constraint i, the one returned by Params::get<i>(), on or off at that node
    static constexpr int  NUM_CONSTRAINTS = (int)sizeof...(Cs);
    static_assert(NUM_CONSTRAINTS <= 32, "CompositeConstraint: at most 32 constraints (per-node on/off mask is 32 bits)");

    // Position of constraint T (its type, or name) in the list, and its
    // per-node mask bit: e.g. mask[k] &= ~Cons::bit<SpeedCap>() switches that one off at node k
    template <typename T> static constexpr int index_of() { return detail::checked_index<T, Cs...>(); }
    template <typename T> static constexpr unsigned bit() { return 1u << detail::checked_index<T, Cs...>(); }

    __host__ __device__ static constexpr int copy_owner(int j) { return Impl::copy_owner(j); }
    __host__ __device__ static constexpr int pair_owner(int p) { return Impl::pair_owner(p); }

    __device__ static constexpr bool in_copy(int j, int i) {
        return Impl::in_copy(j, i);
    }

    __device__ static bool in_copy(int j, int i, const float* data) {
        return Impl::in_copy(j, i, data);
    }

    __device__ static void linearize(
        int k, const float* w, const float* wp,
        const SolverVectors<Traits::NX_BAR, Traits::NU>* sv,
        const Params& p, float* data
    ) {
        Impl::linearize(k, w, wp, sv, p, data);
    }

    __device__ static void linearize(
        int k, const float* w, const float* wp,
        const SolverVectors<Traits::NX_BAR, Traits::NU>* sv,
        const Params& p, float* data, unsigned mask
    ) {
        Impl::linearize(k, w, wp, sv, p, data, mask);
    }

    template <detail::LinearizeMode Mode>
    __device__ static void linearize_mode(
        int k, const float* w, const float* wp,
        const SolverVectors<Traits::NX_BAR, Traits::NU>* sv,
        const Params& p, float* data
    ) {
        Impl::template linearize_mode<Mode>(k, w, wp, sv, p, data);
    }

    template <detail::LinearizeMode Mode>
    __device__ static void linearize_mode(
        int k, const float* w, const float* wp,
        const SolverVectors<Traits::NX_BAR, Traits::NU>* sv,
        const Params& p, float* data, unsigned mask
    ) {
        Impl::template linearize_mode<Mode>(k, w, wp, sv, p, data, mask);
    }

    template <detail::LinearizeMode Mode>
    __device__ static void linearize_mode_warp(
        int k, const float* w, const float* wp,
        const SolverVectors<Traits::NX_BAR, Traits::NU>* sv,
        const Params& p, float* data, float* scratch, int lane
    ) {
        Impl::template linearize_mode_warp<Mode>(k, w, wp, sv, p, data, scratch, lane);
    }

    template <detail::LinearizeMode Mode>
    __device__ static void linearize_mode_warp(
        int k, const float* w, const float* wp,
        const SolverVectors<Traits::NX_BAR, Traits::NU>* sv,
        const Params& p, float* data, unsigned mask, float* scratch, int lane
    ) {
        Impl::template linearize_mode_warp<Mode>(k, w, wp, sv, p, data, mask, scratch, lane);
    }

    __device__ static float project_elem(
        int j, int i, float w,
        const SolverVectors<Traits::NX_BAR, Traits::NU>* sv,
        const Params& p
    ) {
        return Impl::project_elem(j, i, w, sv, p);
    }

    __device__ static float project_elem(
        int j, int i, int node, float w,
        const SolverVectors<Traits::NX_BAR, Traits::NU>* sv,
        const Params& p
    ) {
        return Impl::project_elem(j, i, node, w, sv, p);
    }

    __device__ static void project_stage(
        int j, float* w, const float* data,
        const SolverVectors<Traits::NX_BAR, Traits::NU>* sv,
        const Params& p
    ) {
        Impl::project_stage(j, w, data, sv, p);
    }

    __device__ static void project_stage_warp(
        int j, float* w, const float* data,
        const SolverVectors<Traits::NX_BAR, Traits::NU>* sv,
        const Params& p, int sub_lane, int G, unsigned group_mask
    ) {
        Impl::project_stage_warp(j, w, data, sv, p, sub_lane, G, group_mask);
    }

    __host__ __device__ static void pair_members(int pair_idx, int* a, int* b) {
        Impl::pair_members(pair_idx, a, b);
    }

    __host__ __device__ static int pair_of(int i, int* partner, float* sign) {
        return Impl::pair_of(i, partner, sign);
    }

    __device__ static void project_pairs(float* s, const float* data, const Params& p) {
        Impl::project_pairs(s, data, p);
    }
};

namespace detail {
// Members the kernels run: every member in its device form, less the boxes a member with a built-in box merges
template <bool MERGE, typename Done, typename... Rest> struct kept_members { using type = Done; };
template <bool MERGE, typename... D, typename H, typename... T>
struct kept_members<MERGE, type_list<D...>, H, T...>
    : kept_members<MERGE, std::conditional_t<MERGE && is_box_of<H>::value, type_list<D...>, type_list<D..., device_t<H>>>, T...> {};

template <typename Model, typename L> struct composite_of_list;
template <typename Model, typename One> struct composite_of_list<Model, type_list<One>> { using type = One; }; // e.g. OBCA alone
template <typename Model, typename... K> struct composite_of_list<Model, type_list<K...>> { using type = CompositeConstraint<Model, K...>; };

template <typename Model, typename... Cs>
struct device_form<CompositeConstraint<Model, Cs...>, false, true> {
    using User = CompositeConstraint<Model, Cs...>;
    using type = typename composite_of_list<Model, typename kept_members<User::MERGES_BOX, type_list<>, Cs...>::type>::type;

    static constexpr bool kept(int i) {
        constexpr bool k[] = {!(User::MERGES_BOX && is_box_of<Cs>::value)...};
        return k[i];
    }
    static constexpr int slot(int i) { int j = 0; for (int a = 0; a < i; ++a) j += kept(a) ? 1 : 0; return j; }

    static typename type::Params params(const typename User::Params& p) {
        typename type::Params out{};
        fill(out, p, std::make_index_sequence<sizeof...(Cs)>{});
        return out;
    }
    // Per-node mask of the user's list -> the kept members' bits
    static constexpr unsigned mask(unsigned m) {
        unsigned out = 0u;
        for (int i = 0; i < (int)sizeof...(Cs); ++i)
            if (kept(i)) out |= ((m >> i) & 1u) << slot(i);
        return out;
    }

private:
    template <size_t... I>
    static void fill(typename type::Params& out, const typename User::Params& p, std::index_sequence<I...>) { (put<I>(out, p), ...); }
    template <size_t I>
    static void put(typename type::Params& out, const typename User::Params& p) {
        using C = std::tuple_element_t<I, std::tuple<Cs...>>;
        if constexpr (kept((int)I)) {
            if constexpr (composite_of<type>::value) out.template get<slot((int)I)>() = device_form<C>::params(p.template get<(int)I>());
            else out = device_form<C>::params(p.template get<(int)I>());
        }
    }
};
} // namespace detail

} // namespace cuda_mpc
