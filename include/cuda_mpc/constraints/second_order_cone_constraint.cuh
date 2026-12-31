// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/Robora-Lab/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
// B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
// arXiv:2608.03051, 2026.
//
// Second-order cones: SecondOrderConeSet on entries of the stage vector, and AffineSecondOrderConeSet
// ||A x + b||_2 <= c^T x + d on general rows, through slacks the solver places itself.

#pragma once

#include "../common.cuh"
#include "../linalg.cuh"

namespace cuda_mpc {

// ============================================
//      SECOND-ORDER CONES
// ============================================
// Second-Order (Lorentz / Friction / Glideslope / Tilt) Cone:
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

// General (Affine) Second-Order Cone: ||A x_phys + b||_2 <= c^T x_phys + d   (A: M x NX_BAR)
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

} // namespace cuda_mpc
