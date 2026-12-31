// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/Robora-Lab/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
// B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
// arXiv:2608.03051, 2026.
//
// NonlinearInequalitySet: general inequalities g(z) <= 0, linearized once per SQP iteration and
// projected exactly as half-spaces.

#pragma once

#include <type_traits>
#include <utility>

#include "../common.cuh"
#include "../linalg.cuh"

namespace cuda_mpc {

// ============================================
//      GENERAL NONLINEAR INEQUALITIES
// ============================================
// NonlinearInequalitySet<Model, G> : g(w; p) <= 0   (G::ROWS rows, w = (x_k, u_{k-1}) in physical units)
//
//    Sequentially linearized: once per SQP iteration (the per-stage linearize step) g and its Jacobian J
//    are evaluated at the current trajectory w_bar of the node, and the constraint is replaced by the
//    ROWS half-spaces
//        J_r (w - w_bar) + g_r(w_bar) <= 0      <=>      J_r w <= J_r w_bar - g_r(w_bar)
//    Each half-space has its own consensus copy and is projected in exact closed form under the ADMM
//    metric R = diag(RhoVec), exactly as LinearInequalitySet. At an SQP fixed point w = w_bar, so the
//    solution satisfies g(w) <= 0 itself (a local solution, as with any SQP).
//
// NonlinearEqualitySet<Model, G> : g(w; p) = 0   (same G struct: ROWS, Params, eval, optional jacobian)
//
//    Linearized the same way, into the affine subspace  J (w - w_bar) + g(w_bar) = 0  of all ROWS rows
//    together. One consensus copy, projected exactly under the metric R = diag(RhoVec), as
//    AffineEqualitySet: in scaled coordinates (rows a_r = J_r E^-1, right-hand sides b)
//        w+ = w - R^-1 A^T (A R^-1 A^T)^-1 (A w - b),
//    with (A R^-1 A^T)^-1 cached per node at each linearization. For affine g this is AffineEqualitySet.
//    The rows must be linearly independent (as for AffineEqualitySet).
//
//    Which g suits linearization (the QP Hessian has no constraint curvature):
//      - concave g, i.e. keep-out sets such as the outside of a disk or ellipse: the half-space lies
//        inside the true feasible set, so every SQP iterate is feasible and the cost decreases
//        monotonically (the convex-concave procedure); robust.
//      - affine g: exact (same as LinearInequalitySet).
//      - convex g with curvature (speed or thrust caps, keep-in disks): the half-space is an outer
//        approximation and full-step SQP can cycle when the cost has little curvature in those
//        directions. Use the exact convex primitives instead (L2BallSet, SecondOrderConeSet,
//        AffineSecondOrderConeSet), and this set only for the nonconvex part.
//
//    G is a user struct:
//        struct KeepOut {
//            static constexpr int ROWS = 1;
//            struct Params { float cx = 0, cy = 0, r = 1; };          // trivially copyable; per node via
//                                                                      // set_stage_constraint_params
//            __host__ __device__ static void eval(const float* w, const Params& p, float* g) {
//                const float dx = w[0] - p.cx, dy = w[1] - p.cy;
//                g[0] = p.r * p.r - dx * dx - dy * dy;                  // outside the disk
//            }
//            // Optional analytic Jacobian, row-major ROWS x NX_BAR (pre-zeroed); without it central
//            // finite differences of eval are used.
//            __host__ __device__ static void jacobian(const float* w, const Params& p, float* J) {
//                J[0] = -2.0f * (w[0] - p.cx);  J[1] = -2.0f * (w[1] - p.cy);
//            }
//        };
//    Rows with g far below zero still produce their (inactive) half-space, which the projection leaves
//    untouched; a zero Jacobian row leaves the copy unprojected.

namespace detail {
template <typename G, typename P, typename = void>
struct has_nl_jacobian : std::false_type {};

template <typename G, typename P>
struct has_nl_jacobian<G, P, std::void_t<decltype(
    G::jacobian(static_cast<const float*>(nullptr), std::declval<const P&>(), static_cast<float*>(nullptr))
)>> : std::true_type {};
} // namespace detail

// W: number of leading stage entries g may depend on, and the row stride of G::jacobian's J (default
// NX_BAR). The solver sets it to the user's NX_BAR when it appends slack/dual inputs, which g never sees.
template <typename Model, typename G, int W = ModelTraits<Model>::NX_BAR>
struct NonlinearInequalitySet {
    using Traits = ModelTraits<Model>;
    static constexpr int NX_BAR = Traits::NX_BAR;
    static constexpr int ROWS   = G::ROWS;
    static_assert(ROWS >= 1, "NonlinearInequalitySet: G::ROWS must be >= 1");
    static_assert(W >= 1 && W <= NX_BAR, "NonlinearInequalitySet width W out of range");
    template <typename LM, int, int W2> using Rebind = NonlinearInequalitySet<LM, G, W2>;

    using Params = typename G::Params;

    // Per row: active-column bitmask (MASK_WORDS), rhs b, metric norm denom, and packed nonzero (a_s, a_s / rho)
    static constexpr int MASK_WORDS = (W + 31) / 32;
    static constexpr int OFF_B      = MASK_WORDS;
    static constexpr int OFF_DENOM  = OFF_B + 1;
    static constexpr int OFF_AS     = OFF_DENOM + 1;
    static constexpr int OFF_AR     = OFF_AS + W;
    static constexpr int ROW_DATA   = OFF_AR + W;

    static constexpr int  COPIES               = ROWS;
    static constexpr int  PAIRS                = 0;
    static constexpr int  DATA_SIZE            = ROWS * ROW_DATA;
    static constexpr bool MASKED               = true;
    static constexpr bool NEEDS_PREV_TRAJ      = false;
    static constexpr bool ANALYTIC_JACOBIAN    = detail::has_nl_jacobian<G, Params>::value;
    static constexpr bool HAS_WARP_LINEARIZE   = true;
    // Launch warp-per-stage linearization when J >= 2 KB or finite-difference Jacobian is wide enough
    static constexpr bool USE_WARP_LINEARIZE   = (ROWS * W >= 512) || (!ANALYTIC_JACOBIAN && W >= 16);
    static constexpr int  WARP_LIN_SMEM_FLOATS = W + ROWS + ROWS * W;

    __device__ static constexpr bool in_copy(int /*j*/, int /*i*/) { return true; }

    __device__ static bool in_copy(int j, int i, const float* data) {
        if (j < 0 || j >= ROWS || i < 0 || i >= W) return false;
        const unsigned word = detail::load_u32(data + j * ROW_DATA + (i >> 5));
        return ((word >> (i & 31)) & 1u) != 0u;
    }

    // Largest violation at w (physical)
    __device__ static float violation(const float* w, const Params& p) {
        float g[ROWS];
        G::eval(w, p, g);
        float v = 0.0f;
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) v = fmaxf(v, g[r]);
        return v;
    }

    // Jacobian of g at w (physical), row-major ROWS x W
    __device__ static void eval_jacobian(float* w, const Params& p, float* J) {
        if constexpr (ANALYTIC_JACOBIAN) {
            for (int idx = 0; idx < ROWS * W; ++idx) J[idx] = 0.0f;
            G::jacobian(w, p, J);
        } else {
            float gp[ROWS], gm[ROWS];
            for (int c = 0; c < W; ++c) {
                const float wc = w[c];
                const float h  = 4e-3f * fmaxf(1.0f, fabsf(wc)); // ~ cbrt(float eps): balances roundoff and O(h^2) error
                w[c] = wc + h;  G::eval(w, p, gp);
                w[c] = wc - h;  G::eval(w, p, gm);
                w[c] = wc;
                const float inv2h = 0.5f / h;
                for (int r = 0; r < ROWS; ++r) J[r * W + c] = (gp[r] - gm[r]) * inv2h;
            }
        }
    }

    // Once per SQP iteration: linearize g at this node's current (scaled, bound-clamped) stage vector
    __device__ static void linearize(
        int, const float* w_bar, const float*,
        const SolverVectors<NX_BAR, Traits::NU>* sv,
        const Params& p, float* data
    ) {
        float wph[W];
        for (int c = 0; c < W; ++c) wph[c] = w_bar[c] * sv->EInvVec[c];
        float g[ROWS];
        float J[ROWS * W];
        G::eval(wph, p, g);
        eval_jacobian(wph, p, J);
        for (int r = 0; r < ROWS; ++r) {
            float* row = data + r * ROW_DATA;
            unsigned mask[MASK_WORDS];
            #pragma unroll
            for (int mw = 0; mw < MASK_WORDS; ++mw) mask[mw] = 0u;

            float b = -g[r], denom = 0.0f;
            int nnz = 0;
            for (int c = 0; c < W; ++c) {
                const float jc = J[r * W + c];
                b += jc * wph[c];
                const float a_s = jc * sv->EInvVec[c];
                const float rho_c = fmaxf(sv->RhoVec[c], 1e-12f);
                denom += (a_s * a_s) / rho_c;
                if (a_s != 0.0f) {
                    row[OFF_AS + nnz] = a_s;
                    row[OFF_AR + nnz] = a_s / rho_c;
                    mask[c >> 5] |= (1u << (c & 31));
                    ++nnz;
                }
            }
            if (!(denom > 1e-12f) || nnz == 0) {
                #pragma unroll
                for (int mw = 0; mw < MASK_WORDS; ++mw) mask[mw] = 0u;
            }
            #pragma unroll
            for (int mw = 0; mw < MASK_WORDS; ++mw) detail::store_u32(row + mw, mask[mw]);
            row[OFF_B]     = b;
            row[OFF_DENOM] = denom;
        }
    }

    // Warp-cooperative linearization in shared memory (bit-identical to linearize(), zero J stack spill)
    __device__ static void linearize_warp(
        int, const float* w_bar, const float*,
        const SolverVectors<NX_BAR, Traits::NU>* sv,
        const Params& p, float* data, float* scratch, int lane
    ) {
        float* const wph = scratch;
        float* const g   = wph + W;
        float* const J   = g   + ROWS;
        for (int c = lane; c < W; c += 32) wph[c] = w_bar[c] * sv->EInvVec[c];
        if constexpr (ANALYTIC_JACOBIAN) {
            for (int idx = lane; idx < ROWS * W; idx += 32) J[idx] = 0.0f;
            __syncwarp();
            if (lane == 0) {
                G::eval(wph, p, g);
                G::jacobian(wph, p, J);
            }
        } else {
            __syncwarp();
            if (lane == 0) G::eval(wph, p, g);
            float wl[W], gp[ROWS], gm[ROWS];
            for (int i = 0; i < W; ++i) wl[i] = wph[i];
            for (int c = lane; c < W; c += 32) {
                const float wc = wl[c];
                const float h  = 4e-3f * fmaxf(1.0f, fabsf(wc));
                wl[c] = wc + h;  G::eval(wl, p, gp);
                wl[c] = wc - h;  G::eval(wl, p, gm);
                wl[c] = wc;
                const float inv2h = 0.5f / h;
                for (int r = 0; r < ROWS; ++r) J[r * W + c] = (gp[r] - gm[r]) * inv2h;
            }
        }
        __syncwarp();

        for (int r = lane; r < ROWS; r += 32) {
            float* row = data + r * ROW_DATA;
            unsigned mask[MASK_WORDS];
            #pragma unroll
            for (int mw = 0; mw < MASK_WORDS; ++mw) mask[mw] = 0u;

            float b = -g[r], denom = 0.0f;
            int nnz = 0;
            for (int c = 0; c < W; ++c) {
                const float jc = J[r * W + c];
                b += jc * wph[c];
                const float a_s = jc * sv->EInvVec[c];
                const float rho_c = fmaxf(sv->RhoVec[c], 1e-12f);
                denom += (a_s * a_s) / rho_c;
                if (a_s != 0.0f) {
                    row[OFF_AS + nnz] = a_s;
                    row[OFF_AR + nnz] = a_s / rho_c;
                    mask[c >> 5] |= (1u << (c & 31));
                    ++nnz;
                }
            }
            if (!(denom > 1e-12f) || nnz == 0) {
                #pragma unroll
                for (int mw = 0; mw < MASK_WORDS; ++mw) mask[mw] = 0u;
            }
            #pragma unroll
            for (int mw = 0; mw < MASK_WORDS; ++mw) detail::store_u32(row + mw, mask[mw]);
            row[OFF_B]     = b;
            row[OFF_DENOM] = denom;
        }
        __syncwarp();
    }

    __device__ static float project_elem(
        int, int, float w,
        const SolverVectors<NX_BAR, Traits::NU>*,
        const Params&
    ) { return w; }

    // Exact metric projection onto the linearized half-space of row j
    __device__ static void project_stage(
        int j, float* w, const float* data,
        const SolverVectors<NX_BAR, Traits::NU>*,
        const Params&
    ) {
        if (j < 0 || j >= ROWS) return;
        detail::project_packed_halfspace<MASK_WORDS, true>(data + j * ROW_DATA, OFF_B, OFF_AS, OFF_AR, w);
    }

    __host__ __device__ static void pair_members(int, int* a, int* b) { *a = 0; *b = 0; }
    __host__ __device__ static int  pair_of(int, int* partner, float* sign) { *partner = -1; *sign = 0.0f; return -1; }
    __device__ static void project_pairs(float*, const float*, const Params&) {}
};

// Equalities g(w) = 0: one copy, exact joint projection onto the linearized affine subspace
template <typename Model, typename G, int W = ModelTraits<Model>::NX_BAR>
struct NonlinearEqualitySet {
    using Traits = ModelTraits<Model>;
    static constexpr int NX_BAR = Traits::NX_BAR;
    static constexpr int ROWS   = G::ROWS;
    static_assert(ROWS >= 1, "NonlinearEqualitySet: G::ROWS must be >= 1");
    static_assert(W >= 1 && W <= NX_BAR, "NonlinearEqualitySet width W out of range");
    template <typename LM, int, int W2> using Rebind = NonlinearEqualitySet<LM, G, W2>;

    using Params = typename G::Params;

    // Cached once per SQP: active-column bitmask (MASK_WORDS), n_act, active column indices (W),
    // rhs b (ROWS), G^-1 = (A_s R^-1 A_s^T)^-1 (ROWS^2), and compact column-major scaled Jacobian
    // A_col (n_act x ROWS). Zero columns of J drop out of consensus.
    static constexpr int MASK_WORDS = (W + 31) / 32;
    static constexpr int OFF_NACT   = MASK_WORDS;
    static constexpr int OFF_COL    = OFF_NACT + 1;
    static constexpr int OFF_INVRHO = OFF_COL + W;
    static constexpr int OFF_B      = OFF_INVRHO + W;
    static constexpr int OFF_GINV   = OFF_B + ROWS;
    static constexpr int OFF_ACOL   = OFF_GINV + ROWS * ROWS;
    static constexpr int  COPIES               = 1;
    static constexpr int  PAIRS                = 0;
    static constexpr int  DATA_SIZE            = OFF_ACOL + W * ROWS;
    static constexpr bool MASKED               = true;
    static constexpr bool NEEDS_PREV_TRAJ      = false;
    static constexpr bool HAS_WARP_PROJECT     = true;
    static constexpr bool HAS_WARP_LINEARIZE   = true;
    static constexpr bool USE_WARP_LINEARIZE   = (ROWS * W >= 512) || (!NonlinearInequalitySet<Model, G, W>::ANALYTIC_JACOBIAN && W >= 16);
    static constexpr int  WARP_LIN_OVERLAY     = (ROWS * W > 3 * ROWS * ROWS + 2) ? (ROWS * W) : (3 * ROWS * ROWS + 2);
    static constexpr int  WARP_LIN_SMEM_FLOATS = W + ROWS + WARP_LIN_OVERLAY;

    __device__ static constexpr bool in_copy(int /*j*/, int /*i*/) { return true; }

    __device__ static bool in_copy(int /*j*/, int i, const float* data) {
        if (i < 0 || i >= W) return false;
        const unsigned word = detail::load_u32(data + (i >> 5));
        return ((word >> (i & 31)) & 1u) != 0u;
    }

    // Largest violation at w (physical)
    __device__ static float violation(const float* w, const Params& p) {
        float g[ROWS];
        G::eval(w, p, g);
        float v = 0.0f;
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) v = fmaxf(v, fabsf(g[r]));
        return v;
    }

    __device__ static void linearize(
        int, const float* w_bar, const float*,
        const SolverVectors<NX_BAR, Traits::NU>* sv,
        const Params& p, float* data
    ) {
        float wph[W];
        for (int c = 0; c < W; ++c) wph[c] = w_bar[c] * sv->EInvVec[c];
        float g[ROWS];
        float J[ROWS * W];
        G::eval(wph, p, g);
        NonlinearInequalitySet<Model, G, W>::eval_jacobian(wph, p, J);

        unsigned mask[MASK_WORDS];
        #pragma unroll
        for (int mw = 0; mw < MASK_WORDS; ++mw) mask[mw] = 0u;

        int n_act = 0;
        for (int c = 0; c < W; ++c) {
            bool nz = false;
            for (int r = 0; r < ROWS; ++r) {
                if (J[r * W + c] != 0.0f) { nz = true; break; }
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

        float* Acol   = data + OFF_ACOL;
        float* invrho = data + OFF_INVRHO;
        for (int r = 0; r < ROWS; ++r) data[OFF_B + r] = -g[r];
        for (int t = 0; t < n_act; ++t) {
            const int col = detail::load_i32(data + OFF_COL + t);
            const float ei = sv->EInvVec[col];
            const float wc = wph[col];
            invrho[t] = __fdiv_rn(1.0f, fmaxf(sv->RhoVec[col], 1e-12f));
            for (int r = 0; r < ROWS; ++r) {
                const float jc = J[r * W + col];
                data[OFF_B + r] += jc * wc;
                Acol[t * ROWS + r] = jc * ei;
            }
        }
        if (n_act == 0) return;

        float Gm[ROWS * ROWS];
        for (int r = 0; r < ROWS; ++r) {
            for (int q = r; q < ROWS; ++q) {
                float s = (r == q) ? 1e-8f : 0.0f;
                for (int t = 0; t < n_act; ++t) {
                    s += (Acol[t * ROWS + r] * Acol[t * ROWS + q]) * invrho[t];
                }
                Gm[r * ROWS + q] = s;
                Gm[q * ROWS + r] = s;
            }
        }
        spd_inverse<ROWS>(Gm, data + OFF_GINV);
    }

    // Warp-cooperative linearization in shared memory: zero J/Gm/L/Li stack spill, parallel
    // Gram assembly and warp_spd_inverse (bit-identical to linearize()).
    __device__ static void linearize_warp(
        int, const float* w_bar, const float*,
        const SolverVectors<NX_BAR, Traits::NU>* sv,
        const Params& p, float* data, float* scratch, int lane
    ) {
        float* const wph = scratch;
        float* const g   = wph + W;
        float* const ov  = g   + ROWS;
        float* const J   = ov;

        for (int c = lane; c < W; c += 32) wph[c] = w_bar[c] * sv->EInvVec[c];
        if constexpr (NonlinearInequalitySet<Model, G, W>::ANALYTIC_JACOBIAN) {
            for (int idx = lane; idx < ROWS * W; idx += 32) J[idx] = 0.0f;
            __syncwarp();
            if (lane == 0) {
                G::eval(wph, p, g);
                G::jacobian(wph, p, J);
            }
        } else {
            __syncwarp();
            if (lane == 0) G::eval(wph, p, g);
            float wl[W], gp[ROWS], gm[ROWS];
            for (int i = 0; i < W; ++i) wl[i] = wph[i];
            for (int c = lane; c < W; c += 32) {
                const float wc = wl[c];
                const float h  = 4e-3f * fmaxf(1.0f, fabsf(wc));
                wl[c] = wc + h;  G::eval(wl, p, gp);
                wl[c] = wc - h;  G::eval(wl, p, gm);
                wl[c] = wc;
                const float inv2h = 0.5f / h;
                for (int r = 0; r < ROWS; ++r) J[r * W + c] = (gp[r] - gm[r]) * inv2h;
            }
        }
        __syncwarp();

        float* const invrho = data + OFF_INVRHO;
        for (int c = lane; c < W; c += 32) {
            bool nz = false;
            for (int r = 0; r < ROWS; ++r) {
                if (J[r * W + c] != 0.0f) { nz = true; break; }
            }
            invrho[c] = nz ? 1.0f : 0.0f;
        }
        __syncwarp();

        if (lane == 0) {
            unsigned mask[MASK_WORDS];
            #pragma unroll
            for (int mw = 0; mw < MASK_WORDS; ++mw) mask[mw] = 0u;
            int n_act = 0;
            for (int c = 0; c < W; ++c) {
                if (invrho[c] != 0.0f) {
                    detail::store_i32(data + OFF_COL + n_act, c);
                    mask[c >> 5] |= (1u << (c & 31));
                    ++n_act;
                }
            }
            #pragma unroll
            for (int mw = 0; mw < MASK_WORDS; ++mw) detail::store_u32(data + mw, mask[mw]);
            detail::store_i32(data + OFF_NACT, n_act);
        }
        __syncwarp();

        const int n_act = detail::load_i32(data + OFF_NACT);
        float* const Acol = data + OFF_ACOL;
        for (int t = lane; t < n_act; t += 32) {
            const int col = detail::load_i32(data + OFF_COL + t);
            const float ei = sv->EInvVec[col];
            invrho[t] = __fdiv_rn(1.0f, fmaxf(sv->RhoVec[col], 1e-12f));
            for (int r = 0; r < ROWS; ++r) Acol[t * ROWS + r] = J[r * W + col] * ei;
        }
        for (int r = lane; r < ROWS; r += 32) {
            float br = -g[r];
            for (int t = 0; t < n_act; ++t) {
                const int col = detail::load_i32(data + OFF_COL + t);
                br += J[r * W + col] * wph[col];
            }
            data[OFF_B + r] = br;
        }
        __syncwarp();
        if (n_act == 0) return;

        // J is dead; overlay Gram matrix and Cholesky scratch in shared memory
        float* const Gm  = ov;
        float* const L   = Gm + ROWS * ROWS;
        float* const Li  = L  + ROWS * ROWS;
        float* const piv = Li + ROWS * ROWS;
        constexpr int N_UPPER = ROWS * (ROWS + 1) / 2;
        for (int p_idx = lane; p_idx < N_UPPER; p_idx += 32) {
            int r = 0, rem = p_idx;
            while (rem >= ROWS - r) { rem -= (ROWS - r); ++r; }
            const int q = r + rem;
            float s = (r == q) ? 1e-8f : 0.0f;
            for (int t = 0; t < n_act; ++t) {
                s += (Acol[t * ROWS + r] * Acol[t * ROWS + q]) * invrho[t];
            }
            Gm[r * ROWS + q] = s;
            Gm[q * ROWS + r] = s;
        }
        __syncwarp();
        warp_spd_inverse(Gm, L, Li, piv, data + OFF_GINV, ROWS, lane);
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
        detail::project_affine_subspace<ROWS>(
            w, detail::load_i32(data + OFF_NACT),
            data + OFF_COL, data + OFF_INVRHO, data + OFF_B, data + OFF_GINV, data + OFF_ACOL
        );
    }

    __device__ static void project_stage_warp(
        int /*j*/, float* w, const float* data,
        const SolverVectors<NX_BAR, Traits::NU>*,
        const Params&, int sub_lane, int group_size, unsigned group_mask
    ) {
        detail::project_affine_subspace_warp<ROWS>(
            w, detail::load_i32(data + OFF_NACT),
            data + OFF_COL, data + OFF_INVRHO, data + OFF_B, data + OFF_GINV, data + OFF_ACOL,
            sub_lane, group_size, group_mask
        );
    }

    __host__ __device__ static void pair_members(int, int* a, int* b) { *a = 0; *b = 0; }
    __host__ __device__ static int  pair_of(int, int* partner, float* sign) { *partner = -1; *sign = 0.0f; return -1; }
    __device__ static void project_pairs(float*, const float*, const Params&) {}
};

} // namespace cuda_mpc
