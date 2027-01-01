// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/Robora-Lab/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
// B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
// arXiv:2608.03051, 2026.
//
// Nonlinear stage/terminal cost policies for SQP-ADMM:
//   - NoNonlinearCost:           zero-overhead default (compiles away completely under if constexpr).
//   - NonlinearLeastSquaresCost: Gauss-Newton least-squares 0.5 * sum_r weight_r * r_r(w; p)^2
//                                (guaranteed symmetric PSD Hessian H_nl = J^T W J >= 0).
//   - ScalarNonlinearCost:       general smooth scalar cost L(w; p) with analytic or FD gradient,
//                                optional PSD Hessian, and optional Levenberg-Marquardt damping reg >= 0.
//   - CompositeCost:             sum of multiple nonlinear cost terms with per-node on/off bitmask.
//
// Every cost term operates on physical stage vectors w = (x_{node}, u_{node-1}) of width W <= NX_BAR
// (the user's physical NX + NU, never seeing hidden slack/OBCA dual entries). Once per SQP iteration,
// the linearization kernel folds E^-1 H_nl E^-1 into H_k right before the existing Cholesky inversion
// and writes q_nl = E^-1 (H_nl w_bar - g) into global_q_nl, which fused_admm_kernel loads once into
// s_Q before the ADMM loop — adding zero flops and zero shared memory to the inner ADMM iterations.

#pragma once

#include <cmath>
#include <type_traits>
#include <utility>

#include "common.cuh"

namespace cuda_mpc {

namespace detail {

template <typename R, typename P, typename = void>
struct has_cost_jacobian : std::false_type {};
template <typename R, typename P>
struct has_cost_jacobian<R, P, std::void_t<decltype(
    R::jacobian(static_cast<const float*>(nullptr), std::declval<const P&>(), static_cast<float*>(nullptr))
)>> : std::true_type {};

template <typename R, typename P, typename = void>
struct has_cost_weight : std::false_type {};
template <typename R, typename P>
struct has_cost_weight<R, P, std::void_t<decltype(
    R::weight(0, std::declval<const P&>())
)>> : std::true_type {};

template <typename F, typename P, typename = void>
struct has_cost_gradient : std::false_type {};
template <typename F, typename P>
struct has_cost_gradient<F, P, std::void_t<decltype(
    F::gradient(static_cast<const float*>(nullptr), std::declval<const P&>(), static_cast<float*>(nullptr))
)>> : std::true_type {};

template <typename F, typename P, typename = void>
struct has_cost_hessian : std::false_type {};
template <typename F, typename P>
struct has_cost_hessian<F, P, std::void_t<decltype(
    F::hessian(static_cast<const float*>(nullptr), std::declval<const P&>(), static_cast<float*>(nullptr))
)>> : std::true_type {};

template <typename F, typename P, typename = void>
struct has_cost_reg : std::false_type {};
template <typename F, typename P>
struct has_cost_reg<F, P, std::void_t<decltype(
    F::reg(std::declval<const P&>())
)>> : std::true_type {};

template <typename R, typename P>
__host__ __device__ __forceinline__ float cost_row_weight(int r, const P& p) {
    if constexpr (has_cost_weight<R, P>::value) return fmaxf(0.0f, R::weight(r, p));
    else return 1.0f;
}

template <typename F, typename P>
__host__ __device__ __forceinline__ float scalar_cost_reg(const P& p) {
    if constexpr (has_cost_reg<F, P>::value) return fmaxf(0.0f, F::reg(p));
    else return 0.0f;
}

// Rebind a cost policy onto a lifted model (with hidden slack/dual inputs) while keeping width W fixed
template <typename Cost, typename LiftedModel, int W>
struct rebind_cost {
    using type = typename Cost::template Rebind<LiftedModel, W>;
};

    // PREFERS_WARP = true: the cost is much faster when a warp shares its work, also for a small model
    template <typename T, typename = void> struct prefers_warp_of : std::false_type {};
    template <typename T> struct prefers_warp_of<T, std::void_t<decltype(T::PREFERS_WARP)>> : std::bool_constant<T::PREFERS_WARP> {};
} // namespace detail

// ============================================
//      DEFAULT: ZERO-OVERHEAD NO NONLINEAR COST
// ============================================
struct EmptyCostParams {};

struct NoNonlinearCost {
    static constexpr bool HAS_NONLINEAR    = false;
    static constexpr int  NUM_TERMS        = 0;
    static constexpr int  WIDTH            = 0;
    static constexpr int  WARP_SMEM_FLOATS = 0;

    using Params = EmptyCostParams;

    template <typename LM, int W2>
    using Rebind = NoNonlinearCost;

    __host__ __device__ static float eval(const float*, const Params&, unsigned = ~0u) { return 0.0f; }
};

// ============================================
//      GAUSS-NEWTON NONLINEAR LEAST-SQUARES COST
// ============================================
// L(w; p) = 0.5 * sum_{r=0}^{ROWS-1} weight_r * res_r(w; p)^2
//
// User struct R:
//   struct MyResidual {
//       static constexpr int ROWS = 3;
//       struct Params { float tx = 0, ty = 0; };              // trivially copyable
//       __host__ __device__ static void residual(const float* w, const Params& p, float* r);
//       // Optional analytic Jacobian (ROWS x W, row-major, pre-zeroed); else central finite differences:
//       __host__ __device__ static void jacobian(const float* w, const Params& p, float* J);
//       // Optional per-row nonnegative weight (default 1.0f):
//       __host__ __device__ static float weight(int row, const Params& p);
//   };
template <typename Model, typename R, int W = ModelTraits<Model>::NX_BAR>
struct NonlinearLeastSquaresCost {
    using Traits = ModelTraits<Model>;
    static constexpr bool HAS_NONLINEAR    = true;
    static constexpr int  NUM_TERMS        = 1;
    static constexpr int  ROWS             = R::ROWS;
    static constexpr int  WIDTH            = W;
    static constexpr bool ANALYTIC_JACOBIAN = detail::has_cost_jacobian<R, typename R::Params>::value;
    // Scratch overlaid on (L, Li) before Cholesky: r[ROWS] + J[ROWS * W]
    static constexpr int  WARP_SMEM_FLOATS = ROWS + ROWS * W;

    static_assert(ROWS >= 1, "NonlinearLeastSquaresCost: R::ROWS must be >= 1");
    static_assert(W >= 1 && W <= Traits::NX_BAR, "NonlinearLeastSquaresCost: width W out of range");

    using Params = typename R::Params;

    template <typename LM, int W2>
    using Rebind = NonlinearLeastSquaresCost<LM, R, W2>;

    __host__ __device__ static float eval(const float* w, const Params& p, unsigned mask = ~0u) {
        if ((mask & 1u) == 0u) return 0.0f;
        float r[ROWS];
        R::residual(w, p, r);
        float total = 0.0f;
        #pragma unroll
        for (int row = 0; row < ROWS; ++row) {
            const float wr = detail::cost_row_weight<R>(row, p);
            total += 0.5f * wr * r[row] * r[row];
        }
        return total;
    }

    // Thread-local accumulation into physical gradient g[W] and symmetric PSD Hessian H_nl[W x W]
    // (row stride = stride_H, typically NB_EFF >= W).
    __device__ static void accumulate_thread(
        const float* w_bar, const Params& p, unsigned mask,
        float* g, float* H_nl, int stride_H
    ) {
        if ((mask & 1u) == 0u) return;
        float r[ROWS];
        float J[ROWS * W];
        R::residual(w_bar, p, r);
        if constexpr (ANALYTIC_JACOBIAN) {
            #pragma unroll
            for (int i = 0; i < ROWS * W; ++i) J[i] = 0.0f;
            R::jacobian(w_bar, p, J);
        } else {
            float wp[W], rp[ROWS], rm[ROWS];
            #pragma unroll
            for (int i = 0; i < W; ++i) wp[i] = w_bar[i];
            for (int col = 0; col < W; ++col) {
                const float orig = wp[col];
                const float h = 4e-3f * fmaxf(1.0f, fabsf(orig)); // ~ cbrt(float eps): balances roundoff and O(h^2) error
                const float inv_2h = 0.5f / h;
                wp[col] = orig + h;
                R::residual(wp, p, rp);
                wp[col] = orig - h;
                R::residual(wp, p, rm);
                wp[col] = orig;
                #pragma unroll
                for (int row = 0; row < ROWS; ++row) {
                    J[row * W + col] = (rp[row] - rm[row]) * inv_2h;
                }
            }
        }
        #pragma unroll
        for (int row = 0; row < ROWS; ++row) {
            const float wr = detail::cost_row_weight<R>(row, p);
            if (wr <= 0.0f) continue;
            const float wr_r = wr * r[row];
            for (int i = 0; i < W; ++i) {
                const float ji = J[row * W + i];
                if (ji == 0.0f) continue;
                g[i] += wr_r * ji;
                const float wr_ji = wr * ji;
                for (int j = 0; j < W; ++j) {
                    H_nl[i * stride_H + j] += wr_ji * J[row * W + j];
                }
            }
        }
    }

    // Warp-cooperative accumulation across all 32 lanes (scratch holds at least WARP_SMEM_FLOATS floats).
    // g[W] and H_nl[stride_H * stride_H] reside in shared memory.
    __device__ static void accumulate_warp(
        const float* w_bar, const Params& p, unsigned mask,
        float* g, float* H_nl, int stride_H, float* scratch, int lane
    ) {
        if ((mask & 1u) == 0u) return;
        float* const r_s = scratch;
        float* const J_s = r_s + ROWS;

        if constexpr (ANALYTIC_JACOBIAN) {
            for (int i = lane; i < ROWS * W; i += 32) J_s[i] = 0.0f;
            __syncwarp();
            if (lane == 0) {
                R::residual(w_bar, p, r_s);
                R::jacobian(w_bar, p, J_s);
            }
        } else {
            if (lane == 0) R::residual(w_bar, p, r_s);
            float wp[W], rp[ROWS], rm[ROWS];
            for (int i = 0; i < W; ++i) wp[i] = w_bar[i];
            for (int col = lane; col < W; col += 32) {
                const float orig = wp[col];
                const float h = 4e-3f * fmaxf(1.0f, fabsf(orig));
                const float inv_2h = 0.5f / h;
                wp[col] = orig + h;
                R::residual(wp, p, rp);
                wp[col] = orig - h;
                R::residual(wp, p, rm);
                wp[col] = orig;
                for (int row = 0; row < ROWS; ++row) {
                    J_s[row * W + col] = (rp[row] - rm[row]) * inv_2h;
                }
            }
        }
        __syncwarp();

        for (int i = lane; i < W; i += 32) {
            float gi = 0.0f;
            for (int row = 0; row < ROWS; ++row) {
                const float wr = detail::cost_row_weight<R>(row, p);
                if (wr <= 0.0f) continue;
                const float ji = J_s[row * W + i];
                if (ji == 0.0f) continue;
                gi += wr * r_s[row] * ji;
                const float wr_ji = wr * ji;
                for (int j = 0; j < W; ++j) {
                    H_nl[i * stride_H + j] += wr_ji * J_s[row * W + j];
                }
            }
            g[i] += gi;
        }
        __syncwarp();
    }
};

// ============================================
//      GENERAL SMOOTH SCALAR NONLINEAR COST
// ============================================
// L(w; p) -> float (e.g., learned neural terminal value V_phi(x_N), log-barrier, smooth potential).
//
// User struct F:
//   struct MyScalarCost {
//       struct Params { float reg = 1.0f; ... };              // trivially copyable
//       __host__ __device__ static float eval(const float* w, const Params& p);
//       // Optional analytic gradient g[W] (pre-zeroed); else central finite differences:
//       __host__ __device__ static void gradient(const float* w, const Params& p, float* g);
//       // Optional PSD Hessian H[W x W] (row-major, pre-zeroed); else proximal SQP H = reg * I:
//       __host__ __device__ static void hessian(const float* w, const Params& p, float* H);
//       // Optional Levenberg-Marquardt / proximal damping reg >= 0 (default 0.0f):
//       __host__ __device__ static float reg(const Params& p);
//   };
// Note: at any SQP fixed point w = w_bar, the quadratic proxy (H_eff)(w - w_bar) vanishes identically,
// leaving exact first-order KKT stationarity grad_w L(w) + multipliers = 0.
template <typename Model, typename F, int W = ModelTraits<Model>::NX_BAR>
struct ScalarNonlinearCost {
    using Traits = ModelTraits<Model>;
    static constexpr bool HAS_NONLINEAR     = true;
    static constexpr int  NUM_TERMS         = 1;
    static constexpr int  WIDTH             = W;
    static constexpr bool ANALYTIC_GRADIENT = detail::has_cost_gradient<F, typename F::Params>::value;
    static constexpr bool ANALYTIC_HESSIAN  = detail::has_cost_hessian<F, typename F::Params>::value;
    static constexpr int  WARP_SMEM_FLOATS  = ANALYTIC_HESSIAN ? (W + W * W) : W;

    static_assert(W >= 1 && W <= Traits::NX_BAR, "ScalarNonlinearCost: width W out of range");

    using Params = typename F::Params;

    template <typename LM, int W2>
    using Rebind = ScalarNonlinearCost<LM, F, W2>;

    __host__ __device__ static float eval(const float* w, const Params& p, unsigned mask = ~0u) {
        if ((mask & 1u) == 0u) return 0.0f;
        return F::eval(w, p);
    }

    __device__ static void accumulate_thread(
        const float* w_bar, const Params& p, unsigned mask,
        float* g, float* H_nl, int stride_H
    ) {
        if ((mask & 1u) == 0u) return;
        float gl[W];
        if constexpr (ANALYTIC_GRADIENT) {
            #pragma unroll
            for (int i = 0; i < W; ++i) gl[i] = 0.0f;
            F::gradient(w_bar, p, gl);
        } else {
            float wp[W];
            #pragma unroll
            for (int i = 0; i < W; ++i) wp[i] = w_bar[i];
            for (int i = 0; i < W; ++i) {
                const float orig = wp[i];
                const float h = 4e-3f * fmaxf(1.0f, fabsf(orig));
                wp[i] = orig + h;
                const float fp = F::eval(wp, p);
                wp[i] = orig - h;
                const float fm = F::eval(wp, p);
                wp[i] = orig;
                gl[i] = (fp - fm) * (0.5f / h);
            }
        }
        #pragma unroll
        for (int i = 0; i < W; ++i) g[i] += gl[i];

        const float reg = detail::scalar_cost_reg<F>(p);
        if constexpr (ANALYTIC_HESSIAN) {
            float Hl[W * W];
            #pragma unroll
            for (int i = 0; i < W * W; ++i) Hl[i] = 0.0f;
            F::hessian(w_bar, p, Hl);
            for (int i = 0; i < W; ++i) {
                for (int j = 0; j < W; ++j) {
                    const float sym = 0.5f * (Hl[i * W + j] + Hl[j * W + i]);
                    H_nl[i * stride_H + j] += sym + ((i == j) ? reg : 0.0f);
                }
            }
        } else if (reg > 0.0f) {
            #pragma unroll
            for (int i = 0; i < W; ++i) H_nl[i * stride_H + i] += reg;
        }
    }

    __device__ static void accumulate_warp(
        const float* w_bar, const Params& p, unsigned mask,
        float* g, float* H_nl, int stride_H, float* scratch, int lane
    ) {
        if ((mask & 1u) == 0u) return;
        float* const gl_s = scratch;
        if constexpr (ANALYTIC_GRADIENT) {
            for (int i = lane; i < W; i += 32) gl_s[i] = 0.0f;
            __syncwarp();
            if (lane == 0) F::gradient(w_bar, p, gl_s);
        } else {
            float wp[W];
            for (int i = 0; i < W; ++i) wp[i] = w_bar[i];
            for (int i = lane; i < W; i += 32) {
                const float orig = wp[i];
                const float h = 4e-3f * fmaxf(1.0f, fabsf(orig));
                wp[i] = orig + h;
                const float fp = F::eval(wp, p);
                wp[i] = orig - h;
                const float fm = F::eval(wp, p);
                wp[i] = orig;
                gl_s[i] = (fp - fm) * (0.5f / h);
            }
        }
        __syncwarp();

        const float reg = detail::scalar_cost_reg<F>(p);
        for (int i = lane; i < W; i += 32) {
            g[i] += gl_s[i];
            if constexpr (!ANALYTIC_HESSIAN) {
                if (reg > 0.0f) H_nl[i * stride_H + i] += reg;
            }
        }
        if constexpr (ANALYTIC_HESSIAN) {
            float* const Hl_s = gl_s + W;
            for (int i = lane; i < W * W; i += 32) Hl_s[i] = 0.0f;
            __syncwarp();
            if (lane == 0) F::hessian(w_bar, p, Hl_s);
            __syncwarp();
            for (int i = lane; i < W; i += 32) {
                for (int j = 0; j < W; ++j) {
                    const float sym = 0.5f * (Hl_s[i * W + j] + Hl_s[j * W + i]);
                    H_nl[i * stride_H + j] += sym + ((i == j) ? reg : 0.0f);
                }
            }
        }
        __syncwarp();
    }
};

// ============================================
//      COMPOSITE NONLINEAR COST (SUM OF TERMS)
// ============================================
namespace detail {
template <int... Vs>
struct max_int;
template <int V>
struct max_int<V> { static constexpr int value = V; };
template <int A, int B, int... Rest>
struct max_int<A, B, Rest...> { static constexpr int value = max_int<(A > B ? A : B), Rest...>::value; };
} // namespace detail

// Trivially-copyable parameter tuple for CompositeCost (independent of constraints/)
template <typename... Ps>
struct CostParamsTuple;

template <>
struct CostParamsTuple<> {};

template <typename Head, typename... Tail>
struct CostParamsTuple<Head, Tail...> {
    Head head{};
    CostParamsTuple<Tail...> tail{};

    template <int I>
    __host__ __device__ auto& get() {
        if constexpr (I == 0) return head;
        else                  return tail.template get<I - 1>();
    }
    template <int I>
    __host__ __device__ const auto& get() const {
        if constexpr (I == 0) return head;
        else                  return tail.template get<I - 1>();
    }
};

template <typename Model, typename... Cs>
struct CompositeCost {
    static_assert(sizeof...(Cs) >= 1, "CompositeCost requires at least one cost term");
    static constexpr bool HAS_NONLINEAR    = true;
    static constexpr int  NUM_TERMS        = (int)sizeof...(Cs);
    static constexpr int  WIDTH            = detail::max_int<Cs::WIDTH...>::value;
    static constexpr int  WARP_SMEM_FLOATS = detail::max_int<Cs::WARP_SMEM_FLOATS...>::value;
    static constexpr bool PREFERS_WARP     = (false || ... || detail::prefers_warp_of<Cs>::value);

    using Params = CostParamsTuple<typename Cs::Params...>;

    template <typename LM, int W2>
    using Rebind = CompositeCost<LM, typename Cs::template Rebind<LM, W2>...>;

    __host__ __device__ static float eval(const float* w, const Params& p, unsigned mask = ~0u) {
        return eval_impl<0, Cs...>(w, p, mask);
    }

    __device__ static void accumulate_thread(
        const float* w_bar, const Params& p, unsigned mask,
        float* g, float* H_nl, int stride_H
    ) {
        acc_thread_impl<0, Cs...>(w_bar, p, mask, g, H_nl, stride_H);
    }

    __device__ static void accumulate_warp(
        const float* w_bar, const Params& p, unsigned mask,
        float* g, float* H_nl, int stride_H, float* scratch, int lane
    ) {
        acc_warp_impl<0, Cs...>(w_bar, p, mask, g, H_nl, stride_H, scratch, lane);
    }

private:
    template <int I>
    __host__ __device__ static float eval_impl(const float*, const Params&, unsigned) { return 0.0f; }
    template <int I, typename C0, typename... Rest>
    __host__ __device__ static float eval_impl(const float* w, const Params& p, unsigned mask) {
        const float v = ((mask >> I) & 1u) ? C0::eval(w, p.template get<I>(), 1u) : 0.0f;
        return v + eval_impl<I + 1, Rest...>(w, p, mask);
    }

    template <int I>
    __device__ static void acc_thread_impl(const float*, const Params&, unsigned, float*, float*, int) {}
    template <int I, typename C0, typename... Rest>
    __device__ static void acc_thread_impl(const float* w_bar, const Params& p, unsigned mask,
                                           float* g, float* H_nl, int stride_H) {
        if ((mask >> I) & 1u) C0::accumulate_thread(w_bar, p.template get<I>(), 1u, g, H_nl, stride_H);
        acc_thread_impl<I + 1, Rest...>(w_bar, p, mask, g, H_nl, stride_H);
    }

    template <int I>
    __device__ static void acc_warp_impl(const float*, const Params&, unsigned, float*, float*, int, float*, int) {}
    template <int I, typename C0, typename... Rest>
    __device__ static void acc_warp_impl(const float* w_bar, const Params& p, unsigned mask,
                                         float* g, float* H_nl, int stride_H, float* scratch, int lane) {
        if ((mask >> I) & 1u) C0::accumulate_warp(w_bar, p.template get<I>(), 1u, g, H_nl, stride_H, scratch, lane);
        acc_warp_impl<I + 1, Rest...>(w_bar, p, mask, g, H_nl, stride_H, scratch, lane);
    }
};

} // namespace cuda_mpc
