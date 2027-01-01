// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/Robora-Lab/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
// B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
// arXiv:2608.03051, 2026.
//
// Shared definitions: CUDA error checking (CudaError, CUDA_MPC_CHECK), the Model interface and
// ModelTraits (which detects a model's optional members), solver options (SolverOptions, WarmStart,
// InitialGuess, Preconditioning), cost and box parameters, and per-solve statistics (SolveStats).

#pragma once

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace cuda_mpc {

// Thrown by CUDA_MPC_CHECK on any failed CUDA runtime call (never exits the host process)
class CudaError : public std::runtime_error {
public:
    CudaError(cudaError_t code, const char* file, int line)
        : std::runtime_error(make_message(code, file, line)), code_(code) {}
    cudaError_t code() const noexcept { return code_; }

private:
    static std::string make_message(cudaError_t code, const char* file, int line) {
        return std::string("[cuda_mpc] CUDA error ") + std::to_string((int)code) + " (" +
               cudaGetErrorName(code) + "): " + cudaGetErrorString(code) +
               " at " + file + ":" + std::to_string(line);
    }
    cudaError_t code_;
};

} // namespace cuda_mpc

#define CUDA_MPC_CHECK(call)                                                  \
do {                                                                          \
    cudaError_t err__ = (call);                                               \
    if (err__ != cudaSuccess) {                                               \
        throw ::cuda_mpc::CudaError(err__, __FILE__, __LINE__);               \
    }                                                                         \
} while (0)

namespace cuda_mpc {

// Maximum number of SQP iterations recorded in per-iteration solver diagnostics
constexpr int MAX_SQP_STATS = 64;

// What each solve takes over from the previous one
enum class WarmStart {
    Full, // the plan and the ADMM state (variables, multipliers, constraint copies), shifted one step
    Plan, // the plan, shifted one step; the ADMM state starts from zero
    Off   // nothing: every solve starts cold, as after reset()
};

// The plan a cold start (first solve, after reset(), every solve with WarmStart::Off) begins from;
// set_initial_trajectory() gives one explicitly instead
enum class InitialGuess {
    Zero,      // x and u_prev at node 0, zeros elsewhere
    HoldState  // x and u_prev at every node
};

// Diagonal scaling of the stage vector z = (x, u) that ADMM works in (results are always unscaled)
enum class Preconditioning {
    Auto,     // Dynamics if the model sets USE_PRECONDITIONING, otherwise Off
    Dynamics, // column norms of the model's discretized dynamics [A_bar, B_bar] at (precond_x, precond_u)
    Off       // no scaling
};

// ============================================
//      MODEL TRAITS (COMPILE-TIME DEFAULTS)
// ============================================
// Any user-defined Model struct only needs:
//   static constexpr int NX = ...;
//   static constexpr int NU = ...;
//   __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params& p);
//   __host__ __device__ static void jacobian(const float* x, const float* u, float* Jx, float* Ju, const Params& p);
// All other members are optional and automatically detected below.

struct EmptyParams {};

namespace detail {
    // A box constraint (IS_BOX), and constraints that enforce the box bounds themselves (BUILT_IN_BOX:
    // OBCA, swarm), next to which a listed box is merged instead of projected a second time
    template <typename T, typename = void> struct is_box_of : std::false_type {};
    template <typename T> struct is_box_of<T, std::void_t<decltype(T::IS_BOX)>> { static constexpr bool value = T::IS_BOX; };
    template <typename T, typename = void> struct builtin_box_of : std::false_type {};
    template <typename T> struct builtin_box_of<T, std::void_t<decltype(T::BUILT_IN_BOX)>> { static constexpr bool value = T::BUILT_IN_BOX; };

    template <typename T, typename = void> struct composite_of : std::false_type {};
    template <typename T> struct composite_of<T, std::void_t<decltype(T::IS_COMPOSITE)>> : std::true_type {};
    template <typename T, typename = void> struct merged_box_bits_t { static constexpr unsigned value = 0u; };
    template <typename T> struct merged_box_bits_t<T, std::void_t<decltype(T::MERGED_BOX_BITS)>> { static constexpr unsigned value = T::MERGED_BOX_BITS; };
    template <typename T> constexpr unsigned merged_box_bits_of() { return merged_box_bits_t<T>::value; }

    // Intersect lo / hi (W values) with the bounds of C if it is a box; true if it is
    template <typename C, typename P>
    __host__ bool merge_box_of(const P& p, float* lo, float* hi, int W) {
        if constexpr (is_box_of<C>::value && !std::is_same<P, EmptyParams>::value) {
            constexpr int NB = (int)(sizeof(p.lo) / sizeof(float));
            for (int i = 0; i < W && i < NB; ++i) {
                lo[i] = lo[i] > p.lo[i] ? lo[i] : p.lo[i];
                hi[i] = hi[i] < p.hi[i] ? hi[i] : p.hi[i];
            }
            return true;
        } else {
            (void)p; (void)lo; (void)hi; (void)W;
            return false;
        }
    }

    // The constraint the kernels run for constraint C, its parameters and its per-node mask bits.
    // A box's bounds are host-only (the solver turns them into the stage bounds), so the kernels get
    // the box with no parameters; a composite drops a box it merges into OBCA / swarm (composite_constraint.cuh)
    template <typename C, bool = is_box_of<C>::value, bool = composite_of<C>::value>
    struct device_form {
        using type = C;
        static const typename C::Params& params(const typename C::Params& p) { return p; }
        static constexpr unsigned mask(unsigned m) { return m; }
    };
    template <typename C>
    struct device_form<C, true, false> {
        using type = typename C::template WithParams<EmptyParams>;
        static EmptyParams params(const typename C::Params&) { return {}; }
        static constexpr unsigned mask(unsigned m) { return m; }
    };
    template <typename C> using device_t = typename device_form<C>::type;

    template <typename T, typename = void> struct has_params : std::false_type {};
    template <typename T> struct has_params<T, std::void_t<typename T::Params>> : std::true_type {};

    template <typename T, bool = has_params<T>::value> struct params_type { using type = EmptyParams; };
    template <typename T> struct params_type<T, true> { using type = typename T::Params; };

    template <typename T, typename = void> struct n_global_of { static constexpr int value = 0; };
    template <typename T> struct n_global_of<T, std::void_t<decltype(T::N_GLOBAL)>> { static constexpr int value = T::N_GLOBAL; };

    template <typename T, typename = void> struct n_aux_of { static constexpr int value = 0; };
    template <typename T> struct n_aux_of<T, std::void_t<decltype(T::N_AUX)>> { static constexpr int value = T::N_AUX; };

    template <typename T, typename = void> struct nu_ctrl_of {
        static constexpr int value = T::NU - n_global_of<T>::value - n_aux_of<T>::value;
    };
    template <typename T> struct nu_ctrl_of<T, std::void_t<decltype(T::NU_CTRL)>> { static constexpr int value = T::NU_CTRL; };

    template <typename T, typename = void> struct is_lti_of : std::false_type {};
    template <typename T> struct is_lti_of<T, std::void_t<decltype(T::IS_LTI)>> { static constexpr bool value = T::IS_LTI; };

    template <typename T, typename = void> struct exact_rk4_of : std::false_type {};
    template <typename T> struct exact_rk4_of<T, std::void_t<decltype(T::EXACT_RK4_JACOBIAN)>> { static constexpr bool value = T::EXACT_RK4_JACOBIAN; };

    template <typename T, typename = void> struct state_proj_of : std::false_type {};
    template <typename T> struct state_proj_of<T, std::void_t<decltype(T::HAS_STATE_PROJECTION)>> { static constexpr bool value = T::HAS_STATE_PROJECTION; };

    template <typename T, typename = void> struct precond_of : std::false_type {};
    template <typename T> struct precond_of<T, std::void_t<decltype(T::USE_PRECONDITIONING)>> { static constexpr bool value = T::USE_PRECONDITIONING; };

    template <typename T, typename = void> struct big_layout_of { static constexpr bool value = (T::NX + T::NU) > 64; };
    template <typename T> struct big_layout_of<T, std::void_t<decltype(T::BIG_LAYOUT)>> { static constexpr bool value = T::BIG_LAYOUT; };

    template <typename T, typename = void> struct block_diag_of {
        static constexpr bool value = (nu_ctrl_of<T>::value + n_global_of<T>::value < T::NU) && !is_lti_of<T>::value;
    };
    template <typename T> struct block_diag_of<T, std::void_t<decltype(T::BLOCK_DIAGONAL_DUALS)>> {
        static constexpr bool value = T::BLOCK_DIAGONAL_DUALS;
    };

    template <typename T, typename = void> struct use_smem_cache_of {
        static constexpr bool value = !big_layout_of<T>::value;
    };
    template <typename T> struct use_smem_cache_of<T, std::void_t<decltype(T::USE_SMEM_CACHE)>> {
        static constexpr bool value = T::USE_SMEM_CACHE;
    };

    template <typename T, typename = void> struct fd_jacobian_of : std::false_type {};
    template <typename T> struct fd_jacobian_of<T, std::void_t<decltype(T::FINITE_DIFF_JACOBIAN)>> {
        static constexpr bool value = T::FINITE_DIFF_JACOBIAN;
    };

    template <typename T, typename = void> struct has_warp_jacobian_of : std::false_type {};
    template <typename T>
    struct has_warp_jacobian_of<T, std::void_t<decltype(
        T::jacobian_warp(static_cast<const float*>(nullptr), static_cast<const float*>(nullptr),
                         static_cast<float*>(nullptr), static_cast<float*>(nullptr),
                         std::declval<const typename params_type<T>::type&>(), 0)
    )>> : std::true_type {};

    // dynamics_warp(x, u, dx, p, lane): dynamics for models that share its work among the 32 lanes of a warp. x, u and dx are in
    // shared memory; the kernel waits for all lanes before and after.
    template <typename T, typename = void> struct has_warp_dynamics_of : std::false_type {};
    template <typename T>
    struct has_warp_dynamics_of<T, std::void_t<decltype(
        T::dynamics_warp(static_cast<const float*>(nullptr), static_cast<const float*>(nullptr), static_cast<float*>(nullptr),
                         std::declval<const typename params_type<T>::type&>(), 0)
    )>> : std::true_type {};
} // namespace detail

template <typename Model>
struct ModelTraits {
    using Params = typename detail::params_type<Model>::type;

    static constexpr int NX            = Model::NX;
    static constexpr int NU            = Model::NU;
    static constexpr int NU_CTRL       = detail::nu_ctrl_of<Model>::value;
    static constexpr int N_GLOBAL      = detail::n_global_of<Model>::value;
    static constexpr int N_AUX         = detail::n_aux_of<Model>::value;
    static constexpr int NU_DYN        = NU_CTRL + N_GLOBAL; // controls + horizon-wide globals that may enter dynamics
    static constexpr int N_DUAL        = NU - NU_DYN;        // user per-stage aux + any passive constraint duals
    static constexpr int N_PASSIVE_MANUAL = NU - (NU_CTRL + N_GLOBAL + N_AUX); // manual passive duals beyond user glob/aux
    static constexpr int NX_PHYS       = NX + NU_DYN;
    static constexpr int NX_BAR        = NX + NU;
    static constexpr int GLOBAL_OFFSET = NX + NU_CTRL;       // offset of glob[0] in stage vector w
    static constexpr int AUX_OFFSET    = NX + NU_DYN;        // offset of aux[0] in stage vector w

    static constexpr bool IS_LTI               = detail::is_lti_of<Model>::value;
    static constexpr bool EXACT_RK4_JACOBIAN   = detail::exact_rk4_of<Model>::value;
    static constexpr bool HAS_STATE_PROJECTION = detail::state_proj_of<Model>::value;
    static constexpr bool USE_PRECONDITIONING  = detail::precond_of<Model>::value;
    static constexpr bool BIG_LAYOUT           = detail::big_layout_of<Model>::value;
    static constexpr bool BLOCK_DIAGONAL_DUALS = detail::block_diag_of<Model>::value;
    static constexpr bool USE_SMEM_CACHE       = detail::use_smem_cache_of<Model>::value;
    static constexpr bool FINITE_DIFF_JACOBIAN = detail::fd_jacobian_of<Model>::value;
    static constexpr bool HAS_WARP_JACOBIAN    = detail::has_warp_jacobian_of<Model>::value;
    static constexpr bool HAS_WARP_DYNAMICS    = detail::has_warp_dynamics_of<Model>::value;
    // The thread-per-stage kernel only emits the full row-major layout, so compact
    // block-diagonal and transposed BIG_LAYOUT models always use the warp kernel.
    static constexpr bool USE_WARP_LIN         = !IS_LTI && (NX_BAR > 8 || BLOCK_DIAGONAL_DUALS || BIG_LAYOUT || HAS_WARP_DYNAMICS);

    // Jacobian input-column stride expected from Model::jacobian (Ju is NX x NU_JAC)
    static constexpr int NU_JAC = BLOCK_DIAGONAL_DUALS ? NU_DYN : NU;

    static_assert(N_GLOBAL >= 0 && N_AUX >= 0, "Model requires N_GLOBAL >= 0 and N_AUX >= 0");
    static_assert(NX >= 1 && NU >= 1 && NU_CTRL >= 1 && NU_CTRL + N_GLOBAL + N_AUX <= NU,
                  "Model requires NX >= 1, NU_CTRL >= 1, and NU_CTRL + N_GLOBAL + N_AUX <= NU");
    static_assert(NX_BAR <= 1024, "NX + NU must not exceed 1024 (one ADMM thread per augmented variable)");
    static_assert(!(IS_LTI && BLOCK_DIAGONAL_DUALS), "BLOCK_DIAGONAL_DUALS is not supported by the IS_LTI host precompute");

    // Compact vs full matrix element counts per stage
    static constexpr int SZ_A   = BLOCK_DIAGONAL_DUALS ? (NX * NX_PHYS)                    : (NX_BAR * NX_BAR);
    static constexpr int SZ_B   = BLOCK_DIAGONAL_DUALS ? (NX * NU_DYN)                     : (NX_BAR * NU);
    static constexpr int SZ_ATR = BLOCK_DIAGONAL_DUALS ? (NX_PHYS * NX)                    : (NX_BAR * NX_BAR);
    static constexpr int SZ_HI  = BLOCK_DIAGONAL_DUALS ? (NX_PHYS * NX_PHYS + N_DUAL)      : (NX_BAR * NX_BAR);
    static constexpr int SZ_JB  = BLOCK_DIAGONAL_DUALS ? (NU_DYN * NX_PHYS + N_DUAL)       : (NU * NX_BAR);
    static constexpr int SZ_E   = BLOCK_DIAGONAL_DUALS ? NX                                : NX_BAR;

    // Output buffer layout:
    // [u_opt(NU), du_opt(NU), iters, c, prim, dual, sqp_executed, sqp_step, sqp_stats(4 * MAX_SQP_STATS)]
    static constexpr int OUT_SQP_EXECUTED = 2 * NU + 4;
    static constexpr int OUT_SQP_STEP     = 2 * NU + 5;
    static constexpr int OUT_SQP_OFFSET   = 2 * NU + 6;
    static constexpr int OUT_TOTAL        = OUT_SQP_OFFSET + 4 * MAX_SQP_STATS;
};

// Effective per-stage Hessian inverse layout: matches ModelTraits<Model>::SZ_HI unless a
// BLOCK_DIAGONAL_DUALS model with N_AUX > 0 also attaches a nonlinear cost whose width covers aux,
// in which case the dense H block expands to CostWidth while A, B, ATr, JB stay compact at NX_PHYS.
template <typename Model, int CostWidth = 0>
struct HessianLayout {
    using Traits = ModelTraits<Model>;
    static constexpr int NB_H = Traits::BLOCK_DIAGONAL_DUALS
        ? ((CostWidth > Traits::NX_PHYS) ? CostWidth : Traits::NX_PHYS)
        : Traits::NX_BAR;
    static constexpr int N_DIAG_H = Traits::NX_BAR - NB_H;
    static constexpr int SZ_HI    = Traits::BLOCK_DIAGONAL_DUALS
        ? (NB_H * NB_H + N_DIAG_H)
        : (Traits::NX_BAR * Traits::NX_BAR);
};

// ============================================
//      PER-SOLVER CONSTANT DATA (NO GLOBAL __constant__ COLLISIONS)
// ============================================
// Stored in read-only device memory and cached in L1/constant cache via __restrict__.
// Allows multiple independent MPCSolver instances of any dimension in the same binary.
template <int NX_BAR, int NU>
struct SolverVectors {
    float QDiag[NX_BAR];
    float QFinal[NX_BAR];
    float XMin[NX_BAR];
    float XMax[NX_BAR];
    float EVec[NX_BAR];
    float EInvVec[NX_BAR];
    float RhoVec[NX_BAR];
    float WduDiag[NU];
    // Optional per-node bounds ((N+1) x NX_BAR, scaled, device memory); nullptr: XMin/XMax at every node
    const float* StageXMin;
    const float* StageXMax;
    // Optional per-node state cost weights ((N+1) x NX_BAR, scaled, device memory; row N is terminal);
    // nullptr: QDiag at nodes 1..N-1 and QFinal at node N
    const float* StageQ;
};

// Diagonal cost weights of ADMM stage k (0..N-1), which weighs horizon node k + 1
template <int NX_BAR, int NU>
__host__ __device__ __forceinline__ const float* stage_cost_weights(const SolverVectors<NX_BAR, NU>* sv, int k, int N) {
    if (sv->StageQ) return sv->StageQ + (size_t)(k + 1) * NX_BAR;
    return (k == N - 1) ? sv->QFinal : sv->QDiag;
}

// Box clamp of augmented-state component i at horizon node `node` (0..N): per-node bounds when set,
// otherwise the uniform XMin/XMax. ADMM stage k constrains node k + 1.
template <int NX_BAR, int NU>
__device__ __forceinline__ float clamp_to_bounds(const SolverVectors<NX_BAR, NU>* sv, int node, int i, float w) {
    const float* smin = sv->StageXMin;
    if (__builtin_expect(smin != nullptr, 0)) {
        const int idx = node * NX_BAR + i;
        return fmaxf(__ldg(smin + idx), fminf(__ldg(sv->StageXMax + idx), w));
    }
    return fmaxf(sv->XMin[i], fminf(sv->XMax[i], w));
}

namespace detail {
// Detects the node-aware projection interface project_elem(j, i, node, w, sv, p); constraints that
// only provide the original project_elem(j, i, w, sv, p) keep working unchanged
template <typename C, typename SV, typename P, typename = void>
struct has_node_project_elem : std::false_type {};

template <typename C, typename SV, typename P>
struct has_node_project_elem<C, SV, P, std::void_t<decltype(
    C::project_elem(0, 0, 0, 0.0f, static_cast<const SV*>(nullptr), std::declval<const P&>())
)>> : std::true_type {};
} // namespace detail

// Elementwise projection of copy j for component i at horizon node `node`
template <typename C, typename SV, typename P>
__device__ __forceinline__ float project_elem_at(int j, int i, int node, float w, const SV* sv, const P& p) {
    if constexpr (detail::has_node_project_elem<C, SV, P>::value) {
        return C::project_elem(j, i, node, w, sv, p);
    } else {
        return C::project_elem(j, i, w, sv, p);
    }
}

namespace detail {
// Detects data-driven active-column masking in_copy(j, i, data); constraints with only the static
// in_copy(j, i) keep working unchanged with zero overhead.
template <typename C, typename = void>
struct has_data_in_copy : std::false_type {};

template <typename C>
struct has_data_in_copy<C, std::void_t<decltype(
    C::in_copy(0, 0, static_cast<const float*>(nullptr))
)>> : std::true_type {};

// Detects optional warp-cooperative stage projection (project_stage_warp); constraints without it
// use the standard one-lane-per-stage project_stage.
template <typename C, typename = void>
struct has_warp_project_of : std::false_type {};

template <typename C>
struct has_warp_project_of<C, std::void_t<decltype(C::HAS_WARP_PROJECT)>> {
    static constexpr bool value = C::HAS_WARP_PROJECT;
};

// Detects whether a constraint has a non-empty project_stage(). Purely elementwise constraints
// (BoxSet) opt out with HAS_STAGE_PROJECT = false so leading no-op copies are skipped in
// fused_admm_kernel's warp-per-copy stage projection loop.
template <typename C, typename = void>
struct has_stage_project_of : std::true_type {};

template <typename C>
struct has_stage_project_of<C, std::void_t<decltype(C::HAS_STAGE_PROJECT)>> {
    static constexpr bool value = C::HAS_STAGE_PROJECT;
};

template <typename C, typename = void>
struct stage_copy_start_of {
    static constexpr int value = has_stage_project_of<C>::value ? 0 : C::COPIES;
};

template <typename C>
struct stage_copy_start_of<C, std::void_t<decltype(C::STAGE_COPY_START)>> {
    static constexpr int value = C::STAGE_COPY_START;
};

// Detects whether a constraint's linearize() depends on the trajectory w_bar.
// Defaults to true whenever DATA_SIZE > 0 so nonlinear/custom constraints re-linearize every SQP;
// linear/affine constraints opt out (TRAJ_DEPENDENT = false) so their precomputed data is updated
// only when parameters, masks, scaling, or rho change.
template <typename C, typename = void>
struct traj_dependent_of {
    static constexpr bool value = (C::DATA_SIZE > 0);
};
template <typename C>
struct traj_dependent_of<C, std::void_t<decltype(C::TRAJ_DEPENDENT)>> {
    static constexpr bool value = C::TRAJ_DEPENDENT;
};

// Detects whether a constraint (or any member of a CompositeConstraint) has trajectory-independent
// precomputed data (DATA_SIZE > 0 && !TRAJ_DEPENDENT) that is populated once when parameters,
// masks, scaling, or rho change instead of re-computed on every SQP iteration.
template <typename C, typename = void>
struct has_static_data_of {
    static constexpr bool value = (C::DATA_SIZE > 0) && !traj_dependent_of<C>::value;
};
template <typename C>
struct has_static_data_of<C, std::void_t<decltype(C::HAS_STATIC_DATA)>> {
    static constexpr bool value = C::HAS_STATIC_DATA;
};

// Detects whether a constraint's linearize() uses the previous-node trajectory wp. Defaults to true when it
// depends on the trajectory, so custom constraints always get wp; the ones that only use w opt out with
// NEEDS_PREV_TRAJ = false, which skips loading it.
template <typename C, typename = void>
struct needs_prev_traj_of : traj_dependent_of<C> {};
template <typename C>
struct needs_prev_traj_of<C, std::void_t<decltype(C::NEEDS_PREV_TRAJ)>> {
    static constexpr bool value = C::NEEDS_PREV_TRAJ;
};

// Detects optional warp-cooperative constraint linearization (linearize_warp), whether the
// constraint benefits from launching cons_data_kernel_warp (USE_WARP_LINEARIZE), and its
// per-warp shared-memory scratch size in floats.
template <typename C, typename = void>
struct has_warp_linearize_of : std::false_type {};
template <typename C>
struct has_warp_linearize_of<C, std::void_t<decltype(C::HAS_WARP_LINEARIZE)>> {
    static constexpr bool value = C::HAS_WARP_LINEARIZE;
};

template <typename C, typename = void>
struct use_warp_linearize_of : has_warp_linearize_of<C> {};
template <typename C>
struct use_warp_linearize_of<C, std::void_t<decltype(C::USE_WARP_LINEARIZE)>> {
    static constexpr bool value = C::USE_WARP_LINEARIZE;
};

template <typename C, typename = void>
struct warp_lin_smem_floats_of { static constexpr int value = 0; };
template <typename C>
struct warp_lin_smem_floats_of<C, std::void_t<decltype(C::WARP_LIN_SMEM_FLOATS)>> {
    static constexpr int value = C::WARP_LIN_SMEM_FLOATS;
};

// Strict-aliasing-safe, FTZ-safe packing of 32-bit integers / bitmasks into float* constraint data
__device__ __forceinline__ void store_u32(float* dst, unsigned v) { std::memcpy(dst, &v, sizeof(v)); }
__device__ __forceinline__ unsigned load_u32(const float* src) { unsigned v; std::memcpy(&v, src, sizeof(v)); return v; }
__device__ __forceinline__ void store_i32(float* dst, int v) { std::memcpy(dst, &v, sizeof(v)); }
__device__ __forceinline__ int load_i32(const float* src) { int v; std::memcpy(&v, src, sizeof(v)); return v; }
} // namespace detail

// Does consensus copy j depend on stage entry i, given this stage's precomputed constraint data?
template <typename C>
__device__ __forceinline__ bool in_copy_at(int j, int i, const float* data) {
    if constexpr (detail::has_data_in_copy<C>::value) {
        return C::in_copy(j, i, data);
    } else {
        return C::in_copy(j, i);
    }
}

// ---- Per-node constraint on/off mask (Solver::set_stage_constraint_mask) ----
// A CompositeConstraint has one mask bit per listed constraint; any other constraint policy (used
// directly, e.g. OBCAConstraint or a custom struct) is a single unit switched by bit 0.
namespace detail {
template <typename C, typename = void>
struct has_constraint_count : std::false_type {};
template <typename C>
struct has_constraint_count<C, std::void_t<decltype(C::NUM_CONSTRAINTS)>> : std::true_type {};
} // namespace detail

template <typename C>
__host__ __device__ constexpr int constraint_count() {
    if constexpr (detail::has_constraint_count<C>::value) return C::NUM_CONSTRAINTS;
    else return 1;
}

template <typename C>
__host__ __device__ constexpr int copy_owner_of(int j) {
    if constexpr (detail::has_constraint_count<C>::value) return C::copy_owner(j);
    else return 0;
}

template <typename C>
__host__ __device__ constexpr int pair_owner_of(int p) {
    if constexpr (detail::has_constraint_count<C>::value) return C::pair_owner(p);
    else return 0;
}

// Is consensus copy j on at a node with mask mk? Always true when UseMask is false.
template <typename C, bool UseMask>
__device__ __forceinline__ bool copy_on(int j, unsigned mk) {
    if constexpr (UseMask) return ((mk >> copy_owner_of<C>(j)) & 1u) != 0u;
    else return true;
}

template <typename C, bool UseMask>
__device__ __forceinline__ bool pair_on(int p, unsigned mk) {
    if constexpr (UseMask) return ((mk >> pair_owner_of<C>(p)) & 1u) != 0u;
    else return true;
}

// How far w (physical units) violates constraint C, for constraints the solver linearizes: they provide
// violation(w, p), the largest violation of the nonlinear constraint. The others are projected onto exactly,
// so the ADMM residual already measures them. Constraints that are off in mask do not count.
namespace detail {
template <typename C, typename P, typename = void>
struct has_violation : std::false_type {};
template <typename C, typename P>
struct has_violation<C, P, std::void_t<decltype(C::violation(static_cast<const float*>(nullptr), std::declval<const P&>()))>>
    : std::true_type {};
} // namespace detail

template <typename C, typename P>
__device__ __forceinline__ float constraint_violation(const float* w, const P& p, unsigned mask = ~0u) {
    if constexpr (detail::has_constraint_count<C>::value)   return C::violation(w, p, mask);
    else if constexpr (detail::has_violation<C, P>::value)  return (mask & 1u) ? C::violation(w, p) : 0.0f;
    else return 0.0f;
}

// linearize restricted to the constraints that are on in mask
template <typename C, typename SV, typename P>
__device__ __forceinline__ void linearize_masked(int k, const float* w, const float* wp, const SV* sv,
                                                 const P& p, float* data, unsigned mask) {
    if constexpr (detail::has_constraint_count<C>::value) C::linearize(k, w, wp, sv, p, data, mask);
    else if (mask & 1u) C::linearize(k, w, wp, sv, p, data);
}

namespace detail {
enum class TrajPrepMode  : int { Shift = 0, Copy = 1, Zero = 2, HoldState = 3 };
enum class AdmmPrepMode  : int { Shift = 0, Zero = 1 };
enum class LinearizeMode : int { All = 0, StaticOnly = 1, DynamicOnly = 2 };
} // namespace detail

// linearize filtered by LinearizeMode (All, StaticOnly, DynamicOnly)
template <typename C, detail::LinearizeMode Mode, typename SV, typename P>
__device__ __forceinline__ void linearize_filtered(int k, const float* w, const float* wp, const SV* sv,
                                                   const P& p, float* data) {
    if constexpr (detail::composite_of<C>::value) {
        C::template linearize_mode<Mode>(k, w, wp, sv, p, data);
    } else {
        constexpr bool is_dyn = detail::traj_dependent_of<C>::value;
        if constexpr (Mode == detail::LinearizeMode::All ||
                      (Mode == detail::LinearizeMode::StaticOnly && !is_dyn) ||
                      (Mode == detail::LinearizeMode::DynamicOnly && is_dyn)) {
            C::linearize(k, w, wp, sv, p, data);
        }
    }
}

template <typename C, detail::LinearizeMode Mode, typename SV, typename P>
__device__ __forceinline__ void linearize_filtered_masked(int k, const float* w, const float* wp, const SV* sv,
                                                          const P& p, float* data, unsigned mask) {
    if constexpr (detail::composite_of<C>::value) {
        C::template linearize_mode<Mode>(k, w, wp, sv, p, data, mask);
    } else {
        constexpr bool is_dyn = detail::traj_dependent_of<C>::value;
        if constexpr (Mode == detail::LinearizeMode::All ||
                      (Mode == detail::LinearizeMode::StaticOnly && !is_dyn) ||
                      (Mode == detail::LinearizeMode::DynamicOnly && is_dyn)) {
            if (mask & 1u) C::linearize(k, w, wp, sv, p, data);
        }
    }
}

template <typename C, detail::LinearizeMode Mode, typename SV, typename P>
__device__ __forceinline__ void linearize_filtered_warp(int k, const float* w, const float* wp, const SV* sv,
                                                        const P& p, float* data, float* scratch, int lane) {
    if constexpr (detail::composite_of<C>::value) {
        C::template linearize_mode_warp<Mode>(k, w, wp, sv, p, data, scratch, lane);
    } else {
        constexpr bool is_dyn = detail::traj_dependent_of<C>::value;
        if constexpr (Mode == detail::LinearizeMode::All ||
                      (Mode == detail::LinearizeMode::StaticOnly && !is_dyn) ||
                      (Mode == detail::LinearizeMode::DynamicOnly && is_dyn)) {
            if constexpr (detail::has_warp_linearize_of<C>::value) {
                C::linearize_warp(k, w, wp, sv, p, data, scratch, lane);
            } else {
                if (lane == 0) C::linearize(k, w, wp, sv, p, data);
                __syncwarp();
            }
        }
    }
}

template <typename C, detail::LinearizeMode Mode, typename SV, typename P>
__device__ __forceinline__ void linearize_filtered_masked_warp(int k, const float* w, const float* wp, const SV* sv,
                                                               const P& p, float* data, unsigned mask,
                                                               float* scratch, int lane) {
    if constexpr (detail::composite_of<C>::value) {
        C::template linearize_mode_warp<Mode>(k, w, wp, sv, p, data, mask, scratch, lane);
    } else {
        constexpr bool is_dyn = detail::traj_dependent_of<C>::value;
        if constexpr (Mode == detail::LinearizeMode::All ||
                      (Mode == detail::LinearizeMode::StaticOnly && !is_dyn) ||
                      (Mode == detail::LinearizeMode::DynamicOnly && is_dyn)) {
            if (mask & 1u) {
                if constexpr (detail::has_warp_linearize_of<C>::value) {
                    C::linearize_warp(k, w, wp, sv, p, data, scratch, lane);
                } else {
                    if (lane == 0) C::linearize(k, w, wp, sv, p, data);
                    __syncwarp();
                }
            }
        }
    }
}

// ============================================
//      SOLVER OPTIONS & DIAGNOSTICS
// ============================================
struct SolverOptions {
    int   sqp_iterations  = 2;
    int   admm_iterations = 200;
    float dt              = 0.05f;
    // ADMM stops once its residual is below exit_tol + rel_tol * its first value; 0 for both runs all
    // admm_iterations
    float exit_tol        = 1e-3f;
    float rel_tol         = 1e-3f;
    // Outer SQP/SCP early-exit tolerance on max relative-absolute trajectory step
    // max_{k,i} |w^{j+1} - w^j|_phys / max(1, |w^{j+1}|_phys) across the horizon, gated on inner
    // ADMM convergence. 0 disables early exit (always runs sqp_iterations).
    float sqp_tol         = 0.0f;

    WarmStart    warm_start    = WarmStart::Full;
    InitialGuess initial_guess = InitialGuess::Zero;

    // ADMM penalty of every stage entry; rho_x (NX values), rho_u (NU_CTRL or NU values),
    // rho_global (N_GLOBAL values), and rho_aux (N_AUX values) set it per entry.
    // Used by set_cost and the box bounds (set_cost_and_bounds takes its own rho_x, rho_u).
    float rho = 100.0f;
    std::vector<float> rho_x, rho_u;
    std::vector<float> rho_global, rho_aux;

    // Scaling of the stage vector, used by set_cost and the box bounds. An explicit scaling (NX + NU
    // values) replaces the preconditioner. precond_x (NX) / precond_u (NU_CTRL, NU_DYN, or NU): the
    // point Dynamics is computed at (default 0).
    Preconditioning    preconditioning = Preconditioning::Auto;
    std::vector<float> precond_x, precond_u;
    std::vector<float> scaling;

    // IS_LTI models with passive inputs (NU_CTRL < NU): keep node 0's passive inputs from the shifted
    // previous plan instead of fixing them to u_prev, as nonlinear models always do. Off by default
    // (always on for N_GLOBAL > 0, N_AUX > 0, and hidden inputs MPCSolver adds itself).
    bool carry_passive_inputs = false;
};

// Stage cost of set_cost: sum over the horizon of (x - x_ref)^T diag(Q) (x - x_ref)
// + (u - u_ref)^T diag(R) (u - u_ref) + du^T diag(Wdu) du, with Q_terminal on the last state,
// plus optional Q_global (horizon-total weight spread as Q_global / N per stage) and Q_aux (per stage).
struct Cost {
    std::vector<float> Q;          // NX state weights
    std::vector<float> R;          // NU_CTRL (or NU) input weights
    std::vector<float> Q_terminal; // NX terminal state weights (default: Q)
    std::vector<float> Wdu;        // NU_CTRL (or NU) input-rate weights, du = u_k - u_{k-1} (default: 0)
    std::vector<float> Q_global;   // N_GLOBAL horizon-total weights on global variables (default: 0)
    std::vector<float> Q_aux;      // N_AUX per-stage weights on auxiliary variables (default: 0)
};

// Predicted horizon returned by trajectory(): N + 1 rows (node k = (x_k, u_{k-1}, glob, aux)) of cols()
// values, unscaled; also converts to const float* (the row-major data, as predicted_trajectory()).
// Valid until the next call that downloads the trajectory again.
struct TrajectoryView {
    const float* ptr = nullptr;
    int n_rows = 0, n_cols = 0, nx = 0, nu_ctrl = 0, n_global = 0, n_aux = 0;

    operator const float*() const { return ptr; }
    const float* data() const { return ptr; }
    int rows() const { return n_rows; }               // N + 1
    int cols() const { return n_cols; }               // values per node
    const float* row(int k) const { return ptr + (size_t)k * n_cols; }
    const float* state(int k) const { return row(k); }       // x_k (NX values)
    const float* input(int k) const { return row(k) + nx; }  // u_{k-1} (NU values; controls are first nu_ctrl)
    const float* global() const { return row(n_rows > 1 ? 1 : 0) + nx + nu_ctrl; } // global vars (N_GLOBAL values)
    const float* aux(int k) const { return row(k) + nx + nu_ctrl + n_global; }     // aux_{k-1} (N_AUX values)
    float operator()(int k, int i) const { return ptr[(size_t)k * n_cols + i]; }
    std::vector<float> to_vector() const { return std::vector<float>(ptr, ptr + (size_t)n_rows * n_cols); }
};

// Parameters of a box constraint (BoxConstraint, BoxSet): x_min <= x <= x_max on the state (NX
// values), u_min <= u <= u_max on the inputs (NU_CTRL or NU values), and optional bounds on global
// (N_GLOBAL) and auxiliary (N_AUX) variables. Every bound is open until set, and |value| >= 1e4
// means unbounded. Only the host reads them: the solver turns them into the stage bounds the
// kernels use, so they cost nothing on the device.
template <int NX, int NU, int NU_CTRL = NU, int N_GLOBAL = 0, int N_AUX = 0>
struct BoxParams {
    float lo[NX + NU]; // (x_min, u_min[, global_min][, aux_min])
    float hi[NX + NU]; // (x_max, u_max[, global_max][, aux_max])

    __host__ __device__ BoxParams() {
        for (int i = 0; i < NX + NU; ++i) { lo[i] = -1e7f; hi[i] = 1e7f; }
    }

    void set_x_min(const std::vector<float>& v) { put(v, 0, NX, lo, "x_min", "NX"); }
    void set_x_max(const std::vector<float>& v) { put(v, 0, NX, hi, "x_max", "NX"); }
    void set_u_min(const std::vector<float>& v) { put_u(v, lo, "u_min"); }
    void set_u_max(const std::vector<float>& v) { put_u(v, hi, "u_max"); }
    void set_global_min(const std::vector<float>& v) { put(v, NX + NU_CTRL, N_GLOBAL, lo, "global_min", "N_GLOBAL"); }
    void set_global_max(const std::vector<float>& v) { put(v, NX + NU_CTRL, N_GLOBAL, hi, "global_max", "N_GLOBAL"); }
    void set_aux_min(const std::vector<float>& v) { put(v, NX + NU_CTRL + N_GLOBAL, N_AUX, lo, "aux_min", "N_AUX"); }
    void set_aux_max(const std::vector<float>& v) { put(v, NX + NU_CTRL + N_GLOBAL, N_AUX, hi, "aux_max", "N_AUX"); }

private:
    static void put(const std::vector<float>& v, int off, int n, float* dst, const char* what, const char* dim) {
        if ((int)v.size() != n)
            throw std::invalid_argument(std::string("[cuda_mpc] BoxParams::set_") + what + ": " + std::to_string(v.size()) +
                                        " values, expected " + dim + " = " + std::to_string(n));
        for (int i = 0; i < n; ++i) dst[off + i] = v[i];
    }
    static void put_u(const std::vector<float>& v, float* dst, const char* what) {
        const int sz = (int)v.size();
        if (sz != NU && sz != NU_CTRL) {
            throw std::invalid_argument(std::string("[cuda_mpc] BoxParams::set_") + what + ": " + std::to_string(sz) +
                                        " values, expected " +
                                        (NU_CTRL == NU ? ("NU = " + std::to_string(NU))
                                                       : ("NU_CTRL = " + std::to_string(NU_CTRL) + " or NU = " + std::to_string(NU))));
        }
        for (int i = 0; i < sz; ++i) dst[NX + i] = v[i];
    }
};

// Outcome of a solve (SolveStats::status)
enum class SolveStatus {
    Converged,      // the last SQP iteration's ADMM met exit_tol / rel_tol
    IterationLimit, // ADMM ran all admm_iterations (always so without a tolerance)
    NonFinite       // NaN or Inf in the solution: the returned input is u_prev, and the solver was reset
};

// ---- Multi-branch solves (num_branches = K > 1) ----

// Where a branch starts each solve from
enum class BranchSeed : int {
    ShiftBest      = 0, // the previous winner's plan, shifted by one step
    ShiftOwn       = 1, // its own previous plan, shifted by one step
    HoldState      = 2, // the current state and input, held over the horizon
    Zero           = 3, // zeros
    SeedTrajectory = 4  // the trajectory given by set_branch_seed_trajectory
};

struct BranchConfig {
    BranchSeed seed      = BranchSeed::ShiftOwn;
    float      rho_scale = 1.0f; // multiplies the ADMM penalty of this branch
};

// How the winner is picked. A branch is feasible if it keeps all four bounds (physical units).
struct BranchSelectorOptions {
    float switch_margin        = 0.02f; // a feasible incumbent is replaced only by a cost lower by this fraction
    float max_prim_rms         = 5e-2f; // RMS ADMM primal residual
    float max_dyn_defect       = 1e-1f; // |f_rk4(x_k, u_k) - x_{k+1}|
    float max_box_viol         = 1e-2f; // violation of the box bounds
    float max_cons_viol        = 5e-2f; // violation of the nonlinear constraints
    float infeasibility_weight = 1e5f;  // no feasible branch: lowest cost + weight * (sum of the four)
    int   sqp_grace            = 0;     // stop all branches this many SQP iterations after the incumbent has converged
                                        // (needs SolverOptions::sqp_tol > 0); -1: wait for every branch
};

// Score of one branch in the last solve
struct BranchMetrics {
    float cost            = 0.0f; // cost of the plan against the shared reference (infinite if the branch diverged)
    float primal_residual = 0.0f; // ADMM primal residual, as in SolveStats
    float prim_rms        = 0.0f;
    float dyn_defect      = 0.0f;
    float box_viol        = 0.0f;
    float cons_viol       = 0.0f;
    int   feasible        = 0;
    int   iters           = 0;    // ADMM iterations, all SQP iterations together
};

namespace detail {
// Start of a branch (besides the BranchSeed values) whose plan was just set: use that plan as it is
constexpr int BRANCH_GIVEN_PLAN = 5;

// The branch that carries the previous winner's plan in this solve
__device__ __forceinline__ int incumbent_branch(const int* starts, int best_branch) {
    return (starts[0] == (int)BranchSeed::ShiftBest) ? 0 : best_branch;
}

// BranchSelectorOptions::sqp_grace on the GPU: entries K + ... of d_sqp_done, after the K per-branch flags
struct SqpGrace {
    static constexpr int INCUMBENT = 0; // branch whose convergence starts the window (-1: none)
    static constexpr int WINDOW    = 1; // SQP iterations allowed after that
    static constexpr int DEADLINE  = 2; // last SQP iteration allowed
    // With a window of 0 the other branches also run no more ADMM iterations than the incumbent in any SQP iteration.
    // They check that against its published progress, so the result does not depend on timing.
    static constexpr int PROGRESS  = 3; // progress() of the incumbent
    static constexpr int STOP_ITER = 4; // ADMM iterations of the incumbent in the SQP iteration it has just finished
    static constexpr int SIZE      = 5;
    static constexpr int NONE      = 0x7fffffff;
    static constexpr int ITER_BITS = 20;
    __device__ static constexpr int progress(int sqp_idx, int iter) { return (sqp_idx << ITER_BITS) | iter; }
};
} // namespace detail

struct SolveStats {
    SolveStatus status = SolveStatus::IterationLimit;
    float primal_residual = 0.0f; // last SQP iteration, at the end of its ADMM
    float dual_residual   = 0.0f;
    int   iters_total = 0;
    float residual    = 0.0f;
    int   iters_sqp0  = 0;
    float res_sqp0    = 0.0f;
    float prim_sqp0   = 0.0f;
    float dual_sqp0   = 0.0f;
    int   iters_sqp1  = 0;
    float res_sqp1    = 0.0f;
    float prim_sqp1   = 0.0f;
    float dual_sqp1   = 0.0f;
    double solve_ms   = 0.0;
    int   admm_blocks = 0;
    int   stages_per_block = 0;
    bool  used_smem_cache  = false;
    int   sqp_iters_used   = 0;    // actual outer SQP iterations executed (<= sqp_iterations)
    float sqp_step         = 0.0f; // final outer SQP max relative-absolute step (0 if sqp_tol == 0)
    int   best_branch      = 0;    // winning branch index (0 when num_branches == 1)
};

// ============================================
//      CENTRAL FINITE-DIFFERENCE JACOBIAN HELPER
// ============================================
// Optional drop-in Jacobian for arbitrary user nonlinear models when analytical
// derivatives are not supplied. Evaluates central differences on GPU/CPU with
// zero dynamic allocation. Ju is written as NX x NU_JAC (NU_CTRL for block-diagonal
// dual models, NU otherwise), matching every caller of Model::jacobian.
template <typename Model>
__host__ __device__ inline void finite_diff_jacobian(
    const float* x, const float* u, float* Jx, float* Ju,
    const typename Model::Params& p, float eps = 1e-4f
) {
    using Traits = ModelTraits<Model>;
    constexpr int NX      = Traits::NX;
    constexpr int NU_J    = Traits::NU_JAC;
    float xp[NX], xm[NX], up[NU_J], um[NU_J], fp[NX], fm[NX];
    const float inv2e = 0.5f / eps;

    for (int i = 0; i < NX; ++i) { xp[i] = x[i]; xm[i] = x[i]; }
    for (int i = 0; i < NU_J; ++i) { up[i] = u[i]; um[i] = u[i]; }

    for (int j = 0; j < NX; ++j) {
        xp[j] = x[j] + eps;
        xm[j] = x[j] - eps;
        Model::dynamics(xp, u, fp, p);
        Model::dynamics(xm, u, fm, p);
        for (int r = 0; r < NX; ++r) Jx[r * NX + j] = (fp[r] - fm[r]) * inv2e;
        xp[j] = x[j];
        xm[j] = x[j];
    }
    for (int j = 0; j < NU_J; ++j) {
        up[j] = u[j] + eps;
        um[j] = u[j] - eps;
        Model::dynamics(x, up, fp, p);
        Model::dynamics(x, um, fm, p);
        for (int r = 0; r < NX; ++r) Ju[r * NU_J + j] = (fp[r] - fm[r]) * inv2e;
        up[j] = u[j];
        um[j] = u[j];
    }
}

// Warp-parallel central finite-difference Jacobian across all 32 lanes (bit-identical to finite_diff_jacobian).
// Each lane perturbs disjoint state/input columns c = lane, lane + 32, ... and writes its columns to Jx / Ju.
template <typename Model>
__device__ __forceinline__ void finite_diff_jacobian_warp(
    const float* x, const float* u, float* Jx, float* Ju,
    const typename Model::Params& p, int lane, float eps = 1e-4f
) {
    using Traits = ModelTraits<Model>;
    constexpr int NX   = Traits::NX;
    constexpr int NU_J = Traits::NU_JAC;
    constexpr int NTOT = NX + NU_J;
    const float inv2e = 0.5f / eps;

    for (int c = lane; c < NTOT; c += 32) {
        float fp[NX], fm[NX];
        if (c < NX) {
            float xb[NX];
            for (int i = 0; i < NX; ++i) xb[i] = x[i];
            xb[c] = x[c] + eps;
            Model::dynamics(xb, u, fp, p);
            xb[c] = x[c] - eps;
            Model::dynamics(xb, u, fm, p);
            for (int r = 0; r < NX; ++r) Jx[r * NX + c] = (fp[r] - fm[r]) * inv2e;
        } else {
            const int j = c - NX;
            float ub[NU_J];
            for (int i = 0; i < NU_J; ++i) ub[i] = u[i];
            ub[j] = u[j] + eps;
            Model::dynamics(x, ub, fp, p);
            ub[j] = u[j] - eps;
            Model::dynamics(x, ub, fm, p);
            for (int r = 0; r < NX; ++r) Ju[r * NU_J + j] = (fp[r] - fm[r]) * inv2e;
        }
    }
}

// ============================================
//      AUTOMATICALLY PLACED PASSIVE INPUTS (SLACKS / DUALS)
// ============================================
// Some constraints need extra stage variables of their own: the M + 1 slacks of an
// AffineSecondOrderConeSet<Model, M>, the 8 duals per obstacle of OBCAConstraint, the 3 duals per
// pair of MultiAgentCollisionConstraint. A constraint that wants them placed for it declares
//
//   static constexpr int AUX = <count>;                                 // 0 (or absent): none
//   template <typename LM, int OFF, int W> using Rebind = <same constraint on model LM, block at OFF,
//                                                          parameter rows W = the user's NX_BAR wide>;
//   __host__ static void aux_bounds(int k, float* lo, float* hi);      // optional, k in [0, AUX)
//   __host__ static void aux_guess(const float* w, const Params& p, float* aux); // optional: their values that fit
//                                                                      // a stage w of a plan the user gives (else 0)
//
// MPCSolver<Model, Constraint> then appends all of them to the model as passive inputs (no dynamics,
// zero cost, Wdu 0) and runs on the rebound constraint, while every user-facing array keeps the
// model's own size. With no such constraint nothing changes. See detail::Lift in solver.cuh.
namespace detail {
    template <typename C, typename = void> struct aux_of { static constexpr int value = 0; };
    template <typename C> struct aux_of<C, std::void_t<decltype(C::AUX)>> { static constexpr int value = C::AUX; };

    template <typename C, typename = void> struct has_aux_bounds : std::false_type {};
    template <typename C> struct has_aux_bounds<C, std::void_t<decltype(
        C::aux_bounds(0, static_cast<float*>(nullptr), static_cast<float*>(nullptr)))>> : std::true_type {};

    template <typename C>
    __host__ inline void aux_bounds_of(int k, float* lo, float* hi) {
        *lo = -1e7f; *hi = 1e7f;
        if constexpr (has_aux_bounds<C>::value) C::aux_bounds(k, lo, hi);
    }

    template <typename C, typename = void> struct has_aux_guess : std::false_type {};
    template <typename C> struct has_aux_guess<C, std::void_t<decltype(&C::aux_guess)>> : std::true_type {};

    template <typename C>
    __host__ inline void aux_guess_of(const float* w, const typename C::Params& p, float* aux) {
        if constexpr (has_aux_guess<C>::value && aux_of<C>::value > 0) C::aux_guess(w, p, aux);
    }

    template <typename...> inline constexpr bool always_false = false;

    template <typename C, typename LM, int OFF, int W, typename = void>
    struct rebind_of {
        static_assert(always_false<C>,
            "[cuda_mpc] this constraint has no Rebind alias, so it cannot be combined with constraints whose "
            "slacks/duals are placed automatically; add `template <typename LM, int OFF, int W> using Rebind = ...;` "
            "or place the other constraints' slacks/duals in the model yourself");
        using type = C;
    };
    template <typename C, typename LM, int OFF, int W>
    struct rebind_of<C, LM, OFF, W, std::void_t<typename C::template Rebind<LM, OFF, W>>> {
        using type = typename C::template Rebind<LM, OFF, W>;
    };

    template <typename T, typename = void> struct big_layout_set : std::false_type {};
    template <typename T> struct big_layout_set<T, std::void_t<decltype(T::BIG_LAYOUT)>> : std::true_type {};
    template <typename T, typename = void> struct smem_cache_set : std::false_type {};
    template <typename T> struct smem_cache_set<T, std::void_t<decltype(T::USE_SMEM_CACHE)>> : std::true_type {};
} // namespace detail

// Base with K passive inputs appended after its inputs. The base model's dynamics and Jacobian are
// used unchanged; its Ju columns are widened with zeros only where the Jacobian stride differs (LTI).
template <typename Base, int K>
struct WithPassiveInputs {
    using BT     = ModelTraits<Base>;
    using Params = typename BT::Params;
    static constexpr int  NX       = BT::NX;
    static constexpr int  NU_CTRL  = BT::NU_CTRL;
    static constexpr int  N_GLOBAL = BT::N_GLOBAL;
    static constexpr int  N_AUX    = BT::N_AUX;
    static constexpr int  NU       = BT::NU + K;
    static constexpr bool IS_LTI               = BT::IS_LTI;
    static constexpr bool EXACT_RK4_JACOBIAN   = BT::EXACT_RK4_JACOBIAN;
    static constexpr bool USE_PRECONDITIONING  = BT::USE_PRECONDITIONING;
    static constexpr bool HAS_STATE_PROJECTION = BT::HAS_STATE_PROJECTION;
    // Layout choices the base sets explicitly are kept; otherwise the usual defaults for the new size
    static constexpr bool BIG_LAYOUT     = detail::big_layout_set<Base>::value ? BT::BIG_LAYOUT : (NX + NU) > 64;
    static constexpr bool USE_SMEM_CACHE = detail::smem_cache_set<Base>::value ? BT::USE_SMEM_CACHE : !BIG_LAYOUT;

    static constexpr int NU_DYN_THIS = NU_CTRL + N_GLOBAL;
    static constexpr int NU_JAC_BASE = BT::NU_JAC;
    static constexpr int NU_JAC_THIS = (NU_DYN_THIS < NU && !IS_LTI) ? NU_DYN_THIS : NU;
    static constexpr bool FINITE_DIFF_JACOBIAN = BT::FINITE_DIFF_JACOBIAN && (NU_JAC_BASE == NU_JAC_THIS);

    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params& p) {
        Base::dynamics(x, u, dx, p);
    }
    __host__ __device__ static void jacobian(const float* x, const float* u, float* Jx, float* Ju, const Params& p) {
        if constexpr (NU_JAC_BASE == NU_JAC_THIS) {
            Base::jacobian(x, u, Jx, Ju, p);
        } else {
            float Jb[NX * NU_JAC_BASE] = {}; // Jacobians may write only their non-zeros
            Base::jacobian(x, u, Jx, Jb, p);
            for (int r = 0; r < NX; ++r)
                for (int c = 0; c < NU_JAC_THIS; ++c)
                    Ju[r * NU_JAC_THIS + c] = (c < NU_JAC_BASE) ? Jb[r * NU_JAC_BASE + c] : 0.0f;
        }
    }
    // Only for a base whose dynamics are shared by a warp
    template <typename B = Base, std::enable_if_t<ModelTraits<B>::HAS_WARP_DYNAMICS, int> = 0>
    __device__ static void dynamics_warp(const float* x, const float* u, float* dx, const Params& p, int lane) {
        B::dynamics_warp(x, u, dx, p, lane);
    }
    template <typename B = Base, std::enable_if_t<ModelTraits<B>::HAS_WARP_DYNAMICS && ModelTraits<B>::HAS_WARP_JACOBIAN &&
                                                  NU_JAC_BASE == NU_JAC_THIS, int> = 0>
    __device__ static void jacobian_warp(const float* x, const float* u, float* Jx, float* Ju, const Params& p, int lane) {
        B::jacobian_warp(x, u, Jx, Ju, p, lane);
    }
    template <typename B = Base>
    __host__ __device__ static void project_state(float* x, const Params& p) { B::project_state(x, p); }
    template <typename B = Base>
    __host__ __device__ static void project_jacobian(const float* x, float* P, const Params& p) { B::project_jacobian(x, P, p); }
};

} // namespace cuda_mpc

