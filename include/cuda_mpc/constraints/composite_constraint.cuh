// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/Robora-Lab/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
// B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
// arXiv:2608.03051, 2026.
//
// CompositeConstraint: any list of constraints combined into one. Each member lives in its own header of
// this folder, and the slacks and duals of all members are placed automatically.

#pragma once

#include <tuple>

#include "../common.cuh"
#include "../linalg.cuh"

namespace cuda_mpc {

// ============================================
//      COMPOSITE CONSTRAINT COMBINATOR
// ============================================
// Composes ANY list of constraint policies, or custom user structs, into a single zero-overhead
// consensus ADMM constraint policy:
//   box_constraint.cuh                BoxSet                         x_min <= x <= x_max
//   linear_inequality_constraint.cuh  LinearInequalitySet            A x <= b
//   affine_equality_constraint.cuh    AffineEqualitySet              C x = d
//   l2_ball_constraint.cuh            L2BallSet                      ||x[IDX...] - center||_2 <= radius
//   second_order_cone_constraint.cuh  SecondOrderConeSet             ||x[IX...]||_2 <= slope * (x[IZ] - offset)
//                                     AffineSecondOrderConeSet       ||A x + b||_2 <= c^T x + d
//   nonlinear_constraint.cuh          NonlinearInequalitySet         g(x) <= 0
//                                     NonlinearEqualitySet           g(x) = 0
//   complementarity_constraint.cuh    ComplementaritySet and others  0 <= a perp b >= 0, mode switches
//   obca_constraint.cuh               OBCAConstraint                 distance to rectangles and boxes (2D, 3D)
//   swarm_constraint.cuh              MultiAgentCollisionConstraint  distance between agents
//
// Each member has the consensus copies (COPIES) it needs to be projected on its own under the ADMM metric
// R = diag(RhoVec), in scaled coordinates w = E * x_phys.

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

    template <typename P>
    __device__ static float violation(const float*, const P&, unsigned) { return 0.0f; }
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

    template <typename P>
    __device__ static float violation(const float* w, const P& p, unsigned mask) {
        const float v = ((mask >> Idx) & 1u) ? constraint_violation<Head>(w, p.template get<Idx>()) : 0.0f;
        return fmaxf(v, Next::violation(w, p, mask));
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
    __host__ static void aux_guess(const float* w, const Params& p, float* aux) {
        aux_guess_each(w, p, aux, std::make_index_sequence<sizeof...(Cs)>{});
    }
    template <size_t... I>
    __host__ static void aux_guess_each(const float* w, const Params& p, float* aux, std::index_sequence<I...>) {
        ((detail::aux_guess_of<Cs>(w, p.template get<(int)I>(), aux), aux += detail::aux_of<Cs>::value), ...);
    }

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

    // Largest violation over the listed constraints that are on in mask
    __device__ static float violation(const float* w, const Params& p, unsigned mask = ~0u) {
        return Impl::violation(w, p, mask);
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
