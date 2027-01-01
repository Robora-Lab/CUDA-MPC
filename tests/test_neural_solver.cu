// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/Robora-Lab/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
// B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
// arXiv:2608.03051, 2026.
//
// Tests: a solver with a NeuralCost, NeuralInequalitySet or NeuralDynamics finds the same plan as one that is given the same
// functions by hand, for small and large models, several branches and hidden slacks, and new weights (update_weights) act at
// once, as in a new solver. PART 1: costs, PART 2: constraints and dynamics.

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include <cuda_mpc/cuda_mpc.cuh>

#ifndef PART
#define PART 1
#endif

using namespace cuda_mpc;
static int g_fail = 0;
#define CHECK(cond, ...) do { if (!(cond)) { std::printf("FAIL: " __VA_ARGS__); std::printf("\n"); ++g_fail; } } while (0)

template <typename T>
struct Gpu {
    T* p = nullptr;
    size_t n;
    explicit Gpu(size_t n_) : n(n_) { cudaMalloc(&p, n * sizeof(T)); cudaMemset(p, 0xFF, n * sizeof(T)); }
    explicit Gpu(const std::vector<T>& v) : Gpu(v.size()) { cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice); }
    ~Gpu() { cudaFree(p); }
    Gpu(const Gpu&) = delete;
    std::vector<T> get() const { std::vector<T> v(n); cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost); return v; }
};

static std::vector<float> random_weights(int n, int seed, float size) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(-size, size);
    std::vector<float> w(n);
    for (float& v : w) v = dist(gen);
    return w;
}

// ---- In a solver ----

template <int D, typename Self>
struct PointMass { // positions and velocities in D dimensions, with drag
    static constexpr int NX = 2 * D, NU = D;
    struct Params { float drag = 0.1f; };
    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params& p) {
        for (int i = 0; i < D; ++i) { dx[i] = x[D + i]; dx[D + i] = u[i] - p.drag * x[D + i]; }
    }
    __host__ __device__ static void jacobian(const float*, const float*, float* Jx, float* Ju, const Params& p) {
        for (int i = 0; i < NX * NX; ++i) Jx[i] = 0.0f;
        for (int i = 0; i < NX * NU; ++i) Ju[i] = 0.0f;
        for (int i = 0; i < D; ++i) { Jx[i * NX + D + i] = 1.0f; Jx[(D + i) * NX + D + i] = -p.drag; Ju[(D + i) * NU + i] = 1.0f; }
    }
};
struct Small : PointMass<2, Small> {};  // NX + NU = 6: one thread per node
struct Large : PointMass<4, Large> {};  // 12: one warp per node
struct LargeExact : PointMass<4, LargeExact> { static constexpr bool EXACT_RK4_JACOBIAN = true; };
struct LargeProjected : PointMass<4, LargeProjected> { // slower by 2 % after every step
    static constexpr bool HAS_STATE_PROJECTION = true;
    template <typename P> __host__ __device__ static void project_state(float* x, const P&) { for (int i = 4; i < 8; ++i) x[i] *= 0.98f; }
    template <typename P> __host__ __device__ static void project_jacobian(const float*, float* J, const P&) {
        for (int i = 0; i < 64; ++i) J[i] = (i % 9 != 0) ? 0.0f : (i < 32) ? 1.0f : 0.98f;
    }
};

// The same functions written by hand, for the ordinary policies
template <typename Net>
struct ByHandCost {
    struct Params { const float* weights = nullptr; float scale = 1, reg = 0; };
    __host__ __device__ static float eval(const float* w, const Params& p) { float y; Net::eval(p.weights, w, &y); return p.scale * y; }
    __host__ __device__ static void gradient(const float* w, const Params& p, float* g) {
        float y;
        Net::jacobian(p.weights, w, &y, g);
        for (int i = 0; i < Net::IN; ++i) g[i] *= p.scale;
    }
    __host__ __device__ static float reg(const Params& p) { return p.reg; }
};
template <typename Net>
struct ByHandDistance {
    static constexpr int ROWS = 1;
    struct Params { const float* weights = nullptr; float margin = 0; };
    __host__ __device__ static void eval(const float* w, const Params& p, float* g) { float y; Net::eval(p.weights, w, &y); g[0] = p.margin - y; }
    __host__ __device__ static void jacobian(const float* w, const Params& p, float* J) {
        float y;
        Net::jacobian(p.weights, w, &y, J);
        for (int i = 0; i < Net::IN; ++i) J[i] = -J[i];
    }
};
template <typename Base, typename Net>
struct ByHandDynamics : Base { // the network's output is added to the last states
    static constexpr int NX = Base::NX, NU = Base::NU;
    struct Params { typename Base::Params base; const float* weights = nullptr; };
    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params& p) {
        Base::dynamics(x, u, dx, p.base);
#ifdef __CUDA_ARCH__
        float w[NX + NU], d[Net::OUT];
        for (int i = 0; i < NX + NU; ++i) w[i] = i < NX ? x[i] : u[i - NX];
        Net::eval(p.weights, w, d);
        for (int r = 0; r < Net::OUT; ++r) dx[NX - Net::OUT + r] += d[r];
#endif
    }
    __host__ __device__ static void jacobian(const float* x, const float* u, float* Jx, float* Ju, const Params& p) {
        cuda_mpc::finite_diff_jacobian<ByHandDynamics>(x, u, Jx, Ju, p, 1e-2f);
    }
};

template <typename S>
static void setup(S& s) {
    SolverOptions o;
    o.dt = 0.05f; o.sqp_iterations = 6; o.admm_iterations = 300; o.rho = 10.0f;
    s.set_options(o);
    s.set_cost({std::vector<float>(S::NX, 4.0f), std::vector<float>(S::NU_CTRL, 0.3f), {}, {}});
    s.set_reference(std::vector<float>(S::NX, 0.0f));
}

template <typename S>
static std::vector<float> plan_of(S& s, int seed) {
    std::vector<float> x(S::NX, 0.0f), u(S::NU_CTRL, 0.0f);
    for (int i = 0; i < S::NX / 2; ++i) x[i] = 1.5f - 0.4f * i + 0.1f * seed;
    for (int k = 0; k < 3; ++k) s.solve(x, u);
    const float* p = s.predicted_trajectory();
    return std::vector<float>(p, p + (s.horizon() + 1) * S::NX_BAR);
}

static float difference(const std::vector<float>& a, const std::vector<float>& b) {
    float d = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) { const float e = std::fabs(a[i] - b[i]); d = e <= d ? d : e; }
    return d;
}

// Set the same weights in both, compare, then change them. weights(s) sets the pointer of a solver.
template <typename Net, typename Neural, typename ByHand, typename A, typename B, typename C>
static void compare(const char* name, int K, A&& neural_params, B&& by_hand_params, C&& prepare, float tol, float size = 0.4f) {
    const int N = 30;
    NetworkWeights<Net> wa, wb;
    Neural a(N, K);
    ByHand b(N, K);
    setup(a); setup(b);
    prepare(a); prepare(b);
    neural_params(a, wa.data());
    by_hand_params(b, wb.data());
    std::vector<float> last;
    for (int k = 0; k < 3; ++k) {
        const auto w = random_weights(Net::NUM_WEIGHTS, 77 + k, size);
        Gpu<float> d(w);
        a.update_weights(wa, d.p);
        cudaMemsetAsync(d.p, 0xFF, d.n * sizeof(float), nullptr); // the array is free again
        wb.update(w);
        const auto pa = plan_of(a, k), pb = plan_of(b, k);
        CHECK(difference(pa, pb) < tol, "%s: plan differs by %g with weights %d", name, difference(pa, pb), k);
        CHECK(k == 0 || difference(pa, last) > 0.05f, "%s: the weights have no effect", name);
        if (k == 2) {
            NetworkWeights<Net> wn(w);
            Neural fresh(N, K);
            setup(fresh); prepare(fresh);
            neural_params(fresh, wn.data());
            a.reset();
            const auto p1 = plan_of(a, k), p2 = plan_of(fresh, k);
            CHECK(std::memcmp(p1.data(), p2.data(), p1.size() * sizeof(float)) == 0, "%s: new weights differ from a new solver", name);
            std::printf("[neural] %s: as by hand (largest difference %.1e)\n", name, difference(pa, pb));
        }
        last = pa;
    }
}

int main() {
    using Net8 = TinyMLP<8, 64, 2, 1, Activation::SiLU>;
    auto nothing = [](auto&) {};
#if PART == 1
    auto cost = [](auto& s, const float* w) { s.set_cost_params({w, 3.0f, 2.0f}); };
    {
        using Net = TinyMLP<4, 32, 2, 1>;
        using C = NeuralCost<Small, Net>;
        using H = ScalarNonlinearCost<Small, ByHandCost<Net>>;
        compare<Net, MPCSolver<Small, BoxConstraint<Small>, false, C>, MPCSolver<Small, BoxConstraint<Small>, false, H>>("cost, small model", 1, cost, cost, nothing, 1e-4f);
        compare<Net, MPCSolver<Small, BoxConstraint<Small>, true, C>, MPCSolver<Small, BoxConstraint<Small>, true, H>>("cost, 2 branches", 2, cost, cost, nothing, 1e-4f);
    }
    {
        using C = NeuralCost<Large, Net8>;
        using H = ScalarNonlinearCost<Large, ByHandCost<Net8>>;
        compare<Net8, MPCSolver<Large, BoxConstraint<Large>, false, C>, MPCSolver<Large, BoxConstraint<Large>, false, H>>("cost, large model", 1, cost, cost, nothing, 2e-4f, 0.2f);

        using Cone = CompositeConstraint<Large, BoxSet<Large>, AffineSecondOrderConeSet<Large, 2>>; // 3 hidden slacks
        auto cone = [](auto& s) {
            typename Cone::Params cp{};
            cp.template get<1>().set_A_row(0, {1, 0, 0, 0}, 0.0f); cp.template get<1>().set_A_row(1, {0, 1, 0, 0}, 0.0f);
            cp.template get<1>().set_c({0, 0, 0, 0}, 3.0f);
            s.set_constraint_params(cp);
        };
        compare<Net8, MPCSolver<Large, Cone, false, C>, MPCSolver<Large, Cone, false, H>>("cost, hidden slacks", 1, cost, cost, cone, 1e-3f, 0.2f);
    }
#else
    {
        using G = NeuralInequalitySet<Large, Net8>;
        using H = NonlinearInequalitySet<Large, ByHandDistance<Net8>>;
        auto params = [](auto& s, const float* w) {
            typename std::decay_t<decltype(s)>::ConstraintParams p{};
            p.weights = w; p.margin = -0.3f;
            s.set_constraint_params(p);
        };
        compare<Net8, MPCSolver<Large, G>, MPCSolver<Large, H>>("constraint", 1, params, params, nothing, 1e-3f, 0.2f);
        using GC = CompositeConstraint<Large, BoxSet<Large>, G>;
        using HC = CompositeConstraint<Large, BoxSet<Large>, H>;
        auto in_list = [](auto& s, const float* w) {
            typename std::decay_t<decltype(s)>::ConstraintParams p{};
            p.template get<0>().set_u_min({-3, -3, -3, -3}); p.template get<0>().set_u_max({3, 3, 3, 3});
            p.template get<1>().weights = w; p.template get<1>().margin = -0.3f;
            s.set_constraint_params(p);
        };
        compare<Net8, MPCSolver<Large, GC, true>, MPCSolver<Large, HC, true>>("constraint in a list, 2 branches", 2, in_list, in_list, nothing, 1e-3f, 0.2f);
    }
    auto model = [](auto& s, const float* w) { typename std::decay_t<decltype(s)>::ModelParams p{}; p.weights = w; s.set_model_params(p); };
    {
        using Net = TinyMLP<6, 32, 2, 2>;
        using M = NeuralDynamics<Small, Net, Entries<2, 3>>;
        using H = ByHandDynamics<Small, Net>;
        compare<Net, MPCSolver<M>, MPCSolver<H>>("dynamics, small model", 1, model, model, nothing, 5e-3f);
    }
    {
        using Net = TinyMLP<12, 32, 2, 4>;
        using M = NeuralDynamics<Large, Net, Entries<4, 5, 6, 7>>;
        using H = ByHandDynamics<Large, Net>;
        compare<Net, MPCSolver<M>, MPCSolver<H>>("dynamics, large model", 1, model, model, nothing, 5e-3f);

        using E  = NeuralDynamics<LargeExact, Net, Entries<4, 5, 6, 7>>;
        using EH = ByHandDynamics<LargeExact, Net>;
        compare<Net, MPCSolver<E>, MPCSolver<EH>>("dynamics, exact RK4 slopes", 1, model, model, nothing, 5e-3f);
        using P  = NeuralDynamics<LargeProjected, Net, Entries<4, 5, 6, 7>>;
        using PH = ByHandDynamics<LargeProjected, Net>;
        compare<Net, MPCSolver<P>, MPCSolver<PH>>("dynamics, state projection", 1, model, model, nothing, 5e-3f);

        auto cone = [](auto& s) {
            typename std::decay_t<decltype(s)>::ConstraintParams cp{};
            cp.template get<1>().set_A_row(0, {1, 0, 0, 0}, 0.0f); cp.template get<1>().set_A_row(1, {0, 1, 0, 0}, 0.0f);
            cp.template get<1>().set_c({0, 0, 0, 0}, 3.0f);
            s.set_constraint_params(cp);
        };
        using MC = CompositeConstraint<M, BoxSet<M>, AffineSecondOrderConeSet<M, 2>>;
        using HC = CompositeConstraint<H, BoxSet<H>, AffineSecondOrderConeSet<H, 2>>;
        compare<Net, MPCSolver<M, MC>, MPCSolver<H, HC>>("dynamics, hidden slacks", 1, model, model, cone, 5e-3f);
    }

#endif
    std::printf(g_fail ? "NEURAL_SOLVER_TEST FAIL (%d)\n" : "NEURAL_SOLVER_TEST PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
