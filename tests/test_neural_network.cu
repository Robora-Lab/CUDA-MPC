// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/Robora-Lab/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
// B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
// arXiv:2608.03051, 2026.
//
// Tests: TinyMLP gives the values and slopes of the same network computed in double precision, by one thread and by a warp, for
// several sizes and activations, with weights from the CPU and from the GPU.

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

#include <cuda_mpc/cuda_mpc.cuh>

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

// ---- The network alone ----

template <typename Net>
__global__ void network_kernel(const float* __restrict__ weights, const float* __restrict__ x, float* __restrict__ out) {
    constexpr int IN = Net::IN, OUT = Net::OUT;
    __shared__ float J[OUT * IN];
    const int lane = threadIdx.x;
    float y[OUT];
    Net::jacobian_warp(weights, x, y, lane, [&](int o, int i, float v) { J[o * IN + i] = v; });
    __syncwarp();
    if (lane == 31) { // any lane has y
        for (int o = 0; o < OUT; ++o) out[o] = y[o];
        for (int i = 0; i < OUT * IN; ++i) out[OUT + i] = J[i];
    }
    Net::eval_warp(weights, x, y, lane);
    if (lane == 7) for (int o = 0; o < OUT; ++o) out[OUT + OUT * IN + o] = y[o];
    if (lane == 0) {
        float* const o1 = out + 2 * OUT + OUT * IN;
        float J1[OUT * IN];
        Net::jacobian(weights, x, y, J1);
        for (int o = 0; o < OUT; ++o) o1[o] = y[o];
        for (int i = 0; i < OUT * IN; ++i) o1[OUT + i] = J1[i];
        Net::eval(weights, x, y);
        for (int o = 0; o < OUT; ++o) o1[OUT + OUT * IN + o] = y[o];
    }
}

// y, dy/dx and y again, in double precision, from the weights in the order of PyTorch
template <int IN, int H, int L, int OUT, Activation A>
static std::vector<double> reference(const std::vector<float>& w, const std::vector<float>& x) {
    std::vector<double> h(x.begin(), x.end()), J((size_t)IN * IN, 0.0); // J = dh/dx
    for (int i = 0; i < IN; ++i) J[i * IN + i] = 1.0;
    const float* p = w.data();
    for (int l = 0; l <= L; ++l) {
        const int n = (int)h.size(), m = (l < L) ? H : OUT;
        std::vector<double> z(m), Jz((size_t)m * IN, 0.0);
        for (int r = 0; r < m; ++r) {
            z[r] = p[m * n + r];
            for (int c = 0; c < n; ++c) {
                z[r] += (double)p[r * n + c] * h[c];
                for (int i = 0; i < IN; ++i) Jz[r * IN + i] += (double)p[r * n + c] * J[c * IN + i];
            }
            if (l == L) continue;
            const double v = z[r], s = 1.0 / (1.0 + std::exp(-v));
            const double d = A == Activation::Tanh ? 1.0 - std::tanh(v) * std::tanh(v) : A == Activation::SiLU ? s + v * s * (1.0 - s) : v > 0 ? 1.0 : std::exp(v);
            z[r] = A == Activation::Tanh ? std::tanh(v) : A == Activation::SiLU ? v * s : v > 0 ? v : std::exp(v) - 1.0;
            for (int i = 0; i < IN; ++i) Jz[r * IN + i] *= d;
        }
        p += m * n + m;
        h = z; J = Jz;
    }
    std::vector<double> out(h);
    out.insert(out.end(), J.begin(), J.end());
    out.insert(out.end(), h.begin(), h.end());
    return out;
}

template <int IN, int H, int L, int OUT, Activation A>
static void check_network() {
    using Net = TinyMLP<IN, H, L, OUT, A>;
    const auto w = random_weights(Net::NUM_WEIGHTS, 10 * IN + H + L, 2.0f / std::sqrt((float)H));
    const auto x = random_weights(IN, 3, 1.5f);
    NetworkWeights<Net> from_cpu(w), from_gpu;
    Gpu<float> dw(w), dx(x);
    from_gpu.update(dw.p);
    double worst = 0.0, size = 0.0;
    const auto ref = reference<IN, H, L, OUT, A>(w, x);
    for (const auto* weights : {&from_cpu, &from_gpu}) {
        Gpu<float> out(2 * ref.size());
        network_kernel<Net><<<1, 32>>>(weights->data(), dx.p, out.p);
        const auto got = out.get();
        for (size_t i = 0; i < got.size(); ++i) {
            const double r = ref[i % ref.size()], e = std::fabs(got[i] - r);
            worst = e <= worst ? worst : e; // NaN counts as an error
            size = std::max(size, std::fabs(r));
        }
    }
    CHECK(worst < 2e-6 * (1.0 + size) * L * 4, "network %d-%dx%d-%d: error %g for values up to %g", IN, H, L, OUT, worst, size);
    std::printf("[neural] network %2d-%dx%2d-%2d: largest error %.1e\n", IN, L, H, OUT, worst);
}

int main() {
    check_network<3, 16, 2, 1, Activation::Tanh>();
    check_network<12, 64, 2, 1, Activation::Tanh>();
    check_network<17, 64, 3, 13, Activation::ELU>();
    check_network<5, 24, 1, 2, Activation::SiLU>();
    check_network<37, 45, 2, 5, Activation::SiLU>();


    bool thrown = false;
    try { NetworkWeights<TinyMLP<8, 64, 2, 1>> w(std::vector<float>(3)); } catch (const std::invalid_argument&) { thrown = true; }
    CHECK(thrown, "wrong number of weights accepted");

    std::printf(g_fail ? "NEURAL_NETWORK_TEST FAIL (%d)\n" : "NEURAL_NETWORK_TEST PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
