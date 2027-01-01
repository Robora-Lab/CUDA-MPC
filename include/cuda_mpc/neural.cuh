// CUDA MPC: A GPU-Native Solver for Model Predictive Control
// https://github.com/Robora-Lab/CUDA-MPC
// Copyright (c) 2026 Babak Akbari and Melissa Greeff
// Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
// B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
// arXiv:2608.03051, 2026.
//
// Small neural networks inside the solver, whose weights can change at any time: a learned cost (NeuralCost), constraint
// (NeuralInequalitySet) or part of the dynamics (NeuralDynamics).
//
//   using Critic = cuda_mpc::TinyMLP<4, 64, 2, 1>;             // 4 inputs, 2 hidden layers of 64, 1 output
//   using Cost   = cuda_mpc::NeuralCost<Model, Critic>;        // V(x) as a cost
//   cuda_mpc::NetworkWeights<Critic> weights(numbers);         // in GPU memory, in the order of PyTorch
//   cuda_mpc::MPCSolver<Model, Constraint, false, Cost> solver(N);
//   solver.set_cost_params({weights.data()});
//   solver.update_weights(weights, d_numbers, stream);         // new weights from GPU memory: nothing is compiled or recorded again
//
// The network is evaluated once per SQP iteration, with its exact derivatives, where the cost, the constraint or the dynamics
// are linearized. The ADMM iterations do not see it.

#pragma once

#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "common.cuh"
#include "cost.cuh"
#include "constraints/nonlinear_constraint.cuh"

namespace cuda_mpc {

enum class Activation { Tanh, SiLU, ELU };

// y = W_out a(W_L ... a(W_1 x + b_1) ... + b_L) + b_out with LAYERS hidden layers of HIDDEN values.
//
// The _warp functions are run by all 32 lanes of a warp together: lane i holds entries i, i + 32, ... of every layer in
// registers, and passes them on with warp shuffles, so they need no memory. The weights of a layer are stored twice, for the
// pass forwards and, transposed, for the one backwards, in groups of four: each lane reads four weights at a time (float4),
// next to those of the other lanes.
template <int IN_, int HIDDEN_, int LAYERS_, int OUT_, Activation ACT = Activation::Tanh>
struct TinyMLP {
    static constexpr int IN = IN_, HIDDEN = HIDDEN_, LAYERS = LAYERS_, OUT = OUT_;
    static_assert(IN >= 1 && HIDDEN >= 1 && LAYERS >= 1 && OUT >= 1, "TinyMLP: every size must be at least 1");

    // The weights as PyTorch orders them: for every layer W (row by row), then b
    static constexpr int NUM_WEIGHTS = (IN + 1) * HIDDEN + (LAYERS - 1) * (HIDDEN + 1) * HIDDEN + (HIDDEN + 1) * OUT;

    static constexpr int pad4(int n) { return (n + 3) & ~3; }
    static constexpr int inputs(int l) { return l == 0 ? IN : HIDDEN; }
    // Where the parts of hidden layer l begin: W in groups of four columns, b, W^T in the same way
    static constexpr int layer(int l) {
        return l == 0 ? 0 : HIDDEN * pad4(IN) + (IN + 1) * pad4(HIDDEN) + (l - 1) * (2 * HIDDEN + 1) * pad4(HIDDEN);
    }
    static constexpr int bias(int l) { return layer(l) + HIDDEN * pad4(inputs(l)); }
    static constexpr int transposed(int l) { return bias(l) + pad4(HIDDEN); }
    static constexpr int OUT_W  = layer(LAYERS);             // row by row
    static constexpr int OUT_B  = OUT_W + pad4(OUT * HIDDEN);
    static constexpr int STORED = OUT_B + pad4(OUT);         // floats in GPU memory
    // Entry (r, c) of a matrix with R rows in groups of four columns
    __host__ __device__ static constexpr int grouped(int r, int c, int R) { return ((c >> 2) * R + r) * 4 + (c & 3); }

    // One of the numbers in the order of PyTorch, where it is stored. Returns how many places (to[0], to[1])
    __host__ __device__ static int places(int i, int* to) {
        for (int l = 0; l < LAYERS; ++l) {
            const int n = inputs(l);
            if (i < HIDDEN * n) {
                const int r = i / n, c = i % n;
                to[0] = layer(l) + grouped(r, c, HIDDEN);
                to[1] = transposed(l) + grouped(c, r, n);
                return 2;
            }
            i -= HIDDEN * n;
            if (i < HIDDEN) { to[0] = bias(l) + i; return 1; }
            i -= HIDDEN;
        }
        to[0] = (i < OUT * HIDDEN) ? OUT_W + i : OUT_B + i - OUT * HIDDEN;
        return 1;
    }

    // a(z), and its slope in d
    __host__ __device__ __forceinline__ static float activate(float z, float* d) {
        if constexpr (ACT == Activation::Tanh) {
            const float r = 2.0f / (1.0f + expf(2.0f * z)); // no branches, unlike tanhf; the error is as small (1e-7)
            *d = r * (2.0f - r);
            return 1.0f - r;
        } else if constexpr (ACT == Activation::SiLU) {
            const float s = 1.0f / (1.0f + expf(-z));
            *d = s * (1.0f + z * (1.0f - s));
            return z * s;
        } else {
            const float e = expf(fminf(z, 0.0f));
            *d = e;                          // 1 for z >= 0
            return fmaxf(z, 0.0f) + e - 1.0f;
        }
    }

    // ---- By one thread ----

    __host__ __device__ static void eval(const float* weights, const float* x, float* y) {
        alignas(16) float h[pad4(HIDDEN)];
        forward(weights, x, h, nullptr);
        for (int o = 0; o < OUT; ++o) y[o] = output(weights, h, o);
    }

    // y and J = dy/dx, OUT x IN row by row
    __host__ __device__ static void jacobian(const float* weights, const float* x, float* y, float* J) {
        alignas(16) float h[pad4(HIDDEN)], g[pad4(HIDDEN)];
        float d[LAYERS * HIDDEN], t[HIDDEN];
        forward(weights, x, h, d);
        for (int i = HIDDEN; i < pad4(HIDDEN); ++i) g[i] = 0.0f;
        for (int o = 0; o < OUT; ++o) {
            y[o] = output(weights, h, o);
            for (int i = 0; i < HIDDEN; ++i) g[i] = weights[OUT_W + o * HIDDEN + i] * d[(LAYERS - 1) * HIDDEN + i];
            for (int l = LAYERS - 1; l > 0; --l) {
                product<HIDDEN, HIDDEN>(weights + transposed(l), g, t);
                for (int i = 0; i < HIDDEN; ++i) g[i] = t[i] * d[(l - 1) * HIDDEN + i];
            }
            product<IN, HIDDEN>(weights + transposed(0), g, J + o * IN);
        }
    }

    // ---- By the 32 lanes of a warp ----

    // y in every lane, from x, which every lane can read. put(o, i, dy_o/dx_i) is called once for every o and i, each by one lane.
    template <typename Put>
    __device__ __forceinline__ static void jacobian_warp(const float* weights, const float* x, float* y, int lane, Put&& put) {
        float h[PER_LANE], d[LAYERS][PER_LANE];
        forward_warp(weights, x, h, d, lane);
        for (int o = 0; o < OUT; ++o) {
            float g[PER_LANE], sum = 0.0f;
            #pragma unroll
            for (int s = 0; s < PER_LANE; ++s) {
                g[s] = 0.0f;
                if (lane + 32 * s < HIDDEN) {
                    const float w = weights[OUT_W + o * HIDDEN + lane + 32 * s];
                    sum += w * h[s];
                    g[s] = w * d[LAYERS - 1][s];
                }
            }
            y[o] = weights[OUT_B + o] + sum_over_lanes(sum);
            backward_warp<LAYERS - 1>(weights, g, d, lane, o, put);
        }
    }

    __device__ __forceinline__ static void eval_warp(const float* weights, const float* x, float* y, int lane) {
        float h[PER_LANE], d[LAYERS][PER_LANE];
        forward_warp(weights, x, h, d, lane);
        for (int o = 0; o < OUT; ++o) {
            float sum = 0.0f;
            #pragma unroll
            for (int s = 0; s < PER_LANE; ++s) {
                if (lane + 32 * s < HIDDEN) sum += weights[OUT_W + o * HIDDEN + lane + 32 * s] * h[s];
            }
            y[o] = weights[OUT_B + o] + sum_over_lanes(sum);
        }
    }

private:
    static constexpr int PER_LANE = (HIDDEN + 31) / 32;

    __host__ __device__ __forceinline__ static float output(const float* weights, const float* h, int o) {
        float y = weights[OUT_B + o];
        for (int i = 0; i < HIDDEN; ++i) y += weights[OUT_W + o * HIDDEN + i] * h[i];
        return y;
    }

    // y = A v for A with R rows and C columns in groups of four; v has pad4(C) values. Eight rows at a time: their sums do not
    // wait for each other, unlike the terms of one sum.
    template <int R, int C>
    __host__ __device__ __forceinline__ static void product(const float* A, const float* v, float* y) {
        int r = 0;
        for (; r + 8 <= R; r += 8) rows_times<R, C, 8>(A, r, v, y);
        if constexpr (R % 8 != 0) rows_times<R, C, R % 8>(A, r, v, y);
    }
    template <int R, int C, int ROWS>
    __host__ __device__ __forceinline__ static void rows_times(const float* A, int r, const float* v, float* y) {
        const float4* const a4 = reinterpret_cast<const float4*>(A) + r;
        const float4* const v4 = reinterpret_cast<const float4*>(v);
        float sum[ROWS] = {};
        #pragma unroll 2
        for (int c = 0; c < (C + 3) / 4; ++c) {
            float4 a[ROWS];
            const float4 q = v4[c];
            #pragma unroll
            for (int k = 0; k < ROWS; ++k) a[k] = a4[c * R + k];
            #pragma unroll
            for (int k = 0; k < ROWS; ++k) sum[k] += a[k].x * q.x;
            #pragma unroll
            for (int k = 0; k < ROWS; ++k) sum[k] += a[k].y * q.y;
            #pragma unroll
            for (int k = 0; k < ROWS; ++k) sum[k] += a[k].z * q.z;
            #pragma unroll
            for (int k = 0; k < ROWS; ++k) sum[k] += a[k].w * q.w;
        }
        #pragma unroll
        for (int k = 0; k < ROWS; ++k) y[r + k] = sum[k];
    }

    // d: null, or for the slopes of all activations
    __host__ __device__ __forceinline__ static void forward(const float* weights, const float* x, float* h, float* d) {
        alignas(16) float in[pad4(IN)] = {};
        alignas(16) float z[pad4(HIDDEN)];
        for (int i = 0; i < IN; ++i) in[i] = x[i];
        for (int i = HIDDEN; i < pad4(HIDDEN); ++i) h[i] = z[i] = 0.0f;
        float* out = (LAYERS % 2) ? h : z; // the last layer ends in h
        product<HIDDEN, IN>(weights, in, out);
        activate_layer(weights, 0, out, d);
        for (int l = 1; l < LAYERS; ++l) {
            float* const next = (out == h) ? z : h;
            product<HIDDEN, HIDDEN>(weights + layer(l), out, next);
            activate_layer(weights, l, next, d);
            out = next;
        }
    }
    __host__ __device__ __forceinline__ static void activate_layer(const float* weights, int l, float* z, float* d) {
        #pragma unroll 8
        for (int i = 0; i < HIDDEN; ++i) {
            float slope;
            z[i] = activate(weights[bias(l) + i] + z[i], &slope);
            if (d) d[l * HIDDEN + i] = slope;
        }
    }

    __device__ __forceinline__ static float sum_over_lanes(float v) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        return v;
    }

    // y += A v for A with R rows and C columns in groups of four. Lane i holds entries i, i + 32, ... of y and, unless every
    // lane has all of it (SHARED), of v.
    template <int R, int C, bool SHARED>
    __device__ __forceinline__ static void add_product_warp(const float* A, const float* v, float* y, int lane) {
        const float4* const a4 = reinterpret_cast<const float4*>(A);
        #pragma unroll
        for (int c = 0; c < C; c += 4) {
            float q[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (c + j >= C)   q[j] = 0.0f;
                else if (SHARED)  q[j] = v[c + j];
                else              q[j] = __shfl_sync(0xffffffffu, v[(c + j) >> 5], (c + j) & 31);
            }
            #pragma unroll
            for (int s = 0; s < (R + 31) / 32; ++s) {
                if (R % 32 == 0 || lane + 32 * s < R) {
                    const float4 a = a4[(c >> 2) * R + lane + 32 * s];
                    y[s] += a.x * q[0] + a.y * q[1] + a.z * q[2] + a.w * q[3];
                }
            }
        }
    }

    __device__ __forceinline__ static void forward_warp(const float* weights, const float* x, float* h, float (*d)[PER_LANE], int lane) {
        hidden_layer_warp<0>(weights, x, h, d, lane);
        if constexpr (LAYERS > 1) next_layers_warp<1>(weights, h, d, lane);
    }
    template <int L>
    __device__ __forceinline__ static void next_layers_warp(const float* weights, float* h, float (*d)[PER_LANE], int lane) {
        float next[PER_LANE];
        hidden_layer_warp<L>(weights, h, next, d, lane);
        #pragma unroll
        for (int s = 0; s < PER_LANE; ++s) h[s] = next[s];
        if constexpr (L + 1 < LAYERS) next_layers_warp<L + 1>(weights, h, d, lane);
    }
    template <int L>
    __device__ __forceinline__ static void hidden_layer_warp(const float* weights, const float* v, float* h, float (*d)[PER_LANE], int lane) {
        float z[PER_LANE];
        #pragma unroll
        for (int s = 0; s < PER_LANE; ++s) z[s] = (lane + 32 * s < HIDDEN) ? weights[bias(L) + lane + 32 * s] : 0.0f;
        add_product_warp<HIDDEN, inputs(L), L == 0>(weights + layer(L), v, z, lane);
        #pragma unroll
        for (int s = 0; s < PER_LANE; ++s) h[s] = activate(z[s], &d[L][s]);
    }

    // g: the slope of output o by what goes into the activations of layer L
    template <int L, typename Put>
    __device__ __forceinline__ static void backward_warp(const float* weights, float* g, const float (*d)[PER_LANE], int lane, int o, Put&& put) {
        if constexpr (L > 0) {
            float t[PER_LANE] = {};
            add_product_warp<HIDDEN, HIDDEN, false>(weights + transposed(L), g, t, lane);
            #pragma unroll
            for (int s = 0; s < PER_LANE; ++s) t[s] *= d[L - 1][s];
            backward_warp<L - 1>(weights, t, d, lane, o, put);
        } else {
            float t[(IN + 31) / 32] = {};
            add_product_warp<IN, HIDDEN, false>(weights + transposed(0), g, t, lane);
            #pragma unroll
            for (int s = 0; s < (IN + 31) / 32; ++s) if (lane + 32 * s < IN) put(o, lane + 32 * s, t[s]);
        }
    }
};

// Stores weights that come in the order of PyTorch, one thread per number
template <typename Net>
__global__ void store_weights_kernel(const float* __restrict__ src, float* __restrict__ dst) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Net::NUM_WEIGHTS) return;
    int to[2];
    const int n = Net::places(i, to);
    const float w = src[i];
    dst[to[0]] = w;
    if (n == 2) dst[to[1]] = w;
}

// The weights of a network in GPU memory, 0 at first. data() stays the same for good, so the parameters that hold it, and the
// solvers that were given them, need no update when the weights change.
template <typename Net>
class NetworkWeights {
public:
    NetworkWeights() {
        CUDA_MPC_CHECK(cudaMalloc(&d_stored_, Net::STORED * sizeof(float)));
        CUDA_MPC_CHECK(cudaMemset(d_stored_, 0, Net::STORED * sizeof(float)));
    }
    explicit NetworkWeights(const std::vector<float>& weights) : NetworkWeights() { update(weights); }
    ~NetworkWeights() { cudaFree(d_stored_); }
    NetworkWeights(const NetworkWeights&) = delete;
    NetworkWeights& operator=(const NetworkWeights&) = delete;

    const float* data() const { return d_stored_; }

    // NUM_WEIGHTS new weights from GPU memory, in order with the work in stream. While a solver may be running, use
    // solver.update_weights(weights, d_weights, stream), which puts them between two of its solves.
    void update(const float* d_weights, cudaStream_t stream = nullptr) {
        if (!d_weights) throw std::invalid_argument("[cuda_mpc] NetworkWeights: the array in GPU memory must not be null");
        store_weights_kernel<Net><<<(Net::NUM_WEIGHTS + 255) / 256, 256, 0, stream>>>(d_weights, d_stored_);
        CUDA_MPC_CHECK(cudaGetLastError());
    }
    // The same from CPU memory. Waits until they are stored
    void update(const std::vector<float>& weights) {
        if (weights.size() != (size_t)Net::NUM_WEIGHTS) {
            throw std::invalid_argument("[cuda_mpc] NetworkWeights: expected " + std::to_string(Net::NUM_WEIGHTS) +
                                        " weights, got " + std::to_string(weights.size()));
        }
        std::vector<float> stored((size_t)Net::STORED, 0.0f);
        for (int i = 0; i < Net::NUM_WEIGHTS; ++i) {
            int to[2];
            const int n = Net::places(i, to);
            for (int k = 0; k < n; ++k) stored[to[k]] = weights[i];
        }
        CUDA_MPC_CHECK(cudaMemcpy(d_stored_, stored.data(), stored.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

private:
    float* d_stored_ = nullptr;
};

// Which entries of the stage vector w = (x, u, ...), or which states, a network reads or adds to. Empty: the first ones.
template <int... I>
struct Entries {
    static constexpr int COUNT = (int)sizeof...(I);
    __host__ __device__ __forceinline__ static int at(int i) {
        if constexpr (COUNT == 0) return i;
        int k = 0, r = 0;
        ((r = (k++ == i) ? I : r), ...);
        return r;
    }
    template <int N, int LIMIT> // does it name N entries below LIMIT?
    static constexpr bool fits() { return (COUNT == 0) ? (N <= LIMIT) : (COUNT == N && (true && ... && (I >= 0 && I < LIMIT))); }
};

// ============================================
//      NEURAL COST
// ============================================
// scale * V(w) for a network V with one output, e.g. the critic (the value function) of a trained policy as a terminal cost:
// switch it off at the other nodes with set_stage_cost_mask. A reward is a cost with scale = -1. As for ScalarNonlinearCost,
// the slope is exact, and reg holds each SQP iteration near the previous plan without changing the solution.
struct NeuralCostParams {
    const float* weights = nullptr; // NetworkWeights<Net>::data()
    float scale = 1.0f, reg = 0.0f;
};

template <typename Model, typename Net, typename Inputs = Entries<>, int W = ModelTraits<Model>::NX_BAR>
struct NeuralCost {
    static_assert(Net::OUT == 1, "NeuralCost: the network must have one output");
    static_assert(Inputs::template fits<Net::IN, W>(), "NeuralCost: Inputs must name Net::IN entries of (x, u, glob, aux)");
    static constexpr bool HAS_NONLINEAR    = true;
    static constexpr int  NUM_TERMS        = 1;
    static constexpr int  WIDTH            = W;
    static constexpr int  WARP_SMEM_FLOATS = 0;
    static constexpr bool PREFERS_WARP     = true;

    using Params = NeuralCostParams;
    template <typename LM, int W2> using Rebind = NeuralCost<LM, Net, Inputs, W2>;

    __host__ __device__ static float eval(const float* w, const Params& p, unsigned mask = ~0u) {
        if ((mask & 1u) == 0u) return 0.0f;
        float in[Net::IN], y;
        for (int i = 0; i < Net::IN; ++i) in[i] = w[Inputs::at(i)];
        Net::eval(p.weights, in, &y);
        return p.scale * y;
    }

    __device__ static void accumulate_thread(const float* w_bar, const Params& p, unsigned mask, float* g, float* H, int stride_H) {
        if ((mask & 1u) == 0u) return;
        float in[Net::IN], y, J[Net::IN];
        for (int i = 0; i < Net::IN; ++i) in[i] = w_bar[Inputs::at(i)];
        Net::jacobian(p.weights, in, &y, J);
        for (int i = 0; i < Net::IN; ++i) g[Inputs::at(i)] += p.scale * J[i];
        for (int i = 0; i < W; ++i) H[i * stride_H + i] += fmaxf(0.0f, p.reg);
    }

    __device__ static void accumulate_warp(const float* w_bar, const Params& p, unsigned mask, float* g, float* H, int stride_H, float*, int lane) {
        if ((mask & 1u) == 0u) return;
        float in[Net::IN], y;
        #pragma unroll
        for (int i = 0; i < Net::IN; ++i) in[i] = w_bar[Inputs::at(i)];
        Net::jacobian_warp(p.weights, in, &y, lane, [&](int, int i, float v) { g[Inputs::at(i)] += p.scale * v; });
        for (int i = lane; i < W; i += 32) H[i * stride_H + i] += fmaxf(0.0f, p.reg);
        __syncwarp();
    }
};

// ============================================
//      NEURAL CONSTRAINT
// ============================================
// d(w) >= margin for every output of a network d, e.g. the learned distance to the obstacles. It is linearized once per SQP
// iteration, like NonlinearInequalitySet.
namespace detail {
struct ComputedParams { const float *g = nullptr, *J = nullptr; };
template <int ROWS_, int W>
struct ComputedRows { // values and slopes that were computed before, for NonlinearInequalitySet
    static constexpr int ROWS = ROWS_;
    using Params = ComputedParams;
    __device__ static void eval(const float*, const Params& p, float* g) { for (int r = 0; r < ROWS; ++r) g[r] = p.g[r]; }
    __device__ static void jacobian(const float*, const Params& p, float* J) { for (int i = 0; i < ROWS * W; ++i) J[i] = p.J[i]; }
};
} // namespace detail

struct NeuralConstraintParams : detail::ComputedParams {
    const float* weights = nullptr; // NetworkWeights<Net>::data()
    float margin = 0.0f;
};

template <typename Model, typename Net, typename Inputs = Entries<>, int W = ModelTraits<Model>::NX_BAR>
struct NeuralInequalitySet : NonlinearInequalitySet<Model, detail::ComputedRows<Net::OUT, W>, W> {
    using Base = NonlinearInequalitySet<Model, detail::ComputedRows<Net::OUT, W>, W>;
    static_assert(Inputs::template fits<Net::IN, W>(), "NeuralInequalitySet: Inputs must name Net::IN entries of (x, u, glob, aux)");
    static constexpr int ROWS = Net::OUT, NX_BAR = ModelTraits<Model>::NX_BAR;
    static constexpr bool USE_WARP_LINEARIZE   = true;
    static constexpr int  WARP_LIN_SMEM_FLOATS = Base::WARP_LIN_SMEM_FLOATS + ROWS + ROWS * W;

    using Params = NeuralConstraintParams;
    using SV     = SolverVectors<NX_BAR, ModelTraits<Model>::NU>;
    template <typename LM, int, int W2> using Rebind = NeuralInequalitySet<LM, Net, Inputs, W2>;

    // Largest violation at w (physical)
    __device__ static float violation(const float* w, const Params& p) {
        float in[Net::IN], d[ROWS], v = 0.0f;
        for (int i = 0; i < Net::IN; ++i) in[i] = w[Inputs::at(i)];
        Net::eval(p.weights, in, d);
        for (int r = 0; r < ROWS; ++r) v = fmaxf(v, p.margin - d[r]);
        return v;
    }

    __device__ static void linearize(int k, const float* w_bar, const float* w_prev, const SV* sv, const Params& p, float* data) {
        float in[Net::IN], d[ROWS], Jd[ROWS * Net::IN], J[ROWS * W] = {};
        for (int i = 0; i < Net::IN; ++i) in[i] = w_bar[Inputs::at(i)] * sv->EInvVec[Inputs::at(i)];
        Net::jacobian(p.weights, in, d, Jd);
        for (int r = 0; r < ROWS; ++r) {
            d[r] = p.margin - d[r];
            for (int i = 0; i < Net::IN; ++i) J[r * W + Inputs::at(i)] = -Jd[r * Net::IN + i];
        }
        Base::linearize(k, w_bar, w_prev, sv, {d, J}, data);
    }

    __device__ static void linearize_warp(int k, const float* w_bar, const float* w_prev, const SV* sv, const Params& p, float* data,
                                          float* scratch, int lane) {
        float* const g = scratch;
        float* const J = g + ROWS;
        float in[Net::IN], d[ROWS];
        #pragma unroll
        for (int i = 0; i < Net::IN; ++i) in[i] = w_bar[Inputs::at(i)] * sv->EInvVec[Inputs::at(i)];
        for (int i = lane; i < ROWS * W; i += 32) J[i] = 0.0f;
        __syncwarp();
        Net::jacobian_warp(p.weights, in, d, lane, [&](int r, int i, float v) { J[r * W + Inputs::at(i)] = -v; });
        for (int r = lane; r < ROWS; r += 32) g[r] = p.margin - d[r];
        __syncwarp();
        Base::linearize_warp(k, w_bar, w_prev, sv, {g, J}, data, J + ROWS * W, lane);
    }
};

// ============================================
//      NEURAL DYNAMICS
// ============================================
// dx/dt = f(x, u) + d(x, u): a model (Base) and a network that learned what it leaves out, e.g. friction or wind. Output r is
// added to dx[Outputs::at(r)]; the inputs are entries of (x, u, glob), the first ones by default.
// Its parameters are those of Base and weights. On the CPU (for SolverOptions::preconditioning) the network is left out.
template <typename P>
struct NeuralDynamicsParams : P { const float* weights = nullptr; };

template <typename Base, typename Net, typename Outputs = Entries<>, typename Inputs = Entries<>>
struct NeuralDynamics : Base {
    using BT = ModelTraits<Base>;
    static_assert(!BT::IS_LTI, "NeuralDynamics: the sum is not linear, so IS_LTI must be false");
    static_assert(Outputs::template fits<Net::OUT, BT::NX>(), "NeuralDynamics: Outputs must name Net::OUT states");
    static_assert(Inputs::template fits<Net::IN, BT::NX_PHYS>(), "NeuralDynamics: Inputs must name Net::IN entries of (x, u, glob)");
    static constexpr bool FINITE_DIFF_JACOBIAN = false;
    static constexpr int  NX = BT::NX, NU_JAC = BT::NU_JAC;

    using Params = NeuralDynamicsParams<typename BT::Params>;

    __host__ __device__ static void dynamics(const float* x, const float* u, float* dx, const Params& p) {
        Base::dynamics(x, u, dx, p);
#ifdef __CUDA_ARCH__
        float in[Net::IN], d[Net::OUT];
        read(x, u, in);
        Net::eval(p.weights, in, d);
        for (int r = 0; r < Net::OUT; ++r) dx[Outputs::at(r)] += d[r];
#endif
    }

    __host__ __device__ static void jacobian(const float* x, const float* u, float* Jx, float* Ju, const Params& p) {
        Base::jacobian(x, u, Jx, Ju, p);
#ifdef __CUDA_ARCH__
        float in[Net::IN], d[Net::OUT], J[Net::OUT * Net::IN];
        read(x, u, in);
        Net::jacobian(p.weights, in, d, J);
        for (int r = 0; r < Net::OUT; ++r)
            for (int i = 0; i < Net::IN; ++i) add(Jx, Ju, r, i, J[r * Net::IN + i]);
#endif
    }

    __device__ static void dynamics_warp(const float* x, const float* u, float* dx, const Params& p, int lane) {
        if constexpr (BT::HAS_WARP_DYNAMICS) Base::dynamics_warp(x, u, dx, p, lane);
        else if (lane == 0)                  Base::dynamics(x, u, dx, p);
        __syncwarp();
        float in[Net::IN], d[Net::OUT];
        read(x, u, in);
        Net::eval_warp(p.weights, in, d, lane);
        for (int r = lane; r < Net::OUT; r += 32) dx[Outputs::at(r)] += d[r];
    }

    __device__ static void jacobian_warp(const float* x, const float* u, float* Jx, float* Ju, const Params& p, int lane) {
        if constexpr (BT::FINITE_DIFF_JACOBIAN)   finite_diff_jacobian_warp<Base>(x, u, Jx, Ju, p, lane);
        else if constexpr (BT::HAS_WARP_JACOBIAN) Base::jacobian_warp(x, u, Jx, Ju, p, lane);
        else if (lane == 0)                       Base::jacobian(x, u, Jx, Ju, p);
        __syncwarp();
        float in[Net::IN], d[Net::OUT];
        read(x, u, in);
        Net::jacobian_warp(p.weights, in, d, lane, [&](int r, int i, float v) { add(Jx, Ju, r, i, v); });
    }

private:
    __host__ __device__ __forceinline__ static void read(const float* x, const float* u, float* in) {
        #pragma unroll
        for (int i = 0; i < Net::IN; ++i) in[i] = (Inputs::at(i) < NX) ? x[Inputs::at(i)] : u[Inputs::at(i) - NX];
    }
    __host__ __device__ __forceinline__ static void add(float* Jx, float* Ju, int r, int i, float v) {
        const int row = Outputs::at(r), c = Inputs::at(i);
        if (c < NX) Jx[row * NX + c] += v;
        else        Ju[row * NU_JAC + c - NX] += v;
    }
};

} // namespace cuda_mpc
