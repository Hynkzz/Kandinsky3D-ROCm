// Exact attention for AMD cards without matrix cores (RDNA1, RDNA2), where PyTorch has no fused kernel.
// Adapted from flash-attention-rdna2, kernels/fa_forward.hip (Apache-2.0),
// https://github.com/2kiss/flash-attention-rdna2. Changes: inference subset only, a symmetric window,
// 144-wide heads, a path for RDNA1, and launches short enough for a card that also drives the display.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <type_traits>

namespace dot2 {
typedef _Float16 Pair __attribute__((ext_vector_type(2)));

struct Strides {
    int64_t batch, head, row; // in elements; the head width is contiguous
};

struct Params {
    const uint16_t *q, *k, *v;
    uint16_t *out;
    Strides sq, sk, sv, so;
    int m, n, window;     // queries, keys, |key - query| <= window (negative: no window)
    float scale;
    float mq, mk, mv;     // powers of two that bring bf16 values into the fp16 range
};

__device__ __forceinline__ float mac(Pair a, Pair b, float c) {
#if defined(__gfx1010__) || defined(__gfx1013__) // no v_dot2_f32_f16
    return fmaf((float)a.y, (float)b.y, fmaf((float)a.x, (float)b.x, c));
#else
    return __builtin_amdgcn_fdot2(a, b, c, false);
#endif
}

// Reductions over the 16 lanes of a DPP row, without a trip through shared memory.
template <int Control>
__device__ __forceinline__ float lanes(float x) {
    int bits;
    memcpy(&bits, &x, 4);
    bits = __builtin_amdgcn_update_dpp(0, bits, Control, 0xF, 0xF, false);
    memcpy(&x, &bits, 4);
    return x;
}
__device__ __forceinline__ float row_max(float x) {
    x = fmaxf(x, lanes<0xB1>(x));  // swap neighbours
    x = fmaxf(x, lanes<0x4E>(x));  // swap pairs
    x = fmaxf(x, lanes<0x141>(x)); // mirror 8 lanes
    return fmaxf(x, lanes<0x140>(x)); // mirror 16 lanes
}
__device__ __forceinline__ float row_add(float x) {
    x += lanes<0xB1>(x);
    x += lanes<0x4E>(x);
    x += lanes<0x141>(x);
    return x + lanes<0x140>(x);
}

// Eight halves at once. fp16 holds every bf16 mantissa, so the scaled conversion is exact.
template <bool BF16>
__device__ __forceinline__ void load(const uint16_t *from, bool valid, float scale, _Float16 *to) {
    uint4 raw = valid ? *reinterpret_cast<const uint4 *>(from) : make_uint4(0, 0, 0, 0);
    uint16_t word[8];
    memcpy(word, &raw, 16);
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        if constexpr (BF16) {
            const uint32_t bits = uint32_t(word[i]) << 16;
            float f;
            memcpy(&f, &bits, 4);
            to[i] = (_Float16)(f * scale);
        } else {
            memcpy(&to[i], &word[i], 2);
        }
    }
}

// One block computes Rows queries of one head. 256 threads = 16 query groups (ty) x 16 key groups (tx).
template <bool BF16, int D, int Rows, int Cols, bool Window>
__global__ __launch_bounds__(256) void attention_kernel(Params p) {
    constexpr int R = Rows / 16, C = Cols / 16, E = D / 16, H = D / 2, P = D / 8, CH = Cols / 2;
    constexpr float log2e = 1.4426950408889634f;
    const int t = threadIdx.x, tx = t & 15, ty = t >> 4;
    const int first = blockIdx.x * Rows;
    if (first >= p.m) return;
    const uint16_t *q = p.q + blockIdx.z * p.sq.batch + blockIdx.y * p.sq.head;
    const uint16_t *k = p.k + blockIdx.z * p.sk.batch + blockIdx.y * p.sk.head;
    const uint16_t *v = p.v + blockIdx.z * p.sv.batch + blockIdx.y * p.sv.head;
    const float unscale_s = BF16 ? p.scale * log2e / (p.mq * p.mk) : p.scale * log2e;
    const float unscale_v = BF16 ? 1.f / p.mv : 1.f;

    // Probabilities replace the keys once the scores are done.
    constexpr int keys = H * Cols, probs = CH * Rows, shared = keys > probs ? keys : probs;
    __shared__ Pair store[H * Rows + shared + CH * D];
    Pair *qs = store, *ks = qs + H * Rows, *ps = ks, *vs = ks + shared;
    // The XOR terms spread simultaneous accesses over the 16 shared memory banks.
    auto key_at = [](int pair, int col) { return pair * Cols + (col ^ (pair & 31)); };
    auto value_at = [](int pair, int d) { return pair * D + (d ^ ((d >> 4) & 7)); };

    _Float16 a[8], b[8];
    for (int e = t; e < Rows * P; e += 256) {
        const int part = e % P, r = e / P, row = first + r;
        load<BF16>(q + int64_t(row < p.m ? row : 0) * p.sq.row + part * 8, row < p.m, p.mq, a);
        #pragma unroll
        for (int i = 0; i < 4; i++) qs[(part * 4 + i) * Rows + r] = Pair{a[2 * i], a[2 * i + 1]};
    }
    float acc[R][E], peak[R], total[R];
    #pragma unroll
    for (int i = 0; i < R; i++) {
        peak[i] = -1e29f; // above the masked scores, so a fully masked tile adds nothing
        total[i] = 0.f;
        #pragma unroll
        for (int e = 0; e < E; e++) acc[i][e] = 0.f;
    }
    int start = 0, stop = p.n;
    if constexpr (Window) {
        start = max(0, first - p.window) / Cols * Cols;
        stop = min(p.n, first + Rows + p.window);
    }

    for (int tile = start; tile < stop; tile += Cols) {
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < (Cols * P + 255) / 256; i++) {
            const int e = t + i * 256;
            if (e >= Cols * P) continue;
            const int part = e % P, c = e / P, col = tile + c;
            load<BF16>(k + int64_t(col < p.n ? col : 0) * p.sk.row + part * 8, col < p.n, p.mk, a);
            #pragma unroll
            for (int j = 0; j < 4; j++) ks[key_at(part * 4 + j, c)] = Pair{a[2 * j], a[2 * j + 1]};
        }
        #pragma unroll
        for (int i = 0; i < (CH * P + 255) / 256; i++) {
            const int e = t + i * 256;
            if (e >= CH * P) continue;
            const int part = e % P, c = e / P, col = tile + 2 * c;
            load<BF16>(v + int64_t(col < p.n ? col : 0) * p.sv.row + part * 8, col < p.n, p.mv, a);
            load<BF16>(v + int64_t(col + 1 < p.n ? col + 1 : 0) * p.sv.row + part * 8, col + 1 < p.n, p.mv, b);
            #pragma unroll
            for (int j = 0; j < 8; j++) vs[value_at(c, part * 8 + j)] = Pair{a[j], b[j]};
        }
        __syncthreads();

        // Key j of this thread is (j / 2) * 32 + 2 * tx + j % 2, so neighbours stay packed in pairs.
        float s[R][C];
        #pragma unroll
        for (int i = 0; i < R; i++)
            #pragma unroll
            for (int j = 0; j < C; j++) s[i][j] = 0.f;
        #pragma unroll 4
        for (int d = 0; d < H; d++) {
            Pair kd[C], qd[R];
            #pragma unroll
            for (int j = 0; j < C; j++) kd[j] = ks[key_at(d, (j >> 1) * 32 + 2 * tx + (j & 1))];
            #pragma unroll
            for (int i = 0; i < R; i++) qd[i] = qs[d * Rows + ty * R + i];
            #pragma unroll
            for (int i = 0; i < R; i++)
                #pragma unroll
                for (int j = 0; j < C; j++) s[i][j] = mac(qd[i], kd[j], s[i][j]);
        }
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < R; i++) {
            const int row = first + ty * R + i;
            float top = -1e30f;
            #pragma unroll
            for (int j = 0; j < C; j++) {
                const int col = tile + (j >> 1) * 32 + 2 * tx + (j & 1);
                bool masked = col >= p.n;
                if constexpr (Window) masked |= abs(col - row) > p.window;
                s[i][j] = masked ? -1e30f : s[i][j] * unscale_s;
                top = fmaxf(top, s[i][j]);
            }
            top = fmaxf(peak[i], row_max(top));
            if (top > peak[i]) {
                const float shrink = exp2f(peak[i] - top);
                total[i] *= shrink;
                #pragma unroll
                for (int e = 0; e < E; e++) acc[i][e] *= shrink;
                peak[i] = top;
            }
            float sum = 0.f;
            #pragma unroll
            for (int j = 0; j < C; j++) {
                s[i][j] = exp2f(s[i][j] - top);
                sum += s[i][j];
            }
            total[i] += row_add(sum);
            #pragma unroll
            for (int j = 0; j < C; j += 2)
                ps[((j >> 1) * 16 + tx) * Rows + ty * R + i] = Pair{(_Float16)s[i][j], (_Float16)s[i][j + 1]};
        }
        __syncthreads();
        #pragma unroll 4
        for (int c = 0; c < CH; c++) {
            Pair pc[R], vc[E];
            #pragma unroll
            for (int i = 0; i < R; i++) pc[i] = ps[c * Rows + ty * R + i];
            #pragma unroll
            for (int e = 0; e < E; e++) vc[e] = vs[value_at(c, e * 16 + tx)];
            #pragma unroll
            for (int i = 0; i < R; i++)
                #pragma unroll
                for (int e = 0; e < E; e++) acc[i][e] = mac(pc[i], vc[e], acc[i][e]);
        }
    }

    uint16_t *out = p.out + blockIdx.z * p.so.batch + blockIdx.y * p.so.head;
    #pragma unroll
    for (int i = 0; i < R; i++) {
        const int row = first + ty * R + i;
        if (row >= p.m) continue;
        const float norm = unscale_v / total[i];
        #pragma unroll
        for (int e = 0; e < E; e++) {
            const float x = acc[i][e] * norm;
            uint16_t bits;
            if constexpr (BF16) {
                bits = at::BFloat16(x).x;
            } else {
                const _Float16 h = (_Float16)x;
                memcpy(&bits, &h, 2);
            }
            out[int64_t(row) * p.so.row + e * 16 + tx] = bits;
        }
    }
}

template <bool BF16, int D, int Rows, int Cols>
static void launch(Params p, int heads, int batch) {
    static_assert((D / 2 * Rows + std::max(D, Rows) * Cols / 2 + Cols / 2 * D) * 4 <= 65536, "shared memory limit");
    // A card that also drives the display must not be busy for seconds with one launch.
    const int64_t keys = p.window < 0 ? p.n : std::min<int64_t>(p.n, 2 * int64_t(p.window) + Rows);
    const int64_t work = std::max<int64_t>(1, 4 * int64_t(p.m) * keys * D * batch);
    const int step = std::max<int64_t>(1, std::min<int64_t>(heads, 500000000000 / work));
    auto stream = at::cuda::getCurrentCUDAStream();
    for (int h = 0; h < heads; h += step) {
        Params part = p;
        part.q += h * p.sq.head;
        part.k += h * p.sk.head;
        part.v += h * p.sv.head;
        part.out += h * p.so.head;
        const dim3 grid((p.m + Rows - 1) / Rows, std::min(step, heads - h), batch);
        if (p.window < 0)
            attention_kernel<BF16, D, Rows, Cols, false><<<grid, 256, 0, stream>>>(part);
        else
            attention_kernel<BF16, D, Rows, Cols, true><<<grid, 256, 0, stream>>>(part);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

static float bf16_scale(const at::Tensor &x) {
    const auto [low, high] = x.aminmax();
    const float top = std::max(-low.item<float>(), high.item<float>());
    int exponent = 0;
    if (!(top > 0.f) || !std::isfinite(top)) return 1.f;
    std::frexp(top, &exponent);
    return std::ldexp(1.f, std::max(-60, std::min(60, 13 - exponent)));
}

// q [batch, heads, m, d], k and v [batch, heads, n, d], any strides above d. Empty: use another path.
static std::optional<at::Tensor> attention(const at::Tensor &q, const at::Tensor &k, const at::Tensor &v, int64_t window) {
    const auto type = q.scalar_type();
    if (q.dim() != 4 || k.dim() != 4 || v.sizes() != k.sizes() || !q.numel() || !k.numel() ||
        k.size(0) != q.size(0) || k.size(1) != q.size(1) || k.size(3) != q.size(3) ||
        (type != at::kHalf && type != at::kBFloat16) || (window >= 0 && k.size(2) != q.size(2)) ||
        q.size(2) > INT32_MAX / 2 || k.size(2) > INT32_MAX / 2 || q.size(0) * q.size(1) > 65535)
        return std::nullopt;
    for (const auto *t : {&q, &k, &v}) {
        if (!t->is_cuda() || t->device() != q.device() || t->scalar_type() != type || t->is_neg() ||
            t->stride(3) != 1 || t->stride(0) % 8 || t->stride(1) % 8 || t->stride(2) % 8 ||
            reinterpret_cast<uintptr_t>(t->data_ptr()) % 16)
            return std::nullopt;
    }
    const c10::cuda::CUDAGuard guard(q.device());
    const int64_t batch = q.size(0), heads = q.size(1), m = q.size(2), d = q.size(3);
    if (d != 48 && d != 64 && d != 96 && d != 128 && d != 144) return std::nullopt;
    auto out = at::empty({batch, m, heads, d}, q.options()); // callers want the heads next to the width
    auto strides = [](const at::Tensor &t) { return Strides{t.stride(0), t.stride(1), t.stride(2)}; };
    auto data = [](const at::Tensor &t) { return static_cast<uint16_t *>(t.data_ptr()); };
    Params p{data(q), data(k), data(v), data(out), strides(q), strides(k), strides(v),
             Strides{m * heads * d, d, heads * d}, int(m), int(k.size(2)),
             int(std::max<int64_t>(-1, std::min<int64_t>(window, m))), float(1.0 / std::sqrt(double(d))), 1.f, 1.f, 1.f};
    auto run = [&](auto bf16) {
        constexpr bool BF16 = decltype(bf16)::value;
        if (d == 48) launch<BF16, 48, 128, 64>(p, heads, batch);
        if (d == 64) launch<BF16, 64, 128, 64>(p, heads, batch);
        if (d == 96) launch<BF16, 96, 128, 64>(p, heads, batch);
        if (d == 128) launch<BF16, 128, 128, 64>(p, heads, batch);
        if (d == 144) launch<BF16, 144, 64, 64>(p, heads, batch);
    };
    if (type == at::kHalf) {
        run(std::false_type{});
    } else {
        p.mq = bf16_scale(q);
        p.mk = bf16_scale(k);
        p.mv = bf16_scale(v);
        run(std::true_type{});
    }
    return out.transpose(1, 2);
}
} // namespace dot2
