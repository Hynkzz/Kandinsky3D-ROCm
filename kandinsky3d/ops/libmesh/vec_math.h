// Vector and union-find helpers used by the geometry kernels.
// CUDA: cutil_math.h. ROCm: HIP vector types already carry the arithmetic operators, so only the
// named functions are defined here, written from scratch; cutil_math.h (NVIDIA EULA) is not compiled.
#pragma once
#if defined(USE_ROCM) || defined(__HIP__)
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

__host__ __device__ inline float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__host__ __device__ inline float dot(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
__host__ __device__ inline double dot(double2 a, double2 b) { return a.x * b.x + a.y * b.y; }
__host__ __device__ inline double dot(double3 a, double3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__host__ __device__ inline float3 cross(float3 a, float3 b) {
    return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
__host__ __device__ inline double3 cross(double3 a, double3 b) {
    return make_double3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
__host__ __device__ inline float length(float3 v) { return sqrtf(dot(v, v)); }
__host__ __device__ inline double length(double2 v) { return sqrt(dot(v, v)); }
__host__ __device__ inline double length(double3 v) { return sqrt(dot(v, v)); }
__host__ __device__ inline float3 normalize(float3 v) { return v * (1.0f / sqrtf(dot(v, v))); }
__host__ __device__ inline double3 normalize(double3 v) { return v * (1.0 / (sqrt(dot(v, v)) + 1e-12)); }
__host__ __device__ inline float3 fabs(float3 v) { return make_float3(fabsf(v.x), fabsf(v.y), fabsf(v.z)); }
__host__ __device__ inline float3 fminf(float3 a, float3 b) {
    return make_float3(::fminf(a.x, b.x), ::fminf(a.y, b.y), ::fminf(a.z, b.z));
}
__host__ __device__ inline float3 fmaxf(float3 a, float3 b) {
    return make_float3(::fmaxf(a.x, b.x), ::fmaxf(a.y, b.y), ::fmaxf(a.z, b.z));
}
__host__ __device__ inline float clamp(float f, float a, float b) { return ::fmaxf(a, ::fminf(f, b)); }

__device__ inline int global_idx() { return blockIdx.x * blockDim.x + threadIdx.x; }

__device__ inline float bbox_dist(float3 p, float3 lo, float3 hi) { return length(p - fmaxf(fminf(p, hi), lo)); }

// Lock-free union-find: links only grow, so a stale read costs one more step.
__device__ inline int dsu_load(int i, int32_t *dsu) { return __atomic_load_n(dsu + i, __ATOMIC_RELAXED); }
__device__ inline int dsu_find(int u, int32_t *dsu) {
    const int parent = dsu_load(u, dsu);
    int root = u;
    for (int next = parent; next != root; next = dsu_load(root, dsu))
        root = next;
    if (parent != u && parent != root)
        atomicMax(dsu + u, root);
    return root;
}
__device__ inline void dsu_union(int a, int b, int32_t *dsu) {
    for (;;) {
        a = dsu_find(a, dsu);
        b = dsu_find(b, dsu);
        if (a == b)
            return;
        const int hi = a > b ? a : b, lo = a > b ? b : a;
        if (atomicCAS(dsu + lo, lo, hi) == lo)
            return;
    }
}
#else
#include <cutil_math.h>
#endif
