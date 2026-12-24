#define LF_LIVE
#include "gdn.cu"
#include "qsa.cu"
#include "moe.cu"
#include "edges.cu"

// Fixed lab ABI: seven contiguous rows, one CUDA block per row.
extern "C" __global__ void lf_rms(const float *x, const float *gamma, float *y, unsigned width) {
    const unsigned start = blockIdx.x * width;
    __shared__ float inv;
    if (threadIdx.x == 0) {
        float sum = 0.f;
        for (unsigned i = 0; i < width; ++i) {
            float a = x[start + i];
            sum += a * a;
        }
        inv = isfinite(sum) ? 1.f / sqrtf(sum / width + 1.e-6f) : __int_as_float(0x7fc00000);
    }
    __syncthreads();
    const unsigned j = start + threadIdx.x;
    y[j] = x[j] * inv * gamma[threadIdx.x];
}

extern "C" __global__ void lf_silu(const float *x, const float *, float *y, unsigned width) {
    const unsigned j = blockIdx.x * width + threadIdx.x;
    y[j] = x[j] * (1.f / (1.f + expf(-x[j])));
}

// Input angles are FP32 radians, interleaved across axes on the host.
extern "C" __global__ void lf_rope(const float *x, const float *angles, float *y, unsigned width) {
    const unsigned i = threadIdx.x, j = blockIdx.x * width + i;
    if (i < 8) {
        float s, c;
        sincosf(angles[blockIdx.x * 8 + i], &s, &c);
        y[j] = x[j] * c - x[j + 8] * s;
        y[j + 8] = x[j + 8] * c + x[j] * s;
    } else if (i >= 16) {
        y[j] = x[j];
    }
}
