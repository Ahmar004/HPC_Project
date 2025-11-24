extern "C" void initKLTGPU(int maxWidth, int maxHeight);
extern "C" void cleanupKLTGPU();

#ifdef USE_GPU
#include <cuda_runtime.h>
#include <stdio.h>
#include <math.h>
#include "klt.h"
#include "klt_util.h"

typedef float* _FloatWindow;

// ------------------------------------------------------------------
// Persistent GPU buffers (single allocation reused across calls)
// ------------------------------------------------------------------
static float *g_d_imgdiff = nullptr;
static float *g_d_gradx = nullptr;
static float *g_d_grady = nullptr;
static float *g_d_gradx_out = nullptr;   // device buffer for gradx output of computeGradientSum
static float *g_d_grady_out = nullptr;   // device buffer for grady output
static float *g_d_ex = nullptr;          // device scalar for ex
static float *g_d_ey = nullptr;          // device scalar for ey

static size_t g_allocated_bytes = 0;
static cudaStream_t g_stream = 0;            //use of streams

// Initialize persistent buffers once (call from host at startup)
extern "C" void initKLTGPU(int maxWidth, int maxHeight)
{
    size_t bytes = (size_t)maxWidth * maxHeight * sizeof(float);
    if (bytes <= g_allocated_bytes && g_stream != 0) return;

    // free old resources if present
    if (g_allocated_bytes > 0) {
        cudaFree(g_d_imgdiff);
        cudaFree(g_d_gradx);
        cudaFree(g_d_grady);
        cudaFree(g_d_gradx_out);
        cudaFree(g_d_grady_out);
        cudaFree(g_d_ex);
        cudaFree(g_d_ey);
        cudaStreamDestroy(g_stream);
    }

    cudaError_t err;
    err = cudaMalloc(&g_d_imgdiff, bytes);      if (err) { fprintf(stderr,"cudaMalloc imgdiff err %d\n",err); }
    err = cudaMalloc(&g_d_gradx, bytes);        if (err) { fprintf(stderr,"cudaMalloc gradx err %d\n",err); }
    err = cudaMalloc(&g_d_grady, bytes);        if (err) { fprintf(stderr,"cudaMalloc grady err %d\n",err); }
    err = cudaMalloc(&g_d_gradx_out, bytes);    if (err) { fprintf(stderr,"cudaMalloc gradx_out err %d\n",err); }
    err = cudaMalloc(&g_d_grady_out, bytes);    if (err) { fprintf(stderr,"cudaMalloc grady_out err %d\n",err); }
    err = cudaMalloc(&g_d_ex, sizeof(float));   if (err) { fprintf(stderr,"cudaMalloc ex err %d\n",err); }
    err = cudaMalloc(&g_d_ey, sizeof(float));   if (err) { fprintf(stderr,"cudaMalloc ey err %d\n",err); }
    cudaStreamCreate(&g_stream);

    g_allocated_bytes = bytes;
}

// Cleanup buffers at program exit
extern "C" void cleanupKLTGPU()
{
    if (g_allocated_bytes == 0) return;
    cudaFree(g_d_imgdiff);
    cudaFree(g_d_gradx);
    cudaFree(g_d_grady);
    cudaFree(g_d_gradx_out);
    cudaFree(g_d_grady_out);
    cudaFree(g_d_ex);
    cudaFree(g_d_ey);
    if (g_stream) cudaStreamDestroy(g_stream);
    g_allocated_bytes = 0;
    g_stream = 0;
}

// ------------------------------------------------------------------
// Device bilinear interpolation
// ------------------------------------------------------------------
__device__ inline float dev_interpolate(float x, float y, const float * __restrict__ data, int ncols, int nrows)
{
    int xt = (int)floorf(x);
    int yt = (int)floorf(y);
    float ax = x - xt;
    float ay = y - yt;

    // clamp to valid read window (CPU asserted in-bound; GPU clamps)
    if (xt < 0) xt = 0;
    if (yt < 0) yt = 0;
    if (xt > ncols - 2) xt = ncols - 2;
    if (yt > nrows - 2) yt = nrows - 2;

    const float *ptr = data + (size_t)yt * ncols + xt;

    float v00 = ptr[0];
    float v10 = ptr[1];
    float v01 = ptr[ncols];
    float v11 = ptr[ncols + 1];

    return (1.0f - ax) * (1.0f - ay) * v00 +
           ax * (1.0f - ay) * v10 +
           (1.0f - ax) * ay * v01 +
           ax * ay * v11;
}

// ------------------------------------------------------------------
// Kernel: computeGradientSum (one thread per pixel in window)
// Writes results directly to device buffers (gradx_out/grady_out).
// ------------------------------------------------------------------
__global__ void computeGradientSumKernel(
    const float * __restrict__ gradx1, int gx1_ncols, int gx1_nrows,
    const float * __restrict__ grady1, int gy1_ncols, int gy1_nrows,
    const float * __restrict__ gradx2, int gx2_ncols, int gx2_nrows,
    const float * __restrict__ grady2, int gy2_ncols, int gy2_nrows,
    float x1, float y1, float x2, float y2,
    int width, int height,
    float * __restrict__ out_gradx, float * __restrict__ out_grady)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;              //coalesced memory
    int total = width * height;
    if (idx >= total) return;                   

    int hw = width / 2;
    int i = (idx % width) - hw;
    int j = (idx / width) - (height / 2);

    float gx1 = dev_interpolate(x1 + i, y1 + j, gradx1, gx1_ncols, gx1_nrows);
    float gx2 = dev_interpolate(x2 + i, y2 + j, gradx2, gx2_ncols, gx2_nrows);
    float gy1 = dev_interpolate(x1 + i, y1 + j, grady1, gy1_ncols, gy1_nrows);
    float gy2 = dev_interpolate(x2 + i, y2 + j, grady2, gy2_ncols, gy2_nrows);

    out_gradx[idx] = gx1 + gx2;
    out_grady[idx] = gy1 + gy2;
}

// ------------------------------------------------------------------
// Kernel: computeIntensityDifference (one thread per pixel in window)
// Writes results to device imgdiff buffer.
// ------------------------------------------------------------------
__global__ void computeIntensityDifferenceKernel(
    const float * __restrict__ img1, int img1_ncols, int img1_nrows,
    const float * __restrict__ img2, int img2_ncols, int img2_nrows,
    float x1, float y1, float x2, float y2,
    int width, int height,
    float * __restrict__ out_imgdiff)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;     //coalesced memory
    int total = width * height;
    if (idx >= total) return;

    int hw = width / 2;
    int i = (idx % width) - hw;
    int j = (idx / width) - (height / 2);

    float v1 = dev_interpolate(x1 + i, y1 + j, img1, img1_ncols, img1_nrows);
    float v2 = dev_interpolate(x2 + i, y2 + j, img2, img2_ncols, img2_nrows);
    out_imgdiff[idx] = v1 - v2;
}

// ------------------------------------------------------------------
// Kernel: compute2by1ErrorVector reduction
// - Reads device buffers (imgdiff, gradx_out, grady_out).
// - Each block reduces a chunk into block-local sums; thread 0 atomically adds
//   block sums into d_ex/d_ey (device scalars). step_factor applied once per block.
// ------------------------------------------------------------------
__global__ void compute2by1ErrorVectorKernel(
    const float * __restrict__ imgdiff,
    const float * __restrict__ gradx, 
    const float * __restrict__ grady,
    int total, float step_factor,
    float *d_ex, float *d_ey)
{
    extern __shared__ float sdata[];                               //use of shared memory
    float *s_ex = sdata;                 // size = blockDim.x
    float *s_ey = sdata + blockDim.x;    // size = blockDim.x

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;

    float ex_local = 0.0f;
    float ey_local = 0.0f;

    // accumulate per thread (single element)
    if (gid < total) {
        float diff = imgdiff[gid];
        ex_local = diff * gradx[gid];
        ey_local = diff * grady[gid];
    }

    s_ex[tid] = ex_local;
    s_ey[tid] = ey_local;
    __syncthreads();

    // in-place reduction in shared memory
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            s_ex[tid] += s_ex[tid + offset];
            s_ey[tid] += s_ey[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        // multiply by step_factor once per block and atomically add to global
        atomicAdd(d_ex, s_ex[0] * step_factor);
        atomicAdd(d_ey, s_ey[0] * step_factor);
    }
}

// ------------------------------------------------------------------
// Host wrappers (extern "C") — these keep data ON DEVICE until final scalar copy.
// ------------------------------------------------------------------

// computeGradientSumGPU: write gradx/grady to device buffers g_d_gradx_out/g_d_grady_out
extern "C" void computeGradientSumGPU(
    _KLT_FloatImage gradx1, _KLT_FloatImage grady1,
    _KLT_FloatImage gradx2, _KLT_FloatImage grady2,
    float x1, float y1, float x2, float y2,
    int width, int height,
    _FloatWindow gradx_out_host, _FloatWindow grady_out_host)   // host ptrs (ignored for device-only path)
{
    int total = width * height;
    if (total <= 0) return;
    size_t bytes = (size_t)total * sizeof(float);

    int threads = 256;
    int blocks = (total + threads - 1) / threads;

    // launch into single persistent stream
    computeGradientSumKernel<<<blocks, threads, 0, g_stream>>>(
        gradx1->data, gradx1->ncols, gradx1->nrows,
        grady1->data, grady1->ncols, grady1->nrows,
        gradx2->data, gradx2->ncols, gradx2->nrows,
        grady2->data, grady2->ncols, grady2->nrows,
        x1, y1, x2, y2, width, height,
        g_d_gradx_out, g_d_grady_out);

    // NOTE: Do NOT copy out to host here (avoid D2H). Keep on device for next stage.
}

// computeIntensityDifferenceGPU: write imgdiff to device buffer
extern "C" void computeIntensityDifferenceGPU(
    _KLT_FloatImage img1, _KLT_FloatImage img2,
    float x1, float y1, float x2, float y2,
    int width, int height, _FloatWindow imgdiff_out_host) // host ptr optional
{
    int total = width * height;
    if (total <= 0) return;
    size_t bytes = (size_t)total * sizeof(float);

    int threads = 256;
    int blocks = (total + threads - 1) / threads;

    computeIntensityDifferenceKernel<<<blocks, threads, 0, g_stream>>>(
        img1->data, img1->ncols, img1->nrows,
        img2->data, img2->ncols, img2->nrows,
        x1, y1, x2, y2, width, height,
        g_d_imgdiff);

    // NOTE: don't copy to host here. keep results on device.
}

// compute2by1ErrorVectorGPU:
// - reads device buffers (g_d_imgdiff, g_d_gradx_out, g_d_grady_out)
// - writes scalars into host ex_out, ey_out (only two floats copied)
extern "C" void compute2by1ErrorVectorGPU(
    _FloatWindow imgdiff_host,  // ignored (we operate on device buffers)
    _FloatWindow gradx_host,    // ignored
    _FloatWindow grady_host,    // ignored
    int width, int height, float step_factor,
    float *ex_out, float *ey_out)   // host pointers to scalar outputs
{
    int total = width * height;
    if (total <= 0) {
        if (ex_out) *ex_out = 0.0f;
        if (ey_out) *ey_out = 0.0f;
        return;
    }

    // reset device scalars
    cudaMemsetAsync(g_d_ex, 0, sizeof(float), g_stream);             //asynch memory transfers...
    cudaMemsetAsync(g_d_ey, 0, sizeof(float), g_stream);

    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    size_t shmem = 2 * threads * sizeof(float); // for s_ex and s_ey

    // run reduction over device buffers; the kernel reads the device outputs
    compute2by1ErrorVectorKernel<<<blocks, threads, shmem, g_stream>>>(
        g_d_imgdiff, g_d_gradx_out, g_d_grady_out,
        total, step_factor, g_d_ex, g_d_ey);

    // copy only the two scalar results back to host
    cudaMemcpyAsync(ex_out, g_d_ex, sizeof(float), cudaMemcpyDeviceToHost, g_stream);
    cudaMemcpyAsync(ey_out, g_d_ey, sizeof(float), cudaMemcpyDeviceToHost, g_stream);

    // synchronize the stream to guarantee ex_out/ey_out are valid on host
    cudaStreamSynchronize(g_stream);
}

#endif // USE_GPU
