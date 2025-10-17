#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>

extern "C" {

// CUDA kernel: compute minimum eigenvalue per pixel
__global__ void computeEigenvaluesKernel(
    const float *gradx, const float *grady,
    int ncols, int nrows,
    int window_hw, int window_hh,
    int borderx, int bordery,
    int skip,
    int *out_points)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x + borderx;
    int y = blockIdx.y * blockDim.y + threadIdx.y + bordery;

    if (x >= ncols - borderx || y >= nrows - bordery)
        return;

    float gxx = 0, gxy = 0, gyy = 0;

    for (int yy = -window_hh; yy <= window_hh; yy++) {
        for (int xx = -window_hw; xx <= window_hw; xx++) {
            float gx = gradx[(y + yy) * ncols + (x + xx)];
            float gy = grady[(y + yy) * ncols + (x + xx)];
            gxx += gx * gx;
            gxy += gx * gy;
            gyy += gy * gy;
        }
    }

    float eig = (gxx + gyy - sqrtf((gxx - gyy)*(gxx - gyy) + 4*gxy*gxy)) * 0.5f;
    int idx = (y - bordery) * (ncols - 2*borderx) + (x - borderx);

    out_points[3 * idx + 0] = x;
    out_points[3 * idx + 1] = y;
    out_points[3 * idx + 2] = (int)eig;
}


// Host wrapper to call kernel from C
void KLTSelectGoodFeaturesGPU(
    float *gradx, float *grady,
    int ncols, int nrows,
    int window_hw, int window_hh,
    int borderx, int bordery,
    int skip,
    int *pointlist)
{
    printf("[GPU] Running KLTSelectGoodFeaturesGPU() on CUDA...\n");

    float *d_gradx, *d_grady;
    int *d_pointlist;

    size_t nPixels = ncols * nrows;
    size_t pointsSize = nPixels * 3 * sizeof(int);

    cudaMalloc(&d_gradx, nPixels * sizeof(float));
    cudaMalloc(&d_grady, nPixels * sizeof(float));
    cudaMalloc(&d_pointlist, pointsSize);

    cudaMemcpy(d_gradx, gradx, nPixels * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_grady, grady, nPixels * sizeof(float), cudaMemcpyHostToDevice);

    dim3 block(16, 16);
    dim3 grid((ncols + block.x - 1) / block.x, (nrows + block.y - 1) / block.y);

    computeEigenvaluesKernel<<<grid, block>>>(
        d_gradx, d_grady,
        ncols, nrows,
        window_hw, window_hh,
        borderx, bordery,
        skip,
        d_pointlist);

    cudaMemcpy(pointlist, d_pointlist, pointsSize, cudaMemcpyDeviceToHost);

    cudaFree(d_gradx);
    cudaFree(d_grady);
    cudaFree(d_pointlist);
}

} // extern "C"
