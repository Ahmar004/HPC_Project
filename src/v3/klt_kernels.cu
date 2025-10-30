#include <cuda_runtime.h>
#include "klt.h"
#include "convolve.h" // Needed for ConvolutionKernel type

/*********************************************************************
 * convolveHorizKernel (__global__ GPU function)
 *********************************************************************/
__global__ void convolveHorizKernel(
    const float* in_data,
    float* out_data,
    const float* kernel_data,
    int kernel_width,
    int ncols,
    int nrows)
{
    int row_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (row_idx >= nrows) return;
    
    const float* ptr_row_in = in_data + (row_idx * ncols);
    float* ptr_row_out = out_data + (row_idx * ncols);
    int radius = kernel_width / 2;

    for (int i = 0; i < radius; i++) ptr_row_out[i] = 0.0f;
    for (int i = radius; i < ncols - radius; i++) {
        float sum = 0.0f;
        for (int k = 0; k < kernel_width; k++) {
            sum += ptr_row_in[i - radius + k] * kernel_data[kernel_width - 1 - k];
        }
        ptr_row_out[i] = sum;
    }
    for (int i = ncols - radius; i < ncols; i++) ptr_row_out[i] = 0.0f;
}

/*********************************************************************
 * convolveVertKernel (__global__ GPU function)
 *********************************************************************/
__global__ void convolveVertKernel(
    const float* in_data,
    float* out_data,
    const float* kernel_data,
    int kernel_width,
    int ncols,
    int nrows)
{
    int col_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (col_idx >= ncols) return;

    const float* ptr_col_in = in_data + col_idx;
    float* ptr_col_out = out_data + col_idx;
    int radius = kernel_width / 2;

    for (int j = 0; j < radius; j++) ptr_col_out[j * ncols] = 0.0f;
    for (int j = radius; j < nrows - radius; j++) {
        float sum = 0.0f;
        const float* ppp = ptr_col_in + (j - radius) * ncols;
        for (int k = 0; k < kernel_width; k++) {
            sum += *ppp * kernel_data[kernel_width - 1 - k];
            ppp += ncols;
        }
        ptr_col_out[j * ncols] = sum;
    }
    for (int j = nrows - radius; j < nrows; j++) ptr_col_out[j * ncols] = 0.0f;
}

/*********************************************************************
 * convolveImageHorizGPU (Host Wrapper Function Implementation)
 *********************************************************************/
#ifdef __cplusplus
extern "C" {
#endif
void convolveImageHorizGPU(
    _KLT_FloatImage imgin,
    ConvolutionKernel *kernel,
    _KLT_FloatImage imgout)
{
    float *d_imgin, *d_imgout, *d_kernel;
    int img_size_bytes = imgin->ncols * imgin->nrows * sizeof(float);
    int kernel_size_bytes = kernel->width * sizeof(float);

    cudaMalloc((void**)&d_imgin, img_size_bytes);
    cudaMalloc((void**)&d_imgout, img_size_bytes);
    cudaMalloc((void**)&d_kernel, kernel_size_bytes);

    cudaMemcpy(d_imgin, imgin->data, img_size_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_kernel, kernel->data, kernel_size_bytes, cudaMemcpyHostToDevice);

    int threadsPerBlock = 256;
    int blocksPerGrid = (imgin->nrows + threadsPerBlock - 1) / threadsPerBlock;
    
    convolveHorizKernel<<<blocksPerGrid, threadsPerBlock>>>(
        d_imgin, d_imgout, d_kernel, kernel->width, imgin->ncols, imgin->nrows);

    cudaMemcpy(imgout->data, d_imgout, img_size_bytes, cudaMemcpyDeviceToHost);

    cudaFree(d_imgin);
    cudaFree(d_imgout);
    cudaFree(d_kernel);
}

/*********************************************************************
 * convolveImageVertGPU (Host Wrapper Function Implementation)
 *********************************************************************/
void convolveImageVertGPU(
    _KLT_FloatImage imgin,
    ConvolutionKernel *kernel,
    _KLT_FloatImage imgout)
{
    float *d_imgin, *d_imgout, *d_kernel;
    int img_size_bytes = imgin->ncols * imgin->nrows * sizeof(float);
    int kernel_size_bytes = kernel->width * sizeof(float);

    cudaMalloc((void**)&d_imgin, img_size_bytes);
    cudaMalloc((void**)&d_imgout, img_size_bytes);
    cudaMalloc((void**)&d_kernel, kernel_size_bytes);

    cudaMemcpy(d_imgin, imgin->data, img_size_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_kernel, kernel->data, kernel_size_bytes, cudaMemcpyHostToDevice);

    int threadsPerBlock = 256;

    int blocksPerGrid = (imgin->ncols + threadsPerBlock - 1) / threadsPerBlock;
    
    convolveVertKernel<<<blocksPerGrid, threadsPerBlock>>>(
        d_imgin, d_imgout, d_kernel, kernel->width, imgin->ncols, imgin->nrows);

    cudaMemcpy(imgout->data, d_imgout, img_size_bytes, cudaMemcpyDeviceToHost);

    cudaFree(d_imgin);
    cudaFree(d_imgout);
    cudaFree(d_kernel);
}

#ifdef __cplusplus
}
#endif