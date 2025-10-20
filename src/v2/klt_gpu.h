#ifndef _KLT_GPU_H_
#define _KLT_GPU_H_

// This header now includes the definition for ConvolutionKernel
#include "convolve.h"

// This 'extern "C"' block is CRITICAL for linking C and C++ code.
#ifdef __cplusplus
extern "C" {
#endif

void convolveImageHorizGPU(
    _KLT_FloatImage imgin,
    ConvolutionKernel *kernel,
    _KLT_FloatImage imgout);

void convolveImageVertGPU(
    _KLT_FloatImage imgin,
    ConvolutionKernel *kernel,
    _KLT_FloatImage imgout);

#ifdef __cplusplus
}
#endif

#endif