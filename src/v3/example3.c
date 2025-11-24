/**********************************************************************
Finds the 150 best features in an image and tracks them through the
next frames.
This version times only the KLTTrackFeatures() section for CPU and GPU.
**********************************************************************/

#include <stdlib.h>
#include <stdio.h>
#include "klt.h"
#include <string.h>
#include "pnmio.h"

#ifdef USE_GPU
  #include <cuda_runtime.h>
  extern void initKLTGPU(int maxWidth, int maxHeight);
  extern void cleanupKLTGPU();
#else
  #include <time.h>
#endif

int main()
{
    unsigned char *img1 = NULL, *img2 = NULL, *tmp_alloc = NULL;
    char fnamein[100], fnameout[100];
    KLT_TrackingContext tc;
    KLT_FeatureList fl;
    KLT_FeatureTable ft;
    int nFeatures = 150, nFrames = 10;
    int ncols = 0, nrows = 0;
    int i;

    tc = KLTCreateTrackingContext();
    fl = KLTCreateFeatureList(nFeatures);
    ft = KLTCreateFeatureTable(nFrames, nFeatures);
    tc->sequentialMode = TRUE;
    tc->writeInternalImages = FALSE;
    tc->affineConsistencyCheck = -1;

    // --- Read first frame (will allocate internally)
    tmp_alloc = pgmReadFile("size5x/img0_size5x.pgm", NULL, &ncols, &nrows);
    if (!tmp_alloc) {
        fprintf(stderr, "Error: failed to read initial image\n");
        return 1;
    }

#ifdef USE_GPU

    // Allocate pinned host memory for faster H↔D transfers
    cudaMallocHost((void**)&img1, (size_t)ncols * nrows);
    cudaMallocHost((void**)&img2, (size_t)ncols * nrows);
    memcpy(img1, tmp_alloc, (size_t)ncols * nrows);
    free(tmp_alloc);

    // Initialize GPU persistent buffers once
    initKLTGPU(ncols, nrows);

    // Optional warm-up
    cudaFree(0);
#else
    img1 = tmp_alloc;
    img2 = (unsigned char *) malloc((size_t)ncols * nrows);
#endif

    // --- Detect initial features
    KLTSelectGoodFeatures(tc, img1, ncols, nrows, fl);
    KLTStoreFeatureList(fl, ft, 0);
    //KLTWriteFeatureListToPPM(fl, img1, ncols, nrows, "feat0.ppm");

    // ======================================================================
    // TIMING SECTION: only around KLTTrackFeatures()
    // ======================================================================
#ifdef USE_GPU
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    float total_ms = 0.0f;
    printf("\n--- Timing GPU Tracking Only ---\n");
#else
    clock_t start, stop;
    double total_cpu_time = 0.0;
    printf("\n--- Timing CPU Tracking Only ---\n");
#endif

    for (i = 1; i < nFrames; i++) {
        sprintf(fnamein, "size5x/img%d_size5x.pgm", i);
        if (pgmReadFile(fnamein, img2, &ncols, &nrows) == NULL) {
            fprintf(stderr, "Error reading %s\n", fnamein);
            break;
        }

#ifdef USE_GPU
        cudaEventRecord(start, 0);
#else
        start = clock();
#endif

        //  core tracking (the optimized part)
        KLTTrackFeatures(tc, img1, img2, ncols, nrows, fl);

#ifdef USE_GPU
        cudaEventRecord(stop, 0);
        cudaEventSynchronize(stop);
        float ms = 0;
        cudaEventElapsedTime(&ms, start, stop);
        total_ms += ms;
#else
        stop = clock();
        total_cpu_time += (double)(stop - start) / CLOCKS_PER_SEC;
#endif

        // --- (I/O not timed) ---
        KLTStoreFeatureList(fl, ft, i);
        sprintf(fnameout, "feat%d.ppm", i);
        //KLTWriteFeatureListToPPM(fl, img2, ncols, nrows, fnameout);

        // Swap buffers for next frame
        unsigned char *tmp = img1;
        img1 = img2;
        img2 = tmp;
    }

#ifdef USE_GPU
    printf("\nGPU tracking total time (frames 1–%d): %.4f seconds\n", nFrames - 1, total_ms / 1000.0f);
    printf("Average per-frame GPU tracking: %.4f ms/frame\n\n", total_ms / (float)(nFrames - 1));
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
#else
    printf("\nCPU tracking total time (frames 1–%d): %.4f seconds\n", nFrames - 1, total_cpu_time);
    printf("Average per-frame CPU tracking: %.4f ms/frame\n\n", (total_cpu_time * 1000.0) / (nFrames - 1));
#endif

    // ======================================================================
    // Cleanup
    // ======================================================================
    KLTWriteFeatureTable(ft, "features.txt", "%5.1f");
    KLTWriteFeatureTable(ft, "features.ft", NULL);
    KLTFreeFeatureTable(ft);
    KLTFreeFeatureList(fl);
    KLTFreeTrackingContext(tc);

#ifdef USE_GPU
    cleanupKLTGPU();/*  */
    cudaFreeHost(img1);
    cudaFreeHost(img2);
#else
    free(img1);
    free(img2);
#endif

    return 0;
}

