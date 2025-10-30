/**********************************************************************
Finds the 150 best features in an image and tracks them through the
next two images.
This version contains timing code for both CPU and GPU execution.
**********************************************************************/

#include <stdlib.h>
#include <stdio.h>
#include "pnmio.h"
#include "klt.h"

// USE_GPU will be defined by the Makefile when compiling the GPU version
#ifdef USE_GPU
  #include <cuda_runtime.h> // For CUDA events
#else
  #include <time.h>         // For standard C clock()
#endif

int main()
{
    // ======================================================================
    // TIMING SECTION BEGIN
    // ======================================================================

#ifdef USE_GPU
    // --- GPU Timing Setup ---
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    printf("\n--- Timing GPU Execution ---\n");
    cudaEventRecord(start, 0);
#else
    // --- CPU Timing Setup ---
    clock_t start, stop;
    printf("\n--- Timing CPU Execution ---\n");
    start = clock();
#endif

    unsigned char *img1, *img2;
    char fnamein[100], fnameout[100];
    KLT_TrackingContext tc;
    KLT_FeatureList fl;
    KLT_FeatureTable ft;
    int nFeatures = 300, nFrames = 10;
    int ncols, nrows;
    int i;

    tc = KLTCreateTrackingContext();
    fl = KLTCreateFeatureList(nFeatures);
    ft = KLTCreateFeatureTable(nFrames, nFeatures);
    tc->sequentialMode = TRUE;
    tc->writeInternalImages = FALSE;
    tc->affineConsistencyCheck = -1;

    img1 = pgmReadFile("size1x/img0.pgm", NULL, &ncols, &nrows);
    img2 = (unsigned char *) malloc(ncols*nrows*sizeof(unsigned char));

    KLTSelectGoodFeatures(tc, img1, ncols, nrows, fl);
    KLTStoreFeatureList(fl, ft, 0);
    KLTWriteFeatureListToPPM(fl, img1, ncols, nrows, "feat0.ppm");


    // --- Main Processing Loop ---
    for (i = 1 ; i < nFrames ; i++)  {
        sprintf(fnamein, "size1x/img%d.pgm", i);
        pgmReadFile(fnamein, img2, &ncols, &nrows);
        KLTTrackFeatures(tc, img1, img2, ncols, nrows, fl);
        KLTStoreFeatureList(fl, ft, i);
        sprintf(fnameout, "feat%d.ppm", i);
        KLTWriteFeatureListToPPM(fl, img2, ncols, nrows, fnameout);
    }

    KLTWriteFeatureTable(ft, "features.txt", "%5.1f");
    KLTWriteFeatureTable(ft, "features.ft", NULL);

    KLTFreeFeatureTable(ft);
    KLTFreeFeatureList(fl);
    KLTFreeTrackingContext(tc);
    free(img1);
    free(img2);

#ifdef USE_GPU
    // --- GPU Timing Calculation ---
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    printf("\n\n\nGPU Execution Time: %f seconds\n\n\n", milliseconds / 1000.0);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
#else
    // --- CPU Timing Calculation ---
    stop = clock();
    double time_spent = (double)(stop - start) / CLOCKS_PER_SEC;
    printf("\n\n\nCPU Execution Time: %f seconds\n\n\n", time_spent);
#endif

    // ======================================================================
    // TIMING SECTION END
    // ======================================================================

    return 0;
}
