/**********************************************************************
Finds the 150 best features in an image and tracks them through the 
next two images.  The sequential mode is set in order to speed
processing.  The features are stored in a feature table, which is then
saved to a text file; each feature list is also written to a PPM file.
**********************************************************************/

#include <stdlib.h>
#include <stdio.h>
#include "pnmio.h"
#include "klt.h"

#include <time.h> // for clock_t
#include <cuda_runtime.h> // for cuda events

/* #define REPLACE */

float RunOnCPU()
{
  unsigned char *img1, *img2;
  char fnamein[100], fnameout[100];
  KLT_TrackingContext tc;
  KLT_FeatureList fl;
  KLT_FeatureTable ft;
  int nFeatures = 150, nFrames = 10;
  int ncols, nrows;
  int i;

  tc = KLTCreateTrackingContext();
  fl = KLTCreateFeatureList(nFeatures);
  ft = KLTCreateFeatureTable(nFrames, nFeatures);
  tc->sequentialMode = TRUE;
  tc->writeInternalImages = FALSE;
  tc->affineConsistencyCheck = -1;  /* set this to 2 to turn on affine consistency check */
 
  img1 = pgmReadFile("../../data/size1x/img0.pgm", NULL, &ncols, &nrows);
  img2 = (unsigned char *) malloc(ncols*nrows*sizeof(unsigned char));

  KLTSelectGoodFeatures(tc, img1, ncols, nrows, fl);
  KLTStoreFeatureList(fl, ft, 0);
  KLTWriteFeatureListToPPM(fl, img1, ncols, nrows, "cpu_outputs/feat0.ppm");

  // ==================== Start Timer ====================
  clock_t start = clock();

  for (i = 1 ; i < nFrames ; i++)  {
    sprintf(fnamein, "../../data/size1x/img%d.pgm", i);
    pgmReadFile(fnamein, img2, &ncols, &nrows);
    KLTTrackFeatures(tc, img1, img2, ncols, nrows, fl);
#ifdef REPLACE
    KLTReplaceLostFeatures(tc, img2, ncols, nrows, fl);
#endif
    KLTStoreFeatureList(fl, ft, i);
    sprintf(fnameout, "cpu_outputs/feat%d.ppm", i);
    //KLTWriteFeatureListToPPM(fl, img2, ncols, nrows, fnameout);
  }

  // ==================== End Timer ====================
  clock_t end = clock();
  float CPUTime = (double)(end - start) / CLOCKS_PER_SEC;

  KLTWriteFeatureTable(ft, "cpu_outputs/features.txt", "%5.1f");
  KLTWriteFeatureTable(ft, "cpu_outputs/features.ft", NULL);

  KLTFreeFeatureTable(ft);
  KLTFreeFeatureList(fl);
  KLTFreeTrackingContext(tc);
  free(img1);
  free(img2);

  return CPUTime;
}

float RunOnGPU()
{
  unsigned char *img1, *img2;
  char fnamein[100], fnameout[100];
  KLT_TrackingContext tc;
  KLT_FeatureList fl;
  KLT_FeatureTable ft;
  int nFeatures = 150, nFrames = 10;
  int ncols, nrows;
  int i;

  tc = KLTCreateTrackingContext();
  fl = KLTCreateFeatureList(nFeatures);
  ft = KLTCreateFeatureTable(nFrames, nFeatures);
  tc->sequentialMode = TRUE;
  tc->writeInternalImages = FALSE;
  tc->affineConsistencyCheck = -1;  /* set this to 2 to turn on affine consistency check */
 
  img1 = pgmReadFile("../../data/size3x/img0.pgm", NULL, &ncols, &nrows);
  img2 = (unsigned char *) malloc(ncols*nrows*sizeof(unsigned char));

  KLTSelectGoodFeatures(tc, img1, ncols, nrows, fl);
  KLTStoreFeatureList(fl, ft, 0);
  KLTWriteFeatureListToPPM(fl, img1, ncols, nrows, "gpu_outputs/feat0.ppm");

  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  // ==================== Start Timer ====================
  cudaEventRecord(start, 0);
//#pragma acc data copyin(img1[0:ncols*nrows], img2[0:ncols*nrows]) copy(fl[0:nFeatures])
//#pragma acc parallel loop
{
  for (i = 1 ; i < nFrames ; i++)  {
    sprintf(fnamein, "../../data/size3x/img%d.pgm", i);
    pgmReadFile(fnamein, img2, &ncols, &nrows);
    KLTTrackFeatures(tc, img1, img2, ncols, nrows, fl);
    KLTStoreFeatureList(fl, ft, i);
    sprintf(fnameout, "gpu_outputs/feat%d.ppm", i);
    //KLTWriteFeatureListToPPM(fl, img2, ncols, nrows, fnameout);
  }
}
  // ==================== Stop Timer ====================
  cudaEventRecord(stop, 0);
  cudaEventSynchronize(stop);
  
  float GPUTime;
  cudaEventElapsedTime(&GPUTime, start, stop);
  GPUTime /= 1000.0;

  KLTWriteFeatureTable(ft, "gpu_outputs/features.txt", "%5.1f");
  KLTWriteFeatureTable(ft, "gpu_outputs/features.ft", NULL);

  KLTFreeFeatureTable(ft);
  KLTFreeFeatureList(fl);
  KLTFreeTrackingContext(tc);
  free(img1);
  free(img2);

  return GPUTime;
}
#endif

int main()
{
  #ifdef GPU_CODE_ONLY
  float gpuTime = RunOnGPU();
  
  float cpuTime = 0;
  FILE *f = fopen("cpu_time.txt", "r");
  fscanf(f, "%f", &cpuTime);
  fclose(f);
  
  printf("CPU Time: %f\n", cpuTime);
  printf("GPU Time: %f\n", gpuTime);
  printf("Speedup: %f\n", cpuTime / gpuTime);

  #else
  float cpuTime = RunOnCPU();
  printf("CPU Time: %f\n", cpuTime);

int main()
{
  float cpuTime = RunOnCPU();
  float gpuTime = RunOnGPU();

  printf("CPU Time: %f\n", cpuTime);
  printf("GPU Time: %f\n", gpuTime);

  return 0;
}