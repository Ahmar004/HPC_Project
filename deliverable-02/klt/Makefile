######################################################################
# Choose your favorite C compiler
CC = gcc
NVCC = nvcc

######################################################################
# Flags
FLAG1 = -DNDEBUG
# FLAG2 = -DKLT_USE_QSORT
CFLAGS = $(FLAG1) $(FLAG2)

######################################################################
EXAMPLES = example1.c example2.c example3.c example4.c example5.c
ARCH_C = convolve.c error.c pnmio.c pyramid.c selectGoodFeatures.c \
         storeFeatures.c trackFeatures.c klt.c klt_util.c writeFeatures.c
ARCH_CU = selectGoodFeatures_cuda.cu
LIB = -L/usr/local/lib -L/usr/lib

######################################################################
.SUFFIXES: .c .o .cu

all: lib $(EXAMPLES:.c=)

######################################################################
# Compilation rules
.c.o:
	$(CC) -c $(CFLAGS) $<

.cu.o:
	$(NVCC) -c $< -o $@ -Xcompiler -fPIC

######################################################################
# Build static library
lib: $(ARCH_C:.c=.o) $(ARCH_CU:.cu=.o)
	rm -f libklt.a
	ar ruv libklt.a $(ARCH_C:.c=.o) $(ARCH_CU:.cu=.o)
	rm -f *.o

######################################################################
# Example programs (link with CUDA)
example1: libklt.a
	$(NVCC) -O3 $(CFLAGS) -o $@ example1.c -L. -lklt $(LIB) -lm -lcudart

example2: libklt.a
	$(NVCC) -O3 $(CFLAGS) -o $@ example2.c -L. -lklt $(LIB) -lm -lcudart

example3: libklt.a
	$(NVCC) -O3 $(CFLAGS) -o $@ example3.c -L. -lklt $(LIB) -lm -lcudart

example4: libklt.a
	$(NVCC) -O3 $(CFLAGS) -o $@ example4.c -L. -lklt $(LIB) -lm -lcudart

example5: libklt.a
	$(NVCC) -O3 $(CFLAGS) -o $@ example5.c -L. -lklt $(LIB) -lm -lcudart

######################################################################
depend:
	makedepend $(ARCH_C) $(ARCH_CU) $(EXAMPLES)

clean:
	rm -f *.o *.a $(EXAMPLES:.c=) *.tar *.tar.gz libklt.a \
	      feat*.ppm features.ft features.txt
