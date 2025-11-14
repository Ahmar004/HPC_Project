######################################################################
# Choose your favorite C compiler
#CC = gcc
CC = nvc

######################################################################
# -DNDEBUG prevents the assert() statements from being included in the code.
FLAG1 = -DNDEBUG

######################################################################
# -DKLT_USE_QSORT forces to use standard qsort() instead of custom quicksort (which runs faster on some machines bcz of special datastructures)
# FLAG2 = -DKLT_USE_QSORT

######################################################################
# Add C flags here.
CFLAGS = -acc -cuda -O3 $(FLAG1) $(FLAG2)

######################################################################
EXAMPLES = example3.c
ARCH = convolve.c error.c pnmio.c pyramid.c selectGoodFeatures.c \
       storeFeatures.c trackFeatures.c klt.c klt_util.c writeFeatures.c
LIB = -L/usr/local/lib -L/usr/lib

.SUFFIXES:  .c .o

all:  lib $(EXAMPLES:.c=)

.c.o:
	$(CC) -c $(CFLAGS) $<

lib: $(ARCH:.c=.o)
	rm -f libklt.a
	ar ruv libklt.a $(ARCH:.c=.o)
	rm -f *.o

example3: libklt.a
	$(CC) -O3 $(CFLAGS) -o $@ $@.c -L. -lklt $(LIB) -lm

depend:
	makedepend $(ARCH) $(EXAMPLES)

clean:
	rm -f *.o *.a $(EXAMPLES:.c=) *.tar *.tar.gz libklt.a \
	      cpu_outputs/feat*.ppm cpu_outputs/features.ft cpu_outputs/features.txt \
			gpu_outputs/feat*.ppm gpu_outputs/features.ft gpu_outputs/features.txt


