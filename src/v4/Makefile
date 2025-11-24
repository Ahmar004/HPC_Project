###############################
# Choose your favorite C compiler
#CC = gcc
CC = nvc

###############################
# -DNDEBUG prevents the assert() statements from being included in the code.
FLAG1 = -DNDEBUG

###############################
# Add C flags here

######################################################################
# Add C flags here.
CFLAGS = -acc -cuda -O3 $(FLAG1) $(FLAG2)

CFLAGS_GPU = -DGPU_CODE_ONLY -acc -cuda -O3 $(FLAG1) $(FLAG2)

###############################
EXAMPLES = example3.c
ARCH = convolve.c error.c pnmio.c pyramid.c selectGoodFeatures.c \
       storeFeatures.c trackFeatures.c klt.c klt_util.c writeFeatures.c
LIB = -L/usr/local/lib -L/usr/lib

.SUFFIXES:  .c .o

all: cpu gpu

cpu: lib_cpu example3_cpu

gpu: lib_gpu example3_gpu


###############################
# CPU RULES
###############################
.c.o:
	$(CC) -c $(CFLAGS_CPU) $<

lib_cpu: $(ARCH:.c=.o)
	rm -f libklt_cpu.a
	ar ruv libklt_cpu.a $(ARCH:.c=.o)
	rm -f *.o

example3_cpu: libklt_cpu.a
	$(CC) -O3 $(CFLAGS_CPU) -o example3_cpu example3.c -L. -lklt_cpu $(LIB) -lm


clean:
	rm -f *.o *.a $(EXAMPLES:.c=) *.tar *.tar.gz libklt.a \
	      cpu_outputs/feat*.ppm cpu_outputs/features.ft cpu_outputs/features.txt \
			gpu_outputs/feat*.ppm gpu_outputs/features.ft gpu_outputs/features.txt



clean:
	rm -f *.o *.a example3_cpu example3_gpu *.tar *.tar.gz \
	      cpu_outputs/* gpu_outputs/*
