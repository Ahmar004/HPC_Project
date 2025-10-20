# Compiler definitions
NVCC = nvcc
CC = gcc

# Standard C flags. -I. tells the compiler to look in the current directory for headers.
CFLAGS = -O3 -DNDEBUG -I.

# CUDA flags
# Make sure sm_75 is supported by your GPU, or change it.
NVCCFLAGS = -O3 -arch=sm_75 -I.

# --- SOURCE FILES ---
# C source files that DO NOT include any CUDA headers
C_SRCS = error.c pnmio.c pyramid.c selectGoodFeatures.c \
         storeFeatures.c trackFeatures.c klt.c klt_util.c writeFeatures.c

# CUDA C++ source files (any file that is .cu or includes a CUDA header)
CU_SRCS = convolve.cu klt_kernels.cu

# Main program source file
MAIN_SRC = example3.c

# Generate object file names
C_OBJS = $(C_SRCS:.c=.o)
CU_OBJS = $(CU_SRCS:.cu=.o)
MAIN_OBJ = $(MAIN_SRC:.c=.o)

# Executable names
EXEC_CPU = example3_cpu
EXEC_GPU = example3_gpu

# Standard library linking
LIBS = -lm

# --- TARGETS ---

# Default target: build the GPU version
all: $(EXEC_GPU) $(EXEC_CPU)

# --- TIMING TARGETS ---
time_cpu: $(EXEC_CPU)
	./$(EXEC_CPU)

time_gpu: $(EXEC_GPU)
	./$(EXEC_GPU)

# --- BUILD RULES ---
# Rule to build the GPU version
$(EXEC_GPU): $(C_OBJS) $(CU_OBJS) $(MAIN_SRC)
	@echo "--- Building GPU executable ---"
	# Compile main with the USE_GPU flag
	$(NVCC) $(NVCCFLAGS) -DUSE_GPU -c $(MAIN_SRC) -o $(MAIN_OBJ)
	# Link everything with nvcc
	$(NVCC) $(NVCCFLAGS) $(C_OBJS) $(CU_OBJS) $(MAIN_OBJ) -o $(EXEC_GPU) $(LIBS)

# Rule to build the CPU version
$(EXEC_CPU): $(C_OBJS) $(CU_OBJS) $(MAIN_SRC)
	@echo "--- Building CPU executable ---"
	# Compile main without the USE_GPU flag
	$(NVCC) $(NVCCFLAGS) -c $(MAIN_SRC) -o $(MAIN_OBJ)
	# Link everything with nvcc, but WITHOUT the USE_GPU flag in convolve.cu's compilation
	$(NVCC) $(NVCCFLAGS) $(C_OBJS) $(CU_OBJS) $(MAIN_OBJ) -o $(EXEC_CPU) $(LIBS)


# --- GENERAL COMPILATION RULES ---
# This rule is used by both CPU and GPU builds for the shared C files
%.o: %.c
	@echo "Compiling C: $<"
	$(CC) $(CFLAGS) -c $< -o $@

# This rule is used by both CPU and GPU builds for the CUDA/mixed files
%.o: %.cu
	@echo "Compiling CUDA: $<"
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

# --- CLEAN RULE ---
clean:
	rm -f *.o *.a $(EXEC_CPU) $(EXEC_GPU) gmon.out feat*.ppm features.ft features.txt
