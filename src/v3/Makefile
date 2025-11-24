# ===============================
# Makefile for Example3 Project
# ===============================

# Compilers
NVCC    = nvcc
CC      = gcc

# Flags
CFLAGS     = -O3 -DNDEBUG -I.
NVCCFLAGS  = -O3 -arch=sm_75 -I.

# Source files
C_SRCS  = error.c pnmio.c pyramid.c selectGoodFeatures.c \
           storeFeatures.c trackFeatures.c klt.c klt_util.c writeFeatures.c \
           convolve.c   # restored CPU-only version

# CUDA source files (only trackFeatures GPU kernels now)
CU_SRCS = trackFeaturesKernels.cu

# Main application
MAIN_SRC = example3.c

# Object files
C_OBJS  = $(C_SRCS:.c=.o)
CU_OBJS = $(CU_SRCS:.cu=.o)
MAIN_OBJ = $(MAIN_SRC:.c=.o)

# Executables
EXEC_GPU = example3_gpu
EXEC_CPU = example3_cpu

# Libraries
LIBS = -lm

# ===============================
# Targets
# ===============================

.PHONY: all clean run_cpu run_gpu

# Build both by default
all: $(EXEC_GPU) $(EXEC_CPU)

# ---------------------------------
# GPU Build
# ---------------------------------
$(EXEC_GPU): $(C_OBJS) $(CU_OBJS) $(MAIN_SRC)
	@echo "\n🔧 Building GPU version..."
	$(NVCC) $(NVCCFLAGS) -DUSE_GPU -c $(MAIN_SRC) -o $(MAIN_OBJ)
	$(NVCC) $(NVCCFLAGS) -DUSE_GPU $(C_OBJS) $(CU_OBJS) $(MAIN_OBJ) -o $(EXEC_GPU) $(LIBS)
	@echo "✅ Built $(EXEC_GPU)"

# ---------------------------------
# CPU Build (link with NVCC for symbol consistency)
# ---------------------------------
$(EXEC_CPU): $(C_OBJS) $(CU_OBJS) $(MAIN_SRC)
	@echo "\n🔧 Building CPU version..."
	$(CC) $(CFLAGS) -c $(MAIN_SRC) -o $(MAIN_OBJ)
	$(NVCC) $(NVCCFLAGS) $(C_OBJS) $(CU_OBJS) $(MAIN_OBJ) -o $(EXEC_CPU) $(LIBS)
	@echo "✅ Built $(EXEC_CPU)"

# ---------------------------------
# Compile rules
# ---------------------------------
%.o: %.c
	@echo "Compiling C: $<"
	$(CC) $(CFLAGS) -c $< -o $@

%.o: %.cu
	@echo "Compiling CUDA: $<"
	$(NVCC) $(NVCCFLAGS) -DUSE_GPU -c $< -o $@


# ---------------------------------
# Run shortcuts
# ---------------------------------
run_gpu: $(EXEC_GPU)
	@echo "\n🚀 Running GPU version..."
	./$(EXEC_GPU)

run_cpu: $(EXEC_CPU)
	@echo "\n🚀 Running CPU version..."
	./$(EXEC_CPU)

# ---------------------------------
# Clean
# ---------------------------------
clean:
	@echo "\n🧹 Cleaning up..."
	rm -f *.o $(EXEC_GPU) $(EXEC_CPU) feat*.ppm features.ft features.txt
	@echo "✅ Clean done!"

