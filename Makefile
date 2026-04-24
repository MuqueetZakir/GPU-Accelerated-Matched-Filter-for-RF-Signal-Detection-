NVCC     = nvcc
CXX      = g++
NVFLAGS  = -O2 -arch=sm_70 -lineinfo
CXXFLAGS = -O2 -lm

all: cpu_baseline gpu_naive gpu_optimized gpu_advanced

cpu_baseline: cpu_baseline.cpp
	$(CXX) $(CXXFLAGS) -o cpu_baseline cpu_baseline.cpp

gpu_naive: gpu_naive.cu
	$(NVCC) $(NVFLAGS) -o gpu_naive gpu_naive.cu

gpu_optimized: gpu_optimized.cu
	$(NVCC) $(NVFLAGS) -o gpu_optimized gpu_optimized.cu

gpu_advanced: gpu_advanced.cu
	$(NVCC) $(NVFLAGS) -o gpu_advanced gpu_advanced.cu

# Run in correct order: CPU first to produce cpu_output.bin,
# then GPU versions validate against it.
run: all
	@echo "\n--- Running CPU baseline (writes cpu_output.bin) ---"
	./cpu_baseline
	@echo "\n--- Running Naive GPU ---"
	./gpu_naive
	@echo "\n--- Running Optimized GPU ---"
	./gpu_optimized
	@echo "\n--- Running Advanced GPU ---"
	./gpu_advanced

clean:
	rm -f cpu_baseline gpu_naive gpu_optimized gpu_advanced cpu_output.bin
