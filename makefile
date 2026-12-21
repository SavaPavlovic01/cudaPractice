NVCC = /usr/local/cuda/bin/nvcc
ARCH = sm_75

all: sumLayout

sumLayout: src/sum_layouts.cu
	$(NVCC) -O3 -arch=$(ARCH) $< -o $@