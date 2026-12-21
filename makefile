NVCC = /usr/local/cuda/bin/nvcc
ARCH = sm_75

all: vecadd

vecadd: oldSrc/vecAdd.cu
	$(NVCC) -O3 -arch=$(ARCH) $< -o $@