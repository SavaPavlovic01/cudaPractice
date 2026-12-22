#include <cstdio>
#include <iostream>

constexpr int THREADS = 65536;
constexpr int PER_THREAD = 1024;

__global__ void sum_badKernel(float *src, float *dst, int n) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n)
        return;
    for (int i = 0; i < PER_THREAD; i++) {
        dst[t] += src[t * PER_THREAD + i];
    }
}

__global__ void sum_goodKernel(float *src, float *dst, int n) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n)
        return;
    for (int i = 0; i < PER_THREAD; i++) {
        dst[t] += src[i * PER_THREAD + t];
    }
}

void sum_bad(float *src, float *dst, int n) {
    float *src_kern, *dst_kern;
    cudaMalloc(&src_kern, sizeof(float) * n * PER_THREAD);
    cudaMalloc(&dst_kern, sizeof(float) * n);

    cudaMemcpy(src_kern, src, n * PER_THREAD * sizeof(float),
               cudaMemcpyHostToDevice);

    int threads = 256;
    int blocks = THREADS / threads;
    sum_badKernel<<<blocks, threads>>>(src_kern, dst_kern, n * PER_THREAD);

    cudaMemcpy(dst, dst_kern, sizeof(float) * n, cudaMemcpyDeviceToHost);
    cudaFree(src_kern);
    cudaFree(dst_kern);
}

void sum_good(float *src, float *dst, int n) {
    float *src_kern, *dst_kern;
    cudaMalloc(&src_kern, sizeof(float) * n * PER_THREAD);
    cudaMalloc(&dst_kern, sizeof(float) * n);

    cudaMemcpy(src_kern, src, n * PER_THREAD * sizeof(float),
               cudaMemcpyHostToDevice);

    sum_goodKernel<<<1, n>>>(src_kern, dst_kern, n * PER_THREAD);

    cudaMemcpy(dst, dst_kern, sizeof(float) * n, cudaMemcpyDeviceToHost);
    cudaFree(src_kern);
    cudaFree(dst_kern);
}

int main() {
    std::cout << "starting" << std::endl;
    constexpr int n = THREADS * PER_THREAD;
    float *src = (float *)malloc(sizeof(float) * n);
    float *dst = (float *)malloc(sizeof(float) * THREADS);
    std::cout << "Calling kernel" << std::endl;
    for (int i = 0; i < n; i++) {
        src[i] = 1.0f;
    }
    for (int i = 0; i < THREADS; i++)
        dst[i] = 0;

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    std::cout << "Calling kernel" << std::endl;
    cudaEventRecord(start);
    sum_bad(src, dst, THREADS);
    cudaEventRecord(stop);
    float time = 0;
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&time, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    std::cout << "done with kernel, elsapsed time " << time << std::endl;
    bool found_bad = false;
    for (int i = 0; i < THREADS; i++) {
        if (dst[i] != 1024.0) {
            std::cout << "Wrong value, expected 1024, found " << dst[i]
                      << " on index i = " << i << std::endl;
            found_bad = true;
        }
    }

    if (!found_bad) {
        std::cout << "All good" << std::endl;
    }

    return 0;
}