#include <cstdio>
#include <functional>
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

    int threads = 256;
    int blocks = THREADS / threads;
    sum_badKernel<<<blocks, threads>>>(src_kern, dst_kern, n * PER_THREAD);
    sum_goodKernel<<<blocks, threads>>>(src_kern, dst_kern, n * PER_THREAD);

    cudaMemcpy(dst, dst_kern, sizeof(float) * n, cudaMemcpyDeviceToHost);
    cudaFree(src_kern);
    cudaFree(dst_kern);
}

float run(std::function<void(float *, float *, int)> func, bool warmup,
          float *src, float *dst, int n) {
    if (warmup) {
        func(src, dst, n);
        return -1;
    } else {
        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        cudaEventRecord(start);
        func(src, dst, n);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float time = 0;
        cudaEventElapsedTime(&time, start, stop);
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        return time;
    }
}

void run_sim(std::function<void(float *, float *, int)> func, float *src,
             float *dst, int n) {
    run(func, true, src, dst, THREADS);
    float total = 0;
    constexpr float runs = 10;
    for (int i = 0; i < runs; i++)
        total += run(func, false, src, dst, THREADS);

    float avg = total / runs;

    std::cout << "Total time: " << total << ", average time: " << avg
              << ", effective bandwidth: " << 256 / avg << std::endl;
}

int main() {
    constexpr int n = THREADS * PER_THREAD;
    float *src = (float *)malloc(sizeof(float) * n);
    float *dst = (float *)malloc(sizeof(float) * THREADS);
    for (int i = 0; i < n; i++) {
        src[i] = 1.0f;
    }
    for (int i = 0; i < THREADS; i++)
        dst[i] = 0;

    run_sim(&sum_bad, src, dst, THREADS);
    run_sim(&sum_good, src, dst, THREADS);
    return 0;
}