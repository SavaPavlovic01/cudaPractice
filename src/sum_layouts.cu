#include <cstdio>
#include <cstdlib>
#include <iostream>

constexpr int THREADS = 65536;
constexpr int PER_THREAD = 1024;

// Each thread reads a contiguous chunk, so neighboring threads are far apart
__global__ void sum_badKernel(const float *__restrict__ src,
                              const float *__restrict__ dst, int n) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n)
        return;
    float res = 0;
    for (int i = 0; i < PER_THREAD; i++) {
        res += src[t * PER_THREAD + i];
    }
    dst[t] = res;
}

__global__ void sum_goodKernel(const float *__restrict__ src,
                               const float *__restrict__ dst, int n) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n)
        return;
    float res = 0;
    for (int i = 0; i < PER_THREAD; i++) {
        res += src[i * THREADS + t];
    }
    dst[t] = res;
}

using Kernel = void (*)(float *, float *, int);

void check(cudaError_t err) {
    if (err != cudaSuccess) {
        std::cerr << "CUDA error: " << cudaGetErrorString(err) << std::endl;
        std::exit(1);
    }
}

void run_sim(const char *name, Kernel kernel, float *src_kern,
             float *dst_kern) {
    constexpr int threads = 256;
    constexpr int blocks = THREADS / threads;
    constexpr int runs = 10;

    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));

    float total = 0;
    for (int i = -1; i < runs; i++) { // i == -1 is the warmup
        check(cudaMemset(dst_kern, 0, sizeof(float) * THREADS));

        check(cudaEventRecord(start));
        kernel<<<blocks, threads>>>(src_kern, dst_kern, THREADS);
        check(cudaGetLastError());
        check(cudaEventRecord(stop));
        check(cudaEventSynchronize(stop));

        float time = 0;
        check(cudaEventElapsedTime(&time, start, stop));
        if (i >= 0)
            total += time;
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));

    // Sanity check: every output should equal PER_THREAD
    float *dst = (float *)malloc(sizeof(float) * THREADS);
    check(cudaMemcpy(dst, dst_kern, sizeof(float) * THREADS,
                     cudaMemcpyDeviceToHost));
    int wrong = 0;
    for (int i = 0; i < THREADS; i++)
        if (dst[i] != PER_THREAD)
            wrong++;
    free(dst);

    float avg_ms = total / runs;
    double bytes = double(sizeof(float)) * THREADS * PER_THREAD;
    double gb_per_s = bytes / 1e6 / avg_ms; // MB per ms = GB per s

    std::cout << name << ": average " << avg_ms << " ms, " << gb_per_s
              << " GB/s of input, wrong outputs: " << wrong << std::endl;
}

int main() {
    constexpr int n = THREADS * PER_THREAD;

    float *src = (float *)malloc(sizeof(float) * n);
    for (int i = 0; i < n; i++)
        src[i] = 1.0f;

    float *src_kern, *dst_kern;
    check(cudaMalloc(&src_kern, sizeof(float) * n));
    check(cudaMalloc(&dst_kern, sizeof(float) * THREADS));
    check(cudaMemcpy(src_kern, src, sizeof(float) * n, cudaMemcpyHostToDevice));

    run_sim("bad", sum_badKernel, src_kern, dst_kern);
    run_sim("good", sum_goodKernel, src_kern, dst_kern);

    check(cudaFree(src_kern));
    check(cudaFree(dst_kern));
    free(src);
    return 0;
}