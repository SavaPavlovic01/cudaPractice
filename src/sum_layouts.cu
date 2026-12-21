#include <iostream>
#include <cstdio>

constexpr int THREADS = 65536;
constexpr int PER_THREAD = 1024;

__global__ void sum_badKernel(float *src, float *dst, int n)
{
    int t = threadIdx.x;
    if (t >= n)
        return;
    for (int i = 0; i < PER_THREAD; i++)
    {
        dst[t] += src[t * PER_THREAD + i];
    }
}

__global__ void sum_goodKernel(float *src, float *dst, int n)
{
    int t = threadIdx.x;
    if (t >= n)
        return;
    for (int i = 0; i < PER_THREAD; i++)
    {
        dst[t] += src[i * PER_THREAD + t];
    }
}

void sum_bad(float *src, float *dst, int n)
{
    float *src_kern, *dst_kern;
    cudaMalloc(&src_kern, sizeof(float) * n);
    cudaMalloc(&dst_kern, sizeof(float) * (n / PER_THREAD));

    cudaMemcpy(src_kern, src, n * sizeof(float), cudaMemcpyHostToDevice);

    sum_badKernel<<<1, n>>>(src_kern, dst_kern, n);

    cudaMemcpy(dst, dst_kern, sizeof(float) * (n / PER_THREAD), cudaMemcpyDeviceToHost);
    cudaFree(src_kern);
    cudaFree(dst_kern);
}

void sum_good(float *src, float *dst, int n)
{
    float *src_kern, *dst_kern;
    cudaMalloc(&src_kern, sizeof(float) * n);
    cudaMalloc(&dst_kern, sizeof(float) * (n / PER_THREAD));

    cudaMemcpy(src_kern, src, n * sizeof(float), cudaMemcpyHostToDevice);

    sum_goodKernel<<<1, n>>>(src_kern, dst_kern, n);

    cudaMemcpy(dst, dst_kern, sizeof(float) * (n / PER_THREAD), cudaMemcpyDeviceToHost);
    cudaFree(src_kern);
    cudaFree(dst_kern);
}

int main()
{
    std::cout << "starting" << std::endl;
    fflush(stdout);
    constexpr int n = THREADS * 1024;
    float src[n];
    float dst[THREADS];
    std::cout << "Calling kernel" << std::endl;
    fflush(stdout);
    for (int i = 0; i < n; i++)
    {
        std::cout << "i = " << i << std::endl;
        fflush(stdout);
        src[i] = 1;
    }
    std::cout << "Calling kernel" << std::endl;
    fflush(stdout);
    sum_bad(src, dst, n);
    std::cout << "done with kernel" << std::endl;
    fflush(stdout);
    bool found_bad = false;
    for (int i = 0; i < THREADS; i++)
    {
        if (dst[i] != 1024.0)
        {
            std::cout << "Wrong value, expected 1024, found " << dst[i] << " on index i = " << i << std::endl;
            fflush(stdout);
            found_bad = true;
        }
    }

    if (!found_bad)
    {
    }
    std::cout << "All good" << std::endl;
    fflush(stdout);

    std::cout << "All good" << std::endl;
    return 0;
}