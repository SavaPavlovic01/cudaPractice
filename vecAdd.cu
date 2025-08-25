%%writefile myVecAdd.cu
#include <iostream>

__global__ void vecAddKernel(float* a, float* b, float* dest, int n){
    int index = blockDim.x * blockIdx.x + threadIdx.x;
    if( index < n) {
        dest[index] = a[index] + b[index];
    }
}

void vecAdd(float* a_h, float* b_h, float* dest_h, int n) {
    float* a_d, *b_d, *dest_d;
    cudaMalloc(&a_d,  n * sizeof(float));
    cudaMalloc(&b_d,  n * sizeof(float));
    cudaMalloc(&dest_d,  n * sizeof(float));
    
    cudaMemcpy(a_d, a_h, n* sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(b_d, b_h, n* sizeof(float), cudaMemcpyHostToDevice);
    vecAddKernel<<<ceil(n / 256.0), 256.0>>>(a_d, b_d, dest_d, n);

    cudaMemcpy(dest_h, dest_d, n * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(a_d);
    cudaFree(b_d);
    cudaFree(dest_d);
}

int main() {
    float a[256];
    float b[256];
    float dest[256];

    for(int i = 0; i < 256; i++){
        a[i] = i;
        b[i] = i * 2;
    }

    vecAdd(a, b, dest, 256);
    for(int i = 0; i < 256; i++) {
        std::cout<<dest[i]<<std::endl;
    }
}