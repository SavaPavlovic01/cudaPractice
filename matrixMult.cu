__global__ void matrixMultKernel(float* a, float* b, int width, float* dest) {
    int row = blockDim.y * blockIdx.y + threadIdx.y;
    int col = blockDim.x * blockIdx.x + threadIdx.x;

    if(row >= width || col >= width) return;

    int index = row * width + col;
    float val = 0;
    for(int i = 0; i < width; i++) {
        val += a[row * width + i] * b[i * width + col];
    }

    dest[index] = val;
} 

#define TILE_WIDTH 4
// BLOCK_SIZE == TILE_WIDTH
__global__ void matrixMultTiling(float* a, float* b, float* dest, int width) {
    __shared__ float aShared[TILE_WIDTH][TILE_WIDTH];
    __shared__ float bShared[TILE_WIDTH][TILE_WIDTH];

    int i = blockDim.x * blockId.y + threadIdx.x;
    int j = blockDim.x * blockId.x + threadIdx.x;

    float val = 0;
    for(int iter = 0; iter < width / TILE_WIDTH; iter++){
        aShared[threadIdx.y][threadIdx.x] = a[i * width + iter * TILE_WIDTH + threadIdx.x];
        bShared[threadIdx.y][threadIdx.x] = b[(iter * TILE_WIDTH + threadIdx.y) * width + j];

        __synchthreads();

        for(int i = 0; i < TILE_WIDTH; i++) {
            val += aShared[threadIdx.y][i] * bShared[i][threadIdx.x];
        }

        __synchthreads();
    }

    dest[i * width + j] = val;
}

void matrixMult(float* a_h, float* b_h, float* dest_h, int width) {

    float* a_d, *b_d, *d_d;
    int matrixSize =  sizeof(float) * width * width;
    cudaMalloc(&a_d, matrixSize);
    cudaMalloc(&b_d, matrixSize);
    cudaMalloc(&d_d, matrixSize);

    cudaMemcpy(a_d, a_h, matrixSize, cudaMemcpyHostToDevice);
    cudaMemcpy(b_d, b_h, matrixSize, cudaMemcpyHostToDevice);

    dim3 threadCount(16, 16);
    dim3 blockCount((width + threadCount.x - 1) / threadCount.x, (width + threadCount.y - 1) / threadCount.y);

    matrixMultKernel<<<blockCount, threadCount>>>(a_d, b_d, width, d_d);

    cudaDeviceSynchronize();

    cudaMemcpy(dest_h, d_d, matrixSize, cudaMemcpyDeviceToHost);
    cudaFree(a_d);
    cudaFree(b_d);
    cudaFree(d_d);
}

int main() {
    float a[16];
    float b[16];
    float dest[16];

    for(int i = 0; i < 16; i ++) {
        a[i] = i;
        b[i] = 2 * i;
    }

    matrixMult(a, b, dest, 4);
    for(int i = 0; i < 16; i++) {
        std::cout<<dest[i]<<std::endl;
    }
    return 0;
}