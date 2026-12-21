#include <iostream>

#define TILE_WIDTH 16
__global__ void conway(bool* board, bool* nextState, int width) {
    __shared__ bool bShared[TILE_WIDTH][TILE_WIDTH];

    int i = blockDim.y * blockIdx.y + threadIdx.y;
    int j = blockDim.x * blockIdx.x + threadIdx.x;

    bShared[]
}