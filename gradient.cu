#include <iostream>
#include <fstream>

__global__ void gradient(int width, int height, unsigned char* dest) {
    int x = blockDim.x * blockIdx.x + threadIdx.x;
    int y = blockDim.y * blockIdx.y + threadIdx.y;

    if(x >= width || y >= height) return; 
    
    int idx = (y * width + x) * 3;

    dest[idx + 0] = (unsigned char)((x / (float)width) * 255);   
    dest[idx + 1] = (unsigned char)((y / (float)height) * 255); 
    dest[idx + 2] = (unsigned char)(((x + y) / (float)(width + height)) * 255);
}


int main() {

    int width = 512;
    int height = 512;

    int img_size = width * height * 3;
    unsigned char dest[img_size];
    
    unsigned char* dest_d;
    cudaMalloc(&dest_d, img_size * sizeof(char));
    dim3 threadsPerBlock(16, 16);
    dim3 numBlocks((width + threadsPerBlock.x - 1) / threadsPerBlock.x, 
        (height + threadsPerBlock.y - 1) / threadsPerBlock.y);
    gradient<<<numBlocks, threadsPerBlock>>>(width, height, dest_d);
    cudaMemcpy(dest, dest_d, img_size * sizeof(char), cudaMemcpyDeviceToHost);
    cudaFree(dest_d);

    std::ofstream fout("gradient.ppm", std::ios::binary);
    fout << "P6\n" << width << " " << height << "\n255\n";
    fout.write(reinterpret_cast<char*>(dest), img_size);
    fout.close();

    std::cout << "Wrote gradient.ppm\n";
    
}