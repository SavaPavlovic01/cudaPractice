#include <iostream>
#include <fstream>
#include <cmath>

enum FractalType : int { MANDELBROT = 0, JULIA = 1 };

__device__ inline float2 pixelToComplex(int x, int y, int w, int h,
                                        float centerRe, float centerIm, float scale) {
    float aspect = (float)w / (float)h;
    float re = centerRe + ( ( (x / (float)w) * 2.0f - 1.0f) * scale );
    float im = centerIm + ( ( (y / (float)h) * 2.0f - 1.0f) * (scale / aspect) );
    return make_float2(re, im);
}

__device__ inline float smoothEscape(int iter, int maxIter, float zr, float zi) {
    if (iter >= maxIter) return 0.0f; 
    float mag = sqrtf(zr*zr + zi*zi);
    
    float nu = log2f(logf(mag) / logf(2.0f));
    float t = (iter + 1.0f - nu) / maxIter; 
    if (t < 0.f) t = 0.f; if (t > 1.f) t = 1.f;
    return t;
}

__device__ inline void palette(float t, unsigned char& r, unsigned char& g, unsigned char& b) {
    float rF, gF, bF;
    if (t < 0.5f) {
        float u = t * 2.0f;
        rF = 80.0f  + 120.0f * u;
        gF = 0.0f   + 180.0f * u;
        bF = 160.0f - 80.0f  * u;
    } else {
        float u = (t - 0.5f) * 2.0f;
        rF = 200.0f + 55.0f * u;
        gF = 180.0f + 60.0f * u;
        bF = 80.0f  + 60.0f * u;
    }
    if (t == 0.0f) { rF = gF = bF = 0.0f; } 
    r = (unsigned char)fminf(fmaxf(rF, 0.f), 255.f);
    g = (unsigned char)fminf(fmaxf(gF, 0.f), 255.f);
    b = (unsigned char)fminf(fmaxf(bF, 0.f), 255.f);
}

__global__ void fractalKernel(unsigned char* img, int width, int height,
                              FractalType type,
                              float centerRe, float centerIm, float scale,
                              float cRe, float cIm, int maxIter, float escapeRadius)
{
    int x = blockDim.x * blockIdx.x + threadIdx.x;
    int y = blockDim.y * blockIdx.y + threadIdx.y;
    if (x >= width || y >= height) return;

    float2 p = pixelToComplex(x, y, width, height, centerRe, centerIm, scale);

    float zr, zi, cr, ci;
    if (type == MANDELBROT) {
        zr = 0.0f; zi = 0.0f;
        cr = p.x;  ci = p.y;
    } else { 
        zr = p.x;  zi = p.y;
        cr = cRe;  ci = cIm;
    }

    const float escape2 = escapeRadius * escapeRadius;
    int iter = 0;
    for (; iter < maxIter; ++iter) {
        // z = z^2 + c
        float zr2 = zr*zr - zi*zi + cr;
        float zi2 = 2.0f * zr * zi + ci;
        zr = zr2; zi = zi2;
        if (zr*zr + zi*zi > escape2) break;
    }

    float t = smoothEscape(iter, maxIter, zr, zi);
    unsigned char R, G, B;
    palette(t, R, G, B);

    int idx = (y * width + x) * 3;
    img[idx + 0] = R;
    img[idx + 1] = G;
    img[idx + 2] = B;
}

int main() {
    const int   width = 1024, height = 768;
    const int   maxIter = 1000;
    const float escapeRadius = 2.0f;

    const FractalType type = MANDELBROT; 

    float centerRe = -0.5f, centerIm = 0.0f; 
    float scale    = 1.6f;                   

    float cRe = -0.8f, cIm = 0.156f;

    const size_t imgSize = (size_t)width * height * 3;
    unsigned char* img_h = new unsigned char[imgSize];
    unsigned char* img_d = nullptr;
    cudaMalloc(&img_d, imgSize);

    dim3 threads(16, 16);
    dim3 blocks( (width + threads.x - 1) / threads.x,
                 (height + threads.y - 1) / threads.y );

    fractalKernel<<<blocks, threads>>>(img_d, width, height,
                                       type, centerRe, centerIm, scale,
                                       cRe, cIm, maxIter, escapeRadius);
    cudaDeviceSynchronize();

    cudaMemcpy(img_h, img_d, imgSize, cudaMemcpyDeviceToHost);
    cudaFree(img_d);

    std::ofstream out("fractal.ppm", std::ios::binary);
    out << "P6\n" << width << " " << height << "\n255\n";
    out.write(reinterpret_cast<char*>(img_h), imgSize);
    out.close();

    delete[] img_h;
    std::cout << "Wrote fractal.ppm\n";
    return 0;
}