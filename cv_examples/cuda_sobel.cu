/*
 * cuda_sobel.cu
 *
 * Implements Sobel Edge Detection.
 *
 * Computes Gradient-X (Gx) and Gradient-Y (Gy) using 3x3 Sobel filters
 * and outputs the Magnitude = sqrt(Gx^2 + Gy^2).
 *
 * Sobel X:
 * -1  0  1
 * -2  0  2
 * -1  0  1
 *
 * Sobel Y:
 * -1 -2 -1
 *  0  0  0
 *  1  2  1
 *
 * This kernel demonstrates:
 * - Direct 2D stencil applicaiton.
 * - Texture Memory usage could be applied here (via __ldg generic load or
 * texture objects) but we will stick to standard pointers with boundary checks
 * for clarity. Note: `__ldg(ptr)` is a useful intrinsic for read-only global
 * memory to force path through texture cache.
 */

#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>

__global__ void sobelKernel(const float *__restrict__ input,
                            float *__restrict__ output, int width, int height) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;

  if (x < width && y < height) {
    float Gx = 0.0f;
    float Gy = 0.0f;

    // Sobel Filters
    // We can unroll loops for speed 3x3
    // We need 3x3 neighborhood centered at (x,y)

    // Loop dy=-1 to 1, dx=-1 to 1
    // (Clamping to boundary)

    // Define filters locally (registers)
    float kx[3][3] = {{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}};

    float ky[3][3] = {{-1, -2, -1}, {0, 0, 0}, {1, 2, 1}};

    for (int j = -1; j <= 1; ++j) {
      for (int i = -1; i <= 1; ++i) {
        int nx = min(max(x + i, 0), width - 1); // Clamp
        int ny = min(max(y + j, 0), height - 1);

        // Use __ldg to hint read-only standard cache
        float val = __ldg(&input[ny * width + nx]);

        Gx += val * kx[j + 1][i + 1];
        Gy += val * ky[j + 1][i + 1];
      }
    }

    float mag = sqrtf(Gx * Gx + Gy * Gy);
    output[y * width + x] = mag;
  }
}

extern "C" void launch_sobel(const float *input, float *output, int width,
                             int height) {
  dim3 dimBlock(16, 16);
  dim3 dimGrid((width + dimBlock.x - 1) / dimBlock.x,
               (height + dimBlock.y - 1) / dimBlock.y);

  sobelKernel<<<dimGrid, dimBlock>>>(input, output, width, height);

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    fprintf(stderr, "Sobel Error: %s\n", cudaGetErrorString(err));
  }
}
