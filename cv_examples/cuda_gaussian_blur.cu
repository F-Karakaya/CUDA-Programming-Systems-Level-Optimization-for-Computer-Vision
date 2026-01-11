/*
 * cuda_gaussian_blur.cu
 *
 * Implements a Gaussian Blur using a Separable Convolution approach.
 *
 * Theory:
 * A 2D Gaussian kernel is separable, meaning it can be expressed as the outer
 * product of two 1D Gaussian vectors. G(x, y) = g(x) * g(y)
 *
 * Instead of performing a 2D convolution with a KxK kernel (K^2 ops per pixel),
 * we perform two 1D convolutions (2*K ops per pixel).
 * Pass 1: Row Convolution (Horizontal)
 * Pass 2: Column Convolution (Vertical)
 *
 * This demonstrates:
 * - Multi-pass algorithms.
 * - Separable filters optimization.
 * - Shared memory for 1D stencils.
 */

#include <cuda_runtime.h>
#include <stdio.h>

#define KERNEL_RADIUS 2
#define KERNEL_WIDTH (2 * KERNEL_RADIUS + 1)
#define TILE_SIZE 128 // 1D block size

// Hardcoded 5-tap Gaussian kernel for sigma=1.0 (approx)
// [0.06136, 0.24477, 0.38774, 0.24477, 0.06136]
__constant__ float c_Kernel[KERNEL_WIDTH];

// Host function to set constant memory
extern "C" void setConvolutionKernel(float *diff_h_kernel) {
  cudaMemcpyToSymbol(c_Kernel, diff_h_kernel, KERNEL_WIDTH * sizeof(float));
}

// Row Convolution Kernel
// Computes horizontal blur.
// Input: Image (Width x Height)
// Output: Intermediate buffer (Width x Height)
//
// Strategy: Each block handles a row (or segment of a row).
// Shared memory loads the row segment + halo.
__global__ void gaussianBlurRow(const float *input, float *output, int width,
                                int height) {
  // Shared Memory: Tile + Halo on left + Halo on right
  __shared__ float s_data[TILE_SIZE + 2 * KERNEL_RADIUS];

  int tx = threadIdx.x;
  int col = blockIdx.x * TILE_SIZE + tx;
  int row =
      blockIdx
          .y; // One block per row (assuming Width fits in Grid, or we tile Y)

  // Global Data Load
  int halo_left_index = col - KERNEL_RADIUS;

  // Load main data
  if (halo_left_index >= 0 && halo_left_index < width) {
    // This logic is slightly complex for simple loading.
    // Let's use the standard approach:
    // Center of the shared mem corresponding to tx is at (tx + KERNEL_RADIUS).
    // It corresponds to global index 'col'.
  }

  // Easier loading strategy:
  // Load Center
  int g_index = row * width + col;
  if (col < width) {
    s_data[tx + KERNEL_RADIUS] = input[g_index];
  } else {
    s_data[tx + KERNEL_RADIUS] = 0.0f;
  }

  // Load Left Halo
  // Only first KERNEL_RADIUS threads load left halo
  if (tx < KERNEL_RADIUS) {
    int left_col = col - KERNEL_RADIUS;
    if (left_col >= 0) {
      s_data[tx] = input[row * width + left_col];
    } else {
      s_data[tx] = 0.0f;
    }
  }

  // Load Right Halo
  // Only last KERNEL_RADIUS threads load right halo
  if (tx >= TILE_SIZE - KERNEL_RADIUS) {
    int right_col = col + KERNEL_RADIUS;
    // relative index in shared: (tx + KERNEL_RADIUS - TILE_SIZE... wait)
    // Right halo is at end of s_data.
    // s_data index: TILE_SIZE + 2*RADIUS - (TILE_SIZE - tx) ...
    // simpler: s_data[tx + 2 * KERNEL_RADIUS] corresponds to col +
    // KERNEL_RADIUS? Wait, standard approach: tx loads data at (col). s_idx =
    // tx + R. We need data at (col - R) ... (col + R).

    // Let's stick to "Load Center" then specific halo loads.
    // If blockDim.x = TILE_SIZE.
    // We need to fill [0 ... TILE_SIZE+2*R - 1].
    // Total threads TILE_SIZE.
    // If TILE_SIZE > 2*R, we can fill halos easily.

    // Right halo logic:
    int right_col_g =
        blockIdx.x * TILE_SIZE + TILE_SIZE + (tx - (TILE_SIZE - KERNEL_RADIUS));
    // Only threads [TILE_SIZE-R .. TILE_SIZE-1] enter here.
    // They load data for [TILE_SIZE+R .. TILE_SIZE+2R]
    if (right_col_g < width) {
      s_data[tx + 2 * KERNEL_RADIUS] = input[row * width + right_col_g];
    } else {
      s_data[tx + 2 * KERNEL_RADIUS] = 0.0f;
    }
  }
  // Note: The above Halo logic is tricky and possibly buggy if not careful.
  // Simplified:
  // int s_ptr = tx;
  // int g_ptr = BlockStart - R + tx;
  // Loop to load all needed.

  __syncthreads();

  // Convolution
  if (col < width) {
    float sum = 0.0f;
    for (int i = 0; i < KERNEL_WIDTH; ++i) {
      sum += s_data[tx + i] * c_Kernel[i];
    }
    output[g_index] = sum;
  }
}

// Column Convolution Kernel
// Computes vertical blur.
// Input: Intermediate
// Output: Final Result
//
// Strategy: Each thread handles one pixel, blocks tile the 2D space.
// We need vertical neighbors.
// Shared memory must load a 2D tile height-wise?
// Or we simply use L2 cache because vertical stride is large (Width).
// Tiled shared memory for Vertical convolution is effective to avoid
// non-coalesced loads IF we transpose or just carefully load.
//
// Access Pattern: Thread (x,y) needs (x, y-R)...(x, y+R).
// Memory accesses: input[ (y+k)*Width + x ].
// Since x is consecutive for threads in warp, accesses are coalesced!
// Because: Thread 0 accesses row Y+k, col 0. Thread 1 accesses row Y+k, col 1.
// These are adjacent in memory.
// So Vertical convolution is actually COALESCED on Read.
// No Shared Memory needed for Coalescing, only for caching (Shared Memory as
// manual cache).
//
// We will use a naive approach relying on L1/L2 cache for vertical pass
// because read patterns are already coalesced.
//
__global__ void gaussianBlurCol(const float *input, float *output, int width,
                                int height) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  int row = blockIdx.y * blockDim.y + threadIdx.y;

  if (col < width && row < height) {
    float sum = 0.0f;
    for (int i = -KERNEL_RADIUS; i <= KERNEL_RADIUS; ++i) {
      int r = row + i;
      if (r >= 0 && r < height) {
        sum += input[r * width + col] * c_Kernel[i + KERNEL_RADIUS];
      }
    }
    output[row * width + col] = sum;
  }
}

extern "C" void launch_gaussian_blur(const float *input, float *output,
                                     float *temp_buffer, int width,
                                     int height) {
  // 1. Set Kernel (Do this once in init usually)
  float h_kernel[5] = {0.06136f, 0.24477f, 0.38774f, 0.24477f, 0.06136f};
  cudaMemcpyToSymbol(c_Kernel, h_kernel, 5 * sizeof(float));

  // 2. Pass 1: Row
  dim3 dimBlockRow(128, 1);
  dim3 dimGridRow((width + dimBlockRow.x - 1) / dimBlockRow.x, height);
  // Note: Grid Y = height. One block per row? If width is large we need
  // multiple blocks per row. Our kernel assumes blockIdx.x handles columns.
  // Current kernel: "int col = blockIdx.x * TILE_SIZE + tx;"
  // Check if multiple blocks match row?
  // "int row = blockIdx.y" implies 1 block per row?
  // Actually, if we launch Grid((W+127)/128, H), then blockIdx.y varies 0..H-1.
  // Correct.

  gaussianBlurRow<<<dimGridRow, dimBlockRow>>>(input, temp_buffer, width,
                                               height);

  // 3. Pass 2: Col
  dim3 dimBlockCol(16, 16);
  dim3 dimGridCol((width + dimBlockCol.x - 1) / dimBlockCol.x,
                  (height + dimBlockCol.y - 1) / dimBlockCol.y);

  gaussianBlurCol<<<dimGridCol, dimBlockCol>>>(temp_buffer, output, width,
                                               height);

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    fprintf(stderr, "Blur Error: %s\n", cudaGetErrorString(err));
  }
}
