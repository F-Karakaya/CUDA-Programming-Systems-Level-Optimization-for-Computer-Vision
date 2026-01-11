/*
 * conv2d.cu
 *
 * Implements a 2D Convolution kernel.
 * Output(y, x) = Sum_{j=-r}^{r} Sum_{i=-r}^{r} Image(y+j, x+i) * Mask(j, i)
 *
 * Features:
 * - Shared Memory Tiling: We load a tile of pixels + the "halo" (apron) pixels
 * required for the convolution stencil into shared memory. This reduces global
 * memory bandwidth.
 * - Constant Memory for Mask: In a real optimized system, the mask is small and
 * constant for the whole kernel launch, making it an ideal candidate for
 * __constant__ memory. However, to keep this self-contained and easily bindable
 * via raw pointers without complex symbol management, we will access the mask
 * from global memory (which gets cached in L1/Constant cache). Or we can pass
 * the mask as arguments if it's very small (e.g. 3x3). Here, we accept a
 * pointer to the mask.
 *
 * Boundary Conditions:
 * - Zero Padding: Values outside the image boundaries are treated as 0.
 */

#include <cuda_runtime.h>
#include <stdio.h>

// Define tile dimensions
// We produce an output tile of size O_TILE_WIDTH x O_TILE_WIDTH
// We need to load an input tile of size (O_TILE_WIDTH + MASK_WIDTH - 1) x ...
#define O_TILE_WIDTH 16
#define MAX_MASK_WIDTH 9 // Support up to 9x9 kernels

__global__ void conv2dKernel(const float *__restrict__ input,
                             const float *__restrict__ mask,
                             float *__restrict__ output, int width, int height,
                             int maskWidth) {

  // Radius of the mask
  int r = maskWidth / 2;

  // Shared memory size: (16 + 9 - 1) = 24. 24*24*4 bytes = ~2.3KB. Safe.
  // We cannot use dynamic shared memory easily with 2D array syntax, so we
  // alloc max needed. Size = (O_TILE_WIDTH + MAX_MASK_WIDTH - 1)^2
  __shared__ float s_input[O_TILE_WIDTH + MAX_MASK_WIDTH - 1]
                          [O_TILE_WIDTH + MAX_MASK_WIDTH - 1];

  // Thread ID within the block
  int tx = threadIdx.x;
  int ty = threadIdx.y;

  // Output indices
  int col_o = blockIdx.x * O_TILE_WIDTH + tx;
  int row_o = blockIdx.y * O_TILE_WIDTH + ty;

  // Input indices relative to the "top-left" of the required input region
  // The Input Tile Top-Left is at (blockIdx.y * O_TILE_WIDTH - r, blockIdx.x *
  // O_TILE_WIDTH - r) BUT, we need to cooperatively load this larger tile using
  // our threads (O_TILE x O_TILE). The patch to load is bigger than the number
  // of threads (maybe).
  //
  // Simpler Approach for demonstration:
  // Each thread (ty, tx) computes ONE output pixel.
  // But it loads its corresponding center pixel + necessary neighbors?
  //
  // "Tiled Convolution" usually involves threads loading >1 pixel or having
  // blockDim > tileDim.
  //
  // Let's use the Strategy: Block Size = Input Tile Size.
  // We only compute output for the inner part.
  // BLOCK_DIM = O_TILE_WIDTH + 2*r
  // Threads near the border don't compute, they just help load.
  // However, maskWidth varies.
  //
  // Let's assume a fixed simplified strategy for this generic kernel:
  // Block Size = 16x16.
  // We calculate the output for 16x16 pixels.
  // We need to load the surrounding halo.
  // Threads will load "their" pixel, and then we loop to load the rest?
  // Or we just rely on L1 cache?
  //
  // "Explicit Shared Memory Cache" approach:
  // Each thread loads the pixel corresponding to (row_o, col_o).
  // But we need (row_o - r) to (row_o + r).
  //
  // Let's stick to the Classic Shared Memory implementation where:
  // Block dimensions cover the OUTPUT tile.
  // We cooperatively load the INPUT tile which is larger.
  //
  // Shared Width = O_TILE_WIDTH + maskWidth - 1
  // We have O_TILE_WIDTH * O_TILE_WIDTH threads.
  // Steps:
  // 1. Load the central part.
  // 2. Load the halo parts (top, bottom, left, right, corners).
  //    (This requires complex divergent logic).
  //
  // Alternative Simple Logic:
  // Linearize the threads and linearize the shared memory loading loop.

  int tile_w = O_TILE_WIDTH + maskWidth - 1;
  int tile_h = O_TILE_WIDTH + maskWidth - 1;

  int n_threads = O_TILE_WIDTH * O_TILE_WIDTH;
  int n_elements = tile_w * tile_h;

  // Top-left corner of the input tile in global memory
  int start_x = blockIdx.x * O_TILE_WIDTH - r;
  int start_y = blockIdx.y * O_TILE_WIDTH - r;

  // Loop to load all shared memory using available threads
  int tid = ty * O_TILE_WIDTH + tx;
  for (int i = tid; i < n_elements; i += n_threads) {
    int s_y = i / tile_w;
    int s_x = i % tile_w;

    int g_y = start_y + s_y;
    int g_x = start_x + s_x;

    if (g_y >= 0 && g_y < height && g_x >= 0 && g_x < width) {
      s_input[s_y][s_x] = input[g_y * width + g_x];
    } else {
      s_input[s_y][s_x] = 0.0f; // Zero padding
    }
  }

  __syncthreads();

  // Now compute convolution for the threads that are valid
  if (tid < n_threads) { // Only valid 16x16 threads need to compute? Yes.
    // Actually, we launched O_TILE_WIDTH x O_TILE_WIDTH threads.
    // So every thread computes one pixel.

    float sum = 0.0f;
    for (int i = 0; i < maskWidth; ++i) {   // row in mask
      for (int j = 0; j < maskWidth; ++j) { // col in mask
        // input pixel in shared mem
        // We want input at (ty + i, tx + j) relative to s_input origin?
        // Our thread (ty, tx) corresponds to output (ty, tx).
        // The loaded tile has (0,0) at (-r, -r) relative to block origin.
        // So output pixel (ty, tx) corresponds to input (ty+r, tx+r).
        // The mask operation usually is: Sum M(i,j) * I(y - r + i, x - r + j)
        // In shared mem, `s_input[ty + i][tx + j]` works because:
        // s_input[0][0] corresponds to (start_y, start_x).
        // Thread (ty, tx) wants Input( global_y, global_x ).
        // Global pos = (start_y + r + ty, start_x + r + tx).
        // Rel pos in s_input = (r + ty, r + tx).
        // Wait.
        // If mask centered at (i,j) == (r,r), then offset is (i-r, j-r).
        // Pixel needed: (r+ty) + (i-r) = ty + i. Correct.

        sum += mask[i * maskWidth + j] * s_input[ty + i][tx + j];
      }
    }

    if (row_o < height && col_o < width) {
      output[row_o * width + col_o] = sum;
    }
  }
}

extern "C" void launch_conv2d(const float *input, const float *mask,
                              float *output, int width, int height,
                              int maskWidth) {
  if (maskWidth > MAX_MASK_WIDTH) {
    fprintf(stderr, "Error: maskWidth %d > MAX_MASK_WIDTH %d\n", maskWidth,
            MAX_MASK_WIDTH);
    return;
  }

  dim3 dimBlock(O_TILE_WIDTH, O_TILE_WIDTH);
  dim3 dimGrid((width + O_TILE_WIDTH - 1) / O_TILE_WIDTH,
               (height + O_TILE_WIDTH - 1) / O_TILE_WIDTH);

  printf("Launching Conv2D: Grid(%d, %d), Block(%d, %d), MaskWidth: %d\n",
         dimGrid.x, dimGrid.y, dimBlock.x, dimBlock.y, maskWidth);

  conv2dKernel<<<dimGrid, dimBlock>>>(input, mask, output, width, height,
                                      maskWidth);

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    fprintf(stderr, "Failed to launch conv2dKernel (error code %s)!\n",
            cudaGetErrorString(err));
  }
}
