/*
 * matmul_shared.cu
 *
 * Implements a tiled matrix multiplication kernel using Shared Memory.
 * C = A * B
 *
 * Optimization Strategy:
 * - Use Tiling to load blocks of A and B into on-chip Shared Memory.
 * - Threads synchronize to ensure data is loaded.
 * - Compute partial products from fast Shared Memory.
 * - Drastically reduces Global Memory traffic.
 *
 * Performance improvement comes from:
 * - A is read from global mem approx (N / TILE_WIDTH) times instead of N times.
 * - B is read from global mem approx (M / TILE_WIDTH) times instead of M times.
 */

#include <cuda_runtime.h>
#include <stdio.h>

// TILE_WIDTH is chosen to fit within shared memory limits and maximize
// occupancy. 16 is a common choice: 16*16*4 bytes = 1KB per array. 2 arrays =
// 2KB. Modern GPUs have 48KB+ shared memory per block, so this is safe. 32 is
// also common (32*32*4 = 4KB).
#define TILE_WIDTH 16

__global__ void matmulSharedKernel(const float *A, const float *B, float *C,
                                   int M, int N, int K) {
  // Shared memory for current tile of A and B
  __shared__ float s_A[TILE_WIDTH][TILE_WIDTH];
  __shared__ float s_B[TILE_WIDTH][TILE_WIDTH];

  // Row and Col for correct C element
  int row = blockIdx.y * TILE_WIDTH + threadIdx.y;
  int col = blockIdx.x * TILE_WIDTH + threadIdx.x;

  float sum = 0.0f;

  // Loop over tiles
  // num_tiles = Ceil(K / TILE_WIDTH)
  // We iterate 'm' (tile index) from 0 to (K-1)/TILE_WIDTH
  for (int m = 0; m < (K + TILE_WIDTH - 1) / TILE_WIDTH; ++m) {

    // 1. Loading Phase: Load one element from A and one from B into shared mem

    // Load A[row][m * TILE_WIDTH + threadIdx.x]
    // Note: threadIdx.x corresponds to column within the tile.
    // We verify guards for bounds checking.
    int col_A = m * TILE_WIDTH + threadIdx.x;
    if (row < M && col_A < K) {
      s_A[threadIdx.y][threadIdx.x] = A[row * K + col_A];
    } else {
      s_A[threadIdx.y][threadIdx.x] = 0.0f;
    }

    // Load B[m * TILE_WIDTH + threadIdx.y][col]
    // Note: threadIdx.y acts as row index within the tile for B loading.
    // But wait! We need B element that corresponds to the dot product.
    // We are computing C[row][col]. We need A[row][k] and B[k][col].
    // inside the tile: k goes from 0..TILE_WIDTH-1.
    // So we need to load the sub-block of B: Rows (m*TILE..m*TILE+TILE) and
    // Cols (blockCol..blockCol+TILE)
    //
    // Optimization: Coalesced access is best when threads with adjacent IDs
    // access adjacent addresses. `col` depends on threadIdx.x. So B[...][col]
    // scales with threadIdx.x. Good. We need `row_B` to vary with threadIdx.y
    // for the loading mapping? Actually, we can just load the tile naturally:
    // Thread (ty, tx) loads B[row within tile][col within tile] ?
    // Or simply B[m*TILE_WIDTH + threadIdx.y][col] ?
    //
    // Let's stick to standard loading: Thread (ty, tx) loads the element at
    // that relative position in the tile. Tile B corresponds to Global B rows:
    // m*TILE_WIDTH to (m+1)*TILE_WIDTH Global B cols: blockIdx.x*TILE_WIDTH to
    // ...

    int row_B = m * TILE_WIDTH + threadIdx.y;
    if (row_B < K && col < N) {
      s_B[threadIdx.y][threadIdx.x] = B[row_B * N + col];
    } else {
      s_B[threadIdx.y][threadIdx.x] = 0.0f;
    }

    // 2. Synchronize to ensure all threads have loaded their part of the tile
    __syncthreads();

    // 3. Compute Phase: Multiply fragments from shared memory
    // Loop over k within the tile
    for (int k = 0; k < TILE_WIDTH; ++k) {
      sum += s_A[threadIdx.y][k] * s_B[k][threadIdx.x];
    }

    // 4. Synchronize before loading the next tile to avoid overwriting data
    // needed by other threads
    __syncthreads();
  }

  // Write result
  if (row < M && col < N) {
    C[row * N + col] = sum;
  }
}

extern "C" void launch_matmul_shared(const float *A, const float *B, float *C,
                                     int M, int N, int K) {
  dim3 dimBlock(TILE_WIDTH, TILE_WIDTH);
  dim3 dimGrid((N + TILE_WIDTH - 1) / TILE_WIDTH,
               (M + TILE_WIDTH - 1) / TILE_WIDTH);

  printf("Launching Shared MatMul: Grid(%d, %d), Block(%d, %d), Tile: %d\n",
         dimGrid.x, dimGrid.y, dimBlock.x, dimBlock.y, TILE_WIDTH);

  matmulSharedKernel<<<dimGrid, dimBlock>>>(A, B, C, M, N, K);

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    fprintf(stderr, "Failed to launch matmulSharedKernel (error code %s)!\n",
            cudaGetErrorString(err));
  }
}
