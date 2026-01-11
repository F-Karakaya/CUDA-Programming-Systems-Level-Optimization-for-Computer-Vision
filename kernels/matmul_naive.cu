/*
 * matmul_naive.cu
 *
 * Implements a naive matrix multiplication kernel: C = A * B.
 *
 * Assumptions:
 * - Matrices are stored in row-major order.
 * - Dimensions are (M x K) for A, (K x N) for B, resulting in (M x N) for C.
 *
 * This implementation accesses global memory directly for every element read.
 * For producing one element of C, we read K elements from A and K elements from
 * B. Total Global Memory Accesses: 2 * M * N * K. This is memory bandwidth
 * bound as K increases.
 */

#include <cuda_runtime.h>
#include <stdio.h>

/*
 * matmulNaiveKernel
 *
 * Width: Width of the matrices (assuming square for simplicity in this specific
 * signature, or passed dimensions). Let's support general dimensions M, N, K.
 *
 * A: M x K
 * B: K x N
 * C: M x N
 */
__global__ void matmulNaiveKernel(const float *A, const float *B, float *C,
                                  int M, int N, int K) {
  // 2D Thread ID
  // row corresponds to M (y-axis)
  // col corresponds to N (x-axis)
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;

  if (row < M && col < N) {
    float sum = 0.0f;

    // Compute dot product of Row 'row' of A and Column 'col' of B
    for (int k = 0; k < K; ++k) {
      // Row-major index: y * Width + x
      // A[row][k] -> A[row * K + k]
      // B[k][col] -> B[k * N + col]
      sum += A[row * K + k] * B[k * N + col];

      /*
       * Performance Note:
       * A[row * K + k]: Accesses A in a row-wise fashion. For the same 'row',
       * threads in a warp (with different 'col') access the SAME element of A
       * for a given k. This is a broadcast mechanism in hardware, so it is
       * relatively efficient, but we abuse the cache because we re-read this
       * row for every block in X.
       *
       * B[k * N + col]: accesses B in a row-wise manner. Threads with adjacent
       * 'col' access adjacent elements B[... + col], B[... + col + 1]. This IS
       * coalesced.
       *
       * The main problem is the sheer number of redundant global memory reads
       * (A is read N times, B is read M times total across the grid).
       */
    }
    C[row * N + col] = sum;
  }
}

extern "C" void launch_matmul_naive(const float *A, const float *B, float *C,
                                    int M, int N, int K) {
  // 16x16 threads per block is a standard choice for 2D blocks (256 threads
  // total).
  dim3 dimBlock(16, 16);

  // Grid dimensions: ensure we cover M rows and N cols
  dim3 dimGrid((N + dimBlock.x - 1) / dimBlock.x,
               (M + dimBlock.y - 1) / dimBlock.y);

  printf("Launching Naive MatMul: Grid(%d, %d), Block(%d, %d)\n", dimGrid.x,
         dimGrid.y, dimBlock.x, dimBlock.y);

  matmulNaiveKernel<<<dimGrid, dimBlock>>>(A, B, C, M, N, K);

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    fprintf(stderr, "Failed to launch matmulNaiveKernel (error code %s)!\n",
            cudaGetErrorString(err));
    // In production, handle error appropriately
  }
}
