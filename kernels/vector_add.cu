/*
 * vector_add.cu
 *
 * This file implements a basic vector addition kernel: C = A + B.
 * It serves as an introduction to CUDA programming, demonstrating:
 * 1. Thread and Block indexing.
 * 2. Grid configuration.
 * 3. Global properties of memory access.
 *
 * The kernel handles vectors of arbitrary size by passing the vector length (N)
 * and ensuring threads only access valid memory within bounds.
 */

#include <cuda_runtime.h>
#include <stdio.h>

/*
 * CUDA Kernel Device code
 *
 * Computes the vector addition of A and B into C. The 3 vectors have the same
 * number of elements numElements.
 *
 * Indexing: 
 * - blockIdx.x: The block index in the grid.
 * - blockDim.x: The number of threads per block.
 * - threadIdx.x: The thread index within the block.
 *
 * global_index = blockIdx.x * blockDim.x + threadIdx.x
 * This gives a unique index for every thread in the grid, which maps 1-to-1
 * with the elements of the vectors (assuming 1D grid and blocks).
 */
__global__ void vectorAdd(const float *A, const float *B, float *C, int numElements) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;

    if (i < numElements) {
        // C[i] = A[i] + B[i];
        // This is a coalesced global memory access because consecutive threads
        // access consecutive memory addresses.
        C[i] = A[i] + B[i];
    }
}

/*
 * This is a helper function to verify the initialization and run a check.
 * In a real application, this would be often handled by the host code (Python/C++).
 * Here we include a main for standalone testing purposes if desired, though 
 * primary usage in this repo is intended via Python bindings or benchmarking scripts.
 */
extern "C" void launch_vector_add(const float *A, const float *B, float *C, int numElements) {
    // Error code to check return values for CUDA calls
    cudaError_t err = cudaSuccess;

    // Define block size and grid size
    // 256 threads per block is a common choice that generally provides good occupancy.
    int threadsPerBlock = 256;
    
    // Calculate blocks needed. (numElements + threadsPerBlock - 1) / threadsPerBlock
    // ensures we have enough blocks to cover all elements, effectively doing a ceiling division.
    int blocksPerGrid = (numElements + threadsPerBlock - 1) / threadsPerBlock;

    printf("CUDA kernel launch with %d blocks of %d threads\n", blocksPerGrid, threadsPerBlock);
    
    vectorAdd<<<blocksPerGrid, threadsPerBlock>>>(A, B, C, numElements);

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "Failed to launch vectorAdd kernel (error code %s)!\n", cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
}
