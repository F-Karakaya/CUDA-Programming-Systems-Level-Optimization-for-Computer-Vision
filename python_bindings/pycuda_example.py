"""
pycuda_example.py

Demonstrates how to use PyCUDA to compile and launch a custom CUDA kernel.
This example implements a simple vector addition using PyCUDA's SourceModule.

Prerequisites:
    pip install pycuda numpy
"""

import sys
import numpy as np

try:
    import pycuda.driver as cuda
    import pycuda.autoinit
    from pycuda.compiler import SourceModule
except ImportError:
    print("Error: PyCUDA is not installed. Please install it to run this example.")
    sys.exit(1)

# CUDA Kernel Source Code
# We can write the CUDA code directly as a string.
mod_source = """
__global__ void vector_add(const float *A, const float *B, float *C, int N)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < N)
    {
        C[i] = A[i] + B[i];
    }
}
"""

def run_vector_add():
    N = 1 << 20 # 1 Million elements
    print(f"Vector Addition of {N} elements...")

    # 1. Prepare Host Data
    h_a = np.random.randn(N).astype(np.float32)
    h_b = np.random.randn(N).astype(np.float32)
    h_c = np.empty_like(h_a)

    # 2. Allocate Device Memory and Copy Data
    # PyCUDA handles memory allocation and transfer
    d_a = cuda.mem_alloc(h_a.nbytes)
    d_b = cuda.mem_alloc(h_b.nbytes)
    d_c = cuda.mem_alloc(h_c.nbytes)

    cuda.memcpy_htod(d_a, h_a)
    cuda.memcpy_htod(d_b, h_b)

    # 3. Compile Kernel
    print("Compiling CUDA kernel...")
    mod = SourceModule(mod_source)
    func = mod.get_function("vector_add")

    # 4. Launch Kernel
    THREADS_PER_BLOCK = 256
    BLOCKS_PER_GRID = (N + THREADS_PER_BLOCK - 1) // THREADS_PER_BLOCK
    
    # Arg format: pointers (d_a, d_b, d_c) conform to PyCUDA's expectation (use int/long for pointers or the gpuarray object)
    # When using cuda.mem_alloc, we get a DeviceAllocation object which can be passed directly.
    # N is an int32.
    func(d_a, d_b, d_c, np.int32(N), block=(THREADS_PER_BLOCK, 1, 1), grid=(BLOCKS_PER_GRID, 1))

    # 5. Copy Result Back
    cuda.memcpy_dtoh(h_c, d_c)

    # 6. Verify
    print("Verifying results...")
    expected = h_a + h_b
    if np.allclose(h_c, expected):
        print("SUCCESS! PyCUDA vector addition matched NumPy result.")
    else:
        print("FAILURE! Mismatch found.")
        print("Max Error:", np.max(np.abs(h_c - expected)))

if __name__ == "__main__":
    run_vector_add()
