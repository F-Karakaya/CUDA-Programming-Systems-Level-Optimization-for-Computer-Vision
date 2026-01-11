"""
cupy_rawkernel.py

Demonstrates how to use CuPy's RawKernel to launch raw CUDA C++ logic
while operating on CuPy arrays (which are compatible with NumPy).

This approach allows mixing high-level CuPy operations with custom optimized kernels.

Prerequisites:
    pip install cupy-cuda11x (or appropriate version)
"""

import sys
import numpy as np

try:
    import cupy as cp
except ImportError:
    print("Error: CuPy is not installed. Please install it to run this example.")
    sys.exit(1)

# CuPy RawKernel definition
# Note: external "C" is required for name mangling if valid C++ code, 
# but RawKernel typically assumes C linkage for the entry point.
kernel_source = r'''
extern "C" __global__
void vector_add_cupy(const float* x1, const float* x2, float* y, int N) {
    int tid = blockDim.x * blockIdx.x + threadIdx.x;
    if (tid < N) {
        y[tid] = x1[tid] + x2[tid];
    }
}
'''

def run_cupy_custom_kernel():
    N = 1000000
    print(f"Running CuPy RawKernel with N={N}...")

    # 1. Allocate CuPy arrays (on GPU)
    # These are already on device.
    x1 = cp.random.randn(N, dtype=cp.float32)
    x2 = cp.random.randn(N, dtype=cp.float32)
    y = cp.zeros(N, dtype=cp.float32)

    # 2. Create RawKernel
    add_kernel = cp.RawKernel(kernel_source, 'vector_add_cupy')

    # 3. Launch params
    threads_per_block = 256
    blocks_per_grid = (N + threads_per_block - 1) // threads_per_block

    # 4. Launch
    # Arguments must be passed as a tuple.
    # Pointers are handled automatically by CuPy when passing array objects.
    # Scalars must be correct type.
    add_kernel((blocks_per_grid,), (threads_per_block,), (x1, x2, y, N))

    # 5. Synchronization (optional for correctness as CuPy generic stream is serialized, 
    # but good for timing)
    cp.cuda.Stream.null.synchronize()

    # 6. Verify
    print("Verifying...")
    expected = x1 + x2 # Uses CuPy's internal optimized kernels
    
    if cp.allclose(y, expected):
        print("SUCCESS! Custom kernel matches CuPy built-in result.")
    else:
        print("FAILURE!")
        
    # Demonstrate Host Transfer
    # Moving data back to CPU as NumPy array
    y_cpu = y.get() # or cp.asnumpy(y)
    print(f"First 5 elements: {y_cpu[:5]}")

if __name__ == "__main__":
    run_cupy_custom_kernel()
