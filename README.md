# CUDA Programming: Systems-Level Optimization for Computer Vision

This repository demonstrates advanced GPU programming techniques, focusing on the design, optimization, and integration of custom CUDA kernels into high-performance Python applications.

It serves as a reference implementation for **systems-level GPU development**, bridging the gap between raw hardware capabilities and modern Machine Learning/Computer Vision workflows.

## Core Objectives

1.  **Architectural Mastery**: Going beyond high-level libraries (PyTorch/CuPy) to control thread dispatch, memory hierarchy (Shared/Constant/Global), and instruction-level parallelism.
2.  **Memory Optimization**: Explicit handling of memory coalescing, shared memory tiling, and bandwidth saturation to avoid common bottlenecks.
3.  **Python-CUDA Interoperability**: Demonstrating three distinct methods to bind low-level C++ CUDA kernels to Python (PyCUDA, CuPy RawKernel, and PyTorch C++ Extensions).

## Repository Structure

```
CUDA Programming: Systems-Level Optimization for Computer Vision/
├── kernels/               # Raw CUDA C++ kernels demonstrating optimization techniques
│   ├── vector_add.cu      # Foundation: Thread/Block indexing
│   ├── matmul_naive.cu    # Baseline: Global memory bound
│   ├── matmul_shared.cu   # Optimized: Shared memory tiling to reduce DRAM traffic
│   └── conv2d.cu          # Optimization: 2D Spatial locality & Halo management
├── python_bindings/       # Integration patterns for Python
│   ├── pycuda_example.py  # JIT Compilation via PyCUDA
│   ├── cupy_rawkernel.py  # Interaction with CuPy arrays
│   └── torch_extension/   # Native PyTorch Custom Op (C++ Extension)
├── cv_examples/           # Real-world Computer Vision applications
│   ├── cuda_gaussian_blur.cu # Separable convolution implementation
│   └── cuda_sobel.cu      # Edge detection using 2D stencils
├── benchmarks/            # Performance validation scripts
└── profiling/             # Notes on nvprof/Nsight profiling
```

## Technical Highlights

### 1. Memory Hierarchy & Latency Hiding
The `kernels/matmul_shared.cu` and `kernels/conv2d.cu` implementations essentially differentiate this repo from basic tutorials.
- **Shared Memory Tiling**: By loading data into on-chip Shared Memory (similar to user-managed L1 cache), we reduce Global Memory bandwidth consumption by a factor roughly proportional to the tile size (e.g., 16x reduction for 16x16 tiles).
- **Coalescing**: Kernels are designed such that threads in a warp access consecutive memory addresses, minimizing the number of transactions to DRAM.

### 2. Python Integration Strategies
We provide production-ready patterns for integrating CUDA:
- **PyTorch C++ Extension**: The gold standard for ML. `python_bindings/torch_extension/` shows how to write a `setup.py` and `cpp_ops` to make a custom kernel look like a native `torch.nn` function.
- **CuPy RawKernel**: Ideal for rapid prototyping or when full C++ compilation pipelines are overkill.
- **PyCUDA**: Complete control over the driver API, useful for non-standard runtimes.

### 3. Compute vs. Memory Bound
The included benchmarks (`benchmarks/cpu_vs_gpu.py`) highlight the regime where GPUs excel.
- **Small batch sizes**: The kernel launch overhead (approx 5-20us) dominates. CPU is often faster.
- **Large payloads**: The massive parallelism allows the GPU to saturate memory bandwidth.
- **Compute Intensity**: Operations like `matmul` have high arithmetic intensity (O(N^3) ops vs O(N^2) bytes), allowing them to be compute-bound and utilize the TFLOPS potential of the GPU. Operations like `vector_add` are strictly memory-bandwidth bound.

## Performance Profiling
See `profiling/nvprof_notes.md` for detailed commands.
We emphasize using `nvprof` or Nsight Compute (`ncu`) to verify:
- **DRAM Throughtput**: `% of peak`.
- **Occupancy**: Ensuring enough active warps to hide instruction latency.

## Getting Started

### Prerequisites
- NVIDIA GPU with CUDA Toolkit 11.0+
- Python 3.8+
- PyTorch (for extension), CuPy (for raw kernel), PyCUDA

### Running Benchmarks
```bash
python benchmarks/cpu_vs_gpu.py
```

### Building the PyTorch Extension
```bash
cd python_bindings/torch_extension
python setup.py install
```

## Why Custom Kernels?
While libraries like `torch.matmul` are highly tuned (using cuBLAS), custom kernels are necessary when:
1.  **Fusing Operations**: Combining "Add + Bias + Activation" into a single kernel launch to save global memory round-trips.
2.  **Non-Standard Ops**: Implementing novel research layers (e.g., sparse attention, deform convolutions) not supported by standard libs.
3.  **Specific Data layouts**: Optimizing for unique tensor shapes or bit-packed formats.

---

## 👤 Author

**Furkan Karakaya**  
AI & Computer Vision Engineer  

📧 se.furkankarakaya@gmail.com  

---

⭐ If this project helps your workflow or research, consider starring the repository.
