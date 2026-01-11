# Profiling CUDA Applications

This document describes how to profile the kernels in this repository using NVIDIA's profiling tools.

## Tools Overview
- **nvprof**: Legacy command-line profiler (still useful for quick metric collection on older devices).
- **Nsight Systems (`nsys`)**: System-wide performance analysis. Best for timeline views.
- **Nsight Compute (`ncu`)**: Kernel-level profiling. Best for deep dive into memory bandwidth, occupancy, and instruction stalls.

## Profiling Workflows

### 1. Basic Kernel Timing (nvprof)

To measure the execution time of the vector addition kernel:

    nvprof ./vector_add

Example Output:
    Type  Time(%)      Time     Calls       Avg       Min       Max  Name
    GPU    100.00%  350.12us         1  350.12us  350.12us  350.12us  vectorAdd

### 2. Measuring Memory Bandwidth

Global memory throughput is often the bottleneck.

    nvprof --metrics gld_throughput,gst_throughput ./matmul_naive

Or using Nsight Compute:

    ncu --metrics gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed ./matmul_naive

### 3. Comparing Naive vs Shared Memory MatMul

We expect `matmul_shared` to have significantly lower global memory transactions.

**Naive Implementation:**
    nvprof --metrics gld_transactions ./matmul_naive
    
**Shared Implementation:**
    nvprof --metrics gld_transactions ./matmul_shared

**Observation:**
The naive version loads `N` times more data from global memory than necessary. The shared version should show a reduction in `gld_transactions` by a factor roughly equal to the tile size (e.g., 16x).

### 4. Profiling Python Scripts

You can profile Python scripts that call CUDA kernels.

    nsys profile --trace=cuda,osrt,nvtx python benchmarks/cpu_vs_gpu.py

This will generate a `.qdslrep` or `.nsys-rep` file that you can open in the Nsight Systems GUI to visualize the CPU-GPU interactions and kernel launches.

## Notes on Optimization

- **Occupancy**: Checked via `achieved_occupancy`.
  - Block size of 256 is generally safe.
  - Usage of too many registers (register pressure) can lower occupancy.
- **Coalescing**:
  - `gld_efficiency` and `gst_efficiency` metrics in nvprof indicate how many memory transactions were coalesced.
  - Goal is 100%. Our `vector_add` and `matmul_shared` are designed to achieve high efficiency.
