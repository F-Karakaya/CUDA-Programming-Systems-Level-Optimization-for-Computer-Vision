"""
cpu_vs_gpu.py

Benchmarks CPU (NumPy) vs GPU (CuPy) performance.
This script compares basic operations:
1. Vector Addition
2. Matrix Multiplication

Results are saved to 'results.csv'.
"""

import time
import csv
import numpy as np

try:
    import cupy as cp
    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False
    print("Warning: CuPy not found. Comparison will be simulated or skipped.")

def benchmark_op(name, cpu_func, gpu_func, *args_gens):
    """
    Runs cpu_func(*cpu_args) and gpu_func(*gpu_args) and measures time.
    args_gens: list of tuples (cpu_arg_gen, gpu_arg_gen)
    """
    
    # Generate Data
    cpu_args = []
    gpu_args = []
    for gen in args_gens:
        c, g = gen()
        cpu_args.append(c)
        gpu_args.append(g)

    # CPU Run
    start = time.perf_counter()
    cpu_func(*cpu_args)
    end = time.perf_counter()
    cpu_time = end - start

    # GPU Run
    if HAS_CUPY:
        # Warmup
        gpu_func(*gpu_args) 
        cp.cuda.Stream.null.synchronize()
        
        start = time.perf_counter()
        gpu_func(*gpu_args)
        cp.cuda.Stream.null.synchronize()
        end = time.perf_counter()
        gpu_time = end - start
    else:
        gpu_time = 0.0

    return cpu_time, gpu_time

def main():
    sizes = [1_000, 10_000, 100_000, 1_000_000, 10_000_000]
    matmul_sizes = [128, 256, 512, 1024, 2048]

    results = []

    print("Benchmarking Vector Add...")
    for n in sizes:
        def gen_data():
            x = np.random.randn(n).astype(np.float32)
            y = np.random.randn(n).astype(np.float32)
            if HAS_CUPY:
                return (x, y), (cp.array(x), cp.array(y))
            else:
                return (x, y), (None, None)

        def cpu_add(a, b): return a + b
        def gpu_add(a, b): return a + b # CuPy uses standard operators

        ct, gt = benchmark_op(f"VectorAdd_{n}", lambda x, y: cpu_add(x,y), lambda x, y: gpu_add(x,y), gen_data)
        
        speedup = ct / gt if gt > 0 else 0
        results.append(["VectorAdd", n, ct, gt, speedup])
        print(f"N={n}, CPU={ct:.5f}s, GPU={gt:.5f}s, Speedup={speedup:.2f}x")

    print("\nBenchmarking MatMul...")
    for n in matmul_sizes:
        def gen_data():
            x = np.random.randn(n, n).astype(np.float32)
            y = np.random.randn(n, n).astype(np.float32)
            if HAS_CUPY:
                return (x, y), (cp.array(x), cp.array(y))
            else:
                return (x, y), (None, None)

        def cpu_mm(a, b): return np.matmul(a, b)
        def gpu_mm(a, b): return cp.matmul(a, b)

        ct, gt = benchmark_op(f"MatMul_{n}", lambda x, y: cpu_mm(x,y), lambda x, y: gpu_mm(x,y), gen_data)
        
        speedup = ct / gt if gt > 0 else 0
        results.append(["MatMul", n, ct, gt, speedup])
        print(f"N={n}x{n}, CPU={ct:.5f}s, GPU={gt:.5f}s, Speedup={speedup:.2f}x")

    # Save Results
    with open('results.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Operation", "Size", "CPU_Time_s", "GPU_Time_s", "Speedup"])
        writer.writerows(results)
    print("\nResults saved to results.csv")

if __name__ == "__main__":
    main()
