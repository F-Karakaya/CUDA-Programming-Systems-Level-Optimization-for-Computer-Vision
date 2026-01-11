/*
 * custom_op.cu
 *
 * Implements the CUDA kernel for the fused_add_tanh operation.
 */

#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>


// CUDA Kernel
template <typename scalar_t>
__global__ void fused_add_tanh_kernel(const scalar_t *__restrict__ input,
                                      const scalar_t *__restrict__ bias,
                                      scalar_t *__restrict__ output, int size) {

  // Grid Stride Loop
  // Useful for handling arrays larger than the grid size
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;

  for (int i = index; i < size; i += stride) {
    output[i] = tanh(input[i] + bias[i]);
  }
}

// Launcher Function
// This function dispatches to the correct kernel based on tensor type (float32,
// etc.)
torch::Tensor fused_add_tanh(torch::Tensor input, torch::Tensor bias) {
  auto output = torch::zeros_like(input);

  // Calculate total elements
  int size = input.numel();

  // Block/Grid configuration
  const int threads = 256;
  const int blocks = (size + threads - 1) / threads;

  // AT_DISPATCH_FLOATING_TYPES allows us to instantiate the kernel for float
  // and double
  AT_DISPATCH_FLOATING_TYPES(
      input.scalar_type(), "fused_add_tanh_cuda", ([&] {
        fused_add_tanh_kernel<scalar_t><<<blocks, threads>>>(
            input.data_ptr<scalar_t>(), bias.data_ptr<scalar_t>(),
            output.data_ptr<scalar_t>(), size);
      }));

  return output;
}
