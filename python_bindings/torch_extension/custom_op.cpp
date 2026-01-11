/*
 * custom_op.cpp
 *
 * THIS FILE CONNECTS PYTHON TO YOUR CUDA KERNEL.
 *
 * It uses PyTorch's C++ extension mechanism (based on pybind11) to expose
 * the CUDA function to Python `torch`.
 */

#include <torch/extension.h>
#include <vector>

// Forward declaration of the CUDA launcher function
// This function is defined in custom_op.cu
torch::Tensor trilinear_interpolation(torch::Tensor feats,
                                      torch::Tensor points);

// We can also implementing a simpler example: "fused_add_tanh"
// output = tanh(input + bias)
torch::Tensor fused_add_tanh(torch::Tensor input, torch::Tensor bias);

// C++ Interface
// Verification and Input checking happens here usually.

#define CHECK_CUDA(x)                                                          \
  TORCH_CHECK(x.device().is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x)                                                    \
  TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_INPUT(x)                                                         \
  CHECK_CUDA(x);                                                               \
  CHECK_CONTIGUOUS(x)

torch::Tensor fused_add_tanh_cpp(torch::Tensor input, torch::Tensor bias) {
  CHECK_INPUT(input);
  CHECK_INPUT(bias);

  return fused_add_tanh(input, bias);
}

// Module definition
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fused_add_tanh", &fused_add_tanh_cpp, "Fused Add-Tanh (CUDA)");
}
