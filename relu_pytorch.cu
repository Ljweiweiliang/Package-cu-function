#include <algorithm>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <torch/extension.h>
#include <torch/types.h>
#include <vector>

// #include <pybind11/pybind11.h>
// #include <pybind11/numpy.h>
// namespace py = pybind11;

#define WARP_SIZE 32
#define INT4(value) (reinterpret_cast<int4 *>(&(value))[0])
#define FLOAT4(value) (reinterpret_cast<float4 *>(&(value))[0])
#define HALF2(value) (reinterpret_cast<half2 *>(&(value))[0])
#define BFLOAT2(value) (reinterpret_cast<__nv_bfloat162 *>(&(value))[0])
#define LDST128BITS(value) (reinterpret_cast<float4 *>(&(value))[0])

// FP32
// Relu x: N, y: N y=max(0,x)
// grid(N/256), block(K=256)
__global__ void relu_f32_kernel(float *x, float *y, int N) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < N)
    y[idx] = fmaxf(0.0f, x[idx]);
}


void relu_f32(torch::Tensor x, torch::Tensor y) {
  if (!x.is_cuda() || !y.is_cuda()) {
      throw std::runtime_error("Tensors must be on CUDA device");
  }
  
  if (x.dtype() != torch::kFloat32 || y.dtype() != torch::kFloat32) {
      throw std::runtime_error("Tensors must be float32");
  }
  
  float* x_ptr = x.data_ptr<float>();
  float* y_ptr = y.data_ptr<float>();
  int N = x.numel();
  
  int threads = 256;
  int blocks = (N + threads - 1) / threads;
  
  relu_f32_kernel<<<blocks, threads>>>(x_ptr, y_ptr, N);
}



