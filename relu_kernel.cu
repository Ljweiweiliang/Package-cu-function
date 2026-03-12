#include <cuda_runtime.h>

__global__ void relu_f32_kernel(float *x, float *y, int N) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < N)
    y[idx] = fmaxf(0.0f, x[idx]);
}

extern "C" void relu_f32_cuda(float *x, float *y, int N) {
  int threads = 256;
  int blocks = (N + threads - 1) / threads;
  relu_f32_kernel<<<blocks, threads>>>(x, y, N);
  cudaDeviceSynchronize();
}