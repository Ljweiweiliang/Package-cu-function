#include <torch/extension.h>
#include <cuda_runtime.h>


// CUDA内核声明
__global__ void relu_f32_kernel(float *x, float *y, int N);

// 包装函数：float32版本
void relu_f32(torch::Tensor x, torch::Tensor y) {
    // 检查Tensor是否在CUDA上
    if (!x.is_cuda() || !y.is_cuda()) {
        throw std::runtime_error("Tensors must be on CUDA device");
    }
    
    // 检查数据类型
    if (x.dtype() != torch::kFloat32 || y.dtype() != torch::kFloat32) {
        throw std::runtime_error("Tensors must be float32");
    }
    
    // 获取数据指针
    float* x_ptr = x.data_ptr<float>();
    float* y_ptr = y.data_ptr<float>();
    
    // 计算元素总数
    int N = x.numel();
    
    // 配置CUDA线程
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    
    // 启动CUDA内核
    relu_f32_kernel<<<blocks, threads>>>(x_ptr, y_ptr, N);
}


PYBIND11_MODULE(relu_extension, m) {
    m.def("relu_f32", &relu_f32, "ReLU activation for float32 tensors");
}
