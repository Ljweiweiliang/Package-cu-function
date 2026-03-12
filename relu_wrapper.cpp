#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

extern "C" void relu_f32_cuda(float *x, float *y, int N);

namespace py = pybind11;

void relu_f32(py::array_t<float> x, py::array_t<float> y) {
  auto x_info = x.request();
  auto y_info = y.request();
  
  if (x_info.ndim != 1 || y_info.ndim != 1) {
    throw std::runtime_error("Input arrays must be 1-dimensional");
  }
  
  if (x_info.size != y_info.size) {
    throw std::runtime_error("x and y must have same size");
  }
  
  float* x_ptr = static_cast<float*>(x_info.ptr);
  float* y_ptr = static_cast<float*>(y_info.ptr);
  int N = x_info.size;
  
  relu_f32_cuda(x_ptr, y_ptr, N);
}

PYBIND11_MODULE(relu_extension, m) {
  m.def("relu_f32", &relu_f32, "ReLU activation for float32 tensors");
}