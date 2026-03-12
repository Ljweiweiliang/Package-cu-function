cmake_minimum_required(VERSION 3.18)
project(relu_extension)

# 启用CUDA
enable_language(CUDA)

find_package(CUDAToolkit REQUIRED)
find_package(pybind11 REQUIRED)

# 创建库
add_library(relu_extension SHARED
    relu_wrapper.cpp
    relu_kernel.cu
)

# 链接依赖库
target_link_libraries(relu_extension PRIVATE
    pybind11::headers
    CUDA::cudart
)

# 设置包含目录
target_include_directories(relu_extension PRIVATE
    ${pybind11_INCLUDE_DIRS}
)

# 设置编译选项
target_compile_options(relu_extension PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-std=c++14>
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)

# 设置输出
set_target_properties(relu_extension PROPERTIES
    PREFIX ""
    SUFFIX ".so"
)