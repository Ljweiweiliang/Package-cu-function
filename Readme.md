这是一个使用pybind和pytorch打包cuda模块，在python上调用的案例；
使用pybind适用于通用函数，不涉及深度学习与pytorch的情况
使用pytorch适用于有pytorch环境的情况


先说pybind：
写一个核函数文件：relu_kernel.cu，其中包含核函数以及cpu调用函数，其次写一个利用pybind包装函数，relu_wrapper.cpp，利用cmakelist实现编译，make后生成relu_extension.so文件，在test_pybind.py中调用测试


其次pytorch：
利用pytorch会比pybind方便一些，核函数文件：relu_pytorch.cu，利用setup.py来实现生成库，通过 python setup.py build_ext --inplace，生成relu_extension.cpython-312-x86_64-linux-gnu.so ，在test_pytorch.py中调用测试


