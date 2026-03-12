from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension

setup(
    name='relu_extension',
    ext_modules=[
        CUDAExtension(
            name='relu_extension',
            sources=['relu_pytorch.cu'],
        )
    ],
    cmdclass={'build_ext': BuildExtension}
)