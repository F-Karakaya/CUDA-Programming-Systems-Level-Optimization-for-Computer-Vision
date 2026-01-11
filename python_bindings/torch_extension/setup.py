from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name='custom_op',
    version='0.1',
    ext_modules=[
        CUDAExtension('custom_op', [
            'custom_op.cpp',
            'custom_op.cu',
        ]),
    ],
    cmdclass={
        'build_ext': BuildExtension
    })
