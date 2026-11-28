# MIT License
# Copyright (c) 2026 Youpeng (Kenneth) Zhao
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""
    Build the XOR, RDP, and RS CUDA extensions. Run through build.sh.
"""

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="ghostserve_ec_kernels",
    version="0.1",
    ext_modules=[
        CUDAExtension(
            name=f"{algorithm}_kernel",
            sources=[f"{algorithm}/kernel.cu"],
            extra_compile_args={
                "cxx": ["-std=c++17"],
                "nvcc": ["--expt-relaxed-constexpr", "--use_fast_math"],
            },
        )
        for algorithm in ("xor", "rdp", "rs")
    ],
    cmdclass={"build_ext": BuildExtension},
)
