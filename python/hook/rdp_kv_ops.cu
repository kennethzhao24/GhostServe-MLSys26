// # Copyright (c) 2026 Kenneth Zhao

// # Permission is hereby granted, free of charge, to any person obtaining a copy
// # of this software and associated documentation files (the "Software"), to deal
// # in the Software without restriction, including without limitation the rights
// # to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// # copies of the Software, and to permit persons to whom the Software is
// # furnished to do so, subject to the following conditions:

// # The above copyright notice and this permission notice shall be included in all
// # copies or substantial portions of the Software.

// # THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// # IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// # FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// # AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// # LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// # OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// # SOFTWARE.

#include <stdint.h>
#include <algorithm>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;

// Pack one row: [K|V] from fp16 into uint16 bit pattern (linear view)
__global__ void pack_row_from_block_kernel(
    const half* __restrict__ k_blk,
    const half* __restrict__ v_blk,
    uint16_t* __restrict__ shards,  // [(nd+2) x shard_size]
    long long words,                // numel(K) for this row
    int row,
    int shard_size)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= words) return;
    uint16_t* row_ptr = shards + (long long)row * shard_size;
    row_ptr[idx]         = __half_as_ushort(k_blk[idx]);
    row_ptr[words + idx] = __half_as_ushort(v_blk[idx]);
}

// RDP (Row-Diagonal Parity, Corbett et al., FAST'04); the same encoding as
// kernels/rdp/kernel.cu, which also implements recovery of two lost rows.
// p is the smallest prime >= max(3, nd + 1). Each row of S words is viewed as a
// [p-1][W] matrix, and column s is an independent stripe. Data disks nd..p-2 are
// imaginary zeros, disk p-1 is P, block (r, j) lies on diagonal (r + j) mod p,
// and Q stores diagonals 0..p-2 (diagonal p-1 is not stored).

static int rdp_prime(int nd) {
    for (int p = std::max(3, nd + 1);; ++p) {
        bool prime = true;
        for (int q = 2; q * q <= p; ++q) {
            if (p % q == 0) { prime = false; break; }
        }
        if (prime) return p;
    }
}

// P[c] = XOR of the nd data rows at word c. Used for RDP's P and for XOR parity.
__global__ void rdp_row_parity_kernel(uint16_t* __restrict__ rows, int nd, long long S)
{
    const long long stride = (long long)blockDim.x * gridDim.x;
    for (long long c = blockIdx.x * (long long)blockDim.x + threadIdx.x; c < S; c += stride) {
        uint16_t acc = 0;
        for (int j = 0; j < nd; ++j) acc ^= rows[(long long)j * S + c];
        rows[(long long)nd * S + c] = acc;
    }
}

// Q[i][s] = XOR over disks j in {0..nd-1, P} of B_j[(i - j) mod p][s], skipping
// the imaginary row p-1. Runs after rdp_row_parity_kernel.
__global__ void rdp_diag_parity_kernel(uint16_t* __restrict__ rows, int nd, long long S, int p, long long W)
{
    const uint16_t* P = rows + (long long)nd * S;
    uint16_t* Q = rows + (long long)(nd + 1) * S;
    const long long stride = (long long)blockDim.x * gridDim.x;
    for (long long c = blockIdx.x * (long long)blockDim.x + threadIdx.x; c < S; c += stride) {
        const int i = (int)(c / W);
        const long long s = c - (long long)i * W;
        uint16_t acc = 0;
        for (int j = 0; j < nd; ++j) {
            const int r = (i - j + p) % p;
            if (r != p - 1) acc ^= rows[(long long)j * S + (long long)r * W + s];
        }
        const int rp = (i + 1) % p;
        if (rp != p - 1) acc ^= P[(long long)rp * W + s];
        Q[c] = acc;
    }
}

void pack_row_from_block_launcher(
    torch::Tensor k_blk, torch::Tensor v_blk, torch::Tensor shards, int row)
{
    TORCH_CHECK(k_blk.is_cuda() && v_blk.is_cuda() && shards.is_cuda(), "CUDA tensors required.");
    TORCH_CHECK(k_blk.dtype() == torch::kHalf && v_blk.dtype() == torch::kHalf, "KV must be fp16.");
    TORCH_CHECK(shards.dtype() == torch::kUInt16, "shards must be uint16.");
    TORCH_CHECK(k_blk.is_contiguous() && v_blk.is_contiguous(), "KV must be contiguous.");
    TORCH_CHECK(shards.dim() == 2, "shards must be [rows, S].");

    long long words = k_blk.numel();
    int64_t S = shards.size(1);
    TORCH_CHECK(S >= 2 * words, "shard_size must be >= 2 * words.");

    int threads = 256;
    int blocks  = (int)((words + threads - 1) / threads);

    auto stream = at::cuda::getCurrentCUDAStream();
    pack_row_from_block_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const half*>(k_blk.data_ptr<torch::Half>()),
        reinterpret_cast<const half*>(v_blk.data_ptr<torch::Half>()),
        shards.data_ptr<uint16_t>(),
        words, row, (int)S
    );
}

static inline int calc_blocks(long long work, int threads = 256) {
    const long long blocks = (work + threads - 1) / threads;
    return (int)std::min<long long>(std::max<long long>(blocks, 1), 65535LL * 16);
}

int stripe_rows(int nd) {
    TORCH_CHECK(nd > 0, "nd must be positive");
    return rdp_prime(nd) - 1;
}

void compute_rdp_parity_launcher(
    torch::Tensor rows, // [(nd+2), S]; the first nd rows are data, padded with zeros
    int nd, int S)
{
    TORCH_CHECK(rows.is_cuda() && rows.is_contiguous(), "rows must be a contiguous CUDA tensor");
    TORCH_CHECK(rows.dtype() == torch::kUInt16, "rows must be uint16");
    TORCH_CHECK(nd > 0 && rows.dim() == 2 && rows.size(0) == nd + 2 && rows.size(1) == S,
                "rows must have shape [nd + 2, S]");
    const int p = rdp_prime(nd);
    TORCH_CHECK(S > 0 && S % (p - 1) == 0, "S must be a positive multiple of stripe_rows(nd) = ", p - 1);

    auto stream = at::cuda::getCurrentCUDAStream();
    uint16_t* ptr = rows.data_ptr<uint16_t>();
    rdp_row_parity_kernel<<<calc_blocks(S), 256, 0, stream>>>(ptr, nd, S);
    rdp_diag_parity_kernel<<<calc_blocks(S), 256, 0, stream>>>(ptr, nd, S, p, (long long)(S / (p - 1)));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Single XOR parity (n data + 1 parity, the P row of RDP alone). No stripe padding.
void compute_xor_parity_launcher(torch::Tensor rows, int nd, int S)
{
    TORCH_CHECK(rows.is_cuda() && rows.is_contiguous(), "rows must be a contiguous CUDA tensor");
    TORCH_CHECK(rows.dtype() == torch::kUInt16, "rows must be uint16");
    TORCH_CHECK(nd > 0 && S > 0 && rows.dim() == 2 && rows.size(0) == nd + 1 && rows.size(1) == S,
                "rows must have shape [nd + 1, S]");
    auto stream = at::cuda::getCurrentCUDAStream();
    rdp_row_parity_kernel<<<calc_blocks(S), 256, 0, stream>>>(rows.data_ptr<uint16_t>(), nd, S);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pack_row_from_block", &pack_row_from_block_launcher,
          py::arg("k_blk"), py::arg("v_blk"), py::arg("shards"), py::arg("row"));
    m.def("compute_rdp_parity", &compute_rdp_parity_launcher,
          py::arg("rows"), py::arg("nd"), py::arg("S"));
    m.def("compute_xor_parity", &compute_xor_parity_launcher,
          py::arg("rows"), py::arg("nd"), py::arg("S"));
    m.def("stripe_rows", &stripe_rows, py::arg("nd"));
}
