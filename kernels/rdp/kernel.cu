// MIT License
// Copyright (c) 2026 Youpeng (Kenneth) Zhao
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// RDP (Row-Diagonal Parity, Corbett et al., FAST'04) over FP16 K/V bit patterns.
//
// Layout: shards is [(nd + 2) x S] uint16. Rows 0..nd-1 hold the packed K|V
// stream, row nd is the row parity P, row nd+1 is the diagonal parity Q.
//
// p is the smallest prime >= max(3, nd + 1). Every shard is viewed as a
// [p-1][W] matrix (S = (p-1) * W); column s is an independent RDP stripe of
// p-1 words. In a stripe, disks 0..nd-1 are data, disks nd..p-2 are imaginary
// all-zero data disks, and disk p-1 is P. Block (r, j) lies on diagonal
// (r + j) mod p; Q stores diagonals 0..p-2 and diagonal p-1 is not stored.
// Any two data shards can then be rebuilt by two XOR chains per stripe.

#include <stdint.h>
#include <climits>
#include <algorithm>

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/ATen.h>

namespace py = pybind11;

typedef unsigned short u16;

// ============================== helpers =====================================

__device__ __forceinline__ u16 h2u(half h) { return __half_as_ushort(h); }
__device__ __forceinline__ half u2h(u16 u) { return __ushort_as_half(u); }

static int rdp_prime(int nd) {
    for (int p = std::max(3, nd + 1);; ++p) {
        bool prime = true;
        for (int q = 2; q * q <= p; ++q) {
            if (p % q == 0) { prime = false; break; }
        }
        if (prime) return p;
    }
}

// ========================= pack (tokens-major) ===============================

__global__ void pack_scatter_kernel_full(
    const half* __restrict__ key_TN,     // [T, n]
    const half* __restrict__ val_TN,     // [T, n]
    u16* __restrict__ shards,            // [(nd+2) x S]
    int T, int n, int nd, int S)
{
    if (T <= 0 || n <= 0 || nd <= 0 || S <= 0) return;

    int token_id = blockIdx.x;
    if (token_id >= T) return;

    const int tid = threadIdx.x;
    const int BS  = blockDim.x;

    const half* k_row = key_TN + (long long)token_id * n;
    const half* v_row = val_TN + (long long)token_id * n;

    long long baseK = (long long)token_id * n;
    long long baseV = (long long)T * n + (long long)token_id * n;

    int rowK0 = (int)(baseK / S);
    int offK0 = (int)(baseK - (long long)rowK0 * S);
    int rowV0 = (int)(baseV / S);
    int offV0 = (int)(baseV - (long long)rowV0 * S);

    int i = tid;
    while (i < n) {
        u16 wk = h2u(k_row[i]);
        u16 wv = h2u(v_row[i]);

        int offK = offK0 + i, rowK = rowK0;
        if (offK >= S) { int bump = offK / S; offK -= bump * S; rowK += bump; }
        if (rowK < nd) shards[(long long)rowK * S + offK] = wk;

        int offV = offV0 + i, rowV = rowV0;
        if (offV >= S) { int bump2 = offV / S; offV -= bump2 * S; rowV += bump2; }
        if (rowV < nd) shards[(long long)rowV * S + offV] = wv;

        i += BS;
    }
}

// ============================ load (tokens-major) ============================

__global__ void load_full_kernel(
    const u16* __restrict__ shards,
    half* __restrict__ out_half_TN,      // [T*n]K | [T*n]V
    int T, int n, int nd, int S)
{
    if (T <= 0 || n <= 0 || nd <= 0 || S <= 0) return;

    int token_id = blockIdx.x;
    if (token_id >= T) return;

    const int tid = threadIdx.x;
    const int BS  = blockDim.x;

    half* dK = out_half_TN + (long long)token_id * n;
    half* dV = out_half_TN + (long long)T * n + (long long)token_id * n;

    long long baseK = (long long)token_id * n;
    long long baseV = (long long)T * n + (long long)token_id * n;

    int rowK0 = (int)(baseK / S);
    int offK0 = (int)(baseK - (long long)rowK0 * S);
    int rowV0 = (int)(baseV / S);
    int offV0 = (int)(baseV - (long long)rowV0 * S);

    int i = tid;
    while (i < n) {
        int offK = offK0 + i, rowK = rowK0;
        if (offK >= S) { int bump = offK / S; offK -= bump * S; rowK += bump; }
        u16 uk = 0;
        if (rowK < nd) uk = shards[(long long)rowK * S + offK];
        dK[i] = u2h(uk);

        int offV = offV0 + i, rowV = rowV0;
        if (offV >= S) { int bump2 = offV / S; offV -= bump2 * S; rowV += bump2; }
        u16 uv = 0;
        if (rowV < nd) uv = shards[(long long)rowV * S + offV];
        dV[i] = u2h(uv);

        i += BS;
    }
}

// ============================ encode (P, then Q) =============================

// P[c] = XOR of the data shards at word c.
__global__ void rdp_row_parity_kernel(u16* __restrict__ shards, int nd, long long S)
{
    const long long stride = (long long)blockDim.x * gridDim.x;
    for (long long c = blockIdx.x * (long long)blockDim.x + threadIdx.x; c < S; c += stride) {
        u16 acc = 0;
        for (int j = 0; j < nd; ++j) acc ^= shards[(long long)j * S + c];
        shards[(long long)nd * S + c] = acc;
    }
}

// Q[i][s] = XOR over disks j in {0..nd-1, P} of B_j[(i - j) mod p][s], skipping
// row p-1 (the imaginary row). Needs P to be complete.
__global__ void rdp_diag_parity_kernel(u16* __restrict__ shards, int nd, long long S, int p, long long W)
{
    const u16* P = shards + (long long)nd * S;
    u16* Q = shards + (long long)(nd + 1) * S;
    const long long stride = (long long)blockDim.x * gridDim.x;
    for (long long c = blockIdx.x * (long long)blockDim.x + threadIdx.x; c < S; c += stride) {
        const int i = (int)(c / W);
        const long long s = c - (long long)i * W;
        u16 acc = 0;
        for (int j = 0; j < nd; ++j) {
            const int r = (i - j + p) % p;
            if (r != p - 1) acc ^= shards[(long long)j * S + (long long)r * W + s];
        }
        const int rp = (i + 1) % p;            // row of disk p-1 (P) on diagonal i
        if (rp != p - 1) acc ^= P[(long long)rp * W + s];
        Q[c] = acc;
    }
}

// ================================ recovery ===================================

// Rebuild one data shard from P. Reads every shard except `miss`.
__global__ void rdp_reconstruct_single_kernel(u16* __restrict__ shards, int nd, long long S, int miss)
{
    const u16* P = shards + (long long)nd * S;
    const long long stride = (long long)blockDim.x * gridDim.x;
    for (long long c = blockIdx.x * (long long)blockDim.x + threadIdx.x; c < S; c += stride) {
        u16 acc = P[c];
        for (int r = 0; r < nd; ++r) {
            if (r != miss) acc ^= shards[(long long)r * S + c];
        }
        shards[(long long)miss * S + c] = acc;
    }
}

// B_x[r][s] ^ B_y[r][s], from the row parity of stripe s.
__device__ __forceinline__ u16 row_rest(const u16* __restrict__ shards, int nd, long long S,
                                        long long W, int x, int y, int r, long long s)
{
    const long long off = (long long)r * W + s;
    u16 acc = shards[(long long)nd * S + off];
    for (int j = 0; j < nd; ++j) {
        if (j != x && j != y) acc ^= shards[(long long)j * S + off];
    }
    return acc;
}

// XOR of the blocks of x and y that lie on stored diagonal d of stripe s.
__device__ __forceinline__ u16 diag_rest(const u16* __restrict__ shards, int nd, long long S,
                                         int p, long long W, int x, int y, int d, long long s)
{
    u16 acc = shards[(long long)(nd + 1) * S + (long long)d * W + s];
    for (int j = 0; j < nd; ++j) {
        if (j == x || j == y) continue;
        const int r = (d - j + p) % p;
        if (r != p - 1) acc ^= shards[(long long)j * S + (long long)r * W + s];
    }
    const int rp = (d + 1) % p;
    if (rp != p - 1) acc ^= shards[(long long)nd * S + (long long)rp * W + s];
    return acc;
}

// Rebuild data shards x != y. One thread per stripe; the thread never reads
// rows x or y, so the kernel's result does not depend on their contents.
__global__ void rdp_reconstruct_double_kernel(u16* __restrict__ shards, int nd, long long S,
                                              int p, long long W, int x, int y)
{
    const long long stride = (long long)blockDim.x * gridDim.x;
    for (long long s = blockIdx.x * (long long)blockDim.x + threadIdx.x; s < W; s += stride) {
        // Chain 1 starts on the diagonal that misses x, chain 2 on the one that
        // misses y. Each walks diagonals until the unstored diagonal p-1; the
        // two chains together cover all 2(p-1) missing blocks.
        for (int chain = 0; chain < 2; ++chain) {
            const int u = chain == 0 ? x : y;
            const int v = chain == 0 ? y : x;
            int d = (u - 1 + p) % p;
            u16 known_u = 0;                    // u's block on diagonal d (absent at the start)
            for (int step = 0; step < p && d != p - 1; ++step) {
                const int r = (d - v + p) % p;  // v's row on diagonal d
                const u16 bv = diag_rest(shards, nd, S, p, W, x, y, d, s) ^ known_u;
                const u16 bu = row_rest(shards, nd, S, W, x, y, r, s) ^ bv;
                shards[(long long)v * S + (long long)r * W + s] = bv;
                shards[(long long)u * S + (long long)r * W + s] = bu;
                known_u = bu;
                d = (r + u) % p;                // diagonal of u's block in row r
            }
        }
    }
}

// ============================ Host utilities =================================

static inline int calc_blocks(long long work, int threads = 256) {
    if (work <= 0) return 1;
    long long blocks = (work + threads - 1) / threads;
    return (int)std::min<long long>(std::max<long long>(blocks, 1), 65535LL * 16);
}

static inline void checkLastKernel(const char* what) {
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, what, ": ", cudaGetErrorString(err));
}

static void check_shards(const torch::Tensor& shards, int nd, int S) {
    TORCH_CHECK(nd > 0, "num_data_shards must be positive");
    TORCH_CHECK(shards.is_cuda() && shards.is_contiguous(), "shards must be a contiguous CUDA tensor");
    TORCH_CHECK(shards.scalar_type() == torch::kUInt16, "shards must be uint16");
    TORCH_CHECK(shards.dim() == 2 && shards.size(0) == nd + 2 && shards.size(1) == S,
                "shards must have shape [num_data_shards + 2, shard_size]");
    const int rows = rdp_prime(nd) - 1;
    TORCH_CHECK(S > 0 && S % rows == 0, "shard_size must be a positive multiple of stripe_rows(",
                nd, ") = ", rows);
}

static void check_kv(const torch::Tensor& t, const char* name, long long numel) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous(), name, " must be a contiguous CUDA tensor");
    TORCH_CHECK(t.scalar_type() == torch::kHalf, name, " must be fp16");
    TORCH_CHECK(t.numel() == numel, name, " has the wrong number of elements");
}

// ===================== Exported host-side entrypoints ========================

int stripe_rows(int nd) {
    TORCH_CHECK(nd > 0, "num_data_shards must be positive");
    return rdp_prime(nd) - 1;
}

void fused_backup_full_kv_launcher(torch::Tensor K_TN, torch::Tensor V_TN, torch::Tensor shards,
                                   int nd, int S, int T, int n)
{
    check_shards(shards, nd, S);
    check_kv(K_TN, "K_TN", (long long)T * n);
    check_kv(V_TN, "V_TN", (long long)T * n);
    TORCH_CHECK((long long)nd * S >= 2LL * T * n, "data shards are too small for K|V");

    const int p = rdp_prime(nd);
    const long long W = S / (p - 1);
    auto stream = at::cuda::getCurrentCUDAStream();
    u16* sh = shards.data_ptr<u16>();

    pack_scatter_kernel_full<<<std::max(1, T), 512, 0, stream>>>(
        reinterpret_cast<const half*>(K_TN.data_ptr<torch::Half>()),
        reinterpret_cast<const half*>(V_TN.data_ptr<torch::Half>()),
        sh, T, n, nd, S);
    checkLastKernel("pack_scatter_kernel_full");

    rdp_row_parity_kernel<<<calc_blocks(S), 256, 0, stream>>>(sh, nd, S);
    checkLastKernel("rdp_row_parity_kernel");

    rdp_diag_parity_kernel<<<calc_blocks(S), 256, 0, stream>>>(sh, nd, S, p, W);
    checkLastKernel("rdp_diag_parity_kernel");
}

void fused_recovery_full_kv_launcher(torch::Tensor shards, torch::Tensor out_half_TN,
                                     int nd, int S, int T, int n, int miss_a, int miss_b)
{
    check_shards(shards, nd, S);
    check_kv(out_half_TN, "out_half_TN", 2LL * T * n);
    TORCH_CHECK((long long)nd * S >= 2LL * T * n, "data shards are too small for K|V");

    auto norm = [&](int m) { return (m >= 0 && m < nd) ? m : -1; };
    miss_a = norm(miss_a);
    miss_b = norm(miss_b);
    if (miss_a == miss_b) miss_b = -1;
    if (miss_a < 0) std::swap(miss_a, miss_b);

    const int p = rdp_prime(nd);
    const long long W = S / (p - 1);
    auto stream = at::cuda::getCurrentCUDAStream();
    u16* sh = shards.data_ptr<u16>();

    if (miss_b >= 0) {
        rdp_reconstruct_double_kernel<<<calc_blocks(W), 256, 0, stream>>>(
            sh, nd, S, p, W, std::min(miss_a, miss_b), std::max(miss_a, miss_b));
        checkLastKernel("rdp_reconstruct_double_kernel");
    } else if (miss_a >= 0) {
        rdp_reconstruct_single_kernel<<<calc_blocks(S), 256, 0, stream>>>(sh, nd, S, miss_a);
        checkLastKernel("rdp_reconstruct_single_kernel");
    }

    load_full_kernel<<<std::max(1, T), 512, 0, stream>>>(
        sh, reinterpret_cast<half*>(out_half_TN.data_ptr<torch::Half>()), T, n, nd, S);
    checkLastKernel("load_full_kernel");
}

// ============================== Python bindings ==============================

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("stripe_rows", &stripe_rows,
          "Words per RDP stripe (p - 1); shard_size must be a multiple of it",
          py::arg("num_data_shards"));

    m.def("fused_backup_full_kv", &fused_backup_full_kv_launcher,
          "Pack full K|V into data shards and compute RDP parities P and Q",
          py::arg("K_TN"), py::arg("V_TN"), py::arg("shards"),
          py::arg("num_data_shards"), py::arg("shard_size"),
          py::arg("T"), py::arg("n"));

    m.def("fused_recovery_full_kv", &fused_recovery_full_kv_launcher,
          "Recover up to two missing data shards, then unpack full K|V to fp16",
          py::arg("shards"), py::arg("out_half_TN"),
          py::arg("num_data_shards"), py::arg("shard_size"),
          py::arg("T"), py::arg("n"),
          py::arg("missing_a"), py::arg("missing_b"));
}
