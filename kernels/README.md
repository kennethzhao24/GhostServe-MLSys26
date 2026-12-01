# Erasure Coding Kernels (CUDA)

This directory contains XOR, RDP, and Reed–Solomon (RS) CUDA extensions for FP16
KV cache, their Python wrappers, and a benchmark entry point.

| Path | Contents |
|---|---|
| `xor/kernel.cu`, `rdp/kernel.cu`, `rs/kernel.cu` | CUDA sources |
| `setup.py`, `build.sh` | Build scripts |
| `sm90/*.so` | Prebuilt extensions for GH200 (aarch64, sm_90), Python 3.12, PyTorch 2.11, CUDA 13.0 |
| `function.py`, `utils.py`, `benchmark.py` | Wrappers and benchmark |

## Build

```bash
./build.sh                     # in-place build for TORCH_CUDA_ARCH_LIST (default 9.0)
./build.sh --update-prebuilt   # also overwrite sm90/<name>.so with the new builds
```

The benchmark loads an in-place build (`<name>.cpython-*.so`) when one exists, and
otherwise falls back to `sm90/<name>.so`. Rebuild when you use a different GPU,
Python, PyTorch, or CUDA version.

## Benchmark

Each run encodes random FP16 K/V tensors of shape `[batch, heads, seq, head_dim]`
into data and parity shards, erases `--missing_shards`, and recovers them. It
reports the mean CUDA time of 10 calls after 3 warm-up calls. With `--check`, it
also verifies that the recovered K/V match the originals bit for bit, reports how
many elements differ, and exits with status 1 on a mismatch.

```bash
python benchmark.py \
   --algorithm xor \
   --num_data_shards 8 \
   --num_parity_shards 1 \
   --missing_shards 0 \
   --batch 1 \
   --heads 8 \
   --seq 32768 \
   --head_dim 128 \
   --check
```

RDP (row-diagonal parity) uses two XOR parity shards and recovers any one or two
missing data shards. Each shard is split into stripes of p − 1 words, where p is
the smallest prime ≥ max(3, num_data_shards + 1), so shards are padded to a whole
number of stripes:

```bash
python benchmark.py --algorithm rdp --num_data_shards 8 --missing_shards 0 1 --check
```

RS takes any number of parity shards and recovers as many missing shards as it
has parity shards. Shard indices `num_data_shards` and above are parity shards:

```bash
python benchmark.py --algorithm rs --num_data_shards 8 --num_parity_shards 2 --missing_shards 0 9 --check
```
