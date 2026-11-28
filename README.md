# GhostServe
[GhostServe](https://proceedings.mlsys.org/paper_files/paper/2026/file/d99e8e80a6c41e148db686918dd7eab3-Paper-Conference.pdf) is a lightweight checkpointing protocol for KV cache in LLM serving systems. It operates based on the classical idea of erasure coding, where it generates additional parity KV cache stored in host memory to protect distributed GPU KV cache. This code provides a monkey patch for SGLang v0.5.12.post1.

## Run with the GH200 SGLang container

From the repository root, enter the container:

```bash
/u/yzhao25/pr-branch/preview/FluxServe/gh200/run_sgl_container.sh
```

Inside the container, launch SGLang with the optional patch:

```bash
cd /u/yzhao25/GhostServe-MLSys26
python -m python.launch_sglang \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --tp 4 --gpus 0,1,2,3 \
  --chunk-size 2048 \
  --dtype bfloat16 \
  --kv-cache-dtype auto \
  --gather-kv true \
  --metrics-file ./ft_metrics.jsonl
```

Set `HF_TOKEN` before launching if the model requires access. Adjust the model, GPU list, and tensor parallel size for your node. Omit `--gpus` to use the container's current `CUDA_VISIBLE_DEVICES`. `--gather-kv false` launches ordinary SGLang. Additional SGLang options can follow `--server-args`.

The patch runs after each ordinary EXTEND prefill chunk and covers all local MHA KV layers. It requires FP16 or BF16 KV cache, tensor parallelism, and SGLang 0.5.12.post1. Mixed chunk execution, pipeline parallelism, data parallelism, FP8 KV, and other KV pool types are outside this implementation. The launcher does not enable mixed chunks.

`--parity` selects the erasure code, with the TP ranks as the n data shards: `rdp` (default) adds two parity shards, an (n, 2) code, and `xor` adds one, an (n, 1) code. With `--tp 4`, RDP parity is 50% of the KV it protects and XOR parity 25%.

`ft_metrics.jsonl` contains `ghostserve_status` records stating whether the patch activated and `parity_chunk` records with the erasure code, destination rank, chunk size, parity size, and timing measurements. If the patch cannot activate, SGLang continues serving and writes an inactive status. This implementation generates and measures parity; it does not retain parity for recovery or restore failed ranks. The RDP parity uses the same encoding as `kernels/rdp`, whose decoder can rebuild the KV of any one or two lost ranks from it; XOR parity can rebuild one.

The CUDA extension is built at runtime in the container against its installed PyTorch and CUDA 13.0 toolchain. A prebuilt `.so` from a different PyTorch or CUDA environment is not used.

## Measure time to first token

Once the server is ready, open a second shell in the same container and send a batch of streamed requests:

```bash
cd /u/yzhao25/GhostServe-MLSys26
python -m python.bench_ttft \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --chunk-size 2048 --batch-size 16 \
  --input-tokens 32768 \
  --metrics-file ./ft_metrics.jsonl
```

The benchmark prints the KV cache size of one request, the TTFT of each request with min/median/mean/p95, the patch status reported by each worker, and a summary of the `parity_chunk` records written during this run (chunk count, tokens covered, parity size, encode and copy times), followed by the last raw record. Both commands default to `./ft_metrics.jsonl`; pass the same explicit path when running them from different directories. The server clears this file at startup.

## Measure erasure-coding overhead

The batch above sends 16 identical prompts at once. SGLang prefills one of them and serves the other 15 from its radix cache, and their TTFT is dominated by request handling, which hides the cost of erasure coding. To measure that cost, send one request at a time with the radix cache disabled, and start a fresh server for each configuration:

```bash
# Server, once per configuration: --gather-kv false, or --gather-kv true with --parity xor or rdp
python -m python.launch_sglang \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --tp 4 --gpus 0,1,2,3 --chunk-size 2048 \
  --dtype bfloat16 --kv-cache-dtype auto \
  --gather-kv true --parity rdp \
  --metrics-file ./ft_metrics.jsonl \
  --server-args --disable-radix-cache

# Client: run several times and discard the first run as warmup
python -m python.bench_ttft \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --chunk-size 2048 --batch-size 1 \
  --input-tokens 32768 \
  --metrics-file ./ft_metrics.jsonl
```

The overhead is the median TTFT with `--gather-kv true` minus the median TTFT with `--gather-kv false`.

## Results

TTFT on 4× NVIDIA GH200 120GB in the SGLang container (SGLang 0.5.12.post1, PyTorch 2.11, CUDA 13.0), measured with the method above: Llama-3.1-8B-Instruct, BF16 KV, TP=4, chunk size 2048, batch size 1, radix cache disabled. Each value is the median of 5 runs after one warmup run.

| Prompt tokens | No erasure coding | XOR (4,1) | Overhead | RDP (4,2) | Overhead |
|---|---|---|---|---|---|
| 2k | 320 ms | 331 ms | +10 ms (+3.3%) | 328 ms | +8 ms (+2.4%) |
| 4k | 344 ms | 364 ms | +20 ms (+5.9%) | 390 ms | +47 ms (+13.6%) |
| 8k | 376 ms | 449 ms | +73 ms (+19.5%) | 456 ms | +81 ms (+21.4%) |
| 16k | 536 ms | 625 ms | +89 ms (+16.6%) | 640 ms | +104 ms (+19.3%) |
| 32k | 820 ms | 1,007 ms | +187 ms (+22.8%) | 1,032 ms | +212 ms (+25.8%) |
| 64k | 1,705 ms | 1,915 ms | +210 ms (+12.3%) | 1,960 ms | +255 ms (+14.9%) |
| 128k | 4,140 ms | 4,657 ms | +517 ms (+12.5%) | 4,771 ms | +632 ms (+15.3%) |

Each full 2,048-token chunk carries 256 MiB of KV across the 4 ranks. XOR adds 64 MiB of parity (25%) and RDP adds 128 MiB (50%). Per full chunk, the median times of the steps the patch records are:

| Step | XOR (4,1) | RDP (4,2) |
|---|---|---|
| Encode | 0.15 ms | 0.58 ms |
| GPU→CPU parity copy | 0.81 ms | 1.57 ms |
| CPU→GPU parity copy | 0.80 ms | 1.55 ms |

- The overhead peaks at 32k tokens and falls to 12–15% at 64k–128k. The patch's cost grows linearly with the number of chunks, while the cost of prefill attention grows faster with prompt length. At 2k–4k, the overhead is within the run-to-run variation of ±20–33 ms.
- XOR is cheaper than RDP only because its parity is half the size: about 1.9 ms less per chunk, or 114 ms at 128k.
- Most of the 6–12 ms that erasure coding adds per chunk at 16k–128k is shared by both codes: reading the KV of all 32 layers, gathering it onto one GPU, and synchronizing. The steps that depend on the code take 1.8 ms for XOR and 3.7 ms for RDP.
- The CPU→GPU copy only measures `cpu_to_gpu_ms` and is not part of checkpointing. It is included in the overhead above: about 50 ms for XOR and 98 ms for RDP at 128k.

## Kernel benchmarks

`kernels/` holds the CUDA sources, build script, and prebuilt binaries for the standalone XOR, RDP, and Reed–Solomon kernels, plus a benchmark of encode and recovery on synthetic FP16 KV. Pass `--check` to verify that recovery is bit-exact. See [kernels/README.md](kernels/README.md).

## Installation without the container

```bash
conda create -n GhostServe python=3.12
conda activate GhostServe
pip install -r requirements.txt
```

`sglang[all]==0.5.12.post1` requires Python 3.10 or newer and installs its own PyTorch and FlashInfer versions. The prebuilt kernels in `kernels/sm90` target GH200 (aarch64, sm_90) with Python 3.12 and the container's PyTorch build.
