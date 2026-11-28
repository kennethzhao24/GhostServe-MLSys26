# GhostServe
[GhostServe](https://proceedings.mlsys.org/paper_files/paper/2026/file/d99e8e80a6c41e148db686918dd7eab3-Paper-Conference.pdf) is a lightweight checkpointing protocol for KV cache in LLM serving systems. It operates based on the classical idea of erasure coding, where it generates additional parity KV cache stored in host memory to protect distributed GPU KV cache. This codebase provides a monkey patch for SGLang v0.5.12.post1 on Hopper SM90 GPUs.

## 1. Environment Setup
```bash
git clone https://github.com/kennethzhao24/GhostServe-MLSys26.git
cd GhostServe-MLSys26 && uv venv --python=3.12 && source .venv/bin/activate
uv pip install -r requirements.txt
```
## 2. Build Kernels
`kernels/` holds the CUDA sources, build script, and prebuilt binaries for the standalone XOR, RDP, and Reed–Solomon kernels, plus a benchmark of encode and recovery on synthetic FP16 KV. Pass `--check` to verify that recovery is bit-exact. See [kernels/README.md](kernels/README.md).
```bash
cd kernels && TORCH_CUDA_ARCH_LIST=9.0 ./build.sh
```
## 3. Launch SGLang Serve
```bash
python -m python.launch_sglang \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --tp 4 \
  --gpus 0,1,2,3 \
  --chunk-size 2048 \
  --dtype bfloat16 \
  --kv-cache-dtype auto \
  --gather-kv true \
  --metrics-file ./ft_metrics.jsonl
```

## 4. Measure TTFT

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