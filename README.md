# GhostServe
[GhostServe](https://proceedings.mlsys.org/paper_files/paper/2026/file/d99e8e80a6c41e148db686918dd7eab3-Paper-Conference.pdf) is a lightweight checkpointing protocol for KV cache in LLM serving systems. It operates based on the classical idea of erasure coding, where it generates additional parity KV cache stored in host memory to protect distributed GPU KV cache. This codebase provides a monkey patch for SGLang v0.5.12.post1 on Hopper SM90 GPUs.

## 1. Environment Setup (Docker)
The `-cu130` image ships SGLang 0.5.12.post1, PyTorch 2.11 and CUDA 13.0, including `nvcc`, which the patch needs to compile its CUDA extension at server startup. Do not use the `-runtime` images, which lack `nvcc`.
```bash
git clone https://github.com/kennethzhao24/GhostServe-MLSys26.git
mkdir -p ~/hf-cache ~/ghostserve-runs
docker pull lmsysorg/sglang:v0.5.12.post1-cu130
docker run -d --init --name ghostserve \
    --gpus all --ipc=host --network host --shm-size 64g \
    --ulimit memlock=-1 --ulimit stack=67108864 \
    -e HF_HOME=/hf -e TORCH_CUDA_ARCH_LIST=9.0 \
    -v "$PWD/GhostServe-MLSys26":/workspace/GhostServe-MLSys26 \
    -v ~/hf-cache:/hf -v ~/ghostserve-runs:/runs \
    -w /workspace/GhostServe-MLSys26 \
    lmsysorg/sglang:v0.5.12.post1-cu130 sleep infinity
docker exec -it ghostserve bash
```
Run all later steps inside the container.

## 2. Build Kernels
`kernels/` holds the CUDA sources, build script, and a benchmark of encode and recovery for the standalone XOR, RDP, and Reed–Solomon kernels on synthetic FP16 KV. Pass `--check` to verify that recovery is bit-exact. See [kernels/README.md](kernels/README.md).
```bash
cd kernels && ./build.sh
python benchmark.py --algorithm rdp --num_data_shards 8 --missing_shards 0 1 --check
cd ..
```

## 3. Download Weights
Llama models are gated: accept the license on Hugging Face and log in first.
```bash
hf auth login
hf download meta-llama/Llama-3.1-70B-Instruct --exclude "original/*"
hf download deepseek-ai/DeepSeek-R1-Distill-Qwen-32B
```
The patch supports models whose KV cache SGLang stores in `MHATokenToKVPool` with FP16 or BF16 KV, such as Llama and Qwen2 models with full attention. It does not support Multi-head Latent Attention (DeepSeek-V3/R1), hybrid sliding-window models (gpt-oss), data or pipeline parallelism, or `--enable-mixed-chunk`.

## 4. Launch SGLang Server
`--gather-kv true` enables the patch, and `--parity` selects the code. The TP ranks are the data shards: `rdp` adds two parity shards (n,2) and `xor` adds one (n,1). Arguments after `--server-args` go to `sglang.launch_server`.
```bash
python -m python.launch_sglang \
  --model meta-llama/Llama-3.1-70B-Instruct \
  --tp 8 --gpus 0,1,2,3,4,5,6,7 \
  --chunk-size 2048 \
  --dtype bfloat16 --kv-cache-dtype auto \
  --gather-kv true --parity rdp \
  --metrics-file ./ft_metrics.jsonl \
  --server-args --disable-radix-cache
```
Every worker should print `[ghostserve-rdp] active`. A worker that prints `inactive` serves requests without erasure coding.

## 5. Measure TTFT
Once the server is ready, open a second shell in the same container and send a streamed request:
```bash
python -m python.bench_ttft \
  --model meta-llama/Llama-3.1-70B-Instruct \
  --chunk-size 2048 --batch-size 1 \
  --input-tokens 32768 \
  --metrics-file ./ft_metrics.jsonl
```

The benchmark prints the KV cache size of one request, the TTFT of each request with min/median/mean/p95, the patch status reported by each worker, and a summary of the `parity_chunk` records written during this run (chunk count, tokens covered, parity size, encode and copy times), followed by the last raw record. Both commands default to `./ft_metrics.jsonl`; pass the same explicit path when running them from different directories. The server clears this file at startup.

To measure the cost of erasure coding, send one request at a time with the radix cache disabled, as above. Otherwise SGLang serves repeated prompts from its cache and skips the prefill that erasure coding adds to. The first few chunks on a fresh server copy parity to host memory 10–25× slower than in steady state, so send a few untimed requests before measuring.

## 6. Reproduce the Results
`scripts/run_ttft_sweep.sh` runs the measurement for one model. For each configuration (no erasure coding, XOR, RDP), it starts a fresh server, checks that every worker activated the patch, sends untimed warmup requests, runs `bench_ttft` several times per prompt length, and stops the server. `scripts/summarize_ttft.py` turns the output into the tables in `results/`.
```bash
LENGTHS="32768 65536 130000" RUNS=4 WARMUP_LENGTHS="2048 2048 32768" \
  scripts/run_ttft_sweep.sh meta-llama/Llama-3.1-70B-Instruct 8 0,1,2,3,4,5,6,7 llama70b_tp8
python scripts/summarize_ttft.py /runs/llama70b_tp8
```

| Model | Results |
|---|---|
| Llama-3.1-70B-Instruct | [results/llama.md](results/llama.md) |
| DeepSeek-R1-Distill-Qwen-32B | [results/deepseek.md](results/deepseek.md) |

All results were measured on 8× NVIDIA H200 141GB (x86_64, NVSwitch) in the container above: TP=8, chunk size 2048, BF16 KV, batch size 1, radix cache disabled. Each server received three untimed warmup requests (2k, 2k, 32k). Each TTFT is the median of 3 runs after one discarded run. The overhead is the median TTFT with erasure coding minus the median TTFT without it. The longest prompt is 130,000 tokens rather than 131,072, so that the prompt, the chat template and 64 output tokens fit the 128k context.
