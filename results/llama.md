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