# Llama-3.1-70B-Instruct on 8× H200

## TTFT

| Prompt tokens | No erasure coding | XOR (8,1) | Overhead | RDP (8,2) | Overhead |
|---|---|---|---|---|---|
| 32k | 1,995 ms | 2,238 ms | +244 ms (+12.2%) | 2,254 ms | +260 ms (+13.0%) |
| 64k | 4,409 ms | 4,910 ms | +501 ms (+11.4%) | 4,939 ms | +530 ms (+12.0%) |
| 130k | 11,022 ms | 11,973 ms | +951 ms (+8.6%) | 11,930 ms | +908 ms (+8.2%) |

## Per-chunk steps

Median over all full 2,048-token chunks of the timed runs.

| Step | XOR (8,1) | RDP (8,2) |
|---|---|---|
| Encode | 0.22 ms | 1.02 ms |
| GPU→CPU parity copy | 1.65 ms | 3.15 ms |
| CPU→GPU parity copy | 1.56 ms | 3.06 ms |
