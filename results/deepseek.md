# DeepSeek-R1-Distill-Qwen-32B on 8× H200


## TTFT

| Prompt tokens | No erasure coding | XOR (8,1) | Overhead | RDP (8,2) | Overhead |
|---|---|---|---|---|---|
| 32k | 1,147 ms | 1,348 ms | +200 ms (+17.5%) | 1,396 ms | +249 ms (+21.7%) |
| 64k | 2,573 ms | 2,947 ms | +374 ms (+14.5%) | 3,061 ms | +488 ms (+19.0%) |
| 130k | 6,514 ms | 7,347 ms | +833 ms (+12.8%) | 7,568 ms | +1,054 ms (+16.2%) |

## Per-chunk steps

Median over all full 2,048-token chunks of the timed runs.

| Step | XOR (8,1) | RDP (8,2) |
|---|---|---|
| Encode | 0.17 ms | 0.79 ms |
| GPU→CPU parity copy | 1.33 ms | 2.51 ms |
| CPU→GPU parity copy | 1.24 ms | 2.45 ms |

