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
    Measure streamed TTFT against a running SGLang server and summarize the
    GhostServe RDP metrics recorded during the run.
"""

import argparse
import json
import os
import statistics
from pathlib import Path

from .client import measure_ttft_batch
from .model import gib, kv_bytes, load_model_spec, mib
from .server import wait_until_ready


def parse_args():
    parser = argparse.ArgumentParser(
        description="Measure streamed TTFT and summarize GhostServe RDP metrics."
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--chunk-size", type=int, default=1024, help="Used only for KV sizing math.")
    parser.add_argument("--prompt-tokens", type=int, default=None,
                        help="Used only for KV sizing math; defaults to --input-tokens, else 3000.")
    parser.add_argument("--kv-cache-dtype", default="auto", choices=["auto"])
    parser.add_argument("--kv-bytes-per-elem", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--prompt", default="You are a concise assistant. Explain chunked prefill for TP inference in 2 sentences. Then give a one-line use case.")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--api-key", default=os.environ.get("SGLANG_API_KEY", "EMPTY"))
    parser.add_argument("--input-tokens", type=int, default=None, help="If set, generate a synthetic prompt with ~this many tokens.")
    parser.add_argument("--metrics-file", default="./ft_metrics.jsonl")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.prompt_tokens is None:
        args.prompt_tokens = args.input_tokens if args.input_tokens is not None else 3000
    return args


def print_kv_sizing(args):
    spec = load_model_spec(args.model)
    # The GhostServe patch supports only FP16/BF16 KV, i.e. "auto" with a 16-bit model dtype.
    bytes_per_elem = args.kv_bytes_per_elem if args.kv_bytes_per_elem is not None else 2

    first_chunk_bytes = kv_bytes(spec.layers, spec.n_kv_heads, spec.head_dim, args.chunk_size, bytes_per_elem)
    full_prompt_bytes = kv_bytes(spec.layers, spec.n_kv_heads, spec.head_dim, args.prompt_tokens, bytes_per_elem)

    print("\n========== KV Cache Sizing ==========")
    print(f"Model: {args.model}")
    print(f"Layers={spec.layers}, heads={spec.n_heads}, kv_heads={spec.n_kv_heads}, head_dim={spec.head_dim}")
    print(f"KV cache dtype: {args.kv_cache_dtype}  (bytes/elem={bytes_per_elem})")
    print(f"First chunk tokens: {args.chunk_size}")
    print(f"Total prompt tokens: {args.prompt_tokens}   # used for sizing only")
    print(f"Batch size: {args.batch_size}")
    print(f"Per-request KV (first chunk): {mib(first_chunk_bytes):.2f} MiB")
    print(f"Per-request KV (prompt total): {gib(full_prompt_bytes):.3f} GiB")
    print("====================================\n")


def print_ttft(ttft):
    clean = [value for value in ttft if value == value]
    print("[result] ttft per request (ms):", ", ".join(f"{value:.2f}" for value in ttft))
    if clean:
        p95 = statistics.quantiles(clean, n=20)[18] if len(clean) >= 20 else max(clean)
        print(
            f"[result] ttft stats (ms): min={min(clean):.2f} "
            f"median={statistics.median(clean):.2f} mean={statistics.mean(clean):.2f} p95={p95:.2f}"
        )
    else:
        print("[warn] No valid ttft values captured.")


def read_metric_lines(path):
    """Return the metrics file's non-empty lines, or [] if it cannot be read."""
    try:
        with path.open(encoding="utf-8") as metrics:
            return [line.strip() for line in metrics if line.strip()]
    except FileNotFoundError:
        return []
    except OSError as exc:
        print(f"[warn] Could not read server metrics: {exc}")
        return []


def parse_records(lines):
    records = []
    for line in lines:
        try:
            records.append(json.loads(line))
        except ValueError:
            print(f"[warn] Skipping malformed metrics line: {line[:120]}")
    return records


def _stats(values):
    return f"mean={statistics.mean(values):.3f} median={statistics.median(values):.3f}"


def print_metrics_summary(path, start_line):
    lines = read_metric_lines(path)
    print("\n========== GhostServe Parity Metrics ==========")
    print(f"Metrics file: {path.resolve()}")

    statuses = [r for r in parse_records(lines) if r.get("event") == "ghostserve_status"]
    if not statuses:
        print("[warn] No ghostserve_status records; the patch is off (--gather-kv false) "
              "or the server uses a different metrics file.")
    for status in statuses:
        state = "active" if status.get("active") else "inactive"
        print(f"[status] pid={status.get('pid')} {state}: {status.get('reason')}")
    if any(not status.get("active") for status in statuses):
        print("[warn] At least one worker reported an inactive patch.")

    chunks = [r for r in parse_records(lines[start_line:]) if r.get("event") == "parity_chunk"]
    print(f"Parity chunks this run: {len(chunks)}")
    if chunks:
        timings = [chunk.get("timings", {}) for chunk in chunks]
        tokens = sum(int(chunk.get("num_tokens") or 0) for chunk in chunks)
        parity = sum(int(t.get("parity_bytes") or 0) for t in timings)
        schemes = sorted({f"{c.get('scheme')} ({c.get('parity_shards')} parity)" for c in chunks})
        print(f"Erasure code: {', '.join(schemes)}")
        print(f"Tokens covered: {tokens}")
        print(f"Parity generated: {mib(parity):.2f} MiB")
        for key in ("encode_ms", "gpu_to_cpu_ms", "cpu_to_gpu_ms"):
            values = [float(t[key]) for t in timings if t.get(key) is not None]
            if values:
                print(f"{key}: {_stats(values)}")
        print("Last parity_chunk record:")
        print(json.dumps(chunks[-1]))
    print("============================================\n")


def main():
    args = parse_args()
    # The client needs the server's chunk size to reproduce its KV sizing report.
    print_kv_sizing(args)
    base_url = (
        f"http://127.0.0.1:{args.port}/v1"
        if args.host in ("0.0.0.0", "127.0.0.1", "localhost")
        else f"http://{args.host}:{args.port}/v1"
    )
    wait_until_ready(base_url, timeout_s=900)
    metrics_path = Path(args.metrics_file)
    # Records before this point come from server warmup or earlier benchmark runs.
    start_line = len(read_metric_lines(metrics_path))
    print("\n========== Inference (streamed batch) ==========")
    ttft = measure_ttft_batch(
        base_url=base_url,
        api_key=args.api_key,
        prompt=args.prompt,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        input_tokens=args.input_tokens,
        model_id=args.model,
    )
    print_ttft(ttft)
    print_metrics_summary(metrics_path, start_line)


if __name__ == "__main__":
    main()
