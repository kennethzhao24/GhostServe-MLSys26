"""Summarize a run_ttft_sweep.sh output directory as markdown tables.

    python scripts/summarize_ttft.py /runs/llama8b_tp4 [--chunk-size 2048]

TTFT per configuration and prompt length is the median of all runs except the
first (warmup). Per-chunk step times are medians over parity_chunk records that
cover a full chunk.
"""

import argparse
import json
import re
import statistics
from pathlib import Path

LOG_RE = re.compile(r"len(\d+)_run(\d+)\.log$")
TTFT_RE = re.compile(r"\[result\] ttft per request \(ms\): ([\d.]+)")
CONFIGS = ("none", "xor", "rdp")
STEPS = (("encode_ms", "Encode"), ("gpu_to_cpu_ms", "GPU→CPU parity copy"),
         ("cpu_to_gpu_ms", "CPU→GPU parity copy"))


def load_ttft(cfg_dir):
    runs = {}
    for path in cfg_dir.glob("len*_run*.log"):
        length, run = map(int, LOG_RE.search(path.name).groups())
        match = TTFT_RE.search(path.read_text(encoding="utf-8", errors="replace"))
        if match:
            runs.setdefault(length, {})[run] = float(match.group(1))
    medians = {}
    for length, by_run in runs.items():
        timed = [ms for run, ms in sorted(by_run.items()) if run != 1]
        if timed:
            medians[length] = (statistics.median(timed), len(timed))
    return medians


def load_chunks(cfg_dir, chunk_size):
    path = cfg_dir / "ft_metrics.jsonl"
    if not path.exists():
        return []
    # Records before timed_start_line come from the untimed server warmup.
    marker = cfg_dir / "timed_start_line"
    skip = int(marker.read_text().strip() or 0) if marker.exists() else 0
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    chunks = []
    for line in lines[skip:]:
        if line.strip():
            record = json.loads(line)
            if record.get("event") == "parity_chunk" and record.get("num_tokens") == chunk_size:
                chunks.append(record)
    return chunks


def label(length):
    return f"{length // 1024}k" if length % 1024 == 0 else f"{length:,}"


def fmt(ms):
    return f"{ms:,.0f} ms"


def overhead(ms, base):
    return f"+{ms - base:,.0f} ms ({(ms - base) / base:+.1%})"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--chunk-size", type=int, default=2048)
    args = parser.parse_args()

    ttft = {cfg: load_ttft(args.run_dir / cfg) for cfg in CONFIGS if (args.run_dir / cfg).is_dir()}
    if not ttft:
        raise SystemExit(f"no configuration directories under {args.run_dir}")
    lengths = sorted({length for medians in ttft.values() for length in medians})
    coded = [cfg for cfg in ("xor", "rdp") if cfg in ttft]

    header = ["Prompt tokens", "No erasure coding"]
    for cfg in coded:
        header += [cfg.upper(), "Overhead"]
    print(f"## TTFT — {args.run_dir.name}\n")
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for length in lengths:
        base = ttft.get("none", {}).get(length)
        row = [label(length), fmt(base[0]) if base else "—"]
        for cfg in coded:
            value = ttft[cfg].get(length)
            row.append(fmt(value[0]) if value else "—")
            row.append(overhead(value[0], base[0]) if value and base else "—")
        print("| " + " | ".join(row) + " |")
    counts = sorted({n for medians in ttft.values() for _, n in medians.values()})
    print(f"\nMedian of {', '.join(map(str, counts))} timed runs per cell (first run discarded).\n")

    chunks = {cfg: load_chunks(args.run_dir / cfg, args.chunk_size) for cfg in coded}
    if any(chunks.values()):
        print(f"## Per full {args.chunk_size}-token chunk (median)\n")
        print("| Step | " + " | ".join(cfg.upper() for cfg in coded) + " |")
        print("|---|" + "---|" * len(coded))
        for key, name in STEPS:
            cells = []
            for cfg in coded:
                values = [float(c["timings"][key]) for c in chunks[cfg]
                          if c.get("timings", {}).get(key) is not None]
                cells.append(f"{statistics.median(values):.2f} ms" if values else "—")
            print(f"| {name} | " + " | ".join(cells) + " |")
        cells = []
        for cfg in coded:
            sizes = [int(c["timings"]["parity_bytes"]) for c in chunks[cfg]
                     if c.get("timings", {}).get("parity_bytes")]
            cells.append(f"{statistics.median(sizes) / 2**20:.0f} MiB" if sizes else "—")
        print("| Parity size | " + " | ".join(cells) + " |")
        print("\nRecords: " + ", ".join(f"{cfg.upper()} {len(chunks[cfg])}" for cfg in coded))


if __name__ == "__main__":
    main()
