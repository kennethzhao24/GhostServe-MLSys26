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
    Launch SGLang Server.
"""

import argparse
import json
import sys
import time
from pathlib import Path

from .server import launch_sglang_server, terminate_process, wait_until_ready


def parse_args():
    parser = argparse.ArgumentParser(
        description="Launch SGLang with optional GhostServe RDP parity for MHA prefill."
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16"])
    parser.add_argument("--kv-cache-dtype", default="auto", choices=["auto"])
    parser.add_argument("--gpus", default=None,
                        help="Comma-separated GPU IDs; defaults to the container's visible GPUs.")
    parser.add_argument("--gather-kv", choices=["true", "false"], default="false",
                        help="Enable the GhostServe parity monkey patch.")
    parser.add_argument("--parity", choices=["rdp", "xor"], default="rdp",
                        help="Erasure code with the TP ranks as data shards: "
                             "rdp adds two parity shards (n, 2), xor adds one (n, 1).")
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--server-python", default=sys.executable)
    parser.add_argument("--download-dir", default=None)
    parser.add_argument("--metrics-file", default="./ft_metrics.jsonl")
    parser.add_argument(
        "--server-args",
        nargs=argparse.REMAINDER,
        help="Pass-through args for sglang.launch_server after this flag.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.tp < 1:
        raise SystemExit("--tp must be positive")
    if args.gpus is not None and len(args.gpus.split(",")) != args.tp:
        raise SystemExit("--gpus must list exactly --tp GPU IDs")
    if args.gather_kv == "true" and args.server_args and "--enable-mixed-chunk" in args.server_args:
        raise SystemExit("GhostServe parity does not support --enable-mixed-chunk")
    started = time.perf_counter()
    proc = None
    try:
        proc, metrics_path = launch_sglang_server(
            model_id=args.model,
            tp=args.tp,
            chunk_size=args.chunk_size,
            port=args.port,
            host=args.host,
            gpus=args.gpus,
            python_bin=args.server_python,
            extra_args=args.server_args,
            dtype=args.dtype,
            kv_cache_dtype=args.kv_cache_dtype,
            download_dir=args.download_dir,
            gather_kv=(args.gather_kv == "true"),
            prog_start_mono=started,
            metrics_file=args.metrics_file,
            parity=args.parity,
        )
        base_url = (
            f"http://127.0.0.1:{args.port}/v1"
            if args.host in ("0.0.0.0", "127.0.0.1", "localhost")
            else f"http://{args.host}:{args.port}/v1"
        )
        wait_until_ready(base_url, timeout_s=900)
        if args.gather_kv == "true":
            statuses = []
            try:
                for line in Path(metrics_path).read_text(encoding="utf-8").splitlines():
                    record = json.loads(line)
                    if record.get("event") == "ghostserve_status":
                        statuses.append(record)
            except (OSError, ValueError) as exc:
                print(f"[ghostserve-rdp] inactive: unable to read hook status: {exc}")
            if not statuses:
                print("[ghostserve-rdp] inactive: no worker reported hook activation")
            elif any(not status.get("active") for status in statuses):
                print("[ghostserve-rdp] warning: at least one worker reported an inactive hook")
        print("[info] Server running. Press Ctrl-C to stop.")
        return proc.wait()
    except KeyboardInterrupt:
        return 130
    finally:
        if proc is not None:
            print("[info] Shutting down SGLang server...")
            terminate_process(proc)


if __name__ == "__main__":
    raise SystemExit(main())
