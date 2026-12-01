#!/usr/bin/env bash
# TTFT sweep for the erasure-coding overhead measurement (README, "Measure
# erasure-coding overhead"). Run inside the SGLang container from any directory:
#
#   scripts/run_ttft_sweep.sh MODEL TP GPUS TAG
#   scripts/run_ttft_sweep.sh meta-llama/Llama-3.1-8B-Instruct 4 0,1,2,3 llama8b_tp4
#
# For each configuration it starts a fresh server with the radix cache disabled,
# checks that every TP worker activated the patch, runs bench_ttft RUNS times
# per prompt length at batch size 1, and stops the server. Outputs go to
# $OUT_ROOT/TAG/<config>/: server.log, ft_metrics.jsonl, len<L>_run<r>.log.
#
# Environment overrides:
#   CONFIGS            configurations to run (default "none xor rdp")
#   LENGTHS            prompt tokens (default up to 130000; a 131072-token prompt
#                      plus the chat template and output overflows a 128k context)
#   RUNS               runs per length, the first is warmup (default 6)
#   CHUNK              chunked prefill size (default 2048)
#   PORT               server port (default 30000)
#   OUT_ROOT           output root (default /runs)
#   EXTRA_SERVER_ARGS  extra sglang.launch_server args
#   READY_TIMEOUT      seconds to wait for the server (default 1800)
#   WARMUP_LENGTHS     untimed requests sent to each fresh server before the
#                      sweep (default "2048 2048 2048 2048 32768"); the first
#                      few chunks' parity copies to host are 10-25x slower
set -euo pipefail

if [[ $# -ne 4 ]]; then
    sed -n '2,8p' "$0" >&2
    exit 2
fi
MODEL=$1 TP=$2 GPUS=$3 TAG=$4
CONFIGS=${CONFIGS:-"none xor rdp"}
LENGTHS=${LENGTHS:-"2048 4096 8192 16384 32768 65536 130000"}
RUNS=${RUNS:-6}
CHUNK=${CHUNK:-2048}
PORT=${PORT:-30000}
OUT_ROOT=${OUT_ROOT:-/runs}
EXTRA_SERVER_ARGS=${EXTRA_SERVER_ARGS:-}
READY_TIMEOUT=${READY_TIMEOUT:-1800}
WARMUP_LENGTHS=${WARMUP_LENGTHS-"2048 2048 2048 2048 32768"}

cd "$(dirname "$0")/.."
SERVER_PID=""

log() { echo "[sweep $(date +%H:%M:%S)] $*"; }

stop_server() {
    if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        log "stopping server (pgid $SERVER_PID)"
        kill -TERM -- "-$SERVER_PID" 2>/dev/null || true
        for _ in $(seq 60); do
            kill -0 "$SERVER_PID" 2>/dev/null || break
            sleep 1
        done
        kill -KILL -- "-$SERVER_PID" 2>/dev/null || true
    fi
    SERVER_PID=""
    # Wait until the port is closed and the GPUs have released their memory.
    for _ in $(seq 120); do
        local busy
        busy=$(nvidia-smi --id="$GPUS" --query-gpu=memory.used --format=csv,noheader,nounits \
               | awk '$1 > 2048' | wc -l)
        if [[ "$busy" -eq 0 ]] && ! curl -s -o /dev/null "http://127.0.0.1:$PORT/v1/models"; then
            return
        fi
        sleep 2
    done
    log "warning: GPUs $GPUS still hold memory after shutdown"
}
trap stop_server EXIT

wait_ready() {
    local deadline=$((SECONDS + READY_TIMEOUT))
    while (( SECONDS < deadline )); do
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            log "server exited before becoming ready; see $1"
            return 1
        fi
        if curl -sf -o /dev/null "http://127.0.0.1:$PORT/v1/models"; then
            return 0
        fi
        sleep 5
    done
    log "server not ready after ${READY_TIMEOUT}s; see $1"
    return 1
}

check_patch() {
    # Every TP worker must report an active patch; otherwise the numbers are not
    # an erasure-coding measurement.
    python3 - "$1" "$TP" <<'EOF'
import json, sys
path, tp = sys.argv[1], int(sys.argv[2])
statuses = []
for line in open(path, encoding="utf-8"):
    line = line.strip()
    if line:
        record = json.loads(line)
        if record.get("event") == "ghostserve_status":
            statuses.append(record)
active = [s for s in statuses if s.get("active")]
for s in statuses:
    print(f"  pid={s.get('pid')} active={s.get('active')}: {s.get('reason')}")
if len(active) < tp or len(active) != len(statuses):
    print(f"  {len(active)}/{tp} workers active")
    sys.exit(1)
EOF
}

for cfg in $CONFIGS; do
    case $cfg in
        none) ec_args=(--gather-kv false) ;;
        xor|rdp) ec_args=(--gather-kv true --parity "$cfg") ;;
        *) log "unknown config $cfg"; exit 2 ;;
    esac
    dir="$OUT_ROOT/$TAG/$cfg"
    mkdir -p "$dir"
    metrics="$dir/ft_metrics.jsonl"
    server_log="$dir/server.log"

    log "$TAG/$cfg: starting server ($MODEL, TP=$TP, GPUs $GPUS)"
    # shellcheck disable=SC2086
    setsid python -m python.launch_sglang \
        --model "$MODEL" --tp "$TP" --gpus "$GPUS" --chunk-size "$CHUNK" \
        --dtype bfloat16 --kv-cache-dtype auto --port "$PORT" \
        "${ec_args[@]}" --metrics-file "$metrics" \
        --server-args --disable-radix-cache $EXTRA_SERVER_ARGS \
        > "$server_log" 2>&1 &
    SERVER_PID=$!

    if ! wait_ready "$server_log"; then
        stop_server
        continue
    fi
    if [[ $cfg != none ]]; then
        # Workers report their status at the first forward pass, which may come
        # after the HTTP endpoint answers.
        sleep 10
        if ! check_patch "$metrics"; then
            log "$TAG/$cfg: patch inactive; skipping this configuration"
            stop_server
            continue
        fi
    fi

    # Untimed warmup. summarize_ttft.py skips the metrics records written
    # before the line count saved in timed_start_line.
    i=0
    for len in $WARMUP_LENGTHS; do
        i=$((i + 1))
        out="$dir/warmup${i}_len${len}.log"
        python -m python.bench_ttft --model "$MODEL" --chunk-size "$CHUNK" \
            --batch-size 1 --input-tokens "$len" --port "$PORT" \
            --metrics-file "$metrics" > "$out" 2>&1 || log "warmup $i failed; see $out"
    done
    [[ -n "$WARMUP_LENGTHS" ]] && log "$TAG/$cfg: warmup done ($WARMUP_LENGTHS)"
    grep -c . "$metrics" > "$dir/timed_start_line" || true

    for len in $LENGTHS; do
        for run in $(seq "$RUNS"); do
            out="$dir/len${len}_run${run}.log"
            if python -m python.bench_ttft --model "$MODEL" --chunk-size "$CHUNK" \
                   --batch-size 1 --input-tokens "$len" --port "$PORT" \
                   --metrics-file "$metrics" > "$out" 2>&1; then
                log "$TAG/$cfg len=$len run=$run: $(grep -m1 'ttft per request' "$out" | sed 's/.*: //') ms"
            else
                log "$TAG/$cfg len=$len run=$run: failed; see $out"
            fi
        done
    done
    stop_server
done
log "done; summarize with: python scripts/summarize_ttft.py $OUT_ROOT/$TAG"
