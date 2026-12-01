"""RDP or XOR parity monkey patch for the SGLang 0.5.12.post1 MHA prefill path.

GHOSTSERVE_PARITY selects the code, with the TP ranks as the n data shards:
"rdp" (default) adds two parity shards (n, 2); "xor" adds one (n, 1).
"""

import functools
import importlib.machinery
import importlib.metadata
import json
import os
import sys
import time


TARGET_MODULE = "sglang.srt.model_executor.model_runner"
TARGET_VERSION = "0.5.12.post1"
PARITY_SHARDS = {"rdp": 2, "xor": 1}
_RDP_MODULE = None


def _log(message):
    print(f"[ghostserve-rdp] {message}", flush=True)


def _append_metrics(record):
    path = os.getenv("FT_METRICS_FILE")
    if not path:
        return
    try:
        line = (json.dumps(record) + "\n").encode("utf-8")
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            os.write(fd, line)
        finally:
            os.close(fd)
    except OSError as exc:
        _log(f"metrics write failed: {exc}")


def _status(active, reason):
    _log(f"{'active' if active else 'inactive'}: {reason}")
    _append_metrics({"event": "ghostserve_status", "active": active,
                     "reason": reason, "pid": os.getpid()})


def _disable(state, reason):
    if state.get("active") or not state.get("reported"):
        _status(False, reason)
    state["active"] = False
    state["reported"] = True


def _ensure_rdp_module():
    global _RDP_MODULE
    if _RDP_MODULE is None:
        from torch.utils.cpp_extension import load

        source = os.path.join(os.path.dirname(__file__), "rdp_kv_ops.cu")
        _log(f"loading CUDA extension from {source}")
        _RDP_MODULE = load(
            name="rdp_kv_ops",
            sources=[source],
            extra_cuda_cflags=["-O3"],
            extra_cflags=["-O3"],
            with_cuda=True,
            verbose=False,
        )
    return _RDP_MODULE


def _initialize_runner(runner):
    state = {"active": False, "reported": False, "chunk_id": 0, "group": None}
    runner._ghostserve_rdp_state = state
    try:
        import torch
        from sglang.srt.distributed.parallel_state import get_tp_group
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

        state["group"] = get_tp_group()
        scheme = os.getenv("GHOSTSERVE_PARITY", "rdp")
        if scheme not in PARITY_SHARDS:
            raise ValueError(f"GHOSTSERVE_PARITY={scheme!r} is unsupported; use rdp or xor")
        state["scheme"] = scheme
        args = runner.server_args
        if (getattr(args, "dp_size", 1) or 1) != 1:
            raise ValueError("data parallelism is unsupported")
        if (getattr(args, "pp_size", 1) or 1) != 1:
            raise ValueError("pipeline parallelism is unsupported")

        pool = runner.token_to_kv_pool
        if not isinstance(pool, MHATokenToKVPool):
            raise ValueError(f"KV pool {type(pool).__name__} is unsupported")
        if pool.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(f"KV dtype {pool.dtype} is unsupported; use FP16 or BF16")
        if pool.head_dim != pool.v_head_dim or pool.layer_num < 1:
            raise ValueError("unequal K/V dimensions or empty MHA layer set")

        state["pool"] = pool
        state["module"] = _ensure_rdp_module()
        state["active"] = True
        world = state["group"].world_size
        _status(True, f"TP={world}, layers={pool.layer_num}, KV={pool.dtype}, "
                      f"parity={scheme.upper()}({world},{PARITY_SHARDS[scheme]})")
    except Exception as exc:
        _disable(state, str(exc))


def _local_delta(batch, state, torch):
    """Return raw 16-bit K/V words for all local MHA layers in one chunk."""
    pool = state["pool"]
    slots = batch.out_cache_loc
    if not isinstance(slots, torch.Tensor) or slots.ndim != 1:
        raise ValueError("ForwardBatch.out_cache_loc must be a 1D tensor")
    # SGLang reserves slot zero for padded CUDA graph outputs.
    slots = slots[slots > 0].to(dtype=torch.long)
    if slots.numel() == 0:
        return None

    keys = []
    values = []
    # ModelRunner passes an exclusive end_layer, so iterate over layer_num local
    # layers the way SGLang's own pool helpers do.
    for layer_id in range(pool.start_layer, pool.start_layer + pool.layer_num):
        key_cache, value_cache = pool.get_kv_buffer(layer_id)
        if key_cache.dtype != pool.dtype or value_cache.dtype != pool.dtype:
            raise ValueError("KV buffer dtype differs from the pool dtype")
        keys.append(key_cache.index_select(0, slots).reshape(-1))
        values.append(value_cache.index_select(0, slots).reshape(-1))

    key_words = torch.cat(keys).contiguous()
    value_words = torch.cat(values).contiguous()
    if key_words.numel() != value_words.numel() or not key_words.numel():
        raise ValueError("K/V word counts are unequal or empty")
    # A dtype view preserves BF16 bits. A numeric cast to FP16 would not.
    return (key_words.view(torch.float16), value_words.view(torch.float16),
            slots.numel(), len(keys), pool.dtype)


def _gather_to_rank(local_k, local_v, group, destination, torch, dist):
    words = local_k.numel()
    is_destination = group.rank_in_group == destination
    if is_destination:
        keys = torch.empty(group.world_size * words, dtype=torch.float16,
                           device=local_k.device)
        values = torch.empty_like(keys)
        key_list = list(keys.split(words))
        value_list = list(values.split(words))
    else:
        keys = values = None
        key_list = value_list = None

    dist.gather(local_k, gather_list=key_list, group_dst=destination,
                group=group.device_group)
    dist.gather(local_v, gather_list=value_list, group_dst=destination,
                group=group.device_group)
    return (keys, values) if is_destination else None


def _encode_and_record(state, gathered, words, chunk_id, destination, tokens,
                       layers, kv_dtype, torch):
    keys, values = gathered
    world = state["group"].world_size
    extension = state["module"]
    scheme = state["scheme"]
    parity_shards = PARITY_SHARDS[scheme]
    # Each rank's row holds [K | V]; RDP pads it with zeros to whole stripes.
    stripe = extension.stripe_rows(world) if scheme == "rdp" else 1
    shard_size = -(-2 * words // stripe) * stripe
    rows = torch.empty((world + parity_shards, shard_size), dtype=torch.uint16,
                       device=keys.device)
    rows[:world, 2 * words:].zero_()
    for rank in range(world):
        start = rank * words
        extension.pack_row_from_block(
            keys.narrow(0, start, words), values.narrow(0, start, words),
            rows, rank
        )

    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    if scheme == "rdp":
        extension.compute_rdp_parity(rows, nd=world, S=shard_size)
    else:
        extension.compute_xor_parity(rows, nd=world, S=shard_size)
    end.record()
    end.synchronize()
    encode_ms = begin.elapsed_time(end)

    start = time.perf_counter()
    parity = rows[world:].to("cpu", non_blocking=True)
    torch.cuda.synchronize()
    gpu_to_cpu_ms = (time.perf_counter() - start) * 1000.0

    start = time.perf_counter()
    parity.to(rows.device, non_blocking=True)
    torch.cuda.synchronize()
    cpu_to_gpu_ms = (time.perf_counter() - start) * 1000.0

    first_chunk_ms = None
    if chunk_id == 1:
        start_mono = float(os.getenv("FT_PROG_START_MONO", "nan"))
        if start_mono == start_mono:
            first_chunk_ms = (time.perf_counter() - start_mono) * 1000.0

    record = {
        "event": "parity_chunk",
        "scheme": scheme,
        "parity_shards": parity_shards,
        "chunk_id": chunk_id,
        "dst_rank": state["group"].ranks[destination],
        "num_tokens": tokens,
        "num_layers": layers,
        "kv_dtype": str(kv_dtype),
        "first_chunk_wall_ms": first_chunk_ms,
        "timings": {
            "encode_ms": encode_ms,
            "gpu_to_cpu_ms": gpu_to_cpu_ms,
            "cpu_to_gpu_ms": cpu_to_gpu_ms,
            "parity_bytes": parity_shards * shard_size * 2,
        },
    }
    _append_metrics(record)
    _log(f"chunk={chunk_id} dst={record['dst_rank']} tokens={tokens} "
         f"layers={layers} encode={encode_ms:.3f}ms")


def _after_extend(runner, batch):
    import torch
    import torch.distributed as dist

    if getattr(getattr(batch, "forward_mode", None), "name", None) != "EXTEND":
        return
    if torch.cuda.is_current_stream_capturing():
        return

    state = getattr(runner, "_ghostserve_rdp_state", None)
    if state is None or state.get("group") is None:
        return
    group = state["group"]

    delta = None
    status = 0
    if state["active"]:
        try:
            delta = _local_delta(batch, state, torch)
            if delta is None:
                status = 1
        except Exception as exc:
            _disable(state, f"KV extraction failed: {exc}")
            status = 2
    else:
        status = 2

    words = delta[0].numel() if delta is not None else 0
    tokens = delta[2] if delta is not None else 0
    layers = delta[3] if delta is not None else 0
    dtype_code = (1 if delta[4] == torch.float16 else 2) if delta else 0
    local_info = torch.tensor([status, words, tokens, layers, dtype_code],
                              dtype=torch.int64, device=runner.device)
    all_info = torch.empty((group.world_size, 5), dtype=torch.int64,
                           device=runner.device)
    dist.all_gather_into_tensor(all_info, local_info, group=group.device_group)
    reports = all_info.cpu().tolist()
    if all(report[0] == 1 for report in reports):
        return
    if any(report[0] != 0 for report in reports) or any(
        report[1:] != reports[0][1:] for report in reports[1:]
    ):
        _disable(state, f"TP ranks have incompatible chunk metadata: {reports}")
        return

    state["chunk_id"] += 1
    chunk = torch.tensor([state["chunk_id"]], dtype=torch.int64,
                         device=runner.device)
    dist.broadcast(chunk, src=group.first_rank, group=group.device_group)
    chunk_id = int(chunk.item())
    state["chunk_id"] = chunk_id
    destination = (chunk_id - 1) % group.world_size
    gathered = _gather_to_rank(delta[0], delta[1], group, destination, torch, dist)
    if gathered is not None:
        _encode_and_record(state, gathered, words, chunk_id, destination,
                           tokens, layers, delta[4], torch)


def _patch_model_runner(module):
    runner_cls = getattr(module, "ModelRunner", None)
    if runner_cls is None or not hasattr(runner_cls, "forward_extend"):
        _status(False, "SGLang ModelRunner.forward_extend is unavailable")
        return
    if getattr(runner_cls, "_ghostserve_rdp_patched", False):
        return

    original_init = runner_cls.__init__
    original_extend = runner_cls.forward_extend

    @functools.wraps(original_init)
    def patched_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        try:
            _initialize_runner(self)
        except Exception as exc:
            _status(False, f"runner initialization hook failed: {exc}")

    @functools.wraps(original_extend)
    def patched_extend(self, forward_batch, *args, **kwargs):
        result = original_extend(self, forward_batch, *args, **kwargs)
        try:
            _after_extend(self, forward_batch)
        except Exception as exc:
            state = getattr(self, "_ghostserve_rdp_state", None)
            if state is not None:
                _disable(state, f"prefill hook failed: {exc}")
            else:
                _status(False, f"prefill hook failed: {exc}")
        return result

    runner_cls.__init__ = patched_init
    runner_cls.forward_extend = patched_extend
    runner_cls._ghostserve_rdp_patched = True
    _log("patched ModelRunner.forward_extend")


class _PatchingLoader:
    def __init__(self, loader):
        self.loader = loader

    def create_module(self, spec):
        create = getattr(self.loader, "create_module", None)
        return create(spec) if create else None

    def exec_module(self, module):
        self.loader.exec_module(module)
        try:
            _patch_model_runner(module)
        except Exception as exc:
            _status(False, f"ModelRunner patch failed: {exc}")


class _ModelRunnerFinder:
    def find_spec(self, fullname, path=None, target=None):
        if fullname != TARGET_MODULE:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is not None and spec.loader is not None:
            spec.loader = _PatchingLoader(spec.loader)
        return spec


def install():
    try:
        installed = importlib.metadata.version("sglang")
    except importlib.metadata.PackageNotFoundError:
        _status(False, "SGLang is not installed")
        return
    if installed != TARGET_VERSION:
        _status(False, f"SGLang {installed} is unsupported; expected {TARGET_VERSION}")
        return
    if TARGET_MODULE in sys.modules:
        _patch_model_runner(sys.modules[TARGET_MODULE])
    else:
        sys.meta_path.insert(0, _ModelRunnerFinder())
