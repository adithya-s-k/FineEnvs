"""SFT of a Qwen VLM on DesignGym trajectories with TRL, in the evaluation's exact prompt layout: full fine-tuning
(FSDP2, the released DesignWorld-35B-SFT recipe; see sft_full.sh) or LoRA.

    # full fine-tuning, full context (262k tokens), one node of 8 GPUs (sft_full.sh has the released two-stage recipe)
    torchrun --nproc_per_node 8 train.py --model Qwen/Qwen3.6-35B-A3B --data <local copy of the SFT dataset> \\
        --data-source mount --mix all --fsdp --full-ft --tile-mlp 16384 --lr 1e-5 --grad-accum 1 \\
        --image-window 200,150 --max-tokens 262144 --windows-per-row 0 --max-steps 400 --save-steps 50

Data: the released SFT dataset's parquet files (`SFT_DATASET`, `data/<config>/*.parquet`; `--mix all` takes every
config), read from a local copy (--data, --data-source mount) or listed from the dataset repo and read over HTTP,
streamed per GPU rank and dataloader worker.
Configs are mixed by weight; each trajectory contributes --windows-per-row random windows per pass (`cua_format.windows`,
--image-window screenshots: 8,3 by default; a full-context run uses a window as large as the context allows, e.g. 200,150
with --max-tokens 262144, so most traces are one window and a longer one is cut exactly as inference cuts it). `sft_format.conversation` lays each window out exactly as
evaluation prompts the model and `collator.render_text` / `Collator.labels_for` put loss on trainable assistant
turns only (checked offline by check_format.py). Windows longer than --max-tokens are skipped and counted.

Training: TRL SFTTrainer. With --fsdp --full-ft, full fine-tuning (fp32 master weights sharded with FSDP2, bf16
compute, router and vision tower frozen); without, a PEFT LoRA (rank 32) on the language model's attention, linear
attention and shared-expert projections. bf16, gradient checkpointing, cosine LR. Checkpoints (model only) are pushed to the Hub
as `checkpoint-<step>/` at every save, so the run can be stopped at any time; a wall-clock guard saves and stops
before --hours.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import datasets
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor, TrainerCallback
from trl import SFTConfig, SFTTrainer

import sft_format
from collator import Collator

# The released DesignWorld SFT dataset on the Hub (cua-v1 rows, `data/<config>/*.parquet`); DESIGNWORLD_SFT_DATASET
# overrides it (e.g. your own mirror).
SFT_DATASET = os.environ.get("DESIGNWORLD_SFT_DATASET", "perpetual-research/designworld-sft")

LORA_TARGETS = (r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
                r"|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(shared_expert\.)?(gate_proj|up_proj|down_proj))")  # (dense MLP on Qwen3.8-27B)
# --expert-lora-r: the MoE's routed experts are stored fused, one 3D parameter per projection (experts x out x in);
# PEFT's target_parameters gives each expert its own rank-r factors (lora_A: r*experts x in, lora_B: out x r*experts)
EXPERT_PARAMS = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]
# (rank_pattern / alpha_pattern key: PEFT matches it against the targeted parameter's full name, e.g.
# model.language_model.layers.0.mlp.experts.gate_up_proj, possibly with .base_layer between module and parameter)
EXPERT_KEY = r".*\.mlp\.experts(\.base_layer)*\.(gate_up_proj|down_proj)"
ROUTER = r".*language_model\.layers\.\d+\.mlp\.gate\.weight"


_WINDOW = {"tokens": 0}  # (the current training window's length, set by Trainer.training_step)


def _editor_of(trace: str) -> str:
    """Editor skin of a trace id (train-00001__reference__penpot-None-None__s400 -> penpot)."""
    parts = trace.split("__")
    return re.sub(r"-(None|light|dark)(-.*)?$", "", parts[2]) if len(parts) > 2 else "unknown"


def _gpu_stats() -> dict:
    """This rank's GPU utilisation (%), power (W) and memory used (GB), from nvidia-smi (no pynvml in the venv)."""
    import subprocess

    try:
        idx = os.environ.get("LOCAL_RANK", "0")
        q = subprocess.run(["nvidia-smi", "-i", idx, "--query-gpu=utilization.gpu,power.draw,memory.used",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        u, pw, mem = (float(x) for x in q.strip().split(","))
        return {"gpu_util": u, "gpu_power_w": pw, "gpu_mem_gb": round(mem / 1024, 1)}
    except Exception:  # noqa: BLE001
        return {}


def _detail_metrics(records: list, timer) -> dict:
    """Aggregate the gathered per-rank step records since the last log into flat metrics (Trackio-friendly names)."""
    out = {}
    if timer is not None:
        out["perf/compute_frac"] = round(timer.compute / max(time.time() - timer.since, 1e-6), 3)
        timer.compute, timer.since = 0.0, time.time()
    if torch.cuda.is_available():
        out["mem/peak_gpu_gb_rank0"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
        torch.cuda.reset_peak_memory_stats()
    if not records:
        return out
    tok = sum(r["tokens"] for r in records)
    secs = max(r["secs"] for r in records)
    out.update({"perf/tokens": tok, "perf/step_secs_max": round(secs, 1),
                "perf/step_secs_mean": round(sum(r["secs"] for r in records) / len(records), 1),
                "perf/tokens_per_s": round(tok / max(secs, 1e-6)), "data/windows": len(records),
                "data/window_tokens_max": max(r["tokens"] for r in records),
                "data/window_tokens_mean": round(tok / len(records)),
                "data/images": sum(r["images"] for r in records), "data/trained_turns": sum(r["turns"] for r in records),
                "data/oom_windows": sum(1 for r in records if r["loss"] is None),
                "mem/peak_gpu_gb_max": max(r["peak_gb"] for r in records)})
    for key, name in (("gpu_util", "gpu/util_mean"), ("gpu_power_w", "gpu/power_w_mean"), ("gpu_mem_gb", "gpu/mem_gb_max"),
                      ("rss_gb", "mem/host_rss_gb_max"), ("host_avail_gb", "mem/host_avail_gb_min")):
        vals = [r[key] for r in records if r.get(key) is not None]
        if vals:
            out[name] = round(max(vals) if name.endswith("max") else min(vals) if name.endswith("min")
                              else sum(vals) / len(vals), 1)
    by = {}
    for r in records:
        if r["loss"] is not None:
            by.setdefault(r["editor"], []).append(r["loss"])
    for ed, v in by.items():
        out[f"train_loss_by_editor/{ed}"] = round(sum(v) / len(v), 4)
    return out


def _hsdp_config():
    """Hybrid sharding: FSDP within a node (LOCAL_WORLD_SIZE GPUs), data-parallel replicas across nodes."""
    from accelerate import ParallelismConfig

    world, local = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("LOCAL_WORLD_SIZE", 8))
    if world % local or world == local:
        raise SystemExit(f"--hsdp needs several nodes of {local} GPUs (WORLD_SIZE {world})")
    return ParallelismConfig(dp_replicate_size=world // local, dp_shard_size=local)


def offload_layer_inputs(model: torch.nn.Module, n: int, pin: bool, n_long: int = 0, long_tokens: int = 0) -> list[int]:
    """Keep only what the first `n` decoder layers save for backward (with gradient checkpointing: their inputs) in
    CPU memory (n < 0: every layer); for windows longer than `long_tokens`, the first `n_long` layers instead. Unlike
    --offload, which wraps the whole training step, nothing created during the backward (recomputed activations,
    tile graphs) is copied out and back, and the other layers stay on the GPU."""
    layers = [m for name, m in model.named_modules() if re.fullmatch(r".*language_model\.layers\.\d+", name)]
    count = lambda k: len(layers) if k < 0 else min(k, len(layers))
    n, n_long = count(n), count(n_long) if long_tokens else 0
    for i in range(max(n, n_long)):
        layer, cls = layers[i], type(layers[i])

        def call(self, *args, _cls=cls, _i=i, **kw):
            k = n_long if long_tokens and _WINDOW["tokens"] > long_tokens else n
            if not torch.is_grad_enabled() or _i >= k:
                return _cls.__call__(self, *args, **kw)
            with torch.autograd.graph.save_on_cpu(pin_memory=pin):
                return _cls.__call__(self, *args, **kw)

        # (__call__ is looked up on the type, so each wrapped layer gets its own subclass)
        layer.__class__ = type(f"CpuSaved{cls.__name__}", (cls,), {"__call__": call})
    return list(range(n)) + ([f"<{n_long} above {long_tokens} tokens"] if long_tokens else [])


def held_out(task_id: str) -> bool:
    return int(hashlib.sha256(f"sft:{task_id}".encode()).hexdigest()[:8], 16) / 16**8 < 0.01


def _hub_files(repo: str, root: Path, configs) -> dict[str, list[Path]]:
    """`data/<config>/*.parquet` of the dataset repo, as paths under `root` (only their last two parts are used)."""
    from huggingface_hub import HfApi

    files: dict[str, list[Path]] = {c: [] for c in configs}
    for name in HfApi().list_repo_files(repo, repo_type="dataset"):
        parts = name.split("/")
        if len(parts) == 3 and parts[0] == "data" and parts[1] in files and parts[2].endswith(".parquet"):
            files[parts[1]].append(root / parts[1] / parts[2])
    return {c: sorted(v) for c, v in files.items()}


def _all_configs(root: Path, a) -> list[str]:
    """Every config of the data (`--mix all`): the training view's configs with --ids, else the `data/<config>/`
    folders of a local copy, else of the dataset repo."""
    if a.ids:
        view = Path(a.data) / a.ids.rstrip("/") / "train.jsonl"
        if view.exists():
            return sorted({json.loads(x)["config"] for x in view.read_text().splitlines() if x.strip()})
    if root.is_dir():
        return sorted(p.name for p in root.iterdir() if p.is_dir() and any(p.glob("*.parquet")))
    from huggingface_hub import HfApi

    return sorted({n.split("/")[1] for n in HfApi().list_repo_files(SFT_DATASET, repo_type="dataset")
                   if n.startswith("data/") and n.endswith(".parquet") and n.count("/") == 2})


class _Ranged:
    """A read-only file of `size` bytes of which only fetched ranges are held: pyarrow reads one row group (one
    trace) through it, so a trace costs one ranged read of the shard instead of the whole file."""

    def __init__(self, size: int, fetch):
        self.size, self.fetch, self.pos, self.parts = size, fetch, 0, []

    def load(self, start: int, end: int):
        self.parts.append((start, self.fetch(start, end)))

    def read(self, n: int = -1) -> bytes:
        end = self.size if n is None or n < 0 else min(self.size, self.pos + n)
        for start, data in self.parts:
            if start <= self.pos and end <= start + len(data):
                out = data[self.pos - start:end - start]
                break
        else:  # (not prefetched: footer probes and the like)
            out = self.fetch(self.pos, end)
        self.pos = end
        return out

    def seek(self, pos: int, whence: int = 0) -> int:
        self.pos = pos if whence == 0 else (self.pos + pos if whence == 1 else self.size + pos)
        return self.pos

    def tell(self) -> int:
        return self.pos

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def close(self):
        pass

    @property
    def closed(self) -> bool:
        return False


class Rows:
    """Single traces of the DesignWorld-SFT bucket by (shard, row): the shard's footer once, then one ranged read per
    trace (each row group holds one trace), from the mount (`mount`, falling back to HTTP on errors) or over HTTP."""

    def __init__(self, source: str, mount: Path, bucket: str | None):
        self.source, self.mount, self.bucket, self.meta, self._fs = source, mount, bucket, {}, None
        self.sizes = self._list()

    def _list(self) -> dict[str, int]:
        if self.source == "mount":
            return {str(p.relative_to(self.mount)): p.stat().st_size for p in (self.mount / "data").glob("*/*.parquet")}
        from huggingface_hub import HfApi

        return {f.path: f.size for f in HfApi().list_bucket_tree(self.bucket, prefix="data", recursive=True)
                if getattr(f, "path", "").endswith(".parquet")}

    def _fetch(self, rel: str, start: int, end: int) -> bytes:
        if self.source == "mount":
            try:
                with open(self.mount / rel, "rb", buffering=0) as f:
                    f.seek(start)
                    return f.read(end - start)
            except OSError as e:
                if not self.bucket:
                    raise
                print(f"[data] mount {rel}: {e} (reading over HTTP)", flush=True)
        if self._fs is None:
            from huggingface_hub import HfFileSystem

            self._fs = HfFileSystem()
        for attempt in range(6):
            try:
                return self._fs.cat_file(f"buckets/{self.bucket}/{rel}", start=start, end=end)
            except Exception as e:  # noqa: BLE001 - transient network errors: back off and retry
                print(f"[data] {rel} [{start}:{end}]: {e!r} (attempt {attempt + 1})", flush=True)
                time.sleep(3 * (attempt + 1))
        raise OSError(f"could not read {rel}")

    def row(self, rel: str, i: int) -> dict:
        f = _Ranged(self.sizes[rel], lambda s, e: self._fetch(rel, s, e))
        if rel not in self.meta:
            tail = min(f.size, 1 << 20)  # the footer is well under 1 MB (row group metadata only)
            f.load(f.size - tail, f.size)
            self.meta[rel] = pq.ParquetFile(f).metadata
        md = self.meta[rel]
        rg = md.row_group(i)
        cols = [rg.column(k) for k in range(rg.num_columns)]
        start = min(c.dictionary_page_offset or c.data_page_offset for c in cols)
        end = max((c.dictionary_page_offset or c.data_page_offset) + c.total_compressed_size for c in cols)
        f.parts = []
        f.load(start, end)
        return pq.ParquetFile(f, metadata=md).read_row_group(i).to_pylist()[0]


def _entries(ids: str, rows: Rows, split: str) -> list[dict]:
    """The split's traces from the bucket's training view `<ids>/{train,eval}.jsonl` (trace_id, config, shard, row):
    a folder on the mount, else of the bucket. Traces whose shard is not (yet) in the bucket are left out, loudly."""
    name = f"{ids.rstrip('/')}/{'eval' if split == 'eval' else 'train'}.jsonl"
    path = rows.mount / name if not Path(name).is_absolute() else Path(name)
    if path.exists():
        text = path.read_text()
    else:
        from huggingface_hub import HfFileSystem

        text = HfFileSystem().cat_file(f"buckets/{rows.bucket}/{name}").decode()
    out = [json.loads(line) for line in text.splitlines() if line.strip()]
    have = [e for e in out if e["shard"] in rows.sizes]
    print(f"[data] {time.strftime('%H:%M:%S')} {split}: {len(have)}/{len(out)} traces of {name} readable ({len(rows.sizes)} shards)", flush=True)
    return have


class Windows(IterableDataset):
    """Processed training windows, streamed: each (rank, worker) reads its own share of the parquet files."""

    def __init__(self, root: Path, weights: dict[str, float], processor, *, windows_per_row: int, max_tokens: int,
                 split: str, seed: int, shard: bool = True, source: str = "hub", bucket: str | None = None,
                 ids: str | None = None, mount: Path | None = None, prefetch: int = 6,
                 image_window: tuple[int, int] = (8, 3), sequential: bool = False):
        self.mirror, self.source, self.prefetch = SFT_DATASET, source, prefetch
        self.rows, self.entries = None, {}
        if ids:  # the bucket's training view: traces by (shard, row), one ranged read each
            self.rows = Rows(source, mount or root, bucket)
            for i, e in enumerate(_entries(ids, self.rows, split)):
                self.entries.setdefault(e["config"], []).append({**e, "_i": i})
            self.files = {c: self.entries.get(c, []) for c in weights}
        elif root.is_dir():
            self.files = {c: sorted((root / c).glob("*.parquet")) for c in weights}
        else:  # no mount: the same listing from the dataset repo (files are then read over HTTP)
            self.files = _hub_files(self.mirror, root, weights)
        self.weights = {c: w for c, w in weights.items() if self.files[c]}
        self.processor, self.windows_per_row, self.max_tokens = processor, windows_per_row, max_tokens
        self.split, self.seed, self.shard = split, seed, shard
        self.image_window, self.sequential = image_window, sequential
        self.collator = Collator(processor)
        self.skipped, self.min_tokens = 0, 0
        self.read_s, self.read_n = 0.0, 0

    def _shard(self):
        if not self.shard:
            return 0, 1
        rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        return rank * nw + wid, world * nw

    def _read(self, path: Path) -> list[dict]:
        rows = pq.read_table(pa.BufferReader(self._bytes(path))).to_pylist()
        return [r for r in rows if held_out(r["task_id"]) == (self.split == "eval")]

    def _bytes(self, path: Path) -> bytes:
        """The whole file in one read. Default: over HTTP from the dataset repo (Xet), which under load beats the bucket
        mount: that answers EIO under many concurrent readers and pyarrow's small random reads crawl on it (~2 MB/s).
        `--data-source mount` reads the mount (sequentially), falling back to HTTP on errors."""
        if self.source == "mount":
            for attempt in range(2):
                try:
                    return path.read_bytes()
                except OSError as e:
                    print(f"[data] {path}: {e} (attempt {attempt + 1})", flush=True)
                    time.sleep(2)
        from huggingface_hub import hf_hub_download

        rel = f"data/{path.parent.name}/{path.name}"
        for attempt in range(5):
            try:
                local = Path(hf_hub_download(self.mirror, rel, repo_type="dataset", cache_dir=f"/tmp/hf-data-{os.getpid()}"))
                data = local.read_bytes()
                local.unlink(missing_ok=True)
                return data
            except Exception as e:  # noqa: BLE001 - transient network errors: back off and retry
                print(f"[data] {rel}: {e!r} (HTTP attempt {attempt + 1})", flush=True)
                time.sleep(5 * (attempt + 1))
        raise OSError(f"could not read {rel}")

    def _rows(self, config: str, rng: random.Random, shard: int, shards: int):
        """Rows of this shard's files, in random file order; the next file is read in a background thread while
        this one is used (the
        next two, in background threads)."""
        files = self.files[config][shard::shards] or self.files[config]
        with ThreadPoolExecutor(2) as pool:
            while True:
                order = rng.sample(files, len(files))
                ahead = [pool.submit(self._read, f) for f in order[:2]]
                for i in range(len(order)):
                    rows = ahead.pop(0).result()
                    if i + 2 < len(order):
                        ahead.append(pool.submit(self._read, order[i + 2]))
                    yield from rows
                if self.split == "eval":
                    for f in ahead:
                        f.cancel()
                    return

    def _traces(self, rng: random.Random, shard: int, shards: int):
        """Traces of this shard's share of the training view, configs mixed by weight, each config reshuffled per
        pass; `prefetch` reads run ahead in threads. Eval passes once over each config."""
        if self.sequential:  # (smoke tests: this shard's traces once, in the view's order)
            flat = [e for v in self.entries.values() for e in v]
            flat.sort(key=lambda e: e["_i"])
            for e in flat[shard::shards]:
                t = time.time()
                row = self.rows.row(e["shard"], e["row"])
                self.read_s, self.read_n = self.read_s + time.time() - t, self.read_n + 1
                yield row
            return
        mine = {c: v[shard::shards] or v for c, v in self.entries.items() if c in self.weights}
        order = {c: [] for c in mine}
        passes = dict.fromkeys(mine, 0)

        def pick():
            live = [c for c in mine if order[c] or not (self.split == "eval" and passes[c])]
            if not live:
                return None
            c = rng.choices(live, [self.weights[k] for k in live])[0]
            if not order[c]:
                order[c], passes[c] = rng.sample(mine[c], len(mine[c])), passes[c] + 1
            return order[c].pop()

        def read(e):
            t = time.time()
            r = self.rows.row(e["shard"], e["row"])
            return r, time.time() - t

        from collections import deque

        with ThreadPoolExecutor(self.prefetch) as pool:
            ahead = deque()
            while True:
                while len(ahead) < 2 * self.prefetch and (e := pick()) is not None:
                    ahead.append(pool.submit(read, e))
                if not ahead:
                    return
                row, dt = ahead.popleft().result()
                self.read_s, self.read_n = self.read_s + dt, self.read_n + 1
                if self.read_n in (1, 10) or self.read_n % 200 == 0:
                    print(f"[data] {time.strftime('%H:%M:%S')} rank/worker {shard}: {self.read_n} traces read, "
                          f"{self.read_s / self.read_n:.2f}s "
                          f"per read (in {self.prefetch} threads)", flush=True)
                yield row

    def _stream(self, rng: random.Random, shard: int, shards: int):
        streams = {c: self._rows(c, rng, shard, shards) for c in self.weights}
        while streams:
            c = rng.choices(list(streams), [self.weights[k] for k in streams])[0]
            try:
                yield next(streams[c])
            except StopIteration:
                del streams[c]

    def __iter__(self):
        shard, shards = self._shard()
        rng = random.Random(self.seed * 1000 + shard)
        for row in (self._traces if self.rows else self._stream)(rng, shard, shards):
            ws = sft_format.windows(row, max_images=self.image_window[0], keep_images=self.image_window[1])
            if self.windows_per_row and len(ws) > self.windows_per_row:
                ws = rng.sample(ws, self.windows_per_row)
            for k, w in enumerate(ws):
                conv = sft_format.conversation(w)
                if not any(conv["trainable"]):
                    continue
                item = self.collator([conv])
                n = item["input_ids"].shape[1]
                if n > self.max_tokens:
                    self.skipped += 1
                    print(f"[data] {time.strftime('%H:%M:%S')} skipped {row.get('id')} window {k + 1}/{len(ws)}: "
                          f"{n} tokens > --max-tokens {self.max_tokens}", flush=True)
                    continue
                if n < self.min_tokens:  # (memory smoke tests: only the largest windows)
                    continue
                item["_meta"] = {"trace": row.get("id"), "window": f"{k + 1}/{len(ws)}", "tokens": n,
                                 "images": int(item["image_grid_thw"].shape[0]) if item.get("image_grid_thw") is not None else 0,
                                 "trained_turns": sum(conv["trainable"])}
                yield {k: v[0] if k in ("input_ids", "attention_mask", "labels") else v for k, v in item.items()}


def _host_mem() -> dict:
    """This process's resident and peak host memory, and the pinned memory PyTorch's host allocator holds (GB)."""
    import resource

    out = {"rss_gb": None, "rss_peak_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1)}
    try:
        import psutil

        out["rss_gb"] = round(psutil.Process().memory_info().rss / 2**30, 1)
        out["host_avail_gb"] = round(psutil.virtual_memory().available / 2**30, 1)
    except ImportError:
        pass
    try:
        st = torch.cuda.host_memory_stats()
        out["pinned_gb"] = round(st.get("reserved_bytes.current", st.get("segment.current", 0)) / 2**30, 1)
    except Exception:
        pass
    return out


def _peak_breakdown(snapshot: dict, top: int = 25) -> list[dict]:
    """Live allocations at the step's peak (allocations made while recording), grouped by the innermost frame in
    model/library code (transformers, fla, trl, peft, torch checkpoint/autograd), largest first."""
    live, total, best, best_live = {}, 0, -1, {}
    for dev in snapshot.get("device_traces", []):
        for ev in dev:
            act, addr, size = ev.get("action"), ev.get("addr"), ev.get("size", 0)
            if act == "alloc":
                live[addr] = (size, ev.get("frames", []))
                total += size
                if total > best:
                    best, best_live = total, dict(live)
            elif act == "free_completed" and addr in live:
                total -= live.pop(addr)[0]
    keep = ("transformers/", "/fla/", "/trl/", "/peft/", "torch/utils/checkpoint", "torch/autograd", "train.py",
            "collator.py")
    groups: dict[str, list] = {}
    for size, frames in best_live.values():
        key = "?"
        for f in frames:
            name = f.get("filename", "")
            if any(k in name for k in keep):
                key = f"{name.split('site-packages/')[-1]}:{f.get('line')} {f.get('name')}"
                break
        g = groups.setdefault(key, [0, 0])
        g[0] += size
        g[1] += 1
    rows = sorted(groups.items(), key=lambda kv: -kv[1][0])[:top]
    return [{"gb": round(v[0] / 2**30, 2), "n": v[1], "at": k} for k, v in rows] + [{"peak_new_gb": round(best / 2**30, 2)}]


def _offload_factory(mode: str, model):
    """--offload: where the tensors saved for backward live. With gradient checkpointing these are mostly each
    layer's input (layers x hidden x 2 bytes per token). none: GPU. trl: TRL's offloader (pinned, cached by PyTorch's
    host allocator, which keeps every block it ever made). trl-nopin: the same in pageable memory. torch / torch-pin:
    torch.autograd.graph.save_on_cpu."""
    from trl.models import get_act_offloading_ctx_manager

    return {"none": contextlib.nullcontext,
            "trl": lambda: get_act_offloading_ctx_manager(model=model),
            "trl-nopin": lambda: get_act_offloading_ctx_manager(model=model, use_pin_memory=False),
            "torch": lambda: torch.autograd.graph.save_on_cpu(pin_memory=False),
            "torch-pin": lambda: torch.autograd.graph.save_on_cpu(pin_memory=True)}[mode]


def pad_collate(items: list[dict]) -> dict:
    """Batches of already-processed windows (right-padded; pads are masked and unlabelled)."""
    n = max(it["input_ids"].shape[0] for it in items)
    out = {"input_ids": torch.zeros(len(items), n, dtype=torch.long),
           "attention_mask": torch.zeros(len(items), n, dtype=torch.long),
           "labels": torch.full((len(items), n), -100, dtype=torch.long)}
    for i, it in enumerate(items):
        m = it["input_ids"].shape[0]
        out["input_ids"][i, :m], out["attention_mask"][i, :m], out["labels"][i, :m] = it["input_ids"], it["attention_mask"], it["labels"]
    for k in ("pixel_values", "image_grid_thw"):
        parts = [it[k] for it in items if it.get(k) is not None]
        if parts:
            out[k] = torch.cat(parts)
    out["_meta"] = [it.get("_meta") for it in items]
    if "mm_token_type_ids" in items[0]:
        out["mm_token_type_ids"] = torch.nn.utils.rnn.pad_sequence([it["mm_token_type_ids"][0] for it in items], batch_first=True)
    return out


class Trainer(SFTTrainer):
    """Each rank streams its own share of the data (`Windows` shards by RANK), so the train loader is not wrapped by
    accelerate, which would otherwise read the whole stream on every rank and keep one batch in WORLD_SIZE."""

    make_offload = staticmethod(contextlib.nullcontext)  # set in main from --offload; rebuilt after an OOM
    fwd_mem = None
    mem_snapshot_step = -1

    def compute_loss(self, model, inputs, *args, **kwargs):
        out = super().compute_loss(model, inputs, *args, **kwargs)
        if torch.cuda.is_available():  # what the forward leaves on the GPU for backward (weights + saved tensors)
            self.fwd_mem = round(torch.cuda.memory_allocated() / 2**30, 1)
        return out

    def training_step(self, model, inputs, *args, **kwargs):
        meta = inputs.pop("_meta", None)
        _WINDOW["tokens"] = inputs["input_ids"].shape[-1]
        t, self.fwd_mem, oom = time.time(), None, False
        snap = self.state.global_step == self.mem_snapshot_step and torch.cuda.is_available()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        if snap:
            torch.cuda.memory._record_memory_history(max_entries=2_000_000)
        try:
            out = super().training_step(model, inputs, *args, **kwargs)
        except (torch.OutOfMemoryError, RuntimeError) as e:  # (Triton kernels raise RuntimeError on OOM)
            if not self.skip_oom or "out of memory" not in str(e):
                raise
            oom = True  # (handled below, outside the except block, so the failed step's tensors can be freed)
        if snap:
            for row in _peak_breakdown(torch.cuda.memory._snapshot()):
                print("[memsnap] " + json.dumps(row), flush=True)
            torch.cuda.memory._record_memory_history(enabled=None)
        if oom:
            # (smoke tests: record the sample that does not fit and go on; its partial gradients are dropped). The
            # offloader keeps the failed forward's tensors in its tracker, so it is rebuilt, or every later step fails.
            model.zero_grad(set_to_none=True)
            self.maybe_activation_offload_context = self.make_offload()
            gc.collect()
            torch.cuda.empty_cache()
            print("[step] " + json.dumps({"step": self.state.global_step, "meta": meta, "oom": True,
                                          "secs": round(time.time() - t, 1), "gpu_fwd_gb": self.fwd_mem,
                                          **_host_mem()}), flush=True)
            self._gather_step(meta, None, time.time() - t)  # (every rank joins the gather, or the others hang)
            return torch.zeros((), device=self.args.device)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.time() - t
        self.timer.compute += dt
        self._gather_step(meta, float(out), dt)
        if self.step_log:
            peak = round(torch.cuda.max_memory_allocated() / 2**30, 1) if torch.cuda.is_available() else None
            print("[step] " + json.dumps({"step": self.state.global_step, "meta": meta, "loss": round(float(out), 4),
                                          "secs": round(dt, 1), "peak_mem_gb": peak, "gpu_fwd_gb": self.fwd_mem,
                                          **_host_mem()}), flush=True)
        return out

    detail = False  # --log-detail: gather every rank's window, loss and device stats each step (see log)
    step_records: list = []

    def _gather_step(self, meta, loss, secs):
        """Every rank's window (editor, tokens, images, trained turns), loss, step time, GPU and host memory and
        its GPU's utilisation/power, gathered on all ranks (one small all_gather_object per step)."""
        if not self.detail:
            return
        m = (meta or [{}])[0] or {}
        rec = {"editor": _editor_of(m.get("trace", "")), "tokens": m.get("tokens", 0), "images": m.get("images", 0),
               "turns": m.get("trained_turns", 0), "loss": loss, "secs": secs,
               "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1) if torch.cuda.is_available() else 0,
               **_gpu_stats(), **{k: v for k, v in _host_mem().items() if k in ("rss_gb", "host_avail_gb")}}
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            out = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(out, rec)
        else:
            out = [rec]
        self.step_records.extend(out)

    def log(self, logs, *args, **kwargs):
        """Adds to every training log (and so to Trackio): node throughput, window sizes, step time, the loss per
        editor over the ranks' windows, GPU memory/utilisation/power, host memory, the share of time in compute."""
        if "loss" in logs:
            logs.update(_detail_metrics(self.step_records, getattr(self, "timer", None)))
            self.step_records = []
        return super().log(logs, *args, **kwargs)

    def prediction_step(self, model, inputs, *args, **kwargs):
        inputs.pop("_meta", None)
        return super().prediction_step(model, inputs, *args, **kwargs)

    def get_train_dataloader(self) -> DataLoader:
        # (not pinned: PyTorch's host allocator caches pinned batches and never frees them, +4-8 GB per new size)
        a = self.args
        return DataLoader(self.train_dataset, batch_size=a.per_device_train_batch_size, collate_fn=self.data_collator,
                          num_workers=a.dataloader_num_workers, pin_memory=False,
                          persistent_workers=a.dataloader_persistent_workers and a.dataloader_num_workers > 0,
                          prefetch_factor=a.dataloader_prefetch_factor if a.dataloader_num_workers else None)


class GpuMemory(TrainerCallback):
    """Peak GPU memory and the share of wall time spent in forward/backward since the last log (the rest is mostly
    waiting for data), in the logs: they size the window cap and the dataloader workers."""

    def __init__(self):
        self.compute, self.since = 0.0, time.time()

    def on_log(self, args, state, control, logs=None, **kw):
        if logs is None or "loss" not in logs:
            return
        if torch.cuda.is_available():
            logs["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
            torch.cuda.reset_peak_memory_stats()
        logs["compute_frac"] = round(self.compute / max(time.time() - self.since, 1e-6), 3)
        self.compute, self.since = 0.0, time.time()


class WallClock(TrainerCallback):
    """Checkpoint (pushed to the Hub) and evaluate every `save_minutes` of wall time, and save and stop before the
    job's time cap, so a checkpoint is never more than one interval old and the last one is never lost."""

    def __init__(self, hours: float, save_minutes: float, evaluate: bool = True):
        self.deadline, self.evaluate, self.stop_step = time.time() + hours * 3600, evaluate, 0
        self.every, self.last = save_minutes * 60, time.time()

    def on_step_end(self, args, state, control, **kw):
        now = time.time()
        if self.every and now - self.last > self.every:
            control.should_save, control.should_evaluate = True, self.evaluate
            self.last = now
        if now > self.deadline or (self.stop_step and state.global_step >= self.stop_step):
            control.should_save = True
            control.should_training_stop = True
        return control


class _TorchLogProbs:
    """Plain-torch stand-in for TRL's Triton chunked log-prob kernel (Triton is Linux-only): laptop tests only."""

    @staticmethod
    def apply(hidden, weight, bias, labels, temperature, _chunk, _softcap, scale, outputs):
        logits = torch.nn.functional.linear(hidden, weight, bias) * scale / temperature
        lp = logits.float().log_softmax(-1)
        return (lp.gather(-1, labels[:, None]).squeeze(-1), -(lp.exp() * lp).sum(-1) if "entropy" in outputs else None,
                None, None, (logits.argmax(-1) == labels).float() if "is_top1" in outputs else None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.6-35B-A3B")
    ap.add_argument("--data", default="/data", help="the bucket mount (file listing; data too with --data-source mount)")
    ap.add_argument("--data-source", choices=("hub", "mount", "bucket"), default="hub")
    ap.add_argument("--bucket", default=None, help="an HF bucket mirror of the SFT data (--data-source bucket reads it over "
                                                   "HTTP; with mount, the fallback on mount errors)")
    ap.add_argument("--ids", default=None, help="the bucket's training view folder (sft: train.jsonl / eval.jsonl of "
                                                "trace_id, config, shard, row), on the mount or in the bucket: traces "
                                                "are then read one by one (one ranged read each) instead of whole files")
    ap.add_argument("--prefetch", type=int, default=6, help="with --ids: trace reads in flight per dataloader worker")
    ap.add_argument("--mix", default="all", help="config=weight,... of the dataset's configs; all: every config, weight 1")
    ap.add_argument("--windows-per-row", type=int, default=1, help="windows sampled per trajectory per pass (0: all)")
    ap.add_argument("--image-window", default="8,3", help="MAX,KEEP screenshots (cua_format.Window): above MAX the oldest "
                                                          "go until KEEP remain; evaluation must use the same window")
    ap.add_argument("--sequential", action="store_true", help="read the view's traces once, in order (smoke tests)")
    ap.add_argument("--tile-norm", type=int, default=0, help="run each linear-attention gated RMSNorm in tiles of this "
                                                              "many rows (token x head) in training (0: off)")
    ap.add_argument("--delta-segment", type=int, default=0, help="run the linear-attention delta rule in segments of this "
                                                                  "many tokens, carrying its state (0: whole sequence)")
    ap.add_argument("--min-tokens", type=int, default=0, help="train only on windows of at least this many tokens "
                                                               "(memory smoke tests)")
    ap.add_argument("--skip-oom", action="store_true", help="log a sample that runs out of GPU memory and go on")
    ap.add_argument("--step-log", action="store_true", help="one [step] line per sample: tokens, images, secs, peak memory")
    ap.add_argument("--activation-offloading", action="store_true", help="same as --offload trl")
    ap.add_argument("--offload", choices=("none", "trl", "trl-nopin", "torch", "torch-pin"), default=None,
                    help="where tensors saved for backward live (see _offload_factory); default none")
    ap.add_argument("--tile-mlp", type=int, default=0, help="run each layer's MLP in sequence tiles of this many tokens "
                                                            "(tiled_mlp.py; long contexts), 0: off")
    ap.add_argument("--lora-bf16", action="store_true", help="keep the LoRA weights in bf16 (PEFT upcasts them to fp32, "
                                                              "and then casts every adapted layer's input to fp32 too)")
    ap.add_argument("--mem-snapshot", type=int, default=-1, help="print what is live at this step's GPU memory peak")
    ap.add_argument("--max-tokens", type=int, default=40000)
    ap.add_argument("--offload-layers", type=int, default=0, help="keep the first N decoder layers' saved inputs in CPU "
                                                                   "memory (-1: all; offload_layer_inputs); 0: off")
    ap.add_argument("--offload-layers-long", type=int, default=0, help="with --long-tokens: offload this many layers "
                                                                        "instead for windows longer than that")
    ap.add_argument("--long-tokens", type=int, default=0, help="window length above which --offload-layers-long applies")
    ap.add_argument("--offload-pin", action="store_true", help="with --offload-layers: pinned host memory (faster copies)")
    ap.add_argument("--fsdp", action="store_true", help="FSDP2 full shard (weights, grads, optimizer split over the GPUs) "
                                                        "instead of DDP")
    ap.add_argument("--hsdp", action="store_true", help="with --fsdp on several nodes: shard within each node (8 GPUs) "
                                                        "and replicate across nodes, so only the gradient all-reduce "
                                                        "crosses the network (accelerate ParallelismConfig)")
    ap.add_argument("--full-ft", action="store_true", help="full fine-tuning (no LoRA): fp32 master weights (FSDP2), bf16 compute; "
                                                           "router and vision tower frozen; needs --fsdp")
    ap.add_argument("--expert-lora-r", type=int, default=0, help="also put LoRA on the MoE's routed experts, rank N per "
                                                                 "expert (EXPERT_PARAMS); 0: off")
    ap.add_argument("--init-adapter", default=None, help="continue training this PEFT adapter (a checkpoint folder) "
                                                         "instead of a new LoRA")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=50)
    ap.add_argument("--stop-step", type=int, default=0, help="save and stop at this step, keeping the LR schedule of "
                                                              "--max-steps (a short run that matches a longer one's start)")
    ap.add_argument("--save-steps", type=int, default=0, help="checkpoint every N steps (0: only by --save-minutes)")
    ap.add_argument("--save-minutes", type=float, default=45)
    ap.add_argument("--eval-windows", type=int, default=8, help="validation windows per config of --eval-mix")
    ap.add_argument("--eval-mix", default=None, help="configs to validate on (same syntax as --mix; default: --mix)")
    ap.add_argument("--hours", type=float, default=7.6)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--output", default="/work/out")
    ap.add_argument("--hub-model-id", default=None)
    ap.add_argument("--report-to", default="none", help="e.g. trackio")
    ap.add_argument("--project", default="designworld-sft", help="Trackio project")
    ap.add_argument("--run-name", default=None, help="run name in the tracker (default: the output folder's name)")
    ap.add_argument("--trackio-space-id", default=None, help="sync the Trackio dashboard to this (private) HF Space")
    ap.add_argument("--log-detail", action="store_true", help="gather per-rank window/loss/device stats every step "
                                                              "into the logs (per-editor loss, throughput, GPU power)")
    ap.add_argument("--tiny", action="store_true", help="random miniature model (local pipeline test)")
    a = ap.parse_args()

    from peft import LoraConfig

    root = Path(a.data)
    root = root / "data" if (root / "data").exists() else root
    weights = ({c: 1.0 for c in _all_configs(root, a)} if a.mix == "all" else
               {k: float(v) for k, v in (p.split("=") for p in a.mix.split(","))})
    print(f"[data] mix: {', '.join(f'{k}={v:g}' for k, v in weights.items())}", flush=True)
    processor = AutoProcessor.from_pretrained(a.model)
    image_window = tuple(int(x) for x in a.image_window.split(","))
    train = Windows(root, weights, processor, windows_per_row=a.windows_per_row, max_tokens=a.max_tokens, split="train", seed=0, source=a.data_source, bucket=a.bucket, ids=a.ids, mount=Path(a.data), prefetch=a.prefetch,
                    image_window=image_window, sequential=a.sequential)
    train.min_tokens = a.min_tokens
    # validation: the same windows for every run (--eval-mix, default --mix), --eval-windows per config, each config
    # its own eval set (eval_<config>_loss), so runs trained on different mixes are compared on identical windows
    eval_weights = ({k: float(v) for k, v in (p.split("=") for p in a.eval_mix.split(","))} if a.eval_mix else weights)
    eval_items: dict[str, list] = {}
    for c in eval_weights if a.eval_windows else ():
        ev = Windows(root, {c: 1.0}, processor, windows_per_row=4, max_tokens=a.max_tokens, split="eval", seed=1,
                     shard=False, source=a.data_source, bucket=a.bucket, ids=a.ids, mount=Path(a.data), prefetch=a.prefetch,
                     image_window=image_window)
        items = []
        for item in ev:
            items.append(item)
            if len(items) >= a.eval_windows:
                break
        if items:
            eval_items[c] = items
    print(f"[data] {time.strftime('%H:%M:%S')} eval windows per config: "
          f"{ {c: len(v) for c, v in eval_items.items()} }", flush=True)

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
    if a.tiny:  # a randomly initialised miniature of the architecture, for pipeline tests on a laptop
        config = AutoConfig.from_pretrained(a.model)
        t, v = config.text_config, config.vision_config
        t.update(dict(num_hidden_layers=4, layer_types=t.layer_types[:4], hidden_size=128, num_experts=8,
                      num_experts_per_tok=2, moe_intermediate_size=64, shared_expert_intermediate_size=64,
                      num_attention_heads=2, num_key_value_heads=1, head_dim=64, linear_num_key_heads=2,
                      linear_num_value_heads=2, linear_key_head_dim=32, linear_value_head_dim=32, mtp_num_hidden_layers=0))
        v.update(dict(depth=2, hidden_size=64, intermediate_size=128, num_heads=2, out_hidden_size=128))
        model = AutoModelForImageTextToText.from_config(config, dtype=torch.float32)
        import trl.trainer.utils as trl_utils
        if trl_utils._ChunkedLogProbFunction is None:
            trl_utils._ChunkedLogProbFunction = _TorchLogProbs
    else:
        # (full fine-tuning loads on the CPU, in bf16: FSDP2 (accelerate) upcasts the trainable weights to fp32 master
        # copies, computes in bf16, and moves each rank's shard to its GPU as it shards; whole fp32 copies per GPU
        # would not fit)
        model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                            device_map={"": "cpu" if a.full_ft else device})
    if a.tile_mlp:
        from tiled_mlp import tile_mlps

        print(f"[model] MLPs tiled every {a.tile_mlp} tokens: {tile_mlps(model, a.tile_mlp)}", flush=True)
    if a.delta_segment:
        from tiled_mlp import segment_delta_rule

        print(f"[model] delta rule in {a.delta_segment}-token segments: {segment_delta_rule(a.delta_segment)}", flush=True)
    if a.tile_norm:
        from tiled_mlp import tile_gated_norms

        print(f"[model] gated norms tiled every {a.tile_norm} rows: {tile_gated_norms(model, a.tile_norm)}", flush=True)
    if a.offload_layers:
        if a.offload:
            raise SystemExit("--offload-layers replaces --offload; pass one of them")
        print(f"[model] saved inputs of layers {offload_layer_inputs(model, a.offload_layers, a.offload_pin, a.offload_layers_long, a.long_tokens)} kept on the "
              f"CPU ({'pinned' if a.offload_pin else 'pageable'})", flush=True)
    if a.hsdp and not a.fsdp:
        raise SystemExit("--hsdp needs --fsdp")
    if a.full_ft:
        if not a.fsdp:
            raise SystemExit("--full-ft needs --fsdp")
        frozen = 0
        for name, p in model.named_parameters():
            if re.fullmatch(ROUTER, name) or ".visual." in f".{name}":
                p.requires_grad_(False)
                frozen += p.numel()
        print(f"[model] full fine-tuning; frozen (router, vision tower): {frozen / 1e6:.1f}M parameters", flush=True)
    cfg = SFTConfig(
        output_dir=a.output, max_steps=a.max_steps, per_device_train_batch_size=1, gradient_accumulation_steps=a.grad_accum,
        learning_rate=a.lr, lr_scheduler_type="cosine", warmup_steps=max(1, int(0.03 * a.max_steps)), bf16=not a.tiny, use_cpu=not torch.cuda.is_available(),
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1, logging_first_step=True, include_num_input_tokens_seen="all",
        save_strategy="steps", save_steps=a.save_steps or 10**9, save_only_model=True,
        eval_strategy="steps" if eval_items else "no", eval_steps=a.save_steps or 10**9, per_device_eval_batch_size=1,
        push_to_hub=bool(a.hub_model_id), hub_model_id=a.hub_model_id, hub_strategy="all_checkpoints",
        hub_private_repo=a.report_to == "trackio",  # (a Trackio Space, if any, is private; checkpoints are not pushed)
        max_length=None, dataset_kwargs={"skip_prepare_dataset": True},
        remove_unused_columns=False, dataloader_num_workers=a.workers, dataloader_persistent_workers=a.workers > 0,
        dataloader_prefetch_factor=4 if a.workers else None,
        ddp_find_unused_parameters=False, prediction_loss_only=True, router_aux_loss_coef=0.0, report_to=a.report_to, seed=0,
        run_name=a.run_name or Path(a.output).name,
        **(dict(project=a.project, trackio_space_id=a.trackio_space_id) if a.report_to == "trackio" else {}),
        activation_offloading=False,  # (--offload sets the trainer's offload context below)
        **(dict(fsdp="full_shard auto_wrap", fsdp_config={
            "version": 2, "reshard_after_forward": True, "activation_checkpointing": False, "state_dict_type": "FULL_STATE_DICT",
            "transformer_layer_cls_to_wrap": sorted({type(m).__name__ for n, m in model.named_modules()
                                                     if re.fullmatch(r".*(language_model\.layers|visual\.blocks)\.\d+", n)}),
            "cpu_ram_efficient_loading": False}) if a.fsdp else {}),
        **(dict(parallelism_config=_hsdp_config()) if a.hsdp else {}),
    )
    if a.full_ft:
        peft_config = None
    elif a.init_adapter:  # (continue an earlier run's adapter: same targets and rank, new optimizer and schedule)
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True)
        peft_config = None
    else:
        extra = dict(target_parameters=EXPERT_PARAMS, rank_pattern={EXPERT_KEY: a.expert_lora_r},
                     alpha_pattern={EXPERT_KEY: 2 * a.expert_lora_r}) if a.expert_lora_r else {}
        peft_config = LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.0, target_modules=LORA_TARGETS,
                                 task_type="CAUSAL_LM", **extra)
    placeholder = datasets.Dataset.from_dict({"input_ids": [[0]]})
    trainer = Trainer(
        model=model, args=cfg, train_dataset=placeholder, eval_dataset=placeholder if eval_items else None,
        processing_class=processor,
        data_collator=pad_collate, callbacks=[clock := WallClock(a.hours, a.save_minutes, bool(eval_items)), timer := GpuMemory()],
        peft_config=peft_config,
    )
    trainer.timer, trainer.skip_oom, trainer.step_log = timer, a.skip_oom, a.step_log
    trainer.detail = a.log_detail
    clock.stop_step = a.stop_step
    trainer.mem_snapshot_step = a.mem_snapshot
    if a.lora_bf16:  # (before train() builds the optimizer)
        for name, param in trainer.model.named_parameters():
            if param.requires_grad and "lora_" in name:
                param.data = param.data.to(torch.bfloat16)
    trainer.make_offload = _offload_factory(a.offload or ("trl" if a.activation_offloading else "none"), trainer.model)
    trainer.maybe_activation_offload_context = trainer.make_offload()
    # SFTTrainer only accepts `datasets` objects; the windows are already processed, so the streams go in afterwards
    trainer.train_dataset, trainer.eval_dataset = train, (eval_items or None)  # a dict: one eval set per config
    if trainer.is_world_process_zero():
        trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
        print(json.dumps({"time": time.strftime("%H:%M:%S"), "trainable_params": trainable, "eval_windows": sum(map(len, eval_items.values())),
                          "args": vars(a)}), flush=True)
    trainer.train()
    trainer.save_model(f"{a.output}/final")
    if a.hub_model_id:
        trainer.push_to_hub(commit_message="final")
    print(json.dumps({"skipped_long_windows": train.skipped}), flush=True)


if __name__ == "__main__":
    main()
