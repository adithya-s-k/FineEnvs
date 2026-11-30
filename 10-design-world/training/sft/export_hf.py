"""Export a full fine-tuning checkpoint (fp32 safetensors from the trainer) as a self-contained bf16 Hugging Face
model folder: ~5 GB shards with a fresh index, config dtype bf16, and the processor/tokenizer files of the base model
(the trainer saves weights, config and tokenizer only). Streams one tensor at a time, so memory stays small.
    python export_hf.py <checkpoint dir> <out dir> [--base Qwen/Qwen3.6-35B-A3B] [--shard-gb 5]"""
import argparse, json, shutil, time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("out")
ap.add_argument("--base", default="Qwen/Qwen3.6-35B-A3B")
ap.add_argument("--shard-gb", type=float, default=5.0)
a = ap.parse_args()
src, out = Path(a.src), Path(a.out)
out.mkdir(parents=True, exist_ok=True)
t0 = time.time()

BYTES = {"F32": 2, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}  # (floats land as bf16)
plan, cur, cur_size = [], [], 0
for f in sorted(src.glob("model*.safetensors")):
    with safe_open(f, "pt") as s:
        for k in s.keys():
            sl = s.get_slice(k)
            n = 1
            for d in sl.get_shape():
                n *= d
            nbytes = n * BYTES.get(sl.get_dtype(), 4)
            if cur and cur_size + nbytes > a.shard_gb * 1e9:
                plan.append(cur)
                cur, cur_size = [], 0
            cur.append((k, f))
            cur_size += nbytes
if cur:
    plan.append(cur)

weight_map, total_size = {}, 0
for i, keys in enumerate(plan, 1):
    fname = f"model-{i:05d}-of-{len(plan):05d}.safetensors"
    tensors = {}
    for k, f in keys:
        with safe_open(f, "pt") as s:
            t = s.get_tensor(k)
        tensors[k] = t.to(torch.bfloat16) if t.is_floating_point() else t
        weight_map[k] = fname
        total_size += tensors[k].numel() * tensors[k].element_size()
    save_file(tensors, out / fname, metadata={"format": "pt"})
    print(f"{fname}: {len(tensors)} tensors ({time.time() - t0:.0f}s)", flush=True)
(out / "model.safetensors.index.json").write_text(
    json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map}, indent=1))

cfg = json.loads((src / "config.json").read_text())
for c in (cfg, cfg.get("text_config"), cfg.get("vision_config")):
    if isinstance(c, dict) and ("torch_dtype" in c or "dtype" in c):
        c["dtype"] = "bfloat16"
        c.pop("torch_dtype", None)
(out / "config.json").write_text(json.dumps(cfg, indent=2))

base = Path(snapshot_download(a.base, allow_patterns=["*.json", "*.jinja", "*.txt"]))
# (only the small files: the cached snapshot dir also links the base model's own weight shards and README)
for f in base.iterdir():
    if f.suffix not in (".json", ".jinja", ".txt") or f.name in ("config.json", "model.safetensors.index.json"):
        continue
    if not (out / f.name).exists():
        shutil.copyfile(f, out / f.name)
for name in ("chat_template.jinja", "generation_config.json", "processor_config.json", "tokenizer.json",
             "tokenizer_config.json"):
    if (src / name).exists():
        shutil.copyfile(src / name, out / name)
print(f"done: {len(plan)} shards, {total_size / 1e9:.1f} GB, {len(weight_map)} tensors in {time.time() - t0:.0f}s",
      flush=True)
