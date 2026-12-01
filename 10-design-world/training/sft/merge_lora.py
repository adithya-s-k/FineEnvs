# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "numpy", "safetensors>=0.5", "huggingface_hub[hf_xet]>=1.0"]
# ///
"""HF Job: merge a TRL/PEFT LoRA checkpoint into the base weights, shard by shard, and publish the merged repo.

The base checkpoint's files are copied as they are (config, processor, chat template, MTP layers); only the
LoRA-targeted weights change, in fp32, saved back in the base dtype:
- `nn.Linear` targets: W += (B @ A) * alpha / r;
- routed experts targeted through PEFT `target_parameters` (train.py --expert-lora-r): each fused expert stack
  (experts x out x in, e.g. `mlp.experts.gate_up_proj`) gets every expert's own rank-r update, with PEFT's layout
  (lora_A: r*experts x in, lora_B: out x r*experts). PEFT nests one wrapper per targeted parameter of a module
  (`experts.lora_*`, `experts.base_layer.lora_*`); each is matched to its parameter by shape.
Per-module rank and alpha (`rank_pattern`, `alpha_pattern`) are honoured.
vLLM then serves the result like the base model (it cannot load a LoRA on this MoE).

    uv run merge_lora.py --base Qwen/Qwen3.6-35B-A3B --adapter <namespace>/designgym-sft-...-smoke \
        --subfolder checkpoint-24 --repo <namespace>/designgym-sft-...-smoke-ck24-merged
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import torch
from huggingface_hub import HfApi, snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3.6-35B-A3B")
    ap.add_argument("--adapter", required=True, help="model repo with the PEFT adapter, or a local run folder")
    ap.add_argument("--subfolder", default="", help="e.g. checkpoint-120 (empty: repo root)")
    ap.add_argument("--repo", default="", help="output model repo (public); empty: only write --out")
    ap.add_argument("--fp32", action="store_true", help="save the merged weights in fp32 instead of the base dtype "
                                                         "(merge checks: a few steps' updates vanish in bf16 rounding)")
    ap.add_argument("--out", default="/tmp/merged", help="local folder for the merged weights (e.g. an eval job's disk)")
    a = ap.parse_args()

    pattern = f"{a.subfolder}/adapter_*" if a.subfolder else "adapter_*"
    local = Path(a.adapter)
    ad = (local if local.is_dir() else Path(snapshot_download(a.adapter, allow_patterns=[pattern]))) / a.subfolder
    lora, experts = load_adapter(ad)
    print(f"{len(lora)} LoRA-adapted linear weights, {sum(map(len, experts.values()))} expert-stack updates", flush=True)

    base = Path(a.base) if Path(a.base).is_dir() else Path(snapshot_download(a.base))  # (a local base folder is used as it is)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    done = set()
    for src in sorted(base.iterdir()):
        if src.suffix != ".safetensors":
            if src.is_file():
                shutil.copy(src, out / src.name)
            continue
        with safe_open(src, "pt") as f:
            meta = f.metadata()
            tensors = {}
            for k in f.keys():
                t = f.get_tensor(k)
                if k in lora:
                    w = lora[k]
                    t = (t.float() + (w["B"] @ w["A"]) * w["scale"]).to(torch.float32 if a.fp32 else t.dtype)
                    done.add(k)
                elif t.dim() == 3 and k.rpartition(".")[0] in experts:
                    t = (t.float() + expert_delta(experts[k.rpartition(".")[0]], t.shape, k)).to(torch.float32 if a.fp32 else t.dtype)
                    done.add(k)
                elif a.fp32 and t.is_floating_point():
                    t = t.float()
                tensors[k] = t
        save_file(tensors, out / src.name, metadata=meta)
        print(f"{src.name}: {sum(1 for k in tensors if k in done)} merged", flush=True)
    missing = set(lora) - done
    n_exp = sum(1 for k in done if k not in lora)
    if n_exp != sum(map(len, experts.values())):
        raise SystemExit(f"merged {n_exp} expert stacks, the adapter has {sum(map(len, experts.values()))}")
    if missing:
        raise SystemExit(f"{len(missing)} adapter weights have no base tensor, e.g. {sorted(missing)[:3]}")
    if not a.repo:  # an eval job serves the local folder; nothing is published
        print(f"merged into {out} ({len(done)} weights)", flush=True)
        return
    (out / "README.md").write_text(
        f"---\nbase_model: {a.base}\ntags: [designgym, openenv, trl, sft, lora]\n---\n\n# {a.repo.split('/')[-1]}\n\n"
        f"`{a.base}` with the LoRA `{a.adapter}`{'/' + a.subfolder if a.subfolder else ''} merged in (TRL SFT on "
        f"DesignGym trajectories, `perpetual-research/designworld-sft`). Serve like the base model; thinking off, tool parser "
        f"`qwen3_coder`.\n")
    api = HfApi()
    api.create_repo(a.repo, private=False, exist_ok=True)
    api.upload_folder(folder_path=str(out), repo_id=a.repo, commit_message=f"merge {a.adapter} {a.subfolder}")
    print(f"published https://huggingface.co/{a.repo} ({len(done)} weights merged)", flush=True)


def _scale(cfg: dict, module: str) -> float:
    """alpha / r for one target (a module, or for target_parameters the parameter's full name), with PEFT's
    rank_pattern / alpha_pattern (regex keys, matched as PEFT does)."""
    def pick(patterns: dict, default):
        for key, val in (patterns or {}).items():
            if re.match(rf"(.*\.)?({key})$", module):  # (PEFT's get_pattern_key)
                return val
        return default
    return pick(cfg.get("alpha_pattern"), cfg["lora_alpha"]) / pick(cfg.get("rank_pattern"), cfg["r"])


def load_adapter(ad: Path) -> tuple[dict, dict]:
    """The adapter's updates: {base weight key: {A, B, scale}} for nn.Linear targets, and {expert module: [{A, B,
    scale}, ...]} for target_parameters wrappers (one per targeted parameter, matched to it by shape at merge time)."""
    cfg = json.loads((ad / "adapter_config.json").read_text())
    wrapped = {p.rpartition(".")[0] for p in cfg.get("target_parameters") or []}  # e.g. mlp.experts
    raw: dict[str, dict] = {}
    with safe_open(ad / "adapter_model.safetensors", "pt") as f:
        for k in f.keys():
            module, _, ab = k.removeprefix("base_model.model.").rpartition(".lora_")
            raw.setdefault(module, {})[ab.split(".")[0]] = f.get_tensor(k).float()
    lora, experts = {}, {}
    for module, w in raw.items():
        owner = re.sub(r"(\.base_layer)+$", "", module)
        if any(owner == m or owner.endswith("." + m) for m in wrapped):
            experts.setdefault(owner, []).append({**w, "cfg": cfg})  # (scale per targeted parameter, below)
        else:
            lora[module + ".weight"] = {**w, "scale": _scale(cfg, module)}
    return lora, experts


def expert_delta(updates: list[dict], shape: torch.Size, key: str) -> torch.Tensor:
    """The update of one fused expert stack (experts x out x in) from the wrapper whose factors fit its shape:
    lora_A (r*experts x in) as experts x r x in, lora_B (out x r*experts) as out x r x experts (PEFT's layout)."""
    n_exp, out_f, in_f = shape
    fits = [u for u in updates if u["A"].shape[1] == in_f and u["B"].shape[0] == out_f]
    if len(fits) != 1:
        raise SystemExit(f"{key}: {len(fits)} adapter factor pairs fit its shape {tuple(shape)}")
    u = fits[0]
    a = u["A"].reshape(n_exp, -1, in_f)
    b = u["B"].reshape(out_f, -1, n_exp)
    return torch.einsum("ore,eri->eoi", b, a) * _scale(u["cfg"], key)


if __name__ == "__main__":
    main()
