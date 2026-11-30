"""DesignGym GRPO with TRL (sync GRPOTrainer, colocated vLLM), full-context episodes. One node of 8 GPUs:

    cd training && torchrun --nproc_per_node 8 -m rl.trl.train_designgym --model <hf dir> --data tasks.jsonl \
        --env-url http://127.0.0.1:8140 --output runs/x --eval c15=eval.jsonl

Each update: 8 designs (one per GPU) x --episodes rollouts; see rl/trl/trainer.py for what one update does.
Task files: one task per line, either the task dict itself or {"prompt": ..., "metadata": task}
(as in tasks/).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # training/ (rl.common, sft.tiled_mlp)

# DW_TRITON_CACHE=<local dir>: Triton and Inductor caches per rank (<dir>/r<LOCAL_RANK>). On a GPU arch with an empty cache
# the ranks of a node compile the same kernels at once; sharing one cache dir raced (cubin not found, SIGBUS on B300, 20 Nov).
if os.environ.get("DW_TRITON_CACHE"):
    _d = os.path.join(os.environ["DW_TRITON_CACHE"], f"r{os.environ.get('LOCAL_RANK', '0')}")
    os.environ["TRITON_CACHE_DIR"] = os.path.join(_d, "triton")
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(_d, "inductor")
    os.environ["VLLM_CACHE_ROOT"] = os.path.join(_d, "vllm")

LORA_TARGETS = (r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
                r"|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(shared_expert\.)?(gate_proj|up_proj|down_proj))")


def read_tasks(path: str) -> list[dict]:
    out = []
    for line in open(path):
        if line.strip():
            row = json.loads(line)
            out.append(row.get("metadata", row) if "prompt" in row and "metadata" in row else row)
    return out


def patch_vllm(a) -> None:
    """TRL builds the colocated vLLM with a fixed small batch budget and no sleep/prefix-cache/image settings."""
    import trl.generation.vllm_generation as vg

    base = vg.LLM

    def llm(*args, **kw):
        kw.update(max_num_batched_tokens=a.vllm_batched_tokens, enable_sleep_mode=True, enable_prefix_caching=True,
                  limit_mm_per_prompt={"image": a.max_images + 8, "video": 0}, mm_processor_cache_gb=a.mm_cache_gb,
                  max_num_seqs=max(16, a.episodes * 2))
        if os.environ.get("DW_KV_DTYPE"):  # e.g. fp8: about twice the KV capacity (concurrency probes, 18 Nov)
            kw["kv_cache_dtype"] = os.environ["DW_KV_DTYPE"]
        return base(*args, **kw)

    vg.LLM = llm


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--env-url", default="http://127.0.0.1:8140", help="comma-separated DesignGym servers")
    ap.add_argument("--output", required=True)
    ap.add_argument("--eval", action="append", default=[], help="NAME=tasks.jsonl (repeatable)")
    ap.add_argument("--eval-every", type=int, default=4)
    ap.add_argument("--no-baseline-eval", action="store_true")
    ap.add_argument("--no-final-eval", action="store_true")
    ap.add_argument("--updates", type=int, default=40)
    ap.add_argument("--episodes", type=int, default=8, help="rollouts per design (one design per GPU per update)")
    ap.add_argument("--samples-per-episode", type=int, default=4, help="image-window chunks trained per episode")
    ap.add_argument("--eval-samples-per-episode", type=int, default=0, help="chunk cap of eval episodes (0: as training)")
    ap.add_argument("--max-concurrent", type=int, default=0, help="episodes in flight per GPU (0: --episodes); "
                    "more than ~8 long-context episodes per GPU overflow vLLM's KV cache and thrash")
    ap.add_argument("--ddp-timeout", type=int, default=10800, help="seconds a collective may wait (ranks that finish "
                    "their rollouts early wait for the slowest; torch's default 1800 s killed a 16-rollout update)")
    ap.add_argument("--no-episode-norm", action="store_true")
    ap.add_argument("--max-turns", type=int, default=200)
    ap.add_argument("--max-images", type=int, default=120)
    ap.add_argument("--keep-images", type=int, default=90)
    ap.add_argument("--max-context", type=int, default=262144)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--budget", default="auto")
    ap.add_argument("--submit-bonus", type=float, default=0.0)
    ap.add_argument("--env-timeout", type=float, default=900.0)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--minibatches", type=int, default=1, help="optimizer steps per rollout batch (the rank's rows "
                    "split evenly; PPO clipping against the sampling logprobs keeps later steps near the data)")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--tile-mlp", type=int, default=16384)
    ap.add_argument("--save-every", type=int, default=2)
    ap.add_argument("--vllm-mem", type=float, default=0.55)
    ap.add_argument("--vllm-batched-tokens", type=int, default=16384)
    ap.add_argument("--mm-cache-gb", type=float, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="resume from the latest checkpoint in --output")
    ap.add_argument("--lora-dtype", choices=("bf16", "fp32"), default="bf16", help="dtype of the LoRA weights and their "
                    "optimizer state (fp32: no bf16 rounding of small Adam updates)")
    ap.add_argument("--init-adapter", default="", help="checkpoint dir whose LoRA weights (adapter_model.safetensors) "
                    "start the run (eval-only: evaluate them)")
    ap.add_argument("--eval-only", action="store_true", help="only the evals (--eval sets) with the start weights")
    ap.add_argument("--report-to", default="none", help="none | trackio (TRACKIO_PROJECT, TRACKIO_DIR from the env)")
    return ap


def build(a):
    """The trainer (model on this rank's GPU, LoRA, colocated vLLM) for parsed arguments `a`."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from trl import GRPOConfig

    from rl.common.episode import EpisodeConfig
    from rl.trl.trainer import DesignGymGRPOTrainer, DesignGymRLConfig, dummy_reward
    from sft.tiled_mlp import tile_mlps

    patch_vllm(a)
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    tasks = read_tasks(a.data)
    data = Dataset.from_list([{"prompt": json.dumps(t)} for t in tasks])
    evals = {}
    for spec in a.eval:
        name, path = spec.split("=", 1)
        evals[name] = read_tasks(path)

    dg = DesignGymRLConfig(
        env_urls=[u for u in a.env_url.split(",") if u], model_path=a.model,
        episode=EpisodeConfig(max_turns=a.max_turns, max_new_tokens=a.max_new_tokens, max_context=a.max_context,
                              max_images=a.max_images, keep_images=a.keep_images, env_timeout_s=a.env_timeout,
                              submit_bonus=a.submit_bonus, budget=a.budget),
        episodes_per_design=a.episodes, samples_per_episode=a.samples_per_episode,
        eval_samples_per_episode=a.eval_samples_per_episode,
        episode_norm=not a.no_episode_norm, temperature=a.temperature, max_concurrent=a.max_concurrent, eval_sets=evals, eval_every=a.eval_every * a.minibatches,
        baseline_eval=not a.no_baseline_eval and not a.resume, out_dir=a.output)
    slots = dg.slots

    processor = AutoProcessor.from_pretrained(a.model)
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                        device_map={"": f"cuda:{local_rank}"})
    if a.tile_mlp:
        tile_mlps(model, a.tile_mlp)
    cfg = GRPOConfig(
        output_dir=a.output, max_steps=a.updates * a.minibatches, per_device_train_batch_size=1, gradient_accumulation_steps=slots // a.minibatches,
        steps_per_generation=slots, num_generations=slots, num_iterations=1, learning_rate=a.lr,
        lr_scheduler_type="constant", warmup_steps=0, beta=0.0, loss_type="grpo", epsilon=0.2, epsilon_high=0.28,
        max_grad_norm=1.0, bf16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        use_vllm=True, vllm_mode="colocate", vllm_tensor_parallel_size=1, vllm_gpu_memory_utilization=a.vllm_mem,
        vllm_enable_sleep_mode=False, vllm_importance_sampling_correction=False, vllm_max_model_length=a.max_context,
        max_completion_length=a.max_new_tokens, temperature=a.temperature, mask_truncated_completions=False,
        logging_steps=1, save_strategy="steps", save_steps=a.save_every * a.minibatches, save_only_model=False, report_to=a.report_to, run_name=Path(a.output).name,
        remove_unused_columns=False, ddp_find_unused_parameters=False, ddp_timeout=a.ddp_timeout, seed=a.seed, log_completions=False)
    peft = LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=0.0, target_modules=LORA_TARGETS,
                      task_type="CAUSAL_LM")
    trainer = DesignGymGRPOTrainer(model=model, reward_funcs=dummy_reward, args=cfg, train_dataset=data,
                                   processing_class=processor, peft_config=peft, dg=dg)
    if a.lora_dtype == "bf16":
        for name, p in trainer.model.named_parameters():  # (PEFT keeps LoRA in fp32; bf16 like the SFT recipe)
            if p.requires_grad and "lora_" in name:
                p.data = p.data.to(torch.bfloat16)
    if a.init_adapter:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        sd = load_file(os.path.join(a.init_adapter, "adapter_model.safetensors"))
        res = set_peft_model_state_dict(trainer.model, sd)
        bad = [k for k in getattr(res, "unexpected_keys", []) or []]
        if bad:
            raise RuntimeError(f"--init-adapter: {len(bad)} unexpected keys, e.g. {bad[:3]}")
        n = sum(1 for k in sd if "lora_" in k)
        print(json.dumps({"init_adapter": a.init_adapter, "tensors": n}), flush=True)
    return trainer, tasks, evals, slots


def main() -> None:
    a = parser().parse_args()
    trainer, tasks, evals, slots = build(a)
    if trainer.accelerator.is_main_process:
        print(json.dumps({"time": time.strftime("%H:%M:%S"), "tasks": len(tasks), "evals": {k: len(v) for k, v in evals.items()},
                          "slots_per_rank": slots, "args": vars(a)}), flush=True)
    if a.eval_only:
        trainer.dg.baseline_eval, trainer.dg.eval_every = True, 1
        trainer._wake()
        trainer._maybe_eval()
        return
    last = None
    if a.resume:
        ck = sorted(Path(a.output).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
        last = str(ck[-1]) if ck else None
    trainer.train(resume_from_checkpoint=last)
    if not a.no_final_eval:
        trainer.final_eval()


if __name__ == "__main__":
    main()
