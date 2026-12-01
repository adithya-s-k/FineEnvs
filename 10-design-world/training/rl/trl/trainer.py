"""DesignGym GRPO on TRL's GRPOTrainer: full-context multi-turn episodes, colocated vLLM, every turn trained.

One update (one optimizer step):
  * every rank takes one design and plays `episodes_per_design` episodes of it on its own vLLM engine (colocate,
    TP 1, continuous batching over the episodes' turns, prefix caching); the 8 ranks of a node play 8 designs;
  * an episode's training samples are its image-window chunks (`rl.common.episode`: up to `samples_per_episode`,
    each the full context up to that point, screenshots included), each in its own row of the rank's
    `slots = episodes_per_design x samples_per_episode` rows; unused rows are inert (two tokens, no loss);
  * advantages are GRPO within the design's episodes on the grade (failed episodes left out of the group's mean
    and std, and a group with too few valid episodes dropped), split evenly over an episode's chunks
    (`episode_norm`), so a long episode weighs as much as a short one;
  * the loss is TRL's (PPO-clipped ratio against the engine's own sampling logprobs, per-sample mean); the
    trainer forward of each row gets that row's screenshots (pixel values built on the fly from the episode's
    images, so nothing image-sized is kept per row) and is trimmed to the row's real length;
  * after the step only the LoRA-adapted matrices change, so the engine (asleep at level 1 during training: its
    weights in host memory, its KV cache freed) wakes up and receives just those matrices, merged out of place
    (base + B A; the trainer's base weights are never touched).

What TRL's own path would get wrong here, and is replaced: the rollout path does not pass images to the training
forward; every row would be padded to the batch's longest; `LLM.generate` batches turn by turn (the slowest
episode holds everyone); merging LoRA in place in bf16 and unmerging drifts the base weights a little every step;
sleep level 2 makes every sync push the whole 35B model.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from collections import defaultdict
from copy import copy
from dataclasses import dataclass, field
from statistics import fmean, stdev

import torch
from accelerate.utils import gather_object
from trl import GRPOTrainer
import trl.trainer.grpo_trainer as _grpo_mod

# Rows are ordered in DesignGymGRPOTrainer._batch (real rows first, longest first, spread over the minibatches); TRL's
# shuffle would undo that. TRL gathers metrics across ranks at every micro-step, so every rank waits for the slowest
# row of each step: with real rows aligned across ranks the padding rows' steps cost almost nothing.
_grpo_mod.shuffle_sequence_dict = lambda d: d

from rl.common.episode import EpisodeConfig, EpisodeResult, run_episode
from rl.common.qwen_chat import QwenChat

from .engine import VLLMEngine

logger = logging.getLogger(__name__)


@dataclass
class DesignGymRLConfig:
    env_urls: list[str]
    episode: EpisodeConfig
    model_path: str = ""
    episodes_per_design: int = 8
    samples_per_episode: int = 4
    eval_samples_per_episode: int = 0  # chunk cap for eval episodes (0: samples_per_episode)
    episode_norm: bool = True
    min_valid_frac: float = 0.75
    retries: int = 2
    retry_max_turns: int = 3
    temperature: float = 1.0
    max_concurrent: int = 0  # episodes in flight per rank (0: episodes_per_design)
    eval_sets: dict[str, list[dict]] = field(default_factory=dict)
    eval_every: int = 4
    baseline_eval: bool = True
    out_dir: str = "."

    @property
    def slots(self) -> int:
        return self.episodes_per_design * self.samples_per_episode


def dummy_reward(completions, **kw):  # (GRPOTrainer wants a reward function; advantages are computed here)
    return [0.0] * len(completions)


class DesignGymGRPOTrainer(GRPOTrainer):
    def __init__(self, *args, dg: DesignGymRLConfig, **kwargs):
        super().__init__(*args, **kwargs)
        self.dg = dg
        proc = self.processing_class
        self.chat = QwenChat(dg.model_path, tokenizer=getattr(proc, "tokenizer", proc),
                             image_processor=getattr(proc, "image_processor", None))
        self.image_token_id = int(self.accelerator.unwrap_model(self.model).config.image_token_id)
        self._engine: VLLMEngine | None = None
        self._asleep = False
        self._synced_step = -1
        self._evaluated_step = -1
        self._rows: list = []
        self._cur_rows: list[int] = []
        self._micro = 0
        self._last_logps = None
        os.makedirs(dg.out_dir, exist_ok=True)

    # ---------------------------------------------------------------------------------------------- engine state
    @property
    def llm(self):
        return self.vllm_generation.llm

    def _wake(self) -> None:
        if self._asleep:
            torch.cuda.empty_cache()
            self.llm.wake_up()
            self._asleep = False
        if self._synced_step != self.state.global_step:
            t = time.time()
            n = self._push_lora()
            self.llm.reset_prefix_cache()
            self._synced_step = self.state.global_step
            self._log_line(f"weights: {n} merged LoRA matrices pushed to vLLM in {time.time() - t:.1f}s")

    def _sleep(self) -> None:
        self.llm.sleep(level=1)
        self._asleep = True
        torch.cuda.empty_cache()

    @torch.no_grad()
    def _push_lora(self) -> int:
        from peft.tuners.lora import LoraLayer

        model = self.accelerator.unwrap_model(self.model)
        target = self.llm.llm_engine.model_executor.driver_worker.model_runner.model
        n = 0
        for name, mod in model.named_modules():
            if not isinstance(mod, LoraLayer) or not isinstance(getattr(mod, "base_layer", None), torch.nn.Linear):
                continue
            w = mod.base_layer.weight
            merged = w.float()
            for adapter in mod.active_adapters:
                if adapter in mod.lora_A:
                    merged += mod.get_delta_weight(adapter).float()
            hf = name.removeprefix("base_model.model.") + ".weight"
            target.load_weights([(hf, merged.to(w.dtype))])
            n += 1
        torch.cuda.synchronize()
        return n

    def _engine_for_rollout(self) -> VLLMEngine:
        if self._engine is None:
            self._engine = VLLMEngine(self.llm, device=self.accelerator.device, temperature=self.dg.temperature,
                                      stop_token_ids=[self.chat.im_end], image_token_id=self.image_token_id)
        return self._engine

    # ---------------------------------------------------------------------------------------------- episodes
    async def _episode(self, engine: VLLMEngine, task: dict, idx: int, sem: asyncio.Semaphore) -> EpisodeResult:
        cfg = copy(self.dg.episode)
        cfg.max_chunks = getattr(self, "_chunk_cap", 0) or self.dg.samples_per_episode
        urls = self.dg.env_urls
        async with sem:
            for attempt in range(self.dg.retries + 1):
                url = urls[(idx + attempt + self.accelerator.process_index) % len(urls)]
                res = await run_episode(url, self.chat, task, engine.generate, cfg)
                if res.status != "error" or res.metrics.get("turns", 0) > self.dg.retry_max_turns:
                    break
                if attempt < self.dg.retries:
                    logger.warning("episode %s/%s failed early (try %d): %s; retrying", task.get("task_id"),
                                   task.get("skin"), attempt + 1, res.error)
                    await asyncio.sleep(15 * (attempt + 1))
        res.metrics["retries"] = float(attempt)
        return res

    def _play(self, tasks: list[dict]) -> list[EpisodeResult]:
        engine = self._engine_for_rollout()

        async def main():
            engine.start()
            sem = asyncio.Semaphore(self.dg.max_concurrent or self.dg.episodes_per_design)
            try:
                return await asyncio.gather(*(self._episode(engine, t, i, sem) for i, t in enumerate(tasks)))
            finally:
                engine.stop()

        return asyncio.run(main())

    # ---------------------------------------------------------------------------------------------- bookkeeping
    def _record(self, res: EpisodeResult, kind: str, dataset: str, adv: float | None = None) -> dict:
        m = res.metrics
        rec = {"kind": kind, "dataset": dataset, "step": self.state.global_step, "rank": self.accelerator.process_index,
               "task_id": res.task.get("task_id"), "skin": res.task.get("skin"), "status": res.status,
               "error": (res.error or "")[:300] or None, "reward": res.reward, "chunks": len(res.chunks),
               "tokens": [len(c.tokens) for c in res.chunks], "images": [len(c.images) for c in res.chunks]}
        rec.update({k: v for k, v in m.items() if isinstance(v, (int, float))})
        if adv is not None:
            rec["advantage"] = adv
        return rec

    def _log_line(self, msg: str) -> None:
        if self.accelerator.is_main_process:
            print(f"[dw {time.strftime('%H:%M:%S')}] step {self.state.global_step}: {msg}", flush=True)

    def _summary(self, recs: list[dict], kind: str, dataset: str | None, secs: float) -> dict:
        ok = [r for r in recs if r["status"] != "error"]
        d = {"kind": kind, "rollout_id": self.state.global_step, "step": self.state.global_step, "t": time.time(),
             "episodes": len(recs), "valid": len(ok), "error_rate": 1 - len(ok) / max(1, len(recs)),
             ("rollout_time" if kind == "rollout" else "eval_time"): secs}
        if dataset:
            d["dataset"] = dataset
        if ok:
            g = lambda r: r.get("grade_total", r["reward"])  # noqa: E731
            d["reward"] = fmean(r["reward"] for r in ok)
            d["grade"] = fmean(g(r) for r in ok)
            for k in sorted({k for r in ok for k in r if k.startswith("grade_") and k != "grade_total"}):
                vals = [r[k] for r in ok if isinstance(r.get(k), (int, float))]
                if vals:
                    d[k] = fmean(vals)
            for k in ("turns", "gen_s", "env_s", "gen_tokens", "chunks"):
                d[f"{k}_mean"] = fmean(float(r.get(k, 0)) for r in ok)
            for k in ("policy_submitted", "budget_ended", "auto_submitted", "context_cut", "chunk_cap"):
                d[f"{k}_rate"] = fmean(float(r.get(k, 0)) for r in ok)
            d["tokens_max"] = max((t for r in ok for t in r["tokens"]), default=0)
            d["images_max"] = max((t for r in ok for t in r["images"]), default=0)
            by = defaultdict(list)
            for r in ok:
                by[r["skin"]].append(g(r))
            for k, v in by.items():
                d[f"grade_by_editor/{k}"] = fmean(v)
        return d

    def _write(self, summary: dict, recs: list[dict]) -> None:
        if not self.accelerator.is_main_process:
            return
        with open(os.path.join(self.dg.out_dir, "metrics.jsonl"), "a") as f:
            f.write(json.dumps(summary) + "\n")
        with open(os.path.join(self.dg.out_dir, "episodes.jsonl"), "a") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")

    # ---------------------------------------------------------------------------------------------- eval
    def _maybe_eval(self) -> None:
        step = self.state.global_step
        due = (step == 0 and self.dg.baseline_eval) or (step > 0 and self.dg.eval_every and step % self.dg.eval_every == 0)
        if not self.dg.eval_sets or not due or self._evaluated_step == step:
            return
        self._evaluated_step = step
        rank, world = self.accelerator.process_index, self.accelerator.num_processes
        jobs = [(name, t) for name, tasks in self.dg.eval_sets.items() for t in tasks]
        mine = jobs[rank::world]
        t0 = time.time()
        self._chunk_cap = self.dg.eval_samples_per_episode
        try:
            results = self._play([t for _, t in mine]) if mine else []
        finally:
            self._chunk_cap = 0
        recs = gather_object([self._record(res, "eval", name) for (name, _), res in zip(mine, results)])
        secs = max(gather_object([time.time() - t0]))
        for name in self.dg.eval_sets:
            sub = [r for r in recs if r["dataset"] == name]
            s = self._summary(sub, "eval", name, secs)
            self._write(s, sub)
            self._log_line(f"eval {name}: grade {s.get('grade', float('nan')):.3f} over {s['valid']}/{s['episodes']} "
                           f"episodes, {secs / 60:.1f} min")
            for k in ("grade", "turns_mean"):
                if k in s:
                    self._metrics["train"][f"eval_{name}/{k}"].append(s[k])

    def final_eval(self) -> None:
        """Eval after the last update (training only evaluates when it generates, at the start of an update)."""
        if self.dg.eval_sets and self._evaluated_step != self.state.global_step:
            self._wake()
            self.dg.eval_every, saved = 1, self.dg.eval_every
            self._maybe_eval()
            self.dg.eval_every = saved
            self._sleep()

    # ---------------------------------------------------------------------------------------------- rollout -> batch
    def _advantages(self, results: list[EpisodeResult]) -> tuple[list[float], int]:
        adv = [0.0] * len(results)
        groups = defaultdict(list)
        for i, r in enumerate(results):
            groups[r.task.get("task_id") or json.dumps(r.task, sort_keys=True)].append(i)
        dropped = 0
        for idx in groups.values():
            valid = [i for i in idx if results[i].status != "error"]
            if len(valid) < max(2, self.dg.min_valid_frac * len(idx)):
                dropped += 1
                continue
            rs = [results[i].reward for i in valid]
            mean, sd = fmean(rs), stdev(rs)
            for i in valid:
                adv[i] = (results[i].reward - mean) / (sd + 1e-6) if sd > 0 else 0.0
        return adv, dropped

    def _generate_and_score_completions(self, inputs):
        if not self.model.training:
            raise NotImplementedError("DesignGym evals run inside training (eval_sets), not through Trainer.evaluate")
        device = self.accelerator.device
        slots = len(inputs)
        if slots != self.dg.slots:
            raise ValueError(f"{slots} rows per rank per update, expected episodes x samples = {self.dg.slots}")
        seen, tasks = set(), []
        for x in inputs:
            if x["prompt"] not in seen:
                seen.add(x["prompt"])
                tasks.append(json.loads(x["prompt"]))
        per = -(-self.dg.episodes_per_design // len(tasks))
        jobs = [t for t in tasks for _ in range(per)][: max(self.dg.episodes_per_design, len(tasks))]

        self._wake()
        self._maybe_eval()
        t0 = time.time()
        results = self._play(jobs)
        secs = time.time() - t0
        self._sleep()

        adv, dropped = self._advantages(results)
        rows: list = []  # (chunk, advantage)
        for res, a in zip(results, adv):
            chunks = res.chunks[: self.dg.samples_per_episode]
            for c in chunks:
                rows.append((c, a / len(chunks) if self.dg.episode_norm else a))
        if len(rows) > slots:
            logger.warning("%d chunks for %d slots; the last ones are not trained", len(rows), slots)
            rows = rows[:slots]
        n_real = len(rows)
        batch = self._batch(rows, slots)
        self._micro = 0
        num_items = batch["num_items_in_batch"]

        recs = gather_object([self._record(r, "rollout", None, a) for r, a in zip(results, adv)])
        secs = max(gather_object([secs]))  # (the update waits for the slowest rank)
        summary = self._summary(recs, "rollout", None, secs)
        summary["groups_dropped"] = sum(gather_object([dropped]))
        summary["rows_real"] = sum(gather_object([n_real]))
        summary["rows"] = slots * self.accelerator.num_processes
        summary["trained_tokens"] = int(num_items.item())
        self._write(summary, recs)
        self._log_line(f"rollout: grade {summary.get('grade', float('nan')):.3f}, {summary['valid']}/{summary['episodes']} "
                       f"valid, turns {summary.get('turns_mean', 0):.0f}, rows {summary['rows_real']}/{summary['rows']}, "
                       f"longest {summary.get('tokens_max', 0)} tokens, {secs / 60:.1f} min")
        for k in ("grade", "reward", "turns_mean", "policy_submitted_rate", "error_rate", "rollout_time", "tokens_max"):
            if k in summary:
                self._metrics["train"][f"dw/{k}"].append(float(summary[k]))
        return batch

    def _batch(self, rows: list, slots: int) -> dict:
        """[(chunk or None, advantage)] -> the training batch of `slots` rows (None and missing rows are inert)."""
        device = self.accelerator.device
        real = sorted((r for r in rows if r[0] is not None), key=lambda r: -len(r[0].tokens))
        ga = max(1, int(self.args.gradient_accumulation_steps))
        nmb = max(1, slots // ga)
        buckets = [[] for _ in range(nmb)]
        for i, r in enumerate(real):
            buckets[i % nmb].append(r)
        rows = []
        for b in buckets:  # each optimizer step: its share of real rows, longest first, then padding
            rows += b + [(None, 0.0)] * (ga - len(b))
        inert = [self.chat.im_end, self.chat.im_end]
        while len(rows) < slots:
            rows.append((None, 0.0))
        self._rows = [c for c, _ in rows]

        toks = [c.tokens if c is not None else inert for c, _ in rows]
        masks = [c.loss_mask if c is not None else [0, 0] for c, _ in rows]
        lps = [c.logprobs if c is not None else [0.0, 0.0] for c, _ in rows]
        width = max(len(t) for t in toks) - 1
        pad = self.processing_class.tokenizer.pad_token_id if hasattr(self.processing_class, "tokenizer") else 0
        comp = torch.full((slots, width), pad, dtype=torch.long)
        comp_mask = torch.zeros((slots, width), dtype=torch.long)
        tool_mask = torch.zeros((slots, width), dtype=torch.long)
        old = torch.zeros((slots, width), dtype=torch.float32)
        for i, (t, m, lp) in enumerate(zip(toks, masks, lps)):
            n = len(t) - 1
            comp[i, :n] = torch.tensor(t[1:])
            comp_mask[i, :n] = 1
            tool_mask[i, :n] = torch.tensor(m[1:])
            old[i, :n] = torch.tensor(lp[1:])
        prompt = torch.tensor([[t[0]] for t in toks], dtype=torch.long)
        loss_mask = comp_mask * tool_mask
        num_items = self.accelerator.gather(loss_mask.sum().to(device)).sum()
        return {
            "prompt_ids": prompt.to(device),
            "prompt_mask": torch.ones_like(prompt).to(device),
            "completion_ids": comp.to(device),
            "completion_mask": comp_mask.to(device),
            "tool_mask": tool_mask.to(device),
            "old_per_token_logps": old.to(device),
            "advantages": torch.tensor([a for _, a in rows], dtype=torch.float32, device=device),
            "num_items_in_batch": num_items,
            "dw_row": torch.arange(slots, device=device),
        }

    def _load_optimizer_and_scheduler(self, checkpoint):
        """On resume, `--lr` wins over the learning rate saved with the optimizer and scheduler (a run can be
        continued at a new LR with its optimizer moments intact)."""
        super()._load_optimizer_and_scheduler(checkpoint)
        lr = self.args.learning_rate
        if checkpoint is None or self.optimizer is None:
            return
        old = [g["lr"] for g in self.optimizer.param_groups]
        for g in self.optimizer.param_groups:
            g["lr"] = g["initial_lr"] = lr
        if self.lr_scheduler is not None and hasattr(self.lr_scheduler, "base_lrs"):
            self.lr_scheduler.base_lrs = [lr] * len(self.lr_scheduler.base_lrs)
        if old and old[0] != lr:
            self._log_line(f"resumed with learning rate {lr:g} (checkpoint had {old[0]:g})")

    # ---------------------------------------------------------------------------------------------- training forward
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        self._cur_rows = inputs["dw_row"].tolist()
        mb = self._micro // max(1, self.args.gradient_accumulation_steps)
        self._micro += 1
        # (inert padding rows still go through TRL's loss: it gathers metrics across ranks on every call, so a rank
        # that skipped a row would desynchronize the collectives and hang every rank)
        self._last_logps = None
        loss = super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        lp = self._last_logps
        if lp is not None:
            m = (inputs["completion_mask"] * inputs["tool_mask"]).bool()
            d = (lp.float() - inputs["old_per_token_logps"].float())
            if m.any():
                dm = d[m]
                tag = "mb0" if mb == 0 else "mbN"
                self._metrics["train"][f"dw/logp_absdiff_{tag}"].append(float(dm.abs().mean()))
                self._metrics["train"][f"dw/kl_k3_{tag}"].append(float((dm.exp() - 1 - dm).mean()))
                a = inputs["advantages"].float()
                rows = [(float((d[b][m[b]]).mean()) * (1.0 if a[b] > 0 else -1.0)) for b in range(d.size(0))
                        if m[b].any() and a[b] != 0]
                if rows:
                    self._metrics["train"][f"dw/logp_shift_along_adv_{tag}"].append(sum(rows) / len(rows))
        return loss

    def _get_per_token_logps_and_entropies(self, model, input_ids, attention_mask, logits_to_keep, batch_size=None,
                                           compute_entropy=False, compute_aux_loss=False, **kwargs):
        """Row by row: trim the row to its real length, give it its own screenshots, score its completion."""
        if len(self._cur_rows) != input_ids.size(0):
            raise RuntimeError("rows of the micro-batch are unknown (compute_loss sets them)")
        logps, ents, auxs = [], [], []
        width = logits_to_keep
        for b, row in enumerate(self._cur_rows):
            n = int(attention_mask[b].sum().item())
            ids = input_ids[b:b + 1, :n]
            mm = {}
            chunk = self._rows[row]
            if chunk is not None and chunk.images:
                out = self.chat.image_processor(images=[im.pil for im in chunk.images], return_tensors="pt")
                mm = {"pixel_values": out["pixel_values"].to(ids.device),
                      "image_grid_thw": out["image_grid_thw"].to(ids.device),
                      "num_images": [len(chunk.images)],
                      "mm_token_type_ids": (ids == self.image_token_id).long()}
            lp, ent, aux = super()._get_per_token_logps_and_entropies(
                model, ids, torch.ones_like(ids), n - 1, batch_size=1, compute_entropy=compute_entropy,
                compute_aux_loss=compute_aux_loss, **mm)
            fill = width - (n - 1)
            logps.append(torch.nn.functional.pad(lp, (0, fill)))
            if compute_entropy:
                ents.append(torch.nn.functional.pad(ent, (0, fill)))
            if compute_aux_loss:
                auxs.append(aux)
        self._last_logps = torch.cat(logps).detach()
        return (torch.cat(logps), torch.cat(ents) if compute_entropy else None,
                torch.stack(auxs).mean() if compute_aux_loss else None)
