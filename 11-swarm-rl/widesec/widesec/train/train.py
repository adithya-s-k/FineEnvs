"""Swarm RL on Wide SEC tables with TRL's AsyncGRPOTrainer, through the OpenEnv server.

The s3 trainer (`11-swarm-rl/s3/train.py`) with one change: a rollout is a Wide SEC team episode played over the
OpenEnv server (`widesec_openenv.team_rollout.run_team`) by token-level agents (`TokenAgent`), not the s3 numbers
game. Everything about the learner is reused: `--mode team` (one team reward, group-standardised over the G attempts
at a task, on every token of every agent), `individual` (each agent graded on the cells it wrote) and `sft`
(imitate teams with F1 >= --sft-threshold), Eq. 3's per-team token mean, uniform groups kept at advantage 0.

The reward is the env's: team cell F1 minus 0.1 if any call was malformed, plus an optional collaboration bonus
`--collab-weight` x F1 x balance, where balance is 1 when the correct cells the agents found themselves are split
evenly between them and 0 when one agent found them all (`Episode.contributions`; copying a teammate's cell earns no
credit). Scaling by F1 means splitting the work only pays as much as the table is right. There is no token-cost term:
the budget is a hard cap (tool calls and context per agent), which avoids the s3 run's collapse once rewards saturate.

Swarm designs (`--design`, widesec.agents.DESIGNS): leaderless `team*`, `boss*` (a lead assigns companies to
workers) and `verify*` (searchers plus one checker that may only fix or clear existing rows); one shared policy plays
every role. `--loo-weight` adds per-agent credit to the team advantage: each agent's row gets
loo_weight x z(D_i) / |T_g|, where D_i is the team F1 minus the F1 without the cells the agent wrote from chunks it read
itself (exact, from the table; no extra rollouts), standardised over all agents of the group.

PPO ratio clipping is on (`--epsilon`, `--epsilon-high`) and rollouts are at most `--max-staleness` updates behind:
the first smoke run (clipping off, staleness 4) learned to split the work, then its trainer/vLLM probability ratio
grew to ~750 and the policy collapsed.

Qwen3.5 has linear-attention layers whose state leaks across packed samples (and this TRL commit packs every batch
into a shared-prefix tree), so Qwen3.5 (detected from the config) uses `SingletonBatcher`: one agent
row per micro-batch, gradient accumulation = teams per update x agents, short updates padded at advantage 0.

    python -m widesec.train.train --model Qwen/Qwen3.5-4B --env-url http://ENV:8000 --vllm-url http://VLLM:8000 \
        --split train --output runs/widesec-team
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "s3"))  # the s3 trainer and harness
sys.path.insert(0, str(HERE.parents[2] / "openenv"))

import numpy as np  # noqa: E402
import train as s3_train  # noqa: E402  (11-swarm-rl/s3/train.py)
from harness import DP_RANK, Chat  # noqa: E402
import trl.trainer.async_grpo_trainer as async_grpo  # noqa: E402
from trl.trainer.async_grpo_trainer import Rollout, TokenBudgetBatcher, TreeRow, TurnRecord  # noqa: E402

from widesec.env import SPAWN_MAX_AGENTS, tool_schemas  # noqa: E402
from widesec.train.token_chat import TokenAgent  # noqa: E402
from widesec_openenv.team_rollout import run_team  # noqa: E402


@dataclass
class WideSecConfig(s3_train.TeamConfig):
    env_url: str = field(default="http://127.0.0.1:8001", metadata={"help": "Wide SEC OpenEnv server"})
    env_split: str = field(default="train", metadata={"help": "task split on the server"})
    agent_max_tool_calls: int = field(default=40, metadata={"help": "tool calls per agent"})
    agent_context: int = field(default=32768, metadata={"help": "token context per agent"})
    agent_turn_tokens: int = field(default=2048, metadata={"help": "max new tokens per assistant turn"})
    sft_threshold: float = field(default=0.8, metadata={"help": "sft mode: teams at or above this F1 are imitated"})
    team_prompt: str = field(default="base", metadata={"help": "team instructions variant (widesec.agents.PROMPTS)"})
    collab_weight: float = field(default=0.0, metadata={"help": "bonus weight x F1 x balance of found cells"})
    team_design: str = field(default="", metadata={"help": "swarm design name (widesec.agents.DESIGNS); empty: team"})
    loo_weight: float = field(default=0.0, metadata={"help": "per-agent leave-one-out credit added to the advantage"})
    critical_path_weight: float = field(default=0.0, metadata={"help": "spawn swarms: penalty x critical path / pool"})
    spawn_cost_weight: float = field(default=0.0, metadata={"help": "spawn swarms: penalty x F1 x extra agents / max extra"})
    alloc_weight: float = field(default=0.0, metadata={"help": "spawn swarms: bonus x F1 x claimed x plan precision"})
    discovery_weight: float = field(default=0.0, metadata={"help": "spawn swarms: bonus x discovery F x (0.5 + 0.5 F1)"})
    overlap_weight: float = field(default=0.0, metadata={"help": "penalty x F1 x share of filings read by 2+ agents"})
    adherence_weight: float = field(default=0.0, metadata={"help": "lead + workers: bonus x F1 x assignment followed"})
    single_sample_rows: bool = field(default=False, metadata={"help": "one agent row per micro-batch (Qwen3.5)"})
    fold_at: float = field(default=0.0, metadata={"help": "fold old tool results past this share of the context (0: off)"})


class _Sampler:
    def __init__(self, loop):
        self.loop = loop

    async def generate(self, prompt_ids, max_tokens):
        return await self.loop.generate(prompt_ids, max_tokens)


class WideSecRolloutLoop(s3_train.TeamRolloutLoop):
    async def setup(self) -> None:
        await super().setup()
        kwargs = {"enable_thinking": False, **self.chat_template_kwargs}
        spawning = self.config.team_design == "spawn"
        self._chat = Chat(self.tokenizer, tools=tool_schemas(board=self.config.team_agents > 1 or spawning, spawn=spawning),
                          chat_template=self.chat_template, **kwargs)

    async def _score_group(self, group):
        """Team advantages (s3), plus `loo_weight` x the row's leave-one-out credit when that is on."""
        w = self.config.loo_weight
        rids = self._rollout_ids(group)
        info = {rid: self._info[rid] for rid in rids if rid in self._info} if w else {}
        samples = await super()._score_group(group)
        if w and samples and self.config.team_mode == "team":
            extra = loo_advantages(rids, group.completions_sequences, [len(ids) for ids in group.completions_ids], info)
            if len(extra) != len(samples):
                raise RuntimeError(f"{len(samples)} rows for {len(extra)} training sequences")
            for sample, adv in zip(samples, extra, strict=True):
                sample.advantage += w * adv
        return samples

    async def generate(self, prompt_ids, max_tokens):
        turn = await self.generate_one_turn(prompt_ids)
        ids, lps = list(turn.output_ids)[:max_tokens], list(turn.output_log_probs)[:max_tokens]
        return ids, lps, "stop"

    async def generate_one(self, prompt, tools, group_id: int = 0) -> Rollout:
        c = self.config
        task_id = prompt[-1]["content"].split("task:", 1)[1].strip()
        n0 = 1 if c.team_design == "spawn" else c.team_agents  # a spawn swarm starts as agent1

        def agent_for():
            return TokenAgent(self._chat, _Sampler(self), c.agent_turn_tokens, c.agent_context, fold_at=c.fold_at)

        agents = {f"agent{i + 1}": agent_for() for i in range(n0)}

        async def policy(agent, messages, tools_):  # a spawn swarm's copies get their token agent on first use
            if agent not in agents:
                agents[agent] = agent_for()
            return await agents[agent](agent, messages, tools_)

        # one vLLM engine per team (least loaded at team start), so the agents' prompts stay in its prefix cache;
        # the agents' asyncio tasks inherit the context variable
        rank = None
        if c.dp_size > 1:
            rank = min(range(c.dp_size), key=lambda r: (self._engine_load[r], self._rng.random()))
            self._engine_load[rank] += 1
        token = DP_RANK.set(rank)
        try:
            ep = await run_team(c.env_url, split=c.env_split, task_id=task_id, n_agents=n0, chat=policy,
                                max_turns=c.agent_max_tool_calls, prompt=c.team_prompt, design=c.team_design or None)
        except Exception as e:  # noqa: BLE001  an infrastructure failure: unscored, gives no rows
            s3_train.logger.warning("team episode for %s failed: %s: %s", task_id, type(e).__name__, e)
            self._push_metrics({"team/episode_errors": 1.0})
            return Rollout(completion=[{"role": "assistant", "content": f"error {type(e).__name__}"}],
                           completion_ids=[], turns=[], reward=None)
        finally:
            DP_RANK.reset(token)
            if rank is not None:
                self._engine_load[rank] -= 1
        res = dict(ep["team_result"] or {})
        res.pop("detail", None)  # audit detail (graded cells, logs): not needed for the reward, too big to log
        reward = float(ep["reward"] if ep["reward"] is not None else 0.0)
        balance = float(res.get("balance", 0.0))
        collab = c.collab_weight * float(res.get("f1", 0.0)) * balance if len(agents) > 1 else 0.0
        reward += collab
        # structure terms, F1-scaled like the collaboration bonus: duplicate reading costs, a followed assignment pays
        overlap_pen = -c.overlap_weight * float(res.get("f1", 0.0)) * float(res.get("overlap", 0.0)) if len(agents) > 1 else 0.0
        adherence_bonus = c.adherence_weight * float(res.get("f1", 0.0)) * float(res.get("adherence", 0.0))
        reward += overlap_pen + adherence_bonus
        sp = res.get("spawn") or {}
        speed = 0.0
        if sp and c.critical_path_weight:  # a spawn swarm: the longest chain of calls, as a share of the pool
            # scaled by F1 like the collaboration bonus: an idle team must not beat one that tried and failed
            speed = -c.critical_path_weight * float(res.get("f1", 0.0)) * sp.get("critical_path", 0) / max(1, sp.get("pool", 1))
            reward += speed
        agent_cost = 0.0
        if sp and c.spawn_cost_weight:  # a spawn swarm: each copy costs compute; F1-scaled so failing small never wins
            extra = max(0, int(sp.get("agents", 1)) - 1)
            agent_cost = -c.spawn_cost_weight * float(res.get("f1", 0.0)) * extra / max(1, SPAWN_MAX_AGENTS - 1)
            reward += agent_cost
        al = (sp or {}).get("alloc") or {}
        alloc_bonus = 0.0
        if sp and c.alloc_weight and al.get("copies"):  # the split: request companies claimed, handed out correctly
            # F1-scaled: a split that leads nowhere earns nothing; precision-weighted: handing out wrong companies costs
            alloc_bonus = c.alloc_weight * float(res.get("f1", 0.0)) * float(al.get("claimed", 0.0)) * float(al.get("plan_precision", 0.0))
            reward += alloc_bonus
        discovery = 0.0
        if sp and c.discovery_weight:  # finding the request's company list: spawn's plateau was discovery (plan
            # coverage 0.24-0.37 on long tasks), and the F1-scaled allocation bonus paid ~0.02 for it. Half of this term
            # does not depend on F1, so finding the list pays early in training; the other half needs the cells filled,
            # so naming companies without researching them never beats doing the work.
            discovery = c.discovery_weight * float(al.get("discovery_f", 0.0)) * (0.5 + 0.5 * float(res.get("f1", 0.0)))
            reward += discovery
        turns = []
        for name, ag in agents.items():
            for tokens, mask, logprobs in ag.all_segments():  # a fold starts a new segment, hence a new row
                i = 0
                while i < len(mask):
                    if mask[i]:
                        j = i
                        while j < len(mask) and mask[j]:
                            j += 1
                        turns.append(TurnRecord(prompt_ids=tokens[:i], output_ids=tokens[i:j],
                                                output_log_probs=logprobs[i:j]))
                        i = j
                    else:
                        i += 1
        per_agent = res.get("per_agent", {})
        gold = max(1, int(res.get("gold", 1)))
        agent_rewards = []
        for name in agents:  # individual control: the agent's own cells scored against the whole gold table (F1)
            pa = per_agent.get(name, {"correct": 0, "predicted": 0})
            p = pa["correct"] / pa["predicted"] if pa["predicted"] else 0.0
            r = pa["correct"] / gold
            agent_rewards.append(2 * p * r / (p + r) if p + r else 0.0)
        rid = uuid.uuid4().hex
        self._info[rid] = {"reward": reward, "success": float(res.get("f1", 0.0) >= c.sft_threshold),
                           "prompts": [ag.head or ag.tokens[: ag.prompt_len] for ag in agents.values()],
                           "agent_rewards": agent_rewards,
                           "agent_loo": [float(per_agent.get(n, {}).get("loo", 0.0)) for n in agents]}
        self._push_metrics({
            "team/f1": float(res.get("f1", 0.0)), "team/precision": float(res.get("precision", 0.0)),
            "team/recall": float(res.get("recall", 0.0)), "team/table_success": float(bool(res.get("table_success"))),
            "team/malformed": float(res.get("malformed", 0) > 0), "team/timed_out": float(bool(res.get("timed_out"))),
            "team/dropped_agents": float(len(res.get("dropped") or [])) / max(1, len(agents)),
            "team/tool_calls": float(np.mean([a["tool_calls"] for a in ep["agents"]])),
            "team/sampled_tokens": float(sum(ag.sampled for ag in agents.values())),
            "team/context_full": float(np.mean([ag.finish == "context" for ag in agents.values()])),
            "team/folds": float(np.mean([ag.folds for ag in agents.values()])),
            "team/rows": float(sum(len([sg for sg in ag.all_segments() if any(sg[1])]) for ag in agents.values())),
            "team/balance": balance, "team/collab_bonus": collab, "team/overlap": float(res.get("overlap", 0.0)),
            "team/posts": float(sum(pa.get("posts", 0) for pa in per_agent.values())),
            "team/agents": float(len(agents)), "team/adherence": float(res.get("adherence", 0.0)),
            "team/overlap_penalty": overlap_pen, "team/adherence_bonus": adherence_bonus,
            **({"spawn/spawns": float(sp.get("spawns", 0)), "spawn/max_depth": float(sp.get("max_depth", 0)),
                "spawn/critical_path": float(sp.get("critical_path", 0)), "spawn/calls_used": float(sp.get("calls_used", 0)),
                "spawn/empty_copies": float(sum(1 for a, pa in per_agent.items() if a != "agent1" and not pa.get("found"))),
                "spawn/speed_term": speed, "spawn/agent_cost": agent_cost, "spawn/alloc_bonus": alloc_bonus, "spawn/discovery_term": discovery,
                **{f"alloc/{k}": float(v) for k, v in al.items() if isinstance(v, (int, float))},
                "spawn/agents": float(sp.get("agents", 1))} if sp else {}),
            "team/loo_min": float(min([pa.get("loo", 0.0) for pa in per_agent.values()] or [0.0])),
            "team/loo_max": float(max([pa.get("loo", 0.0) for pa in per_agent.values()] or [0.0])),
        })
        if self._episodes is not None:
            self._episodes.write(json.dumps({"task_id": task_id, "mode": c.team_mode, "model_version": self.model_version,
                                             "team_result": res, "reward": reward, "collab_bonus": collab,
                                             "tool_calls": [a["tool_calls"] for a in ep["agents"]],
                                             "ends": [ag.finish for ag in agents.values()],
                                             "sampled": [ag.sampled for ag in agents.values()]}) + "\n")
            self._episodes.flush()
        reported = reward + (self._rng.random() * s3_train.JITTER if c.keep_uniform_groups else 0.0)
        return Rollout(completion=[{"role": "assistant", "content": f"{task_id} f1 {res.get('f1')}"}],
                       completion_ids=[x for tr in turns for x in tr.output_ids], turns=turns, reward=reported,
                       rollout_id=rid)


PAD_TOKENS = 32  # a tiny padding row: the first tokens of a sample, the last 4 marked trained, at advantage 0


def tiny_pad(sample: dict) -> dict:
    """A padding row that costs almost nothing to forward: the sample cut to PAD_TOKENS tokens (every per-token field
    alike), advantage 0, no metrics (so padding does not count twice in the logged rewards). A spawn swarm's teams
    differ in size, so most of an update's fixed row slots are padding."""
    n = min(PAD_TOKENS, len(sample["input_ids"]))
    out = {**sample, "advantage": 0.0, "metrics": {}}
    for k in ("input_ids", "completion_mask", "old_log_probs", "sampling_mask", "sampler_ids", "sampler_log_probs"):
        v = sample.get(k)
        if v is not None and hasattr(v, "__len__") and len(v) == len(sample["input_ids"]):
            out[k] = v[:n]
    mask = np.array(out["completion_mask"], copy=True)
    mask[max(1, n - 4):] = 1
    out["completion_mask"] = mask
    return out


class SingletonBatcher(s3_train.TeamBatcher):
    """`TeamBatcher` (exactly `groups` x `group_size` teams per update) with one agent row per sample: no packing and
    no shared-prefix tree, so each row is one plain sequence. Qwen3.5's linear-attention layers carry state across
    samples packed in one row; a row holding one sample is exact. An update with fewer samples than micro-batches is
    padded with copies at advantage 0 (no gradient); extra samples are dropped and counted."""

    tiny_pads = False  # set for spawn swarms (see tiny_pad)

    def pack(self, samples: list[dict]) -> list[list[TreeRow]]:
        batches = []
        for i in range(0, len(samples), self.num_processes):
            chunk = samples[i : i + self.num_processes]
            rows = []
            for s in chunk:
                r = TreeRow()
                r.add(s)
                rows.append(r)
            while len(rows) < self.num_processes:
                r = TreeRow()
                r.add(tiny_pad(chunk[-1]) if self.tiny_pads else {**chunk[-1], "advantage": 0.0})
                rows.append(r)
            batches.append(rows)
        dropped = sum(len(b) for b in batches[self.micro_batches:])
        if dropped:
            s3_train.logger.warning(f"{dropped} agent rows did not fit in {self.micro_batches} micro-batches; dropped")
        self.metrics["team/overflow_samples"].append(float(dropped))
        batches = batches[: self.micro_batches]
        pad = 0
        while len(batches) < self.micro_batches:
            src = batches[len(batches) % max(1, len(batches))] if batches else None
            if src is None:
                raise RuntimeError("an update with no samples")
            rows = []
            for r0 in src:
                r = TreeRow()
                r.add(tiny_pad(r0.samples[0]) if self.tiny_pads else {**r0.samples[0], "advantage": 0.0})
                rows.append(r)
            batches.append(rows)
            pad += 1
        self.metrics["team/padded_microbatches"].append(float(pad))
        return batches


def loo_advantages(rids, sequences, team_tokens, info) -> list[float]:
    """Every training row's leave-one-out credit z(D_i) / |T_g| in TRL's row order: D_i standardised over all agents
    of the group, divided by the team's trained tokens (the team advantage's Eq. 3 scaling)."""
    pool = [d for rid in rids if rid in info for d in info[rid]["agent_loo"]]
    mean, std = (float(np.mean(pool)), float(np.std(pool))) if pool else (0.0, 0.0)
    out = []
    for rid, seqs, tokens in zip(rids, sequences, team_tokens, strict=True):
        for seq in seqs:
            entry, adv = info.get(rid), 0.0
            if entry is not None and std > 0 and tokens > 0:
                agent = next((k for k, p in enumerate(entry["prompts"]) if list(seq.input_ids[: len(p)]) == p), None)
                if agent is None:
                    raise RuntimeError("a training row matches no agent's opening prompt")
                adv = (entry["agent_loo"][agent] - mean) / (std + 1e-8) / tokens
            out.append(adv)
    return out


from transformers import TrainerCallback  # noqa: E402


class StopFile(TrainerCallback):
    """Early stopping from outside: when `path` exists (the checkpoint follower's verdict), save and end."""

    def __init__(self, path: str):
        self.path = path

    def on_step_end(self, args, state, control, **kwargs):
        if self.path and os.path.exists(self.path):
            s3_train.logger.warning("stop file %s found at step %d: saving and ending", self.path, state.global_step)
            control.should_save = True
            control.should_training_stop = True
        return control


class StepOffset(TrainerCallback):
    """A run resumed inside its Job after vLLM died (run.py) starts a fresh trainer at step 0: rename each saved
    checkpoint-k to checkpoint-(k + offset) right after the save, so the run's checkpoints keep one global numbering
    (followers and Phase C read train/checkpoint-N) and nothing earlier is overwritten."""

    def __init__(self, offset: int, output: str):
        self.offset, self.output = offset, output

    def on_save(self, args, state, control, **kwargs):
        if self.offset and state.is_world_process_zero:
            src = Path(self.output) / f"checkpoint-{state.global_step}"
            dst = Path(self.output) / f"checkpoint-{state.global_step + self.offset}"
            if src.exists() and not dst.exists():
                src.rename(dst)
        return control


class WideSecTrainer(s3_train.TeamTrainer):
    loop_cls = WideSecRolloutLoop

    def _sync_weight(self, *args, **kwargs):
        """No weight push after the last update: nothing samples from it, and a push that hung on vLLM at the end of
        a run killed the job before the final checkpoint was saved."""
        if self.state.max_steps and self.state.global_step >= self.state.max_steps:
            return None
        return super()._sync_weight(*args, **kwargs)


    def get_train_dataloader(self):
        if not getattr(self.args, "single_sample_rows", False):
            return super().get_train_dataloader()
        if self.args.teams_per_update % self.args.num_generations:
            raise ValueError("teams_per_update must be a multiple of num_generations")

        def batcher(dataset, num_processes, token_budget, metrics):
            b = SingletonBatcher(dataset, num_processes, token_budget, metrics,
                                 groups=self.args.teams_per_update // self.args.num_generations,
                                 group_size=self.args.num_generations,
                                 micro_batches=self.args.gradient_accumulation_steps)
            b.tiny_pads = self.args.team_design == "spawn" or self.args.fold_at > 0  # variable rows per team
            return b

        async_grpo.TokenBudgetBatcher = batcher
        try:
            loader = super(s3_train.TeamTrainer, self).get_train_dataloader()
        finally:
            async_grpo.TokenBudgetBatcher = TokenBudgetBatcher
        dataset = getattr(self, "_rollout_dataset", None)
        if dataset is not None:
            dataset.lookahead_tokens = max(self.args.max_staleness, 1) * self.args.teams_per_update * 40_000
            self.rollout_worker.token_allowance.value = dataset.consumed_tokens + dataset.lookahead_tokens
        return loader


def is_qwen35(model: str) -> bool:
    """Qwen3.5 (linear-attention layers whose state leaks across packed samples), by name or, for a checkpoint
    directory whose path does not say so, by its config's model_type."""
    if "qwen3.5" in model.lower() or "qwen3_5" in model.lower():
        return True
    cfg = Path(model) / "config.json"
    if cfg.exists():
        c = json.loads(cfg.read_text())
        return "qwen3_5" in str(c.get("model_type", "")) or "qwen3_5" in str((c.get("text_config") or {}).get("model_type", ""))
    return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=s3_train.MODES, default="team")
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--agents", type=int, default=4)
    ap.add_argument("--env-url", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--tasks", required=True, help="the split's task file (ids only are read)")
    ap.add_argument("--vllm-url", default=os.environ.get("VLLM_URL", "http://127.0.0.1:8000"))
    ap.add_argument("--teams-per-update", type=int, default=64, help="whole teams per update (8 attempts x 8 tasks)")
    ap.add_argument("--updates", type=int, default=100)
    ap.add_argument("--packing", action=argparse.BooleanOptionalAction, default=None,
                    help="pack several agent rows per micro-batch (default: off for Qwen3.5, whose linear-attention "
                         "state leaks across packed samples; read from the checkpoint's config, not its path)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--run-name")
    ap.add_argument("--concurrent-teams", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--max-tool-calls", type=int, default=40, help="per agent")
    ap.add_argument("--context", type=int, default=32768, help="tokens per agent")
    ap.add_argument("--save-steps", type=int, default=10)
    ap.add_argument("--prompt", default="base", help="team instructions variant (widesec.agents.PROMPTS)")
    ap.add_argument("--collab-weight", type=float, default=0.0, help="bonus = weight x team F1 x balance")
    ap.add_argument("--epsilon", type=float, default=0.2, help="PPO ratio clip, low side")
    ap.add_argument("--epsilon-high", type=float, default=0.28, help="PPO ratio clip, high side")
    ap.add_argument("--max-staleness", type=int, default=1, help="updates a rollout may lag the trainer")
    ap.add_argument("--design", default="", help="swarm design (widesec.agents.DESIGNS); sets --agents")
    ap.add_argument("--loo-weight", type=float, default=0.0, help="per-agent leave-one-out credit weight")
    ap.add_argument("--critical-path-weight", type=float, default=0.0, help="spawn swarms: speed penalty weight")
    ap.add_argument("--spawn-cost-weight", type=float, default=0.0, help="spawn swarms: cost per extra agent weight")
    ap.add_argument("--alloc-weight", type=float, default=0.0, help="spawn swarms: allocation bonus weight")
    ap.add_argument("--discovery-weight", type=float, default=0.0, help="spawn swarms: company-discovery bonus weight")
    ap.add_argument("--overlap-weight", type=float, default=0.0, help="duplicate-reading penalty weight")
    ap.add_argument("--adherence-weight", type=float, default=0.0, help="lead + workers: followed-assignment bonus")
    ap.add_argument("--max-agents-per-team", type=int, default=0,
                    help="rows per team for the update's micro-batches (spawn swarms grow; default: the design's size)")
    ap.add_argument("--fold-at", type=float, default=0.0,
                    help="fold old tool results once an agent's context passes this share, as the benchmark runner "
                         "does at 0.8 (0: the context only grows)")
    ap.add_argument("--row-slots", type=float, default=0.0,
                    help="training rows per agent slot in an update (folds add rows; unused slots are 32-token pads); "
                         "default 2 with folding, else 1")
    ap.add_argument("--dp-size", type=int, default=1, help="vLLM data-parallel engines behind --vllm-url")
    ap.add_argument("--stop-file", default="", help="end (after saving) once this file exists")
    ap.add_argument("--step-offset", type=int, default=0,
                    help="updates already done before this (in-Job) resume: checkpoints are numbered from it and the "
                         "task order continues where the earlier attempt left off")
    ap.add_argument("--group-size", type=int, default=8, help="attempts per task (the GRPO group); teams per update "
                                                             "must be a multiple")
    ap.add_argument("--report-to", default="trackio")
    a = ap.parse_args()
    if a.teams_per_update % a.group_size:
        raise SystemExit(f"--teams-per-update {a.teams_per_update} is not a multiple of --group-size {a.group_size}")
    if a.design:
        from widesec.agents import DESIGNS

        a.agents = DESIGNS[a.design].n
        if DESIGNS[a.design].roles == "spawn":
            from widesec.env import SPAWN_MAX_AGENTS

            a.agents = a.max_agents_per_team or SPAWN_MAX_AGENTS
    no_packing = (not a.packing) if a.packing is not None else is_qwen35(a.model)
    if is_qwen35(a.model) and not no_packing and a.packing is not True:
        raise SystemExit("refusing to pack Qwen3.5 rows (linear-attention state leaks across packed samples)")
    print(f"batching: {'one agent row per micro-batch' if no_packing else 'packed rows'} (model {a.model})", flush=True)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    ids = [json.loads(l)["id"] for l in open(a.tasks)]
    random.Random(0).shuffle(ids)
    if a.step_offset:  # continue the task order instead of replaying the tasks the earlier attempt trained on
        k = (a.step_offset * a.teams_per_update // max(1, a.group_size)) % len(ids)
        ids = ids[k:] + ids[:k]
    rows = [{"prompt": [{"role": "user", "content": f"task:{t}"}]} for t in ids]
    slots = a.row_slots or (2.0 if a.fold_at else 1.0)
    rows_per_update = int(round(a.teams_per_update * a.agents * slots))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))  # data-parallel trainer processes (torch.distributed.run)
    from datasets import Dataset

    config = WideSecConfig(
        output_dir=str(out), run_name=a.run_name or out.name, team_agents=a.agents, team_mode=a.mode,
        env_url=a.env_url, env_split=a.split, episodes_path=str(out / "episodes.jsonl"),
        agent_max_tool_calls=a.max_tool_calls, agent_context=a.context,
        num_generations=a.group_size, max_completion_length=2048,
        token_budget=max(40960, a.context + 4096),
        per_device_train_batch_size=1,
        # one agent row per micro-batch per process: the update's rows are spread over the data-parallel trainers
        gradient_accumulation_steps=(-(-rows_per_update // world_size) if no_packing
                                     else max(1, round(a.teams_per_update / 0.8 / world_size))),
        teams_per_update=a.teams_per_update, team_batching=True, single_sample_rows=no_packing,
        max_steps=a.updates, learning_rate=a.lr, lr_scheduler_type="constant", warmup_steps=0, weight_decay=0.0,
        max_grad_norm=1.0, epsilon=a.epsilon, epsilon_high=a.epsilon_high, team_prompt=a.prompt,
        collab_weight=a.collab_weight, team_design=a.design, loo_weight=a.loo_weight,
        critical_path_weight=a.critical_path_weight, spawn_cost_weight=a.spawn_cost_weight,
        alloc_weight=a.alloc_weight, discovery_weight=a.discovery_weight,
        overlap_weight=a.overlap_weight,
        adherence_weight=a.adherence_weight,
        vllm_importance_sampling_clip_min=0.2, vllm_importance_sampling_clip_max=5.0, score_centering=False,
        max_staleness=a.max_staleness, max_concurrent_rollouts=a.concurrent_teams, vllm_server_base_url=a.vllm_url,
        bf16=True, gradient_checkpointing=True, logging_steps=1, save_strategy="steps", save_steps=a.save_steps,
        save_total_limit=None, save_only_model=True, report_to=a.report_to, project="swarm-rl-widesec", trackio_static_space_id=False,
        log_completions=True, num_completions_to_print=1, rollout_worker_timeout=3600.0, seed=0,
        fold_at=a.fold_at, dp_size=a.dp_size,
        # rank 0 gathers a whole update of rollouts before the first broadcast: 256 teams took over NCCL's 30 min
        ddp_timeout=7200,
    )
    trainer = WideSecTrainer(model=a.model, args=config, train_dataset=Dataset.from_list(rows), reward_funcs=[])
    if a.stop_file:
        trainer.add_callback(StopFile(a.stop_file))
    if a.step_offset:
        trainer.add_callback(StepOffset(a.step_offset, str(out)))
    trainer.train()
    trainer.end()


if __name__ == "__main__":
    main()
