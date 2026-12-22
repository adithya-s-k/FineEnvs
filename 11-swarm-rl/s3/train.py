"""s3 information aggregation (arXiv 2611.08615) with TRL's AsyncGRPOTrainer: the team learner and its two controls.

Ported from TRL's `examples/async_grpo_s3_aggregation` (huggingface/trl#8424, the harness is vendored in `harness/`).
One TRL rollout is one whole team episode; each agent's sampled turns chain into one training row. `--mode` picks the
learner, following the paper's Appendix C:

- `team` (s3): one team reward R_g (Eq. 1), group-standardized over the G = 8 teams of a problem (Eq. 2), on every
  token of every member; loss = mean over the update's teams of per-team token means (Eq. 3).
- `individual` (s3: individual reward): agent i's reward is its own success s_i times Eq. 1's token-cost factor,
  standardized over all G*N = 32 agents of the problem. Collection, batching and team weighting are unchanged.
- `sft` (s3: online SFT): Eq. 9, a successful-team cross-entropy with weight 1[team succeeds] and no baseline.

What differs from TRL's example (all toward the paper):
- Groups whose teams all score the same are kept with advantage 0 and count toward the update's teams |B| (App. C);
  TRL drops them and collects more. TRL's drop is bypassed with a sub-1e-6 random offset on each rollout's reported
  reward; advantages are computed from the true rewards, kept per rollout id.
- Every update holds exactly `--teams-per-update` teams, the paper's 256 (32 problems x 8 attempts), through
  `TeamBatcher`. TRL's token-budget batching fills a fixed number of micro-batches instead, so its team count grows as
  teams get shorter (`--token-batching` keeps it; our first runs used it and drifted from 250 to 960 teams).
- Each team's requests go to one vLLM data-parallel engine (`X-data-parallel-rank`, least-loaded engine at team
  start), so its agents' growing prompts stay in that engine's prefix cache.
- Every episode is appended to <output>/episodes.jsonl (the harness summary: answers, messages, reads, tokens).

Known deviations, as in TRL's example: no KL penalty (coefficient and reference not published); for `sft` the loss
keeps TRL's importance ratio rho = pi/mu (about 1.00 with at most 4 updates of lag) where Eq. 9 has none.
"""

import argparse
import itertools
import json
import logging
import os
import random
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import aiohttp
import numpy as np
from datasets import Dataset
from harness import DP_RANK, Chat, Settings, run_team
from harness.task import team_reward

import trl.trainer.async_grpo_trainer as async_grpo
from trl import AsyncGRPOConfig, AsyncGRPOTrainer
from trl.trainer.async_grpo_trainer import AsyncRolloutLoop, Rollout, TokenBudgetBatcher, TreeRow, TurnRecord


logger = logging.getLogger(__name__)
MODES = ("team", "individual", "sft")
JITTER = 1e-6  # below any real reward difference: Eq. 1 moves in steps of 0.25 / (N L) ~ 7e-6 at N=4


@dataclass
class TeamConfig(AsyncGRPOConfig):
    team_agents: int = field(default=4, metadata={"help": "agents per team (N)"})
    team_work_tokens: int = field(default=8192, metadata={"help": "per-agent work-phase token allowance"})
    team_final_tokens: int = field(default=1024, metadata={"help": "per-agent final-answer token allowance"})
    team_mode: str = field(default="team", metadata={"help": "team, individual or sft"})
    keep_uniform_groups: bool = field(default=True, metadata={"help": "keep equal-reward groups at advantage 0"})
    dp_size: int = field(default=1, metadata={"help": "vLLM data-parallel engines to spread teams over"})
    episodes_path: str | None = field(default=None, metadata={"help": "append each episode summary here"})
    teams_per_update: int = field(default=256, metadata={"help": "|B|: whole teams in every update (team batching)"})
    team_batching: bool = field(default=True, metadata={"help": "exactly teams_per_update teams per update; "
                                                         "False keeps TRL's token-budget batching"})


class TeamBatcher(TokenBudgetBatcher):
    """Every update holds exactly `groups` whole problem groups (G teams each, so |B| = groups * G teams), packed into
    exactly `micro_batches` micro-batches of at most `token_budget` tokens per row.

    TRL's `TokenBudgetBatcher` fills a fixed number of token-budget micro-batches, so the team count per update grows
    as teams get shorter (about 250 to 960 in our first runs). A group's samples reach the queue together, so an
    update closes when the first sample of one group too many arrives, which is then held for the next update.
    Micro-batches are packed as TRL packs them, then the fullest is split in two until there are `micro_batches`
    (the Trainer's gradient-accumulation count, which must stay fixed). Samples that do not fit are dropped and
    counted in `team/overflow_samples`; size `micro_batches` so that never happens.
    """

    def __init__(self, dataset, num_processes, token_budget, metrics, *, groups: int, group_size: int,
                 micro_batches: int):
        super().__init__(dataset, num_processes, token_budget, metrics)
        self.groups = groups
        self.group_size = group_size
        self.micro_batches = micro_batches

    def __iter__(self):
        source = iter(self.dataset)
        held = None
        while True:
            samples, groups = [], set()
            if held is not None:
                samples.append(held)
                groups.add(held["group_id"])
                held = None
            for sample in source:
                if len(sample["input_ids"]) > self.token_budget:
                    logger.warning(f"dropping a {len(sample['input_ids'])}-token sample over the token budget")
                    self.metrics["batch/dropped_oversize_count"].append(1.0)
                    continue
                if sample["group_id"] not in groups:
                    if len(groups) == self.groups:
                        held = sample
                        break
                    groups.add(sample["group_id"])
                samples.append(sample)
            yield from self.pack(samples)
            # let generation run at most `max_staleness` updates of this size ahead of training
            update_tokens = sum(len(s["input_ids"]) for s in samples)
            self.dataset.lookahead_tokens = max(self.dataset.max_staleness, 1) * update_tokens
            self.metrics["team/update_teams"].append(float(len(groups) * self.group_size))
            self.metrics["team/update_tokens"].append(float(update_tokens))

    def pack(self, samples: list[dict]) -> list[list[TreeRow]]:
        batches, rows = [], [TreeRow() for _ in range(self.num_processes)]
        for sample in samples:
            row = self._place(rows, sample)
            if row is None:
                batches.append(rows)
                rows = [TreeRow() for _ in range(self.num_processes)]
                row = self._place(rows, sample)
            row.add(sample)
        if all(row.samples for row in rows):
            batches.append(rows)
        elif any(row.samples for row in rows):  # fewer samples than ranks left over: hand them to the last batch
            leftovers = [s for row in rows for s in row.samples]
            batches = batches or [[TreeRow() for _ in range(self.num_processes)]]
            for sample in leftovers:
                self._force(batches, sample)
        self.metrics["team/update_microbatches_packed"].append(float(len(batches)))
        overflow = batches[self.micro_batches:]
        batches = batches[: self.micro_batches]
        dropped = sum(len(row.samples) for b in overflow for row in b)
        if dropped:
            logger.warning(f"{dropped} samples did not fit in {self.micro_batches} micro-batches and were dropped")
        self.metrics["team/overflow_samples"].append(float(dropped))
        while len(batches) < self.micro_batches:
            splittable = [b for b in batches if min(len(row.samples) for row in b) >= 2]
            if not splittable:
                raise RuntimeError(f"cannot split {len(samples)} samples into {self.micro_batches} micro-batches")
            fullest = max(splittable, key=lambda b: sum(len(row.tokens) for row in b))
            batches.remove(fullest)
            halves = ([TreeRow() for _ in range(self.num_processes)], [TreeRow() for _ in range(self.num_processes)])
            for i, row in enumerate(fullest):
                cut = len(row.samples) // 2
                for j, sample in enumerate(row.samples):
                    halves[j >= cut][i].add(sample)
            batches.extend(halves)
        return batches

    def _force(self, batches, sample):
        for rows in reversed(batches):
            row = min(rows, key=lambda r: r.load)
            if row.fits(sample, self.token_budget) or not row.samples:
                row.add(sample)
                return
        self.metrics["team/overflow_samples"].append(1.0)


def team_metrics(ep) -> dict[str, float]:
    """Per-episode team metrics (TRL's example), averaged over a logging step."""
    events = [e for st in ep.agents for e in st.events]
    sent = [e for e in events if e["kind"] == "message"]
    ends = [e["reason"] for e in events if e["kind"] == "work_end"]
    n = len(ep.agents)
    return {
        "team/success": float(ep.success),
        "team/reward": ep.reward,
        "team/tokens": float(ep.tokens),
        "team/final_tokens": float(sum(st.final_generated for st in ep.agents)),
        "team/messages": float(len(sent)),
        "team/broadcasts": float(sum(e["to"].lower() == "all" for e in sent)),
        "team/bad_recipients": float(sum(not e["ok"] for e in sent)),
        "team/reads": float(sum(e["kind"] == "read" for e in events)),
        "team/notifications": float(sum(e["kind"] == "notified" for e in events)),
        "team/silent_agent_frac": sum(not any(e["kind"] == "message" for e in st.events) for st in ep.agents) / n,
        "team/correct_agent_frac": sum(st.answer == ep.problem.target for st in ep.agents) / n,
        **{f"team/work_end_{r}_frac": ends.count(r) / n for r in ("answered", "idle", "allowance", "context")},
    }


class TeamRolloutLoop(AsyncRolloutLoop):
    """Rollouts are `harness.run_team` episodes; advantages per `--mode` (see the module docstring)."""

    async def setup(self) -> None:
        c = self.config
        if c.team_mode not in MODES:
            raise ValueError(f"team_mode must be one of {MODES}")
        if self.sampling_replay:
            raise ValueError("the team harness keeps no sampling masks: use top_p=1.0 and top_k=0")
        if c.team_final_tokens > c.max_completion_length:
            raise ValueError("team_final_tokens must fit in one request of max_completion_length tokens")
        self._settings = Settings(
            work_tokens=c.team_work_tokens,
            final_tokens=c.team_final_tokens,
            chunk=c.max_completion_length,
            individual=c.team_mode == "individual",
        )
        kwargs = {"enable_thinking": self._settings.enable_thinking, **self.chat_template_kwargs}
        self._chat = Chat(self.tokenizer, chat_template=self.chat_template, **kwargs)
        self._rng = random.Random(os.getpid())
        self._info: dict[str, dict] = {}  # rollout id -> true reward, success, per-agent prompts and rewards
        self._engine_load = [0] * max(1, c.dp_size)
        self._episodes = open(c.episodes_path, "a") if c.episodes_path else None  # noqa: SIM115
        # every agent of every team can have a request in flight: size the HTTP pool for all of them, not one per team
        self.session = self._team_session = aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(limit=c.max_concurrent_rollouts * c.team_agents + 1),
            timeout=self.session.timeout,
        )

    async def close(self) -> None:
        await self._team_session.close()
        if self._episodes is not None:
            self._episodes.close()

    async def _post(self, path: str, payload: dict, timeout: float, max_retries: int = 3) -> dict:
        """TRL's `_post`, plus the team's vLLM engine (`X-data-parallel-rank`) on sampling requests."""
        rank = DP_RANK.get()
        if rank is None or path != "/v1/completions":
            return await super()._post(path, payload, timeout, max_retries)
        client_timeout = aiohttp.ClientTimeout(total=timeout)
        headers = {"X-data-parallel-rank": str(rank)}

        async def _do_post():
            url = f"{self.vllm_server_url}{path}"
            async with self.session.post(url, json=payload, timeout=client_timeout, headers=headers) as response:
                if response.status >= 400:
                    raise aiohttp.ClientResponseError(
                        response.request_info, response.history, status=response.status, message=await response.text()
                    )
                content = await response.json()
                return content if content else {}

        return await self._retry(_do_post, label=f"POST {path}", max_attempts=max_retries)

    async def generate(self, prompt_ids, max_tokens):
        """The harness's sampler: one `generate_one_turn` of up to `max_completion_length` tokens."""
        turn = await self.generate_one_turn(prompt_ids)
        ids, lps = list(turn.output_ids), list(turn.output_log_probs)
        cut = len(ids) > max_tokens
        ids, lps = ids[:max_tokens], lps[:max_tokens]
        stopped = not cut and (len(ids) < self.config.max_completion_length or ids[-1] in self.eos_token_ids)
        return ids, lps, "stop" if stopped else "length"

    async def generate_one(self, prompt, tools, group_id: int = 0) -> Rollout:
        c = self.config
        problem = int(prompt[-1]["content"].split("problem:", 1)[1])
        n = c.team_agents
        rank = None
        if c.dp_size > 1:
            rank = min(range(c.dp_size), key=lambda r: (self._engine_load[r], self._rng.random()))
            self._engine_load[rank] += 1
        token = DP_RANK.set(rank)
        try:
            ep = await run_team(self, self._chat, problem, self._rng.randrange(1 << 31), n, self._settings)
        except Exception as e:  # an infrastructure failure: return it unscored, so it gives no rows
            logger.warning("team episode for problem %d failed: %s: %s", problem, type(e).__name__, e)
            self._push_metrics({"team/episode_errors": 1.0})
            return Rollout(
                completion=[{"role": "assistant", "content": f"error {type(e).__name__}"}],
                completion_ids=[],
                turns=[],
                reward=None,
            )
        finally:
            DP_RANK.reset(token)
            if rank is not None:
                self._engine_load[rank] -= 1
        turns = []
        for st in ep.agents:
            i = 0
            for sampled, run in itertools.groupby(st.mask):
                k = len(list(run))
                if sampled:
                    turns.append(
                        TurnRecord(
                            prompt_ids=st.tokens[:i],
                            output_ids=st.tokens[i : i + k],
                            output_log_probs=st.logprobs[i : i + k],
                        )
                    )
                i += k
        completion_ids = [x for tr in turns for x in tr.output_ids]
        allowance = self._settings.allowance
        agent_rewards = [  # the individual control's s_i times Eq. 1's cost factor, over the agent's own tokens
            team_reward(st.answer == ep.problem.target, st.work_generated + st.final_generated, 1, allowance)
            for st in ep.agents
        ]
        rid = uuid.uuid4().hex
        self._info[rid] = {
            "reward": ep.reward,
            "success": float(ep.success),
            "prompts": [st.tokens[: st.prompt_len] for st in ep.agents],
            "agent_rewards": agent_rewards,
        }
        self._push_metrics(
            {**team_metrics(ep), "team/individual_reward": float(np.mean(agent_rewards)), "team/dp_rank": rank or 0}
        )
        if self._episodes is not None:
            row = {"mode": c.team_mode, "model_version": self.model_version, **ep.summary()}
            self._episodes.write(json.dumps(row) + "\n")
            self._episodes.flush()
        summary = [
            f"problem {problem} seed {ep.problem.seed} target {ep.problem.target} success {ep.success} "
            f"reward {ep.reward:.3f}"
        ]
        summary += [
            f"{st.name}: {st.work_generated}+{st.final_generated} tok, "
            f"{sum(e['kind'] == 'message' for e in st.events)} msgs, answer {st.answer}"
            for st in ep.agents
        ]
        reported = ep.reward + (self._rng.random() * JITTER if c.keep_uniform_groups else 0.0)
        return Rollout(
            completion=[{"role": "assistant", "content": "\n".join(summary)}],
            completion_ids=completion_ids,
            turns=turns,
            reward=reported,
            rollout_id=rid,
        )

    # ---- advantages ------------------------------------------------------------------------------------------------
    def _rollout_ids(self, group) -> list[str | None]:
        return [seqs[0].rollout_id if seqs else None for seqs in group.completions_sequences]

    def compute_advantages(self, group):
        """One advantage per team (for `individual`, a placeholder replaced per row in `_score_group`), already
        divided by the team's trained tokens |T_g|: Eq. 3's per-team token mean. `TeamTrainer` turns the rest of TRL's
        normalization into the mean over the update's teams."""
        c = self.config
        infos = [self._info.get(rid) if rid else None for rid in self._rollout_ids(group)]
        scored = np.array([i is not None and not np.isnan(r) for i, r in zip(infos, group.rewards)], dtype=bool)
        advantages = np.zeros(len(infos))
        if c.team_mode == "sft":
            advantages[scored] = [infos[k]["success"] for k in np.flatnonzero(scored)]
        elif c.team_mode == "team":
            r = np.array([infos[k]["reward"] for k in np.flatnonzero(scored)])
            if len(r) and r.std() > 0:
                advantages[scored] = (r - r.mean()) / (r.std() + 1e-8)
        tokens = np.array([len(ids) for ids in group.completions_ids], dtype=float)
        ok = scored & (tokens > 0)
        advantages[ok] /= tokens[ok]
        return advantages

    async def _score_group(self, group):
        """TRL's scoring; for `individual`, each row then gets its own agent's advantage, standardized over all the
        group's agents and divided by its team's trained tokens."""
        rids = self._rollout_ids(group)
        try:
            samples = await super()._score_group(group)
            if self.config.team_mode == "individual" and samples:
                advantages = individual_advantages(
                    rids, group.completions_sequences, [len(ids) for ids in group.completions_ids], self._info
                )
                if len(advantages) != len(samples):
                    raise RuntimeError(f"{len(samples)} rows for {len(advantages)} training sequences")
                for sample, adv in zip(samples, advantages, strict=True):
                    sample.advantage = adv
            return samples
        finally:
            for rid in rids:
                self._info.pop(rid, None)


def individual_advantages(rids, sequences, team_tokens, info) -> list[float]:
    """The individual-reward control's advantage of every training row of a group, in TRL's row order (rollouts in
    order, each rollout's sequences in order): the row's agent reward standardized over all the group's agents (G*N),
    divided by its team's trained tokens. A row belongs to the agent whose opening prompt it starts with."""
    pool = [r for rid in rids if rid in info for r in info[rid]["agent_rewards"]]
    mean, std = (float(np.mean(pool)), float(np.std(pool))) if pool else (0.0, 0.0)
    out = []
    for rid, seqs, tokens in zip(rids, sequences, team_tokens, strict=True):
        for seq in seqs:
            entry, adv = info.get(rid), 0.0
            if entry is not None and std > 0 and tokens > 0:
                agent = next((a for a, p in enumerate(entry["prompts"]) if list(seq.input_ids[: len(p)]) == p), None)
                if agent is None:
                    raise RuntimeError("a training row matches no agent's opening prompt")
                adv = (entry["agent_rewards"][agent] - mean) / (std + 1e-8) / tokens
            out.append(adv)
    return out


class TeamTrainer(AsyncGRPOTrainer):
    """Eq. 3 (and Eq. 9 for `sft`) however teams are packed into micro-batches; see TRL's example. With team batching
    (the default) every update holds exactly `teams_per_update` teams (`TeamBatcher`); with TRL's token-budget
    batching the count is estimated as the update's rows over `team_agents`."""

    loop_cls = TeamRolloutLoop

    def get_train_dataloader(self):
        if not self.args.team_batching:
            return super().get_train_dataloader()
        if self.args.teams_per_update % self.args.num_generations:
            raise ValueError("teams_per_update must be a multiple of num_generations")

        def batcher(dataset, num_processes, token_budget, metrics):
            return TeamBatcher(dataset, num_processes, token_budget, metrics,
                               groups=self.args.teams_per_update // self.args.num_generations,
                               group_size=self.args.num_generations,
                               micro_batches=self.args.gradient_accumulation_steps)

        async_grpo.TokenBudgetBatcher = batcher  # get_train_dataloader looks the batcher up by module name
        try:
            loader = super().get_train_dataloader()
        finally:
            async_grpo.TokenBudgetBatcher = TokenBudgetBatcher
        dataset = getattr(self, "_rollout_dataset", None)
        if dataset is not None:  # TRL sizes the lookahead for full micro-batches; start from ~20k tokens a team
            dataset.lookahead_tokens = max(self.args.max_staleness, 1) * self.args.teams_per_update * 20_000
            self.rollout_worker.token_allowance.value = dataset.consumed_tokens + dataset.lookahead_tokens
        return loader

    def get_batch_samples(self, epoch_iterator, num_batches, device):
        batch_samples, num_items_in_batch = super().get_batch_samples(epoch_iterator, num_batches, device)
        if self.args.team_batching:
            self._update_teams = float(self.args.teams_per_update)
        else:
            rows = sum(round(float(b["global_n_forward_tokens"][0] / b["mean_seq_len"][0])) for b in batch_samples)
            self._update_teams = max(rows, 1) / self.args.team_agents
            self._metrics["train"]["team/update_teams"].append(self._update_teams)
        return batch_samples, num_items_in_batch

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        scale = inputs["global_n_tokens"][0] * self.current_gradient_accumulation_steps / self._update_teams
        inputs = {**inputs, "advantages": inputs["advantages"] * scale}
        return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=MODES, default="team")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--agents", type=int, default=4)
    ap.add_argument("--teams-per-update", type=int, default=256, help="|B|, a multiple of 8 (G)")
    ap.add_argument("--micro-batches", type=int,
                    help="40,960-token micro-batches per update (default 1.25 per team: room for 51k tokens a team)")
    ap.add_argument("--token-batching", action="store_true",
                    help="TRL's token-budget batching instead: a fixed number of full micro-batches, so |B| drifts")
    ap.add_argument("--teams-per-microbatch", type=float, default=2.4,
                    help="with --token-batching: teams in a 40,960-token micro-batch, to size the update")
    ap.add_argument("--updates", type=int, default=200)
    ap.add_argument("--problems", type=int, default=8192, help="training problem ids 0..problems-1")
    ap.add_argument("--vllm-url", default=os.environ.get("VLLM_URL", "http://127.0.0.1:8000"))
    ap.add_argument("--dp-size", type=int, default=1, help="vLLM data-parallel engines behind --vllm-url")
    ap.add_argument("--output", required=True, help="checkpoints (the trainer's output_dir)")
    ap.add_argument("--log-dir", help="episodes.jsonl goes here (default: --output)")
    ap.add_argument("--run-name")
    ap.add_argument("--concurrent-teams", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-7)
    ap.add_argument("--save-steps", type=int, default=10)
    ap.add_argument("--report-to", default="trackio")
    ap.add_argument("--trackio-space-id")
    ap.add_argument("--trackio-bucket")
    ap.add_argument("--resume", action="store_true", help="continue from the latest checkpoint in --output")
    ap.add_argument("--drop-uniform-groups", action="store_true", help="TRL's default instead of the paper's")
    a = ap.parse_args()
    output = Path(a.output)
    output.mkdir(parents=True, exist_ok=True)
    rows = [{"prompt": [{"role": "user", "content": f"problem:{i}"}]} for i in range(a.problems)]
    config = TeamConfig(
        output_dir=str(output),
        run_name=a.run_name or output.name,
        team_agents=a.agents,
        team_mode=a.mode,
        keep_uniform_groups=not a.drop_uniform_groups,
        dp_size=a.dp_size,
        episodes_path=str(Path(a.log_dir or output) / "episodes.jsonl"),
        num_generations=8,  # G team attempts per problem
        max_completion_length=1024,  # tokens per generation request: the harness's chunk between notifications
        token_budget=40960,
        teams_per_update=a.teams_per_update,
        team_batching=not a.token_batching,
        gradient_accumulation_steps=a.micro_batches or max(1, round(
            a.teams_per_update / (a.teams_per_microbatch if a.token_batching else 0.8))),
        max_steps=a.updates,
        learning_rate=a.lr,
        lr_scheduler_type="constant",
        warmup_steps=0,
        weight_decay=0.0,
        max_grad_norm=1.0,
        epsilon=1.0,
        epsilon_high=1e9,  # no PPO clipping: the term is m * rho * A
        vllm_importance_sampling_clip_min=0.2,
        vllm_importance_sampling_clip_max=5.0,
        score_centering=False,
        max_staleness=4,
        max_concurrent_rollouts=a.concurrent_teams,
        vllm_server_base_url=a.vllm_url,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=1,
        save_strategy="steps",
        save_steps=a.save_steps,
        save_total_limit=1,
        report_to=a.report_to,
        project="swarm-rl-s3",
        trackio_space_id=a.trackio_space_id,
        trackio_bucket_id=a.trackio_bucket,
        trackio_static_space_id=False,
        log_completions=True,
        num_completions_to_print=1,
        rollout_worker_timeout=1800.0,
        seed=0,
    )
    trainer = TeamTrainer(model=a.model, args=config, train_dataset=Dataset.from_list(rows), reward_funcs=[])
    trainer.train(resume_from_checkpoint=True if a.resume else None)
    trainer.end()


if __name__ == "__main__":
    main()
