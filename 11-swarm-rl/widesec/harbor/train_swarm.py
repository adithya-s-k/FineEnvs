# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Wide SEC swarm RL with the OpenEnv-only trainer's learner and the Harbor swarm path's rollouts.

Everything about learning is `widesec.train.train` unchanged (its `main()`, batching, team advantages, leave-one-out
credit, collaboration bonus, episode log). Only `generate_one` changes: a team episode is a Harbor team rollout
(`run_team_rollout`: tool-loop members through the capture proxy, `WideSecWorld`, the snapshot verifier in a
sandbox) instead of `team_rollout.run_team` with token agents over the OpenEnv server. So a curve from this script
and one from `widesec.train.train` with the same arguments differ only in the rollout path.

    WIDESEC_DB=... SWARM_TASKS=tasks/ SWARM_SANDBOX=hf-sandbox \\
        python train_swarm.py --model Qwen/Qwen3.5-4B --env-url unused --vllm-url http://127.0.0.1:8000 \\
        --split train_easy_medium --tasks train_easy_medium.jsonl --design team3 --prompt rule_tips2 ...
"""

from __future__ import annotations

import dataclasses
import json
import os
import sys
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
WIDESEC = Path(os.environ.get("WIDESEC_SRC") or HERE.parent)  # 11-swarm-rl/widesec (this folder's parent)
sys.path[:0] = [str(WIDESEC), str(WIDESEC / "openenv"), str(HERE)]

import widesec.train.train as T  # noqa: E402  (puts the s3 trainer on sys.path itself)
from trl.trainer.async_grpo_trainer import Rollout, TurnRecord  # noqa: E402

from openenv.harbor.swarm.rollout import run_team_rollout  # noqa: E402
from openenv.harbor.swarm.trl import member_turns  # noqa: E402
from teams import widesec_team  # noqa: E402

TASKS = Path(os.environ.get("SWARM_TASKS", "tasks"))
SANDBOX = os.environ.get("SWARM_SANDBOX", "hf-sandbox")
HAS_MASK = "output_mask" in {f.name for f in dataclasses.fields(TurnRecord)}


class HarborWideSecLoop(T.WideSecRolloutLoop):
    async def setup(self) -> None:
        await super().setup()
        from openenv.core.harness.capture import CaptureServer
        from openenv.harbor.swarm.rollout import _free_port

        c = self.config
        design = c.team_design or f"team{c.team_agents}"
        self._team = widesec_team(design, prompt=c.team_prompt, max_tool_calls=c.agent_max_tool_calls,
                                  max_tokens=c.agent_turn_tokens, context=c.agent_context)
        self._served = os.environ["SWARM_SERVED_NAME"]  # the name vLLM serves the policy under
        self._llm = self.vllm_server_url.rstrip("/") + "/v1"
        self._capture = CaptureServer(llm_url=self._llm, model=self._served, port=_free_port())
        self._capture.start()

    async def close(self) -> None:
        self._capture.stop()
        await super().close()

    async def generate_one(self, prompt, tools, group_id: int = 0) -> Rollout:
        c = self.config
        task_id = prompt[-1]["content"].split("task:", 1)[1].strip()
        res = await run_team_rollout(TASKS / task_id, team=self._team, capture=self._capture, llm_url=self._llm,
                                     model=self._served, sandbox=SANDBOX, purpose="train",
                                     sampling={"temperature": c.temperature}, trials_dir="/tmp/swarm-trials")
        if not res.ok or res.reward is None:
            T.s3_train.logger.warning("team episode for %s failed: %s", task_id, res.error)
            self._push_metrics({"team/episode_errors": 1.0})
            return Rollout(completion=[{"role": "assistant", "content": f"error {res.error}"}], completion_ids=[],
                           turns=[], reward=None)
        r = res.rewards
        members = sorted(res.trainable_members, key=lambda m: int(m.name.removeprefix("agent")))
        f1, balance = r.get("f1", 0.0), r.get("balance", 0.0)
        reward = res.reward
        collab = c.collab_weight * f1 * balance if len(res.members) > 1 else 0.0
        overlap_pen = -c.overlap_weight * f1 * r.get("overlap", 0.0) if len(res.members) > 1 else 0.0
        adherence_bonus = c.adherence_weight * f1 * r.get("adherence", 0.0)
        reward += collab + overlap_pen + adherence_bonus
        turns, prompts = [], []
        for m in members:  # member by member: TRL starts one training row per member
            records = member_turns(m)
            prompts.append(records[0].prompt_ids if records else [])
            for t in records:
                kw = {"prompt_ids": t.prompt_ids, "output_ids": t.output_ids, "output_log_probs": t.output_log_probs}
                if HAS_MASK and t.output_mask is not None:
                    kw["output_mask"] = t.output_mask
                turns.append(TurnRecord(**kw))
        rid = uuid.uuid4().hex
        self._info[rid] = {"reward": reward, "success": float(f1 >= c.sft_threshold), "prompts": prompts,
                           "agent_rewards": [0.0 for _ in members],
                           "agent_loo": [float(r.get(f"credit/{m.name}", 0.0)) for m in members]}
        self._push_metrics({
            "team/f1": f1, "team/precision": r.get("precision", 0.0), "team/recall": r.get("recall", 0.0),
            "team/table_success": r.get("table_success", 0.0), "team/malformed": float(r.get("malformed", 0) > 0),
            "team/timed_out": float(res.timed_out), "team/balance": balance, "team/collab_bonus": collab,
            "team/agents": float(len(res.members)), "team/overlap": r.get("overlap", 0.0),
            "team/tool_calls": sum(m.tool_calls for m in res.members) / max(1, len(res.members)),
            "team/rows": float(len(members)), "team/wall_s": res.wall_s,
        })
        if self._episodes is not None:
            self._episodes.write(json.dumps({"task_id": task_id, "mode": c.team_mode, "model_version": self.model_version,
                                             "team_result": {k: v for k, v in r.items()}, "reward": reward,
                                             "collab_bonus": collab, "path": "harbor-swarm",
                                             "tool_calls": [m.tool_calls for m in res.members],
                                             "ends": [[x.stop for x in m.runs] for m in res.members]}) + "\n")
            self._episodes.flush()
        reported = reward + (self._rng.random() * T.s3_train.JITTER if c.keep_uniform_groups else 0.0)
        return Rollout(completion=[{"role": "assistant", "content": f"{task_id} f1 {f1}"}],
                       completion_ids=[x for t in turns for x in t.output_ids], turns=turns, reward=reported,
                       rollout_id=rid)


T.WideSecTrainer.loop_cls = HarborWideSecLoop

if __name__ == "__main__":
    T.main()
