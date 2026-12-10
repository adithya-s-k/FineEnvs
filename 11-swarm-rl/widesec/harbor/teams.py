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

"""The Wide SEC swarm designs as teams.

    from teams import widesec_team
    cfg = widesec_team("team3", prompt="rule_tips2")          # leaderless, 3 agents
    cfg = widesec_team("boss3")                               # lead + 2 workers
    cfg = widesec_team("spawn", prompt="spawnrule_spawnplan_tips2")

    openenv harbor team check harbor/teams.py:team3        # from 11-swarm-rl/widesec

Every member is `agent<i>` (Wide SEC's names), and the design's roles (lead, checker, spawn copies) come
from the world, which writes each member's system prompt exactly as the OpenEnv-only path did. Members
behave like the trainer's token agent: one nudge after a reply with no tool call, then `submit`.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from openenv.harbor.swarm import Role, SpawnConfig, W, team  # noqa: E402

NUDGE = "Continue with a tool call. When you are done, call submit."
# the trainer's token agent (widesec/train/token_chat.py) says this once, past 75% of its context
CONTEXT_NOTE = "[context: about {left} tokens left. Write the cells you have with set_cells now, then submit.]"


def widesec_team(design: str = "team", prompt: str = "base", max_tool_calls: int = 40,
                 max_tokens: int = 2048, thinking: bool = False, deadline_s: float = 3600.0,
                 context: int | None = 28672):
    from widesec.agents import DESIGNS
    from widesec.env import SPAWN_MAX_AGENTS, SPAWN_MAX_DEPTH
    from widesec_world import WideSecWorld

    d = DESIGNS[design]
    spawning = d.roles == "spawn"
    return team(
        Role("agent", count=1 if spawning else d.n, nudge=NUDGE, on_stall="submit", sandbox="none",
             max_turns=10_000, max_tokens=max_tokens, context=context, context_note=CONTEXT_NOTE,
             tool_parser="qwen",
             request={"chat_template_kwargs": {"enable_thinking": thinking}}),
        name=f"widesec-{design}",
        worlds=[W(WideSecWorld, name="widesec", kwargs={"design": design, "prompt": prompt,
                                                         "max_tool_calls": max_tool_calls})],
        sandbox_tools=False, finish_tool=False, spawn_tool=False,
        spawn=SpawnConfig(roles=["agent"], max_agents=SPAWN_MAX_AGENTS, max_depth=SPAWN_MAX_DEPTH) if spawning else None,
        reward_key="reward", credit="verifier_keys", deadline_s=deadline_s,
    )


def team3():
    return widesec_team("team3", prompt="rule_tips2")


def solo():
    return widesec_team("solo", prompt="tips2")


def spawn():
    return widesec_team("spawn", prompt="spawnrule_spawnplan_tips2")
