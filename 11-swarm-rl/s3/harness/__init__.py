# Copyright 2020-2026 The HuggingFace Team. All rights reserved.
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

"""Vendored from TRL examples/async_grpo_s3_aggregation (huggingface/trl@8e31454e, Apache-2.0); FineEnvs changes:
team.DP_RANK (per-team vLLM engine routing). s3 (arXiv 2611.08615) harness for information aggregation: task, prompts, token-level team episodes."""

from .task import Problem, parse_answer, team_reward
from .team import DP_RANK, AgentTools, Board, Chat, Episode, Settings, VLLMSampler, run_team


__all__ = [
    "DP_RANK",
    "AgentTools",
    "Board",
    "Chat",
    "Episode",
    "Problem",
    "Settings",
    "VLLMSampler",
    "parse_answer",
    "run_team",
    "team_reward",
]
