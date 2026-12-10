# 11 · Swarm RL

**Train teams of LLM agents with one shared reward, entirely on Hugging Face infrastructure.**

The goal is a search swarm: many copies of one model coordinating through a message board, compared against
other orchestration designs under one standard reward. The first milestone is a reproduction of
[s³: Simple Scaling of Swarms via Cooperative Multi-agent RL](https://huggingface.co/papers/2611.08615), which is the
smallest setting where a team reward is known to teach agents to cooperate.

Status: **in progress.** The aggregation code is in [`s3/`](s3/README.md), the smoke test passed, and the three 200-update aggregation runs and the base eval are running on HF Jobs.

## Milestone 1: reproduce s³

s³ trains N copies of one policy that run asynchronously and talk only through `message(to, text)` and
`read_messages()`. A team gets one binary success reward, discounted by tokens used, and every agent's tokens get the
team's group-normalised advantage. The paper reports two tasks:

| Task | What the team must do | Paper setup | Paper result |
|---|---|---|---|
| Information aggregation | each agent holds a private number; return all of them sorted | Qwen3-0.6B, N=4, 200 updates | 93.2% at N=4 (base 1.6%); individual rewards 13%; online SFT 35% |
| Exploration (maze) | find the exit of a 391-room tree within a move budget | SFT warm start (50 updates) then RL, N=4 | messaging off costs 19 points; beats best-of-N by up to +9.4 |

Starting point: TRL's [`examples/async_grpo_s3_aggregation`](https://github.com/huggingface/trl/tree/main/examples/async_grpo_s3_aggregation)
(merged in TRL #8424). It reached 60.9% held-out after 50 of the 200 updates on 2×H100, and the curve was still rising.

### What "all on HF" means here

| Piece | Where it runs |
|---|---|
| Policy sampling | vLLM inside an HF Job (`h200x4`: 3 vLLM servers, 1 trainer) |
| Training | TRL `AsyncGRPOTrainer` + `TeamTrainer` (s³ team loss) in the same Job |
| Environment | the team harness in-process for training. Running one sandbox per agent would mean about 500 per update and buys nothing for a message-only task. Packaged as an OpenEnv env + Space for eval and demo. |
| Tasks | problem generators seeded by id; held-out ids ≥ 1,000,000, as in TRL |
| Logs and curves | Trackio Space + bucket |
| Checkpoints, rollouts, evals | private HF bucket `AdithyaSK/swarm-rl-runs`, synced every 5 min, auto-resume from the last checkpoint |
| Release | model, runs dataset and collection under `FineEnvs` |

### Runs

| Run | Model | Setup | Updates | Purpose |
|---|---|---|---|---|
| `s3-agg-team` | Qwen3-0.6B | team reward | 200 | the main result (paper 93.2%) |
| `s3-agg-indiv` | Qwen3-0.6B | individual rewards | 200 | baseline (paper 13%) |
| `s3-agg-sft` | Qwen3-0.6B | online SFT on its own successful teams | 200 | baseline (paper 35%) |
| `s3-agg-scaling` | base + checkpoints | evaluate N = 1, 2, 4, 8, 16 | eval only | trained at N=4, tested beyond it |
| `s3-maze-*` | Qwen3 (size per paper) | scripted-demo SFT, then RL; messaging on and off | 50 + 200 | Milestone 1b |

### Compute and ETA

Throughput reference: TRL's run took 5.8 min per update (about 150 teams) on 2×H100, and generation is the
bottleneck. The estimates below assume 2.5–3.5 min per update on `h200x4` ($20/h).

| Step | Wall clock | Compute | Cost |
|---|---|---|---|
| Port the example into this folder: HF Jobs launcher, bucket sync and resume, Trackio, smoke test of 2 updates | ~5 h of work | `h200x4` for 30 min | ~$10 |
| `s3-agg-team`, 200 updates | 8–12 h | `h200x4` | $170–240 |
| `s3-agg-indiv` + `s3-agg-sft`, run in parallel with the main run | 8–12 h | 2 × `h200x4` | $340–480 |
| Scaling evals: base + 4 checkpoints × 5 team sizes × 192 problems | 3–4 h | `h200` | ~$20 |
| **Aggregation subtotal** | **~1.5 days** | | **~$550–750** |
| Maze: port the task, scripted demos, SFT + RL, messaging ablation | ~2.5 days | `h200x4` | ~$400–600 |
| **Full paper** | **~4 days** | | **~$1.0–1.4k** |

The cheapest useful version is the main run plus scaling evals: about $200 and roughly a day.
