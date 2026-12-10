# s³ information aggregation on HF Jobs

Each of N agents holds one private number from 1 to 99, written in words. The team must return all N numbers sorted.
Nobody can solve it alone, so agents score only by messaging their numbers and reading their teammates' messages.
This folder reproduces the paper's aggregation results: the team learner and its two controls, trained with TRL's
`AsyncGRPOTrainer` and run entirely on Hugging Face Jobs.

| File | What it does |
|---|---|
| [`harness/`](harness) | Task, prompts, tools and the asynchronous team episode, taken from TRL's example (huggingface/trl@8e31454e, Apache-2.0). We added per-team vLLM engine routing and the individual-reward prompt. |
| [`train.py`](train.py) | The three learners (`--mode team / individual / sft`), following the paper's Appendix C. |
| [`evaluate.py`](evaluate.py) | Held-out evaluation at one or more team sizes; writes `summary.json`. |
| [`jobs/`](jobs) | `hf_job.py` submits the Job; `entrypoint.sh` installs and syncs to the bucket; `run.py` runs vLLM and the trainer, handles resume and weight snapshots. |
| [`tests/`](tests) | CPU tests for the task, the board and each learner's advantages. |

## Learners

| `--mode` | Reward and credit | Paper (N=4, 200 updates) |
|---|---|---|
| `team` | One team reward (Eq. 1), standardized over the 8 teams on a problem, applied to every token of every agent | 93.2% |
| `individual` | Each agent is rewarded for its own answer, standardized over all 32 agents on the problem | 12.5% |
| `sft` | Cross-entropy on the teams that succeeded, with no baseline (Eq. 9) | 34.9% |

All three use the same settings: Qwen3-0.6B with thinking on, 256 teams (32 problems × 8) per update, an allowance
of 8,192 work tokens plus 1,024 final tokens per agent, 40,960 context, temperature 1, constant lr 5e-7, policy lag of
at most 4 updates, and an importance mask of [0.2, 5]. Groups where every team scores the same are kept at
advantage 0 and still count toward the update, as in the paper.

Deviations:
- No KL penalty: the paper does not publish its coefficient.
- `sft` keeps TRL's importance ratio, which stays at about 1.0.
- Every update holds exactly 256 teams (`TeamBatcher` in `train.py`). TRL's own batching fills a fixed number of
  token-budget micro-batches, so the team count grows as teams get shorter. Our first runs used it (`--token-batching`)
  and drifted from about 250 to 1,230 teams per update; the team run then collapsed at update 165.

## Run

```bash
# plan only; add --submit to launch (needs `hf auth login` with write access to the bucket's namespace)
python jobs/hf_job.py smoke --name s3-smoke --bucket AdithyaSK/swarm-rl-runs
python jobs/hf_job.py train --name s3-agg-team  --mode team       --bucket AdithyaSK/swarm-rl-runs
python jobs/hf_job.py train --name s3-agg-indiv --mode individual --bucket AdithyaSK/swarm-rl-runs
python jobs/hf_job.py train --name s3-agg-sft   --mode sft        --bucket AdithyaSK/swarm-rl-runs
python jobs/hf_job.py eval  --name s3-agg-team-eval-200 --weights /outputs/s3-agg-team/weights/step-200 --step 200 \
    --bucket AdithyaSK/swarm-rl-runs
```

**Hardware.**
- A train Job runs on `h200x4`: vLLM data-parallel on 3 GPUs, the trainer on 1.
- Each team's requests stay on one vLLM engine, so its agents' long prompts stay in that engine's prefix cache.
- An eval Job serves one checkpoint on `h200` and runs held-out problems 1,000,000–1,000,191 at N = 1, 2, 4, 8, 16.

**Outputs.** Everything goes to `<bucket>/<name>/`:

| Path | Contents |
|---|---|
| `train.log`, `vllm.log` | logs |
| `episodes.jsonl` | every training team: answers, messages, tokens |
| `trackio/` | training curves |
| `weights/step-N/` | model snapshots every 25 updates, used for evaluation |
| `ckpt/` | the two latest full checkpoints, for resuming |

**Resuming.** If a Job stops, submit it again with the same `--name`. It picks up from the last checkpoint in the
bucket.
