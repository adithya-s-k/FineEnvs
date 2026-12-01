# Multi-turn vision RL on DesignGym (TRL GRPO)

GRPO on DesignGym GUI episodes (computer use with screenshots, reward v3 at submit) with TRL's `GRPOTrainer` and a
colocated vLLM engine, full context. This is the recipe behind DesignWorld-35B-RL: DesignWorld-35B-SFT trained with
it on the six replica editors, with the env server running on the GPU node itself (no Daytona). A starting script: the
command and settings are the released run's, but it was not re-run end to end from this folder for the release.

## Layout

```
common/
  env_client.py   async OpenEnv WebSocket client for one episode (needs only `websockets`)
  qwen_chat.py    token segments for Qwen3.5/3.6/3.8 VLMs (patched tool listing, thinking off), qwen3_coder parser
  episode.py      the episode loop (rollout.py's), image window -> chunks, chunk cap, forced submit
  test_core.py    offline tests (tokenizer/processor only) + a live scripted episode against a DesignGym server
trl/
  engine.py           VLLMEngine: async front for the in-process vLLM engine (continuous batching, stable image ids)
  trainer.py          DesignGymGRPOTrainer: rollout, advantages, row-by-row training forward, LoRA sync, in-run evals
  train_designgym.py  launcher (torchrun)
  tasks/              the released run's task files (reset kwargs over the six replicas) and REQUIRED_DESIGNS.txt
```

See `trl/README.md` for what one update does and why the stock TRL rollout path is not used.

## The shared rollout core

`common/episode.py` plays one episode exactly as the evaluation harness (`envs/designgym/rollout.py`) does: reset
with `max_steps = max_turns`, `start_task` hidden, opening user turn = target image + editor screenshot + intro,
tool calls in order with text as tool responses and images in a following user turn ("Image returned by <tool>."),
an automatic screenshot when the turn took none, the nudge for turns without calls (at most twice), and a forced
`submit` at the turn cap. The reward is the env's grade (`DESIGN_CANVAS_REWARD=3` on the server).

Tokens are rendered once and never re-rendered (token-in/token-out): the opening and every observation are rendered
with the model's chat template (tool listing patched to bare function objects as in eval and SFT, `enable_thinking=
False`), and each sampled turn is kept exactly as the engine returned it, so the trainer sees the engine's tokens.
Each image is its own segment (`<|vision_start|>` + N `<|image_pad|>` + `<|vision_end|>`, N from the model's image
processor: 1000 tokens for a 1280x800 screenshot).

Image window (`8,3`): the opening images never drop; past 8 screenshots all but the newest 3 become
`[earlier screenshot omitted]`. A drop rewrites the prompt, so the current chunk closes and the next starts from the
windowed history: every chunk is a training sample whose context is exactly what the engine saw, with loss only on
the turns sampled inside it, and all chunks carry the episode reward. `max_chunks` ends an episode (forced submit)
rather than open one chunk more.

Finishing bonus and per-design budget (`--submit-bonus`, `--budget auto`, on `trl/train_designgym.py`;
off by default). An episode the harness or the env ends is still graded on what is
there, so without a bonus finishing early earns nothing and the policy drifts to running out the clock. With
`--submit-bonus b` the reward is `grade x (1 + b)` when the policy ended the episode itself (submit or Export) and the
plain grade when the turn cap or the env's budget did (the env reports `submitted_by`). The bonus is a share of the
grade, so submitting an empty canvas early earns nothing. With `--budget auto` the env sizes each episode's action
budget to the design and editor (`reset(max_steps="auto")`: about 1.5x what a reference solution spends on the same
design, from the DesignWorld-SFT traces), and the turn cap becomes that budget, with `--max-turns` as the ceiling.
Episode logs keep `grade_total` (the raw grade) next to `reward` (what was trained on), plus `policy_submitted`,
`budget_ended`, `actions`, `max_steps`. Episode status: `completed` (policy), `budget` (env budget),
`auto_submitted` (turn cap), `error`.

Thinking off and history: the template's generation prompt puts an empty `<think>\n\n</think>\n\n` before each
sampled turn, and TITO keeps it in history. Qwen3.8 (`preserve_thinking`) renders history the same way; Qwen3.6's
template would drop it from turns before the last user message, so a re-rendering eval differs from training by
those empty blocks.

## Running

One node of 8 GPUs (the released run used 8 x B200). Start a DesignGym server with the built-in editors only on the
node, then the trainer:

```bash
# 1. the env server (built-in editors only: no DESIGN_CANVAS_APPS=daytona, no Daytona key needed)
cd 10-design-world/envs/designgym
DESIGN_CANVAS_REWARD=3 DESIGN_CANVAS_WORKERS=8 MAX_CONCURRENT_ENVS=64 PORT=8140 uv run server &

# 2. GRPO (from 10-design-world/training); --model is a local copy of FineEnvs/DesignWorld-35B-SFT
cd 10-design-world/training
torchrun --nproc_per_node 8 -m rl.trl.train_designgym --model <sft model dir> \
    --data rl/trl/tasks/mix6-train48.jsonl --env-url http://127.0.0.1:8140 --output runs/mix6 \
    --eval mix6held=rl/trl/tasks/mix6-held-x2.jsonl --eval inkscape10=rl/trl/tasks/inkscape-held10-x4.jsonl \
    --eval-every 8 --eval-samples-per-episode 2 --updates 60 --episodes 16 --max-concurrent 8 \
    --samples-per-episode 4 --minibatches 4 --lr 1e-4 --lora-dtype fp32 --save-every 4
```

The task files name designs of the task pack by task id; `trl/tasks/REQUIRED_DESIGNS.txt` lists every design they
need (each episode's own and those its workspace borrows decoy pictures from), so the server's pack must include them.

Those are the released run's settings: 48 designs (8 per editor, picked where the SFT model's grade varies most),
16 rollouts per design, LoRA r32, 60 updates. `--resume` continues from the latest checkpoint in `--output`;
`--eval-only --init-adapter <checkpoint>` evaluates a checkpoint. `--report-to trackio` logs to Trackio.
Python packages: TRL 1.18, vLLM (colocated, sleep mode), PEFT, transformers, torch; `websockets` and Pillow for
the env client.

The tests of the shared core:

```bash
cd 10-design-world/training
uv run --with torch --with torchvision --with "transformers==5.19.0" --with pillow --with websockets --with pytest \
    python -m pytest rl/common/test_core.py -q
DESIGNGYM_URL=http://127.0.0.1:8140 uv run --with ... python -m pytest rl/common/test_core.py -q -k live
```

The offline tests download only the main models' tokenizer and processor files (no weights); `TEST_MODELS` picks the
models (default `Qwen/Qwen3.6-35B-A3B,Qwen/Qwen3.8-27B`). The live test plays scripted episodes against any DesignGym
server.
