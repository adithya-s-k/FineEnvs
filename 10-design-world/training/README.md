# Training

The recipes behind [DesignWorld-35B-SFT](https://huggingface.co/FineEnvs/DesignWorld-35B-SFT) and
[DesignWorld-35B-RL](https://huggingface.co/FineEnvs/DesignWorld-35B-RL), from Qwen/Qwen3.6-35B-A3B:

```
Qwen3.6-35B-A3B ─ SFT stage 1 (400 steps) ─ SFT stage 2 (1,012 steps) ─ DesignWorld-35B-SFT ─ GRPO (60 updates) ─ DesignWorld-35B-RL
```

**These are starting scripts, not a one-command reproduction.** They hold the code and the exact settings of the
released runs, but they were not re-run end to end from this folder for the release. Expect to adapt paths, node
counts and launchers to your cluster.

Every trainer lays prompts out exactly as the evaluation harness (`envs/designgym/rollout.py`) does: the model's own
chat template with the tools listed as bare function objects, thinking off, GUI coordinates on a 0-1000 grid, and
tool images in a user turn after the tool results. A model trained here is evaluated on the layout it learned.

```
sft/   full fine-tuning (FSDP2) with TRL on perpetual-research/designworld-sft; LoRA as an option
rl/    TRL GRPO with a colocated vLLM engine, on the 6 replica editors
```

## SFT: full fine-tuning (`sft/`)

Full fine-tuning of every language-model weight (router and vision tower frozen), fp32 master weights sharded with
FSDP2, bf16 compute, full context: up to 262,144 tokens and 200 screenshots per window, so most traces train as one
window. Both stages use lr 1e-5 (cosine), one window per GPU per step, MLP tiles of 16,384 tokens.

| Stage | From | Data | Steps | Hardware |
|---|---|---|---:|---|
| 1 | Qwen/Qwen3.6-35B-A3B | a sample of 100 traces per editor | 400 | 1 node × 8 B200 (FSDP2) |
| 2 | stage 1, checkpoint 400 | the rest of the data | 1,012 | 2 nodes × 8 B200 (HSDP) |

```bash
cd sft
hf download perpetual-research/designworld-sft --repo-type dataset --local-dir /local/designworld-sft
DATA=/local/designworld-sft bash sft_full.sh stage1
python export_hf.py runs/stage1/checkpoint-400 runs/stage1-ck400            # fp32 -> bf16 HF folder
DATA=/local/designworld-sft INIT=runs/stage1-ck400 NNODES=2 NODE_RANK=0 MASTER_ADDR=<node 0> bash sft_full.sh stage2
python export_hf.py runs/stage2/checkpoint-1012 runs/DesignWorld-35B-SFT
python check_format.py /local/designworld-sft                              # offline: every trained turn is what eval shows
```

`sft_full.sh` has both stages' full commands (`train.py --fsdp --full-ft ...`). Without a training view
(`STAGE1_IDS`, `STAGE2_IDS`) a stage trains on every config of the dataset. `train.py` without `--full-ft` trains a
LoRA instead (rank 32), and `launch.py` runs that on Hugging Face Jobs (`sft_job.sh`, `merge_lora.py`).

## RL: TRL GRPO (`rl/`)

Multi-turn GRPO from DesignWorld-35B-SFT with TRL's `GRPOTrainer` and a colocated vLLM engine. Each GPU holds the
trainer (DDP, LoRA r32) and its own vLLM engine, taking turns on the GPU. Episodes are played in full context with
the DesignGym server running on the same node, in the 6 replica editors only (no Daytona).

The released run: 48 designs (8 per editor), 16 rollouts per design, 4 image-window chunks trained per episode, 4
minibatches per update, lr 1e-4, fp32 LoRA, 60 updates, one node of 8 GPUs (8 × B200).

```bash
# 1. the env server on the training node (the 6 replicas, reward v3)
cd envs/designgym
DESIGN_CANVAS_REWARD=3 DESIGN_CANVAS_WORKERS=8 MAX_CONCURRENT_ENVS=64 PORT=8140 uv run server &

# 2. GRPO (from training/)
cd training
hf download FineEnvs/DesignWorld-35B-SFT --local-dir /local/DesignWorld-35B-SFT
torchrun --nproc_per_node 8 -m rl.trl.train_designgym --model /local/DesignWorld-35B-SFT \
    --data rl/trl/tasks/mix6-train48.jsonl --env-url http://127.0.0.1:8140 --output runs/mix6 \
    --eval mix6held=rl/trl/tasks/mix6-held-x2.jsonl --eval inkscape10=rl/trl/tasks/inkscape-held10-x4.jsonl \
    --eval-every 8 --eval-samples-per-episode 2 --updates 60 --episodes 16 --max-concurrent 8 \
    --samples-per-episode 4 --minibatches 4 --lr 1e-4 --lora-dtype fp32 --save-every 4
```

The task files name designs of the task pack: `rl/trl/tasks/REQUIRED_DESIGNS.txt` lists every one they need (the
episodes' own designs and the designs their workspaces borrow decoy pictures from), so a pack built for RL must
include them. See [`rl/README.md`](rl/README.md) for what one update does and the shared rollout core.

## Credentials

Scripts read `HF_TOKEN` (and `DAYTONA_API_KEY` for the real apps) from the environment, or from the nearest `.env`;
they are never printed.
