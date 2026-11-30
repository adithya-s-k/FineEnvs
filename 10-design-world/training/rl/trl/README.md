# DesignGym RL with TRL

Full-context, multi-turn GRPO on DesignGym with TRL's `GRPOTrainer` and a colocated vLLM engine. Each GPU holds the
trainer (DDP, LoRA) and its own vLLM engine (TP 1). They take turns on the GPU: the engine is awake while
episodes play, and asleep (sleep level 1) while the trainer runs.

| file | what it does |
|---|---|
| `engine.py` | `VLLMEngine`: async front for the in-process vLLM engine, with continuous batching over the episodes' turns. Images are passed with stable ids, so vLLM reuses a screenshot's processing and the prefix cache from one turn to the next. |
| `trainer.py` | `DesignGymGRPOTrainer`: the rollout (episodes → image-window chunks → rows), advantages, the row-by-row training forward with each row's screenshots, LoRA weight sync to vLLM, and in-run evals. |
| `train_designgym.py` | Launcher (`torchrun --nproc_per_node 8 -m rl.trl.train_designgym ...`). |

## One update

1. Each rank plays `--episodes` episodes of one design: 8 GPUs play 8 designs.
2. An episode's chunks are its training samples, at most `--samples-per-episode` of them. A chunk is the whole conversation up to a screenshot-window drop (`rl.common.episode`); each chunk goes in one row.
3. Advantages are GRPO over a design's valid episodes, computed on the grade. They are divided over each episode's chunks, so every episode counts equally.
4. The loss is the PPO-clipped ratio against the engine's sampling logprobs, averaged per sample. There is one optimizer step per update.
5. Weight sync: only the LoRA-adapted matrices change, so only those are pushed. Each is merged out of place (W + BA), so the trainer's base weights are never modified.

## Why not TRL's stock rollout path

- The `rollout_func` path does not pass images to the training forward.
- Rows are padded to the longest row in the batch.
- `LLM.generate` batches turn by turn, so every episode waits for the slowest one.
- Merging LoRA in place and unmerging it in bf16 drifts the base weights slightly.
- Sleep level 2 makes every sync push the whole model.
