# Wide SEC on the Harbor swarm path: port to ship with 11-swarm-rl

This is the Wide SEC port onto OpenEnv's `openenv.harbor.swarm` (openenv/OpenEnv#1829, RFC #1828). It
depends on the `widesec` package in `11-swarm-rl/widesec`, which is not committed anywhere yet. So it belongs
in the FineEnvs PR that ships `11-swarm-rl`, not in OpenEnv (public) or in a FineEnvs PR of its own.

It came from the OpenEnv dev branch `harbor-swarm` (`examples/harbor_swarm/widesec/` and `jobs/`) on 2026-12-08,
with paths set for `11-swarm-rl/widesec/harbor/`. From now on this folder, once committed, is the copy to maintain.

## Where it goes

```
11-swarm-rl/widesec/harbor/            # suggested home
├── widesec_world.py     # WideSecWorld: port of WideSecEnvironment._call / _bad_call / submit / spawn
├── grade_snapshot.py    # verifier: rebuild the episode from the world snapshot, team_result, flat rewards (credit/<a>)
├── make_tasks.py        # Harbor tasks per Wide SEC task (gold + grading files in tests/)
├── teams.py             # every design (solo, team2, team3, boss3, spawn, verify3, ...) as an openenv team
├── parity.py            # replay recorded episodes through the old and new paths, compare
├── train_swarm.py       # old learner (widesec.train.train) unchanged, Harbor team rollouts
└── jobs/                # HF Jobs: launch.py (parity | train-widesec), parity.sh, train_widesec.sh,
                         # install.sh, vllm_watchdog.py
```

The paths are already set for this home, so copy the folder as `harbor/` unchanged:
- The scripts find the widesec package as their parent folder (`WIDESEC_SRC` and `--widesec-src` default to it).
- The job scripts run from `/src/widesec/harbor` in the bundle.
- `jobs/launch.py` bundles `widesec/` (with `harbor/`) and `../s3`, code files only (`.py`, `.sh`; no bench, runs or tests).
- OpenEnv is installed in jobs from `OPENENV_SPEC` (default: the #1829 branch).

Checked in a copy of this layout: every file compiles, the launcher's dry run and bundle give
`/src/widesec/harbor/jobs/*.sh` and `/src/s3`, `make_tasks.py` writes tasks with the default
`--widesec-src`, and `parity`, `teams`, `widesec_world` and `grade_snapshot` import from `harbor/`. Not
re-run here: a full parity job or a training job.

## Dependencies

- `openenv` with `openenv.harbor.swarm`: PR #1829. Until it merges, install from
  `git+https://github.com/adithya-s-k/OpenEnv@harbor-swarm-teams`.
- `harbor==0.25.0`, `daytona<2`, TRL 8e31454 (the HarnessAsyncGRPOTrainer import is
  `trl.experimental.async_grpo.openenv_harness`).

## Results so far

- **Parity:** 440/440 recorded episodes reproduced.
  - 430 are identical to the old path's replay.
  - In the other 10, the old replay drifts on spawn order and the new path matches the recorded reward.
  - The 22 diffs in the first run were malformed-call accounting, fixed in the world: pydantic validate_call plus MCPEnvironment's error classification.
- **Training (widesec-swarm-team3, old run's arguments):** the new path tracked the old run for 12 of 40 updates.
  - Mean F1 0.489 vs 0.506, correlation 0.85.
  - vLLM then hung after a weight sync. `vllm_watchdog.py` now fails such jobs within 10 minutes.
  - The full rerun is pending the user's go-ahead.
