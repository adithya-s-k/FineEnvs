"""Inside the HF Job: env server + vLLM + benchmark eval, swarm RL, benchmark eval again.

1. Copy the index from the data bucket to local disk (SQLite random reads over a bucket mount are far too slow).
2. Start the Wide SEC OpenEnv server (CPU) and vLLM on GPU 0 (weight transfer from the trainer over NCCL, tool-call
   parser for the eval's chat requests).
3. Eval at step 0, twice: the benchmark's easy tasks through the benchmark's runner (`widesec.evaluate`, folding,
   comparable to the leaderboard) and through the training rollout path (`widesec.train.rollout_eval`: grow-only token
   context, temperature 1, comparable to training rewards).
   With --ablate, the job stops here: it runs the listed prompt variants through the training rollout path on the
   benchmark's easy tasks and on the first --ablate-train-tasks training tasks, then exits.
4. Train on GPU 1 (widesec.train.train: s3's AsyncGRPO team learner, rollouts as OpenEnv team episodes).
5. Eval again: vLLM now holds the trained weights.
6. summary.json: training reward by policy version (from episodes.jsonl) and the two evals.

Everything lands in /workspace/outputs/<name> (synced to the bucket by entrypoint.sh).
"""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

import httpx

SRC = Path(__file__).resolve().parents[3]  # /workspace/src/widesec
DATA = Path("/data")
LOCAL = Path("/workspace/local")
EVAL_MODEL = {"Qwen/Qwen3.5-4B": "qwen3.5-4b", "Qwen/Qwen3.5-2B": "qwen3.5-2b"}
ENV_PORT, VLLM_PORT = 8100, 8200


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def wait_for(url: str, proc: subprocess.Popen, what: str, timeout: float = 2400) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"{what} exited with {proc.returncode}")
        try:
            if httpx.get(url, timeout=5).status_code == 200:
                log(f"{what} up after {time.time() - t0:.0f} s")
                return
        except httpx.HTTPError:
            pass
        time.sleep(5)
    raise RuntimeError(f"{what} not up after {timeout} s")


def run_eval(out: Path, model: str, designs: str, tiers: str, seeds: int, db: Path, env: dict,
             prompt: str = "base", tasks_file: Path | None = None) -> dict:
    cmd = [sys.executable, "-m", "widesec.evaluate", "--db", str(db), "--tasks",
           str(tasks_file or SRC / "bench" / "v1" / "tasks.jsonl"),
           "--out", str(out), "--models", EVAL_MODEL[model], "--designs", *designs.split(","), "--tiers",
           *tiers.split(","), "--seeds", str(seeds), "--episodes", "16", "--base-url",
           f"http://127.0.0.1:{VLLM_PORT}/v1", "--prompt", prompt]
    log("eval: " + " ".join(cmd[3:]))
    with (out.parent / f"{out.name}.log").open("w") as f:
        subprocess.run(cmd, cwd=SRC, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
    by = defaultdict(list)
    for line in (out / "results.jsonl").open():
        r = json.loads(line)
        by[f"{r['design']}/{r['tier']}"].append(r["f1"])
    return {k: {"f1": sum(v) / len(v), "n": len(v)} for k, v in by.items()}


PRIVATE = Path("/workspace/private")


def add_processor_files(ckpt: Path, base: str) -> None:
    """A trainer checkpoint of Qwen3.5 lacks the image/video processor configs vLLM needs to load the (multimodal)
    architecture: copy them from the base model."""
    from huggingface_hub import hf_hub_download

    for name in ("preprocessor_config.json", "video_preprocessor_config.json"):
        if not (ckpt / name).exists():
            try:
                shutil.copyfile(hf_hub_download(base, name), ckpt / name)
            except Exception as e:  # noqa: BLE001
                log(f"could not add {name}: {e}")


def audit(out: Path, label: str, env: dict) -> None:
    """The reward-hacking audit over a rollout eval's transcripts: benchmark (aggregates only) and dev (with
    excerpts of flagged episodes)."""
    with (out / f"audit-{label}.log").open("w") as f:
        for name, traj, extra in (("bench", PRIVATE / "traj" / label, []),
                                  ("dev", out / f"rollout-{label}" / "traj-dev", ["--examples", str(out / f"audit-{label}-dev-examples.md")])):
            if traj.exists():
                subprocess.run([sys.executable, "-m", "widesec.train.audit", "--traj", f"{label}={traj}", "--out",
                                str(out / f"audit-{label}-{name}.json"), *extra], cwd=SRC, env=env, stdout=f,
                               stderr=subprocess.STDOUT)


def run_rollout_eval(out: Path, a, tasks: Path, prompts: list[str], env: dict, *, train_tasks: int = 0,
                     served: str | None = None, configs: list[str] | None = None, traj: Path | None = None) -> dict:
    cmd = [sys.executable, "-m", "widesec.train.rollout_eval", "--env-url", f"http://127.0.0.1:{ENV_PORT}",
           "--vllm-url", f"http://127.0.0.1:{VLLM_PORT}", "--model", a.model, "--served-name", served or a.model,
           "--agents", str(a.agents), "--context", str(a.context), "--max-tool-calls", str(a.max_tool_calls),
           "--seeds", str(a.eval_seeds), "--tiers", *a.eval_tiers.split(","), "--prompts", *prompts,
           *(["--configs", *configs] if configs else []), *(["--traj", str(traj)] if traj else []),
           "--concurrency", str(a.concurrent_teams), "--out", str(out)]
    splits, files = ["bench"], [str(tasks / "bench.jsonl")]
    if getattr(a, "long_horizon", False) and (tasks / "lh.jsonl").exists():  # the long-horizon set, tier "long"
        splits.append("lh")
        files.append(str(tasks / "lh.jsonl"))
        i = cmd.index("--tiers") + 1
        while i < len(cmd) and not cmd[i].startswith("--"):
            i += 1
        cmd.insert(i, "long")
    cmd += ["--splits", *splits, "--tasks", *files]
    log("rollout eval: " + " ".join(cmd[3:]))
    with (out.parent / f"{out.name}.log").open("w") as f:
        subprocess.run(cmd, cwd=SRC, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
    if train_tasks:  # the dev set: train_tasks per tier of the training split (dev tiers), one seed
        cmd2 = [x for x in cmd]
        i = cmd2.index("--tiers")
        j = cmd2.index("--prompts")
        cmd2 = cmd2[:i] + ["--tiers", *a.dev_tiers.split(",")] + cmd2[j:]
        cmd2[cmd2.index("--seeds") + 1] = "1"
        cmd2 = cmd2[: cmd2.index("--splits")] + ["--splits", a.dev_split, "--tasks", str(tasks / f"{a.dev_split}.jsonl"),
                                                 "--per-tier", str(train_tasks), "--traj", str(out / "traj-dev")]
        if "--traj" in cmd2[: cmd2.index("--splits")]:  # the bench transcripts' dir is not the dev one
            k = cmd2.index("--traj")
            del cmd2[k : k + 2]
        with (out.parent / f"{out.name}-train.log").open("w") as f:
            subprocess.run(cmd2, cwd=SRC, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
    return json.loads((out / "summary.json").read_text())


def raise_nofile() -> None:
    """Hundreds of agents hold a websocket each, and every tool thread its own SQLite handle: lift the open-file
    limit to the hard cap before the env server and trainer start (they inherit it)."""
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = hard if hard != resource.RLIM_INFINITY else 1 << 20
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    except (ValueError, OSError):
        pass
    log(f"open-file limit {soft} -> {resource.getrlimit(resource.RLIMIT_NOFILE)[0]} (hard {hard})")


def main() -> None:
    if "--spawn-own-cap" in sys.argv:  # an env setting (widesec.env.SPAWN_OWN_CAP): every process of the Job reads it
        i = sys.argv.index("--spawn-own-cap")
        os.environ["WIDESEC_SPAWN_OWN_CAP"] = sys.argv[i + 1]
        del sys.argv[i:i + 2]
    if "--strict-submit" in sys.argv:  # widesec.env.STRICT_SUBMIT for the Job's env server (training rollouts only)
        sys.argv.remove("--strict-submit")
        os.environ["WIDESEC_STRICT_SUBMIT"] = "1"
    if "--eval-ckpts" in sys.argv or "--follow" in sys.argv:  # side-by-side or continuous evals (eval_ckpts.py)
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import eval_ckpts

        eval_ckpts.main(sys.argv[1:])
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--agents", type=int, default=2)
    ap.add_argument("--mode", default="team")
    ap.add_argument("--split", default="train_easy")
    ap.add_argument("--updates", type=int, default=30)
    ap.add_argument("--teams-per-update", type=int, default=32)
    ap.add_argument("--concurrent-teams", type=int, default=48)
    ap.add_argument("--context", type=int, default=28672)
    ap.add_argument("--max-tool-calls", type=int, default=40)
    ap.add_argument("--lr", type=float, default=2e-6)
    ap.add_argument("--eval-designs", default="team2")
    ap.add_argument("--eval-tiers", default="easy")
    ap.add_argument("--eval-seeds", type=int, default=3)
    ap.add_argument("--prompt", default="base", help="team instructions variant (widesec.agents.PROMPTS)")
    ap.add_argument("--collab-weight", type=float, default=0.0)
    ap.add_argument("--epsilon", type=float, default=0.2)
    ap.add_argument("--epsilon-high", type=float, default=0.28)
    ap.add_argument("--max-staleness", type=int, default=1)
    ap.add_argument("--save-steps", type=int, default=10)
    ap.add_argument("--ablate", nargs="*", default=None, help="prompt variants to compare; no training")
    ap.add_argument("--ablate-train-tasks", type=int, default=40, help="dev tasks per tier")
    ap.add_argument("--dev-split", default="train_easy", help="split the ablation's dev set is drawn from")
    ap.add_argument("--dev-tasks", type=int, default=0, help="dev tasks per tier in the before/after rollout evals")
    ap.add_argument("--dev-tiers", default="easy")
    ap.add_argument("--max-long", type=int, default=0,
                    help="with 'long' in --train-tiers: keep only the first N long-horizon training tasks (0: all)")
    ap.add_argument("--train-tiers", default="", help="train on these tiers of the train split (a split made in the "
                                                     "Job, e.g. easy,medium -> train_easy_medium); overrides --split")
    ap.add_argument("--ablate-configs", nargs="*", default=None, help="design:prompt pairs to compare; no training")
    ap.add_argument("--design", default="", help="swarm design for training and evals (widesec.agents.DESIGNS)")
    ap.add_argument("--loo-weight", type=float, default=0.0)
    ap.add_argument("--critical-path-weight", type=float, default=0.0)
    ap.add_argument("--spawn-cost-weight", type=float, default=0.0)
    ap.add_argument("--alloc-weight", type=float, default=0.0)
    ap.add_argument("--discovery-weight", type=float, default=0.0)
    ap.add_argument("--overlap-weight", type=float, default=0.0)
    ap.add_argument("--adherence-weight", type=float, default=0.0)
    ap.add_argument("--trainer-gpus", type=int, default=1, help="data-parallel trainer processes (on the GPUs after vLLM's)")
    ap.add_argument("--vllm-gpus", type=int, default=1, help="vLLM data-parallel engines, one GPU each (GPUs 0..N-1); "
                                                             "each team is pinned to one engine (prefix cache)")
    ap.add_argument("--fold-at", type=float, default=0.0, help="fold old tool results in training like the benchmark "
                                                                "runner (0.8); 0 keeps the grow-only context")
    ap.add_argument("--row-slots", type=float, default=0.0, help="training rows per agent slot (train.py --row-slots)")
    ap.add_argument("--group-size", type=int, default=8, help="attempts per task (GRPO group)")
    ap.add_argument("--in-job-evals", choices=["both", "final", "none"], default="both",
                    help="benchmark evals inside this Job (before/after training); 'none' leaves them to a follower Job")
    ap.add_argument("--max-restarts", type=int, default=3, help="in-Job resumes after vLLM dies mid-training")
    ap.add_argument("--vllm-async", action="store_true", help="keep vLLM's async scheduling (off by default: it hung)")
    ap.add_argument("--start-offset", type=int, default=0,
                    help="updates the --init-from policy already had: checkpoints are numbered from it, --updates is the "
                         "run's overall target, and the task order continues instead of replaying the first tasks")
    ap.add_argument("--init-from", default="", help="start from this checkpoint (e.g. /runs/widesec/<run>/train/checkpoint-40)")
    ap.add_argument("--unseen-only", action="store_true",
                    help="continued training: drop tasks any earlier run trained on, and the long-horizon eval's universes")
    ap.add_argument("--long-horizon", action="store_true", help="also evaluate on the long-horizon tasks (bench/lh)")
    ap.add_argument("--clean-split", action="store_true",
                    help="drop training tasks that share a company set or a gold cell with the benchmark")
    a = ap.parse_args()
    raise_nofile()
    out = Path("/workspace/outputs") / a.name
    out.mkdir(parents=True, exist_ok=True)
    LOCAL.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    db = LOCAL / "widesec.sqlite"
    shutil.copyfile(DATA / "index" / "widesec.sqlite", db)
    tasks = LOCAL / "tasks"
    shutil.copytree(DATA / "tasks", tasks, dirs_exist_ok=True)
    import gzip
    for gz in tasks.glob("*.jsonl.gz"):  # v2 splits are stored gzipped; the server and trainer read .jsonl
        with gzip.open(gz, "rb") as src, open(gz.with_suffix(""), "wb") as dst:
            shutil.copyfileobj(src, dst)
        gz.unlink()
    shutil.copyfile(SRC / "bench" / "v1" / "tasks.jsonl", tasks / "bench.jsonl")  # a server split; never in the bucket
    lh_file = SRC / "bench" / "lh" / "tasks.jsonl"
    if lh_file.exists():
        shutil.copyfile(lh_file, tasks / "lh.jsonl")
    model_path = a.model
    if a.init_from:  # continued training: the checkpoint, copied to local disk, is both the policy and vLLM's model
        dst = LOCAL / "init"
        t1 = time.time()
        shutil.copytree(a.init_from, dst, ignore=shutil.ignore_patterns("optimizer.pt", "rng_state*", "scheduler.pt"),
                        dirs_exist_ok=True)
        add_processor_files(dst, a.model)
        model_path = str(dst)
        log(f"initial policy {a.init_from} copied in {time.time() - t1:.0f} s")
    if a.train_tiers:  # the same mixed split for every config: these tiers of `train`, in file order
        tiers = a.train_tiers.split(",")
        a.split = "train_" + "_".join(tiers) + ("_clean" if a.clean_split else "")
        bench_sets, bench_cells = set(), set()
        seen_ids = set(json.loads((SRC / "bench" / "lh" / "seen_train_ids.json").read_text())) if a.unseen_only else set()
        hold = set(json.loads((SRC / "bench" / "lh" / "tasks.holdout.json").read_text())) if a.unseen_only else set()
        lh_ciks = ({r["cik"] for line in lh_file.open() for r in json.loads(line)["rows"]}
                   if a.unseen_only and lh_file.exists() else set())

        def unseen_drop(t: dict) -> bool:
            """Already trained on by an earlier run, on a long-horizon universe, or (medium/hard) mostly the
            long-horizon tasks' companies: continued training must not see what it is evaluated on."""
            if t["id"] in seen_ids:
                return True
            if json.dumps({k: v for k, v in t["spec"].items() if k != "columns"}, sort_keys=True) in hold:
                return True
            ciks = {r["cik"] for r in t["rows"]}
            return t.get("tier") != "easy" and len(ciks & lh_ciks) > 0.5 * len(ciks)
        for line in (tasks / "bench.jsonl").open():
            b = json.loads(line)
            bench_sets.add(frozenset(r.get("cik") for r in b["rows"]))
            bench_cells |= {(r.get("cik"), c) for r in b["rows"] for c in b["columns"]}
        kept = dropped = n_long = 0
        sources = [tasks / "train.jsonl"]
        if "long" in tiers and (tasks / "train_long.jsonl").exists():
            sources.append(tasks / "train_long.jsonl")  # long-horizon training unions (benchmark cells already ungraded)
        with (tasks / f"{a.split}.jsonl").open("w") as f:
            for line in (l for src in sources for l in src.open()):
                t = json.loads(line)
                if t.get("tier") not in tiers:
                    continue
                if t.get("tier") == "long":  # built clean (see widesec.build.long_horizon --train): keep as is
                    if a.max_long and n_long >= a.max_long:
                        continue  # the file is in random order (built with a seed): the first N are a random sample
                    f.write(line)
                    kept += 1
                    n_long += 1
                    continue
                if a.clean_split and (frozenset(r.get("cik") for r in t["rows"]) in bench_sets or
                                      {(r.get("cik"), c) for r in t["rows"] for c in t["columns"]} & bench_cells):
                    dropped += 1
                    continue
                if a.unseen_only and unseen_drop(t):
                    dropped += 1
                    continue
                f.write(line)
                kept += 1
        log(f"training split {a.split}: {kept} tasks ({n_long} long-horizon)" + (f", {dropped} dropped for benchmark overlap" if a.clean_split else ""))
    log(f"index copied to local disk in {time.time() - t0:.0f} s ({db.stat().st_size / 1e9:.1f} GB)")

    # one team timeout for the server's submit barrier and the trainer's client, which waits it out
    env = {**os.environ, "PYTHONPATH": f"{SRC}:{SRC / 'openenv'}:{SRC.parent / 's3'}", "WIDESEC_TEAM_TIMEOUT_S": "1800",
           # the Job container caps total threads (~5k): keep math libraries from starting a pool per process
           "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "8"), "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS", "8")}

    def count_threads():  # every 2 min: total threads in the container, and the limit, to catch the cap early
        lim = Path("/sys/fs/cgroup/pids.max")
        while True:
            try:
                n = sum(len(os.listdir(f"/proc/{p}/task")) for p in os.listdir("/proc") if p.isdigit()
                        and os.path.isdir(f"/proc/{p}/task"))
                with (out / "threads.log").open("a") as f:
                    f.write(f"{time.strftime('%H:%M:%S')} threads={n} pids.max={lim.read_text().strip() if lim.exists() else '?'}\n")
            except OSError:
                pass
            time.sleep(120)

    threading.Thread(target=count_threads, daemon=True).start()
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "widesec_openenv.server:app", "--host", "127.0.0.1", "--port", str(ENV_PORT),
         "--log-level", "warning"], cwd=SRC, stdout=(out / "env.log").open("w"), stderr=subprocess.STDOUT,
        env={**env, "WIDESEC_DB": str(db), "WIDESEC_TASKS_DIR": str(tasks), "MAX_CONCURRENT_ENVS": "2048",
             # ablations keep dev-set transcripts with graded cells for reading (training tasks are public data)
             # graded cells, table, board and tool log in team results, for the audits (train.py strips them from
             # episodes.jsonl; benchmark transcripts stay under /workspace/private, never synced)
             "WIDESEC_RESULT_DETAIL": "1"})
    def start_vllm(model_path: str, log_name: str = "vllm.log") -> subprocess.Popen:
        return subprocess.Popen(
        [str(Path(sys.executable).parent / "vllm"), "serve", model_path, "--host", "127.0.0.1", "--port", str(VLLM_PORT),
         "--served-model-name", a.model, *([model_path] if model_path != a.model else []), "--max-model-len", "40960", "--max-num-seqs", "256",
         "--enable-prefix-caching", "--dtype", "bfloat16", "--gpu-memory-utilization", "0.85",
         "--logprobs-mode", "processed_logprobs", "--weight-transfer-config", '{"backend":"nccl"}',
         "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder", "--reasoning-parser", "qwen3",
         "--api-server-count", "1", *(["--data-parallel-size", str(a.vllm_gpus)] if a.vllm_gpus > 1 else []),
         # async scheduling's batch-queue path hung a data-parallel engine 8 times on 2026-12-07/08 ("RPC call to
         # sample_tokens timed out" in step_with_batch_queue -> EngineDeadError): synchronous scheduling by default
         *([] if a.vllm_async else ["--no-async-scheduling"])],
        stdout=(out / log_name).open("w"), stderr=subprocess.STDOUT,
        env={**env, "CUDA_VISIBLE_DEVICES": ",".join(str(i) for i in range(a.vllm_gpus)), "VLLM_SERVER_DEV_MODE": "1"})

    vllm = start_vllm(model_path)
    summary = {"name": a.name, "args": vars(a)}
    try:
        wait_for(f"http://127.0.0.1:{ENV_PORT}/health", server, "env server", 600)
        wait_for(f"http://127.0.0.1:{VLLM_PORT}/v1/models", vllm, "vLLM")
        if a.ablate_configs:
            summary["ablation"] = run_rollout_eval(out / "ablate", a, tasks, ["base"], env,
                                                   train_tasks=a.ablate_train_tasks, configs=a.ablate_configs)
            (out / "summary.json").write_text(json.dumps(summary, indent=2))
            log(f"ablation: {json.dumps(summary['ablation'])}")
            return
        if a.ablate is not None:
            prompts = a.ablate or ["base", "protocol", "tools", "protocol_tools", "rule_tools"]
            summary["ablation"] = run_rollout_eval(out / "ablate", a, tasks, prompts, env,
                                                   train_tasks=a.ablate_train_tasks)
            (out / "summary.json").write_text(json.dumps(summary, indent=2))
            log(f"ablation: {json.dumps(summary['ablation'])}")
            return
        cfg = [f"{a.design}:{a.prompt}"] if a.design else None
        if a.design:
            a.eval_designs = a.design
        if a.in_job_evals == "both":
            summary["rollout_step0"] = run_rollout_eval(out / "rollout-step0", a, tasks, [a.prompt], env, configs=cfg,
                                                        train_tasks=a.dev_tasks, traj=PRIVATE / "traj" / "step0")
            audit(out, "step0", env)
            log(f"rollout eval step 0: {summary['rollout_step0']}")
            summary["eval_step0"] = run_eval(out / "eval-step0", a.model, a.eval_designs, a.eval_tiers, a.eval_seeds, db,
                                             env, a.prompt)
            if a.long_horizon and (tasks / "lh.jsonl").exists():
                summary["eval_step0_lh"] = run_eval(out / "eval-step0-lh", a.model, a.eval_designs, "long", a.eval_seeds,
                                                    db, env, a.prompt, tasks / "lh.jsonl")
            log(f"eval step 0: {summary['eval_step0']}")
            (out / "summary.json").write_text(json.dumps(summary, indent=2))

        # early stopping from a follower Job: it writes widesec/<name>/STOP to the runs bucket; poll it into a local file
        stop_file = out / "train" / "STOP"
        stop_poll = threading.Event()

        def poll_stop():
            dst = f"hf://buckets/{os.environ.get('OUT_BUCKET', 'AdithyaSK/swarm-rl-runs')}/widesec/{a.name}/STOP"
            while not stop_poll.wait(120):
                r = subprocess.run(["hf", "buckets", "cp", dst, str(stop_file)], capture_output=True, text=True)
                if r.returncode == 0 and stop_file.exists():
                    log(f"STOP marker found: {stop_file.read_text()[:300]}")
                    return

        (out / "train").mkdir(parents=True, exist_ok=True)
        threading.Thread(target=poll_stop, daemon=True).start()

        launcher = ([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", str(a.trainer_gpus)]
                    if a.trainer_gpus > 1 else [sys.executable])
        def train_cmd(model_path: str, offset: int) -> list[str]:
            return [*launcher, "-m", "widesec.train.train", "--model", model_path, "--mode", a.mode,
                 "--agents", str(a.agents), "--env-url", f"http://127.0.0.1:{ENV_PORT}",
                 "--vllm-url", f"http://127.0.0.1:{VLLM_PORT}", "--split", a.split,
                 "--tasks", str(tasks / f"{a.split}.jsonl"), "--teams-per-update", str(a.teams_per_update),
                 "--updates", str(a.updates - offset), "--step-offset", str(offset), "--concurrent-teams", str(a.concurrent_teams),
                 "--max-tool-calls", str(a.max_tool_calls), "--context", str(a.context), "--lr", str(a.lr),
                 "--save-steps", str(a.save_steps), "--report-to", "none", "--output", str(out / "train"),
                 "--prompt", a.prompt, "--collab-weight", str(a.collab_weight), "--epsilon", str(a.epsilon),
                 "--epsilon-high", str(a.epsilon_high), "--max-staleness", str(a.max_staleness),
                 *(["--design", a.design] if a.design else []), "--loo-weight", str(a.loo_weight),
                 "--critical-path-weight", str(a.critical_path_weight),
                 "--spawn-cost-weight", str(a.spawn_cost_weight), "--alloc-weight", str(a.alloc_weight), "--discovery-weight", str(a.discovery_weight), "--overlap-weight", str(a.overlap_weight),
                 "--adherence-weight", str(a.adherence_weight), "--fold-at", str(a.fold_at),
                 "--row-slots", str(a.row_slots), "--dp-size", str(a.vllm_gpus), "--stop-file", str(stop_file),
                 "--group-size", str(a.group_size)]

        def vllm_died(log_name: str) -> bool:
            if vllm.poll() is not None:
                return True
            try:
                tail = (out / log_name).read_text(errors="ignore")[-200_000:]
            except OSError:
                return False
            if "EngineDeadError" in tail:
                return True
            try:  # alive but not serving (a hung engine) also counts
                return httpx.get(f"http://127.0.0.1:{VLLM_PORT}/health", timeout=20).status_code >= 500
            except httpx.HTTPError:
                return True

        def free_vllm_gpus(timeout: float = 300) -> None:
            """A hung engine worker ignores SIGTERM and keeps its GPU memory, so a restarted vLLM failed with "Free
            memory on device cuda:1 (4.15/139.8 GiB)" (2026-12-08). Kill the old server and workers hard, then any
            process still on vLLM's GPUs, and wait until their memory is actually free."""
            for sig in ("-TERM", "-KILL"):
                for pat in ("vllm serve", "VLLM::"):  # the API server and its engine-core/worker children
                    subprocess.run(["pkill", sig, "-f", pat], check=False)
                time.sleep(10)
            gpus = ",".join(str(i) for i in range(a.vllm_gpus))
            t0 = time.time()
            while time.time() - t0 < timeout:
                q = subprocess.run(["nvidia-smi", "-i", gpus, "--query-compute-apps=pid", "--format=csv,noheader"],
                                   capture_output=True, text=True).stdout.split()
                for pid in {int(x) for x in q if x.strip().isdigit()} - {os.getpid()}:
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except OSError:
                        pass
                used = subprocess.run(["nvidia-smi", "-i", gpus, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                      capture_output=True, text=True).stdout.split()
                if used and all(int(u) < 4096 for u in used if u.isdigit()):
                    log(f"vLLM GPUs free after {time.time() - t0:.0f} s (MiB used: {' '.join(used)})")
                    return
                time.sleep(10)
            log(f"vLLM GPUs still busy after {timeout:.0f} s; starting vLLM anyway")

        def latest_ckpt(after: int) -> tuple[int, Path] | None:
            best = None
            for c in (out / "train").glob("checkpoint-*"):
                try:
                    n = int(c.name.split("-")[1])
                except ValueError:
                    continue
                if n > after and (c / "model.safetensors").exists() and (best is None or n > best[0]):
                    best = (n, c)
            return best

        # vLLM's data-parallel engines sometimes hang ("RPC call to sample_tokens timed out", EngineDeadError) and the
        # trainer then fails on its next weight sync: three runs lost hours to this on 2026-12-07/08. Resume inside the
        # Job instead: restart vLLM on the latest checkpoint and train the remaining updates (weights only, as the
        # manual relaunches did; checkpoints keep one global numbering through --step-offset).
        offset, restarts, vlog, t1 = a.start_offset, 0, "vllm.log", time.time()
        while True:
            train = train_cmd(model_path, offset)
            log("train: " + " ".join(train[3:]))
            with (out / "train.log").open("a") as f:
                proc = subprocess.Popen(train, cwd=SRC, env={**env, "CUDA_VISIBLE_DEVICES": ",".join(
                    str(a.vllm_gpus + i) for i in range(a.trainer_gpus))}, stdout=f, stderr=subprocess.STDOUT,
                                        start_new_session=True)
                dead_since = None
                while proc.poll() is None:  # the trainer retries a dead vLLM for a long time: stop it ourselves
                    time.sleep(30)
                    if vllm_died(vlog):
                        dead_since = dead_since or time.time()
                        if time.time() - dead_since > 90:
                            log("vLLM is dead while the trainer still runs: stopping the trainer")
                            os.killpg(proc.pid, signal.SIGTERM)
                            try:
                                proc.wait(timeout=120)
                            except subprocess.TimeoutExpired:
                                os.killpg(proc.pid, signal.SIGKILL)
                                proc.wait()
                    else:
                        dead_since = None
                status = proc.returncode
            if status == 0 or stop_file.exists() or restarts >= a.max_restarts or not vllm_died(vlog):
                break
            ck = latest_ckpt(offset)
            restarts += 1
            log(f"train exit {status} with vLLM dead: in-Job restart {restarts}/{a.max_restarts} from "
                f"{ck[1] if ck else model_path} (offset {ck[0] if ck else offset})")
            vllm.terminate()
            try:
                vllm.wait(timeout=120)
            except subprocess.TimeoutExpired:
                vllm.kill()
            free_vllm_gpus()
            if ck:
                offset, dst = ck[0], LOCAL / f"init-r{restarts}"
                shutil.copytree(ck[1], dst, ignore=shutil.ignore_patterns("optimizer.pt", "rng_state*", "scheduler.pt"),
                                dirs_exist_ok=True)
                add_processor_files(dst, a.model)
                model_path = str(dst)
            vlog = f"vllm-r{restarts}.log"
            vllm = start_vllm(model_path, vlog)
            wait_for(f"http://127.0.0.1:{VLLM_PORT}/v1/models", vllm, "vLLM")
        summary["train"] = {"exit": status, "minutes": round((time.time() - t1) / 60, 1), "restarts": restarts}
        by_version = defaultdict(list)
        ep_path = out / "train" / "episodes.jsonl"
        if ep_path.exists():
            for line in ep_path.open():
                r = json.loads(line)
                by_version[r.get("model_version", 0)].append((r.get("team_result") or {}).get("f1", 0.0))
        summary["train"]["f1_by_policy_version"] = {str(k): {"f1": round(sum(v) / len(v), 4), "teams": len(v)}
                                                    for k, v in sorted(by_version.items())}
        log(f"train exit {status}: {summary['train']}")
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        stop_poll.set()
        if status == 0 and a.in_job_evals != "none":
            summary["rollout_final"] = run_rollout_eval(out / "rollout-final", a, tasks, [a.prompt], env, configs=cfg,
                                                        train_tasks=a.dev_tasks, traj=PRIVATE / "traj" / "final")
            audit(out, "final", env)
            log(f"rollout eval final: {summary['rollout_final']}")
            summary["eval_final"] = run_eval(out / "eval-final", a.model, a.eval_designs, a.eval_tiers, a.eval_seeds,
                                             db, env, a.prompt)
            if a.long_horizon and (tasks / "lh.jsonl").exists():
                summary["eval_final_lh"] = run_eval(out / "eval-final-lh", a.model, a.eval_designs, "long", a.eval_seeds,
                                                    db, env, a.prompt, tasks / "lh.jsonl")
            log(f"eval final: {summary['eval_final']}")
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        if status:
            sys.exit(status)
    finally:
        for p in (server, vllm):
            p.terminate()


if __name__ == "__main__":
    main()
