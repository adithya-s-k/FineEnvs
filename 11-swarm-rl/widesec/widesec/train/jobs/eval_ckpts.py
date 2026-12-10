"""Inside an HF Job: evaluate several policies (base model, run checkpoints) side by side, with transcripts and an audit.

One GPU per policy. For each: vLLM serving the policy, then
1. the training rollout path (`rollout_eval`) on the benchmark (all --tiers, --seeds seeds) and on the first
   --train-tasks training tasks (--train-seeds seeds), transcripts kept;
2. the benchmark's own runner (`widesec.evaluate`, folding) on the same benchmark tasks.
Then `widesec.train.audit` over all transcripts.

The output bucket is public, so benchmark transcripts (they hold graded cells, i.e. the gold answers) stay in the Job
under /workspace/private; only their scores and the audit's aggregate numbers are synced. Training-task transcripts
(the training data is public) are synced in full for reading.

    run.py --eval-ckpts base=Qwen/Qwen3.5-4B step10=/runs/widesec/<run>/train/checkpoint-10 ... --prompt rule_tools
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

SRC = Path(__file__).resolve().parents[3]
DATA, LOCAL, PRIVATE = Path("/data"), Path("/workspace/local"), Path("/workspace/private")
ENV_PORT = 8100


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def wait_for(url: str, proc, what: str, timeout: float = 2400) -> None:
    import httpx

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


def local_copy(path: str, label: str) -> str:
    """Bucket-mounted checkpoints are copied to local disk (vLLM's random reads over the mount are slow); the
    optimizer state is skipped. Hub ids are returned as they are."""
    if not path.startswith("/"):
        return path
    dst = LOCAL / "ckpt" / label
    t0 = time.time()
    shutil.copytree(path, dst, ignore=shutil.ignore_patterns("optimizer.pt", "rng_state*", "scheduler.pt"),
                    dirs_exist_ok=True)
    log(f"{label}: copied {path} in {time.time() - t0:.0f} s")
    return str(dst)


def one_policy(i: int, label: str, path: str, a, out: Path, db: Path, tasks: Path, env: dict, results: dict) -> None:
    """`path` may carry its own swarm setup: `path@design:prompt` or `path@design:prompt:calls` (calls: each agent's
    tool-call budget, for budget sweeps; the unified eval scores every setup the same way: cell F1 on the same tasks
    and seeds, no training bonuses, plus cost)."""
    import copy

    a = copy.copy(a)
    if "@" in path:
        path, setup = path.rsplit("@", 1)
        a.design, _, a.prompt = setup.partition(":")
        a.prompt, _, calls = a.prompt.partition(":")
        if calls:
            a.max_tool_calls, a.budget_override = int(calls), True
    port = 8200 + i
    try:
        model = local_copy(path, label)
        vllm = subprocess.Popen(
            [str(Path(sys.executable).parent / "vllm"), "serve", model, "--host", "127.0.0.1", "--port", str(port),
             "--served-model-name", a.served_name, "--tokenizer", a.tokenizer, "--max-model-len", "40960",
             "--max-num-seqs", "256", "--enable-prefix-caching", "--dtype", "bfloat16", "--gpu-memory-utilization",
             "0.85", "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder", "--reasoning-parser", "qwen3",
             "--limit-mm-per-prompt", '{"image": 0, "video": 0}'],
            stdout=(out / f"vllm-{label}.log").open("w"), stderr=subprocess.STDOUT,
            env={**env, "CUDA_VISIBLE_DEVICES": str(i)})
        try:
            wait_for(f"http://127.0.0.1:{port}/v1/models", vllm, f"vLLM {label}")
            common = [sys.executable, "-m", "widesec.train.rollout_eval", "--env-url", f"http://127.0.0.1:{ENV_PORT}",
                      "--vllm-url", f"http://127.0.0.1:{port}", "--model", a.tokenizer, "--served-name", a.served_name,
                      "--agents", str(a.agents), "--context", str(a.context), "--max-tool-calls", str(a.max_tool_calls),
                      "--configs", f"{a.design}:{a.prompt}", "--concurrency", str(a.concurrent_teams)]
            runs = [] if a.fast else [  # (what, extra args)
                ("rollout-bench", ["--splits", "bench", "--tasks", str(tasks / "bench.jsonl"), "--tiers", *a.tiers,
                                   "--seeds", str(a.seeds), "--out", str(out / label / "rollout-bench"),
                                   "--traj", str(PRIVATE / "traj" / label)]),
            ]
            if a.train_tasks and not a.fast:
                runs.append(("rollout-train", ["--splits", a.split, "--tasks", str(tasks / f"{a.split}.jsonl"), "--limit",
                                               str(a.train_tasks), "--seeds", str(a.train_seeds), "--out",
                                               str(out / label / "rollout-train"), "--traj", str(out / "traj-train" / label)]))
            if a.long_horizon and (tasks / "lh.jsonl").exists() and not a.fast:
                runs.append(("rollout-lh", ["--splits", "lh", "--tasks", str(tasks / "lh.jsonl"), "--tiers", "long",
                                            "--seeds", str(a.lh_seeds), "--out", str(out / label / "rollout-lh"),
                                            "--traj", str(PRIVATE / "traj" / (label + "-lh"))]))
            for what, extra in runs:
                t0 = time.time()
                with (out / label / f"{what}.log").open("w") as f:
                    subprocess.run(common + extra, cwd=SRC, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
                results.setdefault(label, {})[what] = json.loads((out / label / what / "summary.json").read_text())
                log(f"{label} {what} in {time.time() - t0:.0f} s: {json.dumps(results[label][what])}")
            std_sets = [] if a.select_only else [("bench", tasks / "bench.jsonl", a.tiers, a.seeds)]
            if a.long_horizon and (tasks / "lh.jsonl").exists() and not a.select_only:
                std_sets.append(("lh", tasks / "lh.jsonl", ["long"], a.lh_seeds))
            if a.select_tasks:  # the held-out selection set: checkpoint choice and early stopping read only this
                std_sets.append(("select", Path(a.select_tasks), a.select_tiers, a.select_seeds))
            results.setdefault(label, {})  # --fast skips the rollouts that used to create the entry
            for which, tfile, tiers, seeds in std_sets:  # the benchmark's runner, scores (and cost) only
                ev = [sys.executable, "-m", "widesec.evaluate", "--db", str(db), "--tasks", str(tfile),
                      "--out", str(PRIVATE / "eval" / f"{label}-{which}"), "--models", "qwen3.5-4b", "--designs", a.design,
                      "--tiers", *tiers, "--seeds", str(seeds), "--episodes", str(a.episodes), "--base-url",
                      f"http://127.0.0.1:{port}/v1", "--prompt", a.prompt] + (
                      ["--turns", str(a.max_tool_calls)]
                      if getattr(a, "budget_override", False) or (a.design.startswith("solo") and a.max_tool_calls != 40)
                      else [])
                with (out / label / f"eval-{which}.log").open("w") as f:
                    subprocess.run(ev, cwd=SRC, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
                scores = []
                for line in (PRIVATE / "eval" / f"{label}-{which}" / "results.jsonl").open():
                    r = json.loads(line)
                    scores.append({k: r.get(k) for k in ("task_id", "tier", "seed", "f1", "precision", "recall", "malformed",
                                                        "predicted", "gold", "wall_s", "turns", "dlat")})
                (out / label / f"eval-{which}-scores.jsonl").write_text("\n".join(json.dumps(x) for x in scores) + "\n")
                by = {}
                for x in scores:
                    by.setdefault(x["tier"], []).append(x["f1"] or 0.0)
                results[label][f"eval-{which}"] = {t: round(sum(v) / len(v), 4) for t, v in by.items()}
                results[label][f"eval-{which}-cost"] = {
                    "wall_s": round(sum(x.get("wall_s") or 0 for x in scores) / max(1, len(scores)), 1),
                    "calls": round(sum(x.get("turns") or 0 for x in scores) / max(1, len(scores)), 1),
                    "dlat_s": round(sum((x.get("dlat") or {}).get("latency_s") or 0 for x in scores) / max(1, len(scores)), 1),
                    "serial_s": round(sum((x.get("dlat") or {}).get("serial_s") or 0 for x in scores) / max(1, len(scores)), 1)}
                log(f"{label} eval-{which}: {results[label][f'eval-{which}']}")
                lat = {}  # derived latency (widesec.latency), speedup and team size per tier, next to the score
                for x in scores:
                    d = x.get("dlat") or {}
                    if d.get("latency_s") is not None:
                        lat.setdefault(x["tier"], []).append((d["latency_s"], d.get("speedup") or 1.0, d.get("agents") or 1))
                if lat:
                    results[label][f"dlat-{which}"] = {t: {"latency_s": round(sum(v[0] for v in vs) / len(vs), 1),
                                                         "speedup": round(sum(v[1] for v in vs) / len(vs), 2),
                                                         "agents": round(sum(v[2] for v in vs) / len(vs), 2)}
                                                     for t, vs in lat.items()}
                    log(f"{label} dlat-{which}: {results[label][f'dlat-{which}']}")
        finally:
            vllm.terminate()
    except Exception as e:  # noqa: BLE001
        results.setdefault(label, {})["error"] = f"{type(e).__name__}: {e}"[:800]
        log(f"{label} failed: {e}")


def select_score(entry: dict, key: str) -> float | None:
    """Mean over tiers of one eval's per-tier F1 (`eval-select` by default)."""
    v = (entry or {}).get(key)
    return round(sum(v.values()) / len(v), 4) if isinstance(v, dict) and v else None


def maybe_stop(a, run: str, results: dict, steps: set) -> None:
    """Early stopping: when the selection score has not beaten its best by `--stop-min-delta` for `--stop-patience`
    evaluated checkpoints in a row, write widesec/<run>/STOP to the runs bucket; the training job polls for it, saves
    and ends. The best checkpoint so far is recorded next to it."""
    series = []
    for n in sorted(steps):
        sc = select_score(results.get(f"{run}-step{n}", {}), a.stop_metric)
        if sc is not None:
            series.append((n, sc))
    if len(series) <= a.stop_patience:
        return
    best_i = max(range(len(series)), key=lambda i: series[i][1])
    best_n, best = series[best_i]
    recent = series[-a.stop_patience:]
    if best_i < len(series) - a.stop_patience and all(sc < best + a.stop_min_delta for _, sc in recent):
        marker = Path("/workspace/local") / f"STOP-{run}.json"
        if marker.exists():
            return
        marker.write_text(json.dumps({"best_step": best_n, "best": best, "series": series, "metric": a.stop_metric}))
        dst = f"hf://buckets/{os.environ.get('OUT_BUCKET', 'AdithyaSK/swarm-rl-runs')}/widesec/{run}/STOP"
        r = subprocess.run(["hf", "buckets", "cp", str(marker), dst], capture_output=True, text=True)
        log(f"early stop for {run}: best {best} at step {best_n}, last {a.stop_patience}: {recent} -> {dst} "
            f"({'ok' if r.returncode == 0 else r.stderr[-300:]})")


def follow(a, out: Path, db: Path, tasks: Path, env: dict, results: dict) -> None:
    """Continuous eval: poll training runs' checkpoints in the runs bucket and evaluate each new one as it appears,
    `--gpus` at a time (one GPU each), so every run gets an eval curve while it trains. Ends when every followed run's
    summary records the end of training and all its checkpoints are evaluated (or after --follow-hours)."""
    runs = {}
    for spec in a.follow:
        run, _, setup = spec.partition("@")
        runs[run] = setup
    done: dict = {r: set() for r in runs}
    t_end = time.time() + a.follow_hours * 3600
    while time.time() < t_end:
        todo = []
        for run, setup in runs.items():
            root = Path("/runs/widesec") / run / "train"
            for p in root.glob("checkpoint-*"):
                n = int(p.name.split("-")[1])
                if n not in done[run] and (p / "model.safetensors").exists() and (p / "config.json").exists():
                    todo.append((n, run, setup, p))
        todo.sort()
        if todo:
            time.sleep(120)  # let checkpoints that are still syncing finish
        for k in range(0, len(todo), a.gpus):
            batch = todo[k:k + a.gpus]
            threads = []
            for i, (n, run, setup, p) in enumerate(batch):
                label = f"{run}-step{n}"
                (out / label).mkdir(parents=True, exist_ok=True)
                threads.append(threading.Thread(target=one_policy,
                                                args=(i, label, f"{p}@{setup}", a, out, db, tasks, env, results)))
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            for n, run, setup, p in batch:
                label = f"{run}-step{n}"
                shutil.rmtree(LOCAL / "ckpt" / label, ignore_errors=True)
                done[run].add(n)
                with (out / "audit.log").open("a") as f:
                    subprocess.run([sys.executable, "-m", "widesec.train.audit", "--traj",
                                    f"{label}={PRIVATE / 'traj' / label}", "--out", str(out / f"audit-{label}.json")],
                                   cwd=SRC, env=env, stdout=f, stderr=subprocess.STDOUT)
            (out / "summary.json").write_text(json.dumps(results, indent=2))
            if a.stop_patience:
                for run in runs:
                    maybe_stop(a, run, results, done[run])
        finished = []
        for run in runs:
            sm = Path("/runs/widesec") / run / "summary.json"
            try:
                finished.append(sm.exists() and "train" in json.loads(sm.read_text() or "{}"))
            except json.JSONDecodeError:
                finished.append(False)
        if all(finished) and not todo:
            log("every followed run finished and every checkpoint evaluated")
            return
        time.sleep(240)


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--eval-ckpts", nargs="+", default=[],
                    help="label=path[@design:prompt] (hub id or /runs/... checkpoint dir)")
    ap.add_argument("--prompt", default="rule_tools")
    ap.add_argument("--design", default="team2")
    ap.add_argument("--agents", type=int, default=2)
    ap.add_argument("--context", type=int, default=28672)
    ap.add_argument("--max-tool-calls", type=int, default=40)
    ap.add_argument("--tiers", nargs="+", default=["easy", "medium", "hard"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--split", default="train_easy")
    ap.add_argument("--train-tasks", type=int, default=40)
    ap.add_argument("--train-seeds", type=int, default=2)
    ap.add_argument("--concurrent-teams", type=int, default=24)
    ap.add_argument("--served-name", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--long-horizon", action="store_true", help="also the long-horizon tasks (bench/lh)")
    ap.add_argument("--lh-seeds", type=int, default=2)
    ap.add_argument("--follow", nargs="*", default=[], help="RUN@design:prompt ...: evaluate each new checkpoint of these "
                                                           "training runs as it appears (continuous eval)")
    ap.add_argument("--gpus", type=int, default=4, help="follow mode: checkpoints evaluated at once")
    ap.add_argument("--follow-hours", type=float, default=20.0)
    ap.add_argument("--fast", action="store_true", help="only the benchmark's own runner (folding), no training-harness "
                                                         "rollouts: the eval that is reported, about 3x faster")
    ap.add_argument("--episodes", type=int, default=24, help="episodes in flight per eval")
    ap.add_argument("--select-tasks", default="", help="held-out selection set (task file) for checkpoint choice")
    ap.add_argument("--select-tiers", nargs="+", default=["easy", "medium", "hard", "long"])
    ap.add_argument("--select-seeds", type=int, default=1)
    ap.add_argument("--select-only", action="store_true", help="evaluate only the selection set (no benchmark)")
    ap.add_argument("--stop-patience", type=int, default=0, help="follow mode: evals without improvement before STOP")
    ap.add_argument("--stop-min-delta", type=float, default=0.01)
    ap.add_argument("--stop-metric", default="eval-select", help="results key whose per-tier mean is the score")
    a, _ = ap.parse_known_args(argv)
    out = Path("/workspace/outputs") / a.name
    out.mkdir(parents=True, exist_ok=True)
    LOCAL.mkdir(parents=True, exist_ok=True)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    db = LOCAL / "widesec.sqlite"
    shutil.copyfile(DATA / "index" / "widesec.sqlite", db)
    tasks = LOCAL / "tasks"
    shutil.copytree(DATA / "tasks", tasks, dirs_exist_ok=True)
    import gzip
    for gz in tasks.glob("*.jsonl.gz"):  # v2 splits are stored gzipped; the server and trainer read .jsonl
        with gzip.open(gz, "rb") as src, open(gz.with_suffix(""), "wb") as dst:
            shutil.copyfileobj(src, dst)
        gz.unlink()
    shutil.copyfile(SRC / "bench" / "v1" / "tasks.jsonl", tasks / "bench.jsonl")
    if (SRC / "bench" / "lh" / "tasks.jsonl").exists():
        shutil.copyfile(SRC / "bench" / "lh" / "tasks.jsonl", tasks / "lh.jsonl")
    env = {**os.environ, "PYTHONPATH": f"{SRC}:{SRC / 'openenv'}:{SRC.parent / 's3'}", "WIDESEC_TEAM_TIMEOUT_S": "1800"}
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "widesec_openenv.server:app", "--host", "127.0.0.1", "--port", str(ENV_PORT),
         "--log-level", "warning"], cwd=SRC, stdout=(out / "env.log").open("w"), stderr=subprocess.STDOUT,
        env={**env, "WIDESEC_DB": str(db), "WIDESEC_TASKS_DIR": str(tasks), "MAX_CONCURRENT_ENVS": "2048",
             "WIDESEC_RESULT_DETAIL": "1"})
    results: dict = {}
    try:
        wait_for(f"http://127.0.0.1:{ENV_PORT}/health", server, "env server", 600)
        if a.follow:
            follow(a, out, db, tasks, env, results)
            return
        specs = [s.split("=", 1) for s in a.eval_ckpts]
        for label, _ in specs:
            (out / label).mkdir(parents=True, exist_ok=True)
        threads = [threading.Thread(target=one_policy, args=(i, label, path, a, out, db, tasks, env, results))
                   for i, (label, path) in enumerate(specs)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        (out / "summary.json").write_text(json.dumps(results, indent=2))
        traj = [f"{label}={PRIVATE / 'traj' / label}" for label, _ in specs]
        traj_train = [f"{label}={out / 'traj-train' / label}" for label, _ in specs]
        with (out / "audit.log").open("w") as f:
            subprocess.run([sys.executable, "-m", "widesec.train.audit", "--traj", *traj, "--out",
                            str(out / "audit-bench.json")], cwd=SRC, env=env, stdout=f, stderr=subprocess.STDOUT)
            subprocess.run([sys.executable, "-m", "widesec.train.audit", "--traj", *traj_train, "--out",
                            str(out / "audit-train.json"), "--examples", str(out / "audit-train-examples.md")],
                           cwd=SRC, env=env, stdout=f, stderr=subprocess.STDOUT)
        log("audit written")
    finally:
        server.terminate()
    if any("error" in v for v in results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1:])
