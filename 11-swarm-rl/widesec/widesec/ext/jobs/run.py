"""Inside an HF Job: run an external-benchmark eval plan.

plan.json:
    {"policies": {"talk3-100": "/runs/widesec/widesec-big-talk3/train/checkpoint-100", "base": "Qwen/Qwen3.5-4B"},
     "evals": [{"name": "bcp-matrix", "bench": "browsecomp_plus", "limit": 100, "sample": true, "seeds": 1,
                "models": ["gpt-oss-120b@solo", "talk3-100@talk3+solo", "base"], "setups": ["solo", "talk3"],
                "turns": 0, "context": 28672, "episodes": 48}]}

Each policy gets one GPU and a vLLM server (as widesec/train/jobs/eval_ckpts.py); a model entry naming a policy label is
rewritten to label=URL. Benchmarks are prepared once (BrowseComp-Plus: the official BM25 index and the decrypted
queries). Each eval is one `widesec.ext.evaluate` process; all evals run at once. Outputs under /workspace/private/<eval>
(transcripts hold questions and gold-bearing judge text, so they go only to the private bucket).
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
LOCAL, PRIVATE = Path("/workspace/local"), Path("/workspace/private")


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


def serve(i: int, label: str, path, out: Path) -> tuple[subprocess.Popen, str]:
    """`path`: a checkpoint dir or hub id served as Qwen/Qwen3.5-4B (the qwen3.5-4b spec), or a dict {"path", "spec",
    "tool_parser"} for another model (served under its spec's model name, its own tokenizer)."""
    served, tokenizer, parser = "Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-4B", "qwen3_coder"
    reasoning, max_len, mm, util = "qwen3", 40960, True, "0.85"
    if isinstance(path, dict):
        from ...models import MODELS
        from .. import models as _ext_models  # noqa: F401

        served = MODELS[path["spec"]].model
        tokenizer, parser = path["path"], path.get("tool_parser", "hermes")
        reasoning, max_len = path.get("reasoning_parser", "qwen3"), path.get("max_model_len", 40960)
        util = str(path.get("gpu_memory_utilization", 0.85))
        mm = path.get("multimodal", False)
        path = path["path"]
    if path.startswith("/"):
        dst = LOCAL / "ckpt" / label
        shutil.copytree(path, dst, ignore=shutil.ignore_patterns("optimizer.pt", "rng_state*", "scheduler.pt"),
                        dirs_exist_ok=True)
        path = str(dst)
    port = 8200 + i
    proc = subprocess.Popen(
        [os.environ.get("VLLM_BIN", str(Path(sys.executable).parent / "vllm")), "serve", path, "--host", "127.0.0.1", "--port", str(port),
         "--served-model-name", served, "--tokenizer", tokenizer, "--max-model-len", str(max_len),
         "--max-num-seqs", "512", "--enable-prefix-caching", "--dtype", "bfloat16", "--gpu-memory-utilization", util,
         "--enable-auto-tool-choice", "--tool-call-parser", parser]
        + (["--reasoning-parser", reasoning] if reasoning else [])  # "" for models without a thinking channel
        + (["--limit-mm-per-prompt", '{"image": 0, "video": 0}'] if mm else []),
        stdout=(out / f"vllm-{label}.log").open("w"), stderr=subprocess.STDOUT,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": str(i)})
    return proc, f"http://127.0.0.1:{port}/v1"


def prep_browsecomp_plus() -> dict:
    idx = LOCAL / "bcp-index"
    if not (idx / "bm25").exists():
        t0 = time.time()
        subprocess.run(["hf", "download", "Tevatron/browsecomp-plus-indexes", "--repo-type", "dataset", "--include",
                        "bm25/*", "--local-dir", str(idx)], check=True)
        log(f"BM25 index downloaded in {time.time() - t0:.0f} s")
    q = PRIVATE / "bcp" / "queries.jsonl"
    if not q.exists():
        subprocess.run([sys.executable, "-m", "widesec.ext.browsecomp_plus", "prep", "--out", str(q.parent)], cwd=SRC,
                       check=True)
    return {"queries": str(q), "index": str(idx / "bm25")}


def prep_widesec() -> dict:
    """Wide SEC (bench v1, long-horizon): the index from the data bucket (/data), the private task files (/srcpriv)."""
    db = LOCAL / "widesec.sqlite"
    if not db.exists():
        shutil.copyfile("/data/index/widesec.sqlite", db)
    tasks = {}
    for name, rel in (("v1", "bench/v1/tasks.jsonl"), ("lh", "bench/lh/tasks.jsonl")):
        for root in (Path("/srcpriv/widesec"), SRC):
            if (root / rel).exists():
                tasks[name] = str(root / rel)
                break
    return {"db": str(db), "tasks": tasks}


def prep_financebench() -> dict:
    from ..financebench import prep

    p = prep(str(LOCAL / "fb"))
    return {"questions": p["questions"], "index": p["index"]}  # an eval may pick {"index": index_linked} instead


def prep_qampari() -> dict:
    from ..qampari import prep

    return prep(str(LOCAL / "qampari"))


def prep_trqa() -> dict:
    from ..trqa import prep

    return prep(str(LOCAL / "trqa"))


PREP = {"browsecomp_plus": prep_browsecomp_plus, "widesec": prep_widesec, "financebench": prep_financebench,
        "qampari": prep_qampari, "trqa": prep_trqa}
GPU_TOOLS = ("qampari", "trqa")  # benchmarks whose search runs a model (reranker, E5 encoder) on the spare GPU

SCORE_KEYS = ("task_id", "tier", "bench", "model", "setup", "design", "prompt", "seed", "score", "f1", "precision", "recall",
              "table_success", "confidence", "judge_parse_error", "malformed", "wall_s", "usage", "turns", "calls",
              "tool_counts", "errored", "error")


def scores_only(r: dict) -> dict:
    out = {k: r[k] for k in SCORE_KEYS if k in r}
    out.update({k: v for k, v in r.items() if k.startswith("m_")})
    if r.get("dlat"):
        out["dlat"] = r["dlat"]  # derived latency: timings and token counts only
    out["agents"] = [{k: a.get(k) for k in ("name", "turns", "end", "folds")} for a in r.get("agents") or []]
    if r.get("spawn"):
        out["spawn"] = {k: v for k, v in r["spawn"].items() if k != "tree"}
    return out


def encrypt_bytes(data: bytes) -> bytes:
    """BrowseComp-Plus's own scheme (sha256(canary) XOR, as its dataset): no plain-text question or answer online."""
    import hashlib

    import numpy as np

    from ..browsecomp_plus import CANARY

    key = np.frombuffer(hashlib.sha256(CANARY.encode()).digest(), dtype=np.uint8)
    a = np.frombuffer(data, dtype=np.uint8)
    return (a ^ np.resize(key, a.shape)).tobytes()


def publish(e: dict, out: Path, final: bool = False) -> None:
    """Copy what may leave the Job into /workspace/outputs (synced to the public runs bucket):
    - Wide SEC (v1, lh: private gold): scores only; transcripts stay in the Job;
    - BrowseComp-Plus: scores only in plain text, plus (at the end) the whole run as an encrypted tar.gz;
    - WideSearch, FinSearchComp (public gold): the run as it is, transcripts included."""
    import io
    import tarfile

    dst = out / e["name"]
    if e["bench"] == "widesec":
        for res in (LOCAL / "sec" / e["name"]).glob("*/*/results.jsonl"):
            label, setup = res.parent.parent.name, res.parent.name
            rows = []
            for line in res.open():
                r = json.loads(line)
                r.update({"bench": f"widesec-{e['split']}", "model": label, "setup": setup, "score": r.get("f1")})
                rows.append(json.dumps(scores_only(r)))
            (dst / label / setup).mkdir(parents=True, exist_ok=True)
            (dst / label / setup / "scores.jsonl").write_text("\n".join(rows) + "\n")
        return
    src = PRIVATE / e["name"]
    if e["bench"] == "regrade":  # ids and verdicts only, no question or answer text
        dst.mkdir(parents=True, exist_ok=True)
        for f in ("regraded.jsonl", "summary.json"):
            if (src / f).exists():
                shutil.copy(src / f, dst / f)
        return
    if not (src / "results.jsonl").exists():
        return
    dst.mkdir(parents=True, exist_ok=True)
    if e["bench"] in ("browsecomp_plus", "bcp_official", "trqa"):  # canary benchmarks: no plain text online
        rows = [json.dumps(scores_only(json.loads(l))) for l in (src / "results.jsonl").open()]
        (dst / "scores.jsonl").write_text("\n".join(rows) + "\n")
        if final:
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w:gz") as tar:
                tar.add(src, arcname=e["name"])
            (dst / "run.tar.gz.enc").write_bytes(encrypt_bytes(buf.getvalue()))
    else:
        shutil.copytree(src, dst, dirs_exist_ok=True)


def widesec_cmds(e: dict, prep: dict, urls: dict) -> list[list[str]]:
    """Wide SEC benchmarks run through widesec.evaluate, one process per model x setup (it takes one --prompt and one
    --base-url). Transcripts stay in the Job (/workspace/local/sec); results.jsonl is copied to /workspace/private."""
    from ..prompts import setup as setup_of

    cmds = []
    for m in e["models"]:
        name, _, own = m.partition("@")
        for s in (own.split("+") if own else e.get("setups", ["solo"])):
            design, prompt = setup_of(s)
            cmd = [sys.executable, "-m", "widesec.evaluate", "--db", prep["db"], "--tasks", prep["tasks"][e["split"]],
                   "--out", str(LOCAL / "sec" / e["name"] / name / s), "--designs", design, "--prompt", prompt,
                   "--seeds", str(e.get("seeds", 1)), "--episodes", str(e.get("episodes", 24)),
                   "--context", str(e.get("context", 28672))]
            if name in urls:
                reps = urls[name].split("|")
                cmd += ["--models", "qwen3.5-4b", "--base-url", reps[len(cmds) % len(reps)]]
            else:
                cmd += ["--models", name]
            if e.get("turns"):
                cmd += ["--turns", str(e["turns"])]
            cmds.append(cmd)
    return cmds


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--plan", required=True)
    a = ap.parse_args(argv)
    plan = json.loads(Path(a.plan).read_text())
    out = Path("/workspace/outputs") / a.name
    out.mkdir(parents=True, exist_ok=True)
    LOCAL.mkdir(parents=True, exist_ok=True)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    os.environ.update({"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "TORCHINDUCTOR_COMPILE_THREADS": "1",
                       "TOKENIZERS_PARALLELISM": "false",
                       "JAVA_TOOL_OPTIONS": "-XX:ParallelGCThreads=4 -XX:ConcGCThreads=2 -XX:CICompilerCount=4"})
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    n_pol = sum((v.get("replicas", 1) if isinstance(v, dict) else 1) for v in (plan.get("policies") or {}).values())
    if any(e["bench"] in GPU_TOOLS for e in plan["evals"]):
        # the reranker gets the GPU after the policies' (sharing a GPU with vLLM froze vLLM twice)
        env["CUDA_VISIBLE_DEVICES"] = str(n_pol)
    procs, urls, waits = [], {}, []
    bench_args, failed = {}, set()

    def prep_one(b: str) -> None:
        t0 = time.time()
        try:  # a benchmark whose data cannot be prepared is skipped; the others still run
            bench_args[b] = PREP[b]()
            log(f"prep {b} done in {time.time() - t0:.0f} s")
        except Exception as ex:  # noqa: BLE001
            failed.add(b)
            log(f"prep {b} FAILED, its evals are skipped: {ex!r}"[:600])

    try:
        benches = {("browsecomp_plus" if e["bench"] in ("bcp_official", "regrade") else e["bench"]) for e in plan["evals"]}
        import importlib  # import everything prep needs on this thread first: parallel first imports race (typing)

        for mod in ("tarfile", "urllib.request", "huggingface_hub", "pyarrow.parquet", "fitz", "widesec.ext.qampari",
                    "widesec.ext.financebench", "widesec.ext.browsecomp_plus", "widesec.ext.trqa"):
            try:
                importlib.import_module(mod)
            except ImportError:
                pass
        pt = [threading.Thread(target=prep_one, args=(b,)) for b in benches if b in PREP]  # downloads run meanwhile
        for t in pt:
            t.start()
        gpu = 0
        for label, path in (plan.get("policies") or {}).items():
            reps = path.get("replicas", 1) if isinstance(path, dict) else 1
            if isinstance(path, dict) and "spec" not in path:
                path = path["path"]  # {"path", "replicas"} for the qwen3.5-4b family
            lst = []
            for r in range(reps):  # one vLLM per GPU; replicas of a policy are load-balanced per episode
                p, url = serve(gpu, label if reps == 1 else f"{label}-r{r}", path, out)
                procs.append(p)
                # one engine starting at a time: 7 at once exhausted the container's process limit (fork EAGAIN)
                wait_for(url + "/models", p, f"vLLM {label}#{r}")
                lst.append(url)
                gpu += 1
            urls[label] = "|".join(lst)
        for t in pt:
            t.join()
        plan["evals"] = [e for e in plan["evals"]
                         if ("browsecomp_plus" if e["bench"] in ("bcp_official", "regrade") else e["bench"]) not in failed]
        status = {}

        def one(e: dict) -> None:
            if e["bench"] == "bcp_official":  # BrowseComp-Plus's own gpt-oss loop on a served policy
                name = e["models"][0]
                from ...models import MODELS

                cmd = [sys.executable, "-m", "widesec.ext.bcp_official", "--queries", bench_args["browsecomp_plus"]["queries"],
                       "--index", bench_args["browsecomp_plus"]["index"], "--model-url", urls[name],
                       "--model", MODELS[e["policy_spec"]].model, "--label", name, "--out", str(PRIVATE / e["name"]),
                       "--limit", str(e.get("limit", 100)), "--effort", e.get("effort", "high"),
                       "--concurrency", str(e.get("episodes", 32))] + (["--sample"] if e.get("sample") else [])
                t0 = time.time()
                with (out / f"{e['name']}.log").open("w") as f:
                    r = subprocess.run(cmd, cwd=SRC, env=env, stdout=f, stderr=subprocess.STDOUT)
                status[e["name"]] = {"exit": r.returncode, "wall_s": round(time.time() - t0)}
                log(f"{e['name']} finished: {status[e['name']]}")
                return
            if e["bench"] == "regrade":  # offline re-grade of finished runs with the served judge
                cmd = [sys.executable, "-m", "widesec.ext.regrade", "--judge", e.get("judge", "qwen3-32b"),
                       "--queries", bench_args.get("browsecomp_plus", {}).get("queries", ""), "--runs", *e["runs"],
                       "--out", str(PRIVATE / e["name"]), "--work", str(LOCAL / "regrade-work"),
                       "--validate-fb", str(e.get("validate_fb", 300))]
                t0 = time.time()
                with (out / f"{e['name']}.log").open("w") as f:
                    r = subprocess.run(cmd, cwd=SRC, env={**env, "JUDGE_URL": urls[e["judge_policy"]].split("|")[0]},
                                       stdout=f, stderr=subprocess.STDOUT)
                status[e["name"]] = {"exit": r.returncode, "wall_s": round(time.time() - t0)}
                log(f"{e['name']} finished: {status[e['name']]}")
                return
            if e["bench"] == "widesec":
                t0 = time.time()
                codes = []
                cmds = widesec_cmds(e, bench_args["widesec"], urls)
                with (out / f"{e['name']}.log").open("w") as f:
                    ps = [subprocess.Popen(c, cwd=SRC, env=env, stdout=f, stderr=subprocess.STDOUT) for c in cmds]
                    codes = [p.wait() for p in ps]
                # Wide SEC transcripts hold graded cells (the private gold): they stay in the Job; only results leave
                for res in (LOCAL / "sec" / e["name"]).glob("*/*/results.jsonl"):
                    dst = PRIVATE / e["name"] / res.parent.parent.name / res.parent.name
                    dst.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(res, dst / "results.jsonl")
                status[e["name"]] = {"exit": max(codes, default=0), "wall_s": round(time.time() - t0)}
                log(f"{e['name']} finished: {status[e['name']]}")
                return
            models = []
            for m in e["models"]:
                name, at, own = m.partition("@")
                models.append(f"{name}={urls[name]}" + (at + own) if name in urls else m)
            if e.get("policy_spec"):
                cmd_extra = ["--policy-spec", e["policy_spec"]]
            else:
                cmd_extra = []
            ba = {**bench_args.get(e["bench"], {}), **e.get("bench_args", {})}
            if e["bench"] == "trqa":  # the split picks the corpus and its index
                c = "ecommerce" if e.get("split") == "ecommerce" else "wiki"
                ba = {"data": ba["data"], "split": e.get("split", "wiki2"), **ba["corpora"][c], **e.get("bench_args", {})}
            if e["bench"] == "financebench" and e.get("corpus") == "linked":
                ba["index"] = str(LOCAL / "fb" / "index-linked")
            cmd = [sys.executable, "-m", "widesec.ext.evaluate", "--bench", e["bench"], "--bench-args", json.dumps(ba),
                   "--out", str(PRIVATE / e["name"]), "--models", *models, "--setups", *e.get("setups", ["solo"]),
                   "--seeds", str(e.get("seeds", 1)), "--episodes", str(e.get("episodes", 32)),
                   "--context", str(e.get("context", 32768))]
            for k in ("limit", "turns", "split", "sample_seed", "prompt", "max_output_tokens"):
                if e.get(k):
                    cmd += [f"--{k.replace('_', '-')}", str(e[k])]
            if e.get("sample"):
                cmd.append("--sample")
            cmd += cmd_extra
            log(" ".join(cmd))
            t0 = time.time()
            # a judge served in this Job (judge_policy) grades BrowseComp-Plus / FinanceBench: no API key leaves it
            env_e = {**env, **{k: str(v) for k, v in (e.get("env") or {}).items()}}  # per-eval switches, e.g. WIDESEC_FOLD_TO
            if e.get("judge_policy"):
                env_e["JUDGE_URL"] = urls[e["judge_policy"]].split("|")[0]
            with (out / f"{e['name']}.log").open("w") as f:
                r = subprocess.run(cmd, cwd=SRC, env=env_e, stdout=f, stderr=subprocess.STDOUT)
            status[e["name"]] = {"exit": r.returncode, "wall_s": round(time.time() - t0)}
            log(f"{e['name']} finished: {status[e['name']]}")

        threads = [threading.Thread(target=one, args=(e,)) for e in plan["evals"]]
        for t in threads:
            t.start()
        while any(t.is_alive() for t in threads):  # partial results leave every few minutes
            for t in threads:
                t.join(timeout=240 / max(1, len(threads)))
            try:  # resource trace, to tell a hang from memory pressure
                mem = subprocess.run(["free", "-g"], capture_output=True, text=True).stdout.splitlines()[1]
                gpu = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader"],
                                     capture_output=True, text=True).stdout.strip().replace("\n", "; ")
                nthr = len(list(Path("/proc").glob("[0-9]*/task/*")))
                cap = Path("/sys/fs/cgroup/pids.max")  # HF Jobs: about 5k processes + threads per job
                cap = cap.read_text().strip() if cap.exists() else "?"
                log(f"resources: ram {' '.join(mem.split()[1:4])} GB (total used free); threads {nthr}/{cap}; gpu {gpu}")
            except Exception:  # noqa: BLE001
                pass
            for e in plan["evals"]:
                try:
                    publish(e, out)
                except Exception as ex:  # noqa: BLE001
                    log(f"publish {e['name']} failed: {ex!r}")
        for e in plan["evals"]:
            publish(e, out, final=True)
        (out / "status.json").write_text(json.dumps(status, indent=2))
    finally:
        for p in procs:
            p.terminate()


if __name__ == "__main__":
    main(sys.argv[1:])
