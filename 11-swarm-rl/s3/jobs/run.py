"""Inside an HF Job: serve the policy with vLLM, then train or evaluate. Modelled on 08-math-environments/fineproof.

    python jobs/run.py train --name s3-agg-team --mode team --updates 200
    python jobs/run.py eval  --name s3-agg-team-eval-50 --weights /outputs/s3-agg-team/weights/step-50 --n 1,2,4,8,16

Train: vLLM data-parallel on every GPU but the last (one engine per GPU; teams are pinned to an engine), the trainer
on the last. Eval: vLLM data-parallel on every GPU.

Folders (jobs/entrypoint.sh syncs both to the run's bucket):
- /workspace/outputs/<name>: logs (vllm.log, train.log), episodes.jsonl, Trackio data, weights/step-N (model files of
  every --snapshot-every-th checkpoint, kept for evaluation) -> <bucket>/<name>/, never deleted.
- /workspace/ckpt/<name>: the trainer's output_dir, its latest two full checkpoints -> <bucket>/<name>/ckpt/, mirrored.

A Job submitted again under the same --name resumes: it copies back the outputs and the latest checkpoint whose
trainer_state.json and optimizer are both in the bucket, and serves those weights. Inside a Job, a run whose trainer
or vLLM dies restarts from its latest local checkpoint (--max-restarts).
"""

import argparse
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS, CKPTS, LOCAL = Path("/workspace/outputs"), Path("/workspace/ckpt"), Path("/workspace/local")
BUCKET = os.environ.get("S3_OUTPUT_BUCKET")
BASE_MODEL = "Qwen/Qwen3-0.6B"
TRAINING_STATE = ("optimizer", "scheduler", "rng_state")
MODEL_FILES = re.compile(r"(model.*\.safetensors(\.index\.json)?|config\.json|generation_config\.json|tokenizer.*|"
                         r"special_tokens_map\.json|vocab\.json|merges\.txt|chat_template\.jinja|trainer_state\.json)$")


def gpus() -> list[str]:
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        return [d for d in os.environ["CUDA_VISIBLE_DEVICES"].split(",") if d.strip()]
    out = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], capture_output=True, text=True,
                         check=True).stdout
    return [line.strip() for line in out.splitlines() if line.strip()]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def checkpoints(folder: Path) -> list[Path]:
    """Full checkpoints (trainer_state.json parses, optimizer saved), newest first."""
    out = []
    for path in sorted(folder.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]), reverse=True):
        try:
            json.loads((path / "trainer_state.json").read_text())
        except (OSError, ValueError):
            continue
        if all(any(path.glob(part + "*")) for part in TRAINING_STATE):
            out.append(path)
    return out


def bucket_sync(src: str, dst: str, *extra: str, log: Path) -> None:
    with log.open("a") as stream:
        subprocess.run(["hf", "buckets", "sync", src, dst, *extra, "--format", "quiet"], check=True, stdout=stream,
                       stderr=subprocess.STDOUT)


def restore(name: str, out: Path, ckpt: Path) -> Path | None:
    """Copy back an earlier Job's outputs and checkpoints of this run; the latest full checkpoint, or None."""
    if not BUCKET:
        return None
    url = f"hf://buckets/{BUCKET}/{name}"
    listed = subprocess.run(["hf", "buckets", "ls", f"{url}/ckpt"], capture_output=True, text=True)
    if listed.returncode != 0 or "checkpoint-" not in listed.stdout:
        return None
    log = out / "resume_copy.log"
    start = time.monotonic()
    bucket_sync(url, str(out), "--exclude", "ckpt/*", "--exclude", "weights/*", "--exclude", "trackio/*.lock",
                log=log)
    bucket_sync(f"{url}/ckpt", str(ckpt), log=log)
    found = checkpoints(ckpt)
    if not found:
        return None
    with (out / "resumes.jsonl").open("a") as f:
        f.write(json.dumps({"time": round(time.time(), 1), "from": found[0].name,
                            "copy_s": round(time.monotonic() - start, 1)}) + "\n")
    return found[0]


def local_weights(path: str, log: Path) -> str:
    """Weights on the read-only bucket mount (/outputs/...) copied to local disk: vLLM loads mounted files slowly."""
    p = Path(path)
    if not BUCKET or not p.is_relative_to("/outputs"):
        return path
    local = LOCAL / p.relative_to("/outputs")
    bucket_sync(f"hf://buckets/{BUCKET}/{p.relative_to('/outputs').as_posix()}", str(local), log=log)
    if not (local / "config.json").is_file():
        raise RuntimeError(f"{path} did not copy to {local}")
    return str(local)


class Snapshots(threading.Thread):
    """Copy the model files of every `every`-th checkpoint to <out>/weights/step-N before the trainer's
    save_total_limit deletes it, so evaluation can load every snapshot after the run."""

    def __init__(self, ckpt: Path, out: Path, every: int):
        super().__init__(daemon=True, name="snapshots")
        self.ckpt, self.out, self.every, self.stopping = ckpt, out / "weights", every, threading.Event()

    def poll(self) -> None:
        for path in checkpoints(self.ckpt):
            step = int(path.name.split("-")[-1])
            target = self.out / f"step-{step}"
            if step % self.every or target.exists():
                continue
            tmp = self.out / f".step-{step}.tmp"
            shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir(parents=True)
            for f in path.iterdir():
                if f.is_file() and MODEL_FILES.fullmatch(f.name):
                    shutil.copy2(f, tmp / f.name)
            tmp.rename(target)

    def run(self) -> None:
        while not self.stopping.wait(20):
            try:
                self.poll()
            except Exception as e:  # noqa: BLE001 - snapshots must never stop a run; retried next poll
                print(f"snapshot failed: {e!r}", file=sys.stderr, flush=True)

    def stop(self) -> None:
        self.stopping.set()
        self.poll()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["train", "eval"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default=BASE_MODEL)
    # train
    ap.add_argument("--mode", default="team", choices=["team", "individual", "sft"])
    ap.add_argument("--updates", type=int, default=200)
    ap.add_argument("--teams-per-update", type=int, default=256)
    ap.add_argument("--concurrent-teams", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-7)
    ap.add_argument("--save-steps", type=int, default=10)
    ap.add_argument("--snapshot-every", type=int, default=25)
    ap.add_argument("--max-restarts", type=int, default=3)
    ap.add_argument("--trackio-space-id")
    ap.add_argument("--trackio-bucket")
    # eval
    ap.add_argument("--weights", help="eval: /outputs/<run>/weights/step-N, or a Hub model id (default --model)")
    ap.add_argument("--step", type=int, default=0)
    ap.add_argument("--n", default="1,2,4,8,16")
    ap.add_argument("--episodes", type=int, default=192)
    ap.add_argument("--eval-concurrency", type=int, default=128)
    a = ap.parse_args()

    out, ckpt = OUTPUTS / a.name, CKPTS / a.name
    out.mkdir(parents=True, exist_ok=True)
    ckpt.mkdir(parents=True, exist_ok=True)
    devices = gpus()
    if a.action == "train" and len(devices) < 2:
        raise RuntimeError("training needs two or more GPUs")
    engines = devices[:-1] if a.action == "train" else devices
    with (out / "packages.txt").open("w") as f:
        subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=f, check=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1", TRACKIO_DIR=str(out / "trackio"), TRACKIO_CAPTURE_CONSOLE="1",
               TRACKIO_HANDLE_SIGTERM="1", OMP_NUM_THREADS="8", MKL_NUM_THREADS="8", RAYON_NUM_THREADS="8",
               TOKENIZERS_PARALLELISM="false", VLLM_USE_DEEP_GEMM="0")
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    children: list[subprocess.Popen] = []

    def spawn(cmd, log_name, extra):
        with (out / f"{log_name}.log").open("a") as stream:
            p = subprocess.Popen(cmd, env={**env, **extra}, stdout=stream, stderr=subprocess.STDOUT,
                                 start_new_session=True, cwd=ROOT)
        children.append(p)
        return p

    def stop_all():
        for p in reversed(children):
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
        for p in reversed(children):
            try:
                p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
        children.clear()

    def serve(weights: str) -> subprocess.Popen:
        cmd = ["vllm", "serve", weights, "--host", "127.0.0.1", "--port", str(port),
               "--served-model-name", a.model, "--data-parallel-size", str(len(engines)),
               "--max-model-len", "40960", "--max-num-seqs", "512", "--enable-prefix-caching",
               "--gpu-memory-utilization", "0.9", "--logprobs-mode", "processed_logprobs",
               "--api-server-count", "1", "--dtype", "bfloat16"]
        extra = {"CUDA_VISIBLE_DEVICES": ",".join(engines)}
        if a.action == "train":
            cmd += ["--weight-transfer-config", '{"backend":"nccl"}']
            extra["VLLM_SERVER_DEV_MODE"] = "1"
        p = spawn(cmd, "vllm", extra)
        deadline = time.monotonic() + 1800
        while time.monotonic() < deadline:
            if p.poll() is not None:
                raise RuntimeError(f"vLLM exited {p.returncode}; see {out / 'vllm.log'}")
            try:
                if httpx.get(url + "/health", timeout=5).status_code == 200:
                    return p
            except httpx.HTTPError:
                pass
            time.sleep(3)
        raise TimeoutError("vLLM did not start in 30 minutes")

    def on_term(signum, frame):  # a stopped or timed-out Job: unwind through `finally` to stop the children
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, on_term)
    try:
        if a.action == "eval":
            weights = local_weights(a.weights, out / "copy.log") if a.weights else a.model
            serve(weights)
            cmd = [sys.executable, "evaluate.py", "--url", url, "--model", a.model, "--tokenizer", BASE_MODEL,
                   "--name", a.name, "--out-dir", str(out), "--n", a.n, "--episodes", str(a.episodes),
                   "--concurrency", str(a.eval_concurrency), "--dp-size", str(len(engines)), "--step", str(a.step)]
            worker = spawn(cmd, "eval", {"CUDA_VISIBLE_DEVICES": ""})
            if worker.wait() != 0:
                raise RuntimeError(f"evaluate.py exited {worker.returncode}")
            return

        resumed = restore(a.name, out, ckpt)
        snapshots = Snapshots(ckpt, out, a.snapshot_every)
        snapshots.start()
        cmd = [sys.executable, "train.py", "--mode", a.mode, "--model", a.model, "--output", str(ckpt),
               "--log-dir", str(out), "--run-name", a.name, "--updates", str(a.updates),
               "--teams-per-update", str(a.teams_per_update), "--concurrent-teams", str(a.concurrent_teams),
               "--lr", str(a.lr), "--save-steps", str(a.save_steps), "--dp-size", str(len(engines)),
               "--vllm-url", url]
        if a.trackio_space_id:
            cmd += ["--trackio-space-id", a.trackio_space_id]
        if a.trackio_bucket:
            cmd += ["--trackio-bucket", a.trackio_bucket]
        weights, restarts = (str(resumed), 0) if resumed else (a.model, 0)
        while True:
            vllm = serve(weights)
            run_cmd = cmd + (["--resume"] if weights != a.model else [])
            worker = spawn(run_cmd, "train", {"CUDA_VISIBLE_DEVICES": devices[-1]})
            while worker.poll() is None and vllm.poll() is None:
                time.sleep(5)
            failure = None
            if vllm.poll() is not None:
                failure = f"vLLM exited {vllm.returncode}"
            elif worker.returncode != 0:
                failure = f"train.py exited {worker.returncode}"
            stop_all()
            latest = checkpoints(ckpt)
            if failure is None or restarts >= a.max_restarts:
                break
            restarts += 1
            weights = str(latest[0]) if latest else a.model
            with (out / "restarts.jsonl").open("a") as f:
                f.write(json.dumps({"time": round(time.time(), 1), "restart": restarts, "reason": failure,
                                    "from": Path(weights).name}) + "\n")
        snapshots.stop()
        if failure is not None:
            raise RuntimeError(f"{failure} after {restarts} restart(s)")
        # the final weights, whatever the snapshot cadence
        final = checkpoints(ckpt)
        if final and not (out / "weights" / f"step-{final[0].name.split('-')[-1]}").exists():
            snapshots.every = 1
            snapshots.poll()
    finally:
        stop_all()


if __name__ == "__main__":
    main()
