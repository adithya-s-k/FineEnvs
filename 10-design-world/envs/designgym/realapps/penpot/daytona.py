"""Penpot on Daytona: one Docker-in-Docker sandbox running docker-compose.yaml, shared by every Penpot episode.

It uses the env server's pool (`realapps.daytona.DaytonaApps`) for finding, starting and keeping sandboxes awake.
Penpot's public URI is the sandbox's preview URL, which is stable for the sandbox's lifetime; the preview token
travels in a header (the env's browser adds it), never in a URL.

For many parallel episodes (RL), DESIGN_CANVAS_PENPOT_SHARDS=N runs N such sandboxes; a server worker uses shard
DESIGN_CANVAS_WORKER_ID % N, so the router's workers spread the episodes over them. DESIGN_CANVAS_PENPOT_CPU /
DESIGN_CANVAS_PENPOT_MEM size them (default 2 vCPU, 4 GiB). Other web apps (a plugin's) can run beside Penpot in
the same sandbox: `penpot(apps, shard)` returns it.
"""

from __future__ import annotations

import os
import secrets
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..daytona import _auto_stop, _healthy, _labels, _log, sh
from .backend import PenpotBackend

HERE = Path(__file__).parent
PENPOT_PORT = 9011
DIND_IMAGE = "docker:28.3.3-dind"


def shards() -> int:
    return max(1, int(os.environ.get("DESIGN_CANVAS_PENPOT_SHARDS", "1")))


def my_shard() -> int:
    """This server worker's Penpot sandbox: its worker id modulo the number of shards."""
    return int(os.environ.get("DESIGN_CANVAS_WORKER_ID", "0")) % shards()


def penpot(apps, shard: int | None = None):
    """The Penpot sandbox of a shard (created the first time), with Penpot up at its preview URL. Sandboxes made
    before shards existed carry no shard label and count as shard 0."""
    from daytona import CreateSandboxFromImageParams, Resources

    shard = my_shard() if shard is None else shard
    sbs = [s for s in apps.sandboxes("penpot") if int(s.labels.get("shard", "0")) == shard]
    sb = sbs[0] if sbs else apps.d.create(CreateSandboxFromImageParams(
        image=DIND_IMAGE, labels=_labels(role="penpot", shard=str(shard)),
        resources=Resources(cpu=int(os.environ.get("DESIGN_CANVAS_PENPOT_CPU", "2")),
                            memory=int(os.environ.get("DESIGN_CANVAS_PENPOT_MEM", "4")), disk=10),
        auto_stop_interval=_auto_stop(), public=False),
        timeout=600)
    prepare_penpot(apps, sb)
    return sb


def all_shards(apps) -> None:
    """Every shard's Penpot (test profile registered), started in parallel: once, before any worker, so the
    workers sharing a shard never race to set it up."""
    with ThreadPoolExecutor(max_workers=shards()) as pool:
        list(pool.map(lambda k: DaytonaPenpotBackend(apps, k), range(shards())))


def prepare_penpot(apps, sb) -> None:
    apps._started(sb)
    url, headers = apps.link(sb, PENPOT_PORT)
    if _healthy(url + "/api/rpc/command/get-profile", headers):
        return
    _log(f"starting Penpot in {sb.id} (first time: image pulls, a few minutes)")
    # after a stop the sandbox comes back without dockerd; it can take a while to answer
    sh(sb, "pgrep dockerd >/dev/null || (nohup dockerd >/tmp/dockerd.log 2>&1 &)\n"
           "for i in $(seq 180); do docker info >/dev/null 2>&1 && break; sleep 1; done\ndocker info >/dev/null")
    sh(sb, "mkdir -p /root/penpot")
    sb.fs.upload_file((HERE / "docker-compose.yaml").read_bytes(), "/root/penpot/docker-compose.yaml")
    # the secret is made once in the sandbox; the public URI is where the env's browser opens Penpot
    sh(sb, f"cd /root/penpot && ([ -f .secret ] || echo PENPOT_SECRET_KEY={secrets.token_urlsafe(64)} > .secret)\n"
           f"cd /root/penpot && (cat .secret; echo PENPOT_PUBLIC_URI={url}; echo PENPOT_PORT={PENPOT_PORT}) > .env")
    sh(sb, "cd /root/penpot && docker compose -p penpot up -d --quiet-pull > compose.log 2>&1 || "
           "(tail -40 compose.log; exit 1)", timeout=2400)
    # nginx resolves the backend once at start: restart it so a recreated backend is reachable
    sh(sb, "cd /root/penpot && docker compose -p penpot restart penpot-frontend >/dev/null 2>&1", timeout=300)
    for _ in range(150):
        if _healthy(url + "/api/rpc/command/get-profile", headers):
            _log(f"Penpot {sb.id} ready at its preview URL")
            return
        time.sleep(3)
    raise RuntimeError(f"Penpot in {sb.id} did not come up")


class DaytonaPenpotBackend(PenpotBackend):
    """PenpotBackend over the Penpot sandbox, started again (and signed in again) if it stopped while idle."""

    def __init__(self, apps, shard: int | None = None):
        self.apps = apps
        self.sb = penpot(apps, shard)
        url, headers = apps.link(self.sb, PENPOT_PORT)
        creds = Path.home() / ".cache" / "design_canvas" / f"penpot-daytona-{self.sb.id}.json"
        super().__init__(url, creds, headers)

    def new_episode(self, *a, **kw):
        restarted = self.apps._state(self.sb) != "started"
        if restarted:
            prepare_penpot(self.apps, self.sb)
        # the preview token changes when the sandbox is started again: take the current one for every episode, so
        # neither the API client nor the env's browser holds a stale one
        headers = self.apps.link(self.sb, PENPOT_PORT)[1]
        if restarted or headers != self.client.headers:
            self.client.headers = headers
            self.client.login()
        self.apps.claim(self.sb)
        try:
            return super().new_episode(*a, **kw)
        except Exception:
            self.apps.release(self.sb)
            raise

    def release(self, url: str) -> None:
        self.apps.release(self.sb)
