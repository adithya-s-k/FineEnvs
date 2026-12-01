"""Penpot as a DesignGym web app: it opens itself in the env's browser (registry kind "web")."""

from __future__ import annotations

import os
from pathlib import Path

from . import READY


def _daytona() -> bool:
    return os.environ.get("DESIGN_CANVAS_APPS", "").lower() == "daytona"


class Penpot:
    """A backend with `open_episode`; everything else (read_doc, write_doc, release, ...) is the inner backend's."""

    def __init__(self, inner):
        self.inner = inner

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def open_episode(self, env, ep, gt):
        from ...server.file_window import config
        from ...server.gui import GuiDriver

        b = self.inner
        names = {f["name"]: f["asset"] for f in ep.workspace["files"]} if ep.workspace else None
        session = b.new_episode(f"{ep.task['task_id']} {ep.episode_id}", gt.width, gt.height, ep.assets,
                                fonts=env.pack.fonts,
                                families={e.font_family for e in gt.elements if e.kind == "text"},
                                library=not ep.workspace, names=names)
        GuiDriver.get().open(ep.episode_id, session.url, cookies=b.client.cookies(),
                             ready=READY, headers=b.client.headers or None,
                             file_window=config(ep)).result(300)
        return session


def penpot_url() -> str:
    return os.environ.get("DESIGN_CANVAS_PENPOT_URL", "http://localhost:9011")


def penpot_backend(fonts_dir: Path | None = None) -> Penpot:
    """DESIGN_CANVAS_APPS=daytona: Penpot in the server's Penpot sandbox (penpot/daytona.py). Otherwise at
    DESIGN_CANVAS_PENPOT_URL (default http://localhost:9011) with DESIGN_CANVAS_PENPOT_CREDS (where the test
    profile's credentials are kept)."""
    if _daytona():
        from .. import daytona_apps
        from .daytona import DaytonaPenpotBackend

        return Penpot(DaytonaPenpotBackend(daytona_apps()))
    from .backend import PenpotBackend

    creds = os.environ.get("DESIGN_CANVAS_PENPOT_CREDS",
                           str(Path.home() / ".cache" / "design_canvas" / "penpot-test-user.json"))
    return Penpot(PenpotBackend(penpot_url(), creds))


def prepare_daytona(apps) -> None:
    """Start Penpot (and register its test profile) once, before any worker; DESIGN_CANVAS_DAYTONA_PENPOT=0 skips."""
    if os.environ.get("DESIGN_CANVAS_DAYTONA_PENPOT", "1") != "0":
        from .daytona import DaytonaPenpotBackend, all_shards, shards

        if shards() > 1:
            all_shards(apps)  # DESIGN_CANVAS_PENPOT_SHARDS: every shard's Penpot
        else:
            DaytonaPenpotBackend(apps)
