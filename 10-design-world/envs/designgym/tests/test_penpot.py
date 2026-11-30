"""The Penpot skin: converting Penpot's document to a DesignDoc, and (with a Penpot running) the full round trip.

The converter tests run anywhere on Penpot-shaped JSON. The round-trip test needs a self-hosted Penpot
(realapps/penpot/docker-compose.yaml) at DESIGN_CANVAS_PENPOT_URL and is skipped otherwise.
"""

from __future__ import annotations

import os
import urllib.request

import pytest

from designgym.realapps.penpot.backend import ROOT, PenpotBackend, PenpotSession, _base

BOARD = "b0000000-0000-0000-0000-000000000001"


class _FakeClient:
    def __init__(self, objs):
        self.objs = objs

    def get_file(self, file_id):
        return {"data": {"pagesIndex": {"p": {"objects": self.objs}}}}


def _backend(objs) -> PenpotBackend:
    be = PenpotBackend.__new__(PenpotBackend)
    be.client = _FakeClient(objs)
    return be


def _doc(children: list[dict], media=None):
    board = _base("frame", "Design", ROOT, 100, 50, 400, 300, fills=[{"fillColor": "#112233", "fillOpacity": 1}],
                  shapes=[c["id"] for c in children if c["parentId"] == BOARD])
    board["id"] = BOARD
    root = {"id": ROOT, "shapes": [BOARD] + [c["id"] for c in children if c["parentId"] == ROOT]}
    objs = {ROOT: root, BOARD: board, **{c["id"]: c for c in children}}
    s = PenpotSession("f", "p", BOARD, "t", "url", media or {"m1": "a3"})
    return _backend(objs).read_doc(s), s


def test_board_geometry_and_background_are_relative():
    rect = _base("rect", "r", BOARD, 150, 80, 50, 40, fills=[{"fillColor": "#E5484D", "fillOpacity": 1}])
    doc, _ = _doc([rect])
    assert (doc.width, doc.height, doc.background) == (400, 300, "#112233")
    e = doc.elements[0]
    assert (e.kind, e.shape, e.fill, e.x, e.y, e.width, e.height) == ("shape", "rect", "#e5484d", 50, 30, 50, 40)


def test_image_fill_maps_to_the_task_asset_and_component_copies_flatten():
    inst = _base("frame", "a3", BOARD, 120, 60, 200, 100, fills=[], componentId="c", shapeRef="s")
    img = _base("rect", "a3", inst["id"], 120, 60, 200, 100,
                fills=[{"fillOpacity": 1, "fillImage": {"id": "m1", "width": 10, "height": 5, "mtype": "image/png"}}])
    inst["shapes"] = [img["id"]]
    doc, s = _doc([inst, img])
    assert [(e.kind, e.asset_id, e.x, e.y, e.width) for e in doc.elements] == [("image", "a3", 20, 10, 200)]
    assert s.skipped == 0


def test_text_lines_come_from_penpots_layout():
    leaf = {"fontFamily": "Montserrat", "fontSize": "24", "fontWeight": "700", "fills": [{"fillColor": "#FF0000"}],
            "textAlign": "center", "lineHeight": "1.4", "text": "wrapped words here"}
    t = _base("text", "t", BOARD, 110, 60, 120, 80, content={"type": "root", "children": [
        {"type": "paragraph-set", "children": [{"type": "paragraph", "children": [leaf]}]}]})
    t["positionData"] = [{"x": 110, "y": 60, "text": "wrapped "}, {"x": 110, "y": 94, "text": "words here"}]
    doc, _ = _doc([t])
    e = doc.elements[0]
    assert (e.text, e.font_family, e.font_size, e.bold, e.color, e.align, e.line_height) == (
        "wrapped\nwords here", "Montserrat", 24.0, True, "#ff0000", "center", 1.4)


def test_paths_and_outside_shapes_are_not_scored():
    path = _base("path", "p", BOARD, 0, 0, 10, 10)
    outside = _base("rect", "o", ROOT, 900, 900, 10, 10)
    doc, s = _doc([path, outside])
    assert doc.elements == [] and s.skipped == 1


def test_top_level_shapes_moved_over_the_board_count():
    # Dropped just outside the board, then placed by typing X/Y: Penpot keeps it at the page's top level.
    inst = _base("frame", "a3", ROOT, 120, 60, 200, 100, fills=[], componentId="c", shapeRef="s")
    img = _base("rect", "a3", inst["id"], 120, 60, 200, 100,
                fills=[{"fillOpacity": 1, "fillImage": {"id": "m1", "width": 10, "height": 5, "mtype": "image/png"}}])
    inst["shapes"] = [img["id"]]
    doc, _ = _doc([inst, img])
    assert [(e.kind, e.asset_id, e.x, e.y) for e in doc.elements] == [("image", "a3", 20, 10)]


def _penpot_up(url: str) -> bool:
    try:
        urllib.request.urlopen(f"{url}/api/rpc/command/get-profile", timeout=3)
        return True
    except Exception:  # noqa: BLE001
        return False


PENPOT = os.environ.get("DESIGN_CANVAS_PENPOT_URL", "http://localhost:9011")


@pytest.mark.skipif(not _penpot_up(PENPOT), reason="no self-hosted Penpot running")
def test_expert_round_trip_scores_one(pack, tmp_path):
    creds = os.environ.get("DESIGN_CANVAS_PENPOT_CREDS", str(tmp_path / "penpot-user.json"))
    be = PenpotBackend(PENPOT, creds)
    for task in [pack.at(s, 0) for s in pack.splits()][:3]:
        gt = pack.gt_doc(task)
        s = be.new_episode(f"test {task['task_id']}", gt.width, gt.height, pack.asset_paths(task))
        assert be.read_doc(s).elements == []
        be.write_doc(s, gt)
        assert pack.grade(task, be.read_doc(s), version=3).total == pytest.approx(1.0, abs=1e-3), task["task_id"]
