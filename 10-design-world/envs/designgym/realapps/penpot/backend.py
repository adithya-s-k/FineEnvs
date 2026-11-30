"""Penpot as a design-canvas GUI skin: set an episode up in a real Penpot, read the result back as a DesignDoc.

An episode is one Penpot file: a board ("Design") the size of the target canvas, with the task's assets in the file's
local library (Assets panel), so the agent starts where it starts in the built-in skins: a blank canvas and its
images. On submit the board's contents are converted to a DesignDoc and scored by the same reward.

Conversion rules (Penpot -> DesignDoc), on the board's descendants in paint order:
- an image (an `image` shape, or a rect/ellipse filled with a library image) -> `image` with that asset's id;
- a rect / ellipse with a solid fill -> `shape`;
- a text -> `text`, one line per laid-out line (Penpot wraps inside fixed-width boxes; DesignDoc lines are
  explicit), styled from its first text leaf;
- groups are flattened; anything else (paths, booleans, nested boards) is skipped and counted in `skipped`.
Coordinates are relative to the board; Penpot's x/y/width/height are the unrotated box and `rotation` is degrees
about its centre, which is DesignDoc's convention too.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from pathlib import Path

from ...core.doc import DesignDoc, Element
from .client import PenpotClient

ROOT = "00000000-0000-0000-0000-000000000000"


@dataclass
class PenpotSession:
    file_id: str
    page_id: str
    board_id: str
    team_id: str
    url: str
    media: dict[str, str] = field(default_factory=dict)  # penpot media id -> task asset id
    media_meta: dict[str, dict] = field(default_factory=dict)  # penpot media id -> {width, height, mtype}
    skipped: int = 0
    # a lived-in computer: pictures uploaded from files during the episode, by file name (and stem) -> asset id
    names: dict[str, str] = field(default_factory=dict)


def _geom(x: float, y: float, w: float, h: float, rotation: float = 0.0) -> dict:
    import math

    t = {"a": 1, "b": 0, "c": 0, "d": 1, "e": 0, "f": 0}
    pts = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
    if rotation:
        r = math.radians(rotation)
        cx, cy = x + w / 2, y + h / 2
        ca, sa = math.cos(r), math.sin(r)
        t = {"a": ca, "b": sa, "c": -sa, "d": ca, "e": 0, "f": 0}
        pts = [(cx + (px - cx) * ca - (py - cy) * sa, cy + (px - cx) * sa + (py - cy) * ca) for px, py in pts]
    inv = {"a": t["a"], "b": -t["b"], "c": -t["c"], "d": t["d"], "e": 0, "f": 0}
    return {"x": x, "y": y, "width": w, "height": h, "rotation": rotation,
            "selrect": {"x": x, "y": y, "width": w, "height": h, "x1": x, "y1": y, "x2": x + w, "y2": y + h},
            "points": [{"x": px, "y": py} for px, py in pts], "transform": t, "transformInverse": inv}


def _base(kind: str, name: str, parent: str, x, y, w, h, rotation=0.0, **extra) -> dict:
    return {"id": str(uuid.uuid4()), "type": kind, "name": name, "parentId": parent, "frameId": parent,
            **_geom(x, y, w, h, rotation), "strokes": [], "proportionLock": False, "proportion": 1,
            "r1": 0, "r2": 0, "r3": 0, "r4": 0, **extra}


def _hex(fills) -> str | None:
    for f in fills or []:
        if f.get("fillColor"):
            return f["fillColor"]
    return None


def font_slug(family: str) -> str:
    return "gfont-" + "-".join(family.lower().split())


class PenpotBackend:
    """One signed-in client for a Penpot instance, shared by its episodes."""

    def __init__(self, base_url: str, cred_path: str | Path, headers: dict[str, str] | None = None):
        self.client = PenpotClient(base_url, cred_path, headers)
        self.client.login()

    # ------------------------------------------------------------------ setup

    def new_episode(self, name: str, width: int, height: int, assets: dict[str, Path],
                    background: str = "#FFFFFF", fonts=None, families=(), library: bool = True,
                    names: dict[str, str] | None = None) -> PenpotSession:
        """`fonts` (the pack's FontRegistry) and `families` (the fonts this task uses): families Penpot does not
        offer are uploaded to the team as custom fonts first, so the task can be done with its own fonts."""
        c = self.client
        if fonts is not None and families:
            self.ensure_fonts(fonts, families)
        f = c.create_file(name)
        full = c.get_file(f["id"])
        page_id = full["data"]["pages"][0]
        board = _base("frame", "Design", ROOT, 0, 0, width, height,
                      fills=[{"fillColor": background, "fillOpacity": 1}], shapes=[], hideFillOnExport=False)
        c.update_file(f["id"], [{"type": "add-obj", "id": board["id"], "pageId": page_id, "parentId": ROOT,
                                 "frameId": ROOT, "obj": board}], revn=full["revn"], vern=full["vern"])
        media, meta = {}, {}
        for asset_id, path in sorted(assets.items()):
            m = c.upload_media(f["id"], asset_id, Path(path).read_bytes())
            media[m["id"]] = asset_id
            meta[m["id"]] = {"width": int(m["width"]), "height": int(m["height"]), "mtype": m["mtype"]}
        if library:  # (on a lived-in computer the pictures are files to upload instead: `names` finds them after)
            self._add_library(f["id"], media, meta)
        team = c.profile["defaultTeamId"]
        url = f"{c.base}/#/workspace?team-id={team}&file-id={f['id']}&page-id={page_id}"
        by_name = {}
        for fname, aid in (names or {}).items():
            by_name[fname] = aid
            by_name[fname.rsplit(".", 1)[0]] = aid
        return PenpotSession(f["id"], page_id, board["id"], team, url, media, meta, names=by_name)

    _GFONTS: set[str] | None = None

    @classmethod
    def google_fonts(cls) -> set[str]:
        """The Google Fonts families Penpot offers out of the box (lowercase)."""
        if cls._GFONTS is None:
            text = (Path(__file__).parent / "gfonts-families.txt").read_text()
            cls._GFONTS = {ln.strip().lower() for ln in text.splitlines() if ln.strip() and not ln.startswith("#")}
        return cls._GFONTS

    def ensure_fonts(self, fonts, families) -> list[str]:
        """Upload, once per team, each family Penpot lacks (every style the pack has); returns the ones added."""
        team = self.client.profile["defaultTeamId"]
        have = {str(v.get("fontFamily", "")).lower() for v in self.client.font_variants(team)}
        added = []
        for fam in sorted({f for f in families if f}):
            # a Google family Penpot offers is used as it is, unless its name begins longer names (Play: Playfair
            # Display, Playball, ...): its search then buries it, so the pack's copy goes in under its exact name
            g = self.google_fonts()
            buried = len(fam) <= 6 and sum(o != fam.lower() and o.startswith(fam.lower()) for o in g) >= 2
            if (fam.lower() in g and not buried) or fam.lower() in have or not fonts.knows(fam):
                continue
            font_id = str(uuid.uuid4())
            for style in fonts.styles(fam):
                path = fonts.file_path(fam, style)
                if path is None:
                    continue
                mime = {".ttf": "font/ttf", ".otf": "font/otf", ".woff": "font/woff",
                        ".woff2": "font/woff2"}.get(path.suffix.lower(), "font/ttf")
                self.client.add_font_variant(team, font_id, fam, 700 if "bold" in style else 400,
                                             "italic" if "italic" in style else "normal", path.read_bytes(), mime)
            added.append(fam)
        return added

    def _add_library(self, file_id: str, media: dict, meta: dict) -> None:
        """Each task image becomes a component named after its asset id, so it is listed under Assets >
        Components and can be dragged onto the board (as often as needed). The mains live on their own page,
        "Library"; the image inside scales with the instance, so resizing a copy resizes the image."""
        full = self.client.get_file(file_id)
        page = str(uuid.uuid4())
        changes = [{"type": "add-page", "id": page, "name": "Library"}]
        x = 0.0
        for mid, asset_id in sorted(media.items(), key=lambda kv: kv[1]):
            w, h = meta[mid]["width"], meta[mid]["height"]
            k = min(1.0, 400 / max(w, h))  # mains at most 400 px, laid out in a row
            w, h = max(1.0, w * k), max(1.0, h * k)
            comp = str(uuid.uuid4())
            main = _base("frame", asset_id, ROOT, x, 0, w, h, fills=[], shapes=[], hideFillOnExport=False,
                         componentRoot=True, componentId=comp, componentFile=file_id, mainInstance=True)
            img = _base("rect", asset_id, main["id"], x, 0, w, h, constraintsH="scale", constraintsV="scale",
                        fills=[{"fillOpacity": 1, "fillImage": {"id": mid, **meta[mid], "keepAspectRatio": False}}])
            changes += [{"type": "add-obj", "id": main["id"], "pageId": page, "parentId": ROOT, "frameId": ROOT,
                         "obj": main},
                        {"type": "add-obj", "id": img["id"], "pageId": page, "parentId": main["id"],
                         "frameId": main["id"], "obj": img},
                        {"type": "add-component", "id": comp, "name": asset_id, "path": "",
                         "mainInstanceId": main["id"], "mainInstancePage": page}]
            x += w + 40
        self.client.update_file(file_id, changes, revn=full["revn"], vern=full["vern"])

    # ------------------------------------------------------------------ read back

    def read_doc(self, s: PenpotSession) -> DesignDoc:
        full = self.client.get_file(s.file_id)
        objs = full["data"]["pagesIndex"][s.page_id]["objects"]
        board = objs[s.board_id]
        bx, by = board["x"], board["y"]
        doc = DesignDoc(width=max(1, round(board["width"])), height=max(1, round(board["height"])),
                        background=_hex(board.get("fills")) or "#ffffff")
        s.skipped = 0
        n = 0

        def walk(ids, opacity=1.0):
            nonlocal n
            for oid in ids:  # Penpot keeps children back to front, like DesignDoc
                o = objs.get(oid)
                if o is None or o.get("hidden"):
                    continue
                if o["type"] == "group" or (o["type"] == "frame" and (o.get("componentId") or o.get("shapeRef")
                                                                       or o.get("shapes"))):
                    # a group, a component copy, or a nested board: its contents, seen through its opacity
                    walk(o.get("shapes") or [], opacity * float(o.get("opacity") if o.get("opacity") is not None
                                                                else 1))
                    continue
                el = self._element(o, bx, by, s)
                if el is None:
                    s.skipped += 1
                    continue
                n += 1
                el["id"] = f"e{n}"
                el["opacity"] = el.get("opacity", 1.0) * opacity
                doc.elements.append(Element.model_validate(el))

        walk(board.get("shapes") or [])
        # Shapes left at the page's top level but drawn over the board count too: dropping an asset just outside
        # the board and then typing its X/Y moves it onto the board without making it the board's child, and what
        # is scored is what the board shows. Only shapes above the board (later in the page's order) are visible.
        top = objs.get(ROOT, {}).get("shapes") or []
        above = top[top.index(s.board_id) + 1:] if s.board_id in top else []
        bx2, by2 = bx + board["width"], by + board["height"]
        walk([oid for oid in above if oid in objs
              and bx <= objs[oid]["x"] + objs[oid]["width"] / 2 <= bx2
              and by <= objs[oid]["y"] + objs[oid]["height"] / 2 <= by2])
        doc.next_id = n + 1
        return doc

    def _element(self, o: dict, bx: float, by: float, s: PenpotSession) -> dict | None:
        w, h = max(o.get("width") or 0, 0.01), max(o.get("height") or 0, 0.01)
        angle, fx, fy = float(o.get("rotation") or 0.0), bool(o.get("flipX")), bool(o.get("flipY"))
        t = o.get("transform")
        if t:  # the matrix is what Penpot draws; rotation and the flip flags can disagree with it (a typed 269.86
            # is stored as rotation 269.86 with both flips set, but drawn as a plain -90.14 turn)
            import math

            a, b, c, d = (float(t.get(k, v)) for k, v in (("a", 1), ("b", 0), ("c", 0), ("d", 1)))
            if a * d - b * c < 0:  # mirrored: a flip across the shape's vertical axis, then the turn
                angle, fx, fy = math.degrees(math.atan2(-c, d)), True, False
            else:
                angle, fx, fy = math.degrees(math.atan2(b, a)), False, False
        common = {"x": o["x"] - bx, "y": o["y"] - by, "width": w, "height": h, "angle": angle,
                  "opacity": float(o.get("opacity", 1) if o.get("opacity") is not None else 1),
                  "flip_x": fx, "flip_y": fy, "name": o.get("name") or ""}
        kind = o["type"]
        media_id = None
        if kind == "image":
            media_id = (o.get("metadata") or {}).get("id")
        for f in o.get("fills") or []:
            if f.get("fillImage"):
                media_id = f["fillImage"].get("id")
        if media_id is not None:
            if media_id not in s.media and s.names:  # uploaded from a file: Penpot names the shape after it
                for f in o.get("fills") or []:
                    nm = (f.get("fillImage") or {}).get("name")
                    if nm in s.names:
                        s.media[media_id] = s.names[nm]
                if media_id not in s.media and o.get("name") in s.names:
                    s.media[media_id] = s.names[o["name"]]
            asset = s.media.get(media_id)
            return {"kind": "image", "asset_id": asset, **common} if asset else None
        if kind in ("rect", "circle"):
            return {"kind": "shape", "shape": "ellipse" if kind == "circle" else "rect", "fill": _hex(o.get("fills")),
                    "radius": float(o.get("r1") or 0), **common}
        if kind == "text":
            return self._text(o, common)
        return None

    @staticmethod
    def _text(o: dict, common: dict) -> dict | None:
        leaves = []

        def collect(node):
            if "text" in node and "children" not in node:
                leaves.append(node)
            for ch in node.get("children") or []:
                collect(ch)

        collect(o.get("content") or {})
        if not leaves:
            return None
        paras = [n for n in (o.get("content") or {}).get("children", [{}])[0].get("children", [])
                 if n.get("type") == "paragraph"]
        text = "\n".join("".join(leaf.get("text", "") for leaf in p.get("children", [])) for p in paras)
        if o.get("positionData"):  # what Penpot actually laid out, line by line
            lines: dict[float, list[str]] = {}
            for p in o["positionData"]:
                lines.setdefault(round(p["y"], 1), []).append(p["text"])
            laid = "\n".join("".join(v).rstrip() for _, v in sorted(lines.items()))
            # a paragraph Penpot wrapped onto several lines is several lines of the design; otherwise the
            # paragraphs are the lines, with their spacing as typed
            if laid.count("\n") != text.count("\n"):
                text = laid
        first = leaves[0]
        weight = int(str(first.get("fontWeight") or "400")[:3] or 400)
        # alignment is a paragraph property (Penpot's editor sets it there; the leaves may keep an old value)
        para = next((p for p in ((o.get("content") or {}).get("children") or [{}])[0].get("children", [])
                     if p.get("type") == "paragraph"), {})
        align = para.get("textAlign") or (o.get("content") or {}).get("textAlign") or first.get("textAlign")
        runs = PenpotBackend._runs(o, text)
        return {"kind": "text", "text": text or " ", "font_family": first.get("fontFamily"), "runs": runs,
                "font_size": float(first.get("fontSize") or 14), "color": _hex(first.get("fills")) or "#000000",
                "bold": weight >= 600, "italic": first.get("fontStyle") == "italic",
                "underline": first.get("textDecoration") == "underline",
                "align": {"center": "center", "right": "right"}.get(align, "left"),
                "line_height": float(first.get("lineHeight") or 1.2),
                "letter_spacing": float(first.get("letterSpacing") or 0),
                "uppercase": first.get("textTransform") == "uppercase", **common}

    @staticmethod
    def _runs(o: dict, text: str) -> list[dict] | None:
        """Styled stretches (colour / weight / slant) from the text's leaves, when they differ; None otherwise.
        Leaves follow the paragraphs; the laid-out text may break lines differently, so the runs are rebuilt on
        it character by character (whitespace takes the style of what precedes it)."""
        paras = [p for p in (o.get("content") or {}).get("children", [{}])[0].get("children", [])
                 if p.get("type") == "paragraph"]
        styled = []  # (character, style) for every non-whitespace character, in order
        for p in paras:
            for leaf in p.get("children", []):
                st = (_hex(leaf.get("fills")) or "#000000", int(str(leaf.get("fontWeight") or "400")[:3] or 400) >= 600,
                      leaf.get("fontStyle") == "italic")
                styled += [(ch, st) for ch in leaf.get("text", "") if ch.strip()]
        if len({st for _, st in styled}) <= 1:
            return None
        runs, k, st = [], 0, styled[0][1] if styled else None
        for ch in text:
            if ch.strip() and k < len(styled):
                st = styled[k][1]
                k += 1
            if runs and (runs[-1]["color"], runs[-1]["bold"], runs[-1]["italic"]) == st:
                runs[-1]["text"] += ch
            else:
                runs.append({"text": ch, "color": st[0], "bold": st[1], "italic": st[2]})
        return runs

    # ------------------------------------------------------------------ expert (sanity check)

    def write_doc(self, s: PenpotSession, doc: DesignDoc) -> None:
        """Build `doc` inside the episode's board through the API (the 'expert' that should score ~1.0)."""
        asset_to_media = {a: m for m, a in s.media.items()}
        full = self.client.get_file(s.file_id)
        changes = [{"type": "mod-obj", "id": s.board_id, "pageId": s.page_id,
                    "operations": [{"type": "set", "attr": "fills",
                                    "val": [{"fillColor": doc.background, "fillOpacity": 1}]}]}]
        for e in doc.elements:
            common = dict(rotation=e.angle, opacity=e.opacity, flipX=e.flip_x or None, flipY=e.flip_y or None)
            if e.kind == "image":
                mid = asset_to_media[e.asset_id]
                obj = _base("rect", e.asset_id, s.board_id, e.x, e.y, e.width, e.height, **common,
                            fills=[{"fillOpacity": 1, "fillImage": {"id": mid, **s.media_meta[mid],
                                                                    "keepAspectRatio": False}}])
            elif e.kind == "shape":
                obj = _base("circle" if e.shape == "ellipse" else "rect", "shape", s.board_id, e.x, e.y, e.width,
                            e.height, **common, fills=[{"fillColor": e.fill or "#000000", "fillOpacity": 1}])
            else:
                leaf = {"fontId": font_slug(e.font_family or "Source Sans Pro"), "fontFamily": e.font_family,
                        "fontVariantId": ("700" if e.bold else "regular") + ("italic" if e.italic else ""),
                        "fontSize": str(e.font_size), "fontWeight": "700" if e.bold else "400",
                        "fontStyle": "italic" if e.italic else "normal",
                        "textDecoration": "underline" if e.underline else "none",
                        "textTransform": "uppercase" if e.uppercase else "none", "textAlign": e.align,
                        "lineHeight": str(e.line_height), "letterSpacing": str(e.letter_spacing),
                        "fills": [{"fillColor": e.color or "#000000", "fillOpacity": 1}]}
                paras = []
                for line in _styled_lines(e):  # a leaf per styled stretch, a paragraph per line
                    kids = [{**leaf, "text": t, **({"fills": [{"fillColor": c, "fillOpacity": 1}]} if c else {}),
                             **({"fontWeight": "700" if b else "400",
                                 "fontVariantId": ("700" if b else "regular") + ("italic" if i else "")}
                                if b is not None else {}),
                             **({"fontStyle": "italic" if i else "normal"} if i is not None else {})}
                            for t, c, b, i in line] or [{**leaf, "text": ""}]
                    paras.append({"type": "paragraph", **leaf, "children": kids})
                obj = _base("text", e.text[:40], s.board_id, e.x, e.y, e.width, e.height, **common,
                            growType="auto-width",
                            content={"type": "root", "children": [{"type": "paragraph-set", "children": paras}]})
            changes.append({"type": "add-obj", "id": obj["id"], "pageId": s.page_id, "parentId": s.board_id,
                            "frameId": s.board_id, "obj": obj})
        self.client.update_file(s.file_id, changes, revn=full["revn"], vern=full["vern"])


def _styled_lines(e) -> list[list[tuple]]:
    """A text element as lines of (text, colour, bold, italic) pieces: its runs, or the whole text in its own style
    (None = the element's)."""
    runs = e.runs or [type("R", (), {"text": e.text, "color": None, "bold": None, "italic": None})()]
    lines: list[list[tuple]] = [[]]
    for r in runs:
        for k, part in enumerate(r.text.split("\n")):
            if k:
                lines.append([])
            if part:
                lines[-1].append((part, r.color, r.bold, r.italic))
    return lines
