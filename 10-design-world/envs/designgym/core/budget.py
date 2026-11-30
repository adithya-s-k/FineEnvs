"""An action budget sized to the design: `reset(max_steps="auto")`.

One fixed budget is wrong for most tasks: a 3-element card needs a fraction of what a 12-element poster needs, and
a real app needs more actions than a built-in editor. The budget here is what a scripted expert spends on the same
design in the same editor, times a buffer:

    budget = ceil(buffer * (base + per_image * images + per_text * texts))

`images` counts every non-text element (pictures and shapes); text costs about twice as much (typing, font, size,
colour, alignment). Coefficients are least-squares fits on the DesignWorld-SFT expert traces (kept, latest version
of each trace, about 1,000 per editor, recorded with a realistic workspace, so they include finding files and
saving). On those traces the fit's p99 of actual/predicted is 1.19 to 1.30 per editor, so the default buffer of 1.5
leaves an expert-level agent about 50% headroom and leaves essentially no expert trace short (one in 1,000 on two
real apps). Actions are what the env counts (`max_steps`): GUI calls other than observation tools.

Refit with `scripts/fit_budget.py` when the recorder, the editors or the workspace change.
"""

from __future__ import annotations

import math

from .doc import DesignDoc

BUDGET_VERSION = 1
DEFAULT_BUFFER = 1.5
FLOOR, CEILING = 30, 1000  # never fewer than 30 actions; never more than the env's guard limit

# skin -> (base, per non-text element, per text element), actions. Fit 2026-11-09 on about 14k traces.
COEF: dict[str, tuple[float, float, float]] = {
    # built-in editors
    "figma": (7.9, 13.7, 26.1),
    "canva": (11.5, 13.9, 27.6),
    "photoshop": (12.2, 13.0, 26.3),
    "slides": (13.9, 14.2, 26.0),
    "powerpoint": (15.5, 14.3, 29.0),
    "inkscape": (15.6, 12.9, 27.2),
    # real apps (a plugin's apps add their own fits: `COEF.update(...)` in its register())
    "inkscape-desktop": (20.9, 14.1, 38.6),
    "penpot": (24.1, 13.5, 28.9),
}
# an editor with no fit yet (a new plugin app): the pooled built-in-editor fit
DEFAULT_COEF = (12.8, 13.7, 27.0)


def expected_actions(doc: DesignDoc, skin: str | None) -> float:
    """What the scripted expert spends recreating `doc` in `skin` (GUI actions)."""
    texts = sum(1 for e in doc.elements if e.kind == "text")
    others = len(doc.elements) - texts
    base, per_other, per_text = COEF.get(skin or "", DEFAULT_COEF)
    return base + per_other * others + per_text * texts


def step_budget(doc: DesignDoc, skin: str | None, buffer: float = DEFAULT_BUFFER) -> int:
    """The GUI action budget for one episode: the expert's expected actions times `buffer`, clamped."""
    if buffer <= 0:
        raise ValueError("budget buffer must be positive")
    return max(FLOOR, min(CEILING, math.ceil(buffer * expected_actions(doc, skin))))
