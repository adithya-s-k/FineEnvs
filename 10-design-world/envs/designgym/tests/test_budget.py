"""The per-design action budget (core.budget)."""

from __future__ import annotations

import pytest

from designgym.core.budget import CEILING, COEF, DEFAULT_COEF, FLOOR, expected_actions, step_budget
from designgym.core.doc import DesignDoc, Element


def _doc(images: int, texts: int) -> DesignDoc:
    els = [Element(id=f"i{i}", kind="image", asset_id="a1") for i in range(images)]
    els += [Element(id=f"t{i}", kind="text", text="copy") for i in range(texts)]
    return DesignDoc(width=1000, height=800, elements=els)


def test_budget_follows_the_design():
    small, large = _doc(2, 1), _doc(8, 4)
    assert step_budget(small, "figma") < step_budget(large, "figma")
    # a text costs more than a picture (typing, font, size, colour)
    assert expected_actions(_doc(0, 1), "figma") > expected_actions(_doc(1, 0), "figma")
    # a real app needs more actions than the built-in editor for the same design
    assert step_budget(large, "inkscape-desktop") > step_budget(large, "figma")


def test_budget_formula_buffer_and_clamps():
    base, per_image, per_text = COEF["figma"]
    doc = _doc(5, 3)
    assert expected_actions(doc, "figma") == pytest.approx(base + 5 * per_image + 3 * per_text)
    assert step_budget(doc, "figma", buffer=2.0) > step_budget(doc, "figma", buffer=1.5)
    assert step_budget(_doc(0, 0), "figma") == FLOOR
    assert step_budget(_doc(200, 200), "inkscape-desktop") == CEILING
    with pytest.raises(ValueError):
        step_budget(doc, "figma", buffer=0)


def test_unknown_editor_uses_the_pooled_fit():
    doc = _doc(3, 2)
    base, per_image, per_text = DEFAULT_COEF
    assert expected_actions(doc, "some-new-app") == pytest.approx(base + 3 * per_image + 2 * per_text)
    assert expected_actions(doc, None) == expected_actions(doc, "some-new-app")
