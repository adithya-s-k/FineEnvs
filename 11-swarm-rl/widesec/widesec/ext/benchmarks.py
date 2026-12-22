"""Benchmark registry for `widesec.ext.evaluate --bench NAME --bench-args '{...}'`."""

from __future__ import annotations

from . import models as _models  # noqa: F401  (registers the ext model variants in widesec.models.MODELS)

NAMES = ("browsecomp_plus", "financebench", "qampari", "trqa", "widesearch", "finsearchcomp")  # last two: web search


def get(name: str, **kw):
    if name == "browsecomp_plus":
        from .browsecomp_plus import BrowseCompPlus

        return BrowseCompPlus(**kw)
    if name == "financebench":
        from .financebench import FinanceBench

        return FinanceBench(**kw)
    if name == "qampari":
        from .qampari import Qampari

        return Qampari(**kw)
    if name == "trqa":
        from .trqa import TRQA

        return TRQA(**kw)
    if name == "widesearch":
        from .widesearch import WideSearch

        return WideSearch(**kw)
    if name == "finsearchcomp":
        from .finsearchcomp import FinSearchComp

        return FinSearchComp(**kw)
    raise KeyError(name)
