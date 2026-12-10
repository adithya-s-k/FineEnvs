"""The v2 task generator on a synthetic universe: membership is exact for every selector, gold only from grounded and
non-excluded cells, no guessable or selector-fixed text columns, constraints always stated, eval universes held out."""

import json
import random
from collections import Counter

from widesec.build import taskgen as tg
from widesec.columns import COLUMNS, DERIVED
from widesec.numbers import Num, matches, norm_text

SICS = ["2834", "2836", "3841", "7372", "6022", "1311", "3674"]
STATES2 = ["MA", "CA", "TX", "NY", "NJ"]
AUDITORS = ["Ernst & Young LLP", "KPMG LLP", "Deloitte & Touche LLP", "BDO USA, P.C.", "Grant Thornton LLP"]
CITIES = {"MA": ["Boston", "Cambridge"], "CA": ["San Diego", "Palo Alto"], "TX": ["Houston", "Austin"],
          "NY": ["New York", "Rochester"], "NJ": ["Princeton", "Newark"]}


def world(n=220, seed=0) -> tg.World:
    rng = random.Random(seed)
    uni, g, raw, items = {}, {}, {}, {}
    for i in range(n):
        cik = 1000 + i
        st = rng.choice(STATES2)
        u = {"cik": cik, "ticker": f"T{i:03d}", "name": f"Company {i:03d} Inc", "all_tickers": f"T{i:03d}",
             "sic": rng.choice(SICS), "hq_state": st, "hq_city_record": rng.choice(CITIES[st]),
             "incorporation_state_record": rng.choice(["DE", "DE", "NV", "MD", "NY"]),
             "exchanges": rng.choice(["Nasdaq", "NYSE", "Nasdaq", "NYSE,Nasdaq"]),
             "fiscal_year_end": rng.choice(["1231", "1231", "0630", "0930", "0331"]), "tenk_accns": json.dumps(["a"])}
        uni[cik] = u
        cells, rv = {}, {}
        for col in COLUMNS.values():
            if col.hidden or col.id in DERIVED:
                continue
            if col.kind == "text":
                v = {"auditor": rng.choice(AUDITORS), "hq_city": u["hq_city_record"], "exchange": "Nasdaq",
                     "incorporation_state": "Delaware", "auditor_city": rng.choice(["Boston", "Chicago", "Dallas", "Denver"]),
                     "ceo_name": f"Person {i}"}[col.id]
            else:
                v = round(rng.uniform(-1, 1) * 10 ** rng.uniform(6, 10)) if col.id in ("net_income", "operating_cash_flow") \
                    else round(10 ** rng.uniform(6.5, 10.5)) if col.kind == "money" else round(10 ** rng.uniform(2, 5))
                rv[col.id] = float(v)
            if rng.random() < 0.9:
                cells[col.id] = {"column": col.id, "gold": json.dumps(v), "alts": json.dumps([v]),
                                 "evidence": json.dumps([f"c{cik}-{col.id}"]), "accn": f"acc{cik}", "status": "grounded"}
        rv["employees"] = rv.get("employees", 500.0)
        tg._derive(cells)
        g[cik], raw[cik] = cells, rv
        items[cik] = [(f"2025-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}", rng.choice(list(tg.ITEMS)))
                      for _ in range(rng.randint(0, 8))]
    return tg.World(uni, g, raw, items)


def truth(w: tg.World, spec: dict) -> set:
    """Re-derive the matching companies from a spec, independently of the selector code."""
    t = spec["type"]
    U = w.uni
    sic = lambda c, s: not s or U[c]["sic"].startswith(s)
    if t == "named":
        return set(spec["ciks"])
    if t == "industry":
        return {c for c in U if sic(c, spec["sic"])}
    if t == "industry_state":
        return {c for c in U if sic(c, spec["sic"]) and U[c]["hq_state"] == spec["state"]}
    if t == "state":
        return {c for c in U if U[c]["hq_state"] == spec["state"]}
    if t == "city":
        return {c for c in U if U[c]["hq_city_record"] == spec["city"] and U[c]["hq_state"] == spec["state"]}
    if t == "incorporation":
        return {c for c in U if U[c]["incorporation_state_record"] == spec["inc"] and sic(c, spec["sic"])}
    if t == "exchange":
        return {c for c in U if sic(c, spec["sic"]) and spec["exchange"] in U[c]["exchanges"].split(",")}
    if t == "fye":
        return {c for c in U if U[c]["fiscal_year_end"][:2] == f"{spec['month']:02d}" and sic(c, spec["sic"])}
    if t == "auditor":
        return {c for c in U if sic(c, spec["sic"]) and norm_text(json.loads(w.g[c]["auditor"]["gold"])) == spec["auditor"]}
    if t in ("event", "rare_event"):
        a, b = tg.WINDOWS[spec["window"]]
        return {c for c in U if sic(c, spec.get("sic")) and any(a <= d <= b and i == spec["item"] for d, i in w.items[c])}
    if t == "event_count":
        return {c for c in U if sic(c, spec["sic"]) and sum(i == spec["item"] for d, i in w.items[c]) >= spec["n"]}
    if t == "sign":
        return {c for c in U if sic(c, spec["sic"]) and (w.raw[c][spec["metric"]] < 0) == spec["negative"]}
    if t == "threshold":
        f = (lambda v: v > spec["cut"]) if spec["above"] else (lambda v: v < spec["cut"])
        return {c for c in U if sic(c, spec["sic"]) and f(w.raw[c][spec["metric"]])}
    if t == "topk":
        base = [c for c in U if sic(c, spec["sic"])]
        return set(sorted(base, key=lambda c: w.raw[c][spec["metric"]], reverse=spec["largest"])[: spec["k"]])
    if t == "union":
        out = set()
        for p in spec["parts"]:
            out |= truth(w, {"type": p["kind"], **{k: v for k, v in p.items() if k != "kind"}})
        return out
    raise AssertionError(t)


def test_generator_invariants():
    w = world()
    bench = {(1000, "revenue"), (1001, "net_income"), (1002, "auditor")}
    w.excluded_cells = bench
    out, ev, stats = tg.generate(w, 400, 0, {"easy": .2, "medium": .4, "hard": .3, "long": .1}, set(), 0.1)
    assert len(out) >= 300, stats
    kinds = Counter(t["selector"] for t in out)
    assert len(kinds) >= 10, kinds  # most selectors fire
    for t in out + ev:
        assert {r["cik"] for r in t["rows"]} == truth(w, t["spec"]), (t["selector"], t["spec"])
        assert len(t["columns"]) == len(set(t["columns"]))
        assert t["n_cells"] >= 0.75 * len(t["rows"]) * len(t["columns"]) - 1e-9 or t in out  # train may lose eval cells
        for r in t["rows"]:
            for c, cell in r["cells"].items():
                assert (r["cik"], c) not in bench
                assert c in t["columns"]
                if c in DERIVED:
                    assert cell.get("support") and len(cell["support"]) == 2
        assert tg.SELECTOR_FIXES.get(t["selector"]) not in t["columns"]
        for c in t["columns"]:
            if COLUMNS[c].kind == "text" and len(t["rows"]) >= 5:
                vals = Counter(norm_text(str(r["cells"][c]["gold"])) for r in t["rows"] if c in r["cells"])
                assert not vals or vals.most_common(1)[0][1] <= 0.6 * sum(vals.values()) + 1e-9, (c, vals)
        # every constraint is stated
        s = t["spec"]
        if s.get("sic"):
            assert f"SIC code {s['sic']}" in t["request"]
        if s.get("item"):
            assert f"Item {s['item']}" in t["request"]
        if t["selector"] == "topk":
            assert str(s["k"]) in t["request"]
        for c in t["columns"]:
            if c in tg.NOTES:
                assert tg.NOTES[c] in t["request"]
    # eval universes never appear in training
    ev_keys = {json.dumps({k: v for k, v in t["spec"].items() if k != "columns"}, sort_keys=True) for t in ev}
    assert all(json.dumps({k: v for k, v in t["spec"].items() if k != "columns"}, sort_keys=True) not in ev_keys for t in out)


def test_threshold_gap_and_topk_cut():
    w = world(seed=3)
    rng = random.Random(1)
    for _ in range(400):
        s = tg.sel_threshold(w, rng, 3, 40)
        if s and s.kind == "threshold":
            base = [c for c in w.uni if w.uni[c]["sic"].startswith(s.params["sic"])]
            assert all(abs(abs(w.raw[c][s.params["metric"]]) - s.params["cut"]) >= 0.05 * s.params["cut"] for c in base)
        t = tg.sel_topk(w, rng, 3, 10)
        if t:
            assert len(t.ciks) == t.params["k"]


def test_wording_varies():
    w = world()
    out, _, _ = tg.generate(w, 300, 1, {"easy": .3, "medium": .4, "hard": .3}, set(), 0.0)
    assert len({t["wording"]["opener"] for t in out}) >= 10
    assert len({t["wording"]["list"] for t in out}) == 3


def test_per_share_matching():
    n = Num(0, 4, 1.23, 2, 1.0, False)
    assert matches(n, 1.23, kind="per_share")
    assert not matches(n, 1.23)  # money mode never reads a bare decimal as dollars
    assert not matches(Num(0, 1, 2, 0, 1.0, False), 1.7, kind="per_share")


def test_derived_columns():
    cs = {"revenue": {"gold": "200000000", "alts": "[200000000]", "evidence": '["r"]', "accn": "a"},
          "gross_profit": {"gold": "50000000", "alts": "[50000000]", "evidence": '["g"]', "accn": "a"},
          "total_assets": {"gold": "120000000", "alts": "[120000000]", "evidence": '["t"]', "accn": "a"},
          "assets_prev": {"gold": "100000000", "alts": "[100000000]", "evidence": '["p"]', "accn": "a"}}
    tg._derive(cs)
    assert json.loads(cs["gross_margin"]["gold"]) == 25.0
    assert json.loads(cs["asset_growth"]["gold"]) == 20.0
    assert cs["gross_margin"]["support"] == [50000000, 200000000]


def test_hard_test_set_is_held_out_and_never_trained():
    w = world(n=400, seed=5)
    test, stats = tg.generate_test(w, 25, 0, eval_frac=0.5)
    assert len(test) >= 5, stats
    for t in test:
        assert 5 <= len(t["columns"]) <= 7 and len(t["rows"]) >= 12
        assert {r["cik"] for r in t["rows"]} == truth(w, t["spec"])
        assert t["coverage"] >= 0.6
        key = json.dumps({"kind": t["selector"], **{k: v for k, v in t["spec"].items() if k not in ("columns", "type")}},
                         sort_keys=True)
        assert tg.held_out(key, 0.5)
    w.excluded_cells = {(r["cik"], c) for t in test for r in t["rows"] for c in t["columns"]}
    out, _, _ = tg.generate(w, 200, 0, {"medium": .5, "hard": .5}, set(), 0.5)
    for t in out:
        for r in t["rows"]:
            assert not any((r["cik"], c) in w.excluded_cells for c in r["cells"])


def test_company_holdout_never_graded_in_training_but_graded_in_eval():
    w = world(n=400, seed=9)
    w.heldout = {c for c in w.uni if tg.held_out(f"company:{c}", 0.25)}
    w.eval_excluded = set()
    w.excluded_cells = {(c, col) for c in w.heldout for col in COLUMNS}
    out, ev, _ = tg.generate(w, 300, 0, {"easy": .2, "medium": .5, "hard": .3}, set(), 0.15)
    assert len(out) >= 200 and ev
    for t in out:
        for r in t["rows"]:
            assert not (r["cik"] in w.heldout and r["cells"])
            assert {r["cik"] for r in t["rows"]} == truth(w, t["spec"])
    assert any(r.get("heldout") and r["cells"] for t in ev for r in t["rows"])
    assert all(t["clean_cells"] == sum(len(r["cells"]) for r in t["rows"] if r.get("heldout")) for t in ev)


def test_deep_tier_is_few_cells_and_mostly_hard_columns():
    w = world(n=300, seed=11)
    out, ev, stats = tg.generate(w, 200, 0, {"deep": 1.0}, set(), 0.0)
    assert len(out) >= 150, stats
    heavy = 0
    for t in out:
        assert t["tier"] == "deep" and t["selector"] == "named"
        assert 1 <= len(t["rows"]) <= 3 and 3 <= len(t["columns"]) <= 5
        assert {r["cik"] for r in t["rows"]} == truth(w, t["spec"])
        heavy += sum(c in tg.HEAVY for c in t["columns"]) / len(t["columns"])
        for c in t["columns"]:
            if c in tg.NOTES:
                assert tg.NOTES[c] in t["request"]
    assert heavy / len(out) >= 0.55  # mostly computed / proxy columns, not one-lookup values
    assert any(len(t["rows"]) == 1 for t in out)
