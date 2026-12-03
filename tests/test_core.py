import random

import numpy as np
import pandas as pd

from occucode.edge import abbreviate, make_edge_cases, typo
from occucode.llm import parse_tool_calls, rerank_schema
from occucode.metrics import aurc, correct_at, ece, recall_at_k, risk_control_threshold, selective
from occucode.onet import normalize
from occucode.splits import make_splits


def toy_titles(n_occ=40, per=10):
    rows = []
    for o in range(n_occ):
        code = f"{11 + o % 5}-{1000 + o:04d}.00"
        for i in range(per):
            rows.append({"norm": f"title {o} {i}", "title": f"Title {o} {i}", "codes": (code,)})
    rows.append({"norm": "shared", "title": "Shared", "codes": ("11-1000.00", "12-1001.00")})
    t = pd.DataFrame(rows)
    t["n_codes"] = t.codes.map(len)
    return t


def test_normalize():
    assert normalize("  R&D Mgr (Sr.) ") == "r and d mgr sr"


def test_hierarchy_levels():
    assert correct_at("15-1252.00", ["15-1252.00"])
    assert not correct_at("15-1252.01", ["15-1252.00"])
    assert correct_at("15-1252.01", ["15-1252.00"], "detailed")
    assert correct_at("15-1299.08", ["15-1252.00"], "minor")
    assert not correct_at("15-2041.00", ["15-1252.00"], "minor")
    assert correct_at("15-2041.00", ["15-1252.00"], "major")
    assert not correct_at(None, ["15-1252.00"])


def test_splits_have_no_leakage():
    t, unseen = make_splits(toy_titles(), seed=1)
    u = set(unseen)
    train = t[t.split == "train"]
    assert not any(c in u for cs in train.codes for c in cs)
    assert all(all(c in u for c in cs) for cs in t[t.split == "test_unseen"].codes)
    assert t.groupby("norm").split.nunique().max() == 1
    assert set(t.split) <= {"train", "cal", "test", "test_unseen", "drop"}


def test_edge_cases():
    assert abbreviate("Senior Account Manager") == "Sr. Acct Mgr"
    assert abbreviate("Welder") is None
    rng = random.Random(0)
    t = typo("Electrician Helper", rng)
    assert t is not None and t != "Electrician Helper"
    test = pd.DataFrame({"title": ["Senior Account Manager", "Machine Operator"],
                         "codes": [("11-1.00",), ("51-1.00",)]})
    e = make_edge_cases(test, per_kind=5)
    assert set(e.kind) <= {"abbreviation", "typo", "posting_noise", "short_title"}
    assert (e.title != e.source_title).all()


def test_metrics():
    assert recall_at_k([["a", "b"], ["c", "d"]], [["b"], ["x"]], 2) == 0.5
    assert ece(np.array([1.0, 1.0]), np.array([1, 1])) == 0
    assert abs(ece(np.array([0.9, 0.9]), np.array([0, 0])) - 0.9) < 1e-9
    good = aurc(np.array([0.9, 0.8, 0.1]), np.array([1, 1, 0]))
    bad = aurc(np.array([0.1, 0.8, 0.9]), np.array([1, 1, 0]))
    assert good < bad


def test_risk_control_holds_on_synthetic():
    rng = np.random.default_rng(0)
    conf = rng.uniform(size=20000)
    correct = rng.uniform(size=20000) < conf  # perfectly calibrated
    t = risk_control_threshold(conf[:10000], correct[:10000], alpha=0.05, delta=0.1)
    assert np.isfinite(t)
    s = selective(conf[10000:], correct[10000:], t)
    assert s["accepted_error"] <= 0.06 and s["coverage"] > 0.03


def test_risk_control_refuses_when_impossible():
    conf = np.linspace(0, 1, 1000)
    assert risk_control_threshold(conf, np.zeros(1000, bool)) == np.inf


def test_parse_tool_calls():
    txt = ('ok <tool_call>\n{"name": "search_occupations", "arguments": {"query": "manager"}}\n</tool_call>'
           '<tool_call>{"name": "submit_answer", "arguments": "{\\"code\\": \\"11-1021.00\\", \\"confidence\\": 0.8}"}'
           '</tool_call>')
    calls = parse_tool_calls(txt)
    assert [c["name"] for c in calls] == ["search_occupations", "submit_answer"]
    assert calls[1]["arguments"]["code"] == "11-1021.00"
    assert parse_tool_calls("no calls") == []


def test_rerank_schema_restricts_codes():
    s = rerank_schema(["11-1011.00"])
    assert s["properties"]["code"]["enum"] == ["11-1011.00", "NONE"]


def test_rerank_prompt_with_examples():
    from occucode.llm import rerank_messages
    cat = pd.DataFrame({"occ_title": ["Welders"], "description": ["Weld metal. More text."]},
                       index=["51-4121.00"])
    m = rerank_messages("Pipe Welder", ["51-4121.00"], cat, {"51-4121.00": ["Arc Welder", "Tig Welder"]})
    assert "Titles listed under it: Arc Welder; Tig Welder" in m[1]["content"]
    assert "Titles listed under it" not in rerank_messages("Pipe Welder", ["51-4121.00"], cat)[1]["content"]


def test_missing_prediction_is_wrong():
    assert not correct_at(float("nan"), ["15-1252.00"], "detailed")
