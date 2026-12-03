"""Shared loading and saving so every system writes predictions in one format."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import yaml

from occucode.onet import PROC, ROOT

PREDS = ROOT / "results" / "preds"


def config() -> dict:
    return yaml.safe_load((ROOT / "configs" / "experiments.yaml").read_text())


def eval_sets(sample: dict[str, int] | None = None, seed: int = 0) -> dict[str, pd.DataFrame]:
    """cal, test, test_unseen and edge. With sample, each set is cut to at most that many rows."""
    t = pd.read_parquet(PROC / "titles.parquet")
    e = pd.read_parquet(PROC / "edge_cases.parquet")
    sets = {s: t[t.split == s].reset_index(drop=True) for s in ["cal", "test", "test_unseen"]}
    sets["edge"] = e.reset_index(drop=True)
    if os.environ.get("SMOKE"):  # quick end-to-end check of the GPU steps
        sample = dict.fromkeys(sets, 20)
    if sample:
        sets = {k: (v.sample(n=min(len(v), sample[k]), random_state=seed).reset_index(drop=True)
                    if k in sample else v) for k, v in sets.items()}
    for v in sets.values():
        v["codes"] = v["codes"].map(list)
    return sets


def train_titles() -> pd.DataFrame:
    t = pd.read_parquet(PROC / "titles.parquet")
    t = t[t.split == "train"].reset_index(drop=True)
    t["codes"] = t["codes"].map(list)
    return t


def catalog() -> pd.DataFrame:
    c = pd.read_parquet(PROC / "catalog.parquet")
    c["tasks"] = c["tasks"].map(list)
    return c


def save_preds(system: str, split: str, df: pd.DataFrame) -> Path:
    PREDS.mkdir(parents=True, exist_ok=True)
    p = PREDS / f"{system}__{split}.parquet"
    df.to_parquet(p)
    return p
