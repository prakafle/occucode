"""Leakage-safe splits.

Titles are split as unique normalized strings, so the same title never sits in two splits.
A random 15% of occupations is held out completely: no training title maps to any of them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_splits(titles: pd.DataFrame, seed: int = 0, frac_unseen_occ: float = 0.15,
                frac_cal: float = 0.1, frac_test: float = 0.2) -> tuple[pd.DataFrame, list[str]]:
    rng = np.random.default_rng(seed)
    codes = sorted({c for cs in titles["codes"] for c in cs})
    n_unseen = round(frac_unseen_occ * len(codes))
    unseen = sorted(rng.choice(codes, size=n_unseen, replace=False).tolist())
    uset = set(unseen)

    touches = titles["codes"].map(lambda cs: any(c in uset for c in cs))
    only_unseen = titles["codes"].map(lambda cs: all(c in uset for c in cs))

    split = pd.Series("drop", index=titles.index)  # titles that mix seen and unseen codes are dropped
    split[only_unseen] = "test_unseen"
    seen_idx = titles.index[~touches].to_numpy().copy()
    rng.shuffle(seen_idx)
    n_test = round(frac_test * len(seen_idx))
    n_cal = round(frac_cal * len(seen_idx))
    split[seen_idx[:n_test]] = "test"
    split[seen_idx[n_test:n_test + n_cal]] = "cal"
    split[seen_idx[n_test + n_cal:]] = "train"
    out = titles.copy()
    out["split"] = split
    return out, unseen
