"""Build the title splits, the edge-case set and the occupation catalog from the raw O*NET files."""

from __future__ import annotations

import json

import numpy as np
from rapidfuzz import fuzz, process

from occucode.edge import make_edge_cases
from occucode.onet import PROC, load_catalog, load_titles
from occucode.splits import make_splits

PROC.mkdir(parents=True, exist_ok=True)
titles = load_titles()
cat = load_catalog()
titles, unseen = make_splits(titles, seed=0)

# Near-duplicate check: best fuzzy match of each evaluation title against all training titles.
train_norm = titles.loc[titles.split == "train", "norm"].tolist()
for s in ["cal", "test", "test_unseen"]:
    m = titles.split == s
    sc = process.cdist(titles.loc[m, "norm"].tolist(), train_norm, scorer=fuzz.token_sort_ratio, workers=-1,
                       dtype=np.uint8)
    titles.loc[m, "max_train_sim"] = sc.max(axis=1)
titles["hard"] = titles["max_train_sim"] < 80

edge = make_edge_cases(titles[titles.split == "test"], seed=0)

titles["codes"] = titles["codes"].map(list)
edge["codes"] = edge["codes"].map(list)
titles.to_parquet(PROC / "titles.parquet")
edge.to_parquet(PROC / "edge_cases.parquet")
cat.to_parquet(PROC / "catalog.parquet")

stats = {
    "occupations": len(cat),
    "unique_titles": len(titles),
    "titles_with_several_codes": int((titles.n_codes > 1).sum()),
    "unseen_occupations": len(unseen),
    "split_sizes": titles.split.value_counts().to_dict(),
    "hard_share": {s: float(titles.loc[titles.split == s, "hard"].mean()) for s in ["cal", "test", "test_unseen"]},
    "edge_sizes": edge.kind.value_counts().to_dict(),
}
(PROC / "unseen_occupations.json").write_text(json.dumps(unseen))
(PROC.parent.parent / "results").mkdir(exist_ok=True)
(PROC.parent.parent / "results" / "data_stats.json").write_text(json.dumps(stats, indent=2))
print(json.dumps(stats, indent=2))
