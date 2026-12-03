"""Score every evaluation title against the catalog with the base and fine-tuned embedders.

Writes one prediction file per (embedder, scoring) pair. The LLM steps read their candidates from these files.
"""

from __future__ import annotations

import json

import pandas as pd
from sentence_transformers import SentenceTransformer

from occucode.io import catalog, config, eval_sets, save_preds, train_titles
from occucode.onet import ROOT
from occucode.retrieval import build_index, examples, score, top_k

cfg = config()
cat = catalog()
tr = train_titles()
sets = eval_sets()
for emb_name, path in cfg["embedders"].items():
    model = SentenceTransformer(str(ROOT / path) if emb_name == "finetuned" else path, device="cuda")
    index = build_index(model, cat, tr)
    for split, df in sets.items():
        S = score(model, index, df.title.tolist())
        for kind in ["doc", "combined"]:
            ranked, sc = top_k(S[kind], index.codes, k=max(10, cfg["retrieval"]["k"]))
            out = pd.DataFrame({"title": df.title, "codes": df.codes, "pred": [r[0] for r in ranked],
                                "ranked": ranked, "conf": sc[:, 0], "margin": sc[:, 0] - sc[:, 1],
                                "scores": list(sc)})
            for c in ["kind", "hard"]:
                if c in df:
                    out[c] = df[c].values
            system = f"{emb_name}_{kind}"
            if system == cfg["retrieval"]["llm_retriever"]:  # labeled examples for the few-shot rerank variant
                ex = examples(model, index, df.title.tolist(), [r[:cfg["retrieval"]["k"]] for r in ranked])
                out["examples"] = [json.dumps(e) for e in ex]
            save_preds(system, split, out)
        print(emb_name, split, "done")
    del model

