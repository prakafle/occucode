"""Retrieval-augmented reranking: the LLM picks one of the top-k retrieved occupations, in schema-checked JSON.

Three confidence signals are saved for each answer:
  conf_verbal   the confidence the model writes in its JSON (greedy decode)
  conf_vote     share of extra samples (temperature 0.7) that agree with the greedy answer
  conf_margin   gap between the first and second retrieval scores (no LLM needed)
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
from vllm import LLM, SamplingParams

from occucode.io import PREDS, catalog, config, eval_sets, save_preds
from occucode.llm import parse_json, rerank_messages, rerank_schema, structured

cfg = config()
# usage: 05_llm_rerank.py [llm names ...] [--variant plain|examples ...]
args = sys.argv[1:]
variants = [a.split("=", 1)[1] for a in args if a.startswith("--variant=")] or cfg["rerank"]["variants"]
only = [a for a in args if not a.startswith("--")]
cat = catalog().set_index("code")
k = cfg["retrieval"]["k"]
retr = cfg["retrieval"]["llm_retriever"]
sets = eval_sets(cfg["llm_sample"], seed=cfg["seed"])
rc = cfg["rerank"]

for m in cfg["llms"]:
    if only and m["name"] not in only:
        continue
    llm = LLM(model=m["hf"], max_model_len=4096, gpu_memory_utilization=0.85, seed=cfg["seed"],
              enable_prefix_caching=True)
    kw = {"chat_template_kwargs": {"enable_thinking": False}, "use_tqdm": False}
    llm.chat([[{"role": "user", "content": "Say hi."}]] * 8, SamplingParams(max_tokens=8), **kw)  # warm-up, untimed
    for v in variants:
        name = "rerank" if v == "plain" else "rerank-ex"
        for split, df in sets.items():
            r = pd.read_parquet(PREDS / f"{retr}__{split}.parquet").drop_duplicates("title").set_index("title")
            cands = [list(r.loc[t, "ranked"][:k]) for t in df.title]
            ex = ([json.loads(r.loc[t, "examples"]) for t in df.title] if v == "examples"
                  else [None] * len(df))
            msgs = [rerank_messages(t, c, cat, e) for t, c, e in zip(df.title, cands, ex, strict=True)]
            greedy = [SamplingParams(temperature=0, max_tokens=rc["max_tokens"], **structured(rerank_schema(c)))
                      for c in cands]
            sampled = [SamplingParams(temperature=rc["temperature"], n=rc["n_samples"], max_tokens=rc["max_tokens"],
                                      seed=cfg["seed"], **structured(rerank_schema(c))) for c in cands]
            t0 = time.time()
            g_out = llm.chat(msgs, greedy, **kw)
            t_greedy = time.time() - t0
            s_out = llm.chat(msgs, sampled, **kw)
            t_all = time.time() - t0

            rows = []
            for t, c, go, so in zip(df.title, cands, g_out, s_out, strict=True):
                j = parse_json(go.outputs[0].text) or {}
                code = j.get("code")
                votes = [(parse_json(o.text) or {}).get("code") for o in so.outputs]
                rows.append({
                    "pred": None if code in (None, "NONE") else code,
                    "said_none": code == "NONE", "parse_fail": not j,
                    "conf_verbal": float(j.get("confidence", 0.0) or 0.0),
                    "conf_vote": float(np.mean([v == code for v in votes])) if code else 0.0,
                    "reason": j.get("reason", ""),
                    "prompt_tokens": len(go.prompt_token_ids), "gen_tokens": len(go.outputs[0].token_ids),
                    "retr_pred": c[0], "cand_rank": c.index(code) + 1 if code in c else 0,
                })
            out = pd.concat([df[["title", "codes"] + [x for x in ["kind", "hard"] if x in df]].reset_index(drop=True),
                             pd.DataFrame(rows)], axis=1)
            out["conf_margin"] = r.loc[df.title, "margin"].to_numpy()
            out["conf"] = out["conf_verbal"]
            out["sec_per_1k_greedy"] = 1000 * t_greedy / len(df)
            out["sec_per_1k_with_votes"] = 1000 * t_all / len(df)
            save_preds(f"{name}_{m['name']}", split, out)
            acc = np.mean([p in g if p else False for p, g in zip(out.pred, out.codes, strict=True)])
            racc = np.mean([p in g for p, g in zip(out.retr_pred, out.codes, strict=True)])
            print(f"{name} {m['name']} {split}: acc {acc:.3f} vs retrieval top-1 {racc:.3f} "
                  f"({1000 * t_greedy / len(df):.0f}s per 1k greedy)", flush=True)
    del llm
