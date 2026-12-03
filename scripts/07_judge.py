"""LLM-as-judge check: does a judge model's "acceptable" verdict agree with the O*NET gold labels?

The judge is a different model family from the systems it grades. Disagreements are written out for a
person to review by hand.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score
from vllm import LLM, SamplingParams

from occucode.io import PREDS, catalog, config
from occucode.llm import parse_json, structured
from occucode.metrics import correct_at
from occucode.onet import ROOT

cfg = config()
jc = cfg["judge"]
cat = catalog().set_index("code")
frames = []
for split in ["test", "test_unseen", "edge"]:
    d = pd.read_parquet(PREDS / f"{jc['system']}__{split}.parquet")
    d["split"] = split
    frames.append(d[d.pred.notna()])
df = pd.concat(frames).sample(n=jc["n"], random_state=cfg["seed"]).reset_index(drop=True)
df["codes"] = df["codes"].map(list)

SCHEMA = {"type": "object", "properties": {
    "reason": {"type": "string", "maxLength": 300},
    "verdict": {"type": "string", "enum": ["acceptable", "not_acceptable"]}},
    "required": ["reason", "verdict"], "additionalProperties": False}


def msg(title: str, code: str) -> list[dict]:
    r = cat.loc[code]
    return [{"role": "user", "content": (
        f"A job title was coded to an occupation.\n\nJob title: {title}\nOccupation: {code} {r.occ_title}\n"
        f"Description: {r.description}\n\nWould a careful HR analyst accept this occupation code for someone "
        "with this job title? Reply in JSON with a one-sentence reason and a verdict.")}]


llm = LLM(model=jc["hf"], max_model_len=4096, gpu_memory_utilization=0.85, seed=cfg["seed"])
sp = SamplingParams(temperature=0, max_tokens=200, **structured(SCHEMA))
outs = llm.chat([msg(t, c) for t, c in zip(df.title, df.pred, strict=True)], sp, use_tqdm=False)
df["judge"] = [(parse_json(o.outputs[0].text) or {}).get("verdict") for o in outs]
df["judge_reason"] = [(parse_json(o.outputs[0].text) or {}).get("reason") for o in outs]
df["gold_correct"] = [correct_at(p, g) for p, g in zip(df.pred, df.codes, strict=True)]
df["gold_correct_broad"] = [correct_at(p, g, "broad") for p, g in zip(df.pred, df.codes, strict=True)]
ok = df.judge.notna()
j = df.loc[ok, "judge"] == "acceptable"
g = df.loc[ok, "gold_correct"]
res = {
    "n": int(ok.sum()), "judge": jc["hf"], "graded_system": jc["system"],
    "judge_accept_rate": float(j.mean()), "gold_correct_rate": float(g.mean()),
    "agreement": float((j == g).mean()), "cohen_kappa": float(cohen_kappa_score(g, j)),
    "judge_accepts_when_gold_wrong": float(j[~g].mean()),
    "judge_rejects_when_gold_right": float((~j[g]).mean()),
    "judge_accepts_when_gold_wrong_but_same_broad_group": float(
        j[(~g) & df.loc[ok, "gold_correct_broad"]].mean()),
    "by_split": {s: float((j[df.loc[ok, "split"] == s] == g[df.loc[ok, "split"] == s]).mean())
                 for s in df.split.unique()},
}
(ROOT / "results" / "judge.json").write_text(json.dumps(res, indent=2))
dis = df.loc[ok][j != g].copy()
dis["pred_title"] = dis.pred.map(lambda c: cat.loc[c, "occ_title"])
dis["gold_titles"] = dis.codes.map(lambda cs: "; ".join(cat.loc[c, "occ_title"] for c in cs))
dis[["split", "title", "pred", "pred_title", "gold_titles", "judge", "judge_reason", "gold_correct"]].to_csv(
    ROOT / "results" / "judge_disagreements.csv", index=False)
print(json.dumps(res, indent=2), np.round(len(dis)))
