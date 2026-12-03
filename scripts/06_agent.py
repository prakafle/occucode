"""Tool-calling agent: the LLM can search the catalog again, read an occupation's tasks, then submit.

All titles in a set advance one step per batched LLM call, so the loop stays fast on one GPU.
"""

from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from vllm import LLM, SamplingParams

from occucode.io import PREDS, catalog, config, eval_sets, save_preds, train_titles
from occucode.llm import TOOLS, AgentState, Tools, agent_messages, parse_tool_calls
from occucode.onet import ROOT
from occucode.retrieval import build_index, score, top_k


def main() -> None:
    cfg = config()
    only = sys.argv[1:]
    catdf = catalog()
    cat = catdf.set_index("code")
    ac = cfg["agent"]
    retr = cfg["retrieval"]["llm_retriever"]
    sets = eval_sets(cfg["llm_sample"], seed=cfg["seed"])

    emb = SentenceTransformer(str(ROOT / cfg["embedders"]["finetuned"]), device="cuda")
    index = build_index(emb, catdf, train_titles())

    def search(query: str, k: int) -> list[str]:
        s = score(emb, index, [query])["combined"]
        return top_k(s, index.codes, k)[0][0]

    tools = Tools(cat, search, k=ac["search_k"])

    for m in cfg["llms"]:
        if only and m["name"] not in only:
            continue
        llm = LLM(model=m["hf"], max_model_len=8192, gpu_memory_utilization=0.75, seed=cfg["seed"],
                  enable_prefix_caching=True)
        sp = SamplingParams(temperature=0, max_tokens=ac["max_tokens"])
        llm.chat([[{"role": "user", "content": "Say hi."}]] * 8, SamplingParams(max_tokens=8), use_tqdm=False)  # warm-up
        for split, df in sets.items():
            r = pd.read_parquet(PREDS / f"{retr}__{split}.parquet").drop_duplicates("title").set_index("title")
            states = [AgentState(t, agent_messages(t, list(r.loc[t, "ranked"][:ac["search_k"]]), cat))
                      for t in df.title]
            t0 = time.time()
            for _ in range(ac["max_steps"]):
                active = [s for s in states if not s.done]
                if not active:
                    break
                outs = llm.chat([s.messages for s in active], sp, tools=TOOLS, use_tqdm=False,
                                chat_template_kwargs={"enable_thinking": False})
                for s, o in zip(active, outs, strict=True):
                    text = o.outputs[0].text
                    s.n_steps += 1
                    s.prompt_tokens += len(o.prompt_token_ids)
                    s.gen_tokens += len(o.outputs[0].token_ids)
                    s.messages.append({"role": "assistant", "content": text})
                    calls = parse_tool_calls(text)
                    if not calls:
                        s.invalid += 1
                        s.messages.append({"role": "user", "content": "Please answer by calling one of the tools."})
                        continue
                    for c in calls:
                        s.trace.append(f"{c['name']}({c['arguments']})")
                        s.messages.append({"role": "tool", "content": tools.run(s, c)})
                        if s.done:
                            break
            dt = time.time() - t0
            out = df[["title", "codes"] + [x for x in ["kind", "hard"] if x in df]].reset_index(drop=True).copy()
            out["pred"] = [None if s.answer in (None, "NONE") else s.answer for s in states]
            out["finished"] = [s.done for s in states]
            out["said_none"] = [s.answer == "NONE" for s in states]
            out["conf"] = [s.confidence for s in states]
            out["conf_verbal"] = out["conf"]
            for f in ["n_search", "n_lookup", "n_steps", "prompt_tokens", "gen_tokens", "invalid"]:
                out[f] = [getattr(s, f) for s in states]
            out["trace"] = [" | ".join(s.trace) for s in states]
            out["retr_pred"] = [r.loc[t, "ranked"][0] for t in df.title]
            out["sec_per_1k"] = 1000 * dt / len(df)
            save_preds(f"agent_{m['name']}", split, out)
            acc = np.mean([p in g if p else False for p, g in zip(out.pred, out.codes, strict=True)])
            print(f"{m['name']} {split}: agent acc {acc:.3f}, finished {out.finished.mean():.3f}, "
                  f"searches/title {out.n_search.mean():.2f}, {1000 * dt / len(df):.0f}s per 1k", flush=True)
        del llm


if __name__ == "__main__":  # vLLM starts worker processes with spawn here
    main()
