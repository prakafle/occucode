"""Dense retrieval over the occupation catalog.

Each occupation gets two scores for a query title:
  doc   cosine similarity to the occupation's title plus description (works for any occupation)
  knn   best cosine similarity to a training title listed under that occupation (only seen occupations)
The combined score is the larger of the two.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

QUERY_PREFIX = "Represent this job title for finding its occupation: "


@dataclass
class Index:
    codes: np.ndarray  # (n_occ,)
    doc_emb: torch.Tensor  # (n_occ, d)
    title_emb: torch.Tensor  # (n_train_rows, d)
    title_occ: torch.Tensor  # (n_train_rows,) occupation index of each training row
    title_text: list[str]  # (n_train_rows,) the training titles themselves


def encode(model, texts: list[str], prefix: str = "", bs: int = 256) -> torch.Tensor:
    emb = model.encode([prefix + t for t in texts], batch_size=bs, convert_to_tensor=True,
                       normalize_embeddings=True, show_progress_bar=False)
    return emb.float()


def build_index(model, catalog: pd.DataFrame, train: pd.DataFrame) -> Index:
    codes = catalog["code"].to_numpy()
    pos = {c: i for i, c in enumerate(codes)}
    rows = train.explode("codes")
    doc_emb = encode(model, catalog["doc"].tolist())
    title_emb = encode(model, rows["title"].tolist(), QUERY_PREFIX)
    title_occ = torch.tensor([pos[c] for c in rows["codes"]], device=title_emb.device)
    return Index(codes, doc_emb, title_emb, title_occ, rows["title"].tolist())


def score(model, index: Index, queries: list[str], bs: int = 1024) -> dict[str, np.ndarray]:
    q = encode(model, queries, QUERY_PREFIX)
    n_occ = len(index.codes)
    doc, knn = [], []
    for i in range(0, len(q), bs):
        qb = q[i:i + bs]
        doc.append((qb @ index.doc_emb.T).cpu())
        if len(index.title_emb):
            s = qb @ index.title_emb.T
            out = torch.full((len(qb), n_occ), -1.0, device=s.device)
            out.scatter_reduce_(1, index.title_occ.expand(len(qb), -1), s, reduce="amax", include_self=True)
            knn.append(out.cpu())
    d = torch.cat(doc).numpy()
    k = torch.cat(knn).numpy() if knn else np.full_like(d, -1.0)
    return {"doc": d, "knn": k, "combined": np.maximum(d, k)}


def top_k(scores: np.ndarray, codes: np.ndarray, k: int = 10) -> tuple[list[list[str]], np.ndarray]:
    idx = np.argsort(-scores, axis=1)[:, :k]
    return [codes[r].tolist() for r in idx], np.take_along_axis(scores, idx, axis=1)


def examples(model, index: Index, queries: list[str], ranked: list[list[str]], n: int = 3,
             bs: int = 512) -> list[dict[str, list[str]]]:
    """For each query and each candidate occupation, the n training titles under it most similar to the query."""
    pos = {c: i for i, c in enumerate(index.codes)}
    q = encode(model, queries, QUERY_PREFIX)
    by_occ = {}
    for t, o in enumerate(index.title_occ.tolist()):
        by_occ.setdefault(o, []).append(t)
    by_occ = {o: torch.tensor(v, device=index.title_emb.device) for o, v in by_occ.items()}
    out = []
    for i in range(0, len(q), bs):
        s = q[i:i + bs] @ index.title_emb.T
        for j, cands in enumerate(ranked[i:i + bs]):
            d = {}
            for c in cands:
                idx = by_occ.get(pos[c])
                if idx is not None:
                    top = idx[torch.topk(s[j, idx], min(n, len(idx))).indices].tolist()
                    d[c] = [index.title_text[t] for t in top]
                else:
                    d[c] = []
            out.append(d)
    return out
