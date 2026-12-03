"""Supervised baseline: TF-IDF features (word and character n-grams) with a linear classifier.

It can only predict occupations it saw in training, which is the point of comparing it on test_unseen.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier

from occucode.io import eval_sets, save_preds, train_titles

tr = train_titles().explode("codes")
word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1, sublinear_tf=True)
char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
X = hstack([word.fit_transform(tr.title), char.fit_transform(tr.title)]).tocsr()
t0 = time.time()
clf = SGDClassifier(loss="log_loss", alpha=2e-6, max_iter=30, tol=None, n_jobs=-1, random_state=0)
clf.fit(X, tr.codes)
print(f"fit {time.time() - t0:.0f}s on {X.shape}")

for name, df in eval_sets().items():
    Xq = hstack([word.transform(df.title), char.transform(df.title)]).tocsr()
    P = clf.predict_proba(Xq)
    order = np.argsort(-P, axis=1)[:, :10]
    ranked = [clf.classes_[r].tolist() for r in order]
    out = pd.DataFrame({
        "title": df.title, "codes": df.codes,
        "pred": [r[0] for r in ranked], "ranked": ranked,
        "conf": P[np.arange(len(P)), order[:, 0]],
    })
    for c in ["kind", "hard"]:
        if c in df:
            out[c] = df[c].values
    save_preds("tfidf_logreg", name, out)
    print(name, "acc", np.mean([p in g for p, g in zip(out.pred, out.codes, strict=True)]).round(3))
