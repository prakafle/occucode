"""Edge cases built from test titles with fixed, seeded rules (the gold codes stay the same)."""

from __future__ import annotations

import random
import re

import pandas as pd

ABBREV = {
    "manager": "Mgr", "senior": "Sr.", "engineer": "Eng", "assistant": "Asst", "technician": "Tech",
    "representative": "Rep", "administrator": "Admin", "director": "Dir", "supervisor": "Supv",
    "coordinator": "Coord", "specialist": "Spec", "operator": "Op", "department": "Dept",
    "associate": "Assoc", "president": "Pres", "maintenance": "Maint", "mechanic": "Mech",
    "account": "Acct", "accounting": "Acctg", "information": "Info", "development": "Dev",
    "management": "Mgmt", "services": "Svcs", "service": "Svc", "medical": "Med", "registered": "Reg",
    "licensed": "Lic", "executive": "Exec", "analyst": "Anlst", "production": "Prod",
}
NOISE_PRE = ["Senior ", "Lead ", "Junior ", "Entry Level "]
NOISE_POST = [" II", " III", " - Remote", " (Night Shift)", " - Hiring Immediately", " - Full Time",
              " / Part Time", " - $500 Sign-On Bonus"]


def abbreviate(title: str) -> str | None:
    words = title.split()
    new = [ABBREV.get(w.lower().strip(",()"), w) for w in words]
    return " ".join(new) if new != words else None


def typo(title: str, rng: random.Random) -> str | None:
    words = title.split()
    long_ = [i for i, w in enumerate(words) if len(w) >= 5 and w.isalpha()]
    if not long_:
        return None
    i = rng.choice(long_)
    w = words[i]
    j = rng.randrange(1, len(w) - 1)
    if rng.random() < 0.5:  # swap two neighbouring letters
        w = w[:j] + w[j + 1] + w[j] + w[j + 2:]
    else:  # drop a letter
        w = w[:j] + w[j + 1:]
    words[i] = w
    return " ".join(words)


def posting_noise(title: str, rng: random.Random) -> str:
    t = title
    if rng.random() < 0.5:
        t = rng.choice(NOISE_PRE) + t
    t = t + rng.choice(NOISE_POST)
    return t.lower() if rng.random() < 0.3 else t


def short_title(title: str) -> str | None:
    """Keep only the last word ("Machine Operator" -> "Operator"): the hardest, most ambiguous case."""
    words = re.sub(r"\(.*?\)", "", title).split()
    return words[-1] if len(words) >= 2 else None


def make_edge_cases(test: pd.DataFrame, seed: int = 0, per_kind: int = 500) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for kind in ["abbreviation", "typo", "posting_noise", "short_title"]:
        sub = test.sample(frac=1.0, random_state=seed)
        out = []
        for _, r in sub.iterrows():
            if kind == "abbreviation":
                t = abbreviate(r.title)
            elif kind == "typo":
                t = typo(r.title, rng)
            elif kind == "posting_noise":
                t = posting_noise(r.title, rng)
            else:
                t = short_title(r.title)
            if t and t != r.title:
                out.append({"title": t, "source_title": r.title, "codes": r.codes, "kind": kind})
            if len(out) >= per_kind:
                break
        rows += out
    return pd.DataFrame(rows)
