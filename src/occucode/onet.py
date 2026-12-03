"""Load the O*NET 31.0 database and turn it into a title table and an occupation catalog."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "db_31_0_csv"
PROC = ROOT / "data" / "processed"
CODE = "O*NET-SOC Code"


def normalize(title: str) -> str:
    """Lowercase, drop punctuation except letters, digits and spaces, squeeze whitespace."""
    t = title.lower().replace("&", " and ")
    t = re.sub(r"[^a-z0-9 ]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def load_titles(raw: Path = RAW) -> pd.DataFrame:
    """One row per unique normalized title, with the set of O*NET codes that list it (gold set)."""
    jt = pd.read_csv(raw / "job_titles.csv", dtype=str)
    jt["norm"] = jt["Job Title"].map(normalize)
    jt = jt[jt["norm"] != ""]
    g = jt.groupby("norm").agg(
        title=("Job Title", "first"),
        codes=(CODE, lambda s: tuple(sorted(set(s)))),
    )
    g = g.reset_index()
    g["n_codes"] = g["codes"].map(len)
    return g


def load_catalog(raw: Path = RAW, n_tasks: int = 5) -> pd.DataFrame:
    """One row per occupation: code, title, description and its top core tasks."""
    oc = pd.read_csv(raw / "occupation_data.csv", dtype=str).rename(columns={CODE: "code"})
    ts = pd.read_csv(raw / "task_statements.csv", dtype=str).rename(columns={CODE: "code"})
    ts["inc"] = pd.to_numeric(ts["Incumbents Responding"], errors="coerce").fillna(0)
    ts = ts.sort_values(["code", "Task Type", "inc"], ascending=[True, True, False])
    tasks = ts.groupby("code")["Task"].apply(lambda s: list(s)[:n_tasks])
    oc["tasks"] = oc["code"].map(tasks).map(lambda x: x if isinstance(x, list) else [])
    oc = oc.rename(columns={"Title": "occ_title", "Description": "description"})
    oc["doc"] = oc["occ_title"] + ". " + oc["description"]
    return oc[["code", "occ_title", "description", "tasks", "doc"]].reset_index(drop=True)


# SOC hierarchy. An O*NET code looks like 15-1252.00.
LEVELS = {
    "onet": lambda c: c,  # 15-1252.00, the full O*NET-SOC occupation
    "detailed": lambda c: c[:7],  # 15-1252, SOC detailed occupation
    "broad": lambda c: c[:6],  # 15-125
    "minor": lambda c: c[:5],  # 15-12
    "major": lambda c: c[:2],  # 15
}
