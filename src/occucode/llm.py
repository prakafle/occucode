"""LLM steps run with vLLM on open-weight models: rerank with structured output, and a tool-calling agent."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import pandas as pd

SYSTEM = ("You are an occupation coder for HR analytics. You map a job title to the O*NET-SOC occupation "
          "whose work best matches it. Job titles can be abbreviated, misspelled or padded with words "
          "from a job posting.")


def first_sentence(text: str) -> str:
    m = re.match(r"(.+?\.)(\s|$)", text)
    return m.group(1) if m else text


def describe(cat: pd.DataFrame, code: str) -> str:
    r = cat.loc[code]
    return f"{code} {r.occ_title}: {first_sentence(r.description)}"


# ---------- structured-output rerank ----------

def rerank_schema(cands: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "reason": {"type": "string", "maxLength": 300},
            "code": {"type": "string", "enum": [*cands, "NONE"]},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        },
        "required": ["reason", "code", "confidence"],
        "additionalProperties": False,
    }


def rerank_messages(title: str, cands: list[str], cat: pd.DataFrame,
                    examples: dict[str, list[str]] | None = None) -> list[dict]:
    """Prompt for the rerank step. With examples, each candidate also shows job titles known to belong to it."""
    lines = []
    for i, c in enumerate(cands):
        line = f"{i + 1}. {describe(cat, c)}"
        if examples is not None and examples.get(c):
            line += "\n   Titles listed under it: " + "; ".join(examples[c])
        lines.append(line)
    lines = "\n".join(lines)
    user = (f"Job title: {title}\n\nCandidate occupations (from a search, best match first):\n{lines}\n\n"
            "Pick the candidate code that fits this job title best, or NONE if no candidate fits. "
            "Reply in JSON with a one-sentence reason, the code, and your confidence that the code is right "
            "as a probability between 0 and 1.")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def parse_json(text: str) -> dict | None:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                return None
    return None


def structured(schema: dict) -> dict:
    """Keyword argument for SamplingParams that forces JSON matching schema (handles both vLLM APIs)."""
    try:
        from vllm.sampling_params import StructuredOutputsParams
        return {"structured_outputs": StructuredOutputsParams(json=schema)}
    except ImportError:
        from vllm.sampling_params import GuidedDecodingParams
        return {"guided_decoding": GuidedDecodingParams(json=schema)}


# ---------- agent with tool calling ----------

TOOLS = [
    {"type": "function", "function": {
        "name": "search_occupations",
        "description": "Search the O*NET occupation catalog. Use plain words, for example expand abbreviations "
                       "or fix spelling first. Returns the best matching occupations.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "get_occupation",
        "description": "Get the full description and main tasks of one occupation by its O*NET-SOC code.",
        "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}}},
    {"type": "function", "function": {
        "name": "submit_answer",
        "description": "Submit the final occupation code for the job title. Call this exactly once, at the end.",
        "parameters": {"type": "object", "properties": {
            "code": {"type": "string", "description": "O*NET-SOC code such as 15-1252.00, or NONE"},
            "confidence": {"type": "number", "description": "probability between 0 and 1 that the code is right"}},
            "required": ["code", "confidence"]}}},
]

TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def parse_tool_calls(text: str) -> list[dict]:
    calls = []
    for m in TOOL_CALL.finditer(text):
        d = parse_json(m.group(1))
        if d and "name" in d:
            args = d.get("arguments", {})
            if isinstance(args, str):
                args = parse_json(args) or {}
            calls.append({"name": d["name"], "arguments": args})
    return calls


def agent_messages(title: str, cands: list[str], cat: pd.DataFrame) -> list[dict]:
    lines = "\n".join(f"- {describe(cat, c)}" for c in cands)
    user = (f"Job title: {title}\n\nA first search returned:\n{lines}\n\n"
            "If one of these clearly fits, submit it. If not, search again with a better query or look up an "
            "occupation's tasks, then submit. Submit NONE only if nothing in the catalog fits.")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


@dataclass
class AgentState:
    title: str
    messages: list[dict]
    done: bool = False
    answer: str | None = None
    confidence: float = 0.0
    n_search: int = 0
    n_lookup: int = 0
    n_steps: int = 0
    prompt_tokens: int = 0
    gen_tokens: int = 0
    invalid: int = 0
    trace: list[str] = field(default_factory=list)


class Tools:
    def __init__(self, cat: pd.DataFrame, search_fn, k: int = 5):
        self.cat, self.search_fn, self.k = cat, search_fn, k

    def run(self, st: AgentState, call: dict) -> str:
        name, a = call["name"], call["arguments"]
        if name == "search_occupations":
            st.n_search += 1
            codes = self.search_fn(str(a.get("query", "")), self.k)
            return "\n".join(f"- {describe(self.cat, c)}" for c in codes)
        if name == "get_occupation":
            st.n_lookup += 1
            code = str(a.get("code", ""))
            if code not in self.cat.index:
                st.invalid += 1
                return f"Unknown code {code}."
            r = self.cat.loc[code]
            tasks = "\n".join(f"- {t}" for t in r.tasks)
            return f"{code} {r.occ_title}\n{r.description}\nMain tasks:\n{tasks}"
        if name == "submit_answer":
            code = str(a.get("code", "NONE"))
            if code != "NONE" and code not in self.cat.index:
                st.invalid += 1
                return f"Unknown code {code}. Submit a valid O*NET-SOC code."
            st.done, st.answer = True, code
            try:
                st.confidence = min(max(float(a.get("confidence", 0.0)), 0.0), 1.0)
            except (TypeError, ValueError):
                st.confidence = 0.0
            return "Answer recorded."
        st.invalid += 1
        return f"Unknown tool {name}."
