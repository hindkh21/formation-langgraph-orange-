"""The support knowledge base + a tiny retriever — ✅ PROVIDED.

`retrieve(question)` returns the KB snippets an answer must be grounded in.
It's deliberately a naive keyword-overlap retriever: retrieval quality is
not what this project is about, and a deterministic retriever keeps the
tests reproducible.
"""

from __future__ import annotations

import json
import re

from .paths import DATA_DIR

_WORD = re.compile(r"[a-z0-9]+")


def load_kb() -> list[dict]:
    with open(DATA_DIR / "kb.json", encoding="utf-8") as f:
        return json.load(f)


def _tokens(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


def retrieve(question: str, k: int = 3) -> list[str]:
    """Return up to `k` KB snippet texts, ranked by keyword overlap with the question."""
    q = _tokens(question)
    scored = []
    for entry in load_kb():
        overlap = len(q & _tokens(entry["title"] + " " + entry["text"]))
        if overlap:
            scored.append((overlap, entry["text"]))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [text for _, text in scored[:k]]
