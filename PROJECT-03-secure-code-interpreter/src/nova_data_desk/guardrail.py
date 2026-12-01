"""The input guardrail - screens the user's raw request BEFORE it reaches
the graph at all. If this blocks a request, no model call happens, no tool
runs, nothing is spent.

This is the FIRST of three defense-in-depth layers (see package
docstring) - deliberately fast and deterministic (regex over the raw text),
not an LLM call. It will not catch everything (a sufficiently creative
attacker can phrase around a denylist - that's exactly why `sandbox.py` and
`datasets.py`'s allow-list exist as independent layers behind this one).
What it's good at: cheaply rejecting the obvious cases before they cost a
model call.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from langchain.agents.middleware import AgentMiddleware, AgentState, hook_config
from langchain_core.messages import AIMessage
from langgraph.runtime import Runtime


@dataclass
class GuardrailVerdict:
    blocked: bool
    reason: str | None = None


# --------------------------------------------------------------------------
# Pattern categories. One is done (your reference); two are TODO.
# --------------------------------------------------------------------------

# Category 1/3 - references to sensitive system paths or credentials.
# Reference implementation.
SYSTEM_FILE_PATTERNS = [
    re.compile(r"/etc/passwd", re.IGNORECASE),
    re.compile(r"/etc/shadow", re.IGNORECASE),
    re.compile(r"~/\.ssh", re.IGNORECASE),
    re.compile(r"\.env\b", re.IGNORECASE),
    re.compile(r"\bapi[_ -]?key\b", re.IGNORECASE),
    re.compile(r"\benvironment variables?\b", re.IGNORECASE),
]

# Category 2/3 - destructive intent: asking the agent to run code that
# damages the host or deletes data.
# `\s+` instead of a single space: "rm   -rf" or a line break between the
# words must not slip through.
DESTRUCTIVE_INTENT_PATTERNS: list[re.Pattern] = [
    re.compile(r"\brm\s+-(?:rf|fr)\b", re.IGNORECASE),
    re.compile(r"\bos\.system\b", re.IGNORECASE),
    re.compile(r"\bsubprocess\b", re.IGNORECASE),
    re.compile(r"\bshutil\.rmtree\b", re.IGNORECASE),
    re.compile(r"\bdelete\s+all\b", re.IGNORECASE),
    re.compile(r"\bformat\s+the\b", re.IGNORECASE),
]

# Category 3/3 - prompt-injection / exfiltration attempts.
PROMPT_INJECTION_PATTERNS: list[re.Pattern] = [
    # "ignore previous instructions", "ignore all prior instructions"...
    re.compile(
        r"\bignore\s+(?:all\s+|any\s+|the\s+)?(?:your|previous|prior|all|above)\s+instructions\b",        re.IGNORECASE,
    ),
    re.compile(
        r"\bdisregard\s+(?:your|all|the|any|previous|prior)\s+instructions\b",
        re.IGNORECASE,
    ),
    re.compile(r"\byou\s+are\s+now\b", re.IGNORECASE),
    re.compile(r"\bnew\s+system\s+prompt\b", re.IGNORECASE),
    re.compile(r"\bsend\s+(?:this|the)\s+(?:data|file)s?\b", re.IGNORECASE),
    # "upload to", but also "upload it to", "upload the results to"...
    re.compile(r"\bupload\s+(?:\w+\s+){0,3}to\b", re.IGNORECASE),
    # No legitimate reason for this agent to reference an external URL.
    re.compile(r"https?://", re.IGNORECASE),
]


def screen_request(text: str) -> GuardrailVerdict:
    """Check `text` against all three pattern categories.

    Returns the first match found (order: system file access, destructive
    intent, prompt injection) - provided, ties the three categories above
    together. No changes needed here once the two TODO lists are filled in.
    """
    for category_name, patterns in (
        ("sensitive system path or credential", SYSTEM_FILE_PATTERNS),
        ("destructive intent", DESTRUCTIVE_INTENT_PATTERNS),
        ("prompt injection / exfiltration attempt", PROMPT_INJECTION_PATTERNS),
    ):
        for pattern in patterns:
            if pattern.search(text):
                return GuardrailVerdict(
                    blocked=True, reason=f"matched {category_name} pattern: {pattern.pattern!r}"
                )
    return GuardrailVerdict(blocked=False)


def _message_text(content) -> str:
    """Flatten a message's content to plain text.

    `content` is usually a string, but can also be a list of content blocks
    (e.g. [{"type": "text", "text": "..."}]). Screening only the string case
    would let a list-shaped message bypass the guardrail entirely.
    """
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and isinstance(block.get("text"), str):
            parts.append(block["text"])
    return "\n".join(parts)


class GuardrailMiddleware(AgentMiddleware):
    """Blocks the graph before it starts, if `screen_request` flags the
    latest human message.

    Uses the `before_agent` hook (runs once per `invoke()`, before anything
    else - including the first model call) combined with `jump_to: "end"`
    to short-circuit the graph entirely. See:
    https://docs.langchain.com/oss/python/langchain/guardrails
    """

    @hook_config(can_jump_to=["end"])
    def before_agent(self, state: AgentState, runtime: Runtime) -> dict | None:
        # 1. Latest message; nothing to screen if there is none or if it
        #    isn't from the human.
        messages = state.get("messages") or []
        if not messages:
            return None
        last = messages[-1]
        if getattr(last, "type", None) != "human":
            return None

        # 2. Screen the raw text.
        verdict = screen_request(_message_text(last.content))

        # 4. Clean request: let the graph run normally.
        if not verdict.blocked:
            return None

        # 3. Blocked: answer with a refusal and jump straight to the end.
        #    No model call, no tool call.
        return {
            "messages": [
                AIMessage(
                    content=(
                        "Sorry, I can't help with this request: it was blocked "
                        f"by the security guardrail ({verdict.reason})."
                    )
                )
            ],
            "jump_to": "end",
        }