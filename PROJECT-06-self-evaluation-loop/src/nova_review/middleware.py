"""The same self-correcting loop, packaged as a `create_agent` middleware.

`loop.py` is the loop as an explicit graph - good when you own the graph.
This is the loop when you *don't*: drop `SelfCorrectionMiddleware` into any
`create_agent(...)` and its `after_model` hook judges every answer and, if
it fails the rubric, injects the feedback and jumps back to the model -
bounded by `max_revisions`.

Provided: the state schema, `__init__`, and the question/answer helpers.
Your job: the `after_model` body.
"""

from __future__ import annotations

from langchain.agents.middleware import AgentMiddleware, AgentState, hook_config
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from typing_extensions import NotRequired

from .judge import llm_judge
from .kb import retrieve


class SelfCorrectionState(AgentState):
    revisions: NotRequired[int]


def _latest_ai_text(messages) -> str:
    for m in reversed(messages):
        if m.type == "ai":
            return m.content if isinstance(m.content, str) else str(m.content)
    return ""


def _first_human_text(messages) -> str:
    for m in messages:
        if m.type == "human":
            return m.content if isinstance(m.content, str) else str(m.content)
    return ""


class SelfCorrectionMiddleware(AgentMiddleware):
    """Judge each answer; on failure, feed the critique back and retry."""

    state_schema = SelfCorrectionState

    def __init__(
        self,
        judge_model: BaseChatModel,
        *,
        max_revisions: int = 2,
        retriever=retrieve,
    ) -> None:
        super().__init__()
        self.judge_model = judge_model
        self.max_revisions = max_revisions
        self.retriever = retriever
        # For tests/inspection: every (answer, verdict) this hook has seen.
        self.reviews: list = []

    @hook_config(can_jump_to=["model"])
    def after_model(self, state, runtime):
        """Judge the latest answer; on failure, inject feedback and retry."""
        messages = state["messages"]

        # 1. Nothing to judge if the model is calling a tool (not a final
        #    answer yet) or produced no text.
        if getattr(messages[-1], "tool_calls", None):
            return None
        answer = _latest_ai_text(messages)
        if not answer:
            return None

        # 2-3. The customer's question and the KB facts the answer may rely on.
        question = _first_human_text(messages)
        context = self.retriever(question)

        # 4. Judge the answer, keep a record for tests/inspection.
        verdict = llm_judge(question, answer, context, self.judge_model)
        self.reviews.append((answer, verdict))

        # 5-6. Accept if it passes, or if we're out of retries.
        revisions = state.get("revisions", 0)
        if verdict.passed or revisions >= self.max_revisions:
            return None

        # 7. Otherwise: feed the critique back and send the model back to work.
        return {
            "messages": [
                HumanMessage(
                    content=(
                        "Your previous answer did not pass review. "
                        f"{verdict.feedback} "
                        "Rewrite the answer, fixing exactly those issues, using only the KB context."
                    )
                )
            ],
            "jump_to": "model",
            "revisions": revisions + 1,
        }