"""The self-correcting loop as an explicit graph.

    generate -> evaluate -> (accept) -> END
                    |
                    +-> revise -> evaluate -> ...   (bounded by MAX_REVISIONS)

Provided: the state, the `generate` and `evaluate` nodes, and
`build_self_correcting_graph`. Your job: `revise_node` (regenerate using
the judge's feedback) and `route_after_eval` (accept / revise / give up).
"""

from __future__ import annotations

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from typing_extensions import NotRequired, TypedDict

from .judge import llm_judge
from .kb import retrieve
from .schemas import JudgeVerdict

MAX_REVISIONS = 2

ANSWER_SYSTEM = (
    "You are a NovaGroup support agent. Answer the customer using ONLY the "
    "KB context provided. If the context does not cover something, say you "
    "will check rather than guess. Answer every part of the question. Do "
    "not make unconditional promises."
)


class ReviewState(TypedDict):
    question: str
    context: list[str]
    answer: str
    verdict: NotRequired[JudgeVerdict]
    iterations: NotRequired[int]


def _as_model(model: str | BaseChatModel) -> BaseChatModel:
    return init_chat_model(model) if isinstance(model, str) else model


def _draft_prompt(question: str, context: list[str]) -> list:
    context_block = "\n".join(f"[{i + 1}] {c}" for i, c in enumerate(context)) or "(no context)"
    return [
        SystemMessage(content=ANSWER_SYSTEM),
        HumanMessage(content=f"KB CONTEXT\n{context_block}\n\nCUSTOMER QUESTION\n{question}"),
    ]


def _revision_prompt(question: str, context: list[str], previous_answer: str, feedback: str) -> list:
    """Same system prompt and KB context as the first draft, plus the previous
    answer and the judge's feedback, so the model fixes the specific issues."""
    context_block = "\n".join(f"[{i + 1}] {c}" for i, c in enumerate(context)) or "(no context)"
    return [
        SystemMessage(content=ANSWER_SYSTEM),
        HumanMessage(
            content=(
                f"KB CONTEXT\n{context_block}\n\n"
                f"CUSTOMER QUESTION\n{question}\n\n"
                f"YOUR PREVIOUS ANSWER\n{previous_answer}\n\n"
                f"REVIEWER FEEDBACK\n{feedback}\n\n"
                "Rewrite the answer to fix every issue in the feedback. Use ONLY "
                "the KB context. Return only the new answer to the customer."
            )
        ),
    ]


def make_generate_node(model: str | BaseChatModel):
    """- PROVIDED - retrieve context, write the first draft."""
    chat = model if not isinstance(model, str) else None

    async def generate_node(state: ReviewState, config=None):
        nonlocal chat
        if chat is None:
            chat = _as_model(model)
        context = state.get("context") or retrieve(state["question"])
        reply = await chat.ainvoke(_draft_prompt(state["question"], context), config)
        return {"context": context, "answer": reply.content, "iterations": 0}

    return generate_node


def make_evaluate_node(judge_model: str | BaseChatModel):
    """- PROVIDED - run the judge, store the verdict."""
    chat = judge_model if not isinstance(judge_model, str) else None

    async def evaluate_node(state: ReviewState, config=None):
        nonlocal chat
        if chat is None:
            chat = _as_model(judge_model)
        verdict = llm_judge(state["question"], state["answer"], state["context"], chat)
        return {"verdict": verdict}

    return evaluate_node


def make_revise_node(model: str | BaseChatModel):
    chat = model if not isinstance(model, str) else None

    async def revise_node(state: ReviewState, config=None):
        nonlocal chat
        if chat is None:
            chat = _as_model(model)

        # Give the model everything it needs to fix the SPECIFIC problems:
        # KB context, question, its previous answer, and the judge's feedback.
        prompt = _revision_prompt(
            question=state["question"],
            context=state["context"],
            previous_answer=state["answer"],
            feedback=state["verdict"].feedback,
        )
        reply = await chat.ainvoke(prompt, config)

        # New draft + one more revision counted (the loop stays bounded).
        return {"answer": reply.content, "iterations": state.get("iterations", 0) + 1}

    return revise_node


def route_after_eval(state: ReviewState) -> str:
    """Decide what happens after evaluate: "accept" (-> END) or "revise"."""
    # The judge is satisfied: ship it.
    if state["verdict"].passed:
        return "accept"
    # Out of retries: ship the best draft we have instead of looping forever.
    if state.get("iterations", 0) >= MAX_REVISIONS:
        return "accept"
    # Otherwise: one more revision.
    return "revise"


def build_self_correcting_graph(model: str | BaseChatModel, judge_model: str | BaseChatModel | None = None):
    """- PROVIDED - wires the three nodes + the loop edge."""
    graph = StateGraph(ReviewState)
    graph.add_node("generate", make_generate_node(model))
    graph.add_node("evaluate", make_evaluate_node(judge_model if judge_model is not None else model))
    graph.add_node("revise", make_revise_node(model))

    graph.add_edge(START, "generate")
    graph.add_edge("generate", "evaluate")
    graph.add_conditional_edges("evaluate", route_after_eval, {"accept": END, "revise": "revise"})
    graph.add_edge("revise", "evaluate")

    return graph.compile()