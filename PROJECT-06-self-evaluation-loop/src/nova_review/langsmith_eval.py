"""Push the offline dataset to LangSmith and run `evaluate()` on it.

This is the same rubric judge as `offline_eval.py`, but the dataset lives
in LangSmith (versioned, sharable, diffable across experiments) and the
per-example scores land on an experiment you can open in the UI.

Requires `LANGSMITH_API_KEY` (and `LANGSMITH_TRACING=true` to also see the
traces). The main `pytest` run does NOT exercise the live path -
`tests/test_langsmith_eval.py` checks the evaluator function offline with
fake `run` / `example` objects, and only runs `run_langsmith_eval` for
real when a key is present.

Provided: `push_dataset`, `build_target`, `run_langsmith_eval`. Your job:
the `groundedness_evaluator` body.
"""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from .judge import llm_judge
from .kb import retrieve
from .schemas import EvalExample

DATASET_NAME = "nova-answers-quality"


def push_dataset(examples: list[EvalExample], *, name: str = DATASET_NAME, client=None):
    """Create (or reuse) a LangSmith dataset and upload `examples`. - PROVIDED."""
    from langsmith import Client

    client = client or Client()
    if client.has_dataset(dataset_name=name):
        dataset = client.read_dataset(dataset_name=name)
    else:
        dataset = client.create_dataset(name, description="Nova Answers - grounded support replies, built from prod logs.")
    client.create_examples(
        dataset_id=dataset.id,
        examples=[
            {
                "inputs": {"question": ex.question, "context": ex.context},
                "outputs": {"reference_answer": ex.reference_answer},
                "metadata": ex.metadata,
            }
            for ex in examples
        ],
    )
    return dataset


def build_target(answer_model: BaseChatModel):
    """Return a target function `example.inputs -> {"answer": ...}` for
    `evaluate()`. - PROVIDED - a plain one-shot answer (no self-correction),
    so the experiment measures the *raw* generator against the rubric."""
    from langchain_core.messages import HumanMessage, SystemMessage

    from .loop import ANSWER_SYSTEM

    def target(inputs: dict) -> dict:
        context = inputs.get("context") or retrieve(inputs["question"])
        block = "\n".join(f"[{i + 1}] {c}" for i, c in enumerate(context)) or "(no context)"
        reply = answer_model.invoke(
            [SystemMessage(content=ANSWER_SYSTEM), HumanMessage(content=f"KB CONTEXT\n{block}\n\nQUESTION\n{inputs['question']}")]
        )
        return {"answer": reply.content}

    return target


def make_groundedness_evaluator(judge_model: BaseChatModel):
    """Build a LangSmith evaluator that scores one criterion of the rubric.

    The returned function has the LangSmith row-evaluator signature
    `(run, example) -> dict` - `run.outputs` is what `build_target`
    returned, `example.inputs` is the dataset row.
    """

    def groundedness_evaluator(run, example) -> dict:
        """Score how well the answer sticks to the KB context (one rubric criterion)."""
        # The dataset row: the question and the KB facts the answer may rely on.
        question = example.inputs["question"]
        context = example.inputs.get("context") or []

        # What the target produced for this row.
        answer = (run.outputs or {}).get("answer", "")

        # Same judge, same rubric as offline_eval.py.
        verdict = llm_judge(question, answer, context, judge_model)

        # LangSmith feedback format: a named score + a comment shown in the UI.
        return {
            "key": "groundedness",
            "score": verdict.criterion("groundedness"),
            "comment": verdict.feedback,
        }

    return groundedness_evaluator


def run_langsmith_eval(answer_model: BaseChatModel, judge_model: BaseChatModel, examples: list[EvalExample], *, experiment_prefix: str = "nova-selfcorrect"):
    """Upload `examples` and run `evaluate()` with the groundedness judge. - PROVIDED."""
    from langsmith import evaluate

    dataset = push_dataset(examples)
    return evaluate(
        build_target(answer_model),
        data=dataset.name,
        evaluators=[make_groundedness_evaluator(judge_model)],
        experiment_prefix=experiment_prefix,
    )