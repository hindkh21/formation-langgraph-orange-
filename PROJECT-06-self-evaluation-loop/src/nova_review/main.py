"""CLI for the self-correcting answer desk. ✅ PROVIDED as-is.

    python -m nova_review.main --ask "What's your return window and refund timing?"
    python -m nova_review.main --ask-agent "Do you ship to Canada, and how fast?"
    python -m nova_review.main --eval            # offline batch report over prod logs
    python -m nova_review.main --build-dataset   # print the eval examples as JSON
    python -m nova_review.main --langsmith-eval  # push dataset + evaluate() (needs LANGSMITH_API_KEY)

`--ask` / `--ask-agent` / `--eval` / `--langsmith-eval` call a real model
(uses AWS Bedrock; AWS credentials come from the environment). `--build-dataset` runs fully offline.
"""

from __future__ import annotations

import argparse
import asyncio
import json

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage

from .dataset import examples_from_logs, load_gold, load_logs
from .kb import retrieve
from .loop import ANSWER_SYSTEM, build_self_correcting_graph
from .middleware import SelfCorrectionMiddleware
from .offline_eval import evaluate_dataset, summarize_report

CHAT_MODEL = "bedrock:eu.anthropic.claude-haiku-4-5-20251001-v1:0"
JUDGE_MODEL = "bedrock:eu.anthropic.claude-haiku-4-5-20251001-v1:0"


def _one_shot_answer(model):
    async def answer_fn(example) -> str:
        block = "\n".join(f"[{i + 1}] {c}" for i, c in enumerate(example.context)) or "(no context)"
        reply = await model.ainvoke(
            [SystemMessage(content=ANSWER_SYSTEM), HumanMessage(content=f"KB CONTEXT\n{block}\n\nQUESTION\n{example.question}")]
        )
        return reply.content

    return answer_fn


async def _ask(question: str) -> None:
    graph = build_self_correcting_graph(CHAT_MODEL, JUDGE_MODEL)
    async for update in graph.astream({"question": question}, stream_mode="updates"):
        for node, payload in update.items():
            if "answer" in payload:
                print(f"\n[{node}] draft (iteration {payload.get('iterations', '?')}):\n  {payload['answer']}")
            if "verdict" in payload:
                v = payload["verdict"]
                print(f"[{node}] score={v.overall_score:.2f} passed={v.passed}")
                print(f"         {v.feedback}")


async def _ask_agent(question: str) -> None:
    judge = init_chat_model(JUDGE_MODEL)
    agent = create_agent(
        model=CHAT_MODEL,
        tools=[],
        system_prompt=ANSWER_SYSTEM + "\n\nKB CONTEXT:\n" + "\n".join(retrieve(question)),
        middleware=[SelfCorrectionMiddleware(judge, max_revisions=2)],
    )
    result = await agent.ainvoke({"messages": [{"role": "user", "content": question}]})
    print(f"\nfinal answer (after {result.get('revisions', 0)} revision(s)):\n  {result['messages'][-1].content}")


async def _eval() -> None:
    examples = examples_from_logs(load_logs(), gold=load_gold())
    model = init_chat_model(CHAT_MODEL)
    report = await evaluate_dataset(_one_shot_answer(model), examples, init_chat_model(JUDGE_MODEL))
    print(summarize_report(report))


def _build_dataset() -> None:
    examples = examples_from_logs(load_logs(), gold=load_gold())
    print(json.dumps([e.model_dump() for e in examples], indent=2, ensure_ascii=False))


def _langsmith_eval() -> None:
    from .langsmith_eval import run_langsmith_eval

    examples = examples_from_logs(load_logs(), gold=load_gold())
    results = run_langsmith_eval(init_chat_model(CHAT_MODEL), init_chat_model(JUDGE_MODEL), examples)
    print(results)


def main() -> None:
    parser = argparse.ArgumentParser(description="Nova Answers — self-correcting support desk.")
    parser.add_argument("--ask", metavar="Q", help="run the explicit self-correcting graph on Q")
    parser.add_argument("--ask-agent", metavar="Q", help="run create_agent + SelfCorrectionMiddleware on Q")
    parser.add_argument("--eval", action="store_true", help="offline batch quality report over prod logs")
    parser.add_argument("--build-dataset", action="store_true", help="print the eval dataset as JSON (offline)")
    parser.add_argument("--langsmith-eval", action="store_true", help="push dataset + run LangSmith evaluate()")
    args = parser.parse_args()

    load_dotenv("../my_key.env")

    if args.build_dataset:
        _build_dataset()
    elif args.langsmith_eval:
        _langsmith_eval()
    elif args.eval:
        asyncio.run(_eval())
    elif args.ask_agent:
        asyncio.run(_ask_agent(args.ask_agent))
    elif args.ask:
        asyncio.run(_ask(args.ask))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
