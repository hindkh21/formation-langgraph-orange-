"""Manual smoke-test CLI for the Nova Assistant TokenOps stack.

✅ PROVIDED as-is — not a graded deliverable, but the fastest way to *see*
your four levers doing something. Three modes:

Interactive chat, with the graph state streamed live to the terminal
(this is the "state streaming to the front-end" requirement — the same
`stream_mode` payloads a web UI would consume):

    python -m nova_tokenops.main

Benchmark — replays `data/eval_queries.json` through a baseline agent
(large model, no middleware) and the optimized agent (all levers), and
prints the latency + cost difference:

    python -m nova_tokenops.main --benchmark

Fan-out demo — one compound question answered sequentially vs. in
parallel, with wall-clock timing:

    python -m nova_tokenops.main --fanout "What is your return policy, how long is delivery, and do you ship to Canada?"

All three need AWS Bedrock access — already configured in `my_key.env`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from statistics import quantiles

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import InMemorySaver

from .agent import SYSTEM_PROMPT, build_agent
from .budget import CostTrackingMiddleware
from .parallel import answer_parallel, answer_sequential

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
EVAL_QUERIES = DATA_DIR / "eval_queries.json"

BASELINE_MODEL = "bedrock:eu.anthropic.claude-sonnet-4-5-20250929-v1:0"


# --------------------------------------------------------------------------
# Interactive mode — live state streaming.
# --------------------------------------------------------------------------
def _stream_turn(agent, user_input: str, config: dict) -> None:
    """Run one turn, printing graph events as they arrive.

    Consumes three stream modes at once, exactly as a front-end would:
      * "updates"  -> which node just ran (progress bar material)
      * "messages" -> assistant tokens, printed as they stream
      * "custom"   -> anything a tool emitted via get_stream_writer
    """
    printed_prefix = False
    for mode, chunk in agent.stream(
        {"messages": [{"role": "user", "content": user_input}]},
        config,
        stream_mode=["updates", "messages", "custom"],
    ):
        if mode == "updates":
            for node_name in chunk:
                print(f"\n  · [{node_name}]", end="", flush=True)
        elif mode == "custom":
            print(f"\n  · (tool) {chunk}", end="", flush=True)
        elif mode == "messages":
            token, meta = chunk
            if meta.get("langgraph_node") != "model":
                continue
            text = token.content if isinstance(token.content, str) else ""
            if text and not printed_prefix:
                print("\nAgent: ", end="", flush=True)
                printed_prefix = True
            if text:
                print(text, end="", flush=True)
    print()


def run_interactive() -> None:
    agent = build_agent(budget_usd=None, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "cli-session"}}
    print("Nova Assistant — Ctrl+C to quit. Graph events stream live below.\n")
    while True:
        try:
            user_input = input("You: ")
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            return
        _stream_turn(agent, user_input, config)


# --------------------------------------------------------------------------
# Benchmark mode.
# --------------------------------------------------------------------------
def _p(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    return quantiles(values, n=100)[int(pct) - 1]


def _run_suite(agent, queries: list[dict], label: str) -> dict:
    latencies: list[float] = []
    total_cost = 0.0
    for i, item in enumerate(queries):
        config = {"configurable": {"thread_id": f"{label}-{i}"}}
        start = time.perf_counter()
        result = agent.invoke(
            {"messages": [{"role": "user", "content": item["query"]}]}, config
        )
        latencies.append(time.perf_counter() - start)
        total_cost += float(result.get("spent_usd", 0.0))
    return {
        "label": label,
        "n": len(queries),
        "total_cost_usd": total_cost,
        "p50_s": _p(sorted(latencies), 50),
        "p95_s": _p(sorted(latencies), 95),
        "total_s": sum(latencies),
    }


def run_benchmark() -> None:
    queries = json.loads(EVAL_QUERIES.read_text(encoding="utf-8"))

    baseline = create_agent(
        model=init_chat_model(BASELINE_MODEL),
        tools=[],
        system_prompt=SYSTEM_PROMPT,
        middleware=[CostTrackingMiddleware(budget_usd=None)],
    )
    optimized = build_agent(budget_usd=None)

    before = _run_suite(baseline, queries, "baseline")
    after = _run_suite(optimized, queries, "optimized")

    def line(row: dict) -> str:
        return (
            f"{row['label']:<10}  cost=${row['total_cost_usd']:.5f}  "
            f"p50={row['p50_s']:.2f}s  p95={row['p95_s']:.2f}s  "
            f"wall={row['total_s']:.1f}s"
        )

    print(f"\n{before['n']} queries from {EVAL_QUERIES.name}\n")
    print(line(before))
    print(line(after))
    cost_cut = 1 - (after["total_cost_usd"] / before["total_cost_usd"]) if before["total_cost_usd"] else 0.0
    lat_cut = 1 - (after["p95_s"] / before["p95_s"]) if before["p95_s"] else 0.0
    print(f"\n  cost  -{cost_cut * 100:.0f}%   p95 latency  -{lat_cut * 100:.0f}%")


# --------------------------------------------------------------------------
# Fan-out demo.
# --------------------------------------------------------------------------
async def run_fanout(question: str) -> None:
    model = init_chat_model("bedrock:eu.anthropic.claude-haiku-4-5-20251001-v1:0")

    start = time.perf_counter()
    seq = await answer_sequential(question, model)
    seq_s = time.perf_counter() - start

    start = time.perf_counter()
    par = await answer_parallel(question, model)
    par_s = time.perf_counter() - start

    print(f"\nsub-questions: {seq.sub_questions}\n")
    print(f"sequential: {seq_s:.2f}s")
    print(f"parallel:   {par_s:.2f}s   (speed-up x{seq_s / par_s:.1f})" if par_s else "parallel:   0s")
    print(f"same answers: {seq.answers == par.answers}\n")
    print(par.merged)


def main() -> None:
    parser = argparse.ArgumentParser(description="Nova Assistant — TokenOps CLI.")
    parser.add_argument("--benchmark", action="store_true", help="baseline vs optimized over the eval set")
    parser.add_argument("--fanout", metavar="QUESTION", help="answer one compound question sequentially vs in parallel")
    args = parser.parse_args()

    load_dotenv("../my_key.env")

    if args.benchmark:
        run_benchmark()
    elif args.fanout:
        asyncio.run(run_fanout(args.fanout))
    else:
        run_interactive()


if __name__ == "__main__":
    main()
