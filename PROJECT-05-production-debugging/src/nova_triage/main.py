"""Replay production incidents against the (broken) triage graph.

✅ PROVIDED as-is.

    python -m nova_triage.main --incident 2       # replay incident 2, print its trace
    python -m nova_triage.main --all              # replay all five
    python -m nova_triage.main --langsmith-check  # is tracing also going to LangSmith?
    python -m nova_triage.main                    # interactive chat, trace printed each turn

Set LANGSMITH_TRACING / LANGSMITH_API_KEY in my_key.env to also see every
run in https://smith.langchain.com — the trace there and the one this
prints locally are the same tree.
"""

from __future__ import annotations

import argparse
import asyncio
import json

from dotenv import load_dotenv

from .config import traced_config
from .graph import build_graph
from .paths import DATA_DIR
from .tracing import langsmith_status, run_traced, summarize_trace

INCIDENTS = json.loads((DATA_DIR / "incidents.json").read_text(encoding="utf-8"))


def _verdict(incident: dict, result: dict | None) -> str:
    if result is None:
        return "FAIL — run errored (see ERRORS above)"
    answer = result["messages"][-1].content.lower()
    routed = result.get("intent", "?")
    checks = []
    if routed != incident["expected_intent"]:
        checks.append(f"routed to {routed!r}, expected {incident['expected_intent']!r}")
    needle = incident.get("expected_contains")
    if needle and needle.lower() not in answer:
        checks.append(f"answer missing {needle!r}")
    banned = incident.get("expected_absent")
    if banned and banned.lower() in answer:
        checks.append(f"answer contains {banned!r} (should not)")
    return "PASS" if not checks else "FAIL — " + "; ".join(checks)


async def _replay(index: int) -> None:
    incident = INCIDENTS[index]
    graph = build_graph()
    result, collector = await run_traced(graph, incident["query"], config=traced_config(incident))

    print(f"\n=== {incident['id']} ({incident['brand']}) ===")
    print(f"customer: {incident['query']}")
    print("-" * 72)
    print(summarize_trace(collector))
    print("-" * 72)
    answer = result["messages"][-1].content if result else "<no answer — run failed>"
    print(f"agent: {answer}")
    print(f"verdict: {_verdict(incident, result)}")


async def _replay_all() -> None:
    for i in range(len(INCIDENTS)):
        await _replay(i)


async def _interactive() -> None:
    graph = build_graph()
    print("NovaGroup triage — Ctrl+C to quit. Trace printed after each turn.\n")
    while True:
        try:
            text = input("customer: ")
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            return
        result, collector = await run_traced(graph, text)
        print(summarize_trace(collector))
        answer = result["messages"][-1].content if result else "<run failed>"
        print(f"agent: {answer}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay triage incidents.")
    parser.add_argument("--incident", type=int, metavar="N", help="replay incident N (1-based)")
    parser.add_argument("--all", action="store_true", help="replay every incident")
    parser.add_argument("--langsmith-check", action="store_true", help="print LangSmith tracing status and exit")
    args = parser.parse_args()

    load_dotenv("../my_key.env")

    if args.langsmith_check:
        print(langsmith_status())
        return
    if args.all:
        asyncio.run(_replay_all())
    elif args.incident is not None:
        asyncio.run(_replay(args.incident - 1))
    else:
        asyncio.run(_interactive())


if __name__ == "__main__":
    main()
