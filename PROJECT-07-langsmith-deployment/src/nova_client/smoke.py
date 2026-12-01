"""Post-deployment smoke test: does the *running* service behave?

Unit tests prove the code is right; a smoke test proves the **deployment**
is — right image, right env file, right brand config reaching the factory,
model credentials working. Run it after every `langgraph dev` / `langgraph
up`; it exits non-zero on failure so a CI job can gate on it.

    python -m nova_client.smoke --url http://127.0.0.1:2024
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from typing import Any

from langgraph_sdk.client import SyncLangGraphClient

from .client import (
    connect,
    ensure_brand_assistants,
    send,
    start_conversation,
)


@dataclass(frozen=True)
class SmokeCase:
    """One scripted request and what the deployment must do with it. ✅ PROVIDED."""

    name: str
    brand_id: str
    question: str
    expected_tool: str | None = None  # must appear among the tools called
    forbidden_tool: str | None = None  # must NOT appear among the tools called


@dataclass
class SmokeResult:
    """Outcome of one `SmokeCase`. ✅ PROVIDED."""

    case: SmokeCase
    passed: bool
    tools_called: list[str] = field(default_factory=list)
    latency_s: float = 0.0
    answer: str = ""
    error: str | None = None


SMOKE_CASES = [
    SmokeCase("novatech-warranty", "novatech", "Is my order NG-1001 still under warranty?",
              expected_tool="check_warranty_status"),
    SmokeCase("novastyle-returns", "novastyle", "Can I still return order NG-2001?",
              expected_tool="suggest_return_options"),
    SmokeCase("novahome-delivery", "novahome", "When can you deliver order NG-3001?",
              expected_tool="get_delivery_slot"),
    # Brand isolation: NovaStyle has no warranty tool. If this calls it, the
    # brand config is NOT reaching make_graph and every run is "novatech".
    SmokeCase("brand-isolation", "novastyle", "Is my order NG-1001 still under warranty?",
              forbidden_tool="check_warranty_status"),
]


def tools_called(messages: list[dict[str, Any]]) -> list[str]:
    """Names of every tool the model called, in order, across `messages`. ✅ PROVIDED."""
    return [
        call["name"]
        for message in messages
        if message.get("type") == "ai"
        for call in message.get("tool_calls") or []
    ]


def run_case(client: SyncLangGraphClient, case: SmokeCase) -> SmokeResult:
    """Run one case on a fresh thread and judge it."""
    start = time.perf_counter()
    try:
        thread_id = start_conversation(client, case.brand_id)
        answer = send(client, thread_id, case.brand_id, case.question)
        state = client.threads.get_state(thread_id)
    except Exception as exc:  # noqa: BLE001 — a smoke test reports, never crashes
        return SmokeResult(case, passed=False, latency_s=time.perf_counter() - start,
                           error=f"{type(exc).__name__}: {exc}")
    latency = time.perf_counter() - start

    called = tools_called(state["values"]["messages"])
    problems = []
    if not answer.strip():
        problems.append("empty answer")
    if case.expected_tool and case.expected_tool not in called:
        problems.append(f"expected tool {case.expected_tool!r} not called")
    if case.forbidden_tool and case.forbidden_tool in called:
        problems.append(f"forbidden tool {case.forbidden_tool!r} was called")

    return SmokeResult(
        case,
        passed=not problems,
        tools_called=called,
        latency_s=latency,
        answer=answer,
        error="; ".join(problems) or None,
    )


def run_smoke(client: SyncLangGraphClient, cases: list[SmokeCase] = SMOKE_CASES) -> list[SmokeResult]:
    """Make sure the brand assistants exist, then run every case. ✅ PROVIDED."""
    ensure_brand_assistants(client)
    return [run_case(client, case) for case in cases]


def print_report(results: list[SmokeResult]) -> None:
    """Human-readable summary, one line per case. ✅ PROVIDED."""
    for r in results:
        mark = "✅" if r.passed else "❌"
        tools = ", ".join(r.tools_called) or "-"
        print(f"{mark} {r.case.name:<20} {r.latency_s:5.1f}s  tools=[{tools}]")
        if r.error:
            print(f"     ↳ {r.error}")
    n_ok = sum(r.passed for r in results)
    print(f"\n{n_ok}/{len(results)} smoke cases passed")


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint. ✅ PROVIDED."""
    parser = argparse.ArgumentParser(description="Smoke-test a running Nova Support deployment.")
    parser.add_argument("--url", default="http://127.0.0.1:2024",
                        help="LangGraph server URL (dev: 2024, up: the --port you chose)")
    args = parser.parse_args(argv)
    results = run_smoke(connect(args.url))
    print_report(results)
    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
