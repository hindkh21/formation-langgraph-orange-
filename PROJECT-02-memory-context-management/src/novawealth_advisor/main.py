"""Manual smoke-test CLI.

Interactive mode:
    python -m novawealth_advisor.main --client CLIENT-001 --thread thread-1 --step onboarding

Reconnect demo (the "validate persistence" part of the brief):
    python -m novawealth_advisor.main --demo-reconnect --client CLIENT-001

The reconnect demo opens a *first* checkpointer/store connection, writes a
risk profile, closes the connection entirely (simulating the process
restarting / the client disconnecting), then opens a *brand-new* connection
with a *different* thread_id and shows the risk profile is still there —
short-term (checkpointer, per-thread) memory would NOT survive this; only
the long-term store does.

Provided as-is — not part of the graded deliverables, but the fastest way
to see whether your implementation actually solves the brief's core claim.
"""

from __future__ import annotations

import argparse

from dotenv import load_dotenv

from .agent import build_agent
from .db import get_checkpointer, get_database_url, get_store
from .tools import AdvisorContext


def _run_interactive(client_id: str, thread_id: str, step: str) -> None:
    db_url = get_database_url()
    with get_checkpointer(db_url) as checkpointer, get_store(db_url) as store:
        agent = build_agent(checkpointer, store)
        config = {"configurable": {"thread_id": thread_id}}

        print(f"Chatting as {client_id} (thread={thread_id}, step={step}). Ctrl+C to quit.\n")
        while True:
            try:
                user_input = input("You: ")
            except (EOFError, KeyboardInterrupt):
                print("\nBye!")
                break

            result = agent.invoke(
                {
                    "messages": [{"role": "user", "content": user_input}],
                    "current_step": step,
                },
                config=config,
                context=AdvisorContext(client_id=client_id),
            )
            print(f"Agent: {result['messages'][-1].content}\n")


def _run_reconnect_demo(client_id: str) -> None:
    db_url = get_database_url()

    print("=== Session 1: onboarding, then disconnecting ===")
    with get_checkpointer(db_url) as checkpointer, get_store(db_url) as store:
        agent = build_agent(checkpointer, store)
        agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": "I'm moderate risk tolerance, investing for 10 years.",
                    }
                ],
                "current_step": "onboarding",
            },
            config={"configurable": {"thread_id": "session-1-thread"}},
            context=AdvisorContext(client_id=client_id),
        )
    print("Connection closed — this simulates a full disconnect / process restart.\n")

    print("=== Session 2: brand-new thread, brand-new connection, reconnecting ===")
    with get_checkpointer(db_url) as checkpointer, get_store(db_url) as store:
        agent = build_agent(checkpointer, store)
        result = agent.invoke(
            {
                "messages": [{"role": "user", "content": "What do you remember about my risk profile?"}],
                "current_step": "market_update",
            },
            config={"configurable": {"thread_id": "session-2-thread"}},  # different thread!
            context=AdvisorContext(client_id=client_id),
        )
        print(f"Agent: {result['messages'][-1].content}\n")
        print(
            "If the agent correctly references moderate risk / 10-year horizon "
            "despite the new thread_id, persistence via the long-term Store works."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with the NovaWealth advisor.")
    parser.add_argument("--client", required=True, help="e.g. CLIENT-001")
    parser.add_argument("--thread", default="default-thread")
    parser.add_argument("--step", default="onboarding", choices=["onboarding", "market_update", "portfolio_review"])
    parser.add_argument("--demo-reconnect", action="store_true", help="run the disconnect/reconnect demo instead of chatting")
    args = parser.parse_args()

    load_dotenv("../my_key.env")

    if args.demo_reconnect:
        _run_reconnect_demo(args.client)
    else:
        _run_interactive(args.client, args.thread, args.step)


if __name__ == "__main__":
    main()
