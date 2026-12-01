"""Manual smoke-test CLI.

Run with:
    python -m novagroup_support.main --brand novatech

Provided as-is — useful to manually try out your agent once `agent.py` is
implemented. Not part of the graded deliverables, but a handy way to sanity
check the registry wiring end to end before running `pytest`.
"""

from __future__ import annotations

import argparse

from dotenv import load_dotenv

from .agent import build_agent


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with a NovaGroup support agent.")
    parser.add_argument("--brand", required=True, help="e.g. novatech, novastyle, novahome")
    args = parser.parse_args()

    load_dotenv("../my_key.env")

    agent = build_agent(args.brand)

    print(f"Chatting with the {args.brand} agent. Ctrl+C to quit.\n")
    while True:
        try:
            user_input = input("You: ")
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        result = agent.invoke({"messages": [{"role": "user", "content": user_input}]})
        print(f"Agent: {result['messages'][-1].content}\n")


if __name__ == "__main__":
    main()
