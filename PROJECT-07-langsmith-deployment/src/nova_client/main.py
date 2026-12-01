"""Command-line channel for the deployed Nova Support service. ✅ PROVIDED.

    python -m nova_client.main --setup                                   # create the 3 brand assistants
    python -m nova_client.main --brand novastyle --ask "Can I return NG-2001?"
    python -m nova_client.main --brand novahome --ask "..." --stream
    python -m nova_client.main --brand novatech                          # interactive chat on one thread

Add `--url http://127.0.0.1:8124` (or whatever port) to target `langgraph up`.
"""

from __future__ import annotations

import argparse

from .client import (
    BRANDS,
    ask,
    connect,
    ensure_brand_assistants,
    history,
    send,
    start_conversation,
    stream_answer,
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Talk to the deployed Nova Support agent.")
    parser.add_argument("--url", default="http://127.0.0.1:2024")
    parser.add_argument("--brand", default="novatech", choices=sorted(BRANDS))
    parser.add_argument("--setup", action="store_true", help="create the brand assistants and exit")
    parser.add_argument("--ask", help="one stateless question")
    parser.add_argument("--stream", action="store_true", help="with --ask: stream the answer")
    args = parser.parse_args(argv)

    client = connect(args.url)

    if args.setup:
        for brand_id, assistant_id in ensure_brand_assistants(client).items():
            print(f"{brand_id:<10} -> assistant {assistant_id}")
        return

    if args.ask:
        if args.stream:
            for fragment in stream_answer(client, args.brand, args.ask):
                print(fragment, end="", flush=True)
            print()
        else:
            print(ask(client, args.brand, args.ask))
        return

    thread_id = start_conversation(client, args.brand)
    print(f"{BRANDS[args.brand]} Support — thread {thread_id}  (type /history or /quit)")
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text in {"/quit", "/exit"}:
            break
        if text == "/history":
            for role, content in history(client, thread_id):
                print(f"  [{role}] {content[:100]}")
            continue
        if text:
            print(f"bot> {send(client, thread_id, args.brand, text)}")


if __name__ == "__main__":
    main()
