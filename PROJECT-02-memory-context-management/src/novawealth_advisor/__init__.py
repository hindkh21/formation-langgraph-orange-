"""NovaWealth Advisor — a memory- and context-aware financial advisor agent.

This package is the starting skeleton for PROJECT 2 (see ../brief.ipynb). You
will complete the TODOs to make the advisor remember a client's risk profile
across sessions (long-term memory), keep the token/cost budget of long
conversations under control (context compression), and stop stuffing every
tool into every prompt regardless of what the client is actually asking
about (dynamic skill injection).
"""

__all__ = ["state", "db", "skills", "tools", "middleware", "agent"]
