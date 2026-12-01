"""Nova Client — how NovaGroup's channels (web, mobile, CRM) call the deployed agent.

Depends on `langgraph-sdk` only: a client never imports the agent's code,
it talks to the LangGraph server over HTTP.
"""

__all__ = ["client", "smoke", "main"]
