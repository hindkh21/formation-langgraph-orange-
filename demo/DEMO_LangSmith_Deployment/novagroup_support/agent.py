"""Assembles a brand's agent from the registry — reference solution.

See src/novagroup_support/agent.py for the trainee-facing skeleton.
"""

from __future__ import annotations

from langchain.agents import create_agent

from .brands import build_registry

CHAT_MODEL = "eu.anthropic.claude-haiku-4-5-20251001-v1:0"
CHAT_PROVIDER = "bedrock"


def build_agent(brand_id: str):
    """Build a ready-to-invoke agent for `brand_id`.

    Brand-agnostic on purpose: this function is identical for "novatech",
    "novastyle" and "novahome" — everything brand-specific comes from the
    registry, never from branching in here.
    """
    registry = build_registry()
    brand_config = registry.get(brand_id)

    return create_agent(
        model=f"{CHAT_PROVIDER}:{CHAT_MODEL}",
        tools=brand_config.tools,
        system_prompt=brand_config.system_prompt,
    )
