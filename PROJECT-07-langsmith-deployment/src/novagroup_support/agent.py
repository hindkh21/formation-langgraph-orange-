"""Assembles a brand's agent from the registry. ✅ PROVIDED.

PROJECT 1's reference solution, copied unchanged: deploying an agent must
not require rewriting it.
"""

from __future__ import annotations

from langchain.agents import create_agent

from .brands import build_registry

# ⚠️ Docker (`langgraph up`): Bedrock fails inside the image — on the training
# VM the AWS credentials come from the machine's IAM role, which the container
# can't see. To make `up` work, use a provider with an API key instead:
#   1. its key in src/my_key.env (e.g. OPENAI_API_KEY=...),
#   2. its LangChain package pinned in src/requirements.txt (e.g. langchain-openai),
#   3. change the two lines below (e.g. CHAT_PROVIDER = "openai" + one of its models).
# This is the only edit allowed in this otherwise frozen package.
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
