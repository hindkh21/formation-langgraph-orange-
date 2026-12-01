"""Assembles a brand's agent from the registry.

`registry.py` / `brands.py` decide WHICH prompt and tools a brand gets.
`build_agent(brand_id)` must stay brand-agnostic: it should work unchanged
for "novatech", "novastyle" and "novahome" once you've registered all three.
"""

from __future__ import annotations

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model

from .brands import build_registry

# Uses AWS Bedrock - already configured in my_key.env.
CHAT_MODEL = "eu.anthropic.claude-haiku-4-5-20251001-v1:0"
CHAT_PROVIDER = "bedrock"


def build_agent(brand_id: str):
    """Build a ready-to-invoke agent for `brand_id`.

    Brand-agnostic: the same code path for every brand. Everything
    brand-specific (system prompt, tools) comes from the registry.

    Raises:
        KeyError: if `brand_id` is not registered (message lists valid brands).
    """
    # 1. Load the brand's configuration from the registry.
    brand_config = build_registry().get(brand_id)

    # 2. Build the model instance explicitly (provider passed separately,
    #    so the Bedrock model id is not mistaken for another provider).
    model = init_chat_model(CHAT_MODEL, model_provider=CHAT_PROVIDER, temperature=0)

    # 3. Assemble the agent: same call for every brand.
    return create_agent(
        model=model,
        tools=brand_config.tools,
        system_prompt=brand_config.system_prompt,
    )