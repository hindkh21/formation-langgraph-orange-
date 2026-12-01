"""Assembles the NovaWealth advisor from the skill registry + both memories.

This is where every piece from the other modules meets:
- `skills.py` decides WHICH tools/prompt are offered, per conversation step.
- `middleware.py` is HOW that decision gets applied on every model call, and
  how essential facts survive context compression.
- `db.py` is WHERE both kinds of memory (short-term checkpointer, long-term
  store) actually live.
"""

from __future__ import annotations

from langchain.agents import create_agent
from langchain.agents.middleware.summarization import SummarizationMiddleware
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.store.postgres import PostgresStore

from .middleware import ContextCompressionMiddleware, DynamicSkillMiddleware
from .skills import build_skill_registry
from .state import AdvisorState
from .tools import AdvisorContext

# Uses AWS Bedrock - already configured in my_key.env.
CHAT_MODEL = "bedrock:eu.anthropic.claude-haiku-4-5-20251001-v1:0"

# A cheaper/smaller model would be a natural choice for extraction in a
# real deployment (it's a much simpler task than the main conversation) -
# kept identical here for simplicity; feel free to swap it.
EXTRACTION_MODEL = "bedrock:eu.anthropic.claude-haiku-4-5-20251001-v1:0"

# Context budget. Extraction fires BEFORE summarization so that risk-relevant
# facts are saved to the long-term store before old messages get summarized.
COMPRESSION_THRESHOLD_TOKENS = 3000
SUMMARY_TRIGGER_TOKENS = 4000
SUMMARY_KEEP_MESSAGES = 10


def _all_tools(registry) -> list:
    """Union of the tools of every registered step, deduplicated by name.

    The agent must be able to EXECUTE any tool a step might offer, even
    though DynamicSkillMiddleware only OFFERS a subset to the model per turn.
    """
    tools_by_name = {}
    for step_id in registry.list_steps():
        for t in registry.get(step_id).tools:
            tools_by_name[getattr(t, "name", repr(t))] = t
    return list(tools_by_name.values())


def build_agent(checkpointer: PostgresSaver, store: PostgresStore):
    """Build the NovaWealth advisor agent.

    Middleware order (LangChain 1.x composition rules):
    - `before_*` hooks run in list order: ContextCompression extracts facts
      to the store first, THEN Summarization may replace old messages.
    - `wrap_model_call` hooks nest, the first in the list being the
      outermost: DynamicSkillMiddleware is LAST, so it is the innermost
      wrapper and has the final say on system message + tools.
    """
    # 1. Skill registry.
    registry = build_skill_registry()

    # 2. Full union of tools (execution set).
    all_tools = _all_tools(registry)

    # 3. Models.
    extraction_model = init_chat_model(EXTRACTION_MODEL, temperature=0)

    # 4. Middleware stack (order matters - see docstring).
    middleware = [
        ContextCompressionMiddleware(
            extraction_model=extraction_model,
            threshold_tokens=COMPRESSION_THRESHOLD_TOKENS,
        ),
        SummarizationMiddleware(
            model=extraction_model,
            trigger=("tokens", SUMMARY_TRIGGER_TOKENS),
            keep=("messages", SUMMARY_KEEP_MESSAGES),
        ),
        DynamicSkillMiddleware(registry),
    ]

    # 5. Assemble the agent with both memories.
    return create_agent(
        model=CHAT_MODEL,
        tools=all_tools,
        middleware=middleware,
        checkpointer=checkpointer,
        store=store,
        state_schema=AdvisorState,
        context_schema=AdvisorContext,
    )