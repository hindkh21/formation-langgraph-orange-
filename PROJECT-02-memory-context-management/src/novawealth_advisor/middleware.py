"""The two middlewares that make the advisor memory- and context-aware.

`DynamicSkillMiddleware` - "Skills Discovery" (brief.ipynb, concept 3)
    A `wrap_model_call` hook: on every model call, look at `current_step`
    in state, and swap in only the tools + prompt fragment relevant to that
    step (via the `SkillRegistry`, see `skills.py`). Keeps the system prompt
    small and the toolset focused, instead of exposing everything, always.

`ContextCompressionMiddleware` - "Message Management" (brief.ipynb, concept 2)
    A `before_model` hook: once the conversation's token count crosses a
    threshold, call a (cheaper/secondary) LLM to extract the durable,
    risk-relevant facts from the messages about to be dropped, merge them
    into `state["risk_profile"]`, and persist that merged profile to the
    long-term `Store` - so nothing important is lost even though the raw
    messages will be.
    Note: this middleware does NOT prune/summarize the raw message list
    itself - that's `SummarizationMiddleware` (official, from
    `langchain.agents.middleware.summarization`), wired alongside this one
    in `agent.py`. Two middlewares, two separate concerns: shrink the
    messages (their job) vs don't lose the facts that mattered (this one).
"""

from __future__ import annotations

from typing import Any, Callable

from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    SystemMessage,
    get_buffer_string,
)
from langchain_core.messages.utils import count_tokens_approximately
from pydantic import BaseModel, Field

from .skills import SkillConfig, SkillRegistry
from .state import AdvisorState

BASE_SYSTEM_PROMPT = (
    "You are the NovaWealth virtual advisor. Be clear, measured, and never "
    "give guarantees about market performance. Stay within the current "
    "conversation step's scope below."
)

DEFAULT_STEP = "onboarding"


def compose_system_message(skill: SkillConfig, risk_profile: dict[str, Any] | None) -> SystemMessage:
    """Build the system message for the active skill (provided).

    Appends what we already know about the client (if anything) so the
    model doesn't have to re-derive it from the raw message history -
    this is precisely why `risk_profile` lives in `state` rather than only
    in the long-term store: it needs to be cheaply readable on every turn.
    """
    parts = [BASE_SYSTEM_PROMPT, skill.prompt_fragment]
    if risk_profile:
        parts.append(f"Known client profile: {risk_profile}.")
    else:
        parts.append("No risk profile on file yet for this client.")
    return SystemMessage(content="\n\n".join(parts))


class DynamicSkillMiddleware(AgentMiddleware):
    """Swaps tools/prompt based on `state['current_step']`."""

    state_schema = AdvisorState

    def __init__(self, registry: SkillRegistry) -> None:
        super().__init__()
        self.registry = registry

    def before_agent(self, state, runtime) -> dict[str, Any] | None:
        """Hydrate `state["risk_profile"]` from the long-term store, once per thread.

        `state` is per-thread (checkpointed); the Store is not. A profile saved
        in a previous conversation must be read back explicitly, otherwise the
        model would act as if it knew nothing about the client.
        """
        # 1. Already hydrated earlier in this thread: no store round-trip.
        if state.get("risk_profile"):
            return None

        # Defensive guards: no store or no client context -> nothing to load.
        if runtime.store is None or runtime.context is None:
            return None

        # 2. Read the profile from the long-term store (same namespace/key
        #    as `save_risk_profile` in tools.py).
        item = runtime.store.get((runtime.context.client_id, "profile"), "risk_profile")
        if item is None:
            return None  # new client: compose_system_message handles it
        return {"risk_profile": item.value}

    def wrap_model_call(self, request, handler):
        """Offer the model only the tools + prompt of the current step."""
        # 1. Current conversation step (default: onboarding).
        step_id = request.state.get("current_step") or DEFAULT_STEP

        # 2. Matching skill configuration.
        skill = self.registry.get(step_id)

        # 3. System message = base prompt + step fragment + known profile.
        new_system_message = compose_system_message(
            skill, request.state.get("risk_profile")
        )

        # 4. Call the model with this step's tools and prompt only.
        return handler(
            request.override(tools=skill.tools, system_message=new_system_message)
        )


class ExtractedFacts(BaseModel):
    """Structured output schema for the secondary extraction LLM (provided)."""

    risk_tolerance: str | None = Field(
        default=None, description="conservative | moderate | aggressive, if mentioned"
    )
    horizon_years: int | None = Field(
        default=None, description="Investment horizon in years, if mentioned"
    )
    notes: list[str] = Field(
        default_factory=list,
        description="Other durable, risk-relevant facts worth remembering "
        "(concerns, life events, stated preferences) - short bullet phrases.",
    )


EXTRACTION_PROMPT = (
    "Extract any durable facts about the client's risk profile from the "
    "conversation below. Only include what the client actually stated or "
    "clearly implied - do not guess. Leave fields empty if not mentioned."
)


def _should_compress(
    messages: list[AnyMessage], threshold_tokens: int, token_counter: Callable = count_tokens_approximately
) -> bool:
    """Pure trigger check (provided) - kept separate from the LLM call below
    so it's cheap to unit-test without any API key or network access."""
    return token_counter(messages) >= threshold_tokens


def _merge_facts(current: dict[str, Any] | None, facts: ExtractedFacts) -> dict[str, Any]:
    """Merge extracted facts into the existing profile.

    New non-null values win; notes are appended (deduplicated), never replaced.
    """
    merged = dict(current or {})
    if facts.risk_tolerance:
        merged["risk_tolerance"] = facts.risk_tolerance
    if facts.horizon_years is not None:
        merged["horizon_years"] = facts.horizon_years
    if facts.notes:
        notes = list(merged.get("notes", []))
        notes.extend(n for n in facts.notes if n not in notes)
        merged["notes"] = notes
    return merged


class ContextCompressionMiddleware(AgentMiddleware):
    """Extracts + persists essential facts once the context grows large."""

    state_schema = AdvisorState

    def __init__(
        self,
        extraction_model: BaseChatModel,
        threshold_tokens: int = 3000,
        keep_last_n: int = 6,
    ) -> None:
        super().__init__()
        self.extraction_model = extraction_model
        self.threshold_tokens = threshold_tokens
        self.keep_last_n = keep_last_n

    def before_model(self, state, runtime) -> dict[str, Any] | None:
        """Save durable risk facts to state + store before old messages are dropped."""
        # 1. Below the threshold: nothing to do this turn.
        messages = state["messages"]
        if not _should_compress(messages, self.threshold_tokens):
            return None

        # 2. Messages to compress = everything except the last N (kept verbatim).
        to_compress = messages[: -self.keep_last_n] if self.keep_last_n else messages
        if not to_compress:
            return None

        # 3. Structured extraction with the secondary LLM. The history is
        #    flattened into one plain-text transcript so the request stays
        #    valid even if the slice cuts a tool_call / tool_result pair.
        transcript = get_buffer_string(to_compress)
        extractor = self.extraction_model.with_structured_output(ExtractedFacts)
        facts: ExtractedFacts = extractor.invoke(
            [
                SystemMessage(content=EXTRACTION_PROMPT),
                HumanMessage(content=transcript),
            ]
        )

        # 4. Merge into the profile already in state (new values win, notes appended).
        current = state.get("risk_profile") or {}
        merged = _merge_facts(current, facts)
        if merged == current:
            return None  # nothing new learned: no write

        # 5. Persist to the long-term store, same shape as save_risk_profile.
        if runtime.store is not None and runtime.context is not None:
            runtime.store.put(
                (runtime.context.client_id, "profile"), "risk_profile", merged
            )

        # 6. Update state only (pruning messages is SummarizationMiddleware's job).
        return {"risk_profile": merged}