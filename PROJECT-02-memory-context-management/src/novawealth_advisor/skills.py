"""The Skill Registry - "which tools and prompt fragment for this step?"

The naive approach is one giant system prompt listing every tool NovaWealth
has (risk questionnaire, market data, portfolio review, tax estimates) on
every single turn, regardless of what the client is actually asking about.
That wastes tokens on every call and increases the odds the model reaches
for the wrong tool.

Instead: a small registry, keyed by `step_id` (which stage of the
conversation we're in - see `state.py`'s `current_step`), mapping to the
prompt fragment and tools relevant to *that* stage only.
`DynamicSkillMiddleware` (see `middleware.py`) reads from this registry on
every model call.

If this shape looks familiar, it's the same Registry pattern as PROJECT 1's
`ComponentRegistry` - there it was keyed by `brand_id`, here it's keyed by
`step_id`. Same idea, applied to a different axis of variation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .tools import (
    estimate_tax_impact,
    get_market_snapshot,
    get_portfolio_summary,
    save_risk_profile,
)


@dataclass
class SkillConfig:
    """Everything the agent needs to know for one conversation step.

    Attributes:
        step_id: Stable machine-readable identifier (e.g. "onboarding").
        prompt_fragment: Appended to the base system prompt while this step
            is active - instructions specific to this stage only.
        tools: The tools exposed to the model while this step is active.
    """

    step_id: str
    prompt_fragment: str
    tools: list[Callable] = field(default_factory=list)


class SkillRegistry:
    """A registry of `SkillConfig` objects, keyed by `step_id`."""

    def __init__(self) -> None:
        self._skills: dict[str, SkillConfig] = {}

    def register(self, config: SkillConfig) -> None:
        """Register a skill configuration (overwrites on a duplicate step_id)."""
        self._skills[config.step_id] = config

    def get(self, step_id: str) -> SkillConfig:
        """Return the `SkillConfig` for `step_id`, or raise a helpful KeyError."""
        try:
            return self._skills[step_id]
        except KeyError:
            raise KeyError(
                f"Unknown step_id '{step_id}'. Known steps: {list(self._skills)}"
            ) from None

    def list_steps(self) -> list[str]:
        """Return the list of registered `step_id`s."""
        return list(self._skills)


def build_skill_registry() -> SkillRegistry:
    """Build and return a `SkillRegistry` with all NovaWealth conversation steps."""
    registry = SkillRegistry()

    # ----------------------------------------------------------------
    # onboarding - reference implementation, fully wired.
    # ----------------------------------------------------------------
    registry.register(
        SkillConfig(
            step_id="onboarding",
            prompt_fragment=(
                "You are currently onboarding a new or returning client. Ask "
                "about their risk tolerance (conservative/moderate/aggressive) "
                "and investment horizon in years if you don't already know "
                "them, then call save_risk_profile to record the answer. "
                "Do not discuss specific market movements or portfolio "
                "recommendations yet - that happens in later steps."
            ),
            tools=[save_risk_profile],
        )
    )

    # ----------------------------------------------------------------
    # market_update - daily market chat.
    # ----------------------------------------------------------------
    registry.register(
        SkillConfig(
            step_id="market_update",
            prompt_fragment=(
                "You are currently giving the client a market update. Call "
                "get_market_snapshot to get today's market data before "
                "commenting - never invent figures. Always relate market moves "
                "to the client's risk_profile (conservative/moderate/aggressive) "
                "and investment horizon: explain whether a move is something "
                "this specific client should worry about, in calm, plain "
                "language. Do not give portfolio rebalancing or tax advice in "
                "this step - that happens during the portfolio review."
            ),
            tools=[get_market_snapshot],
        )
    )

    # ----------------------------------------------------------------
    # portfolio_review - periodic portfolio/tax review.
    # ----------------------------------------------------------------
    registry.register(
        SkillConfig(
            step_id="portfolio_review",
            prompt_fragment=(
                "You are currently reviewing the client's portfolio. Call "
                "get_portfolio_summary to see their current holdings and "
                "allocation, and compare it with their risk_profile. If you "
                "suggest selling or rebalancing, call estimate_tax_impact first "
                "and state the estimated tax cost clearly before any "
                "recommendation. Never invent holdings, prices or tax figures. "
                "Remind the client that final decisions are theirs."
            ),
            tools=[get_portfolio_summary, estimate_tax_impact],
        )
    )

    return registry