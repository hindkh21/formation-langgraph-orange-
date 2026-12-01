"""Tests for the Skill Registry (see src/novawealth_advisor/skills.py).

Run with: `pytest tests/test_skills.py -v`

No DB, no API key needed — pure logic, your first safety net.
"""

import pytest

from novawealth_advisor.skills import SkillConfig, SkillRegistry, build_skill_registry


def _dummy_tool():
    return "ok"


class TestSkillRegistryGeneric:
    def test_register_and_get(self):
        registry = SkillRegistry()
        config = SkillConfig(step_id="demo", prompt_fragment="...", tools=[_dummy_tool])
        registry.register(config)

        assert registry.get("demo") is config

    def test_get_unknown_step_raises(self):
        registry = SkillRegistry()
        registry.register(SkillConfig(step_id="demo", prompt_fragment="..."))

        with pytest.raises(KeyError):
            registry.get("does-not-exist")

    def test_list_steps(self):
        registry = SkillRegistry()
        registry.register(SkillConfig(step_id="a", prompt_fragment="..."))
        registry.register(SkillConfig(step_id="b", prompt_fragment="..."))

        assert set(registry.list_steps()) == {"a", "b"}


class TestNovaWealthSteps:
    """Requires skills.py's build_skill_registry() fully completed (all 3 steps)."""

    def test_all_three_steps_registered(self):
        registry = build_skill_registry()
        assert set(registry.list_steps()) == {"onboarding", "market_update", "portfolio_review"}

    def test_every_step_has_at_least_one_tool(self):
        registry = build_skill_registry()
        for step_id in ("onboarding", "market_update", "portfolio_review"):
            config = registry.get(step_id)
            assert len(config.tools) >= 1, f"{step_id} should expose at least one tool"

    def test_portfolio_review_has_two_tools(self):
        # get_portfolio_summary + estimate_tax_impact
        registry = build_skill_registry()
        assert len(registry.get("portfolio_review").tools) >= 2
