"""Tests for the two custom middlewares (see src/novawealth_advisor/middleware.py).

Run with: `pytest tests/test_middleware.py -v`

No DB, no API key needed — these cover the deterministic building blocks
(`compose_system_message`, `_should_compress`) and basic wiring. The actual
`wrap_model_call` / `before_model` TODOs need a real model to exercise
meaningfully end to end — verify those with
`python -m novawealth_advisor.main --demo-reconnect` (see brief.ipynb,
Success Criteria) and with `tests/test_persistence.py`, which runs the full
stack against a live Postgres + API key when available.
"""

from langchain.agents.middleware import AgentMiddleware

from novawealth_advisor.middleware import (
    ContextCompressionMiddleware,
    DynamicSkillMiddleware,
    _should_compress,
    compose_system_message,
)
from novawealth_advisor.skills import SkillConfig, build_skill_registry


class TestComposeSystemMessage:
    def test_includes_prompt_fragment(self):
        skill = SkillConfig(step_id="demo", prompt_fragment="Focus on X.")
        msg = compose_system_message(skill, risk_profile=None)
        assert "Focus on X." in msg.content

    def test_includes_known_profile_when_present(self):
        skill = SkillConfig(step_id="demo", prompt_fragment="Focus on X.")
        msg = compose_system_message(skill, risk_profile={"risk_tolerance": "moderate"})
        assert "moderate" in msg.content

    def test_flags_missing_profile(self):
        skill = SkillConfig(step_id="demo", prompt_fragment="Focus on X.")
        msg = compose_system_message(skill, risk_profile=None)
        assert "no risk profile" in msg.content.lower()


class TestShouldCompress:
    def test_short_history_does_not_trigger(self):
        messages = [{"role": "user", "content": "Hi"}]
        assert _should_compress(messages, threshold_tokens=3000) is False

    def test_long_history_triggers(self):
        long_text = "market volatility discussion " * 2000
        messages = [{"role": "user", "content": long_text}]
        assert _should_compress(messages, threshold_tokens=3000) is True


class TestMiddlewareWiring:
    """Structural checks — these should pass even before wrap_model_call /
    before_model are implemented, since __init__ isn't part of the TODO."""

    def test_dynamic_skill_middleware_is_agent_middleware(self):
        middleware = DynamicSkillMiddleware(build_skill_registry())
        assert isinstance(middleware, AgentMiddleware)
        assert middleware.state_schema is not None

    def test_context_compression_middleware_is_agent_middleware(self):
        middleware = ContextCompressionMiddleware(extraction_model="bedrock:eu.anthropic.claude-haiku-4-5-20251001-v1:0")
        assert isinstance(middleware, AgentMiddleware)
        assert middleware.state_schema is not None
