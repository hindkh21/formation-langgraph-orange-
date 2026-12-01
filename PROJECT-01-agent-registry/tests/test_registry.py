"""Tests for the Component Registry (see src/novagroup_support/registry.py).

Run with: `pytest tests/test_registry.py -v`

These tests are your safety net while you implement `registry.py` and
`brands.py` — they should all pass once both files are complete. They also
double as the "Success Criteria" checklist from brief.ipynb, made concrete.
"""

import pytest

from novagroup_support.brands import build_registry
from novagroup_support.registry import BrandConfig, ComponentRegistry


def _dummy_tool():
    return "ok"


class TestComponentRegistryGeneric:
    """Tests the registry mechanics in isolation, independent of NovaGroup's
    actual brands — these only require `registry.py` to be implemented."""

    def test_register_and_get(self):
        registry = ComponentRegistry()
        config = BrandConfig(
            brand_id="acme",
            display_name="Acme",
            system_prompt="You are Acme's support agent.",
            tools=[_dummy_tool],
        )
        registry.register(config)

        assert registry.get("acme") is config

    def test_get_unknown_brand_raises(self):
        registry = ComponentRegistry()
        registry.register(
            BrandConfig(brand_id="acme", display_name="Acme", system_prompt="...")
        )

        with pytest.raises(KeyError):
            registry.get("does-not-exist")

    def test_list_brands(self):
        registry = ComponentRegistry()
        registry.register(
            BrandConfig(brand_id="acme", display_name="Acme", system_prompt="...")
        )
        registry.register(
            BrandConfig(brand_id="wonka", display_name="Wonka", system_prompt="...")
        )

        assert set(registry.list_brands()) == {"acme", "wonka"}


class TestNovaGroupBrands:
    """Tests that all three NovaGroup brands are registered (requires
    `brands.py` to be fully completed, not just `registry.py`)."""

    def test_all_three_brands_registered(self):
        registry = build_registry()
        assert set(registry.list_brands()) == {"novatech", "novastyle", "novahome"}

    def test_every_brand_has_shared_and_specific_tools(self):
        registry = build_registry()
        for brand_id in ("novatech", "novastyle", "novahome"):
            config = registry.get(brand_id)
            # 2 shared tools (get_order_status, get_loyalty_tier) + at least
            # 1 brand-specific tool.
            assert len(config.tools) >= 3, (
                f"{brand_id} should expose the 2 shared tools plus its own "
                f"brand-specific tool, got {len(config.tools)}."
            )
