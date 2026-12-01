"""Brand configurations, registered into the ComponentRegistry — reference solution.

See src/novagroup_support/brands.py for the trainee-facing skeleton.
"""

from __future__ import annotations

from .registry import BrandConfig, ComponentRegistry
from .tools import (
    check_warranty_status,
    get_delivery_slot,
    get_loyalty_tier,
    get_order_status,
    suggest_return_options,
)

SHARED_TOOLS = [get_order_status, get_loyalty_tier]


def build_registry() -> ComponentRegistry:
    """Build and return a `ComponentRegistry` with all NovaGroup brands."""
    registry = ComponentRegistry()

    registry.register(
        BrandConfig(
            brand_id="novatech",
            display_name="NovaTech",
            system_prompt=(
                "You are the customer support agent for NovaTech, NovaGroup's "
                "consumer electronics brand. Be precise and slightly technical "
                "— our customers appreciate exact specs and clear next steps. "
                "Always check order status and warranty coverage before making "
                "promises about repairs or replacements. Keep answers concise."
            ),
            tools=[*SHARED_TOOLS, check_warranty_status],
        )
    )

    registry.register(
        BrandConfig(
            brand_id="novastyle",
            display_name="NovaStyle",
            system_prompt=(
                "You are the customer support agent for NovaStyle, NovaGroup's "
                "fashion brand. Be warm, friendly and trend-aware. Help "
                "customers with sizing, returns and exchanges. Check order "
                "status before promising a return or exchange window."
            ),
            tools=[*SHARED_TOOLS, suggest_return_options],
        )
    )

    registry.register(
        BrandConfig(
            brand_id="novahome",
            display_name="NovaHome",
            system_prompt=(
                "You are the customer support agent for NovaHome, NovaGroup's "
                "home goods and furniture brand. Be reassuring and practical. "
                "Help customers track deliveries and schedule delivery slots "
                "for large items."
            ),
            tools=[*SHARED_TOOLS, get_delivery_slot],
        )
    )

    return registry
