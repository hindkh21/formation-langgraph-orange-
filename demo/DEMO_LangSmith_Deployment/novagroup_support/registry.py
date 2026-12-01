"""The Component Registry — reference solution.

See src/novagroup_support/registry.py for the trainee-facing skeleton and
the design rationale in the module docstring there.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


@dataclass
class BrandConfig:
    """Everything the agent core needs to know about one brand."""

    brand_id: str
    display_name: str
    system_prompt: str
    tools: list[Callable] = field(default_factory=list)


class ComponentRegistry:
    """A registry of `BrandConfig` objects, keyed by `brand_id`."""

    def __init__(self) -> None:
        self._brands: dict[str, BrandConfig] = {}

    def register(self, config: BrandConfig) -> None:
        """Register a brand configuration.

        Design choice: silently overwrite on a duplicate `brand_id`. An
        equally valid choice is to raise on duplicates — either is fine as
        long as it's a deliberate, documented decision (see grading grid).
        """
        self._brands[config.brand_id] = config

    def get(self, brand_id: str) -> BrandConfig:
        """Return the `BrandConfig` for `brand_id`, or raise a helpful KeyError."""
        try:
            return self._brands[brand_id]
        except KeyError:
            raise KeyError(
                f"Unknown brand_id '{brand_id}'. Known brands: {list(self._brands)}"
            ) from None

    def list_brands(self) -> list[str]:
        """Return the list of registered `brand_id`s."""
        return list(self._brands)
