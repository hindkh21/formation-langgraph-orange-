"""The Component Registry.

Today, NovaGroup has one hardcoded Python script per brand (NovaTech,
NovaStyle, NovaHome), each with its own copy-pasted system prompt and tool
list. Adding a 4th brand means copy-pasting a whole script again.

Your job in this file: replace that duplication with a small *registry* that
maps a `brand_id` to its `BrandConfig`, so the rest of the codebase (see
`agent.py`) can build an agent for *any* registered brand from a single code
path - "load the config, build the agent", nothing brand-specific hardcoded
outside of `brands.py`.

This is a deliberately small, in-memory registry (a dict is enough). The
point of the exercise is the *pattern* (decoupling "which brand" from "how to
build an agent"), not the storage backend.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


@dataclass
class BrandConfig:
    """Everything the agent core needs to know about one brand.

    Attributes:
        brand_id: Stable machine-readable identifier (e.g. "novatech").
        display_name: Human-readable brand name (e.g. "NovaTech").
        system_prompt: The brand's persona, tone and policies.
        tools: The list of LangChain tools available to this brand's agent.
    """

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

        Raises:
            ValueError: if `config.brand_id` is already registered.
        """
        # Design choice: RAISE on duplicate instead of silently overwriting.
        # A silent overwrite would hide a configuration bug (two brands with
        # the same id, or register() called twice) and the wrong prompt/tools
        # would be served without anyone noticing. Fail fast instead.
        if config.brand_id in self._brands:
            raise ValueError(
                f"Brand '{config.brand_id}' is already registered. "
                f"Registered brands: {self.list_brands()}"
            )
        self._brands[config.brand_id] = config

    def get(self, brand_id: str) -> BrandConfig:
        """Return the `BrandConfig` for `brand_id`.

        Raises:
            KeyError: if `brand_id` is not registered.
        """
        if brand_id not in self._brands:
            raise KeyError(
                f"Unknown brand_id '{brand_id}'. "
                f"Registered brands: {self.list_brands()}"
            )
        return self._brands[brand_id]

    def list_brands(self) -> list[str]:
        """Return the list of registered `brand_id`s (sorted)."""
        return sorted(self._brands)