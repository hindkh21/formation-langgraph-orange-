"""Graph factory - the entrypoint `langgraph.json` points the server at.

The LangGraph server does not import a ready-made graph here: it calls
`make_graph(config)` **for every run** (and for thread / assistant reads),
passing the run's merged config - the assistant's own `configurable`
values, overridden by anything the caller sends. That is what lets one
deployed graph serve three brands.

`novagroup_support.agent.build_agent(brand_id)` takes a plain string, so
this file is the whole adaptation layer - nothing in `novagroup_support/`
changes.

The server inspects the factory's type hints to decide what to inject: a
single parameter that is not a `ServerRuntime` receives the config.
"""

from __future__ import annotations

from langchain_core.runnables import RunnableConfig

from novagroup_support.agent import build_agent
from novagroup_support.brands import build_registry

DEFAULT_BRAND_ID = "novatech"


def resolve_brand_id(config: RunnableConfig | None) -> str:
    """Return the brand to serve for this run, from `config["configurable"]["brand_id"]`.

    - missing config / `configurable` / `brand_id` (or an empty value) -> `DEFAULT_BRAND_ID`
    - normalised: surrounding whitespace stripped, lower-cased (`" NovaStyle "` -> `"novastyle"`)
    - unknown brand -> `ValueError` naming the bad value AND the known brands
    """
    # 1. Read defensively: any level may be missing or None (the server also
    #    calls the factory for thread / assistant reads, with whatever config it has).
    configurable = (config or {}).get("configurable") or {}
    raw = configurable.get("brand_id")

    # 2. Nothing requested -> default brand.
    if raw is None:
        return DEFAULT_BRAND_ID
    brand_id = str(raw).strip().lower()
    if not brand_id:
        return DEFAULT_BRAND_ID

    # 3. Validate against the registry. An unknown brand is an ERROR, not a
    #    silent fallback: a NovaStyle customer with a typo'd brand_id must not
    #    be answered by the NovaTech agent (wrong persona, wrong policies, wrong tools).
    known = build_registry().list_brands()
    if brand_id not in known:
        raise ValueError(
            f"Unknown brand_id {raw!r}. Known brands: {', '.join(sorted(known))}"
        )
    return brand_id


async def make_graph(config: RunnableConfig):
    """Build the agent for the brand requested by this run's config."""
    return build_agent(resolve_brand_id(config))