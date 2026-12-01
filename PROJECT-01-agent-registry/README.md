# 🏗️ PROJECT 1 — NovaGroup Agent Registry

Start here: **[`brief.ipynb`](./brief.ipynb)** — full project brief (objectives,
business context, requirements, starting structure, success criteria).

## Quick facts

- **Scenario:** NovaGroup runs three e-commerce brands (NovaTech, NovaStyle,
  NovaHome), each with its own hardcoded, duplicated support bot.
- **You will build:** a single agent core driven by a Component Registry
  (`src/novagroup_support/registry.py`) instead of one copy-pasted script per
  brand.

## Project structure

```
PROJECT-01-agent-registry/
├── brief.ipynb              # 📋 start here
├── my_key.env                # ✅ ready to use — AWS Bedrock, already configured
├── src/novagroup_support/   # the code you complete
│   ├── registry.py          # TODO: ComponentRegistry
│   ├── brands.py            # TODO: register NovaStyle + NovaHome
│   ├── tools.py             # TODO: 2 brand-specific tools
│   ├── agent.py             # TODO: wire it all together
│   └── main.py               # provided — manual test CLI
├── data/                    # provided mock fixtures
├── tests/                   # pytest — your safety net, run it often
└── facilitator/             # (trainer only — do not open before submitting)
    ├── SOLUTION_NOTES.md    # architecture rationale + grading grid
    └── solution/            # complete, tested reference implementation
```

## Getting started

```bash
# This training uses one shared "gen_ai" (Python 3.12) environment for
# every project — see requirements.txt at the repository root. No local
# venv to create here.
jupyter lab brief.ipynb           # read the brief first
cd src                           # run tests / the CLI from here
python -m pytest ../tests/ -v      # run early, run often
```
