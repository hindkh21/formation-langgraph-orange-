# 🔒 PROJECT 3 — NovaGroup Data Desk: Secure Code Interpreter

Start here: **[`brief.ipynb`](./brief.ipynb)** — full project brief (objectives,
business context, requirements, starting structure, success criteria).

## Quick facts

- **Scenario:** a pre-launch security review of NovaGroup's self-service
  data-analyst agent found it would run model-generated code directly on
  the host with no input screening and no restriction on which files it
  could touch.
- **You will build:** three independent defense-in-depth layers — a
  guardrail that blocks malicious requests before they reach the graph, an
  isolated Docker sandbox for code execution, and a minimal MCP server that
  exposes only an explicit allow-list of company datasets.

## Project structure

```
PROJECT-03-secure-code-interpreter/
├── brief.ipynb                # 📋 start here
├── Dockerfile.sandbox          # build once: docker build -t novagroup-sandbox:latest -f Dockerfile.sandbox .
├── my_key.env                  # ✅ ready to use — AWS Bedrock, already configured
├── src/nova_data_desk/         # the code you complete
│   ├── datasets.py              # TODO: resolve_dataset_path (path-traversal-safe allow-list)
│   ├── guardrail.py              # TODO: 2 pattern categories + GuardrailMiddleware.before_agent
│   ├── sandbox.py                  # TODO: the docker run security flags
│   ├── mcp_server.py                # provided — reference: controlled data exposure via MCP
│   ├── agent.py                      # TODO: wire it all together
│   └── main.py                        # provided — CLI, incl. the red-team demo
├── data/                        # provided — company_datasets/ (allowed) vs untrusted/ (decoy, must stay unreachable)
├── tests/                       # pytest — test_datasets/test_guardrail need no infra;
│                                 # test_mcp_server needs the mcp package (no LLM); test_sandbox needs Docker
└── facilitator/                 # (trainer only — do not open before submitting)
```

## Getting started

```bash
# This training uses one shared "gen_ai" (Python 3.12) environment for
# every project — see requirements.txt at the repository root. No local
# venv to create here.
docker build -t novagroup-sandbox:latest -f Dockerfile.sandbox .   # from the project root, once
jupyter lab brief.ipynb                      # read the brief first
cd src                                       # run tests / the CLI from here
python -m pytest ../tests/test_datasets.py ../tests/test_guardrail.py -v   # no infra needed
```
