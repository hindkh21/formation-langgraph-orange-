"""Nova Assistant — Performance & TokenOps optimization layer.

This package is the starting skeleton for PROJECT 4 (see ../brief.ipynb).
The Nova Assistant already works; this project is four *independent*
optimization levers bolted onto it, each one a separate file so you can
build, test and benchmark them one at a time:

1. `cache.py`     — response cache at the model-call boundary. Repeated
                    prompts cost nothing.
2. `router.py`    — dynamic model routing. Cheap questions go to a small
                    model, hard ones to a large model.
3. `budget.py`    — per-thread cost accounting + a hard budget ceiling.
4. `parallel.py`  — fan a multi-part question out to concurrent sub-calls
                    instead of answering it one clause at a time.

`pricing.py` and `main.py` are provided. `agent.py` is where you wire the
first three middlewares together in the right order.

None of these four changes the *answers* the assistant gives — that's the
constraint from the brief. They only change what it costs and how long it
takes.
"""

__all__ = ["pricing", "cache", "router", "budget", "parallel", "agent"]
