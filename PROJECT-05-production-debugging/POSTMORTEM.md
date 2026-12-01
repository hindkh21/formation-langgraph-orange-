# NovaGroup support-triage - incident post-mortem

**Deliverable.** One row per incident. Fill in the trace evidence you used
to find the bug, the root cause, and the fix. "Trace evidence" means: which
span in the trace, and what about it was wrong - the thing you'd point at
in the LangSmith UI (or in `summarize_trace(...)` output). No `print()`.

Incident 1 is done for you, as the template. Work the others in order -
the numbering *is* the suggested order, easiest first.

---

## INC-01 - misrouting (FIXED)

| | |
|---|---|
| **Symptom** | Customer asked for a refund on order NG-1001; got routed to the *orders* desk and told the order was "on its way". No refund path was ever offered. |
| **Trace evidence** | Root run -> `router` node -> **`orders` node** (not `billing`). The `router` span's output was `{"intent": "orders", ...}`. Every misrouted run in the cohort had a message that mentioned both a refund word *and* "order"/"arrived". |
| **Root cause** | `router.py`: the intent rules were evaluated in the wrong order - the `orders` regex (`arrived`, `order status`, ...) sat above the `billing` regex, so "refund on my order that arrived broken" matched `orders` first. |
| **Fix** | `router.py`: moved the `billing` rule to the top of `_RULES`. First match wins, billing intent now takes precedence over orders. One-line reorder. |
| **Verified by** | `pytest tests/test_incident_1_routing.py` - `classify_intent` + an end-to-end assertion that the refund message reaches the `billing` node and never the `orders` node. |

---

## INC-02 - no trace identity (FIXED)

| | |
|---|---|
| **Symptom** | A billing incident that nobody could find in LangSmith. Every run is named `agent`, no tags, no metadata - you can't filter to a brand / intent / tier, can't build a per-node dashboard. |
| **Trace evidence** | Root run span: `RUN agent`, `tags=[]`, `metadata={'ls_integration': 'langgraph'}` (only the key LangGraph adds itself). Identical for INC-01 to INC-05: nothing distinguishes a NovaHome gold billing run from a NovaTech standard orders run. Child `node` spans inherit the same empty identity. |
| **Root cause** | `config.py`: `traced_config()` returned only `{"run_name": "agent"}` - no `tags`, no `metadata` - so every run reached LangSmith anonymous. |
| **Fix** | `config.py`: `traced_config()` now returns `run_name=f"triage:{intent}"`, tags `env:prod`, `brand:<brand>`, `intent:<intent>`, `tier:<tier>`, and metadata `{incident_id, brand, customer_tier}`. LangGraph propagates them to every child span. Verified in the trace: `RUN triage:billing`, `tags=['env:prod', 'brand:novahome', 'intent:billing', 'tier:gold']`, `metadata={'incident_id': 'INC-02', ...}`. |
| **Verified by** | `pytest tests/test_incident_2_trace_hygiene.py` |

---

## INC-03 - silently swallowed error (FIXED)

| | |
|---|---|
| **Symptom** | Customers with an unknown order id are told the order "is on its way"; support then can't find it. |
| **Trace evidence** | `orders` node -> `lookup_order` tool span, `in={'order_id': 'NG-9999'}`, output **`None`**. No error anywhere: the tool span is not in `TOOL ERRORS`, the node span has no error, the run looks healthy. The very next thing in the trace is the final answer "Your order NG-9999 is on its way and should arrive soon." - a status that appears in no span output. |
| **Root cause** | The failure is hidden in **two** places. (1) `tools.py`: `lookup_order` wrapped the lookup in a bare `except Exception: return None`, turning "order not found" (and any other error) into a silent `None`. (2) `agents.py`: `orders_node` then did `record['item']` on `None`, which raised a `TypeError` that its own bare `except Exception` caught and replaced with a hardcoded, reassuring "on its way" reply. |
| **Fix** | `tools.py`: `lookup_order` checks the id explicitly and returns `{"found": False, "order_id": ..., "error": "Order X not found."}` instead of `None`; found orders carry `found: True`. `agents.py`: `orders_node` checks `found` and replies "I couldn't find any order with id X..."; a genuine lookup failure now says the status couldn't be retrieved - never "on its way". Trace now shows the tool returning `{'found': False, ...}`. |
| **Verified by** | `pytest tests/test_incident_3_silent_error.py` |

---

## INC-04 - dropped context (FIXED)

| | |
|---|---|
| **Symptom** | Tech replies are generic and never mention what the customer actually reported. |
| **Trace evidence** | `tech` node -> chat-model span `ChatBedrock (1 msg in)`: its single input message was `[human] Diagnostic result: checkout-service: all checks passed. Write a short reply to the customer.` The customer's own message ("The mobile app crashes every time I open my order history screen") is **absent** from the model's input, even though it is in the graph state. |
| **Root cause** | `agents.py`: `tech_node` built a brand-new `HumanMessage` containing only the diagnostic result and called `chat.ainvoke([summary])`, discarding `state["messages"]`. The model could not address a complaint it never saw. |
| **Fix** | `agents.py`: `tech_node` reads the customer's last message (`_last_human_text(state)`) and sends the model both the customer message and the diagnostic result, with an instruction to address what the customer described. Trace now shows `[human] Customer message: The mobile app crashes...` in the model input, and the reply addresses the order-history crash. |
| **Verified by** | `pytest tests/test_incident_4_context_drop.py` |

---

## INC-05 - retry storm (FIXED)

| | |
|---|---|
| **Symptom** | *(from the incident: some tech conversations hang ~30s then return a 500 / nothing.)* |
| **Trace evidence** | On a run where the diagnostic fails: the `tech` node span repeats again and again, each with a `run_diagnostic` tool span ending in `!! ConnectionError: diagnostic service unreachable for 'checkout-service'`, until the root run ends with `GraphRecursionError` at `recursion_limit=25` and no answer (`result=None`). `TOOL ERRORS` lists one `ConnectionError` per attempt. `MAX_TECH_ATTEMPTS = 2` is never reflected in the trace. |
| **Root cause** | `agents.py` (not `graph.py`, whose `tech -> tech` retry edge correctly obeys `scratch["retry"]`): on every diagnostic failure, `tech_node` incremented `tech_attempts` and set `scratch["retry"] = True` unconditionally. `MAX_TECH_ATTEMPTS` was defined but never checked, so the node asked for a retry forever and the graph looped until the recursion limit. |
| **Fix** | `agents.py`: `tech_node` enforces the retry budget - if `tech_attempts >= MAX_TECH_ATTEMPTS` (checked before the call and after each failure) it sets `retry=False` and returns a graceful fallback: "our infrastructure diagnostic service is temporarily unavailable... I've opened a priority ticket with our infrastructure team". `tech_attempts` is reset on success. Trace now shows exactly 2 `tech` spans, 2 `ConnectionError`s, then the fallback reply - no `GraphRecursionError`. |
| **Verified by** | `pytest tests/test_incident_5_retry_storm.py` |

---

## Wrap-up (answer in 1-2 sentences each)

- **Which of these five would you *not* have found without a trace? Why?**
  INC-03 and INC-04: both runs end "successfully" with a fluent, plausible answer and no error anywhere, so only the trace shows the evidence - the `lookup_order` span returning `None` (INC-03) and the model's input missing the customer message (INC-04).

- **INC-02 isn't a broken answer - the customer got a correct reply. Why is it still a production incident?**
  Because observability is part of the product: without run identity you can't find a complaining customer's run, filter by brand or tier, or measure cost and error rate per intent, so every *other* incident becomes undiagnosable and invisible in dashboards.

- **Pick one incident and name a LangSmith alert / dashboard that would have caught it before a customer did.**
  INC-05: an alert on runs with `error = GraphRecursionError` (or on p95 latency above ~10s) for runs tagged `intent:tech` would have fired on the first retry storm, long before a gold customer reported being unable to pay.

---

## Follow-up (not one of the five incidents)

On a lucky INC-05 run the diagnostic returns "all checks passed" while the customer reports HTTP 500 errors; the model then blames the customer's browser. A green diagnostic should not overrule an explicit server-side symptom (5xx): in that case the tech node should still open an infrastructure ticket.