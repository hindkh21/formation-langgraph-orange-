"""Step 4 — the post-deployment smoke test (`nova_client/smoke.py`)."""

from __future__ import annotations

from nova_client.client import assistant_id_for
from nova_client.smoke import SMOKE_CASES, SmokeCase, run_case, run_smoke


def test_a_passing_case(ready_client):
    case = SmokeCase("t", "novatech", "Warranty on NG-1001?", expected_tool="check_warranty_status")
    result = run_case(ready_client, case)
    assert result.passed, result.error
    assert result.tools_called == ["check_warranty_status"]
    assert result.answer.startswith("[novatech]")
    assert result.latency_s > 0


def test_each_case_runs_on_its_own_thread(ready_client):
    run_case(ready_client, SMOKE_CASES[0])
    run_case(ready_client, SMOKE_CASES[1])
    thread_ids = [c["thread_id"] for c in ready_client.runs.wait_calls]
    assert len(set(thread_ids)) == 2 and None not in thread_ids


def test_missing_expected_tool_fails(ready_client):
    case = SmokeCase("t", "novatech", "Hello, no order id here", expected_tool="check_warranty_status")
    result = run_case(ready_client, case)
    assert not result.passed
    assert "check_warranty_status" in result.error


def test_forbidden_tool_fails(ready_client):
    case = SmokeCase("t", "novatech", "Warranty on NG-1001?", forbidden_tool="check_warranty_status")
    result = run_case(ready_client, case)
    assert not result.passed
    assert "check_warranty_status" in result.error


def test_a_failing_run_is_reported_not_raised(ready_client):
    ready_client.fail_with = "Bedrock AccessDeniedException"
    result = run_case(ready_client, SMOKE_CASES[0])
    assert not result.passed
    assert "AccessDenied" in result.error


def test_brand_isolation_case_catches_a_config_bug(ready_client):
    """If the brand config is lost, every run is NovaTech — the isolation case must go red."""
    for brand in ("novastyle",):  # simulate the bug: the NovaStyle assistant has no brand config
        ready_client.assistants_store[assistant_id_for(brand)]["config"] = {}
    isolation = next(c for c in SMOKE_CASES if c.forbidden_tool)
    assert not run_case(ready_client, isolation).passed


def test_full_smoke_suite_passes_on_a_healthy_deployment(fake_client):
    results = run_smoke(fake_client)
    assert len(results) == len(SMOKE_CASES)
    assert all(r.passed for r in results), [r.error for r in results if not r.passed]
