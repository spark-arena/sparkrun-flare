"""Flare aggregate metrics preserve units, optional fields and TP attribution."""

from dataclasses import replace
import pytest

from sparkrun.api import RuntimeMetricsContext
from sparkrun.core.runtime_metrics import RuntimeMetricsHistory, RuntimeMetricsSample
from sparkrun_flare.metrics import decode_metrics
from sparkrun_flare.runtime import FlareRuntime

BASE = {"prefill_tokens": 100, "generated_tokens": 10, "active": 1, "pending": 2}


def test_minimal_and_optional_fields():
    result = {m.name: m for m in decode_metrics({**BASE, "first_response": {"median_seconds": None}})}
    assert set(result) == {"prefill_tokens_total", "generated_tokens_total", "active_requests", "pending_requests"}
    assert all(m.scope == "workload" and m.rank is None for m in result.values())
    result = {
        m.name: m.value
        for m in decode_metrics(
            {**BASE, "generated_tokens": 2**63 + 10, "first_response": {"median_seconds": 0.2, "samples": 4, "truncated": False}}
        )
    }
    assert result["generated_tokens_total"] == 2**63 + 10
    assert result["first_response_median_seconds"] == 0.2
    assert result["first_response_truncated"] == 0


@pytest.mark.parametrize(
    "bad",
    [None, {}, {**BASE, "active": True}, {**BASE, "generated_tokens": -1}, {**BASE, "first_response": {"median_seconds": float("nan")}}],
)
def test_invalid_documents_are_rejected(bad):
    with pytest.raises(ValueError):
        decode_metrics(bad)


def test_tp4_declares_one_endpoint_and_ratios_are_not_percentages():
    runtime = FlareRuntime()
    context = RuntimeMetricsContext("work", "flare", ("a", "b", "c", "d"), 8738, "node0", "flare-docker")
    spec = runtime.runtime_metrics_spec(context)
    assert spec.path == "/metrics?format=json"
    history = RuntimeMetricsHistory(spec.ratios)
    first = RuntimeMetricsSample(
        "work",
        "flare",
        "head",
        "generation",
        1,
        decode_metrics({**BASE, "accepted_drafts": 0, "draft_rounds": 0, "verification_drafts": 0, "verification_rounds": 0}),
    )
    history.observe(first, 0, max_gap=6)
    second = replace(
        first,
        metrics=decode_metrics({**BASE, "accepted_drafts": 12, "draft_rounds": 4, "verification_drafts": 20, "verification_rounds": 8}),
    )
    rates = {m.name: m for m in history.observe(second, 2, max_gap=6).rates}
    assert rates["flare.accepted_drafts_per_round"].value == 3
    assert rates["flare.planned_draft_depth"].value == 2.5
    assert rates["flare.accepted_drafts_per_round"].unit == "drafts/round"
    assert all(m.scope == "workload" and m.rank is None for m in rates.values())
