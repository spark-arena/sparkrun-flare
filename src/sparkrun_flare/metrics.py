"""Pure decoding of Flare's rank-zero aggregate metrics document."""

from sparkrun.plugins import RuntimeMetric

# source, public name, unit, kind; missing optional fields remain absent.
_FIELDS = (
    ("prefill_tokens", "prefill_tokens_total", "tokens", "counter"),
    ("generated_tokens", "generated_tokens_total", "tokens", "counter"),
    ("active", "active_requests", "requests", "gauge"),
    ("pending", "pending_requests", "requests", "gauge"),
    ("completed", "requests_completed_total", "requests", "counter"),
    ("failed", "requests_failed_total", "requests", "counter"),
    ("cached_pages", "kv_cached_pages", "pages", "gauge"),
    ("free_pages", "kv_free_pages", "pages", "gauge"),
    ("total_pages", "kv_total_pages", "pages", "gauge"),
    ("page_tokens", "kv_page_tokens", "tokens/page", "gauge"),
    ("reused_tokens", "prefix_reused_tokens_total", "tokens", "counter"),
    ("accepted_drafts", "accepted_drafts_total", "drafts", "counter"),
    ("draft_rounds", "draft_rounds_total", "rounds", "counter"),
    ("verification_drafts", "verification_drafts_total", "drafts", "counter"),
    ("verification_rounds", "verification_rounds_total", "rounds", "counter"),
    ("verify_steps", "verification_steps_total", "steps", "counter"),
    ("host_hits", "host_cache_hits_total", "requests", "counter"),
    ("host_reused_tokens", "host_cache_reused_tokens_total", "tokens", "counter"),
    ("host_bytes_in", "host_cache_bytes_in_total", "bytes", "counter"),
    ("host_bytes_out", "host_cache_bytes_out_total", "bytes", "counter"),
    ("host_memory_records", "host_cache_memory_records", "records", "gauge"),
    ("host_disk_records", "host_cache_disk_records", "records", "gauge"),
)


def decode_metrics(payload):
    if not isinstance(payload, dict) or not {"prefill_tokens", "generated_tokens", "active", "pending"} <= payload.keys():
        raise ValueError("Expected Flare serving metrics")
    metrics = []
    for source, name, unit, kind in _FIELDS:
        if source in payload:
            value = payload[source]
            if type(value) is not int or value < 0:
                raise ValueError("Expected nonnegative integer for " + source)
            metrics.append(RuntimeMetric(name, value, unit, kind))
    first = payload.get("first_response")
    if first is not None:
        if not isinstance(first, dict):
            raise ValueError("Invalid first-response metrics")
        value = first.get("median_seconds")
        if value is not None:
            if type(value) not in (int, float) or value < 0:
                raise ValueError("Invalid first-response latency")
            metrics.append(RuntimeMetric("first_response_median_seconds", value, "seconds"))
        for field, unit in (("samples", "samples"), ("window_seconds", "seconds"), ("capacity", "samples")):
            if field in first:
                if type(first[field]) is not int or first[field] < 0:
                    raise ValueError("Invalid first-response " + field)
                metrics.append(RuntimeMetric("first_response_" + field, first[field], unit))
        if "truncated" in first:
            if type(first["truncated"]) is not bool:
                raise ValueError("Invalid first-response truncation")
            metrics.append(RuntimeMetric("first_response_truncated", int(first["truncated"]), "boolean"))
    return tuple(metrics)
