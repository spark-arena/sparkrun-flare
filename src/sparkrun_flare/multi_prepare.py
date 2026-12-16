"""Explicit preparation groups made from independently usable recipes."""

from dataclasses import replace
import hashlib
import json
import math

from . import artifacts, operations
from .builder import build_settings
from ._compat import resolve_recipe, require_preparation_trust


# These affect capture capacity/resources, rather than checkpoint weight encoding.
_DEPLOYMENT_OPTIONS = {
    "max_concurrency", "prefill_chunk_size", "image_concurrency", "mtp_draft_tokens",
    "speculative_token_capacity", "speculative_graph_budget", "compile_workers", "autotune_effort",
    "lock_gpu_clocks", "timeout", "port", "rendezvous", "packed_prefill", "row_shard_prefill", "row_shard_attention",
}


def descriptor(recipe, overrides):
    item = recipe.plugin_item("flare") or {}
    download = item.get("download", {})
    prepare = item.get("prepare")
    if recipe.runtime != "flare" or str(recipe.model).startswith("/") or prepare is None:
        raise ValueError("combined preparation requires managed Flare checkpoint recipes with flare.prepare")
    if recipe.container:
        raise ValueError("combined preparation selects images from the pinned sources; omit an explicit container")
    if not download.get("repository"):
        raise ValueError("combined preparation requires an explicit flare.download.repository destination in every recipe")
    if not recipe.model_revision:
        raise ValueError("combined preparation requires a pinned source checkpoint revision")
    config = recipe.build_config_chain(overrides)
    if (config.get("package_filename") or "model.safetensors") != "model.safetensors":
        raise ValueError("combined preparation requires the standard model.safetensors primary filename")
    tp = int(config.get("tensor_parallel") or 1)
    if not 1 <= tp <= 16:
        raise ValueError("combined preparation requires tensor_parallel in 1..16")
    if config.get("max_num_seqs") is not None and prepare.get("max_concurrency") is not None:
        if int(config["max_num_seqs"]) > prepare["max_concurrency"]:
            raise ValueError("serving max_num_seqs exceeds the recipe preparation max_concurrency")
    if prepare.get("reuse_weights"):
        raise ValueError("combined preparation cannot use reuse_weights; capture the shared weight layout explicitly")
    return {
        "tensor_parallel": tp,
        "model": recipe.model, "revision": recipe.model_revision,
        "destination": {key: download.get(key) for key in ("repository", "publisher_namespace", "publisher_fingerprint")},
        "build": {key: value for key, value in build_settings(recipe).items() if key != "timeout"},
        "weight_options": {key: value for key, value in prepare.items() if key not in _DEPLOYMENT_OPTIONS},
        "topology": {key: config.get(key) for key in ("roce_ring", "roce_chain")},
        "prepare": {key: value for key, value in prepare.items() if key not in {"timeout", "port", "rendezvous"}},
    }


def members(options, recipes, *, sctx):
    if "tensor_parallel" in (options.overrides or {}):
        raise ValueError("multi-recipe prepare takes tensor_parallel from each recipe; omit --tp/--set tensor_parallel")
    selected = {}
    common = None
    for reference in recipes:
        recipe = resolve_recipe(reference, sctx=sctx, offline=bool(options.offline))
        value = descriptor(recipe, options.overrides)
        compatible = {key: value[key] for key in ("model", "revision", "destination", "build", "weight_options", "topology")}
        # Current upstream declares packed prefill COMBINE-scoped. Validate it
        # separately without changing descriptor/group identities for cached work.
        compatible["packed_prefill"] = value["prepare"].get("packed_prefill", False)
        if common is None:
            common = compatible
        elif compatible != common:
            different = ", ".join(key for key in compatible if compatible[key] != common[key])
            raise ValueError("recipes cannot be combined; incompatible " + different)
        tp = value["tensor_parallel"]
        if tp in selected:
            if selected[tp][1] != value:
                raise ValueError(f"different recipes select the same TP{tp}; provide one deployment per TP size")
            continue
        selected[tp] = (recipe, value)
    if len(selected) < 2:
        raise ValueError("combined preparation requires at least two distinct TP sizes")
    return [selected[tp] for tp in sorted(selected)]


def prepare(options, recipes, *, sctx):
    selected = members(options, recipes, sctx=sctx)
    group = hashlib.sha256(json.dumps([value for _, value in selected], sort_keys=True).encode()).hexdigest()[:32]
    layout = {"group": group, "lcm_shards": math.lcm(*(value["tensor_parallel"] for _, value in selected))}
    contexts = [operations.context(replace(options, recipe=recipe), sctx=sctx) for recipe, _ in selected]
    owner = contexts[-1]
    hosts = tuple(owner.plan.host_list)
    for operation, (_, value) in zip(contexts, selected, strict=True):
        tp = value["tensor_parallel"]
        if tuple(operation.plan.host_list) != hosts[:tp] or len(operation.plan.host_list) != tp:
            raise ValueError("combined preparation requires each smaller TP placement to be the ordered prefix of the largest")
        require_preparation_trust(artifacts.capture_context(operation))
    report = {
        "group": group, "repository": selected[0][1]["destination"]["repository"],
        "model": selected[0][1]["model"], "model_revision": selected[0][1]["revision"],
        "build": selected[0][1]["build"],
        "hosts": list(hosts), "lcm_shards": layout["lcm_shards"],
        "deployments": [{"tensor_parallel": value["tensor_parallel"], "hosts": list(operation.plan.host_list),
                         "prepare": value["prepare"]} for operation, (_, value) in zip(contexts, selected, strict=True)],
        "action": "capture each recipe sequentially, assemble and verify one local core; no serving or upload",
        "dry_run": options.dry_run,
    }
    if options.dry_run:
        return report
    from .combined import execute

    return {**report, **execute(options, contexts, layout, sctx=sctx)}
