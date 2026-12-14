"""Flare CLI operations using Sparkrun's shared planning/execution contracts."""

from sparkrun import api
from sparkrun.plugins import ExecutionContext
from . import artifacts
from .managed import inventory


def context(options, *, sctx):
    plan = api.plan(options, sctx=sctx)
    if plan.recipe.runtime != "flare":
        raise ValueError("sparkrun flare commands require runtime: flare")
    return ExecutionContext(options=options, plan=plan, sctx=sctx.for_cluster(plan.cluster))


def prepare(options, *, sctx):
    from sparkrun.core.execution import resolve_recipe_execution, run_preparation_steps

    operation = context(options, sctx=sctx)
    strategy, steps = resolve_recipe_execution(operation)
    if strategy is None or strategy.name != "flare":
        raise ValueError("managed preparation requires a flare recipe item")
    receipts = run_preparation_steps(operation, steps)
    prepared = strategy.finalize_preparation(operation, receipts)
    return operation, prepared.state


def inspect(options, *, sctx):
    operation = context(options, sctx=sctx)
    facts = inventory(operation)
    record = artifacts.lookup(operation, facts)
    recipe = operation.plan.recipe
    item = recipe.plugin_item("flare") or {}
    result = {
        "model": recipe.model,
        "model_revision": recipe.model_revision,
        "hosts": list(operation.plan.host_list),
        "local": record["artifact"] if record else None,
        "preparation": "prepare" in item,
        "verified": False,
    }
    if "download" in item:
        from .download import coordinates

        repository, revision = coordinates(recipe)
        result["published"] = {"repository": repository, "revision": revision, "availability": "not checked"}
    result["next"] = (
        "published lookup"
        if "download" in item
        else "verify local core"
        if record
        else "prepare"
        if "prepare" in item
        else "serve pre-placed core"
    )
    return result


def summary(operation, state):
    result = {
        "model": operation.plan.recipe.model,
        "hosts": list(operation.plan.host_list),
        "image": state.get("image"),
        "source": "published" if state.get("published") else "local" if state.get("managed") else "preplaced",
    }
    if state.get("managed"):
        result.update(
            artifact=state.get("artifact"), paths={host: row["root"] + "/packages/" + state["key"] for host, row in state["facts"].items()}
        )
    return result


def export(options, output, *, sctx):
    operation = context(options, sctx=sctx)
    facts = inventory(operation)
    state = artifacts.lookup(operation, facts)
    if state is None:
        if options.dry_run:
            return {"output": output, "host": operation.plan.host_list[0], "action": "verify and export an existing local core; no capture"}
        # Explicit pre-placed packages and cached publications have their own
        # verified file layouts; materialize them through the shared exporter.
        from .portable import export_existing

        return export_existing(operation, facts, output)
    if options.dry_run:
        return {
            "output": output,
            "host": operation.plan.host_list[0],
            "artifact": state["artifact"],
            "action": "export existing local core",
        }
    artifacts.verify_local(operation, state)
    from .portable import export_bundle

    host = operation.plan.host_list[0]
    root, key = facts[host]["root"], state["key"]
    filename = operation.plan.recipe.build_config_chain(operation.options.overrides).get("package_filename") or "model.safetensors"
    return export_bundle(
        operation,
        root + "/packages/" + key + "/" + filename,
        [root + "/public/" + key + "/publisher.json"],
        state["image"],
        output,
        state["artifact"],
    )


def run(options, *, sctx, wait=True):
    operation = context(options, sctx=sctx)
    result = api.run(options, sctx=sctx, plan=operation.plan)
    if wait and not options.dry_run and not result.already_running and result.rc == 0:
        api.post_launch(result, trust=options.trust, sctx=sctx)
    return result
