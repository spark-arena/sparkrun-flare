"""Export only existing, verified local cores; never fall back to capture."""

from dataclasses import replace
from importlib.resources import files
import json

from sparkrun.plugins import open_cluster_host_session
from ._compat import scope_operation


def export_existing(operation, facts, output):
    from .download import is_published, relay
    from . import operations

    recipe = operation.plan.recipe
    host = operation.plan.host_list[0]
    if is_published(recipe):
        # Offline forces reuse of complete local publication caches. Neither a
        # missing core nor an unavailable network can trigger capture here.
        options = replace(operation.options, offline=True, strategy_options={"flare_source": "published"})
        operation, state = operations.prepare(options, sctx=operation.sctx)
        settings, metadata = state["download_settings"], state["download_metadata"]
        head = settings[host]
        _, ssh = scope_operation(operation.plan.cluster, sctx=operation.sctx, prepare=False)
        session = open_cluster_host_session(operation.plan.cluster, ssh_kwargs=ssh)
        try:
            for rank, peer in enumerate(operation.plan.host_list):
                if peer == host:
                    continue
                for name in metadata["plans"][rank]["files"]:
                    relay(session, peer, host, {**settings[peer], "offline": True}, {**head, "offline": True}, name, 14400)
        finally:
            session.close()
        root = head["cache_home"] + "/flare"
        source = root + "/sources/" + head["key"] + "/rank-0/model.safetensors"
        profiles = [root + "/publishers/" + head["publisher_fingerprint"] + ".json"]
        image = state["image"]
    else:
        if not str(recipe.model).startswith("/"):
            raise RuntimeError("no existing local artifact record; prepare the recipe before exporting")
        from .recipe import _resolve_source, _prepare_image
        from ._compat import require_preparation_trust

        require_preparation_trust(operation)

        receipts = {"flare.hosts": facts}
        receipts["flare.source"] = _resolve_source(operation, receipts)
        image = _prepare_image(operation, receipts)
        primary, values = operation.plan.runtime._validated_config(recipe, operation.options.overrides)
        source = str(primary)
        profiles = values.get("publisher_keys") or []
    return export_bundle(operation, source, profiles, image, output, {"model": recipe.model, "revision": recipe.model_revision})


def export_bundle(operation, source, profiles, image, output, provenance):
    _, ssh = scope_operation(operation.plan.cluster, sctx=operation.sctx, prepare=False)
    session = open_cluster_host_session(operation.plan.cluster, ssh_kwargs=ssh)
    host = operation.plan.host_list[0]
    try:
        settings = {
            "source": source,
            "profiles": profiles,
            "image": image,
            "output": output,
            "world": len(operation.plan.host_list),
            "provenance": provenance,
        }
        if provenance.get("combined"):
            settings["tensor_parallel_sizes"] = provenance["combined"]["tensor_parallel_sizes"]
        result = session.execute(
            host,
            ["python3", "-c", files("sparkrun_flare").joinpath("_portable_host.py").read_text()],
            input_data=json.dumps(settings).encode(),
            timeout=86400,
        )
        if result.returncode:
            raise RuntimeError(host + ": " + result.stderr.decode(errors="replace"))
        return {"host": host, **json.loads(result.stdout)}
    finally:
        session.close()
