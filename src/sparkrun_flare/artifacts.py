"""Durable local-core selection, independent of moving upstream main branches."""

from dataclasses import replace, is_dataclass
import copy
import hashlib
from importlib.resources import files
import json
import time

from sparkrun.plugins import open_cluster_host_session


def with_recipe(context, recipe, *, overrides=None):
    plan = replace(context.plan, recipe=recipe) if is_dataclass(context.plan) else copy.copy(context.plan)
    if not is_dataclass(context.plan):
        plan.recipe = recipe
    options = context.options if overrides is None else replace(context.options, overrides=overrides)
    return replace(context, plan=plan, options=options)


def capture_context(context):
    recipe = copy.deepcopy(context.plan.recipe)
    recipe.plugin_items["flare"].pop("download", None)
    # Remote publisher consent does not apply to a new local development signer.
    overrides = dict(context.options.overrides or {})
    for name in ("dangerously_approve_key", "dangerously_accept_publisher"):
        overrides[name] = None
        recipe.defaults.pop(name, None)
    return with_recipe(context, recipe, overrides=overrides)


def intent(context, facts):
    from .builder import build_settings

    recipe = context.plan.recipe
    prepare = (recipe.plugin_item("flare") or {}).get("prepare", {})
    identity = {
        "version": 1,
        "model": recipe.model,
        "revision": recipe.model_revision,
        "build": {key: value for key, value in build_settings(recipe).items() if key != "timeout"},
        "prepare": {key: value for key, value in prepare.items() if key not in {"timeout", "port", "rendezvous"}},
        "hardware": [(facts[host]["platform"], facts[host].get("gpu")) for host in context.plan.host_list],
        "runtime": {
            key: recipe.build_config_chain(context.options.overrides).get(key)
            for key in ("tensor_parallel", "package_filename", "roce_ring", "roce_chain")
        },
    }
    if layout := (context.options.strategy_options or {}).get("flare_capture_layout"):
        identity["capture_layout"] = layout
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:32]


def call(session, host, operation, settings, *, timeout=7200):
    result = session.execute(
        host,
        ["python3", "-c", files("sparkrun_flare").joinpath("_artifact_host.py").read_text(), operation],
        input_data=json.dumps(settings).encode(),
        timeout=timeout,
    )
    if result.returncode:
        raise RuntimeError(f"{host}: " + result.stderr.decode(errors="replace").strip())
    return json.loads(result.stdout)


def lookup(context, facts, *, verify=False):
    from ._compat import scope_operation
    from .preparation import _parallel

    if (
        context.options.dry_run
        or not (context.plan.recipe.plugin_item("flare") or {}).get("prepare")
        or not all("root" in row for row in facts.values())
    ):
        return None
    key = intent(context, facts)
    _, ssh = scope_operation(context.plan.cluster, sctx=context.sctx, prepare=False)
    session = open_cluster_host_session(context.plan.cluster, ssh_kwargs=ssh)
    try:
        record_hosts = context.plan.host_list[:1] if (context.options.strategy_options or {}).get("flare_capture_layout") else context.plan.host_list
        records_by_host = _parallel(
            session,
            record_hosts,
            lambda host, rank: call(session, host, "check" if verify else "read", {"root": facts[host]["root"], "intent": key}),
        )
        records = [records_by_host[host] for host in record_hosts]
    finally:
        session.close()
    if not any(records):
        return None
    if not all(records) or len({json.dumps(row, sort_keys=True) for row in records}) != 1:
        raise RuntimeError("local core records differ or are missing on some selected hosts; restore the complete artifact before reuse")
    record = records[0]
    return {
        "managed": True,
        "published": False,
        "facts": facts,
        "key": record["key"],
        "image": record["image"],
        "preparation_image": record["preparation_image"],
        "artifact": record,
        "source": record["source"],
    }


def remember(context, state, source):
    from ._compat import scope_operation

    if context.options.dry_run:
        return
    facts = state["facts"]
    key = intent(context, facts)
    record = {
        "version": 1,
        "intent": key,
        "key": state["key"],
        "image": state["image"],
        "preparation_image": state["preparation_image"],
        "source": source,
        "created_ns": time.time_ns(),
        "model": context.plan.recipe.model,
        "revision": context.plan.recipe.model_revision,
        "world": len(context.plan.host_list),
        "prepare": context.plan.recipe.plugin_item("flare")["prepare"],
    }
    if layout := (context.options.strategy_options or {}).get("flare_capture_layout"):
        record["capture_layout"] = layout
        record["head_only"] = True
    if state.get("combined"):
        record["combined"] = state["combined"]
    _, ssh = scope_operation(context.plan.cluster, sctx=context.sctx, prepare=False)
    session = open_cluster_host_session(context.plan.cluster, ssh_kwargs=ssh)
    try:
        record["preparation_source"] = call(session, context.plan.host_list[0], "image", {"image": state["preparation_image"]})
        record_hosts = context.plan.host_list[:1] if record.get("head_only") else context.plan.host_list
        for host in record_hosts:
            call(session, host, "write", {"root": facts[host]["root"], "intent": key, "record": record})
    finally:
        session.close()
    state.update(artifact=record, source=source)


def verify_local(context, state):
    """Verify both the durable file manifest and each rank's native signatures."""
    from ._compat import scope_operation, stage_auxiliary_image
    from .preparation import _parallel, _validate_inspection
    from .managed import ROOT
    from sparkrun.plugins import resolve_distributed_image

    verified = lookup(context, state["facts"], verify=True)
    if verified is None:
        raise RuntimeError("local core disappeared before verification")
    stage_auxiliary_image(context, state["image"], serving=True)
    _, ssh = scope_operation(context.plan.cluster, sctx=context.sctx, prepare=False)
    session = open_cluster_host_session(context.plan.cluster, ssh_kwargs=ssh)
    try:
        # Resolve in the operation's context before spawning verification threads.
        # OCI Relay can retain a registry pin by local Docker ID without a RepoDigest.
        head_only = state.get("artifact", {}).get("head_only", False)
        verification_hosts = context.plan.host_list[:1] if head_only else context.plan.host_list
        images = {
            host: resolve_distributed_image(state["image"], host, ssh_kwargs=ssh, session=session)
            for host in verification_hosts
        }

        def verify_host(host, rank):
            row, key = state["facts"][host], state["key"]
            filename = context.plan.recipe.build_config_chain(context.options.overrides).get("package_filename") or "model.safetensors"
            argv = [
                "docker",
                "run",
                "--rm",
                "--pull",
                "never",
                "--network",
                "none",
                "--env",
                "HOME=/tmp",
                "--workdir",
                "/tmp",
                "--user",
                f"{row['uid']}:{row['gid']}",
                "--mount",
                f"type=bind,src={row['root']},dst={ROOT},readonly",
                "--mount",
                "type=bind,src=/etc/passwd,dst=/etc/passwd,readonly",
                "--entrypoint",
                "flare",
                images[host],
                "inspect",
                f"{ROOT}/packages/{key}/{filename}",
                "--core-cache",
                "/tmp/sparkrun-flare-inspection",
                "--json",
                "--publisher-keys",
                f"{ROOT}/public/{key}/publisher.json",
                "--trust-store",
                f"{ROOT}/public/{key}/trust.toml",
            ]
            if state.get("artifact", {}).get("combined"):
                argv += ["--tensor-parallel", str(len(context.plan.host_list))]
            if len(context.plan.host_list) > 1:
                argv += ["--rank", str(rank)]
            result = session.execute(host, argv, timeout=7200)
            if result.returncode:
                raise RuntimeError(f"{host}: local core native verification failed: " + result.stderr.decode(errors="replace"))
            _validate_inspection(json.loads(result.stdout), len(context.plan.host_list), rank)

        _parallel(session, context.plan.host_list, lambda host, rank: verify_host(
            context.plan.host_list[0] if head_only else host, rank,
        ))
    finally:
        session.close()
    return state
