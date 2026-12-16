"""Sequential captures with a common native layout and immutable combined publication."""

from dataclasses import replace
import copy
from importlib.resources import files
import json
import logging
import re
import secrets
import uuid

from sparkrun.plugins import open_cluster_host_session
from . import artifacts, operations
from .builder import build_settings, resolve_build_source
from .managed import ROOT, ManagedSession, inventory, host_call
from .preparation import _helper, _checked, _copy, _parallel
from ._compat import scope_operation, preparation_seccomp

logger = logging.getLogger(__name__)


def capture_arguments(layout, destination):
    group, shards = layout.get("group"), layout.get("lcm_shards")
    if not isinstance(group, str) or not re.fullmatch(r"[0-9a-f]{32}", group) or type(shards) is not int or shards < 1:
        raise ValueError("invalid combined capture layout")
    prefix = ROOT + "/groups/" + group + "/"
    if not destination.startswith(prefix) or "/../" in destination or not destination.endswith("/core"):
        raise ValueError("invalid group capture destination")
    return ["--_lcm-shards", str(shards), "--_lcm-atom-dir", prefix + "atoms", "--_export-destination", destination]


def require_idle(owner, facts):
    _, ssh = scope_operation(owner.plan.cluster, sctx=owner.sctx, prepare=False)
    session = open_cluster_host_session(owner.plan.cluster, ssh_kwargs=ssh)
    try:
        _parallel(session, owner.plan.host_list, lambda host, rank: host_call(session, host, "idle", {}))
    finally:
        session.close()


def execute(options, contexts, layout, *, sctx):
    facts = inventory(contexts[-1])
    if not options.strategy_options.get("flare_rebuild"):
        cached = [artifacts.lookup(op, {h: facts[h] for h in op.plan.host_list}) for op in contexts]
        if all(cached) and len({c["key"] for c in cached}) == 1 and all(
            c["artifact"].get("combined", {}).get("group") == layout["group"] for c in cached
        ):
            for op, state in zip(contexts, cached, strict=True):
                artifacts.verify_local(op, state)
            return {"key": cached[0]["key"], "reused": True, "combined": cached[0]["artifact"]["combined"]}
    owner = contexts[-1]
    require_idle(owner, facts)
    _, ssh = scope_operation(owner.plan.cluster, sctx=owner.sctx, prepare=False)
    states = []
    source = None
    for operation in contexts:
        strategy = {**(options.strategy_options or {}), "flare_source": "prepare", "flare_capture_layout": layout}
        if source:
            strategy["flare_resolved_source"] = source
        member_options = replace(operation.options, hosts=tuple(operation.plan.host_list), strategy_options=strategy)
        if source is None:
            scoped, _ = scope_operation(operation.plan.cluster, sctx=operation.sctx, prepare=False)
            source = resolve_build_source(
                {**build_settings(operation.plan.recipe), "kind": "prepare", "platform": facts[operation.plan.host_list[0]]["platform"]},
                cache_dir=getattr(scoped.config, "cache_dir", None),
                offline=bool(operation.plan.offline and operation.plan.offline.offline),
            )
            source.pop("kind", None)
            strategy["flare_resolved_source"] = source
        capture_recipe = copy.deepcopy(operation.plan.recipe)
        capture_recipe.container = None
        capture_recipe.plugin_items["flare"]["build"].update({
            key: source[key] for key in ("git_url", "git_revision", "recipes_git_url", "recipes_git_revision", "platform")
        })
        member_options = replace(member_options, recipe=capture_recipe)
        _, state = operations.prepare(member_options, sctx=sctx)
        if any(state["source"].get(k) != source.get(k) for k in ("git_url", "git_revision", "recipes_git_url", "recipes_git_revision")):
            raise RuntimeError("combined capture changed source revisions")
        states.append(state)
    combined = {"version": 1, **layout, "tensor_parallel_sizes": [len(op.plan.host_list) for op in contexts],
                "members": [{"tensor_parallel": len(op.plan.host_list), "prepare": op.plan.recipe.plugin_item("flare")["prepare"],
                             "intent": artifacts.intent(op, {h: facts[h] for h in op.plan.host_list})} for op in contexts]}
    result = assemble(owner, contexts, states, facts, combined, ssh)
    # Only a completely assembled, distributed and verified core may replace normal
    # recipe selections. Partial captures live under separate layout-scoped records.
    for operation in contexts:
        state = {**result, "facts": {h: facts[h] for h in operation.plan.host_list}, "combined": combined}
        artifacts.remember(operation, state, source)
    return {"key": result["key"], "reused": False, "combined": combined}


def cpu_command(session, host, argv, *, interactive=False):
    command = session.docker(host, argv)
    if interactive:
        # Docker otherwise discards the assembly request passed on stdin.
        command.insert(2, "--interactive")
    command[command.index("--network") + 1] = "none"
    return command


def assemble(owner, contexts, states, facts, combined, ssh):
    from ._compat import stage_auxiliary_image

    key = uuid.uuid4().hex
    hosts, image = tuple(owner.plan.host_list), states[-1]["preparation_image"]
    stage_auxiliary_image(owner, image)
    base = open_cluster_host_session(owner.plan.cluster, ssh_kwargs=ssh)
    session = ManagedSession(base, owner.plan.cluster, ssh, facts, image, key, len(hosts))
    stage = ROOT + "/groups/" + combined["group"] + "/assembly-" + key
    settings = {"stage": stage, "target": ROOT + "/packages/" + key, "filename": "model.safetensors", "fingerprint": combined["group"],
                "config": ROOT + "/private/" + key + "/config.toml"}
    timeout = (owner.options.strategy_options or {}).get("flare_timeout") or max(
        op.plan.recipe.plugin_item("flare")["prepare"]["timeout"] for op in contexts
    )
    try:
        session.acquire()
        for host in hosts:
            session.seeded_hosts.add(host)
            host_call(base, host, "seed", {"root": facts[host]["root"], "key": key, "token": secrets.token_hex(32),
                                          "hf_token": None, "seccomp": preparation_seccomp()})
        _parallel(session, hosts, lambda host, rank: _checked(session, host, _helper("stage", {**settings, "rank": rank})))
        request = {"config": ROOT + "/private/" + key + "/config.toml", "output": stage + "/package", "combined": combined,
                   "members": [{"source": ROOT + "/packages/" + state["key"],
                                "profile": ROOT + "/public/" + state["key"] + "/publisher.json",
                                "tensor_parallel": len(op.plan.host_list), "prepare": op.plan.recipe.plugin_item("flare")["prepare"],
                                "record": state["artifact"]} for op, state in zip(contexts, states, strict=True)]}
        head = hosts[0]
        result = base.execute(head, cpu_command(session, head, ["python", "-c",
            files("sparkrun_flare").joinpath("_combined_container.py").read_text(), "assemble"], interactive=True),
            input_data=json.dumps(request).encode(), timeout=timeout)
        if result.returncode:
            raise RuntimeError("native combined-core assembly failed: " + result.stderr.decode(errors="replace")[-8192:])
        value = json.loads(result.stdout)
        for host in hosts:
            host_call(base, host, "trust", {"root": facts[host]["root"], "key": key, "profile": value["profile"]})
        expected = json.loads(_checked(session, head, _helper("manifest", settings), timeout=timeout))
        _parallel(session, hosts[1:], lambda host, rank: _copy(session, head, host, stage + "/package", timeout))

        def verify_host(host, rank):
            actual = json.loads(_checked(session, host, _helper("manifest", settings), timeout=timeout))
            if actual != expected:
                raise RuntimeError(host + ": combined package transfer integrity mismatch")
            for tp in combined["tensor_parallel_sizes"]:
                if rank >= tp:
                    continue
                command = cpu_command(session, host, ["sparkrun-flare-core", "verify", stage + "/package/model.safetensors",
                                                      ROOT + "/public/" + key + "/publisher.json", str(tp), str(rank)])
                checked = base.execute(host, command, timeout=timeout)
                if checked.returncode or json.loads(checked.stdout).get("core_id") != value["core_id"]:
                    raise RuntimeError(host + f": combined TP{tp} rank {rank} verification failed")
        _parallel(session, hosts, verify_host)
        for host in hosts:
            _checked(session, host, _helper("stamp", {**settings, "manifest": expected}))
            _checked(session, host, _helper("publish", settings))
        return {"managed": True, "key": key, "image": states[-1]["image"], "preparation_image": image, "facts": facts}
    except BaseException:
        logger.error("Combined preparation incomplete; member captures and staging retained at %s", stage)
        raise
    finally:
        session.close()
