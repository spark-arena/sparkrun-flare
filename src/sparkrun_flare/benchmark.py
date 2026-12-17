"""Recipe-configured entrypoint to the selected image's Ignition bench CLI."""

from importlib.resources import files
import json
import logging
import secrets
import uuid

from sparkrun.plugins import get_feedback, open_cluster_host_session, resolve_hf_token
from . import operations
from ._compat import require_preparation_trust, scope_operation, stage_auxiliary_image, preparation_seccomp
from .artifacts import capture_context
from .builder import build_settings
from .feedback import host_command
from .managed import inventory, ManagedSession, ROOT, host_call
from .preparation import _INTS, _BOOLS, _CHOICES

logger = logging.getLogger(__name__)


def arguments(recipe, arguments, *, key):
    # Recipe/cluster determine checkpoint, GPU and managed cache configuration.
    # All benchmark/graph arguments remain owned by upstream, including future
    # flags; place explicit values after recipe defaults so argparse overrides.
    reserved = {"--config", "--gpus", "--tuning-gpus", "--ranks", "--rendezvous"}
    if any(value.split("=", 1)[0] in reserved or value == "--" for value in arguments):
        raise ValueError("recipe/cluster manage --config, --gpus and topology; pass benchmark arguments after '--'")
    if str(recipe.model).startswith("/"):
        raise ValueError("managed ignition-bench requires an HF checkpoint recipe with flare.prepare")
    item = recipe.plugin_item("flare") or {}
    prepare = item.get("prepare", {})
    ignition = recipe.plugin_item("ignition") or {}
    source = ignition.get("model") or prepare.get("model")
    if not str(recipe.model).startswith("/"):
        # A published-only core has no implicit checkpoint. metadata.base_model
        # is an estimator hint, never a preparation model declaration.
        if "prepare" not in item:
            raise ValueError("ignition-bench requires flare.prepare; published-only recipes must declare their source checkpoint")
        source = recipe.model + ("@" + recipe.model_revision if recipe.model_revision else "")
    if not source:
        raise ValueError("ignition-bench requires preparation checkpoint requirements")
    if prepare.get("checkpoint_config"):
        source = ROOT + "/checkpoints/" + key
    config = ROOT + "/private/" + key + "/config.toml"
    command = ["ignition", "bench", "--gpus", "0", "--config", config]
    for name in sorted(_INTS | _BOOLS | _CHOICES.keys()):
        if name not in prepare:
            continue
        if name in _BOOLS:
            if prepare[name]:
                command.append("--" + name.replace("_", "-"))
        else:
            command += ["--" + name.replace("_", "-"), str(prepare[name])]
    return [*command, *arguments, "--", source]


def run(options, bench_args, *, sctx, timeout):
    operation = operations.context(options, sctx=sctx)
    require_preparation_trust(capture_context(operation))
    recipe = operation.plan.recipe
    host = operation.plan.host_list[0]
    key = uuid.uuid4().hex
    argv = arguments(recipe, list(bench_args), key=key)
    if options.dry_run:
        return {
            "host": host,
            "gpu": 0,
            "argv": argv,
            "action": "ignition bench; no core export or serving",
            "topology": "upstream bench uses local GPUs on the first selected host",
        }
    # Bench has no upstream join protocol. Do not start fake benchmark peers or
    # require idle GPUs/RDMA on hosts that are not used by the benchmark.
    from dataclasses import replace
    from .artifacts import with_recipe

    operation = with_recipe(operation, recipe)
    operation = replace(operation, plan=replace(operation.plan, host_list=(host,)))
    facts = inventory(operation)
    _, ssh = scope_operation(operation.plan.cluster, sctx=operation.sctx, prepare=False)
    offline = bool(operation.plan.offline and operation.plan.offline.offline)
    from ._compat import build_flare_image

    image = build_flare_image(operation, {**build_settings(recipe), "platform": facts[host]["platform"], "kind": "prepare"})
    stage_auxiliary_image(operation, image)
    base = open_cluster_host_session(operation.plan.cluster, ssh_kwargs=ssh)
    prepare = (recipe.plugin_item("flare") or {}).get("prepare", {})
    session = ManagedSession(base, operation.plan.cluster, ssh, facts, image, key, 1, env=prepare.get("env"))
    feedback = get_feedback("flare", sctx=operation.sctx, logger=logger)
    try:
        session.acquire()
        session.seeded_hosts.add(host)
        host_call(
            base,
            host,
            "seed",
            {
                "root": facts[host]["root"],
                "key": key,
                "token": secrets.token_hex(32),
                "hf_token": resolve_hf_token(),
                "seccomp": preparation_seccomp(),
            },
        )
        if any(value in {"--help", "-h"} for value in bench_args):
            result = host_command(
                base, host, session.docker(host, argv), feedback=feedback, label=host + ": ignition bench help", timeout=timeout
            )
            if result.returncode:
                raise RuntimeError("ignition bench help failed: " + result.stderr.decode(errors="replace")[-8192:])
            return {
                "host": host,
                "image": image,
                "stdout": result.stdout.decode(errors="replace"),
                "stderr": result.stderr.decode(errors="replace"),
            }
        # The ordinary preparation preflight checks GPU occupancy before bench
        # touches CUDA. No running workload is automatically evicted.
        preflight = {
            "target": facts[host]["root"] + "/benchmarks/" + key,
            "managed": True,
            "world": 1,
            "config": facts[host]["root"] + "/private/" + key + "/config.toml",
        }
        result = base.execute(
            host,
            ["python3", "-c", files("sparkrun_flare").joinpath("_prepare_host.py").read_text(), "preflight", json.dumps(preflight)],
            timeout=60,
        )
        if result.returncode:
            raise RuntimeError(host + ": " + result.stderr.decode(errors="replace"))
        source = recipe.model + ("@" + recipe.model_revision if recipe.model_revision else "")
        checkpoint = ROOT + "/checkpoints/" + key if prepare.get("checkpoint_config") else None
        if str(recipe.model).startswith("/"):
            raise ValueError("managed ignition-bench currently requires an HF checkpoint recipe")
        session.configure_checkpoint_cache(operation, host)
        command = session.docker(
            host,
            [
                "python",
                "-c",
                files("sparkrun_flare").joinpath("_checkpoint.py").read_text(),
                ROOT + "/private/" + key + "/config.toml",
                source,
                json.dumps(session.checkpoint_options(host, checkpoint, prepare.get("checkpoint_config", {}))),
            ],
        )
        if offline:
            command[2:2] = ["--env", "HF_HUB_OFFLINE=1", "--env", "HF_DATASETS_OFFLINE=1"]
        result = host_command(base, host, command, feedback=feedback, label=host + ": ensure benchmark checkpoint", timeout=timeout)
        if result.returncode:
            raise RuntimeError("benchmark checkpoint unavailable: " + result.stderr.decode(errors="replace"))
        session.checkpoint_result(host, result)
        command = session.docker(host, argv, gpu=True)
        command[2:2] = ["--workdir", ROOT + "/home"]
        if offline:
            command[2:2] = ["--env", "HF_HUB_OFFLINE=1", "--env", "HF_DATASETS_OFFLINE=1"]
        result = host_command(base, host, command, feedback=feedback, label=host + ": ignition bench", timeout=timeout)
        if result.returncode:
            raise RuntimeError("ignition bench failed: " + result.stderr.decode(errors="replace")[-8192:])
        return {
            "host": host,
            "gpu": 0,
            "image": image,
            "stdout": result.stdout.decode(errors="replace"),
            "stderr": result.stderr.decode(errors="replace"),
        }
    finally:
        session.close()
