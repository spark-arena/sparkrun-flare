"""GPU-owning Ignition preparation shared by the CLI and recipe hooks."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from importlib.resources import files
import hashlib
import ipaddress
import json
from pathlib import PurePosixPath
import shlex
import threading
import uuid

from sparkrun.plugins import FunctionalRecipeItemHandler
from .runtime import FlareRuntime, _integer, _text

_INTS = {
    "max_concurrency", "compile_workers", "prefill_chunk_size", "image_concurrency",
    "mtp_draft_tokens", "speculative_token_capacity", "speculative_graph_budget",
}
_BOOLS = {
    "no_compile", "no_mtp", "language_model_only", "lock_gpu_clocks", "reuse_weights",
    "row_shard_prefill", "row_shard_attention", "packed_prefill", "vocabulary_parallel_sampling",
}
_CHOICES = {
    "autotune_effort": {"off", "default", "audit"},
    "draft_head_quantization": {"nvfp4", "mxfp8"},
    "markov_head_quantization": {"nvfp4", "fp8"},
    "mla_compute_mode": {"auto", "bf16"},
    "speculative_method": {"dspark", "dfly2", "dflash2"},
    "expert_scale_compression": {"native", "csf"},
}
_STRINGS = {"model", "executable", "flare_executable", "config"}


def parse_ignition(value, recipe):
    if recipe.runtime != "flare":
        raise ValueError("ignition is only supported by runtime: flare")
    if not isinstance(value, dict):
        raise ValueError("ignition must be a mapping")
    unknown = set(value) - (_INTS | _BOOLS | _STRINGS | _CHOICES.keys())
    if unknown:
        raise ValueError("unknown ignition settings: " + ", ".join(sorted(unknown)))
    if "model" not in value:
        raise ValueError("ignition.model is required (the upstream model recipe or checkpoint)")
    result = dict(value)
    for key, item in value.items():
        if key in _INTS:
            result[key] = _integer(item, f"ignition.{key}")
        elif key in _BOOLS:
            if not isinstance(item, bool):
                raise ValueError(f"ignition.{key} must be a boolean")
        else:
            _text(item, f"ignition.{key}")
            if item.startswith("-"):
                raise ValueError(f"ignition.{key} cannot start with '-' ")
    for key, choices in _CHOICES.items():
        if key in result and result[key] not in choices:
            raise ValueError(f"ignition.{key} must be one of {', '.join(sorted(choices))}")
    if result.get("config") and not PurePosixPath(result["config"]).is_absolute():
        raise ValueError("ignition.config must be an absolute host path")
    return result


IGNITION_ITEM = FunctionalRecipeItemHandler(parse_item=parse_ignition)


@dataclass(frozen=True)
class PreparationPlan:
    hosts: tuple[str, ...]
    settings: dict
    commands: tuple[tuple[str, ...], ...]
    inspectors: tuple[tuple[str, ...], ...]

    def describe(self):
        return {
            "hosts": list(self.hosts),
            "output": self.settings["target"],
            "stage": self.settings["stage"],
            "commands": [{"host": host, "argv": list(command)} for host, command in zip(self.hosts, self.commands, strict=True)],
            "steps": [
                "preflight idle GPUs and tools",
                "export to the upstream cache and join",
                "stage the exported cache entry as a standalone directory",
                "verify package signatures and topology",
                "copy complete package to peers",
                "compare SHA-256 manifests",
                "publish without overwriting",
            ],
        }


def plan_preparation(recipe, hosts, *, rendezvous=None, run_id=None, overrides=None):
    runtime = FlareRuntime()
    package, values = runtime._validated_config(recipe, overrides)
    if not hosts or len(set(hosts)) != len(hosts):
        raise ValueError("preparation requires distinct hosts in rank order")
    for host in hosts:
        _text(host, "host")
    runtime._validate_topology(recipe, overrides, len(hosts))
    nested = (recipe.plugin_item("flare") or {}).get("prepare")
    ignition = recipe.plugin_item("ignition")
    if nested is not None:
        if ignition is not None:
            raise ValueError("use flare.prepare or top-level ignition, not both")
        rendezvous = rendezvous or nested.get("rendezvous")
        ignition = {key: value for key, value in nested.items() if key not in {"rendezvous", "port", "timeout"}}
    if ignition is None:
        raise ValueError("recipe needs flare.prepare or an ignition section for preparation")
    ignition = parse_ignition(ignition, recipe)
    world = len(hosts)
    if world > 1:
        if not rendezvous:
            raise ValueError("multi-host preparation requires --rendezvous HEAD_IPV4:PORT reachable from every peer")
        try:
            address, port = rendezvous.rsplit(":", 1)
            address = str(ipaddress.IPv4Address(address))
            port = _integer(port, "rendezvous port")
            if port > 65535 or ipaddress.IPv4Address(address).is_unspecified or ipaddress.IPv4Address(address).is_loopback:
                raise ValueError("use a reachable IPv4 address and port")
            rendezvous = f"{address}:{port}"
        except ValueError as error:
            raise ValueError("rendezvous must be HEAD_IPV4:PORT with port 1..65535") from error
    elif rendezvous:
        raise ValueError("rendezvous is only used for multi-host preparation")
    target = PurePosixPath(recipe.model)
    identifier = run_id or uuid.uuid4().hex
    if not identifier.isalnum():
        raise ValueError("run_id must be alphanumeric")
    stage = str(target.parent / f".{target.name}.sparkrun-{identifier}")
    filename = str(package.relative_to(target))
    settings = {
        "target": str(target),
        "stage": stage,
        "filename": filename,
        "world": world,
        "ignition": ignition.get("executable", "ignition"),
        "flare": ignition.get("flare_executable", "flare"),
        "config": ignition.get("config"),
    }
    if nested is not None:
        identity = {
            "format": 2,
            "ignition": ignition,
            "world": world,
            "filename": filename,
            "ring": bool(recipe.build_config_chain(overrides).get("roce_ring")),
            "chain": bool(recipe.build_config_chain(overrides).get("roce_chain")),
            "image": runtime.resolve_container(recipe),
        }
        settings["fingerprint"] = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    head = [settings["ignition"], "export", "--gpus", "0", "--verbose"]
    if world > 1:
        head += ["--ranks", str(world), "--rendezvous", rendezvous]
    for key in ("roce_ring", "roce_chain"):
        if recipe.build_config_chain(overrides).get(key):
            head.append("--" + key.replace("_", "-"))
    for key in sorted(_INTS | _BOOLS | _CHOICES.keys()):
        if key not in ignition:
            continue
        flag = "--" + key.replace("_", "-")
        if key in _BOOLS:
            if ignition[key]:
                head.append(flag)
        else:
            head += [flag, str(ignition[key])]
    if settings["config"]:
        head += ["--config", settings["config"]]
    head += ["--", ignition["model"]]
    commands = [tuple(head)]
    for rank in range(1, world):
        peer = [settings["ignition"], "join", rendezvous, "--rank", str(rank), "--ranks", str(world), "--gpu", "0"]
        if settings["config"]:
            peer += ["--config", settings["config"]]
        commands.append(tuple(peer))
    inspect = [settings["flare"], "inspect", str(PurePosixPath(stage) / "package" / filename), "--json"]
    if settings["config"]:
        inspect += ["--config", settings["config"]]
    if values["trust_store"]:
        inspect += ["--trust-store", values["trust_store"]]
    for key in values["publisher_keys"] or ():
        inspect += ["--publisher-keys", key]
    # Verify all ranks on the head, then each host's selected rank after copy.
    inspectors = tuple(tuple(inspect + (["--rank", str(rank)] if world > 1 else [])) for rank in range(world))
    return PreparationPlan(tuple(hosts), settings, tuple(commands), inspectors)


def _helper(operation, settings):
    return ["python3", "-c", files("sparkrun_flare").joinpath("_prepare_host.py").read_text(), operation, json.dumps(settings)]


def _checked(session, host, argv, *, timeout=60):
    arguments = list(argv)
    kwargs = {"timeout": timeout}
    if (arguments[:2] == ["python3", "-c"] and len(arguments) == 5
            and arguments[2] == files("sparkrun_flare").joinpath("_prepare_host.py").read_text()):
        # Manifests can exceed Linux's per-argument limit. Stream finite helper
        # settings through stdin; capture commands retain their duplex adapter.
        kwargs["input_data"] = arguments.pop().encode()
    result = session.execute(host, arguments, **kwargs)
    if result.returncode:
        raise RuntimeError(f"{host}: {result.stderr.decode(errors='replace').strip() or 'command failed'}")
    return result.stdout


def _parallel(session, hosts, action):
    pool = ThreadPoolExecutor(max_workers=len(hosts))
    try:
        pending = {pool.submit(action, host, rank): host for rank, host in enumerate(hosts)}
        results = {}
        for future in as_completed(pending):
            results[pending[future]] = future.result()
        return results
    except BaseException:
        session.close()  # Cancels owned local and SSH process groups, including peers.
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def _capture(session, host, argv, timeout):
    process = session.open_process(host, argv)
    process.stdin.close()
    try:
        # The helper redirects Ignition output into a host log. Only a bounded
        # failure tail reaches these pipes; drain concurrently to avoid filling.
        errors = []
        reader = threading.Thread(target=lambda: errors.append(process.stderr.read()), daemon=True)
        reader.start()
        stdout = process.stdout.read()
        result = process.wait(timeout=timeout)
        reader.join()
        if result:
            detail = b"".join(errors).decode(errors="replace").strip()
            raise RuntimeError(f"{host}: preparation process exited {result}" + (f": {detail}" if detail else ""))
        return json.loads(stdout) if stdout.strip() else None
    finally:
        process.close()


def _copy(session, source, destination, directory, timeout):
    transfer = getattr(session, "copy_prepared_package", None)
    if callable(transfer) and transfer(source, destination, directory, timeout=timeout):
        return
    # Relay a complete package through the controller with bounded memory. No
    # node-to-node SSH credentials, shell interpolation, or archive buffering.
    producer = session.open_process(source, ["tar", "-C", directory, "-cf", "-", "."])
    consumer = None
    try:
        producer.stdin.close()
        consumer = session.open_process(destination, ["tar", "-C", directory, "-xf", "-", "--no-same-owner"])
        errors = []
        readers = [
            threading.Thread(target=lambda stream=stream: errors.append(stream.read()), daemon=True)
            for stream in (producer.stderr, consumer.stdout, consumer.stderr)
        ]
        for reader in readers:
            reader.start()
        while chunk := producer.stdout.read(1024 * 1024):
            view = memoryview(chunk)
            while view:
                count = consumer.stdin.write(view)
                if not count:
                    raise RuntimeError("package transfer pipe closed")
                view = view[count:]
        consumer.stdin.close()
        codes = [producer.wait(timeout=timeout), consumer.wait(timeout=timeout)]
        for reader in readers:
            reader.join()
        if any(codes):
            raise RuntimeError(f"package transfer to {destination} failed: " + b"".join(errors).decode(errors="replace"))
    finally:
        producer.close()
        if consumer is not None:
            consumer.close()


def _validate_inspection(data, world, rank):
    package = data.get("core", data.get("package", {}))
    cluster = package.get("cluster")
    ranks = data.get("ranks", [])
    if world == 1:
        if cluster is not None or package.get("ranks") != 1:
            raise ValueError("exported package is not single-host TP1")
    elif not isinstance(cluster, dict) or cluster.get("world") != world:
        raise ValueError("exported package does not match the multi-host rank count")
    if [row.get("rank") for row in ranks] != [rank]:
        raise ValueError(f"package inspection did not verify rank {rank}")
    return cluster


def execute_preparation(plan, session, *, timeout=7200, reuse=False, offline=False, report=print, before_capture=None):
    """Own and close the session on success, failure, timeout, or interruption."""
    if not callable(getattr(session, "open_process", None)):
        session.close()
        raise ValueError("Ignition preparation requires a transport supporting cancellable streaming processes")
    if timeout <= 0:
        session.close()
        raise ValueError("timeout must be positive")
    settings = plan.settings
    expired = threading.Event()

    def cancel_expired():
        expired.set()
        session.close()

    timer = threading.Timer(timeout, cancel_expired)
    timer.daemon = True
    timer.start()
    try:
        if reuse:
            cached = _parallel(
                session, plan.hosts, lambda host, rank: json.loads(_checked(session, host, _helper("cached", settings), timeout=timeout))
            )
            if all(cached.values()):
                if len({json.dumps(row, sort_keys=True) for row in cached.values()}) != 1:
                    raise RuntimeError("prepared packages differ across hosts; choose a new immutable package directory")
                for rank, host in enumerate(plan.hosts):
                    inspector = list(plan.inspectors[rank])
                    inspector[2] = str(PurePosixPath(settings["target"]) / settings["filename"])
                    _validate_inspection(json.loads(_checked(session, host, inspector, timeout=timeout)), len(plan.hosts), rank)
                report("Reusing verified prepared package at " + settings["target"])
                return
            if any(cached.values()):
                raise RuntimeError("prepared package exists on only some hosts; choose a new immutable package directory")
        if offline:
            raise RuntimeError("offline: a matching prepared package must already exist on every host")
        report("Checking tools, idle GPUs, output paths, and preparation credentials")
        checks = _parallel(session, plan.hosts, lambda host, rank: json.loads(_checked(session, host, _helper("preflight", settings))))
        if len({row["gpu_uuid"] for row in checks.values()}) != len(plan.hosts):
            raise ValueError("preparation hosts resolve to duplicate GPUs; use distinct physical hosts")
        if len(plan.hosts) > 1 and len({row["token_digest"] for row in checks.values()}) != 1:
            raise ValueError("Ignition checkpoint tokens differ across hosts")
        if before_capture is not None:
            before_capture()
        _parallel(session, plan.hosts, lambda host, rank: _checked(session, host, _helper("stage", {**settings, "rank": rank})))
        report(f"Preparing {len(plan.hosts)} rank(s); host logs: {settings['stage']}/prepare.log")
        exports = _parallel(
            session,
            plan.hosts,
            lambda host, rank: _capture(
                session, host, _helper("run", {**settings, "argv": list(plan.commands[rank]), "export": rank == 0}), timeout
            ),
        )
        head = plan.hosts[0]
        report("Staging the exported cache entry as a standalone package")
        _checked(session, head, _helper("materialize", {**settings, "entry": exports[head]["cache_entry"]}), timeout=timeout)
        # Hash the whole self-contained export before transfer. The hash is a
        # transfer-integrity check; Flare remains the signature/trust authority.
        expected = json.loads(_checked(session, head, _helper("manifest", settings), timeout=timeout))
        identities = []
        for rank, inspector in enumerate(plan.inspectors):
            identities.append(_validate_inspection(json.loads(_checked(session, head, inspector, timeout=timeout)), len(plan.hosts), rank))
        if settings.get("head_only"):
            # Group members are inputs to CPU assembly on rank zero. Their full
            # closures were verified there above; distribute only the final core.
            if settings.get("fingerprint"):
                _checked(session, head, _helper("stamp", {**settings, "manifest": expected}))
            _checked(session, head, _helper("publish", settings))
            report("Group member retained on preparation head at " + settings["target"])
            return
        report("Distributing and verifying the complete prepared package")
        if len(plan.hosts) > 1:
            _parallel(session, plan.hosts[1:], lambda peer, rank: _copy(session, head, peer, settings["stage"] + "/package", timeout))

        def verify_host(host, rank):
            if host != head:
                received = json.loads(_checked(session, host, _helper("manifest", settings), timeout=timeout))
                if received != expected:
                    raise RuntimeError(f"{host}: package transfer integrity mismatch")
            identity = _validate_inspection(
                json.loads(_checked(session, host, plan.inspectors[rank], timeout=timeout)), len(plan.hosts), rank
            )
            if identity != identities[rank]:
                raise RuntimeError(f"{host}: package cluster identity changed")

        _parallel(session, plan.hosts, verify_host)
        # Validate every host before exposing any final output. A publication
        # failure can leave completed outputs on earlier hosts, reported below.
        for host in plan.hosts:
            if settings.get("fingerprint"):
                _checked(session, host, _helper("stamp", {**settings, "manifest": expected}))
            _checked(session, host, _helper("publish", settings))
            report(f"{host}: prepared package published at {settings['target']}")
    except BaseException as cause:
        failure = RuntimeError(f"preparation exceeded its {timeout:g}s overall timeout") if expired.is_set() else cause
        report(
            f"Preparation incomplete: {failure}. Logs and staging retained at {settings['stage']}; published outputs are never overwritten."
        )
        if failure is not cause:
            raise failure from cause
        raise
    finally:
        timer.cancel()
        session.close()


def format_plan(plan):
    return "\n".join(
        [f"{host}: {shlex.join(argv)}" for host, argv in zip(plan.hosts, plan.commands, strict=True)]
        + [f"{plan.hosts[0]}: stage the reported cache entry at {plan.settings['stage']}/package after export"]
    )
