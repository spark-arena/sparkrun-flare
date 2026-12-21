"""Acquire published cores directly per rank, with a bounded head relay for offline peers."""

from importlib.resources import files
import hashlib
import json
import logging
import re
import subprocess
import threading
import time
import uuid

from sparkrun.plugins import get_feedback
from .runtime import _integer, _text
from .feedback import host_command

logger = logging.getLogger(__name__)
MOUNT = "/opt/sparkrun-flare/hf"


class PublishedUnavailable(RuntimeError):
    """The selected publication is absent, incomplete or incompatible."""


class PublishedNetworkFailure(RuntimeError):
    """Acquisition failed without establishing that a core is absent."""


def coordinates(recipe):
    value = (recipe.plugin_item("flare") or {}).get("download", {})
    return value.get("repository", recipe.model), value.get("revision", recipe.model_revision)


def is_published(recipe):
    return "download" in (recipe.plugin_item("flare") or {})


def source_key(recipe, world):
    identity = [*coordinates(recipe), world]
    deployment = (recipe.plugin_item("flare") or {}).get("download", {}).get("deployment")
    if deployment is not None:
        identity.append(deployment)
    return hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:24]


def primary_path(recipe, rank, world):
    return f"{MOUNT}/flare/sources/{source_key(recipe, world)}/rank-{rank}/model.safetensors"


def parse_download(value, recipe):
    if not isinstance(value, dict):
        raise ValueError("flare.download must be a mapping")
    allowed = {"publisher_namespace", "publisher_fingerprint", "timeout", "max_workers", "repository", "revision", "deployment"}
    if set(value) - allowed:
        raise ValueError("unknown flare.download settings: " + ", ".join(sorted(set(value) - allowed)))
    if ("repository" in value) != ("revision" in value):
        raise ValueError("flare.download.repository and revision must appear together")
    repository, revision = value.get("repository", recipe.model), value.get("revision", recipe.model_revision)
    if not isinstance(repository, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", repository):
        raise ValueError("flare.download requires a Hugging Face repository ID in model")
    if not ("repository" in value and revision == "main") and (not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision)):
        raise ValueError("flare.download requires model_revision pinned to a full lowercase HF commit SHA")
    namespace = _text(value.get("publisher_namespace"), "flare.download.publisher_namespace")
    fingerprint = value.get("publisher_fingerprint")
    if not isinstance(fingerprint, str) or not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
        raise ValueError("flare.download.publisher_fingerprint must be a lowercase SHA-256 fingerprint")
    return {
        **({"deployment": _text(value["deployment"], "flare.download.deployment")} if "deployment" in value else {}),
        "publisher_namespace": namespace,
        "publisher_fingerprint": fingerprint,
        "timeout": _integer(value.get("timeout", 14400), "flare.download.timeout"),
        "max_workers": _integer(value.get("max_workers", 4), "flare.download.max_workers"),
        **({"repository": repository, "revision": revision} if "repository" in value else {}),
    }


def helper(operation):
    return ["python3", "-c", files("sparkrun_flare").joinpath("_download_host.py").read_text(), operation]


def call(session, host, operation, settings, timeout, *, feedback=None):
    if operation in {"metadata", "download", "verify", "accept"}:
        return streamed_call(session, host, operation, settings, timeout, feedback=feedback)
    result = session.execute(host, helper(operation), input_data=json.dumps(settings).encode(), timeout=timeout)
    if result.returncode:
        raise_download_error(host, result.stderr)
    return json.loads(result.stdout) if result.stdout.strip() else None


def streamed_call(session, host, operation, settings, timeout, *, feedback=None):
    feedback = feedback or get_feedback("flare", logger=logger)
    label = "%s: TP%d rank %d: %s" % (host, settings["world"], settings["rank"], operation)
    try:
        result = host_command(
            session,
            host,
            helper(operation),
            feedback=feedback,
            label=label,
            timeout=timeout,
            input_data=json.dumps(settings).encode(),
            prefix="%s: TP%d rank %d" % (host, settings["world"], settings["rank"]),
            metrics={"rank": settings["rank"], "tensor_parallel": settings["world"]},
        )
    except subprocess.TimeoutExpired as error:
        raise TimeoutError(f"{host}: Flare {operation} exceeded {timeout}s") from error
    if result.returncode:
        raise_download_error(host, result.stderr)
    return json.loads(result.stdout) if result.stdout.strip() else None


def raise_download_error(host, stderr):
    message = stderr.decode(errors="replace").strip()
    if "SPARKRUN_FLARE_UNAVAILABLE " in message:
        raise PublishedUnavailable(f"{host}: {message}")
    if "SPARKRUN_FLARE_NETWORK " in message:
        raise PublishedNetworkFailure(f"{host}: {message}")
    raise RuntimeError(f"{host}: {message}")


def write_stream(stream, data):
    view = memoryview(data)
    while view:
        count = stream.write(view)
        if not count:
            raise RuntimeError("rank relay pipe closed")
        view = view[count:]


def relay(session, head, peer, source, destination, name, timeout, *, feedback=None):
    """Move one missing companion without persisting a full peer copy on the head."""
    feedback = (feedback or get_feedback("flare", logger=logger)).child(host=peer)
    producer = session.open_process(head, helper("relay"))
    consumer = None
    readers = []
    errors = []
    try:
        consumer = session.open_process(peer, helper("receive"))
        for stream in (producer.stderr, consumer.stdout, consumer.stderr):
            thread = threading.Thread(target=lambda s=stream: errors.append(s.read()), daemon=True)
            thread.start()
            readers.append(thread)
        write_stream(producer.stdin, json.dumps({**source, "file": name}).encode())
        producer.stdin.close()
        # The receiver's stdin carries a finite JSON line, then the binary relay stream.
        write_stream(consumer.stdin, json.dumps({**destination, "file": name}).encode() + b"\n")
        header = producer.stdout.readline(4097)
        if len(header) > 4096 or not header.endswith(b"\n"):
            raise RuntimeError(f"{peer}: invalid rank relay header")
        total = json.loads(header)["size"]
        write_stream(consumer.stdin, header)
        completed, reported = 0, 0.0
        feedback.progress(
            f"{peer}: receiving {name} through {head}", stage="relay", current=0, total=total, total_kind="exact", unit="bytes"
        )
        while chunk := producer.stdout.read(1024 * 1024):
            view = memoryview(chunk)
            while view:
                count = consumer.stdin.write(view)
                if not count:
                    raise RuntimeError("rank relay pipe closed")
                view = view[count:]
                completed += count
            if time.monotonic() - reported >= 5:
                feedback.progress(
                    "%s: receiving %s: %.1f / %.1f GiB (%.1f%%)"
                    % (peer, name, completed / 1024**3, total / 1024**3, 100 * completed / total if total else 100),
                    stage="relay",
                    current=completed,
                    total=total,
                    total_kind="exact",
                    unit="bytes",
                )
                reported = time.monotonic()
        consumer.stdin.close()
        codes = [producer.wait(timeout=timeout), consumer.wait(timeout=timeout)]
        for thread in readers:
            thread.join()
        if any(codes):
            raise_download_error(peer, b"rank relay failed: " + b"".join(errors))
        feedback.progress(f"{peer}: received {name} through {head}", stage="relay", status="succeeded")
    finally:
        producer.close()
        if consumer is not None:
            consumer.close()


def prepare_published(context, facts, image):
    from ._compat import scope_operation, published_cache_dirs
    from sparkrun.plugins import open_cluster_host_session, resolve_hf_token, resolve_distributed_image

    recipe = context.plan.recipe
    feedback = get_feedback("flare", sctx=context.sctx, logger=logger)
    hosts = tuple(context.plan.host_list)
    options = recipe.plugin_item("flare")["download"]
    scoped, ssh = scope_operation(context.plan.cluster, sctx=context.sctx, prepare=False)
    del scoped
    cache_dirs = published_cache_dirs(context, ssh)
    state = {"published": True, "managed": False, "facts": facts, "cache_dirs": cache_dirs, "image": image}
    if context.options.dry_run:
        for rank, host in enumerate(hosts):
            logger.info(
                "%s: download only TP%d rank %d into %s/hub; relay missing files through %s when HF is unreachable",
                host,
                len(hosts),
                rank,
                cache_dirs[host],
                hosts[0],
            )
        return state
    runtime = context.plan.runtime
    _, values = runtime._validated_config(recipe, context.options.overrides)
    approve = (
        values.get("dangerously_approve_key") == options["publisher_fingerprint"]
        and values.get("dangerously_accept_publisher") == options["publisher_namespace"]
    )
    offline = bool(context.plan.offline and context.plan.offline.offline)
    session = open_cluster_host_session(context.plan.cluster, ssh_kwargs=ssh)
    operation = uuid.uuid4().hex
    settings = {}
    containers = {}
    timeout = options["timeout"]
    expired = threading.Event()

    def cancel():
        expired.set()
        session.close()

    timer = threading.Timer(timeout, cancel)
    timer.daemon = True
    timer.start()
    seeded = []
    try:
        token = resolve_hf_token()
        for rank, host in enumerate(hosts):
            row = facts[host]
            name = "sparkrun-flare-plan-" + operation + "-" + str(rank)
            containers[host] = name
            native = [
                "docker",
                "run",
                "--rm",
                "--name",
                name,
                "--network",
                "none",
                "--user",
                f"{row['uid']}:{row['gid']}",
                "--mount",
                f"type=bind,src={cache_dirs[host]},dst={MOUNT}",
                "--mount",
                "type=bind,src=/etc/passwd,dst=/etc/passwd,readonly",
                "--entrypoint",
                "sparkrun-flare-core",
                resolve_distributed_image(image, host, ssh_kwargs=ssh, session=session),
            ]
            item = {
                **options,
                "cache_home": cache_dirs[host],
                "model": recipe.model,
                "revision": recipe.model_revision,
                "world": len(hosts),
                "rank": rank,
                "key": source_key(recipe, len(hosts)),
                "operation": operation,
                "offline": offline,
                "approve": approve,
                "native": native,
            }
            settings[host] = item
            seeded.append(host)
            call(session, host, "setup", {**item, "token": token}, timeout)
        metadata = call(session, hosts[0], "metadata", settings[hosts[0]], timeout, feedback=feedback)
        from .resolution import require_capacity
        require_capacity(recipe, metadata["plans"], {host: facts[host] for host in hosts})
        from .publisher_trust import authorize

        authorize(context, options, metadata["plans"][0], explicit=approve)
        feedback.progress(
            "Flare: downloading signed core files for %d TP rank(s), up to %d files per rank; cached files are reused"
            % (len(hosts), options["max_workers"]),
            stage="download",
        )
        for rank, host in enumerate(hosts):
            item = settings[host]
            item["files"] = metadata["plans"][rank]["files"]
            if host != hosts[0]:
                call(session, host, "setup", {**item, "profile": metadata["profile"], "token": token}, timeout)
                primary = call(session, host, "download", {**item, "files": ["model.safetensors"]}, timeout, feedback=feedback)
                if primary["missing"]:
                    relay(session, hosts[0], host, settings[hosts[0]], item, "model.safetensors", timeout, feedback=feedback)
        from .preparation import _parallel

        results = _parallel(session, hosts, lambda host, rank: call(session, host, "download", settings[host], timeout, feedback=feedback))
        for host, result in results.items():
            if host == hosts[0] and result["missing"]:
                raise PublishedNetworkFailure(f"{host}: required rank payloads are not cached and HF is unreachable")
            for name in result["missing"]:
                feedback.progress(f"{host}: relay missing rank payload {name} through {hosts[0]}", stage="relay", host=host)
                relay(session, hosts[0], host, settings[hosts[0]], settings[host], name, timeout, feedback=feedback)
        verify_and_accept(session, hosts, settings, metadata["plans"][0], timeout, feedback)
        state.update(download_settings=settings, download_metadata=metadata)
        return state
    except BaseException as error:
        if expired.is_set():
            raise RuntimeError(f"published core acquisition exceeded its {timeout}s overall timeout") from error
        raise
    finally:
        timer.cancel()
        session.close()
        cleanup = None
        try:
            cleanup = open_cluster_host_session(context.plan.cluster, ssh_kwargs=ssh)
            for host, name in containers.items():
                try:
                    cleanup.execute(host, ["docker", "rm", "-f", name], timeout=20)
                except Exception as error:
                    logger.warning("%s: could not remove owned planner container: %s", host, error)
            for host in seeded:
                try:
                    call(cleanup, host, "scrub", settings[host], 20)
                except Exception as error:
                    logger.warning("%s: could not remove temporary HF credential: %s", host, error)
        finally:
            if cleanup is not None:
                cleanup.close()


def verify_and_accept(session, hosts, settings, expected, timeout, feedback):
    """Verify independent ranks concurrently; accept none until every rank passes."""
    from .preparation import _parallel

    def verify(host, rank):
        feedback.progress("%s: verifying signed TP%d rank %d" % (host, len(hosts), rank), stage="verify", host=host)
        result = call(session, host, "verify", settings[host], timeout, feedback=feedback)
        if any(result[key] != expected[key] for key in ("core_id", "envelope_sha256")):
            raise RuntimeError(f"{host}: rank core identity differs from the head")
        feedback.progress("%s: TP%d rank %d verified" % (host, len(hosts), rank), stage="verify", host=host, status="succeeded")

    def accept(host, rank):
        call(session, host, "accept", settings[host], timeout, feedback=feedback)
        feedback.progress("%s: TP%d rank %d ready" % (host, len(hosts), rank), stage="ready", host=host, status="succeeded")

    _parallel(session, hosts, verify)
    _parallel(session, hosts, accept)
