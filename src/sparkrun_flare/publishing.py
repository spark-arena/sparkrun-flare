"""Publish an existing verified bundle with controller-held signing credentials."""

import base64
from importlib.resources import files
import json
import logging
import uuid
import os
from pathlib import Path
import re
import stat

from sparkrun.plugins import open_cluster_host_session, resolve_hf_token
from ._compat import scope_operation, stage_auxiliary_image, require_preparation_trust
from .builder import build_settings
from . import operations, artifacts
from .managed import inventory


def private_file(filename):
    path = Path(filename).expanduser()
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(descriptor, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077 or info.st_size > 16384:
            raise ValueError("signing keys/passphrases must be owner-only regular files, at most 16 KiB")
        return stream.read(16385)


def publish(options, *, repo, artifact, namespace, name, secret, create_repo, sctx):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", repo):
        raise ValueError("publish --repo must be ORG/NAME")
    if not namespace or namespace == "local-development" or not name or any(c in namespace + name for c in "\n\r\x00"):
        raise ValueError("publish requires a production namespace and publisher name")
    operation = operations.context(options, sctx=sctx)
    host = operation.plan.host_list[0]
    if options.dry_run:
        return {
            "host": host,
            "repository": repo,
            "artifact": artifact or "existing local artifact record",
            "action": "verify, sign, upload complete publication; no capture",
        }
    if operation.plan.offline and operation.plan.offline.offline:
        raise ValueError("publishing requires online HF access; omit --offline")
    require_preparation_trust(artifacts.capture_context(operation))
    facts = inventory(operation)
    state = artifacts.lookup(operation, facts)
    if artifact is None:
        if state is None:
            raise RuntimeError("no existing capture record; provide --artifact with a standalone exported bundle")
        artifacts.verify_local(operation, state)
        artifact = facts[host]["root"] + "/packages/" + state["key"]
    if not artifact.startswith("/") or ".." in Path(artifact).parts:
        raise ValueError("--artifact must be an absolute standalone bundle directory on the head")
    if not secret or not secret.get("key"):
        raise ValueError("a private Ed25519 signing key is required")
    _, ssh = scope_operation(operation.plan.cluster, sctx=operation.sctx, prepare=False)
    from ._compat import build_flare_image

    image = (
        state["preparation_image"]
        if state is not None
        else build_flare_image(operation, {**build_settings(operation.plan.recipe), "platform": facts[host]["platform"], "kind": "prepare"})
    )
    stage_auxiliary_image(operation, image)
    root = facts[host]["root"]
    profile = facts[host]["root"] + "/public/" + state["key"] + "/publisher.json" if state is not None else None
    # An explicitly supplied bundle carries its own profile/provenance.
    if artifact != (facts[host]["root"] + "/packages/" + state["key"] if state else None):
        profile = None
    settings = {
        "profile": "/source-profile.json" if profile else "/source/publisher.json",
        "primary": (operation.plan.recipe.build_config_chain(options.overrides).get("package_filename") or "model.safetensors")
        if profile
        else "model.safetensors",
        "provenance": state["artifact"] if profile else None,
        "source": "/source",
        "staging_root": "/publications",
        "repo": repo,
        "namespace": namespace,
        "name": name,
        "world": len(operation.plan.host_list),
        "create_repo": create_repo,
        "hf_token": resolve_hf_token(),
        "key": base64.b64encode(secret["key"]).decode(),
        "password": base64.b64encode(secret["password"]).decode() if secret.get("password") else None,
    }
    session = open_cluster_host_session(operation.plan.cluster, ssh_kwargs=ssh)
    container = "sparkrun-flare-publish-" + uuid.uuid4().hex
    try:
        # Create only the publication workspace; docker --mount must never
        # implicitly create a misspelled source directory.
        artifacts.call(session, host, "workspace", {"root": root, "intent": "0" * 32})
        row = facts[host]
        command = [
            "docker",
            "run",
            "--rm",
            "--name",
            container,
            "-i",
            "--user",
            f"{row['uid']}:{row['gid']}",
            "--env",
            "HF_HOME=/publications/.hub",
            "--env",
            "HOME=/publications",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,nosuid,nodev",
            "--mount",
            f"type=bind,src={artifact},dst=/source,readonly",
            "--mount",
            f"type=bind,src={root}/publications,dst=/publications",
            "--mount",
            "type=bind,src=/etc/passwd,dst=/etc/passwd,readonly",
            "--entrypoint",
            "python",
            image,
            "-c",
            files("sparkrun_flare").joinpath("_publish_container.py").read_text(),
        ]
        if profile:
            command[2:2] = ["--mount", f"type=bind,src={profile},dst=/source-profile.json,readonly"]
        result = session.execute(host, command, input_data=json.dumps(settings).encode(), timeout=86400)
        if result.returncode:
            raise RuntimeError(result.stderr.decode(errors="replace")[-8192:])
        value = json.loads(result.stdout)
        value["path"] = root + "/publications/" + Path(value["path"]).name
        return {"host": host, **value}
    finally:
        session.close()
        cleanup = None
        try:
            cleanup = open_cluster_host_session(operation.plan.cluster, ssh_kwargs=ssh)
            cleanup.execute(host, ["docker", "rm", "-f", container], timeout=20)
        except Exception as error:
            logging.getLogger(__name__).warning("Could not clean publication container %s: %s", container, type(error).__name__)
        finally:
            if cleanup is not None:
                cleanup.close()
