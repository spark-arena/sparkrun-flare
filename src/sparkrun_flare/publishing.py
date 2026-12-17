"""Publish an existing verified bundle with controller-held signing credentials."""

import base64
import copy
from dataclasses import is_dataclass, replace
from importlib.resources import files
import json
import logging
import uuid
import os
from pathlib import Path
import re
import stat

from sparkrun.plugins import get_feedback, open_cluster_host_session, resolve_hf_token
from ._compat import scope_operation, stage_auxiliary_image, require_preparation_trust
from .builder import build_settings
from . import operations, artifacts
from .managed import inventory
from .feedback import host_command


def private_file(filename):
    path = Path(filename).expanduser()
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(descriptor, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077 or info.st_size > 16384:
            raise ValueError("signing keys/passphrases must be owner-only regular files, at most 16 KiB")
        return stream.read(16385)


def signing_path(sctx):
    from sparkrun.core.config import get_config_root

    return get_config_root(getattr(sctx, "variables", None)) / "flare" / "signing.json"


def publisher_identity(recipe, *, namespace, name, signing_key, sctx, require_key=True):
    download = (recipe.plugin_item("flare") or {}).get("download", {})
    namespace = namespace if namespace is not None else download.get("publisher_namespace")
    if not namespace or namespace == "local-development" or any(c in namespace for c in "\n\r\x00"):
        raise ValueError("publishing requires flare.download.publisher_namespace or an explicit production --namespace")
    path = signing_path(sctx)
    row = {}
    if name is None or (require_key and signing_key is None):
        if path.exists():
            store = json.loads(private_file(path))
            if not isinstance(store, dict) or store.get("version") != 1 or not isinstance(store.get("publishers"), dict):
                raise ValueError("invalid Flare signing identity configuration: " + str(path))
            row = store["publishers"].get(namespace, {})
            if not isinstance(row, dict) or set(row) - {"name", "signing_key"}:
                raise ValueError("invalid Flare signing identity for namespace " + namespace)
    name = name if name is not None else row.get("name")
    signing_key = signing_key if signing_key is not None else row.get("signing_key")
    if not isinstance(name, str) or not name.strip() or any(c in name for c in "\n\r\x00"):
        raise ValueError("configure the publisher name in " + str(path) + " or supply --publisher-name")
    if require_key and (not isinstance(signing_key, (str, Path)) or not str(signing_key)):
        raise ValueError("configure the publisher signing_key in " + str(path) + " or supply --signing-key")
    if signing_key is not None:
        signing_key = Path(signing_key).expanduser()
        if not signing_key.is_absolute():
            signing_key = path.parent / signing_key
        signing_key = str(signing_key)
    return {"namespace": namespace, "name": name, "signing_key": signing_key}


def signing_secret(filename, passphrase_file=None):
    key = private_file(filename)
    password = None
    if key.startswith(b"-----BEGIN ENCRYPTED PRIVATE KEY-----"):
        if passphrase_file:
            password = private_file(passphrase_file).rstrip(b"\r\n")
        else:
            import click

            password = click.prompt("Signing-key passphrase", hide_input=True).encode()
    return {"key": key, "password": password}


def _head_image_context(operation):
    # Image preparation is CPU-only on the publication host; keep the original TP plan for core verification.
    plan = operation.plan
    if is_dataclass(plan):
        plan = replace(plan, host_list=plan.host_list[:1])
    else:
        plan = copy.copy(plan)
        plan.host_list = plan.host_list[:1]
    return replace(operation, plan=plan)


def _publish_command(session, host, command, settings, feedback, *, label="Publishing Flare core"):
    payload = json.dumps(settings).encode()
    if callable(getattr(session, "open_process", None)):
        return host_command(session, host, command, feedback=feedback, label=label, prefix="Flare publication",
                            timeout=86400, input_data=payload)
    # Custom host sessions without streaming still expose liveness while their output is buffered.
    reporter = feedback.child(host=host)
    reporter.progress(label, stage="publication_start")
    with reporter.heartbeat(label, interval=10):
        result = session.execute(host, command, input_data=payload, timeout=86400)
    reporter.progress(label + (" complete" if not result.returncode else " failed"), stage="publication_finish",
                      status="succeeded" if not result.returncode else "failed")
    return result


def publish(options, *, repo=None, artifact=None, namespace=None, name=None, secret=None, create_repo=False, sctx,
            signing_key=None, passphrase_file=None):
    operation = operations.context(options, sctx=sctx)
    if repo is None:
        repo = (operation.plan.recipe.plugin_item("flare") or {}).get("download", {}).get("repository")
        if repo is None:
            raise ValueError("publishing requires flare.download.repository in the recipe or an explicit --repo destination")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", repo):
        raise ValueError("publish --repo must be ORG/NAME")
    identity = publisher_identity(
        operation.plan.recipe, namespace=namespace, name=name, signing_key=signing_key,
        sctx=operation.sctx, require_key=secret is None,
    )
    namespace, name, signing_key = identity["namespace"], identity["name"], identity["signing_key"]
    download = (operation.plan.recipe.plugin_item("flare") or {}).get("download", {})
    if repo == download.get("repository") and namespace != download.get("publisher_namespace"):
        raise ValueError("publication namespace differs from the recipe's destination publisher")
    expected_fingerprint = download.get("publisher_fingerprint") if namespace == download.get("publisher_namespace") else None
    host = operation.plan.host_list[0]
    if options.dry_run:
        return {
            "host": host,
            "repository": repo,
            "publisher": identity,
            "artifact": artifact or "existing local artifact record",
            "action": "verify, sign, upload complete publication; no capture",
        }
    if operation.plan.offline and operation.plan.offline.offline:
        raise ValueError("publishing requires online HF access; omit --offline")
    from ._image import DEFAULT_GIT_URL, DEFAULT_RECIPES_GIT_URL

    build = build_settings(operation.plan.recipe)
    standard_sources = build["git_url"] == DEFAULT_GIT_URL and build["recipes_git_url"] == DEFAULT_RECIPES_GIT_URL
    require_preparation_trust(operation if standard_sources else artifacts.capture_context(operation))
    if secret is None:
        secret = signing_secret(signing_key, passphrase_file)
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

    image_operation = _head_image_context(operation)
    image = (
        state["preparation_image"]
        if state is not None
        else build_flare_image(image_operation, {**build_settings(operation.plan.recipe), "platform": facts[host]["platform"], "kind": "prepare"})
    )
    stage_auxiliary_image(image_operation, image)
    root = facts[host]["root"]
    profile = facts[host]["root"] + "/public/" + state["key"] + "/publisher.json" if state is not None else None
    # An explicitly supplied bundle carries its own profile/provenance.
    if artifact != (facts[host]["root"] + "/packages/" + state["key"] if state else None):
        profile = None
    token = uuid.uuid4().hex
    input_source = "/publications/.inputs/" + token
    settings = {
        "profile": "/source-profile.json" if profile else input_source + "/publisher.json",
        "primary": (operation.plan.recipe.build_config_chain(options.overrides).get("package_filename") or "model.safetensors")
        if profile
        else "model.safetensors",
        "provenance": state["artifact"] if profile else None,
        "source": input_source,
        "staging_root": "/publications",
        "repo": repo,
        "namespace": namespace,
        "name": name,
        "expected_fingerprint": expected_fingerprint,
        "world": (state.get("artifact", {}).get("combined", {}).get("tensor_parallel_sizes") if profile else None)
        or len(operation.plan.host_list),
        "create_repo": create_repo,
        "hf_token": resolve_hf_token(),
        "key": base64.b64encode(secret["key"]).decode(),
        "password": base64.b64encode(secret["password"]).decode() if secret.get("password") else None,
    }
    session = open_cluster_host_session(operation.plan.cluster, ssh_kwargs=ssh)
    container = "sparkrun-flare-publish-" + token
    input_settings = {"root": root, "source": artifact, "token": token}
    input_helper = files("sparkrun_flare").joinpath("_publication_host.py").read_text()
    feedback = get_feedback("flare", sctx=operation.sctx, logger=logging.getLogger(__name__))
    try:
        # Create only the publication workspace; docker --mount must never
        # implicitly create a misspelled source directory.
        artifacts.call(session, host, "workspace", {"root": root, "intent": "0" * 32})
        staged = _publish_command(session, host, ["python3", "-c", input_helper, "stage"], input_settings, feedback,
                                  label="Staging source for Flare publication")
        if staged.returncode:
            raise RuntimeError(staged.stderr.decode(errors="replace")[-8192:])
        if json.loads(staged.stdout)["source"] != root + "/publications/.inputs/" + token:
            raise RuntimeError("publication staging returned an unexpected source")
        row = facts[host]
        command = [
            "docker",
            "run",
            "--rm",
            "--name",
            container,
            "-i",
            "--ulimit",
            "nofile=65536:65536",
            "--user",
            f"{row['uid']}:{row['gid']}",
            "--env",
            "HF_HOME=/publications/.hub",
            "--env",
            "HF_HUB_DISABLE_PROGRESS_BARS=1",
            "--env",
            "HOME=/publications",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,nosuid,nodev",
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
        result = _publish_command(
            session, host, command, settings,
            feedback,
        )
        if result.returncode:
            raise RuntimeError(result.stderr.decode(errors="replace")[-8192:])
        value = json.loads(result.stdout)
        value["path"] = artifact if value["path"] == input_source else root + "/publications/" + Path(value["path"]).name
        return {"host": host, **value}
    finally:
        session.close()
        cleanup = None
        try:
            cleanup = open_cluster_host_session(operation.plan.cluster, ssh_kwargs=ssh)
            removed = cleanup.execute(host, ["docker", "rm", "-f", container], timeout=20)
            if not removed.returncode or b"No such container" in removed.stderr:
                cleaned = cleanup.execute(host, ["python3", "-c", input_helper, "cleanup"],
                                          input_data=json.dumps(input_settings).encode(), timeout=60)
                if cleaned.returncode:
                    logging.getLogger(__name__).warning("Could not clean temporary publication inputs for %s", container)
            else:
                logging.getLogger(__name__).warning("Publication container %s could not be stopped; inputs retained", container)
        except Exception as error:
            logging.getLogger(__name__).warning("Could not clean publication container %s: %s", container, type(error).__name__)
        finally:
            if cleanup is not None:
                cleanup.close()
