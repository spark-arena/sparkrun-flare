"""Pinned Git source builds for serving and preparation containers."""

import hashlib
from importlib.resources import files
import json
import logging
from pathlib import Path
import re
import subprocess

from sparkrun.plugins import BuilderPlugin, get_feedback
from .feedback import host_command
from ._image import (
    DEFAULT_GIT_URL,
    DEFAULT_RECIPES_GIT_URL,
    DEFAULT_RECIPES_GIT_REVISION,
    container_assets,
    definition,
    published_reference,
    preparation_base_reference,
    serving_base_reference,
)
from .runtime import _integer, _text

logger = logging.getLogger(__name__)
DEFAULT_GIT_REVISION = "main"


def parse_build(value):
    if not isinstance(value, dict):
        raise ValueError("flare.build must be a mapping")
    unknown = set(value) - {"git_url", "git_revision", "recipes_git_url", "recipes_git_revision", "platform", "timeout"}
    if unknown:
        raise ValueError("unknown flare.build settings: " + ", ".join(sorted(unknown)))
    result = {
        "git_url": DEFAULT_GIT_URL,
        "git_revision": DEFAULT_GIT_REVISION,
        "recipes_git_url": DEFAULT_RECIPES_GIT_URL,
        "recipes_git_revision": DEFAULT_RECIPES_GIT_REVISION,
        "platform": "auto",
        "timeout": 3600,
        **value,
    }
    for prefix in ("", "recipes_"):
        source = _text(result[prefix + "git_url"], f"flare.build.{prefix}git_url")
        if source.startswith("-"):
            raise ValueError(f"flare.build.{prefix}git_url cannot start with '-'")
        revision = result[prefix + "git_revision"]
        if revision != "main" and (not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision)):
            raise ValueError(f"flare.build.{prefix}git_revision must be a full lowercase Git commit SHA or 'main'")
    if result["platform"] not in ("auto", "linux/arm64", "linux/amd64"):
        raise ValueError("flare.build.platform must be auto, linux/arm64 or linux/amd64")
    result["timeout"] = _integer(result["timeout"], "flare.build.timeout")
    return result


def build_settings(recipe):
    return parse_build((recipe.plugin_item("flare") or {}).get("build", {}))


def requires_current_helper(recipe, *, require_capacity_metadata=None):
    """Gate unchanged engine reuse on every operation needing the current helper."""
    item = recipe.plugin_item("flare") or {}
    if require_capacity_metadata is None:
        require_capacity_metadata = "download" in item and "prepare" in item
    # A caller may disable preparation capacity checks, but that cannot disable
    # the helper CLI extension used by an explicit published deployment.
    deployment = (item.get("download") or {}).get("deployment")
    return bool(require_capacity_metadata or deployment is not None)


def resolve_build_source(settings, *, cache_dir=None, offline=False, dry_run=False, feedback=None):
    """Resolve main once to an immutable commit; offline runs reuse that resolution."""
    # Recipe sources affect preparation only. Resolve them even when the engine
    # was already pinned by serving-image selection, and persist for offline use.
    if settings.get("kind") == "prepare" and settings["recipes_git_revision"] == "main" and not dry_run:
        settings = _resolve_recipe_source(settings, cache_dir=cache_dir, offline=offline, feedback=feedback)
    if settings["git_revision"] != "main" or dry_run:
        return dict(settings)
    root = Path(cache_dir) if cache_dir else Path.home() / ".cache" / "sparkrun"
    key = hashlib.sha256(settings["git_url"].encode()).hexdigest()[:24]
    path = root / "flare" / ("source-" + key + ".json")
    if offline:
        try:
            resolved = json.loads(path.read_text())
        except (OSError, ValueError) as error:
            raise RuntimeError(
                "offline: no resolved Flare main commit is cached; resolve online once or pin flare.build.git_revision"
            ) from error
    else:
        feedback = feedback or get_feedback("flare", logger=logger)
        if settings["git_url"] == DEFAULT_GIT_URL and settings["platform"] != "auto":
            from .registry import latest

            feedback.progress("Flare: checking the latest published serving image", stage="image_resolve")
            try:
                with feedback.heartbeat("Checking the latest published Flare image", interval=10):
                    published = latest(settings)
            except Exception as error:
                feedback.progress(
                    "Flare: compatible prebuilt latest is unavailable; resolving upstream main for an exact image or local build",
                    stage="image_fallback",
                )
                feedback.report("Prebuilt latest lookup: " + str(error), level="debug", stage="image_resolve")
            else:
                resolved = {
                    "git_url": settings["git_url"],
                    "ref": "main",
                    "revision": published["git_revision"],
                    **{key: value for key, value in published.items() if key != "git_revision"},
                }
                return _save_resolution(settings, resolved, path, feedback)
        feedback.progress("Flare: resolving main to an exact commit", stage="source_resolve")
        try:
            with feedback.heartbeat("Resolving Flare main", interval=10):
                result = subprocess.run(
                    ["git", "-c", "protocol.ext.allow=never", "ls-remote", "--exit-code", settings["git_url"], "refs/heads/main"],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=True,
                )
            refs = dict(line.split()[::-1] for line in result.stdout.splitlines())
            resolved = {"git_url": settings["git_url"], "ref": "main", "revision": refs.get("refs/heads/main")}
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            raise RuntimeError(
                "Cannot resolve Flare main; retry online, use --offline with a cached commit, or pin flare.build.git_revision"
            ) from error
    if (
        not isinstance(resolved, dict)
        or resolved.get("git_url") != settings["git_url"]
        or resolved.get("ref") != "main"
        or not re.fullmatch(r"[0-9a-f]{40}", str(resolved.get("revision", "")))
    ):
        raise ValueError("cached or resolved Flare main reference has no valid commit SHA")
    if not offline:
        from sparkrun.utils.fs import atomic_private_write

        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_private_write(path, json.dumps(resolved))
    feedback = feedback or get_feedback("flare", logger=logger)
    feedback.progress(
        "Flare: main resolved to Git %s%s" % (resolved["revision"], " (cached offline)" if offline else ""),
        stage="source_resolve",
        status="succeeded",
    )
    return {
        **settings,
        "git_revision": resolved["revision"],
        **{key: resolved[key] for key in ("prebuilt_image", "serving_base_image", "serving_base_identity") if resolved.get(key)},
    }


def _resolve_recipe_source(settings, *, cache_dir, offline, feedback):
    from sparkrun.utils.fs import atomic_private_write

    root = Path(cache_dir) if cache_dir else Path.home() / ".cache" / "sparkrun"
    url = settings["recipes_git_url"]
    path = root / "flare" / ("recipes-source-" + hashlib.sha256(url.encode()).hexdigest()[:24] + ".json")
    if offline:
        try:
            resolved = json.loads(path.read_text())
        except (OSError, ValueError) as error:
            raise RuntimeError(
                "offline: no resolved recipe main commit is cached; resolve online once or pin flare.build.recipes_git_revision"
            ) from error
    else:
        feedback = feedback or get_feedback("flare", logger=logger)
        feedback.progress("Flare: resolving recipe main to an exact commit", stage="recipes_resolve")
        try:
            with feedback.heartbeat("Resolving Flare recipe main", interval=10):
                result = subprocess.run(
                    ["git", "-c", "protocol.ext.allow=never", "ls-remote", "--exit-code", url, "refs/heads/main"],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=True,
                )
            refs = dict(line.split()[::-1] for line in result.stdout.splitlines())
            resolved = {"git_url": url, "ref": "main", "revision": refs.get("refs/heads/main")}
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            raise RuntimeError(
                "Cannot resolve recipe main; retry online, use --offline with a cached commit, or pin flare.build.recipes_git_revision"
            ) from error
    if (
        not isinstance(resolved, dict)
        or resolved.get("git_url") != url
        or resolved.get("ref") != "main"
        or not re.fullmatch(r"[0-9a-f]{40}", str(resolved.get("revision", "")))
    ):
        raise ValueError("cached or resolved recipe main reference has no valid commit SHA")
    if not offline:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_private_write(path, json.dumps(resolved))
    return {**settings, "recipes_git_revision": resolved["revision"]}


def _save_resolution(settings, resolved, path, feedback):
    from sparkrun.utils.fs import atomic_private_write

    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_private_write(path, json.dumps(resolved))
    feedback.progress("Flare: latest published serving image uses Git " + resolved["revision"], stage="image_resolve", status="succeeded")
    return {
        **settings,
        "git_revision": resolved["revision"],
        **{key: resolved[key] for key in ("prebuilt_image", "serving_base_image", "serving_base_identity") if resolved.get(key)},
    }


def dockerfile_contents(settings):
    name = "Prepare.Dockerfile" if settings.get("kind") == "prepare" else "Serve.Dockerfile"
    return files("sparkrun_flare").joinpath(name).read_text()


def native_assets(settings):
    return {name: files("sparkrun_flare").joinpath(name).read_text() for name in ("core.rs",)}


def build_identity(settings):
    return definition(settings, dockerfile_contents(settings), native_assets(settings))


def image_reference(settings):
    digest = hashlib.sha256(json.dumps(build_identity(settings), sort_keys=True).encode()).hexdigest()[:24]
    return f"sparkrun-flare:git-{digest}-{settings['platform'].split('/')[-1]}"


class FlareBuilder(BuilderPlugin):
    builder_name = "flare"
    transforms_image = True

    def pull_ref(self, image, recipe, config=None):
        return image if recipe.container else None

    def prepare(self, image, recipe, hosts, config=None, dry_run=False, transfer_mode="local", ssh_kwargs=None, builder_context=None):
        # An explicit container is authoritative, even if it cannot be pulled.
        if (
            recipe.container
            and not (builder_context or {}).get("managed_image")
            and (builder_context or {}).get("build_settings", {}).get("kind") != "prepare"
        ):
            return image
        from ._compat import build_session, resolve_build_host

        feedback = (builder_context or {}).get("feedback") or get_feedback("flare", logger=logger)
        if set(recipe.builder_config or {}) - {"rebuild"}:
            raise ValueError("use flare.build instead of builder_config")
        settings = build_settings(recipe)
        settings = {**settings, **(builder_context or {}).get("build_settings", {})}
        if settings["platform"] == "auto":
            from ._compat import detect_platform

            settings["platform"] = detect_platform(hosts, config, ssh_kwargs, dry_run)
        settings = resolve_build_source(
            settings,
            cache_dir=getattr(config, "cache_dir", None),
            offline=bool((builder_context or {}).get("offline")),
            dry_run=dry_run,
            feedback=feedback,
        )
        reference = image_reference(settings)
        host, ssh = resolve_build_host(hosts, transfer_mode, config, ssh_kwargs, dry_run)
        feedback.progress(
            "Flare image: reuse, pull, or build %s at Git %s on %s (%s)"
            % (reference, settings["git_revision"], host, settings["platform"]),
            stage="image_prepare",
            host=host,
        )
        if dry_run:
            return reference
        payload = {
            **settings,
            "identity": build_identity(settings),
            "image": reference,
            "offline": bool((builder_context or {}).get("offline")),
            "dockerfile": dockerfile_contents(settings),
            "native_assets": native_assets(settings),
            "container_assets": container_assets(kind=settings.get("kind", "serve")),
        }
        exact = published_reference(payload["identity"])
        # source_settings may carry the serving image's digest into managed
        # preparation. Its image is selected from a separate repository/identity.
        payload["prebuilt_image"] = (
            exact if settings.get("kind") == "prepare" else (settings.get("prebuilt_image") or exact) if exact else None
        )
        payload["preparation_base"] = preparation_base_reference(payload["identity"])
        payload["serving_base"] = serving_base_reference(payload["identity"])
        payload["serving_upstream"] = (
            "ghcr.io/spark-arena/sparkrun-flare:upstream-" + settings["git_revision"] if payload["serving_base"] else None
        )
        payload["rebuild"] = bool((recipe.builder_config or {}).get("rebuild"))
        payload["reuse_compatible_engine"] = settings.get("kind", "serve") == "serve" and not requires_current_helper(
            recipe, require_capacity_metadata=(builder_context or {}).get("require_capacity_metadata")
        )
        feedback.report(
            "Flare build identity: " + reference,
            level="debug",
            stage="build_plan",
            host=host,
            metrics={
                "revision": settings["git_revision"],
                "platform": settings["platform"],
                "kind": settings.get("kind", "serve"),
                "dockerfile_sha256": payload["identity"]["dockerfile"],
            },
        )
        session = build_session(ssh)
        try:
            arguments = ["python3", "-c", files("sparkrun_flare").joinpath("_build_host.py").read_text(), json.dumps(payload)]
            if callable(getattr(session, "open_process", None)):
                result = host_command(
                    session,
                    host,
                    arguments,
                    feedback=feedback,
                    label=f"{host}: preparing Flare image {reference}",
                    timeout=settings["timeout"],
                )
            else:
                with feedback.child(host=host).heartbeat(f"{host}: preparing Flare image {reference}", interval=10):
                    result = session.execute(host, arguments, timeout=settings["timeout"])
            if result.returncode:
                raise RuntimeError(f"{host}: Flare image build failed: {result.stderr.decode(errors='replace').strip()}")
            prepared = json.loads(result.stdout)
            reference = _text(prepared["image"], "prepared Flare image")
            feedback.progress(
                "%s: %s" % (host, prepared["message"]),
                stage="image_prepare",
                host=host,
                status="succeeded",
                metrics={"image": reference, "revision": prepared["git_revision"]},
            )
        finally:
            session.close()
        return reference
