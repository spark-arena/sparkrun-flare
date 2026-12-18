#!/usr/bin/env python3
"""Resolve and stage serving/preparation images without installing Sparkrun in CI."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "sparkrun_flare"


def module(name):
    # Registry discovery uses relative imports. Give these stdlib-only modules a
    # package without executing the plugin's __init__ (which requires Sparkrun).
    package = "flare_ci"
    if package not in sys.modules:
        parent = ModuleType(package)
        parent.__path__ = [str(SOURCE)]
        sys.modules[package] = parent
    qualified = package + "." + name
    if qualified in sys.modules:
        return sys.modules[qualified]
    spec = importlib.util.spec_from_file_location(qualified, SOURCE / (name + ".py"))
    value = importlib.util.module_from_spec(spec)
    sys.modules[qualified] = value
    spec.loader.exec_module(value)
    return value


def resolve(reference, *, git_url=None):
    if re.fullmatch(r"[0-9a-f]{40}", reference):
        return reference
    if reference != "main":
        raise ValueError("upstream_ref must be main or a full lowercase commit SHA")
    image = module("_image")
    url = git_url or image.DEFAULT_GIT_URL
    for attempt in range(1, 4):
        try:
            result = subprocess.run(
                ["git", "-c", "protocol.ext.allow=never", "ls-remote", "--exit-code", url, "refs/heads/main"],
                capture_output=True,
                text=True,
                timeout=60,
                check=True,
            )
            break
        except subprocess.CalledProcessError as error:
            detail = (error.stderr or "").strip() or (
                "refs/heads/main was not found" if error.returncode == 2 else f"Git exited {error.returncode}"
            )
            retry = error.returncode == 128
        except subprocess.TimeoutExpired:
            detail, retry = "Git lookup timed out after 60 seconds", True
        # Keep diagnostics on stderr so GITHUB_OUTPUT's machine-readable values
        # remain intact. Never substitute a stale revision after a failed lookup.
        message = f"Cannot resolve {url} main (attempt {attempt}/3): {detail[-2000:]}"
        if not retry or attempt == 3:
            raise RuntimeError(message) from None
        delay = 2**attempt
        print(f"{message}; retrying in {delay}s", file=sys.stderr, flush=True)
        time.sleep(delay)
    refs = dict(line.split()[::-1] for line in result.stdout.splitlines())
    revision = refs.get("refs/heads/main", "")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("upstream main did not resolve to an exact commit")
    return revision


def plan(revision, architecture, repository, *, kind="serve", recipes_git_url=None, recipes_git_revision=None):
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("image plans require an immutable upstream commit")
    if not re.fullmatch(r"ghcr\.io/[a-z0-9._-]+/[a-z0-9._/-]+", repository):
        raise ValueError("image repository must be a lowercase GHCR repository without a tag")
    image = module("_image")
    for name in ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md"):
        if (ROOT / name).read_text() != (SOURCE / "container" / name).read_text():
            raise ValueError("bundled container notice differs from repository " + name)
    if kind not in {"serve", "prepare"} or architecture not in {"amd64", "arm64"}:
        raise ValueError("invalid image kind or CPU architecture")
    dockerfile, assets = (
        image.source_assets(SOURCE)
        if kind == "serve"
        else ((SOURCE / "Prepare.Dockerfile").read_text(), {"core.rs": (SOURCE / "core.rs").read_text()})
    )
    settings = {
        "git_url": image.DEFAULT_GIT_URL,
        "git_revision": revision,
        "platform": "linux/" + architecture,
        "kind": kind,
        "dockerfile": dockerfile,
        "native_assets": assets,
        "container_assets": image.container_assets(SOURCE, kind=kind),
    }
    if kind == "prepare":
        url = recipes_git_url or image.DEFAULT_RECIPES_GIT_URL
        revision_recipes = recipes_git_revision or image.DEFAULT_RECIPES_GIT_REVISION
        if not re.fullmatch(r"https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\.git", url):
            raise ValueError("recipes_git_url must be a public HTTPS GitHub repository ending in .git")
        if not re.fullmatch(r"[0-9a-f]{40}", revision_recipes):
            raise ValueError("recipes_git_revision must be a full lowercase commit SHA")
        settings.update(recipes_git_url=url, recipes_git_revision=revision_recipes)
    identity = image.definition(settings, dockerfile, assets)
    return {
        "settings": settings,
        "identity": identity,
        "image": image.published_reference(identity, repository),
        "engine_image": (
            image.preparation_base_reference(identity, repository)
            if kind == "prepare"
            else image.serving_base_reference(identity, repository)
        ),
    }


def complete_manifest(document):
    platforms = {
        (item.get("platform", {}).get("os"), item.get("platform", {}).get("architecture")) for item in document.get("manifests", [])
    }
    return {("linux", "amd64"), ("linux", "arm64")} <= platforms


def outputs(values):
    for key, value in values.items():
        print(f"{key}={value}")
    if path := os.environ.get("GITHUB_OUTPUT"):
        with open(path, "a") as stream:
            for key, value in values.items():
                stream.write(f"{key}={value}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    source = commands.add_parser("resolve")
    source.add_argument("--upstream-ref", default="main")
    source.add_argument("--repository")
    source.add_argument("--serving-repository", default=module("_image").IMAGE_REPOSITORY)
    context = commands.add_parser("context")
    context.add_argument("--revision", required=True)
    context.add_argument("--architecture", choices=("amd64", "arm64"), required=True)
    context.add_argument("--repository")
    context.add_argument("--destination", type=Path, required=True)
    context.add_argument("--reuse-base", action="store_true", help="Derive from a compatible published engine environment when available")
    for command in (source, context):
        command.add_argument("--kind", choices=("serve", "prepare"), default="serve")
        command.add_argument("--recipes-git-url")
        command.add_argument("--recipes-git-revision")
    manifest = commands.add_parser("complete-manifest")
    manifest.add_argument("path", type=Path)
    args = parser.parse_args()
    repository = (
        (args.repository or (module("_image").PREPARE_IMAGE_REPOSITORY if args.kind == "prepare" else module("_image").IMAGE_REPOSITORY))
        if args.command != "complete-manifest"
        else None
    )
    if args.command == "resolve":
        revision = (
            module("registry").latest(
                {"git_url": module("_image").DEFAULT_GIT_URL, "platform": "linux/amd64"}, repository=args.serving_repository
            )["git_revision"]
            if args.kind == "prepare" and args.upstream_ref == "published"
            else resolve(args.upstream_ref)
        )
        recipes_url = args.recipes_git_url or module("_image").DEFAULT_RECIPES_GIT_URL
        if not re.fullmatch(r"https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\.git", recipes_url):
            raise ValueError("recipes_git_url must be a public HTTPS GitHub repository ending in .git")
        recipes_revision = (
            resolve(args.recipes_git_revision or module("_image").DEFAULT_RECIPES_GIT_REVISION, git_url=recipes_url)
            if args.kind == "prepare"
            else None
        )
        build = plan(revision, "amd64", repository, kind=args.kind, recipes_git_url=recipes_url, recipes_git_revision=recipes_revision)
        outputs(
            {
                "revision": revision,
                "image": build["image"],
                "repository": repository,
                **({"engine_image": build["engine_image"]} if build["engine_image"] else {}),
                **{key: build["settings"][key] for key in ("recipes_git_url", "recipes_git_revision") if key in build["settings"]},
            }
        )
    elif args.command == "context":
        build = plan(
            args.revision,
            args.architecture,
            repository,
            kind=args.kind,
            recipes_git_url=args.recipes_git_url,
            recipes_git_revision=args.recipes_git_revision,
        )
        if args.destination.exists():
            raise ValueError("build context must be a new directory")
        settings = {
            **build["settings"],
            "identity": build["identity"],
            "preparation_base" if args.kind == "prepare" else "serving_base": build["engine_image"],
        }
        if args.kind == "serve":
            settings["serving_upstream"] = repository + ":upstream-" + args.revision
        base = None
        if args.reuse_base:
            selector = (
                module("_build_host").select_preparation_base if args.kind == "prepare" else module("_build_host").select_serving_base
            )
            row = selector(settings, registry_only=True)
            if row:
                base = next((ref for ref in sorted(row.get("RepoDigests", [])) if re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", ref)), None)
            if base:
                settings.update(
                    base_image=base,
                    base_identity=row["Id"],
                    dockerfile=settings["container_assets"][
                        "PrepareOverlay.Dockerfile" if args.kind == "prepare" else "ServeOverlay.Dockerfile"
                    ],
                )
        module("_build_host").prepare_context(args.destination, settings)
        outputs(
            {
                "image": build["image"],
                "identity": json.dumps(build["identity"], sort_keys=True, separators=(",", ":")),
                "build_args": "BASE_IMAGE=" + base if base else "",
                "base_image": base or "",
            }
        )
    else:
        raise SystemExit(0 if complete_manifest(json.loads(args.path.read_text())) else 1)


if __name__ == "__main__":
    main()
