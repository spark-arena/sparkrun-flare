#!/usr/bin/env python3
"""Resolve, stage, and describe serving images without installing Sparkrun in CI."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "sparkrun_flare"


def module(name):
    spec = importlib.util.spec_from_file_location("flare_ci_" + name, SOURCE / (name + ".py"))
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def resolve(reference):
    if re.fullmatch(r"[0-9a-f]{40}", reference):
        return reference
    if reference != "main":
        raise ValueError("upstream_ref must be main or a full lowercase commit SHA")
    image = module("_image")
    result = subprocess.run(["git", "-c", "protocol.ext.allow=never", "ls-remote", "--exit-code", image.DEFAULT_GIT_URL, "refs/heads/main"],
                            capture_output=True, text=True, timeout=60, check=True)
    refs = dict(line.split()[::-1] for line in result.stdout.splitlines())
    revision = refs.get("refs/heads/main", "")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("upstream main did not resolve to an exact commit")
    return revision


def plan(revision, architecture, repository):
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("image plans require an immutable upstream commit")
    if not re.fullmatch(r"ghcr\.io/[a-z0-9._-]+/[a-z0-9._/-]+", repository):
        raise ValueError("image repository must be a lowercase GHCR repository without a tag")
    image = module("_image")
    dockerfile, assets = image.source_assets(SOURCE)
    settings = {"git_url": image.DEFAULT_GIT_URL, "git_revision": revision, "platform": "linux/" + architecture,
                "kind": "serve", "dockerfile": dockerfile, "native_assets": assets}
    identity = image.definition(settings, dockerfile, assets)
    return {"settings": settings, "identity": identity, "image": image.published_reference(identity, repository)}


def complete_manifest(document):
    platforms = {(item.get("platform", {}).get("os"), item.get("platform", {}).get("architecture"))
                 for item in document.get("manifests", [])}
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
    source.add_argument("--repository", default=module("_image").IMAGE_REPOSITORY)
    context = commands.add_parser("context")
    context.add_argument("--revision", required=True)
    context.add_argument("--architecture", choices=("amd64", "arm64"), required=True)
    context.add_argument("--repository", default=module("_image").IMAGE_REPOSITORY)
    context.add_argument("--destination", type=Path, required=True)
    manifest = commands.add_parser("complete-manifest")
    manifest.add_argument("path", type=Path)
    args = parser.parse_args()
    if args.command == "resolve":
        revision = resolve(args.upstream_ref)
        build = plan(revision, "amd64", args.repository)
        outputs({"revision": revision, "image": build["image"], "repository": args.repository})
    elif args.command == "context":
        build = plan(args.revision, args.architecture, args.repository)
        if args.destination.exists():
            raise ValueError("build context must be a new directory")
        module("_build_host").prepare_context(args.destination, {**build["settings"], "identity": build["identity"]})
        outputs({"image": build["image"], "identity": json.dumps(build["identity"], sort_keys=True, separators=(",", ":"))})
    else:
        raise SystemExit(0 if complete_manifest(json.loads(args.path.read_text())) else 1)


if __name__ == "__main__":
    main()
