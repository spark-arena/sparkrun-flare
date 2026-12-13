"""Standalone CPU-only image builder; executed through the host session."""

import fcntl
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import tempfile
import uuid


def progress(stage, message):
    print("SPARKRUN_FLARE_PROGRESS " + json.dumps({"stage": stage, "message": message}), file=sys.stderr, flush=True)


def command(argv, *, cwd=None):
    result = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if result.returncode:
        raise RuntimeError(f"{argv[0]} failed: {result.stderr[-8192:]}")
    return result.stdout.strip()


def inspect(image):
    result = subprocess.run(["docker", "image", "inspect", image], capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if result.returncode:
        if "No such image" in result.stderr or "No such object" in result.stderr:
            return None
        raise RuntimeError(result.stderr[-8192:] or "Docker image inspection failed")
    return json.loads(result.stdout)[0]


def verify(row, settings, label):
    if row.get("Config", {}).get("Labels", {}).get("io.sparkrun.flare.build") != label:
        raise RuntimeError("cached image has conflicting build identity; remove its tag explicitly before retrying")
    if f"{row.get('Os')}/{row.get('Architecture')}" != settings["platform"]:
        raise RuntimeError("serving image architecture does not match flare.build.platform")


def image_result(settings, row, message, *, pulled=None):
    """Keep a resident registry digest, never infer one from a build label."""
    digests = sorted(ref for ref in row.get("RepoDigests", []) if re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", ref))
    # A successful pull by digest is also evidence when Docker omits RepoDigests.
    if pulled and re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", pulled):
        digests = [pulled]
    preferred = settings.get("prebuilt_image")
    reference = preferred if preferred in digests else digests[0] if digests else settings["image"]
    return {"image": reference, "message": message, "git_revision": settings["git_revision"]}


def checkout_source(directory, url, revision):
    command(["git", "init", "--quiet", str(directory)])
    command(["git", "remote", "add", "origin", url], cwd=directory)
    command(["git", "-c", "protocol.ext.allow=never", "fetch", "--depth=1", "origin", revision], cwd=directory)
    command(["git", "checkout", "--quiet", "--detach", "FETCH_HEAD"], cwd=directory)
    if command(["git", "rev-parse", "HEAD"], cwd=directory) != revision:
        raise RuntimeError("Git checkout did not resolve to the requested commit")


def prepare_context(checkout, settings):
    """Stage the same immutable source and bundled assets for local builds and CI."""
    checkout = Path(checkout).resolve()
    progress("source_fetch", "Fetching Flare source at " + settings["git_revision"])
    checkout_source(checkout, settings["git_url"], settings["git_revision"])
    if settings.get("kind") == "prepare":
        progress("recipes_fetch", "Fetching the pinned preparation recipes")
        checkout_source(Path(checkout) / "sparkrun-recipes", settings["recipes_git_url"], settings["recipes_git_revision"])
    if settings.get("native_assets"):
        progress("source_helper", "Adding the CPU signed-metadata helper")
        assets = settings["native_assets"]
        if set(assets) != {"core.rs"}:
            raise RuntimeError("invalid native Flare build assets")
        for name, contents in assets.items():
            if hashlib.sha256(contents.encode()).hexdigest() != settings["identity"]["native_assets"][name]:
                raise RuntimeError("native Flare asset differs from the build identity")
        (Path(checkout) / "flare-cli/src/sparkrun_core.rs").write_text(assets["core.rs"])
        with (Path(checkout) / "flare-cli/Cargo.toml").open("a") as manifest:
            manifest.write('\n[[bin]]\nname = "sparkrun-flare-core"\npath = "src/sparkrun_core.rs"\n')
    # Keep source assets required at compile time available to both builds.
    (Path(checkout) / ".dockerignore").write_text(".git\n.venv\n**/target\n**/__pycache__\n")
    if settings.get("dockerfile"):
        (Path(checkout) / "Dockerfile.sparkrun").write_text(settings["dockerfile"])


def build(settings):
    label = json.dumps(settings["identity"], sort_keys=True, separators=(",", ":"))
    key = hashlib.sha256(label.encode()).hexdigest()
    root = Path.home() / ".cache/sparkrun-flare/images"
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (root / (key + ".lock")).open("a") as lock:
        progress("build_lock", "Waiting for the Flare image build lock")
        fcntl.flock(lock, fcntl.LOCK_EX)
        progress("image_check", "Checking Docker and the cached Flare image")
        command(["docker", "info", "--format", "{{.OSType}}"])
        row = inspect(settings["image"])
        if row is not None:
            verify(row, settings, label)
            progress("image_cached", "Reusing the verified cached Flare image")
            return image_result(settings, row, "Reusing " + settings["image"])
        if settings["offline"]:
            raise RuntimeError("offline: the pinned serving image is not cached on the build host")
        prebuilt = settings.get("prebuilt_image")
        if prebuilt:
            progress("image_pull", "Pulling matching prebuilt Flare image " + prebuilt)
            pulled = subprocess.run(
                ["docker", "pull", "--platform", settings["platform"], prebuilt], capture_output=True, text=True, stdin=subprocess.DEVNULL
            )
            if pulled.returncode == 0:
                row = inspect(prebuilt)
                if row is None:
                    raise RuntimeError("Registry pull completed without a local image")
                # A mismatched artifact is an integrity error, never a fallback.
                verify(row, settings, label)
                command(["docker", "image", "tag", row["Id"], settings["image"]])
                progress("image_pulled", "Prebuilt Flare image verified and cached locally")
                return image_result(settings, row, "Pulled " + prebuilt + " as " + settings["image"], pulled=prebuilt)
            progress("image_fallback", "Matching prebuilt image is unavailable; building the pinned source locally")
        log_path = root / (key + ".log")
        with tempfile.TemporaryDirectory(prefix=key[:12] + "-", dir=root) as checkout:
            prepare_context(checkout, settings)
            temporary_tag = "sparkrun-flare:building-" + uuid.uuid4().hex
            argv = [
                "docker",
                "build",
                "--progress",
                "plain",
                "--network",
                "host",
                "--platform",
                settings["platform"],
                "--label",
                "io.sparkrun.flare.build=" + label,
                "--label",
                "org.opencontainers.image.revision=" + settings["git_revision"],
                "-t",
                temporary_tag,
                ".",
            ]
            if settings.get("dockerfile"):
                argv[2:2] = ["-f", "Dockerfile.sparkrun"]
            try:
                progress("image_build", "Building the Flare image; full log: " + str(log_path))
                with log_path.open("w") as output:
                    process = subprocess.Popen(
                        argv,
                        cwd=checkout,
                        stdin=subprocess.DEVNULL,
                        stdout=output,
                        stderr=output,
                        env={**os.environ, "DOCKER_BUILDKIT": "1"},
                    )
                    while True:
                        try:
                            returncode = process.wait(timeout=10)
                            break
                        except subprocess.TimeoutExpired:
                            with log_path.open("rb") as tail:
                                tail.seek(max(0, log_path.stat().st_size - 4096))
                                lines = tail.read().decode(errors="replace").splitlines()
                            last = next((line for line in reversed(lines) if line.strip()), "running")[-400:]
                            progress("image_build", "Docker build: " + last + "; log: " + str(log_path))
                if returncode:
                    with log_path.open("rb") as log:
                        log.seek(max(0, log_path.stat().st_size - 8192))
                        tail = log.read().decode(errors="replace")
                    raise RuntimeError(f"docker build failed; log: {log_path}\n{tail}")
                row = inspect(temporary_tag)
                if row is None:
                    raise RuntimeError("Docker build did not produce an image")
                verify(row, settings, label)
                progress("image_verify", "Flare image built and verified; publishing its local cache tag")
                command(["docker", "image", "tag", row["Id"], settings["image"]])
            finally:
                subprocess.run(["docker", "image", "rm", temporary_tag], capture_output=True, stdin=subprocess.DEVNULL)
        return image_result(settings, row, f"Built {settings['image']}; log: {log_path}")


if __name__ == "__main__":
    try:
        print(json.dumps(build(json.loads(sys.argv[1]))))
    except Exception as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
