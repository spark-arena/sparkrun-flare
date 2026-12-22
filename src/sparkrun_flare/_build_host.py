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



def registry_digests(settings, row):
    # Docker's containerd store also synthesizes RepoDigests for local builds.
    # Our cache repository is a local retention name, never a publication target.
    repository = settings["image"].rsplit(":", 1)[0]
    local_names = {repository, "library/" + repository, "docker.io/library/" + repository, "index.docker.io/library/" + repository}
    return sorted(
        ref for ref in row.get("RepoDigests", ())
        if re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", ref) and ref.split("@", 1)[0] not in local_names
    )

def image_result(settings, row, message, *, pulled=None):
    """Keep a resident registry digest, never infer one from a build label."""
    digests = registry_digests(settings, row)
    # A successful pull by digest is also evidence when Docker omits RepoDigests.
    if pulled and re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", pulled):
        digests = [pulled]
    preferred = settings.get("prebuilt_image")
    reference = preferred if preferred in digests else digests[0] if digests else settings["image"]
    return {"image": reference, "message": message, "git_revision": settings["git_revision"]}


def reused_serving_engine(settings, row):
    digests = registry_digests(settings, row)
    reference = settings.get("serving_base_image")
    if digests:
        reference = reference if reference in digests else digests[0]
    else:
        image_id = row["Id"]
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id):
            raise RuntimeError("compatible serving image has an invalid Docker image ID")
        # Relay importers need a tag, not a daemon-local sha256: ID. Keep this
        # alias separate from the requested helper/build-identity tag.
        repository = settings["image"].rsplit(":", 1)[0]
        reference = repository + ":engine-" + image_id.removeprefix("sha256:")
        command(["docker", "image", "tag", image_id, reference])
    progress("serving_reused", "Reusing the compatible serving image unchanged; no helper update is required for this operation")
    return {
        "image": reference,
        "message": "Reusing compatible serving image unchanged: " + reference,
        "git_revision": settings["git_revision"],
    }


def checkout_source(directory, url, revision):
    command(["git", "init", "--quiet", str(directory)])
    command(["git", "remote", "add", "origin", url], cwd=directory)
    command(["git", "-c", "protocol.ext.allow=never", "fetch", "--depth=1", "origin", revision], cwd=directory)
    command(["git", "checkout", "--quiet", "--detach", "FETCH_HEAD"], cwd=directory)
    if command(["git", "rev-parse", "HEAD"], cwd=directory) != revision:
        raise RuntimeError("Git checkout did not resolve to the requested commit")


def compatible_preparation_base(row, settings):
    if settings.get("kind") != "prepare" or not row:
        return False
    try:
        identity = json.loads(row["Config"]["Labels"]["io.sparkrun.flare.build"])
        omit = {"recipes_git_url", "recipes_git_revision"}
        return (
            isinstance(identity, dict)
            and {key: value for key, value in identity.items() if key not in omit}
            == {key: value for key, value in settings["identity"].items() if key not in omit}
            and f"{row.get('Os')}/{row.get('Architecture')}" == settings["platform"]
        )
    except (KeyError, ValueError, TypeError):
        return False


def select_preparation_base(settings, *, registry_only=False):
    if settings.get("kind") != "prepare" or "PrepareOverlay.Dockerfile" not in settings.get("container_assets", {}):
        return None
    if not registry_only:
        images = subprocess.run(
            ["docker", "image", "ls", "--no-trunc", "--filter", "label=io.sparkrun.flare.build", "--format", "{{.ID}}"],
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
        )
        if images.returncode == 0:
            for image_id in dict.fromkeys(images.stdout.splitlines()):
                row = inspect(image_id)
                if compatible_preparation_base(row, settings):
                    progress("prepare_base", "Reusing a resident preparation environment at the same engine revision")
                    return row
    if reference := settings.get("preparation_base"):
        progress("prepare_base", "Checking compatible published preparation environment " + reference)
        pulled = subprocess.run(
            ["docker", "pull", "--platform", settings["platform"], reference], capture_output=True, text=True, stdin=subprocess.DEVNULL
        )
        if pulled.returncode == 0:
            row = inspect(reference)
            if compatible_preparation_base(row, settings):
                return row
            progress("prepare_base", "Published base has incompatible build inputs; using a full build")
    return None


def compatible_serving_base(row, settings):
    if settings.get("kind", "serve") != "serve" or not row:
        return False
    try:
        policy = settings["container_assets"]["engine-policy.py"]
        if hashlib.sha256(policy.encode()).hexdigest() != settings["identity"]["container_assets"]["engine-policy.py"]:
            raise RuntimeError("serving compatibility policy differs from its build identity")
        namespace = {}
        exec(policy, namespace)
        identity = json.loads(row["Config"]["Labels"]["io.sparkrun.flare.build"])
        return f"{row.get('Os')}/{row.get('Architecture')}" == settings["platform"] and namespace["compatible_serving_engine"](
            identity, settings["identity"]
        )
    except (KeyError, TypeError, ValueError):
        return False


def select_serving_base(settings, *, registry_only=False):
    if settings.get("kind", "serve") != "serve" or "ServeOverlay.Dockerfile" not in settings.get("container_assets", {}):
        return None
    if not registry_only:
        images = subprocess.run(
            ["docker", "image", "ls", "--no-trunc", "--filter", "label=io.sparkrun.flare.build", "--format", "{{.ID}}"],
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
        )
        if images.returncode == 0:
            for image_id in dict.fromkeys(images.stdout.splitlines()):
                row = inspect(image_id)
                if compatible_serving_base(row, settings):
                    progress("serving_base", "Found a compatible resident serving engine; checking helper requirements")
                    return row
    if settings.get("offline"):
        return None
    references = [settings.get(key) for key in ("serving_base_image", "serving_base", "serving_upstream")]
    for reference in dict.fromkeys(ref for ref in references if ref):
        progress("serving_base", "Checking compatible serving engine " + reference)
        pulled = subprocess.run(
            ["docker", "pull", "--platform", settings["platform"], reference], capture_output=True, text=True, stdin=subprocess.DEVNULL
        )
        if pulled.returncode:
            continue
        row = inspect(reference)
        if reference == settings.get("serving_base_image") and settings.get("serving_base_identity"):
            if (
                row is None
                or json.loads(row.get("Config", {}).get("Labels", {}).get("io.sparkrun.flare.build", "null"))
                != settings["serving_base_identity"]
            ):
                raise RuntimeError("pinned serving base differs from its authenticated registry identity")
        if compatible_serving_base(row, settings):
            return row
    return None


def prepare_context(checkout, settings):
    """Stage the same immutable source and bundled assets for local builds and CI."""
    checkout = Path(checkout).resolve()
    checkout.mkdir(parents=True, exist_ok=True)
    checkout_engine = not settings.get("base_image") or settings.get("kind", "serve") == "serve"
    if checkout_engine:
        progress(
            "source_fetch",
            ("Fetching pinned sources for the CPU helper only at " if settings.get("base_image") else "Fetching Flare source at ")
            + settings["git_revision"],
        )
        checkout_source(checkout, settings["git_url"], settings["git_revision"])
        if settings.get("kind", "serve") == "serve":
            # Newer engines require this crate. Older pinned engines do not
            # contain it; retain a valid COPY source without modifying their code.
            (checkout / "flare-code").mkdir(exist_ok=True)
    if settings.get("kind") == "prepare":
        progress("recipes_fetch", "Fetching the pinned preparation recipes")
        checkout_source(Path(checkout) / "sparkrun-recipes", settings["recipes_git_url"], settings["recipes_git_revision"])
    if settings.get("container_assets"):
        assets = settings["container_assets"]
        expected = settings["identity"]["container_assets"]
        names = {"LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md", "collect.py"}
        if settings.get("kind") == "prepare":
            names |= {
                "PrepareOverlay.Dockerfile", "prepare-project.py", "python-license-supplements.json",
                "nvidia-ml-py-13.620.70-LICENSE", "tokenizers-0.23.2-LICENSE",
            }
        else:
            names |= {"ServeOverlay.Dockerfile", "engine-policy.py"}
        if set(assets) != names or set(assets) != set(expected):
            raise RuntimeError("invalid container notice assets")
        if any(hashlib.sha256(value.encode()).hexdigest() != expected[name] for name, value in assets.items()):
            raise RuntimeError("container notice assets differ from the build identity")
        directory = checkout / "sparkrun-container"
        directory.mkdir()
        for name, value in assets.items():
            (directory / name).write_text(value)
        (directory / "build.json").write_text(json.dumps(settings["identity"], sort_keys=True) + "\n")
    if settings.get("native_assets"):
        assets = settings["native_assets"]
        if set(assets) != {"core.rs"}:
            raise RuntimeError("invalid native Flare build assets")
        for name, contents in assets.items():
            if hashlib.sha256(contents.encode()).hexdigest() != settings["identity"]["native_assets"][name]:
                raise RuntimeError("native Flare asset differs from the build identity")
        # Preparation overlays retain the matching native helper from their
        # base image and contain only recipes/notices, without a Flare checkout.
        if checkout_engine:
            progress("source_helper", "Adding the CPU signed-metadata helper")
            (checkout / "flare-cli/src/sparkrun_core.rs").write_text(assets["core.rs"])
            with (checkout / "flare-cli/Cargo.toml").open("a") as manifest:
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
        rebuild = settings.get("rebuild", False)
        if rebuild and settings["offline"]:
            raise RuntimeError("offline: --rebuild cannot pull or rebuild images")
        if row is not None and not rebuild:
            verify(row, settings, label)
            progress("image_cached", "Reusing the verified cached Flare image")
            return image_result(settings, row, "Reusing " + settings["image"])
        if settings["offline"]:
            if settings.get("reuse_compatible_engine"):
                base = select_serving_base(settings)
                if base is not None:
                    return reused_serving_engine(settings, base)
            raise RuntimeError("offline: the pinned image or compatible serving engine is not cached on the build host")
        prebuilt = settings.get("prebuilt_image")
        if prebuilt and not rebuild:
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
            progress("image_fallback", "Exact prebuilt image is unavailable; checking compatible engines before a full build")
        serving = settings.get("kind", "serve") == "serve"
        base = None if rebuild else select_serving_base(settings) if serving else select_preparation_base(settings)
        base_tag = None
        try:
            if base is not None:
                if serving and settings.get("reuse_compatible_engine"):
                    return reused_serving_engine(settings, base)
                # An owned temporary tag pins a resident image by ID; it cannot
                # race another process moving the original cache/engine alias.
                base_tag = "sparkrun-flare:augmentation-base-" + uuid.uuid4().hex
                command(["docker", "image", "tag", base["Id"], base_tag])
                overlay = {
                    **settings,
                    "base_image": base_tag,
                    "base_identity": base["Id"],
                    "dockerfile": settings["container_assets"]["ServeOverlay.Dockerfile" if serving else "PrepareOverlay.Dockerfile"],
                }
                try:
                    row, log_path = compile_image(settings, overlay, root, key, label, suffix=".overlay")
                    return image_result(
                        settings,
                        row,
                        f"Built {settings['image']} from compatible {'serving engine (helper/notices only)' if serving else 'preparation image'}; log: {log_path}",
                    )
                except CompilationError as error:
                    if serving:
                        raise CompilationError(
                            "Serving helper/notices augmentation failed; the serving executable was preserved. " + str(error)
                        ) from error
                    progress("prepare_base_fallback", str(error) + "; retrying a full source build")
            row, log_path = compile_image(settings, settings, root, key, label)
            return image_result(settings, row, f"Built {settings['image']}; log: {log_path}")
        finally:
            if base_tag:
                subprocess.run(["docker", "image", "rm", base_tag], capture_output=True, stdin=subprocess.DEVNULL)


class CompilationError(RuntimeError):
    pass


def serving_binary_digest(image):
    output = command(["docker", "run", "--rm", "--network", "none", "--entrypoint", "sha256sum", image, "/usr/local/bin/flare"])
    digest = output.split()[0] if output else ""
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise RuntimeError("cannot fingerprint the serving executable in " + image)
    return digest


def compile_image(settings, stage_settings, root, key, label, *, suffix=""):
    log_path = root / (key + suffix + ".log")
    with tempfile.TemporaryDirectory(prefix=key[:12] + "-", dir=root) as checkout:
        prepare_context(checkout, stage_settings)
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
        if stage_settings.get("dockerfile"):
            argv[2:2] = ["-f", "Dockerfile.sparkrun"]
        if stage_settings.get("base_image"):
            argv[2:2] = [
                "--build-arg",
                "BASE_IMAGE=" + stage_settings["base_image"],
                "--label",
                "io.sparkrun.flare.base=" + stage_settings.get("base_identity", stage_settings["base_image"]),
            ]
        try:
            description = (
                "Augmenting the serving image (helper/notices only)"
                if stage_settings.get("base_image") and settings.get("kind", "serve") == "serve"
                else "Building the Flare image"
            )
            progress("image_build", description + "; full log: " + str(log_path))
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
                raise CompilationError(f"docker build failed; log: {log_path}\n{tail}")
            row = inspect(temporary_tag)
            if row is None:
                raise RuntimeError("Docker build did not produce an image")
            verify(row, settings, label)
            if settings.get("kind", "serve") == "serve" and stage_settings.get("base_identity"):
                if serving_binary_digest(stage_settings["base_identity"]) != serving_binary_digest(row["Id"]):
                    raise RuntimeError("serving augmentation changed the serving executable; refusing to cache the image")
                progress("serving_preserved", "Serving executable SHA-256 matches the base; helper/notices augmentation verified")
            progress("image_verify", "Flare image built and verified; publishing its local cache tag")
            command(["docker", "image", "tag", row["Id"], settings["image"]])
        finally:
            subprocess.run(["docker", "image", "rm", temporary_tag], capture_output=True, stdin=subprocess.DEVNULL)
    return row, log_path


if __name__ == "__main__":
    try:
        print(json.dumps(build(json.loads(sys.argv[1]))))
    except Exception as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
