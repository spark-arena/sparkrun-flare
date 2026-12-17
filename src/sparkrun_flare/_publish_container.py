"""CPU-only signing/publication, invoked with credentials on private stdin."""

import base64
import ctypes
import fcntl
import hashlib
import json
import os
import re
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
import time


_HASH_CHUNK_BYTES = 8 * 1024 * 1024
_CURRENT_STAGE = "publication_start"


def progress(stage, message, **fields):
    global _CURRENT_STAGE
    _CURRENT_STAGE = stage
    # Only explicit phase/counter fields cross the progress channel, never settings or SDK exceptions.
    print("SPARKRUN_FLARE_PROGRESS " + json.dumps({"stage": stage, "message": message, **fields}), file=sys.stderr, flush=True)


class _ByteProgress:
    def __init__(self, stage, message, total):
        self.stage, self.message, self.total = stage, message, total
        self.current, self.updated = 0, time.monotonic()
        self.report()

    def report(self):
        progress(self.stage, self.message, bytes=self.current, total=self.total)

    def advance(self, count):
        self.current += count
        now = time.monotonic()
        if now - self.updated >= 10:
            self.report()
            self.updated = now

    def finish(self):
        self.report()


def manifest(directory, *, message="Hashing publication files"):
    paths = []
    for path in sorted(directory.rglob("*")):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError("publication contains a symlink or special file")
        if path.is_file() and path.name != "sparkrun-manifest.json":
            paths.append(path)
    counter = _ByteProgress("publication_hash", message, sum(path.stat().st_size for path in paths))
    result = {}
    for path in paths:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(_HASH_CHUNK_BYTES), b""):
                digest.update(chunk)
                counter.advance(len(chunk))
        result[str(path.relative_to(directory))] = {"size": path.stat().st_size, "sha256": digest.hexdigest()}
    counter.finish()
    return result


def verify(source, profile, world, primary="model.safetensors"):
    plans = []
    worlds = sorted(set(world if isinstance(world, list) else [world]))
    for tp in worlds:
        for rank in range(tp):
            progress("publication_verify", f"Verifying signed TP{tp} rank {rank}")
            result = subprocess.run(
                ["sparkrun-flare-core", "verify", str(source / primary), str(profile), str(tp), str(rank)],
                capture_output=True, timeout=86400,
            )
            if result.returncode:
                raise RuntimeError("publication verification failed: " + result.stderr.decode(errors="replace")[-8192:])
            value = json.loads(result.stdout)
            plans.append(value)
            progress("publication_verify", f"Verified signed TP{tp} rank {rank}")
            for size in value.get("tensor_parallel_sizes", []):
                if size not in worlds:
                    worlds.append(size)
    if len({(p["core_id"], p["envelope_sha256"]) for p in plans}) != 1:
        raise ValueError("publication rank identities differ")
    return plans


def copy_documents(source, bundle):
    """Preserve supplied publication documents independently of native payload promotion."""
    for name in ("README.md", "LICENSE.model.md", "THIRD_PARTY_NOTICES.md", "qualification.json", "third-party-notices.tar.gz"):
        path = source / name
        if path.is_file():
            shutil.copyfile(path, bundle / name)
    for name in ("licenses", "notices", "docs"):
        path = source / name
        if path.is_dir():
            shutil.copytree(path, bundle / name, dirs_exist_ok=True)


def default_model_card(source, profile, plans, license, primary="model.safetensors"):
    selected = plans[0]["tensor_parallel"]
    inspected = subprocess.run([
        "flare", "inspect", str(source / primary), "--core-cache", "/tmp/publication-inspection",
        "--publisher-keys", str(profile), "--tensor-parallel", str(selected), "--all", "--json",
    ], capture_output=True, timeout=300)
    if inspected.returncode:
        raise ValueError("cannot inspect signed checkpoint metadata for the default model card")
    inspection = json.loads(inspected.stdout)
    if (inspection.get("core") or {}).get("signatures_verified") is not True:
        raise ValueError("default model card requires authenticated checkpoint metadata")
    checkpoint = (inspection.get("preparation") or {}).get("checkpoint_repository")
    identifier = license["name"].strip().lower()
    known = {"mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "cc-by-4.0", "cc-by-sa-4.0", "cc0-1.0"}
    metadata = {"license": identifier if identifier in known else "other"}
    if metadata["license"] == "other":
        metadata.update(license_name=license["name"], license_link=license.get("link") or "")
    # Never mistake a local checkpoint path or the destination repository for the base model.
    if isinstance(checkpoint, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", checkpoint):
        metadata.update(base_model=checkpoint, base_model_relation="quantized")
    metadata.update(pipeline_tag="text-generation", tags=["flare"])
    if any(str(plan.get("hardware", "")).lower() == "gb10" for plan in plans):
        metadata["tags"].append("gb10")
    frontmatter = "---\n" + "".join(key + ": " + json.dumps(value) + "\n" for key, value in metadata.items()) + "---\n\n"
    return (frontmatter + "# Prepared Flare core\n\nCheckpoint license: " + license["name"]
            + "\n\nSee `sparkrun-artifact.json` for signed selection and preparation provenance, "
            "`publisher.json` for the public signer, and `sparkrun-manifest.json` for every file checksum.\n")


def failure_details(error, settings):
    """Only sanitized response details, never request headers, URLs, SDK reprs, or settings."""
    response = getattr(error, "response", None)
    status = getattr(response, "status_code", None)
    if not isinstance(status, int) or not 400 <= status <= 599:
        return ""
    message = ""
    try:
        data = response.json()
        if isinstance(data, dict):
            for field in ("error", "message", "detail"):
                if isinstance(data.get(field), str):
                    message = data[field]
                    break
    except (ValueError, TypeError, AttributeError):
        pass
    if not message and isinstance(getattr(error, "server_message", None), str):
        message = error.server_message
    for field in ("hf_token", "key", "password"):
        secret = settings.get(field)
        if isinstance(secret, str) and secret:
            message = message.replace(secret, "[REDACTED]")
    message = re.sub(r"https?://[^\s]+", "[URL]", message)
    message = re.sub(r"hf_[A-Za-z0-9]+", "[REDACTED]", message)
    message = re.sub(r"(?i)bearer\s+[^\s,;]+", "Bearer [REDACTED]", message)
    message = re.sub(r"[\x00-\x1f\x7f]", " ", message).strip()[:2000]
    return "HTTP " + str(status) + (": " + message if message else "")


def stage(settings):
    from cryptography.hazmat.primitives.serialization import load_pem_private_key
    from ignition.preparation.protection import Publisher
    from ignition.preparation.core_snapshot import payload_promote

    key = load_pem_private_key(
        base64.b64decode(settings["key"]), password=base64.b64decode(settings["password"]) if settings.get("password") else None
    )
    publisher = Publisher(key, settings["namespace"], "https://huggingface.co/" + settings["repo"])
    profile = [{"name": settings["name"], "namespace": publisher.namespace, "public_key": list(publisher.public_key), "development": False}]
    source = Path(settings["source"])
    profile_path = Path(settings.get("profile", source / "publisher.json"))
    source_profile = json.loads(profile_path.read_text())
    if not isinstance(source_profile, list) or len(source_profile) != 1:
        raise ValueError("publication requires exactly one source public signing profile")
    fingerprint = hashlib.sha256(publisher.public_key).hexdigest()
    if settings.get("expected_fingerprint") and fingerprint != settings["expected_fingerprint"]:
        raise ValueError("signing key differs from the recipe's expected publisher fingerprint")
    declared = settings.get("provenance") or {}
    if not declared and (source / "sparkrun-artifact.json").is_file():
        declared = json.loads((source / "sparkrun-artifact.json").read_text())
    membership = declared.get("combined")
    if not membership and isinstance(declared.get("source"), dict):
        membership = declared["source"].get("combined")
    if membership:
        settings = {**settings, "world": membership["tensor_parallel_sizes"]}
    progress("publication_source", "Checking the existing source core")
    source_plans = verify(source, profile_path, settings["world"], settings.get("primary", "model.safetensors"))
    # A complete bundle already signed by this production identity needs no
    # promotion. Verify its full inventory and preserve its exact bytes/docs.
    if source_profile == profile and (source / "sparkrun-manifest.json").is_file():
        provenance = json.loads((source / "sparkrun-artifact.json").read_text())
        if (provenance.get("repository") == settings["repo"]
                and all(p.get("official_source") == publisher.official_source for p in source_plans)):
            if json.loads((source / "sparkrun-manifest.json").read_text()) != manifest(source, message="Checking existing signed publication"):
                raise ValueError("source publication integrity mismatch")
            if not (source_plans[0].get("license") or {}).get("name"):
                raise ValueError("signed core has no checkpoint license")
            return source, fingerprint
    identity = {
        "source_profile": source_profile,
        "provenance": settings.get("provenance"),
        "repo": settings["repo"],
        "fingerprint": fingerprint,
        "source_manifest": manifest(source, message="Hashing source core before signing"),
        "name": settings["name"],
        "namespace": settings["namespace"],
        "world": settings["world"],
    }
    identifier = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:32]
    directory = Path(settings["staging_root"])
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / identifier
    with (directory / (identifier + ".lock")).open("a") as lock:
        progress("publication_lock", "Waiting for the publication staging lock")
        fcntl.flock(lock, fcntl.LOCK_EX)
        if output.exists():
            if json.loads((output / "sparkrun-manifest.json").read_text()) != manifest(output, message="Checking cached signed publication"):
                raise ValueError("staged publication integrity mismatch")
            plans = verify(output, output / "publisher.json", settings["world"])
        else:
            with tempfile.TemporaryDirectory(prefix=".publication-", dir=directory) as temporary:
                temporary = Path(temporary)
                bundle = temporary / "core"
                progress("publication_sign", "Signing the local publication")
                payload_promote(
                    source / settings.get("primary", "model.safetensors"),
                    bundle,
                    publisher=publisher,
                    profiles=source_profile,
                    accepted=source_profile[0]["namespace"],
                    target_accepted=publisher.namespace,
                    target_publisher={"namespace": publisher.namespace, "official_source": publisher.official_source, "development": False},
                )
                (bundle / "publisher.json").write_text(json.dumps(profile, sort_keys=True, indent=2) + "\n")
                plans = verify(bundle, bundle / "publisher.json", settings["world"])
                license = plans[0].get("license") or {}
                if not license.get("name"):
                    raise ValueError("signed core has no checkpoint license; export it with the correct license before publishing")
                if license != (source_plans[0].get("license") or {}):
                    raise ValueError("publication changed the signed checkpoint license")
                provenance = {
                    "version": 1,
                    "repository": settings["repo"],
                    "publisher_fingerprint": fingerprint,
                    "license": license,
                    "source": settings.get("provenance") or json.loads((source / "sparkrun-artifact.json").read_text()),
                    "selection": plans,
                }
                (bundle / "sparkrun-artifact.json").write_text(json.dumps(provenance, sort_keys=True, indent=2) + "\n")
                copy_documents(source, bundle)
                if not (bundle / "LICENSE.model.md").exists():
                    (bundle / "LICENSE.model.md").write_text(
                        "Checkpoint license: " + license["name"] + "\n\n" + (license.get("link") or "") + "\n"
                    )
                if not (bundle / "README.md").exists():
                    (bundle / "README.md").write_text(default_model_card(
                        bundle, bundle / "publisher.json", plans, license,
                    ))
                (bundle / "sparkrun-manifest.json").write_text(json.dumps(manifest(bundle, message="Hashing signed publication"), sort_keys=True, indent=2) + "\n")
                libc = ctypes.CDLL(None, use_errno=True)
                rename = libc.renameat2
                rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
                if rename(-100, os.fsencode(bundle), -100, os.fsencode(output), 1):
                    error = ctypes.get_errno()
                    raise OSError(error, os.strerror(error))
    progress("publication_ready", "Signed publication is ready for upload")
    return output, fingerprint


def upload(directory, settings):
    from huggingface_hub import HfApi, CommitOperationAdd
    from huggingface_hub.errors import HfHubHTTPError

    progress("publication_repository", "Checking the Hugging Face destination repository")
    api = HfApi(token=settings.get("hf_token") or False)
    try:
        parent = api.model_info(settings["repo"]).sha
    except HfHubHTTPError as error:
        if getattr(error.response, "status_code", None) != 404 or not settings.get("create_repo"):
            raise
        progress("publication_repository", "Creating the private Hugging Face repository")
        api.create_repo(settings["repo"], private=True, repo_type="model", exist_ok=False)
        parent = api.model_info(settings["repo"]).sha
    expected = json.loads((directory / "sparkrun-manifest.json").read_text())
    if expected != manifest(directory, message="Checking publication before upload"):
        raise ValueError("publication changed before upload")
    names = sorted([*expected, "sparkrun-manifest.json"])
    counter = _ByteProgress("publication_upload_metadata", "Preparing Hugging Face upload metadata",
                            sum((directory / name).stat().st_size for name in names))
    operations = []
    for name in names:
        operations.append(CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(directory / name)))
        counter.advance((directory / name).stat().st_size)
    counter.finish()
    # LFS/Xet blobs can resume/deduplicate before any repository files change.
    # A single parent-guarded commit makes the complete publication visible.
    progress("publication_upload", "Uploading or reusing model blobs on Hugging Face")
    api.preupload_lfs_files(settings["repo"], operations, repo_type="model")
    progress("publication_commit", "Blob upload complete; committing the complete repository snapshot")
    commit = api.create_commit(
        settings["repo"], operations=operations, repo_type="model", parent_commit=parent, commit_message="Publish verified Flare core"
    )
    progress("publication_complete", "Hugging Face publication complete")
    return commit.oid


def publish(settings):
    directory, fingerprint = stage(settings)
    revision = upload(directory, settings)
    return {
        "repository": settings["repo"],
        "revision": revision,
        "path": str(directory),
        "download": {
            "repository": settings["repo"],
            "revision": revision,
            "publisher_namespace": settings["namespace"],
            "publisher_fingerprint": fingerprint,
        },
    }


if __name__ == "__main__":
    settings = {}
    try:
        settings = json.load(sys.stdin)
        print(json.dumps(publish(settings)))
    except Exception as error:
        detail = failure_details(error, settings)
        print(
            "Flare publication failed (" + type(error).__name__ + ", " + _CURRENT_STAGE + "). "
            + (detail + ". " if detail else "")
            + "No signing keys were written to the bundle; the staged publication can be retried after "
            "correcting the source, key or HF access.",
            file=sys.stderr,
        )
        sys.exit(1)
