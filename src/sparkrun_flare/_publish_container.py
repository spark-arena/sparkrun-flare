"""CPU-only signing/publication, invoked with credentials on private stdin."""

import base64
import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def manifest(directory):
    result = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError("publication contains a symlink or special file")
        if not path.is_file() or path.name == "sparkrun-manifest.json":
            continue
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        result[str(path.relative_to(directory))] = {"size": path.stat().st_size, "sha256": digest.hexdigest()}
    return result


def verify(source, profile, world, primary="model.safetensors"):
    plans = []
    for rank in range(world):
        result = subprocess.run(
            ["sparkrun-flare-core", "verify", str(source / primary), str(profile), str(world), str(rank)],
            capture_output=True,
            timeout=86400,
        )
        if result.returncode:
            raise RuntimeError("publication verification failed: " + result.stderr.decode(errors="replace")[-8192:])
        plans.append(json.loads(result.stdout))
    if len({(p["core_id"], p["envelope_sha256"]) for p in plans}) != 1:
        raise ValueError("publication rank identities differ")
    return plans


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
    source_plans = verify(source, profile_path, settings["world"], settings.get("primary", "model.safetensors"))
    fingerprint = hashlib.sha256(publisher.public_key).hexdigest()
    identity = {
        "source_profile": source_profile,
        "provenance": settings.get("provenance"),
        "repo": settings["repo"],
        "fingerprint": fingerprint,
        "source_manifest": manifest(source),
        "name": settings["name"],
        "namespace": settings["namespace"],
        "world": settings["world"],
    }
    identifier = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:32]
    directory = Path(settings["staging_root"])
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / identifier
    with (directory / (identifier + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if output.exists():
            if json.loads((output / "sparkrun-manifest.json").read_text()) != manifest(output):
                raise ValueError("staged publication integrity mismatch")
            plans = verify(output, output / "publisher.json", settings["world"])
        else:
            with tempfile.TemporaryDirectory(prefix=".publication-", dir=directory) as temporary:
                temporary = Path(temporary)
                bundle = temporary / "core"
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
                (bundle / "LICENSE.model.md").write_text(
                    "Checkpoint license: " + license["name"] + "\n\n" + (license.get("link") or "") + "\n"
                )
                (bundle / "README.md").write_text(
                    "# Prepared Flare core\n\nCheckpoint license: "
                    + license["name"]
                    + "\n\nSee `sparkrun-artifact.json` for signed selection and preparation provenance, "
                    "`publisher.json` for the public signer, and `sparkrun-manifest.json` for every file checksum.\n"
                )
                (bundle / "sparkrun-manifest.json").write_text(json.dumps(manifest(bundle), sort_keys=True, indent=2) + "\n")
                libc = ctypes.CDLL(None, use_errno=True)
                rename = libc.renameat2
                rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
                if rename(-100, os.fsencode(bundle), -100, os.fsencode(output), 1):
                    error = ctypes.get_errno()
                    raise OSError(error, os.strerror(error))
    return output, fingerprint


def upload(directory, settings):
    from huggingface_hub import HfApi, CommitOperationAdd
    from huggingface_hub.errors import HfHubHTTPError

    api = HfApi(token=settings.get("hf_token") or False)
    try:
        parent = api.model_info(settings["repo"]).sha
    except HfHubHTTPError as error:
        if getattr(error.response, "status_code", None) != 404 or not settings.get("create_repo"):
            raise
        api.create_repo(settings["repo"], private=True, repo_type="model", exist_ok=False)
        parent = api.model_info(settings["repo"]).sha
    expected = json.loads((directory / "sparkrun-manifest.json").read_text())
    if expected != manifest(directory):
        raise ValueError("publication changed before upload")
    names = sorted([*expected, "sparkrun-manifest.json"])
    operations = [CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(directory / name)) for name in names]
    # LFS/Xet blobs can resume/deduplicate before any repository files change.
    # A single parent-guarded commit makes the complete publication visible.
    api.preupload_lfs_files(settings["repo"], operations, repo_type="model")
    commit = api.create_commit(
        settings["repo"], operations=operations, repo_type="model", parent_commit=parent, commit_message="Publish verified Flare core"
    )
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
    try:
        print(json.dumps(publish(json.load(sys.stdin))))
    except Exception as error:
        # Never print SDK exceptions/request payloads: stdin contains credentials.
        print(
            "Flare publication failed (" + type(error).__name__ + "). No signing keys were written to the bundle; "
            "the staged publication can be retried after correcting the source, key or HF access.",
            file=sys.stderr,
        )
        sys.exit(1)
