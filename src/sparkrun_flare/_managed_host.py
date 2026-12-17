"""Host-side inventory and private state for managed preparation containers."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import socket
import subprocess
import sys
import tempfile


def write(path, contents, *, replace=False, mode=0o600):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if path.is_symlink():
        raise RuntimeError(f"managed file is a symlink: {path}")
    if path.exists():
        if path.read_bytes() == contents:
            return
        if not replace:
            raise RuntimeError(f"managed state changed: {path}; use a new package cache identity")
    fd, temporary = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as output:
            os.fchmod(output.fileno(), mode)
            output.write(contents)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def probe(settings):
    arch = {"aarch64": "arm64", "x86_64": "amd64"}.get(platform.machine())
    if platform.system() != "Linux" or arch is None:
        raise RuntimeError("Flare requires Linux ARM64 or AMD64 hosts")
    result = {"platform": "linux/" + arch, "root": str(Path.home() / ".cache/sparkrun/flare"), "uid": os.getuid(), "gid": os.getgid()}
    if settings.get("gpu"):
        gpu = subprocess.run(
            ["nvidia-smi", "--id=0", "--query-gpu=uuid,compute_cap", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
            timeout=20,
        ).stdout.strip()
        if not gpu or "\n" in gpu:
            raise RuntimeError("cannot identify preparation GPU 0")
        result["gpu"] = gpu
        result["rdma"] = Path("/dev/infiniband").is_dir()
    return result


def idle(settings):
    jobs = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    )
    if jobs.stdout.strip():
        raise RuntimeError("GPU compute processes are active; stop them before explicit preparation")
    return {"idle": True}


def seed(settings):
    root, key = Path(settings["root"]), settings["key"]
    if root.is_symlink():
        raise RuntimeError("managed root must not be a symlink")
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    if root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o077:
        raise RuntimeError("managed root must be owned by the SSH user and private (mode 700)")
    for name in ("home", "hub", "kernels", "exports", "packages", "public/" + key, "private/" + key):
        (root / name).mkdir(parents=True, exist_ok=True, mode=0o700)
    private = root / "private" / key
    write(private / "agent.token", settings["token"].encode(), replace=True)
    config = (
        '[paths]\nhub_cache = "/sparkrun-flare/hub"\nkernel_cache = "/sparkrun-flare/kernels"\n'
        'core_cache = "/sparkrun-flare/exports"\ncuda = "/usr/local/cuda"\n'
        f'[preparation]\ncheckpoint_token_file = "/sparkrun-flare/private/{key}/agent.token"\n'
    )
    write(private / "config.toml", config.encode())
    write(private / "seccomp.json", settings["seccomp"].encode(), replace=True)
    token = settings.get("hf_token")
    if token and any(c in token for c in "\n\r\x00"):
        raise ValueError("HF token contains an invalid control character")
    write(private / "hf.env", ("HF_TOKEN=" + token + "\n" if token else "").encode(), replace=True)


def trust(settings):
    profile = settings["profile"]
    if not isinstance(profile, list) or len(profile) != 1:
        raise ValueError("managed publisher profile must contain exactly one key")
    row = profile[0]
    if row.get("namespace") != "local-development" or row.get("development") is not True:
        raise ValueError("managed trust only accepts the locally generated development signer")
    key = bytes(row["public_key"])
    if len(key) != 32:
        raise ValueError("invalid Ed25519 public key")
    fingerprint = hashlib.sha256(key).hexdigest()
    directory = Path(settings["root"]) / "public" / settings["key"]
    write(directory / "publisher.json", (json.dumps(profile, sort_keys=True) + "\n").encode())
    store = (
        f'[[trusted]]\nfingerprint = "{fingerprint}"\nnamespace = "local-development"\n'
        f'public_key = "{key.hex()}"\nname = {json.dumps(row.get("name", "Local development signer"))}\nidentity = "profile"\n'
    )
    write(directory / "trust.toml", store.encode())
    return {"fingerprint": fingerprint}


def port(settings):
    requested = settings.get("port")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        try:
            server.bind((settings["address"], requested or 29630))
        except OSError:
            if requested:
                raise
            server.bind((settings["address"], 0))
        return server.getsockname()[1]


def checkpoint_cache(settings):
    hub = Path(settings["cache_dir"]).expanduser().resolve() / "hub"
    hub.mkdir(parents=True, exist_ok=True)
    return str(hub)


def scrub(settings):
    path = Path(settings["root"]) / "private" / settings["key"] / "hf.env"
    path.unlink(missing_ok=True)
    # The host cache lease excludes another managed capture using this view.
    # Remove only our marked view, never follow links into the source HF cache.
    key = settings["key"]
    if Path(key).name != key or key in {".", ".."}:
        raise ValueError("invalid checkpoint view key")
    view = Path(settings["root"]) / "checkpoints" / key
    if view.parent.is_symlink():
        return
    receipt = view / ".sparkrun-checkpoint.json"
    if (
        settings.get("cleanup_checkpoint", True)
        and view.is_dir()
        and not view.is_symlink()
        and receipt.is_file()
        and not receipt.is_symlink()
    ):
        metadata = json.loads(receipt.read_text())
        if isinstance(metadata, dict) and {"source", "overrides", "config"} <= metadata.keys():
            shutil.rmtree(view)


def lease(settings):
    root = Path(settings["root"])
    if root.is_symlink():
        raise RuntimeError("managed root must not be a symlink")
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (root / "preparation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print("ready", flush=True)
        sys.stdin.buffer.read()


if __name__ == "__main__":
    try:
        if sys.argv[1] == "lease":
            lease(json.loads(sys.argv[2]))
            sys.exit(0)
        operation = {
            "probe": probe,
            "idle": idle,
            "seed": seed,
            "trust": trust,
            "port": port,
            "scrub": scrub,
            "checkpoint_cache": checkpoint_cache,
        }[sys.argv[1]]
        result = operation(json.load(sys.stdin))
        print(json.dumps(result))
    except Exception as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
