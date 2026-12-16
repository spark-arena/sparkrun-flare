"""Standalone preparation helper executed on each host (Python 3.12+)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
import errno
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import stat
import subprocess
import sys
import tomllib


def preflight(settings):
    if sys.version_info < (3, 12) or platform.system() != "Linux":
        raise RuntimeError("preparation requires Linux and Python 3.12+")
    target = Path(settings["target"])
    if target.exists() or target.is_symlink():
        raise RuntimeError(f"output already exists: {target}; select a new immutable package directory")
    executables = (
        ("docker", "tar", "nvidia-smi") if settings.get("managed") else (settings["ignition"], settings["flare"], "tar", "nvidia-smi")
    )
    for executable in executables:
        if not shutil.which(executable):
            raise RuntimeError(f"required executable is unavailable: {executable}")
    jobs = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=20
    )
    if jobs.stdout.strip():
        raise RuntimeError("GPU compute processes are active; stop them before explicit preparation")
    if settings["config"] and not Path(settings["config"]).is_file():
        raise RuntimeError(f"Ignition config does not exist: {settings['config']}")
    device = subprocess.run(
        ["nvidia-smi", "--id=0", "--query-gpu=uuid", "--format=csv,noheader"], capture_output=True, text=True, check=True, timeout=20
    ).stdout.strip()
    if not device or "\n" in device:
        raise RuntimeError("cannot identify preparation GPU 0")
    result = {"architecture": platform.machine(), "gpu_uuid": device}
    if settings["world"] > 1:
        if platform.machine() != "aarch64":
            raise RuntimeError("multi-host Flare currently requires Linux aarch64 RoCE builds")
        config_path = Path(settings["config"] or "~/.config/flare/config.toml").expanduser()
        config = tomllib.loads(config_path.read_text()) if config_path.exists() else {}
        token_value = config.get("preparation", {}).get("checkpoint_token_file", "~/.config/flare/agent.token")
        token_path = config_path.parent / "agent.token" if settings.get("managed") else Path(token_value).expanduser()
        if token_path.stat().st_mode & 0o077:
            raise RuntimeError("Ignition checkpoint token must be private (mode 600)")
        token = token_path.read_bytes()
        if len(token) < 32:
            raise RuntimeError("Ignition checkpoint token must contain at least 32 random bytes")
        result["token_digest"] = hashlib.sha256(token).hexdigest()
    return result


def stage(settings):
    path = Path(settings["stage"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.mkdir(mode=0o700)
    if settings.get("rank", 0):
        (path / "package").mkdir()
    else:
        # Materialization creates its destination without overwriting.
        (path / "package" / settings["filename"]).parent.parent.mkdir(parents=True, exist_ok=True)


def run(settings):
    log = Path(settings["stage"]) / "prepare.log"
    stdout = Path(settings["stage"]) / "export.stdout"
    with log.open("xb") as output:
        if settings.get("export"):
            with stdout.open("xb") as exported:
                result = subprocess.run(settings["argv"], stdin=subprocess.DEVNULL, stdout=exported, stderr=output)
            with stdout.open("rb") as exported:
                shutil.copyfileobj(exported, output)
        else:
            result = subprocess.run(settings["argv"], stdin=subprocess.DEVNULL, stdout=output, stderr=output)
    if result.returncode:
        # Keep logs and partial files for diagnosis; never delete user outputs.
        with log.open("rb") as output:
            output.seek(max(0, log.stat().st_size - 8192))
            sys.stderr.buffer.write(output.read())
        raise RuntimeError(f"Ignition exited {result.returncode}; log: {log}")
    if settings.get("export"):
        # Ignition's export command prints the exact immutable entry it published.
        # Never select a moving cache default or search for the newest directory.
        entries = []
        prefix = "Exported core: " if settings.get("export_destination") else "Exported cache entry: "
        with stdout.open() as exported:
            for line in exported:
                if line.startswith(prefix):
                    entries.append(line.removeprefix(prefix).rstrip("\r\n"))
        if len(entries) != 1 or not Path(entries[0]).is_absolute():
            raise RuntimeError(f"Ignition did not report exactly one absolute exported cache entry; log: {log}")
        if settings.get("export_destination") and entries[0] != settings["export_destination"]:
            raise RuntimeError("Ignition reported a different group export destination")
        return {"cache_entry": entries[0]}


def materialize(settings):
    source = Path(settings["entry"])
    target = Path(settings["stage"]) / "package" / settings["filename"]
    if source.is_symlink() or not source.is_dir():
        raise RuntimeError("exported cache entry must be a real directory")

    def validate(directory, names):
        for name in names:
            mode = (Path(directory) / name).lstat().st_mode
            if not stat.S_ISDIR(mode) and not stat.S_ISREG(mode):
                raise RuntimeError("exported cache entry contains a symlink or special file")
        return ()

    def link_or_copy(original, destination):
        try:
            os.link(original, destination, follow_symlinks=False)
        except OSError as error:
            if error.errno != errno.EXDEV:
                raise
            shutil.copyfile(original, destination, follow_symlinks=False)

    # The published cache entry is immutable. Links preserve its signed bytes and
    # survive cache eviction. Cross-filesystem destinations need a complete copy.
    # A concurrent eviction during staging fails before publication.
    shutil.copytree(source, target.parent, copy_function=link_or_copy, symlinks=True, ignore=validate)
    primary = target.with_name("model.safetensors")
    if not primary.is_file() or primary.is_symlink():
        raise RuntimeError("exported cache entry has no model.safetensors")
    if primary != target:
        if target.exists() or target.is_symlink():
            raise RuntimeError(f"package primary already exists: {target}")
        primary.rename(target)


def manifest(settings):
    root = Path(settings["root"]) if "root" in settings else Path(settings["stage"]) / "package"
    paths = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise RuntimeError(f"package must be self-contained; external symlink: {path}")
        if path.name == ".sparkrun-flare.json" and path.parent == root:
            continue
        if path.is_file():
            paths.append(path)
        elif not path.is_dir():
            raise RuntimeError(f"unexpected package file type: {path}")

    def fingerprint(path):
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        return str(path.relative_to(root)), {"size": path.stat().st_size, "sha256": digest.hexdigest()}

    # Large cores contain independent immutable payload files. Bound parallel
    # reads to four files with 8 MiB chunks, preserving the receipt format.
    with ThreadPoolExecutor(max_workers=4) as pool:
        entries = dict(pool.map(fingerprint, paths))
    if settings["filename"] not in entries:
        raise RuntimeError("Ignition did not produce the requested primary file")
    return entries


def publish(settings):
    # Linux renameat2 avoids replacing even an empty destination created after
    # preflight. The stage lives beside the target, on the same filesystem.
    source = Path(settings["stage"]) / "package"
    target = Path(settings["target"])
    libc = ctypes.CDLL(None, use_errno=True)
    rename = libc.renameat2
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(source), -100, os.fsencode(target), 1):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(target))


RECEIPT = ".sparkrun-flare.json"


def config_digest(settings):
    path = Path(settings.get("config") or "~/.config/flare/config.toml").expanduser()
    if settings.get("config") and not path.is_file():
        raise RuntimeError(f"Ignition config does not exist: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def stamp(settings):
    receipt = {
        "format": 1,
        "fingerprint": settings["fingerprint"],
        "config_digest": config_digest(settings),
        "manifest": settings["manifest"],
    }
    path = Path(settings["stage"]) / "package" / RECEIPT
    with path.open("x") as output:
        json.dump(receipt, output, sort_keys=True)


def cached(settings):
    target = Path(settings["target"])
    if not target.exists() and not target.is_symlink():
        return False
    if target.is_symlink() or not target.is_dir():
        raise RuntimeError("package output must be a real directory")
    path = target / RECEIPT
    if path.is_symlink() or not path.is_file():
        raise RuntimeError("existing package has no preparation receipt; omit flare.prepare to serve it or choose a new directory")
    receipt = json.loads(path.read_text())
    if (
        receipt.get("format") != 1
        or receipt.get("fingerprint") != settings["fingerprint"]
        or receipt.get("config_digest") != config_digest(settings)
    ):
        raise RuntimeError("prepared package settings changed; choose a new immutable package directory")
    actual = manifest({**settings, "root": str(target)})
    if actual != receipt.get("manifest"):
        raise RuntimeError("prepared package integrity mismatch; choose a new immutable package directory")
    return actual


def main():
    settings = json.loads(sys.argv[2]) if len(sys.argv) > 2 else json.load(sys.stdin)
    operation = {
        "preflight": preflight,
        "stage": stage,
        "run": run,
        "materialize": materialize,
        "manifest": manifest,
        "publish": publish,
        "stamp": stamp,
        "cached": cached,
    }[sys.argv[1]]
    result = operation(settings)
    if result is not None:
        print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
