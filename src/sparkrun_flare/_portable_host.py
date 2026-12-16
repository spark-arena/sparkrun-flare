"""Build a portable bundle from native-verified files, without downloading/capturing."""

import ctypes
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tempfile


def publish_directory(source, target):
    libc = ctypes.CDLL(None, use_errno=True)
    rename = libc.renameat2
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(source), -100, os.fsencode(target), 1):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(target))


def manifest(directory):
    result = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError("bundle contains a symlink or special file")
        if not path.is_file() or path.name == "sparkrun-manifest.json":
            continue
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        result[str(path.relative_to(directory))] = {"size": path.stat().st_size, "sha256": digest.hexdigest()}
    return result


def bundle(settings):
    source, target = Path(settings["source"]), Path(settings["output"])
    if not source.is_absolute() or not source.is_file() or source.is_symlink():
        raise ValueError("core primary must be an absolute regular file")
    if not target.is_absolute() or ".." in target.parts or target.exists() or target.is_symlink():
        raise ValueError("bundle output must be a new absolute directory")
    if target.resolve().is_relative_to(source.parent.resolve()):
        raise ValueError("bundle output must be outside the source package")
    profiles = []
    for filename in settings["profiles"]:
        value = json.loads(Path(filename).read_text())
        if not isinstance(value, list):
            raise ValueError("publisher profile must be a list")
        profiles.extend(value)
    if not profiles:
        raise ValueError("existing public verification profiles are required")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".flare-bundle-", dir=target.parent) as temporary:
        temporary = Path(temporary)
        profile = temporary / "publisher.json"
        profile.write_text(json.dumps(profiles))

        def verify(primary, selected_profile):
            plans = []
            worlds = sorted(set(settings.get("tensor_parallel_sizes", [settings["world"]])))
            for tp in worlds:
                for rank in range(tp):
                    command = [
                        "docker",
                        "run",
                        "--rm",
                        "--network",
                        "none",
                        "--user",
                        f"{os.getuid()}:{os.getgid()}",
                        "--mount",
                        f"type=bind,src={source.parent},dst={source.parent},readonly",
                        "--mount",
                        f"type=bind,src={temporary},dst={temporary},readonly",
                        "--mount",
                        "type=bind,src=/etc/passwd,dst=/etc/passwd,readonly",
                        "--entrypoint",
                        "sparkrun-flare-core",
                        settings["image"],
                        "verify",
                        str(primary),
                        str(selected_profile),
                        str(tp),
                        str(rank),
                    ]
                    result = subprocess.run(command, capture_output=True, timeout=settings.get("timeout", 14400))
                    if result.returncode:
                        raise RuntimeError("existing core verification failed: " + result.stderr.decode(errors="replace")[-8192:])
                    value = json.loads(result.stdout)
                    plans.append(value)
                    for size in value.get("tensor_parallel_sizes", []):
                        if size not in worlds:
                            worlds.append(size)
            return plans

        plans = verify(source, profile)
        if len({(p["core_id"], p["envelope_sha256"]) for p in plans}) != 1:
            raise ValueError("existing core rank identities differ")
        names = set().union(*(set(plan["files"]) for plan in plans))
        stage = temporary / "bundle"
        stage.mkdir()
        for name in names:
            relative = PurePosixPath(name)
            if relative.is_absolute() or ".." in relative.parts or str(relative) != name:
                raise ValueError("unsafe companion filename")
            original = source.parent / name
            if original.is_symlink() or not original.resolve().is_relative_to(source.parent.resolve()) or not original.is_file():
                raise ValueError("core companion is not a contained regular file")
            destination = stage / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, destination)
        shutil.copyfile(source, stage / "model.safetensors")
        shutil.copyfile(profile, stage / "publisher.json")
        verify(stage / "model.safetensors", stage / "publisher.json")
        provenance = {"version": 1, "world": settings["world"], "selection": plans, "source": settings.get("provenance", {})}
        (stage / "sparkrun-artifact.json").write_text(json.dumps(provenance, sort_keys=True, indent=2) + "\n")
        files = manifest(stage)
        (stage / "sparkrun-manifest.json").write_text(json.dumps(files, sort_keys=True, indent=2) + "\n")
        publish_directory(stage, target)
    return {"path": str(target), "manifest": files, "world": settings["world"]}


if __name__ == "__main__":
    try:
        print(json.dumps(bundle(json.load(sys.stdin))))
    except Exception as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
