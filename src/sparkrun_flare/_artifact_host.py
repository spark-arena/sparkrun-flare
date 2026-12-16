"""Private host-local records and portable exports for verified Flare cores."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile


def location(settings):
    root = Path(settings["root"])
    if not re.fullmatch(r"[0-9a-f]{32}", settings["intent"]):
        raise ValueError("invalid artifact intent")
    if root.is_symlink():
        raise ValueError("artifact root cannot be a symlink")
    return root, root / "records" / (settings["intent"] + ".json")


def read(settings):
    root, path = location(settings)
    if not path.exists():
        return None
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077 or info.st_size > 1024 * 1024:
        raise ValueError("artifact record must be a private owner-only regular file")
    value = json.loads(path.read_text())
    if value.get("version") != 1 or value.get("intent") != settings["intent"] or not re.fullmatch(r"[0-9a-f]{32}", value.get("key", "")):
        raise ValueError("invalid artifact record")
    for name in ("image", "preparation_image"):
        if not isinstance(value.get(name), str) or not value[name] or any(c in value[name] for c in "\n\r\x00"):
            raise ValueError("invalid recorded artifact image")
    if not (root / "packages" / value["key"] / ".sparkrun-flare.json").is_file():
        return None
    return value


def write(settings):
    root, path = location(settings)
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    if root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o077:
        raise ValueError("artifact root must be private and owned by the host user")
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, temporary = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "w") as output:
            os.fchmod(output.fileno(), 0o600)
            json.dump(settings["record"], output, sort_keys=True)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def check(settings):
    root, _ = location(settings)
    value = read(settings)
    if value is None:
        raise RuntimeError("recorded local artifact is missing")
    package = root / "packages" / value["key"]
    if package.is_symlink():
        raise RuntimeError("local artifact cannot be a symlink")
    receipt = json.loads((package / ".sparkrun-flare.json").read_text())
    expected = receipt.get("manifest", {})
    paths = []
    for path in sorted(package.rglob("*")):
        if path.is_symlink() or (not path.is_file() and not path.is_dir()):
            raise RuntimeError("local artifact contains a symlink or special file")
        if path.is_file() and path != package / ".sparkrun-flare.json":
            paths.append(path)

    def fingerprint(path):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        return str(path.relative_to(package)), {"size": path.stat().st_size, "sha256": digest.hexdigest()}

    # Match preparation's bounded file hashing without changing receipt bytes.
    with ThreadPoolExecutor(max_workers=4) as pool:
        actual = dict(pool.map(fingerprint, paths))
    if not expected or expected != actual:
        raise RuntimeError("local artifact integrity mismatch")
    return value


def workspace(settings):
    root, _ = location(settings)
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    if root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o077:
        raise ValueError("artifact root must be private and owned by the host user")
    directory = root / "publications"
    if directory.is_symlink():
        raise ValueError("publication workspace cannot be a symlink")
    directory.mkdir(exist_ok=True, mode=0o700)
    return str(directory)


def image(settings):
    result = subprocess.run(
        ["docker", "image", "inspect", "--format", '{{index .Config.Labels "io.sparkrun.flare.build"}}', settings["image"]],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    value = json.loads(result.stdout)
    return {key: value[key] for key in ("git_url", "git_revision", "recipes_git_url", "recipes_git_revision", "platform")}


if __name__ == "__main__":
    try:
        result = {"read": read, "write": write, "check": check, "image": image, "workspace": workspace}[sys.argv[1]](json.load(sys.stdin))
        print(json.dumps(result))
    except Exception as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
