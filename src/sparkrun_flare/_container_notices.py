"""Collect the actual image's notices and inventories; needs only Python's stdlib.

SPDX-License-Identifier: Apache-2.0
Copyright 2026 Spark Arena contributors
"""

import argparse
import importlib.util
import importlib.metadata
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
from urllib.parse import urlsplit, urlunsplit


def copy_file(source, target):
    if not source.is_file():
        raise ValueError("required license/notice file is missing: " + str(source))
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def native(source, output, *, sysroot=None, reuse_toolchain=False):
    """Include the upstream bundle and notices from the compiler actually used."""
    upstream = output / "flare"
    for name in ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md"):
        copy_file(source / name, upstream / name)
        copy_file(source / "sparkrun-container" / name, output / "sparkrun-flare" / name)
    copy_file(source / "sparkrun-container/build.json", output / "sparkrun-flare/build.json")
    for directory in ("helios/licenses", "third_party/rust"):
        origin = source / directory
        if not origin.is_dir() or not any(path.is_file() for path in origin.rglob("*")):
            raise ValueError("upstream notice bundle is missing: " + str(origin))
        destination = upstream / ("licenses" if directory == "helios/licenses" else directory)
        shutil.copytree(origin, destination, dirs_exist_ok=True)
    target = upstream / "third_party/rust-standard-library"
    version = subprocess.check_output(["rustc", "--version", "--verbose"], text=True)
    if reuse_toolchain:
        if not (target / "version.txt").is_file() or (target / "version.txt").read_text() != version:
            raise ValueError("derived preparation image's Rust toolchain does not match its inherited notices")
        if not any((target / name).is_file() for name in ("COPYRIGHT-library.html", "COPYRIGHT.html")):
            raise ValueError("derived preparation image has no inherited toolchain notices")
        return
    if sysroot is None:
        sysroot = Path(subprocess.check_output(["rustc", "--print", "sysroot"], text=True).strip())
    docs = sysroot / "share/doc/rust"
    copyrights = [docs / name for name in ("COPYRIGHT-library.html", "COPYRIGHT.html") if (docs / name).is_file()]
    if not copyrights:
        raise ValueError("Rust toolchain notices are missing; install the rust-docs component")
    for path in copyrights:
        copy_file(path, target / path.name)
    for name in ("LICENSE-APACHE", "LICENSE-MIT"):
        if (docs / name).is_file():
            copy_file(docs / name, target / name)
    (target / "version.txt").write_text(version)


def public_url(url):
    """Retain source provenance without credentials, query strings or fragments."""
    value = urlsplit(url)
    return urlunsplit((value.scheme, value.netloc.rsplit("@", 1)[-1], value.path, "", ""))


def python_packages(output, *, distributions=None):
    """Copy license files shipped by every installed distribution, not a static list."""
    rows, missing = [], []
    distributions = importlib.metadata.distributions() if distributions is None else distributions
    for distribution in sorted(distributions, key=lambda dist: dist.metadata["Name"].lower()):
        name, version = distribution.metadata["Name"], distribution.version
        slug = re.sub(r"[^A-Za-z0-9_.-]", "_", name + "-" + version)
        target = output / "python" / slug
        target.mkdir(parents=True, exist_ok=True)
        (target / "METADATA").write_text(distribution.read_text("METADATA") or "")
        copied = []
        for relative in distribution.files or ():
            path = PurePosixPath(str(relative))
            if path.is_absolute() or ".." in path.parts:
                continue
            if not (
                re.match(r"(?i)^(licen[cs]e|copying|notice|copyright)([._-]|$)", path.name)
                or any(part.lower() in {"license", "licenses", "license_files"} for part in path.parts[:-1])
            ):
                continue
            original = Path(distribution.locate_file(relative))
            if original.is_file():
                destination = target / path
                copy_file(original, destination)
                copied.append(str(destination.relative_to(output)))
        row = {
            "name": name,
            "version": version,
            "license_expression": distribution.metadata.get("License-Expression"),
            "license_declaration": distribution.metadata.get("License"),
            "license_files": sorted(copied),
        }
        if direct := distribution.read_text("direct_url.json"):
            direct = json.loads(direct)
            row["source"] = {"url": public_url(direct["url"]), **({"vcs_info": direct["vcs_info"]} if "vcs_info" in direct else {})}
        rows.append(row)
        if not copied:
            missing.append(name + "==" + version)
    (output / "python-packages.json").write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    if missing:
        raise ValueError(
            "installed packages have no bundled license texts; add reviewed supplements before publishing: " + ", ".join(missing)
        )
    return rows


def preparation(source, output, *, reuse_toolchain=False):
    native(source, output, reuse_toolchain=reuse_toolchain)
    target = output / "sparkrun-flare"
    for directory in ("preparation", "python", "cuda"):
        if (target / directory).exists():
            shutil.rmtree(target / directory)
    # The native CLI's checked-in inventory does not cover Heliopause's PyO3
    # extension. Regenerate the combined locked graph for this Linux target
    # with upstream's collector, including its embedded-code supplements.
    host = subprocess.check_output(["rustc", "-vV"], text=True)
    triple = next((line.removeprefix("host: ") for line in host.splitlines() if line.startswith("host: ")), None)
    if triple not in {"aarch64-unknown-linux-gnu", "x86_64-unknown-linux-gnu"}:
        raise ValueError("unsupported preparation compiler target: " + str(triple))
    spec = importlib.util.spec_from_file_location("upstream_container_licenses", source / "packaging/licenses.py")
    collector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(collector)
    collector.collect(target / "preparation/rust", targets=(triple,), manifests=("flare-cli/Cargo.toml", "heliopause/Cargo.toml"))
    recipes = source / "sparkrun-recipes"
    for name in ("LICENSE", "NOTICE"):
        copy_file(recipes / name, target / "preparation/recipes" / name)
    # Keep embedded third-party notices with their complete recipe source tree
    # in /opt/flare/sparkrun-recipes, and collect every license in the installed
    # Python environment (including its native extensions and NVIDIA wheels).
    for name, origin in (
        ("uv.lock", recipes / "uv.lock"),
        ("recipes-pyproject.toml", recipes / "pyproject.toml"),
        ("engine-pyproject.toml", source / "pyproject.toml"),
    ):
        copy_file(origin, target / "preparation" / name)
    python_packages(target)
    cuda = sorted(
        {
            path.resolve()
            for root in Path("/usr/local").glob("cuda*")
            if root.is_dir()
            for path in root.rglob("*")
            if path.is_file() and path.name.upper().startswith("EULA")
        }
    )
    if not cuda:
        raise ValueError("CUDA toolkit EULA was not found in the preparation image")
    for index, path in enumerate(cuda):
        copy_file(path, target / "cuda" / str(index) / path.name)
    (target / "cuda/sources.json").write_text(json.dumps([str(path) for path in cuda], indent=2) + "\n")
    if Path("/NGC-DL-CONTAINER-LICENSE").is_file():
        copy_file(Path("/NGC-DL-CONTAINER-LICENSE"), target / "cuda/NGC-DL-CONTAINER-LICENSE")
    (target / "system-packages.tsv").write_text(
        subprocess.check_output(["dpkg-query", "-W", "-f=${binary:Package}\t${Version}\n"], text=True)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("serve", "prepare"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reuse-toolchain-notices", action="store_true")
    args = parser.parse_args()
    (preparation if args.kind == "prepare" else native)(args.source, args.output, reuse_toolchain=args.reuse_toolchain_notices)


if __name__ == "__main__":
    main()
