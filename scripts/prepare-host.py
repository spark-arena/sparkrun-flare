#!/usr/bin/env python3
"""Resolve an explicit Sparkrun checkout or refresh the managed branch clone."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

REPOSITORY = "https://github.com/spark-arena/sparkrun.git"


def git(*args: str, timeout: int = 120) -> str:
    result = subprocess.run(["git", *args], capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "Git command failed: " + " ".join(args))
    return result.stdout.strip()


def prepare_host(project: Path, *, checkout: str = "", branch: str = "develop-next", repository: str = REPOSITORY) -> Path:
    if checkout:
        selected = Path(checkout).expanduser().resolve()
        if not selected.is_dir():
            raise ValueError("SPARKRUN_CHECKOUT is not a directory: " + str(selected))
        print("Using explicit Sparkrun checkout: " + str(selected), file=sys.stderr)
        return selected

    # Use a full ref to validate literally, without Git's @{-n} shorthand.
    if not branch or branch.startswith("-"):
        raise ValueError("Invalid SPARKRUN_BRANCH: " + branch)
    try:
        git("check-ref-format", "refs/heads/" + branch)
    except RuntimeError as exc:
        raise ValueError("Invalid SPARKRUN_BRANCH: " + branch) from exc

    selected = project.resolve() / ".dev" / "sparkrun"
    has_clone = (selected / ".git").is_dir()
    # Git can clone into an existing empty directory, including after a failed setup.
    if selected.is_symlink() or (selected.exists() and not has_clone and (not selected.is_dir() or any(selected.iterdir()))):
        raise ValueError("Managed host path must be a clone; use SPARKRUN_CHECKOUT for an existing worktree: " + str(selected))
    if has_clone:
        origin = git("-C", str(selected), "config", "--get", "remote.origin.url")
        if origin != repository:
            raise ValueError("Managed Sparkrun origin differs from " + repository + "; use SPARKRUN_CHECKOUT for another source")
        if git("-C", str(selected), "status", "--porcelain"):
            raise ValueError("Managed Sparkrun checkout has local changes; commit or move edits before refreshing: " + str(selected))
        print("Fetching Sparkrun branch " + branch + " ...", file=sys.stderr)
        # Fetch only the branch tip, even if the first clone tracked a different branch.
        git("-C", str(selected), "fetch", "--depth", "1", "--no-tags", "origin", "refs/heads/" + branch, timeout=600)
        git("-C", str(selected), "switch", "--detach", "FETCH_HEAD")
    else:
        selected.parent.mkdir(parents=True, exist_ok=True)
        print("Cloning Sparkrun branch " + branch + " ...", file=sys.stderr)
        git("clone", "--depth", "1", "--single-branch", "--branch", branch, "--", repository, str(selected), timeout=600)
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--checkout", default="")
    parser.add_argument("--branch", default="develop-next")
    args = parser.parse_args()
    try:
        selected = prepare_host(args.project, checkout=args.checkout, branch=args.branch)
    except (ValueError, RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
        parser.exit(1, "Cannot prepare Sparkrun: " + str(exc) + "\n")
    print(selected)


if __name__ == "__main__":
    main()
