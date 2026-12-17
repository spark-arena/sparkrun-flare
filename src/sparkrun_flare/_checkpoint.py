"""Resolve and download the source checkpoint inside the preparation image."""

import json
from pathlib import Path
import shutil
import sys
import tempfile


def merge_config(original, overrides):
    """Recursively merge config objects; arrays and scalars replace a value."""
    result = dict(original) if isinstance(original, dict) else {}
    for key, value in overrides.items():
        result[key] = merge_config(result.get(key, {}), value) if isinstance(value, dict) else value
    return result


def derive_checkpoint(snapshot, target, overrides, source):
    """Reference cached weights without retaining their bytes after cache deletion."""
    snapshot, target = Path(snapshot), Path(target)
    config = merge_config(json.loads((snapshot / "config.json").read_text()), overrides)
    receipt = {"source": source, "overrides": overrides, "config": config}
    if target.exists() or target.is_symlink():
        if target.is_symlink() or not target.is_dir():
            raise RuntimeError("derived checkpoint target must be a real directory")
        if json.loads((target / ".sparkrun-checkpoint.json").read_text()) != receipt:
            raise RuntimeError("derived checkpoint identity changed; use a new artifact")
        if json.loads((target / "config.json").read_text()) != config:
            raise RuntimeError("derived checkpoint config changed; use a new artifact")
        return target
    target.parent.mkdir(parents=True, exist_ok=True)

    def link(original, destination):
        # HF snapshots contain symlinks to blobs; link the immutable blob itself.
        original = Path(original).resolve(strict=True)
        if not original.is_file():
            raise RuntimeError("checkpoint contains a non-regular file")
        Path(destination).symlink_to(original)

    with tempfile.TemporaryDirectory(prefix=".checkpoint-", dir=target.parent) as temporary:
        stage = Path(temporary) / "snapshot"
        shutil.copytree(
            snapshot,
            stage,
            copy_function=link,
            ignore=lambda directory, names: {"config.json", ".sparkrun-checkpoint.json"} if Path(directory) == snapshot else (),
        )
        (stage / "config.json").write_text(json.dumps(config, indent=2, allow_nan=False) + "\n")
        (stage / ".sparkrun-checkpoint.json").write_text(json.dumps(receipt, sort_keys=True, allow_nan=False) + "\n")
        # Managed preparation holds the host cache lease, so no competing writer
        # can publish this artifact while its checkpoint is being derived.
        stage.rename(target)
    return target


def progress(stage, message):
    print("SPARKRUN_FLARE_PROGRESS " + json.dumps({"stage": stage, "message": message}), file=sys.stderr, flush=True)


def ensure_checkpoint(config, source, options=None):
    from ignition.cli.config import Configuration
    from ignition.cli.preparation import fetch
    from hyperflare_recipes.recipes import resolve

    configuration = Configuration.load(config)
    cache = configuration.directory("hub_cache")
    options = options or {}
    legacy = Path(options["legacy_cache"]) if options.get("legacy_cache") else None
    # Third-party checkpoints need cached config metadata during resolution.
    # Prefer existing metadata over a network request, even during migration.
    repository, _, revision = source.partition("@")
    relative = Path("models--" + repository.replace("/", "--")) / "snapshots" / revision / "config.json"
    metadata_cache = legacy if legacy and not (cache / relative).is_file() and (legacy / relative.parent).is_dir() else cache
    progress("checkpoint_resolve", "Resolving the pinned source checkpoint")
    model = resolve(source, metadata_cache)
    if not model.cached(cache) and legacy and model.cached(legacy):
        cache = legacy
    print("Checkpoint cache: " + ("legacy" if cache == legacy else "normal"), flush=True)
    if not model.cached(cache):
        progress("checkpoint_download", "Downloading missing checkpoint files into the HF cache")
        fetch(model, cache, progress_bars=False)
    else:
        progress("checkpoint_cached", "Reusing cached source checkpoint")
    if not model.cached(cache):
        raise RuntimeError("downloaded checkpoint is incomplete")
    progress("checkpoint_verify", "Verifying the source checkpoint")
    model.verify(cache)
    snapshot = model.snapshot(cache)
    if options and options.get("target"):
        progress("checkpoint_derive", "Creating a temporary checkpoint configuration view")
        snapshot = derive_checkpoint(snapshot, options["target"], options["config"], source)
        # Resolve the directory through the selected recipe's metadata hook and
        # validate it before GPU capture or peer startup.
        resolve(str(snapshot), cache).verify(cache)
    print("Checkpoint ready: " + str(snapshot), flush=True)
    return snapshot


if __name__ == "__main__":
    ensure_checkpoint(sys.argv[1], sys.argv[2], json.loads(sys.argv[3]) if len(sys.argv) > 3 else None)
