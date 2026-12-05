"""Resolve and download the source checkpoint inside the preparation image."""

import sys


def ensure_checkpoint(config, source):
    from ignition.cli.config import Configuration
    from ignition.cli.preparation import fetch
    from hyperflare_recipes.recipes import resolve

    configuration = Configuration.load(config)
    cache = configuration.directory("hub_cache")
    model = resolve(source, cache)
    if not model.cached(cache):
        fetch(model, cache, progress_bars=False)
    if not model.cached(cache):
        raise RuntimeError("downloaded checkpoint is incomplete")
    model.verify(cache)
    print("Checkpoint ready: " + str(model.snapshot(cache)), flush=True)


if __name__ == "__main__":
    ensure_checkpoint(*sys.argv[1:])
