"""Check the preparation-image checkpoint bootstrap against the upstream API contract."""

import sys
from types import ModuleType, SimpleNamespace

import pytest

from sparkrun_flare._checkpoint import ensure_checkpoint


@pytest.mark.parametrize("cached,incomplete", [(False, False), (True, False), (False, True)])
def test_checkpoint_is_fetched_and_verified_once(monkeypatch, tmp_path, cached, incomplete):
    events = []
    state = {"cached": cached}
    model = SimpleNamespace(
        cached=lambda cache: state["cached"],
        snapshot=lambda cache: cache / "snapshot",
        verify=lambda cache: events.append(("verify", cache)),
    )

    def resolve(source, cache):
        assert source == "org/model@revision" and cache == tmp_path
        return model

    def fetch(selected, cache, *, progress_bars):
        assert selected is model and cache == tmp_path and progress_bars is False
        events.append(("fetch", cache))
        state["cached"] = not incomplete

    config = ModuleType("ignition.cli.config")
    config.Configuration = SimpleNamespace(load=lambda path: SimpleNamespace(directory=lambda key: tmp_path))
    preparation = ModuleType("ignition.cli.preparation")
    preparation.fetch = fetch
    recipes = ModuleType("hyperflare_recipes.recipes")
    recipes.resolve = resolve
    for module in (config, preparation, recipes):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    if incomplete:
        with pytest.raises(RuntimeError, match="incomplete"):
            ensure_checkpoint("config.toml", "org/model@revision")
        assert events == [("fetch", tmp_path)]
    else:
        ensure_checkpoint("config.toml", "org/model@revision")
        assert events == ([] if cached else [("fetch", tmp_path)]) + [("verify", tmp_path)]
