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


@pytest.mark.parametrize("normal_cached,legacy_cached", [(True, False), (True, True), (False, True), (False, False)])
def test_existing_hf_and_legacy_checkpoints_are_used_without_seeding(monkeypatch, tmp_path, capsys, normal_cached, legacy_cached):
    normal, legacy = tmp_path / "hf" / "hub", tmp_path / "old-private-hub"
    relative = "models--org--model/snapshots/revision"
    for cache, complete in ((normal, normal_cached), (legacy, legacy_cached)):
        (cache / relative).mkdir(parents=True)
        if complete:
            (cache / relative / "config.json").write_text("{}")
            (cache / relative / "weights").write_bytes(b"source")
    fetched, verified = [], []
    model = SimpleNamespace(
        cached=lambda cache: (cache / relative / "weights").is_file(),
        snapshot=lambda cache: cache / relative,
        verify=lambda cache: verified.append(cache),
    )

    def fetch(selected, cache, *, progress_bars):
        fetched.append(cache)
        (cache / relative / "weights").write_bytes(b"downloaded")

    config = ModuleType("ignition.cli.config")
    config.Configuration = SimpleNamespace(load=lambda path: SimpleNamespace(directory=lambda key: normal))
    preparation = ModuleType("ignition.cli.preparation")
    preparation.fetch = fetch
    recipes = ModuleType("hyperflare_recipes.recipes")
    recipes.resolve = lambda source, cache: model
    for module in (config, preparation, recipes):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    selected = legacy if legacy_cached and not normal_cached else normal
    assert ensure_checkpoint("config.toml", "org/model@revision", {"legacy_cache": str(legacy)}) == selected / relative
    assert fetched == ([] if normal_cached or legacy_cached else [normal])
    assert verified == [selected]
    assert (selected / relative / "weights").stat().st_nlink == 1
    output = capsys.readouterr()
    assert "Checkpoint cache: " + ("legacy" if selected == legacy else "normal") in output.out
    assert "checkpoint_verify" in output.err
    assert ("checkpoint_download" in output.err) == (not normal_cached and not legacy_cached)
