"""Compatibility, fallback policy and lifecycle integration regressions."""

import hashlib
import json
from unittest.mock import Mock

import pytest
import yaml

from test_recipe import self_recipe as self_recipe, context
from test_plugin import cli_env as cli_env, cli, ROOT
from sparkrun_flare import artifacts, resolution
from sparkrun_flare.download import coordinates, source_key, PublishedUnavailable, PublishedNetworkFailure

DOWNLOAD = {"publisher_namespace": "fixture", "publisher_fingerprint": "a" * 64}


def hybrid(make, **prepare):
    return make(model="checkpoint/model", model_revision="b" * 40, flare={"download": DOWNLOAD, "prepare": prepare})


def test_shorthand_with_prepare_is_valid_and_uses_top_level(self_recipe):
    recipe = hybrid(self_recipe, checkpoint_config={"max_position_embeddings": 10000000})
    assert coordinates(recipe) == ("checkpoint/model", "b" * 40)
    assert "repository" not in recipe.to_dict()["flare"]["download"]
    assert recipe.to_dict()["flare"]["prepare"]["checkpoint_config"]["max_position_embeddings"] == 10000000
    assert artifacts.capture_context(context(recipe)).plan.recipe.model == "checkpoint/model"


def test_legacy_serialization_and_download_cache_key(self_recipe):
    recipe = self_recipe(model="published/core", model_revision="b" * 40, flare={"download": DOWNLOAD})
    normalized = recipe.plugin_item("flare")["download"]
    assert normalized == {**DOWNLOAD, "timeout": 14400, "max_workers": 4}
    assert source_key(recipe, 4) == hashlib.sha256(json.dumps(["published/core", "b" * 40, 4]).encode()).hexdigest()[:24]
    from sparkrun.plugins import Recipe
    from sparkrun.orchestration.job_metadata import derive_recipe_fingerprint

    restored = Recipe.from_dict(recipe.to_dict())
    assert derive_recipe_fingerprint(recipe) == derive_recipe_fingerprint(restored)


def test_explicit_download_keeps_checkpoint_and_served_name(self_recipe):
    recipe = self_recipe(
        model="checkpoint/source",
        model_revision="b" * 40,
        flare={"download": {**DOWNLOAD, "repository": "production/core", "revision": "c" * 40}, "prepare": {}},
    )
    selected = resolution.publication(context(recipe))
    assert selected.plan.recipe.model == "production/core"
    assert selected.plan.recipe.defaults["served_model_name"] == "checkpoint/source"
    assert recipe.model == "checkpoint/source"
    assert coordinates(recipe) == ("production/core", "c" * 40)


@pytest.mark.parametrize("extra", [{"repository": "org/core"}, {"revision": "main"}, {"repository": "org/core", "revision": "branch"}])
def test_download_coordinate_pair_validation(self_recipe, extra):
    with pytest.raises(Exception, match="together|commit SHA"):
        self_recipe(model="checkpoint/source", model_revision="b" * 40, flare={"download": {**DOWNLOAD, **extra}, "prepare": {}})


def test_main_is_allowed_only_for_explicit_download(self_recipe):
    recipe = self_recipe(
        model="checkpoint/source", flare={"download": {**DOWNLOAD, "repository": "production/core", "revision": "main"}, "prepare": {}}
    )
    assert coordinates(recipe) == ("production/core", "main")
    with pytest.raises(Exception, match="commit SHA"):
        self_recipe(model="production/core", model_revision="main", flare={"download": DOWNLOAD})


def test_published_success_never_captures(self_recipe, monkeypatch):
    from sparkrun_flare import download, recipe as module

    prepare = Mock(side_effect=AssertionError("must not capture"))
    monkeypatch.setattr(module, "prepare_managed", prepare)
    monkeypatch.setattr(download, "prepare_published", lambda *a: {"published": True})
    state = resolution.acquire(context(hybrid(self_recipe)), {}, "image", {})
    assert state["published"] and not prepare.called


@pytest.mark.parametrize(
    "failure",
    [
        RuntimeError("bad signature"),
        RuntimeError("consent denied"),
        RuntimeError("HF authorization denied"),
        PublishedNetworkFailure("network down"),
    ],
)
def test_failures_never_trigger_capture(self_recipe, monkeypatch, failure):
    from sparkrun_flare import download, recipe as module

    monkeypatch.setattr(download, "prepare_published", Mock(side_effect=failure))
    prepare = Mock(side_effect=AssertionError("must not capture"))
    monkeypatch.setattr(module, "prepare_managed", prepare)
    with pytest.raises(type(failure), match=str(failure)):
        resolution.acquire(context(hybrid(self_recipe)), {}, "image", {})
    assert not prepare.called


def test_missing_publication_reuses_local_without_preparation(self_recipe, monkeypatch):
    from sparkrun_flare import download, recipe as module

    monkeypatch.setattr(download, "prepare_published", Mock(side_effect=PublishedUnavailable("404")))
    monkeypatch.setattr(artifacts, "verify_local", lambda *a: {"managed": True})
    monkeypatch.setattr(module, "prepare_managed", Mock(side_effect=AssertionError("must not capture")))
    result = resolution.acquire(context(hybrid(self_recipe)), {}, "image", {}, cached={"key": "old"})
    assert result["managed"] and "download" not in result["runtime_recipe"].plugin_item("flare")


def test_missing_publication_captures_without_remote_signer_consent(self_recipe, monkeypatch):
    from sparkrun_flare import download, recipe as module, _compat

    monkeypatch.setattr(download, "prepare_published", Mock(side_effect=PublishedUnavailable("missing profile")))
    capture = Mock(return_value={"managed": True})
    monkeypatch.setattr(module, "prepare_managed", capture)
    trust = Mock()
    monkeypatch.setattr(_compat, "require_preparation_trust", trust)
    remember = Mock()
    monkeypatch.setattr(artifacts, "remember", remember)
    recipe = hybrid(self_recipe)
    recipe.defaults.update(dangerously_approve_key="a" * 64, dangerously_accept_publisher="fixture")
    resolution.acquire(context(recipe), {}, "serve", {})
    selected = capture.call_args.args[0]
    assert "download" not in selected.plan.recipe.plugin_item("flare")
    assert selected.plan.recipe.build_config_chain(selected.options.overrides).get("dangerously_accept_publisher") is None
    trust.assert_called_once()
    remember.assert_called_once()


def test_capacity_mismatch_is_unavailable_after_authenticated_plan(self_recipe):
    recipe = hybrid(self_recipe, checkpoint_config={"max_position_embeddings": 10000000}, prefill_chunk_size=2048)
    with pytest.raises(PublishedUnavailable, match="context"):
        resolution.require_capacity(recipe, [{"contract": {"max_sequence_tokens": 1048576, "prefill_chunk_size": 2048}}])
    resolution.require_capacity(recipe, [{"contract": {"max_sequence_tokens": 10000000, "prefill_chunk_size": 2048}}])


def test_local_record_is_selected_before_resolving_main(self_recipe, monkeypatch):
    from sparkrun_flare import recipe as module

    cached = {"source": {"git_revision": "c" * 40}, "image": "serve:old"}
    monkeypatch.setattr(artifacts, "lookup", lambda *a: cached)
    monkeypatch.setattr(module, "resolve_build_source", Mock(side_effect=AssertionError("moving main must not resolve")))
    ctx = context(self_recipe(model="checkpoint/source"))
    assert module._resolve_source(ctx, {"flare.hosts": {}})["_prefer_local"]


@pytest.mark.parametrize("command", ["prepare", "inspect", "export", "run", "publish", "ignition-bench"])
def test_real_lifecycle_cli_dry_runs(cli_env, tmp_path, command):
    args = ["flare", command, str(ROOT / "examples/self-contained.yaml"), "--hosts", "head.invalid", "--dry-run", "--trust", "--json"]
    if command == "export":
        args += ["--output", "/tmp/review-bundle"]
    if command == "publish":
        key = tmp_path / "key.pem"
        key.write_text("dry-run must not parse or transmit this key")
        key.chmod(0o600)
        args += ["--repo", "fixture/core", "--signing-key", str(key), "--namespace", "fixture", "--publisher-name", "Fixture"]
    if command == "ignition-bench":
        args += ["--", "--prefill", "--contexts", "0", "--future-flag=enabled"]
    result = cli(cli_env, *args)
    assert result.returncode == 0, result.stdout + result.stderr
    value = json.loads(result.stdout)
    if command == "ignition-bench":
        assert "--future-flag=enabled" in value["argv"]
        assert value["argv"][-1].startswith("nvidia/Qwen3.8-27B-NVFP4@")
    elif command == "prepare":
        assert value["source"] == "local" and value["paths"]


@pytest.mark.parametrize(
    "download, override, expected",
    [
        ({**DOWNLOAD, "repository": "production/core", "revision": "main"}, None, "production/core"),
        ({**DOWNLOAD, "repository": "production/core", "revision": "main"}, "other/core", "other/core"),
        (None, None, None),
        (DOWNLOAD, None, None),
    ],
)
def test_publish_cli_destination_defaults_only_to_explicit_recipe_repository(cli_env, tmp_path, download, override, expected):
    recipe = yaml.safe_load((ROOT / "examples/self-contained.yaml").read_text())
    if download is not None:
        recipe["flare"]["download"] = download
    path = tmp_path / "recipe.yaml"
    path.write_text(json.dumps(recipe))
    key = tmp_path / "key.pem"
    key.write_text("dry-run must not parse this key")
    key.chmod(0o600)
    args = [
        "flare", "publish", str(path), "--hosts", "head.invalid", "--dry-run", "--json",
        "--signing-key", str(key), "--namespace", "fixture", "--publisher-name", "Fixture",
    ]
    if override is not None:
        args += ["--repo", override]
    result = cli(cli_env, *args)
    if expected is None:
        assert result.returncode != 0
        assert "flare.download.repository" in result.stdout + result.stderr
        assert "explicit --repo destination" in result.stdout + result.stderr
    else:
        assert result.returncode == 0, result.stdout + result.stderr
        assert json.loads(result.stdout)["repository"] == expected


def test_publish_cli_uses_recipe_and_local_signing_defaults_without_reading_key(cli_env, tmp_path):
    from pathlib import Path

    config = Path(cli_env["SPARKRUN_CONFIG_DIR"]) / "flare/signing.json"
    config.parent.mkdir()
    config.write_text(json.dumps({"version": 1, "publishers": {"fixture": {"name": "Fixture Publisher", "signing_key": "missing.pem"}}}))
    config.chmod(0o600)
    recipe = yaml.safe_load((ROOT / "examples/self-contained.yaml").read_text())
    recipe["flare"]["download"] = {**DOWNLOAD, "repository": "fixture/core", "revision": "main"}
    path = tmp_path / "recipe.yaml"
    path.write_text(json.dumps(recipe))
    result = cli(cli_env, "flare", "publish", str(path), "--hosts", "head.invalid", "--dry-run", "--json")
    assert result.returncode == 0, result.stdout + result.stderr
    value = json.loads(result.stdout)
    assert value["repository"] == "fixture/core"
    assert value["publisher"] == {
        "namespace": "fixture", "name": "Fixture Publisher", "signing_key": str(config.parent / "missing.pem"),
    }
    assert not (config.parent / "missing.pem").exists()


def test_private_signing_file_rejects_public_mode_and_symlink(tmp_path):
    from sparkrun_flare.publishing import private_file

    path = tmp_path / "key"
    path.write_bytes(b"secret")
    path.chmod(0o644)
    with pytest.raises(ValueError, match="owner-only"):
        private_file(path)
    path.chmod(0o600)
    assert private_file(path) == b"secret"
    link = tmp_path / "link"
    link.symlink_to(path)
    with pytest.raises(OSError):
        private_file(link)


@pytest.mark.parametrize("failure", [PublishedUnavailable("404"), PublishedNetworkFailure("network down")])
def test_explicit_published_mode_never_selects_local(self_recipe, monkeypatch, failure):
    from sparkrun_flare import download
    from sparkrun.api import RunOptions
    from dataclasses import replace

    ctx = context(hybrid(self_recipe))
    ctx = replace(ctx, options=RunOptions(recipe=ctx.plan.recipe, strategy_options={"flare_source": "published"}))
    monkeypatch.setattr(download, "prepare_published", Mock(side_effect=failure))
    monkeypatch.setattr(artifacts, "verify_local", Mock(side_effect=AssertionError("must not select local")))
    with pytest.raises(type(failure)):
        resolution.acquire(ctx, {}, "image", {}, cached={"key": "existing"})


def test_old_explicit_verifier_is_not_misclassified_as_insufficient_core(self_recipe):
    recipe = hybrid(self_recipe, checkpoint_config={"max_position_embeddings": 10000000})
    with pytest.raises(RuntimeError, match="verification image lacks") as error:
        resolution.require_capacity(recipe, [{"files": []}])
    assert not isinstance(error.value, PublishedUnavailable)


def test_cached_capture_survives_old_verifier_without_image_build_or_recapture(self_recipe, monkeypatch):
    from sparkrun_flare import download, recipe as module

    monkeypatch.setattr(download, "prepare_published", Mock(side_effect=resolution.PublishedInspectionUnavailable("old verifier")))
    monkeypatch.setattr(artifacts, "verify_local", lambda *a: {"managed": True, "image": "existing:serving"})
    capture = Mock(side_effect=AssertionError("must not capture"))
    monkeypatch.setattr(module, "prepare_managed", capture)
    result = resolution.acquire(context(hybrid(self_recipe)), {}, "existing:serving", {}, cached={"key": "old"})
    assert result["managed"] and result["image"] == "existing:serving"
    assert "download" not in result["runtime_recipe"].plugin_item("flare")
    capture.assert_not_called()
