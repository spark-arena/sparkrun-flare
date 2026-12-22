"""Reuse serving engines without rebuilding/replacing their executable."""

import copy
import json
from unittest.mock import Mock

import pytest

from sparkrun_flare import _build_host, registry
from sparkrun_flare._image import container_assets, serving_base_reference
from sparkrun_flare.builder import build_identity
from test_builder import build_fixture as build_fixture, registry_image, self_recipe as self_recipe
from test_plugin import cli_env as cli_env, cli, ROOT


def serving_settings(settings):
    settings = copy.deepcopy(settings)
    settings.update(kind="serve", container_assets=container_assets())
    settings["identity"] = build_identity(settings)
    return settings


def base_image(settings, *, legacy=False):
    row = registry_image(settings)
    identity = copy.deepcopy(settings["identity"])
    if legacy:
        identity.update(format=5, dockerfile="64bc74217ce2887912c64b4a7a3ec281b540625c126b9342aa49b0390f481787")
        identity.pop("engine")
        identity.pop("container_assets")
    else:
        identity["native_assets"]["core.rs"] = "0" * 64
    row["Config"]["Labels"]["io.sparkrun.flare.build"] = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    return row, identity


@pytest.mark.parametrize("legacy", [False, True])
def test_resident_engine_is_augmented_once_then_reused_offline(build_fixture, legacy):
    original, path, source = build_fixture
    settings = serving_settings(original)
    row, _ = base_image(settings, legacy=legacy)
    path.write_text(json.dumps({"images": {"resident:serving": row}, "builds": []}))
    result = _build_host.build(settings)
    assert "serving engine (helper/notices only)" in result["message"]
    state = json.loads(path.read_text())
    assert state["attempts"] == ["overlay"]
    assert state["native_contexts"] == [{"source": True, "helper": True}]
    assert "--bin sparkrun-flare-core" in state["dockerfiles"][0]
    assert "--bin flare " not in state["dockerfiles"][0]
    assert "COPY --from=helper /out/flare " not in state["dockerfiles"][0]
    assert not any("augmentation-base-" in name or "building-" in name for name in state["images"])
    source.rename(source.with_name("source-unavailable"))
    assert _build_host.build({**settings, "offline": True})["message"].startswith("Reusing")
    assert json.loads(path.read_text())["attempts"] == ["overlay"]


def test_digest_pinned_registry_base_is_used_before_full_build(build_fixture):
    original, path, _ = build_fixture
    settings = serving_settings(original)
    row, identity = base_image(settings, legacy=True)
    reference = "ghcr.io/spark-arena/sparkrun-flare@sha256:" + "b" * 64
    settings.update(serving_base_image=reference, serving_base_identity=identity)
    path.write_text(json.dumps({"images": {}, "builds": [], "registry": {reference: row}}))
    _build_host.build(settings)
    state = json.loads(path.read_text())
    assert state["pulls"][0][-1] == reference
    assert state["attempts"] == ["overlay"]


@pytest.mark.parametrize("fault", ["engine", "revision", "platform", "source", "legacy-dockerfile", "extra-patch"])
def test_incompatible_bases_never_get_augmentation(build_fixture, fault):
    original, path, _ = build_fixture
    settings = serving_settings(original)
    row, identity = base_image(settings, legacy=fault == "legacy-dockerfile")
    if fault == "engine":
        identity["engine"]["recipe"] = "f" * 64
    elif fault == "revision":
        identity["git_revision"] = "f" * 40
    elif fault == "platform":
        row["Architecture"] = "amd64"
    elif fault == "source":
        identity["git_url"] = "https://example.org/fork.git"
    elif fault == "legacy-dockerfile":
        identity["dockerfile"] = "f" * 64
    else:
        identity["native_assets"]["patch.rs"] = "f" * 64
    row["Config"]["Labels"]["io.sparkrun.flare.build"] = json.dumps(identity)
    path.write_text(json.dumps({"images": {"resident:wrong": row}, "builds": []}))
    _build_host.build(settings)
    assert json.loads(path.read_text())["attempts"] == ["full"]


def test_augmentation_failure_does_not_trigger_full_serving_recompile(build_fixture, monkeypatch):
    original, path, _ = build_fixture
    settings = serving_settings(original)
    row, _ = base_image(settings)
    path.write_text(json.dumps({"images": {"resident:base": row}, "builds": []}))
    monkeypatch.setenv("FAKE_DOCKER_OVERLAY_FAIL", "1")
    with pytest.raises(_build_host.CompilationError, match="serving executable was preserved"):
        _build_host.build(settings)
    state = json.loads(path.read_text())
    assert state["attempts"] == ["overlay"] and settings["image"] not in state["images"]
    assert not any("augmentation-base-" in name for name in state["images"])


def test_changed_serving_binary_is_never_published_in_local_cache(build_fixture, monkeypatch):
    original, path, _ = build_fixture
    settings = serving_settings(original)
    row, _ = base_image(settings)
    path.write_text(json.dumps({"images": {"resident:base": row}, "builds": []}))
    monkeypatch.setattr(_build_host, "serving_binary_digest", Mock(side_effect=["a" * 64, "b" * 64]))
    with pytest.raises(RuntimeError, match="changed the serving executable"):
        _build_host.build(settings)
    state = json.loads(path.read_text())
    assert settings["image"] not in state["images"]
    assert not any("augmentation-base-" in name or "building-" in name for name in state["images"])


def test_engine_alias_ignores_helper_notices_but_tracks_runtime_recipe(build_fixture):
    settings, _, _ = build_fixture
    identity = build_identity(settings)
    original = serving_base_reference({**identity, "git_url": registry.IMAGE_REPOSITORY})
    # Public alias only exists for official upstream builds.
    assert original is None
    from sparkrun_flare._image import DEFAULT_GIT_URL

    identity["git_url"] = DEFAULT_GIT_URL
    reference = serving_base_reference(identity)
    assert reference
    assert serving_base_reference({**identity, "native_assets": {}, "container_assets": {}}) == reference
    assert serving_base_reference({**identity, "engine": {"version": 1, "recipe": "f" * 64}}) != reference
    assert serving_base_reference({**identity, "git_revision": "f" * 40}) != reference


def test_policy_hash_is_checked_before_host_evaluation(build_fixture):
    settings = serving_settings(build_fixture[0])
    row, _ = base_image(settings)
    settings["container_assets"]["engine-policy.py"] = 'raise AssertionError("must not execute")'
    with pytest.raises(RuntimeError, match="policy differs"):
        _build_host.compatible_serving_base(row, settings)


@pytest.mark.parametrize("kind", ["serve", "prepare"])
def test_real_image_build_targets_one_host_of_multi_host_recipe(cli_env, kind):
    result = cli(
        cli_env,
        "build",
        str(ROOT / "examples/self-contained-multi-node.yaml"),
        "--hosts",
        "head.invalid",
        "--builder-option",
        "kind=" + kind,
        "--dry-run",
        "--trust",
        "--json",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    data = json.loads(result.stdout)
    assert data["executor"] == "flare-docker"
    assert data["host_list"] == ["head.invalid"]
    assert data["models"] == []
    assert len(data["images_by_node"]) == 1


@pytest.mark.parametrize("offline", [False, True])
def test_ordinary_serving_reuses_base_without_build_or_git(build_fixture, monkeypatch, offline):
    original, path, source = build_fixture
    settings = serving_settings(original)
    row, _ = base_image(settings, legacy=True)
    settings.update(reuse_compatible_engine=True, offline=offline)
    path.write_text(json.dumps({"images": {"resident:base": row}, "builds": []}))
    source.rename(source.with_name("source-unavailable"))
    result = _build_host.build(settings)
    assert "unchanged" in result["message"]
    state = json.loads(path.read_text())
    assert state["builds"] == [] and not state.get("pulls")
    assert result["image"].startswith("ghcr.io/")


@pytest.mark.parametrize("previous_probe", [False, True])
def test_source_staging_and_smoke_changes_preserve_previous_engine_reuse(build_fixture, previous_probe):
    from pathlib import Path
    import hashlib

    from sparkrun_flare._serving_policy import OPTIONAL_CODE_ENGINE_RECIPE, PARSER_CHECK_ENGINE_RECIPE, PREVIOUS_ENGINE_RECIPE

    dockerfile = Path(__file__).resolve().parents[1] / "src/sparkrun_flare/Serve.Dockerfile"
    current = dockerfile.read_text()
    parser_check = current.replace("COPY flare-code/ flare-code/\n", "")
    previous = parser_check.replace(
        "RUN /out/flare run --prestaged --help > /dev/null",
        "RUN /out/flare run --help | grep -F -- '--prestaged'",
    )

    def engine(source):
        return hashlib.sha256(source.split("\n# SPARKRUN_FLARE_AUGMENTATION\n", 1)[0].encode()).hexdigest()

    assert engine(previous) == PREVIOUS_ENGINE_RECIPE
    assert engine(parser_check) == PARSER_CHECK_ENGINE_RECIPE
    assert engine(current) == OPTIONAL_CODE_ENGINE_RECIPE
    if previous_probe:
        previous = parser_check
    original, path, _ = build_fixture
    settings = serving_settings(original)
    row, identity = base_image(settings)
    identity["engine"]["recipe"] = engine(previous)
    identity["dockerfile"] = hashlib.sha256(previous.encode()).hexdigest()
    row["Config"]["Labels"]["io.sparkrun.flare.build"] = json.dumps(identity)
    path.write_text(json.dumps({"images": {"resident:previous-probe": row}, "builds": []}))
    _build_host.build(settings)
    state = json.loads(path.read_text())
    assert state["attempts"] == ["overlay"]
    assert "--bin flare " not in state["dockerfiles"][0]


@pytest.mark.parametrize("deployment", [None, "gb10-tp1"])
@pytest.mark.parametrize("capacity_metadata", [None, False])
def test_builder_augments_old_helper_for_deployment_selection(build_fixture, self_recipe, monkeypatch, deployment, capacity_metadata):
    from sparkrun_flare import _compat
    from sparkrun_flare.builder import FlareBuilder
    from sparkrun.transports.session import HostCommandResult

    original, path, _ = build_fixture
    settings = serving_settings(original)
    row, _ = base_image(settings)
    path.write_text(json.dumps({"images": {"resident:old-helper": row}, "builds": []}))
    payloads = []

    class Session:
        def execute(self, selected, argv, **kwargs):
            payload = json.loads(argv[-1])
            payloads.append(payload)
            result = _build_host.build(payload)
            return HostCommandResult(selected, 0, stdout=json.dumps(result).encode())

        def close(self):
            pass

    monkeypatch.setattr(_compat, "build_session", lambda ssh: Session())
    download = {"publisher_namespace": "example", "publisher_fingerprint": "b" * 64}
    if deployment:
        download["deployment"] = deployment
    recipe = self_recipe(model="org/core", model_revision="a" * 40, flare={
        "download": download,
        "build": {key: settings[key] for key in ("git_url", "git_revision", "recipes_git_url", "recipes_git_revision", "platform", "timeout")},
    })
    builder_context = {} if capacity_metadata is None else {"require_capacity_metadata": capacity_metadata}
    FlareBuilder().prepare("", recipe, ["head"], transfer_mode="delegated", ssh_kwargs={}, builder_context=builder_context)
    state = json.loads(path.read_text())
    assert payloads[0]["reuse_compatible_engine"] is (deployment is None)
    assert state.get("attempts", []) == (["overlay"] if deployment else [])
    if deployment:
        assert "--bin sparkrun-flare-core" in state["dockerfiles"][0]
        assert "--bin flare " not in state["dockerfiles"][0]


@pytest.mark.parametrize("deployment", [None, "gb10-tp1"])
def test_image_build_hook_retains_helper_identity_when_deployment_is_selected(self_recipe, monkeypatch, tmp_path, deployment):
    from types import SimpleNamespace
    from sparkrun_flare import _compat, builder
    from sparkrun_flare.recipe import build_preparation

    settings = builder.parse_build({"git_revision": "a" * 40, "platform": "linux/arm64"})
    base = "ghcr.io/spark-arena/sparkrun-flare@sha256:" + "b" * 64
    monkeypatch.setattr(builder, "resolve_build_source", lambda *a, **kw: {**settings, "serving_base_image": base})
    monkeypatch.setattr(_compat, "scope_operation", lambda *a, **kw: (SimpleNamespace(config=SimpleNamespace(cache_dir=tmp_path)), {}))
    download = {"publisher_namespace": "example", "publisher_fingerprint": "b" * 64}
    if deployment:
        download["deployment"] = deployment
    recipe = self_recipe(model="org/core", model_revision="a" * 40, flare={"download": download, "build": settings})
    context = SimpleNamespace(
        recipe=recipe, plan=SimpleNamespace(cluster=None, host_list=["head"], offline=None), sctx=None,
        options=SimpleNamespace(builder_context={}, dry_run=False, rebuild=False),
    )
    build_preparation(context)
    expected = builder.image_reference({**settings, "kind": "serve"}) if deployment else base
    assert recipe.container == expected
