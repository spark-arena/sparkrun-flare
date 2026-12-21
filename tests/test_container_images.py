"""Runtime/CI image compatibility and immutable registry selection."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from sparkrun_flare import _build_host, registry
from sparkrun_flare._image import (
    IMAGE_REPOSITORY,
    PREPARE_IMAGE_REPOSITORY,
    container_assets,
    preparation_base_reference,
    published_reference,
)
from sparkrun_flare.builder import build_identity, parse_build
from test_prepare_host import git, commit

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/container-images.py"
spec = importlib.util.spec_from_file_location("container_images", SCRIPT)
ci = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ci)


@pytest.mark.parametrize("architecture", ["arm64", "amd64"])
def test_ci_and_runtime_agree_on_build_identity_and_manifest_tag(architecture):
    settings = parse_build({"platform": "linux/" + architecture, "git_revision": "a" * 40})
    plan = ci.plan(settings["git_revision"], architecture, IMAGE_REPOSITORY)
    assert plan["identity"] == build_identity(settings)
    assert plan["image"] == published_reference(build_identity(settings))
    other = ci.plan(settings["git_revision"], "amd64" if architecture == "arm64" else "arm64", IMAGE_REPOSITORY)
    assert plan["image"] == other["image"]
    assert plan["identity"] != other["identity"]
    changed = {**plan["identity"], "native_assets": {"core.rs": "new helper"}}
    assert published_reference(changed) != plan["image"]
    assert published_reference({**plan["identity"], "git_revision": "b" * 40}) != plan["image"]
    assert published_reference({**plan["identity"], "kind": "prepare"}) is None
    assert published_reference({**plan["identity"], "git_url": "https://example.com/fork.git"}) is None


@pytest.mark.parametrize("architecture", ["arm64", "amd64"])
def test_preparation_ci_runtime_and_custom_recipe_sources_share_an_exact_identity(architecture):
    settings = {
        **parse_build({"platform": "linux/" + architecture, "git_revision": "a" * 40, "recipes_git_revision": "b" * 40}),
        "kind": "prepare",
    }
    plan = ci.plan(
        settings["git_revision"],
        architecture,
        PREPARE_IMAGE_REPOSITORY,
        kind="prepare",
        recipes_git_revision=settings["recipes_git_revision"],
    )
    assert plan["identity"] == build_identity(settings)
    assert plan["image"] == published_reference(build_identity(settings))
    assert plan["image"].startswith(PREPARE_IMAGE_REPOSITORY + ":git-")
    changed = {**plan["identity"], "recipes_git_revision": "c" * 40}
    assert published_reference(changed) != plan["image"]
    fork = "https://github.com/example/recipes.git"
    custom = ci.plan("a" * 40, architecture, PREPARE_IMAGE_REPOSITORY, kind="prepare", recipes_git_url=fork, recipes_git_revision="b" * 40)
    assert custom["identity"] == build_identity({**settings, "recipes_git_url": fork})
    assert custom["image"] != plan["image"]
    assert published_reference({**plan["identity"], "container_assets": {}}) != plan["image"]


def test_ci_preparation_resolver_needs_no_sparkrun_and_records_both_pins(tmp_path):
    output = tmp_path / "outputs"
    result = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), "resolve", "--kind", "prepare", "--upstream-ref", "a" * 40, "--recipes-git-revision", "b" * 40],
        env={**os.environ, "GITHUB_OUTPUT": str(output)},
        text=True,
        capture_output=True,
        check=True,
    )
    assert output.read_text() == result.stdout
    assert "recipes_git_revision=" + "b" * 40 in result.stdout
    assert "repository=" + PREPARE_IMAGE_REPOSITORY in result.stdout


@pytest.mark.parametrize("fault", ["hash", "path"])
def test_context_rejects_notice_assets_that_disagree_with_identity(tmp_path, monkeypatch, fault):
    monkeypatch.setattr(_build_host, "checkout_source", lambda *args: None)
    assets = container_assets()
    hashes = {key: hashlib.sha256(value.encode()).hexdigest() for key, value in assets.items()}
    if fault == "hash":
        assets["NOTICE"] = "tampered"
    else:
        assets["../escape"] = "invalid"
    with pytest.raises(RuntimeError, match="notice assets"):
        _build_host.prepare_context(
            tmp_path, {"git_url": "source", "git_revision": "a" * 40, "container_assets": assets, "identity": {"container_assets": hashes}}
        )
    assert not (tmp_path / "sparkrun-container").exists()


def test_container_assets_keep_the_canonical_plugin_notices():
    assets = container_assets()
    for name in ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md"):
        assert assets[name] == (ROOT / name).read_text()


def test_preparation_engine_alias_changes_for_all_inputs_except_recipe_source_and_architecture():
    settings = {**parse_build({"git_revision": "a" * 40, "recipes_git_revision": "b" * 40, "platform": "linux/arm64"}), "kind": "prepare"}
    identity = build_identity(settings)
    reference = preparation_base_reference(identity)
    assert reference == preparation_base_reference(
        {**identity, "recipes_git_revision": "c" * 40, "recipes_git_url": "https://example.org/recipes.git"}
    )
    assert reference == preparation_base_reference({**identity, "platform": "linux/amd64"})
    assert reference != preparation_base_reference({**identity, "git_revision": "d" * 40})
    assert reference != preparation_base_reference({**identity, "container_assets": {}})


@pytest.mark.parametrize("fault", [None, "revision", "platform", "dockerfile", "notice", "kind"])
def test_derived_preparation_requires_a_verified_compatible_base(fault):
    settings = {**parse_build({"git_revision": "a" * 40, "recipes_git_revision": "b" * 40, "platform": "linux/arm64"}), "kind": "prepare"}
    settings["identity"] = build_identity(settings)
    identity = {**settings["identity"], "recipes_git_revision": "c" * 40}
    row = {"Os": "linux", "Architecture": "arm64", "Config": {"Labels": {}}}
    if fault == "revision":
        identity["git_revision"] = "d" * 40
    if fault == "platform":
        row["Architecture"] = "amd64"
    if fault == "dockerfile":
        identity["dockerfile"] = "changed"
    if fault == "notice":
        identity["container_assets"] = {}
    if fault == "kind":
        identity["kind"] = "serve"
    row["Config"]["Labels"]["io.sparkrun.flare.build"] = json.dumps(identity)
    assert _build_host.compatible_preparation_base(row, settings) is (fault is None)


def test_ci_resolver_runs_without_sparkrun_and_emits_real_github_outputs(tmp_path):
    output = tmp_path / "outputs"
    result = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), "resolve", "--upstream-ref", "a" * 40],
        env={**os.environ, "GITHUB_OUTPUT": str(output)},
        text=True,
        capture_output=True,
        check=True,
    )
    assert output.read_text() == result.stdout
    assert "revision=" + "a" * 40 in result.stdout
    assert "image=" + ci.plan("a" * 40, "amd64", IMAGE_REPOSITORY)["image"] in result.stdout


def test_ci_checks_both_platforms_not_just_attestations():
    manifests = [{"platform": {"os": "unknown", "architecture": "unknown"}}, {"platform": {"os": "linux", "architecture": "arm64"}}]
    assert not ci.complete_manifest({"manifests": manifests})
    assert ci.complete_manifest({"manifests": manifests + [{"platform": {"os": "linux", "architecture": "amd64"}}]})
    assert not ci.complete_manifest({"config": {"architecture": "amd64"}})


@pytest.mark.parametrize("reference", ["v0.5.3", "HEAD", "--upload-pack=evil", "$(false)", "A" * 40])
def test_ci_rejects_mutable_or_arbitrary_source_refs(reference):
    with pytest.raises(ValueError):
        ci.resolve(reference)


@pytest.mark.parametrize("relative", [False, True])
@pytest.mark.parametrize("has_code_crate", [False, True])
def test_shared_context_stager_preserves_upstream_and_installs_helper_at_exact_revision(tmp_path, monkeypatch, relative, has_code_crate):
    source = tmp_path / "upstream"
    (source / "flare-cli/src").mkdir(parents=True)
    git(source, "init", "--initial-branch=main")
    (source / "flare-cli/Cargo.toml").write_text('[package]\nname = "fixture"\nversion = "0.1.0"\n')
    (source / "flare-cli/src/main.rs").write_text("before\n")
    if has_code_crate:
        (source / "flare-code/src").mkdir(parents=True)
        (source / "flare-code/Cargo.toml").write_text('[package]\nname = "flare-code"\nversion = "0.1.0"\n')
        (source / "flare-code/src/lib.rs").write_text("// upstream crate\n")
        with (source / "flare-cli/Cargo.toml").open("a") as manifest:
            manifest.write('[dependencies]\nflare-code = { path = "../flare-code" }\n')
    revision = commit(source, "pinned")
    (source / "flare-cli/src/main.rs").write_text("after\n")
    commit(source, "moving head")
    assets = {"core.rs": "// CPU metadata helper\n"}
    settings = {
        "git_url": str(source),
        "git_revision": revision,
        "dockerfile": "FROM scratch\n",
        "native_assets": assets,
        "identity": {"native_assets": {key: hashlib.sha256(value.encode()).hexdigest() for key, value in assets.items()}},
    }
    monkeypatch.chdir(tmp_path)
    target = Path("build-context") if relative else tmp_path / "context"
    _build_host.prepare_context(target, settings)
    assert git(target, "rev-parse", "HEAD").strip() == revision
    assert (target / "flare-cli/src/main.rs").read_text() == "before\n"
    assert git(target, "diff", "--", "flare-cli/src/main.rs") == ""
    assert (target / "flare-cli/src/sparkrun_core.rs").read_text() == assets["core.rs"]
    assert 'name = "sparkrun-flare-core"' in (target / "flare-cli/Cargo.toml").read_text()
    assert (target / "Dockerfile.sparkrun").read_text() == settings["dockerfile"]
    assert ".git\n" in (target / ".dockerignore").read_text()
    assert (target / "flare-code").is_dir()
    if has_code_crate:
        assert (target / "flare-code/src/lib.rs").read_text() == "// upstream crate\n"
        assert git(target, "diff", "--", "flare-code") == ""
    else:
        assert not list((target / "flare-code").iterdir())
    for name in ("Serve.Dockerfile", "ServeOverlay.Dockerfile"):
        assert "COPY flare-code/ flare-code/" in (ROOT / "src/sparkrun_flare" / name).read_text()


@pytest.mark.parametrize("fault", [None, "helper", "legacy_patch", "source", "architecture", "incomplete"])
def test_latest_uses_verified_config_and_pins_the_index_digest(monkeypatch, fault):
    settings = parse_build({"platform": "linux/arm64"})
    identity = build_identity({**settings, "git_revision": "a" * 40})
    if fault == "helper":
        identity["native_assets"]["core.rs"] = "0" * 64
    if fault == "legacy_patch":
        identity["native_assets"]["rank-local.patch"] = "a" * 64
    if fault == "source":
        identity["git_url"] = "https://example.com/fork.git"
    index_digest = "sha256:" + "b" * 64
    manifest_digest = "sha256:" + "c" * 64
    config_digest = "sha256:" + "d" * 64
    index = {
        "manifests": [
            {"platform": {"os": "linux", "architecture": arch}, "digest": manifest_digest}
            for arch in (["arm64"] if fault == "incomplete" else ["arm64", "amd64"])
        ]
    }
    config = {
        "config": {"Labels": {"io.sparkrun.flare.build": json.dumps(identity)}},
        "os": "linux",
        "architecture": "amd64" if fault == "architecture" else "arm64",
    }
    calls = []

    def document(url, token=None, digest=None):
        calls.append((url, token, digest))
        if url == registry.TOKEN:
            return {"token": "public-pull-token"}, "unused"
        assert token == "public-pull-token"
        if url.endswith("/latest"):
            return index, index_digest
        if url.endswith("/manifests/" + manifest_digest):
            assert digest == manifest_digest
            return {"config": {"digest": config_digest}}, manifest_digest
        assert url.endswith("/blobs/" + config_digest) and digest == config_digest
        return config, config_digest

    monkeypatch.setattr(registry, "document", document)
    if fault == "helper":
        result = registry.latest(settings)
        assert result == {
            "git_revision": "a" * 40,
            "serving_base_image": registry.IMAGE_REPOSITORY + "@" + index_digest,
            "serving_base_identity": identity,
        }
    elif fault:
        with pytest.raises(ValueError):
            registry.latest(settings)
    else:
        assert registry.latest(settings) == {"git_revision": "a" * 40, "prebuilt_image": IMAGE_REPOSITORY + "@" + index_digest}
        assert len(calls) == 4


def test_registry_rejects_metadata_with_a_wrong_content_digest(monkeypatch):
    from io import BytesIO

    monkeypatch.setattr(registry, "urlopen", lambda *args, **kwargs: BytesIO(b'{"config": {}}'))
    with pytest.raises(ValueError, match="digest mismatch"):
        registry.document("https://ghcr.io/v2/example", digest="sha256:" + "0" * 64)


def test_preparation_context_stages_reviewed_python_notices(tmp_path, monkeypatch):
    def checkout(destination, url, revision):
        destination.mkdir(parents=True, exist_ok=True)
        if url.endswith("hyperflare-inference.git"):
            (destination / "flare-cli/src").mkdir(parents=True)
            (destination / "flare-cli/Cargo.toml").write_text('[package]\nname = "fixture"\nversion = "0.1.0"\n')

    monkeypatch.setattr(_build_host, "checkout_source", checkout)
    plan = ci.plan("a" * 40, "arm64", PREPARE_IMAGE_REPOSITORY, kind="prepare", recipes_git_revision="b" * 40)
    destination = tmp_path / "context"
    _build_host.prepare_context(destination, {**plan["settings"], "identity": plan["identity"]})
    assets = destination / "sparkrun-container"
    manifest = json.loads((assets / "python-license-supplements.json").read_text())
    assert set(manifest["packages"]) == {"cuda-toolkit==13.2.2", "nvidia-ml-py==13.620.70", "tokenizers==0.23.2"}
    assert "Apache License" in (assets / "tokenizers-0.23.2-LICENSE").read_text()
    assert "NVIDIA Corporation" in (assets / "nvidia-ml-py-13.620.70-LICENSE").read_text()


@pytest.mark.parametrize("git_url", [None, "https://github.com/local-inference-lab/hyperflare-recipes.git"])
def test_ci_source_resolution_recovers_from_git_transport_failure(monkeypatch, capsys, git_url):
    from unittest.mock import Mock

    revision = "a" * 40
    run = Mock(
        side_effect=[
            subprocess.CalledProcessError(128, "git", stderr="fatal: Could not resolve host: github.com"),
            subprocess.CompletedProcess("git", 0, revision + "\trefs/heads/main\n"),
        ]
    )
    sleep = Mock()
    monkeypatch.setattr(ci.subprocess, "run", run)
    monkeypatch.setattr(ci.time, "sleep", sleep)
    assert ci.resolve("main", git_url=git_url) == revision
    assert run.call_count == 2
    sleep.assert_called_once_with(2)
    assert all(call.args[0][-2] == (git_url or ci.module("_image").DEFAULT_GIT_URL) for call in run.call_args_list)
    output = capsys.readouterr()
    assert not output.out
    assert "Could not resolve host" in output.err and "retrying" in output.err


def test_ci_source_resolution_timeout_is_bounded_and_retains_reason(monkeypatch):
    from unittest.mock import Mock

    run = Mock(side_effect=subprocess.TimeoutExpired("git", 60))
    sleep = Mock()
    monkeypatch.setattr(ci.subprocess, "run", run)
    monkeypatch.setattr(ci.time, "sleep", sleep)
    with pytest.raises(RuntimeError, match="attempt 3/3.*timed out after 60 seconds"):
        ci.resolve("main")
    assert run.call_count == 3
    assert [call.args[0] for call in sleep.call_args_list] == [2, 4]


def test_ci_source_resolution_exhausted_transport_retries_reports_git_stderr(monkeypatch):
    from unittest.mock import Mock

    run = Mock(side_effect=subprocess.CalledProcessError(128, "git", stderr="fatal: remote returned HTTP 503"))
    monkeypatch.setattr(ci.subprocess, "run", run)
    monkeypatch.setattr(ci.time, "sleep", lambda seconds: None)
    with pytest.raises(RuntimeError, match="attempt 3/3.*HTTP 503"):
        ci.resolve("main")
    assert run.call_count == 3


def test_ci_source_resolution_missing_main_fails_without_retry(monkeypatch):
    from unittest.mock import Mock

    run = Mock(side_effect=subprocess.CalledProcessError(2, "git", stderr=""))
    sleep = Mock()
    monkeypatch.setattr(ci.subprocess, "run", run)
    monkeypatch.setattr(ci.time, "sleep", sleep)
    with pytest.raises(RuntimeError, match="refs/heads/main was not found"):
        ci.resolve("main")
    run.assert_called_once()
    sleep.assert_not_called()


def test_ci_pinned_revision_needs_no_git_lookup(monkeypatch):
    from unittest.mock import Mock

    run = Mock(side_effect=AssertionError("pinned revision must not access Git"))
    monkeypatch.setattr(ci.subprocess, "run", run)
    assert ci.resolve("b" * 40) == "b" * 40
    run.assert_not_called()
