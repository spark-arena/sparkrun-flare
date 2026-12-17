"""Filesystem export integrity and all-or-nothing publication without network/GPU."""

import base64
import json
from pathlib import Path
from types import SimpleNamespace
import sys
from unittest.mock import Mock

import pytest

from sparkrun_flare import _artifact_host as records, _portable_host as portable, _publish_container as publishing


def payload(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "model.safetensors").write_bytes(b"signed core")
    (source / "payloads").mkdir()
    (source / "payloads/weights.bin").write_bytes(b"weights")
    (source / "publisher.json").write_text(
        json.dumps([{"namespace": "local-development", "public_key": list(range(32)), "development": True}])
    )
    (source / "sparkrun-artifact.json").write_text('{"model":"checkpoint/source"}')
    return source


def plan():
    return {
        "files": ["payloads/weights.bin"],
        "core_id": "core",
        "envelope_sha256": "envelope",
        "license": {"name": "MIT", "link": "https://example.org/license"},
    }


def test_portable_export_copies_only_native_verified_closure(tmp_path, monkeypatch):
    source = payload(tmp_path)
    (source / "private.pem").write_bytes(b"never copy unrelated credentials")
    commands = []

    def verify(command, **kwargs):
        commands.append(command)
        primary = Path(command[-4])
        assert primary.read_bytes() == b"signed core"
        assert (primary.parent / "payloads/weights.bin").read_bytes() == b"weights"
        return SimpleNamespace(returncode=0, stdout=json.dumps(plan()).encode())

    monkeypatch.setattr(portable.subprocess, "run", verify)
    target = tmp_path / "export"
    result = portable.bundle(
        {
            "source": str(source / "model.safetensors"),
            "profiles": [str(source / "publisher.json")],
            "output": str(target),
            "world": 2,
            "image": "verifier:fixed",
        }
    )
    assert len(commands) == 4  # Every source rank, then every copied rank.
    assert result["world"] == 2 and not (target / "private.pem").exists()
    assert json.loads((target / "sparkrun-manifest.json").read_text()) == portable.manifest(target)
    (target / "payloads/weights.bin").write_bytes(b"edit exported copy")
    assert (source / "payloads/weights.bin").read_bytes() == b"weights"
    with pytest.raises(ValueError, match="new absolute"):
        portable.bundle({"source": str(source / "model.safetensors"), "output": str(target)})


def test_no_replace_atomic_directory_publication(tmp_path):
    source, target = tmp_path / "stage", tmp_path / "already-created"
    source.mkdir()
    target.mkdir()
    with pytest.raises(FileExistsError):
        portable.publish_directory(source, target)
    assert source.exists() and target.exists()


def test_durable_record_checks_bytes_not_just_receipt(tmp_path):
    key, intent = "a" * 32, "b" * 32
    root = tmp_path / "cache"
    root.mkdir(mode=0o700)
    package = root / "packages" / key
    package.mkdir(parents=True)
    (package / "model.safetensors").write_bytes(b"immutable")
    manifest = portable.manifest(package)
    (package / ".sparkrun-flare.json").write_text(json.dumps({"manifest": manifest}))
    value = {"version": 1, "intent": intent, "key": key, "image": "serve:old", "preparation_image": "prepare:old"}
    settings = {"root": str(root), "intent": intent, "record": value}
    records.write(settings)
    assert records.check(settings) == value
    (package / "model.safetensors").write_bytes(b"corrupted")
    with pytest.raises(RuntimeError, match="integrity mismatch"):
        records.check(settings)


def publication_directory(tmp_path):
    source = payload(tmp_path)
    (source / "sparkrun-manifest.json").write_text(json.dumps(publishing.manifest(source)))
    return source


def test_upload_is_one_parent_guarded_commit_after_preupload(tmp_path, monkeypatch):
    import huggingface_hub

    source = publication_directory(tmp_path)
    api = Mock()
    api.model_info.return_value.sha = "a" * 40
    api.create_commit.return_value.oid = "b" * 40
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda **kwargs: api)
    assert publishing.upload(source, {"repo": "fixture/core", "hf_token": "secret"}) == "b" * 40
    assert [call[0] for call in api.mock_calls] == ["model_info", "preupload_lfs_files", "create_commit"]
    upload_ops = api.preupload_lfs_files.call_args.args[1]
    commit_ops = api.create_commit.call_args.kwargs["operations"]
    assert upload_ops is commit_ops
    assert {op.path_in_repo for op in commit_ops} >= {"publisher.json", "sparkrun-manifest.json", "model.safetensors"}
    assert api.create_commit.call_args.kwargs["parent_commit"] == "a" * 40


def test_failed_blob_upload_exposes_no_incomplete_commit(tmp_path, monkeypatch):
    import huggingface_hub

    source = publication_directory(tmp_path)
    api = Mock()
    api.preupload_lfs_files.side_effect = RuntimeError("interrupted transfer")
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda **kwargs: api)
    with pytest.raises(RuntimeError, match="interrupted"):
        publishing.upload(source, {"repo": "fixture/core"})
    api.create_commit.assert_not_called()
    (source / "model.safetensors").write_bytes(b"changed since manifest")
    api.reset_mock()
    with pytest.raises(ValueError, match="changed before upload"):
        publishing.upload(source, {"repo": "fixture/core"})
    api.preupload_lfs_files.assert_not_called()


def test_signing_retries_reuse_staged_output_without_bundling_secrets(tmp_path, monkeypatch):
    source = payload(tmp_path)
    # Crypto/native dependencies belong to the preparation image, not controller.
    serialization = SimpleNamespace(load_pem_private_key=lambda *a, **kw: object())
    for name in ("cryptography", "cryptography.hazmat", "cryptography.hazmat.primitives"):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace())
    monkeypatch.setitem(sys.modules, "cryptography.hazmat.primitives.serialization", serialization)

    class Publisher:
        public_key = bytes(range(32))

        def __init__(self, key, namespace, official_source):
            self.namespace, self.official_source = namespace, official_source

    protection = SimpleNamespace(Publisher=Publisher)
    promote = Mock()

    def materialize(original, destination, **kwargs):
        destination.mkdir()
        (destination / "model.safetensors").write_bytes(b"production signed core")

    promote.side_effect = materialize
    monkeypatch.setitem(sys.modules, "ignition", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "ignition.preparation", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "ignition.preparation.protection", protection)
    monkeypatch.setitem(sys.modules, "ignition.preparation.core_snapshot", SimpleNamespace(payload_promote=promote))
    monkeypatch.setattr(publishing, "verify", lambda *a: [plan()])
    monkeypatch.setattr(publishing, "default_model_card", lambda *a: "---\nlicense: mit\n---\n# Test card\n")
    settings = {
        "source": str(source),
        "staging_root": str(tmp_path / "publications"),
        "repo": "fixture/core",
        "namespace": "fixture",
        "name": "Fixture",
        "world": 1,
        "key": base64.b64encode(b"private signing secret").decode(),
    }
    directory, fingerprint = publishing.stage(settings)
    assert publishing.stage(settings) == (directory, fingerprint)
    promote.assert_called_once()
    for path in directory.rglob("*"):
        if path.is_file():
            assert b"private signing secret" not in path.read_bytes()
    assert json.loads((directory / "sparkrun-artifact.json").read_text())["license"]["name"] == "MIT"
    assert json.loads((directory / "publisher.json").read_text())[0]["development"] is False


def test_export_preplaced_extensionless_primary_uses_runtime_path(tmp_path, monkeypatch):
    from sparkrun_flare import portable as adapter, recipe as recipe_module, _compat
    from sparkrun_flare.runtime import FlareRuntime
    from sparkrun.plugins import Recipe, register_recipe_item
    from sparkrun_flare.recipe import FLARE_ITEM, FLARE_STRATEGY, build_preparation

    register_recipe_item("flare", FLARE_ITEM, owner="flare", execution_strategy=FLARE_STRATEGY, build_preparation=build_preparation)
    recipe = Recipe.from_dict(
        {
            "runtime": "flare",
            "model": "/cores/preplaced",
            "flare": {},
            "defaults": {"tensor_parallel": 1, "package_filename": "packed-core", "publisher_keys": ["/trust/profile.json"]},
        }
    )
    operation = SimpleNamespace(
        plan=SimpleNamespace(recipe=recipe, host_list=("head",), runtime=FlareRuntime()), options=SimpleNamespace(overrides={})
    )
    monkeypatch.setattr(recipe_module, "_resolve_source", lambda *a: {})
    monkeypatch.setattr(recipe_module, "_prepare_image", lambda *a: "verifier:fixed")
    monkeypatch.setattr(_compat, "require_preparation_trust", lambda *a: None)
    exporter = Mock(return_value={"path": "/exported/core"})
    monkeypatch.setattr(adapter, "export_bundle", exporter)
    assert adapter.export_existing(operation, {}, "/exported/core") == {"path": "/exported/core"}
    assert exporter.call_args.args[1] == "/cores/preplaced/packed-core"


def test_portable_combined_export_preserves_both_deployment_closures(tmp_path, monkeypatch):
    source = payload(tmp_path)
    (source / "tp3-only.bin").write_bytes(b"TP3 payload")
    (source / "tp4-only.bin").write_bytes(b"TP4 payload")
    selections = []

    def verify(command, **kwargs):
        tp, rank = int(command[-2]), int(command[-1])
        selections.append((tp, rank))
        primary = Path(command[-4])
        assert (primary.parent / f"tp{tp}-only.bin").is_file()
        return SimpleNamespace(returncode=0, stdout=json.dumps({**plan(), "files": [f"tp{tp}-only.bin"],
            "tensor_parallel": tp, "rank": rank, "tensor_parallel_sizes": [3, 4]}).encode())

    monkeypatch.setattr(portable.subprocess, "run", verify)
    target = tmp_path / "export"
    portable.bundle({"source": str(source / "model.safetensors"), "profiles": [str(source / "publisher.json")],
                     "output": str(target), "world": 3, "image": "verifier:fixed", "tensor_parallel_sizes": [3, 4]})
    expected = [(tp, rank) for tp in (3, 4) for rank in range(tp)]
    assert selections == expected + expected
    assert (target / "tp3-only.bin").is_file() and (target / "tp4-only.bin").is_file()


def test_publication_verifies_every_combined_tp_rank(tmp_path, monkeypatch):
    selections = []
    def verify(command, **kwargs):
        tp, rank = int(command[-2]), int(command[-1])
        selections.append((tp, rank))
        return SimpleNamespace(returncode=0, stdout=json.dumps({**plan(), "tensor_parallel": tp, "rank": rank,
                                                               "tensor_parallel_sizes": [3, 4]}).encode())
    monkeypatch.setattr(publishing.subprocess, "run", verify)
    result = publishing.verify(tmp_path, tmp_path / "publisher.json", [3, 4])
    assert selections == [(tp, rank) for tp in (3, 4) for rank in range(tp)]
    assert len(result) == 7
