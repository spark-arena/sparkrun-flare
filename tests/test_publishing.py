"""Local signing defaults and lossless publication staging."""

import base64
import hashlib
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sparkrun_flare import publishing, _publish_container as container
from test_recipe import self_recipe as self_recipe, context


@pytest.fixture
def identity_setup(tmp_path, self_recipe, monkeypatch):
    recipe = self_recipe(model="checkpoint/source", flare={"download": {
        "repository": "production/core", "revision": "main", "publisher_namespace": "production", "publisher_fingerprint": "a" * 64,
    }})
    path = tmp_path / "signing.json"
    path.write_text(json.dumps({"version": 1, "publishers": {"production": {"name": "Production", "signing_key": "signer.pem"}}}))
    path.chmod(0o600)
    monkeypatch.setattr(publishing, "signing_path", lambda sctx: path)
    return recipe, path


def test_explicit_signing_overrides_do_not_require_local_identity(identity_setup):
    recipe, path = identity_setup
    path.unlink()
    value = publishing.publisher_identity(recipe, namespace="other", name="Other", signing_key="~/other.pem", sctx=None)
    assert value == {"namespace": "other", "name": "Other", "signing_key": str(Path.home() / "other.pem")}


@pytest.mark.parametrize("fault", ["missing", "public", "malformed", "symlink"])
def test_invalid_local_identity_stops_before_signing(identity_setup, fault):
    recipe, path = identity_setup
    if fault == "missing":
        path.unlink()
    elif fault == "public":
        path.chmod(0o644)
    elif fault == "malformed":
        path.write_text('{"version":1,"publishers":[]}')
    else:
        target = path.with_suffix(".real")
        path.rename(target)
        path.symlink_to(target)
    with pytest.raises((ValueError, OSError)):
        publishing.publisher_identity(recipe, namespace=None, name=None, signing_key=None, sctx=None)


def test_wrong_namespace_cannot_publish_to_recipe_destination(identity_setup, monkeypatch):
    recipe, _ = identity_setup
    ctx = context(recipe, dry_run=True)
    monkeypatch.setattr(publishing.operations, "context", lambda *a, **kw: ctx)
    with pytest.raises(ValueError, match="namespace differs"):
        publishing.publish(ctx.options, namespace="other", name="Other", signing_key="/other.pem", sctx=None)


@pytest.mark.parametrize("custom_source", [None, "git_url", "recipes_git_url"])
def test_publication_trust_requires_custom_sources_but_not_standard_sources(identity_setup, monkeypatch, custom_source):
    from sparkrun.core import launcher

    recipe, _ = identity_setup
    if custom_source is not None:
        recipe.plugin_item("flare")["build"][custom_source] = "https://example.org/custom/source.git"
    ctx = context(recipe)
    monkeypatch.setattr(launcher, "resolve_recipe_trust", lambda *a, **kw: False)
    monkeypatch.setattr(publishing.operations, "context", lambda *a, **kw: ctx)
    inventory = Mock(side_effect=RuntimeError("passed trust checks"))
    monkeypatch.setattr(publishing, "inventory", inventory)
    error, match = (RuntimeError, "passed trust checks") if custom_source is None else (ValueError, "trust")
    with pytest.raises(error, match=match):
        publishing.publish(ctx.options, secret={"key": b"must-not-be-used"}, sctx=None)
    assert inventory.call_count == (1 if custom_source is None else 0)


@pytest.fixture
def stage_setup(tmp_path, monkeypatch):
    key = b"p" * 32
    fingerprint = hashlib.sha256(key).hexdigest()

    class Publisher:
        def __init__(self, key, namespace, official_source):
            self.namespace, self.official_source, self.public_key = namespace, official_source, b"p" * 32

    promote = Mock()

    def copy_payload(primary, bundle, **kwargs):
        bundle.mkdir()
        shutil.copyfile(primary, bundle / "model.safetensors")

    promote.side_effect = copy_payload
    for module, value in {
        "cryptography.hazmat.primitives.serialization": SimpleNamespace(load_pem_private_key=lambda *a, **kw: object()),
        "ignition.preparation.protection": SimpleNamespace(Publisher=Publisher),
        "ignition.preparation.core_snapshot": SimpleNamespace(payload_promote=promote),
    }.items():
        monkeypatch.setitem(sys.modules, module, value)
    selection = {"core_id": "fixture-core", "envelope_sha256": "fixture-envelope", "license": {"name": "MIT"},
                 "official_source": "https://huggingface.co/production/core"}
    verify = Mock(return_value=[selection, selection])
    monkeypatch.setattr(container, "verify", verify)
    source = tmp_path / "source"
    source.mkdir()
    (source / "model.safetensors").write_bytes(b"native payload")
    (source / "publisher.json").write_text(json.dumps([{"namespace": "local-development", "public_key": [0] * 32}]))
    settings = {"source": str(source), "staging_root": str(tmp_path / "publications"), "namespace": "production", "name": "Production",
                "repo": "production/core", "key": base64.b64encode(b"private-key").decode(), "world": 2, "provenance": {"fixture": True},
                "expected_fingerprint": fingerprint}
    return source, settings, promote, verify


def test_promotion_preserves_documents_and_reuses_complete_production_bundle(stage_setup):
    source, settings, promote, verify = stage_setup
    assets = {
        "README.md": b"Reviewed model card with qualification details",
        "LICENSE.model.md": b"MIT License: complete original copyright and terms",
        "THIRD_PARTY_NOTICES.md": b"Full attribution",
        "qualification.json": b'{"ok":true}',
        "third-party-notices.tar.gz": b"full archive bytes",
        "licenses/upstream.txt": b"upstream license",
    }
    for name, data in assets.items():
        path = source / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)
    output, fingerprint = container.stage(settings)
    assert fingerprint == settings["expected_fingerprint"]
    assert promote.call_count == 1 and verify.call_count == 2
    for name, data in assets.items():
        assert (output / name).read_bytes() == data
    expected = json.loads((output / "sparkrun-manifest.json").read_text())
    assert expected == container.manifest(output)
    reused, _ = container.stage({**settings, "source": str(output)})
    assert reused == output
    assert promote.call_count == 1
    assert json.loads((output / "sparkrun-manifest.json").read_text()) == expected


def test_signing_fingerprint_mismatch_stops_before_native_verification_or_staging(stage_setup):
    source, settings, promote, verify = stage_setup
    with pytest.raises(ValueError, match="expected publisher fingerprint"):
        container.stage({**settings, "expected_fingerprint": "0" * 64})
    promote.assert_not_called()
    verify.assert_not_called()
    assert not Path(settings["staging_root"]).exists()


def test_existing_review_bundle_tampering_is_not_restaged(stage_setup):
    source, settings, promote, verify = stage_setup
    output, _ = container.stage(settings)
    (output / "README.md").write_text("changed after review")
    with pytest.raises(ValueError, match="integrity mismatch"):
        container.stage(settings)
    assert promote.call_count == 1
