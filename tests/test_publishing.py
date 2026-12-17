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
    selection = {"tensor_parallel": 2, "hardware": "gb10", "core_id": "fixture-core", "envelope_sha256": "fixture-envelope", "license": {"name": "MIT"},
                 "official_source": "https://huggingface.co/production/core"}
    verify = Mock(return_value=[selection, selection])
    monkeypatch.setattr(container, "verify", verify)
    monkeypatch.setattr(container.subprocess, "run", lambda *a, **kw: SimpleNamespace(
        returncode=0, stdout=json.dumps({"core": {"signatures_verified": True},
                                       "preparation": {"checkpoint_repository": "checkpoint/source"}}).encode()))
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


def test_hash_progress_reports_real_read_bytes_without_changing_manifest(tmp_path, monkeypatch, capsys):
    (tmp_path / 'a').write_bytes(b'abcdefgh')
    (tmp_path / 'b').write_bytes(b'z')
    (tmp_path / 'sparkrun-manifest.json').write_text('excluded')
    monkeypatch.setattr(container, '_HASH_CHUNK_BYTES', 3)
    ticks = iter(range(0, 1000, 11))
    monkeypatch.setattr(container.time, 'monotonic', lambda: next(ticks))
    result = container.manifest(tmp_path, message='Hashing source core')
    captured = capsys.readouterr()
    assert captured.out == ''
    assert result == {name: {'size': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
                      for name, data in [('a', b'abcdefgh'), ('b', b'z')]}
    events = [json.loads(line.removeprefix('SPARKRUN_FLARE_PROGRESS ')) for line in captured.err.splitlines()]
    assert all(e['stage'] == 'publication_hash' and e['total'] == 9 for e in events)
    counts = [e['bytes'] for e in events]
    assert counts == sorted(counts) and counts[0] == 0 and counts[-1] == 9
    assert any(0 < count < 9 for count in counts)


def test_upload_reports_hash_metadata_network_and_commit_as_distinct_phases(tmp_path, monkeypatch, capsys):
    (tmp_path / 'model.safetensors').write_bytes(b'verified core')
    expected = container.manifest(tmp_path)
    (tmp_path / 'sparkrun-manifest.json').write_text(json.dumps(expected))
    capsys.readouterr()
    calls = []

    class Api:
        def __init__(self, token):
            assert token == 'private-token-marker'

        def model_info(self, repo):
            return SimpleNamespace(sha='parent-snapshot')

        def preupload_lfs_files(self, repo, operations, **kwargs):
            assert len(operations) == 2
            calls.append('upload')

        def create_commit(self, repo, **kwargs):
            assert kwargs['parent_commit'] == 'parent-snapshot'
            calls.append('commit')
            return SimpleNamespace(oid='new-snapshot')

    monkeypatch.setitem(sys.modules, 'huggingface_hub', SimpleNamespace(HfApi=Api, CommitOperationAdd=lambda **kw: kw))
    monkeypatch.setitem(sys.modules, 'huggingface_hub.errors', SimpleNamespace(HfHubHTTPError=type('HubError', (Exception,), {})))
    assert container.upload(tmp_path, {'repo': 'org/model', 'hf_token': 'private-token-marker'}) == 'new-snapshot'
    captured = capsys.readouterr()
    assert captured.out == '' and 'private-token-marker' not in captured.err
    events = [json.loads(line.removeprefix('SPARKRUN_FLARE_PROGRESS ')) for line in captured.err.splitlines()]
    stages = [e['stage'] for e in events]
    assert stages[0] == 'publication_repository'
    assert stages.index('publication_hash') < stages.index('publication_upload_metadata') < stages.index('publication_upload')
    assert stages.index('publication_upload') < stages.index('publication_commit') < stages.index('publication_complete')
    assert calls == ['upload', 'commit']
    uploaded = next(e for e in events if e['stage'] == 'publication_upload')
    assert 'bytes' not in uploaded and 'total' not in uploaded  # Local hash bytes are not uploaded bytes.
    metadata = [e for e in events if e['stage'] == 'publication_upload_metadata']
    assert metadata[-1]['bytes'] == metadata[-1]['total'] == sum(p.stat().st_size for p in tmp_path.iterdir())


@pytest.mark.parametrize('hardware,extra_tags', [('gb10', ['gb10']), ('other-gpu', [])])
def test_default_card_uses_authenticated_checkpoint_and_hardware(tmp_path, monkeypatch, hardware, extra_tags):
    import yaml

    inspect = Mock(return_value=SimpleNamespace(returncode=0, stdout=json.dumps({
        'core': {'signatures_verified': True},
        'preparation': {'checkpoint_repository': 'deepseek-ai/DeepSeek-V4.1-Flash-1214'},
    }).encode()))
    monkeypatch.setattr(container.subprocess, 'run', inspect)
    card = container.default_model_card(tmp_path, tmp_path / 'publisher.json',
                                        [{'tensor_parallel': 4, 'hardware': hardware}], {'name': 'MIT'})
    assert card.startswith('---\n')
    metadata = yaml.safe_load(card.split('---', 2)[1])
    assert metadata['license'] == 'mit'
    assert metadata['base_model'] == 'deepseek-ai/DeepSeek-V4.1-Flash-1214'
    assert metadata['base_model_relation'] == 'quantized'
    assert metadata['tags'] == ['flare', *extra_tags]
    assert '--publisher-keys' in inspect.call_args.args[0]
    assert '--tensor-parallel' in inspect.call_args.args[0]


def test_default_card_does_not_invent_a_base_model_or_license_identifier(tmp_path, monkeypatch):
    import yaml

    inspect = SimpleNamespace(returncode=0, stdout=json.dumps({
        'core': {'signatures_verified': True}, 'preparation': {'checkpoint_repository': '/local/private/checkpoint'},
    }).encode())
    monkeypatch.setattr(container.subprocess, 'run', lambda *a, **kw: inspect)
    card = container.default_model_card(tmp_path, tmp_path / 'profile.json', [{'tensor_parallel': 1}],
                                        {'name': 'Custom "license"', 'link': 'https://example.org/license'})
    metadata = yaml.safe_load(card.split('---', 2)[1])
    assert 'base_model' not in metadata and '/local/private' not in card
    assert metadata['license'] == 'other' and metadata['license_name'] == 'Custom "license"'
    assert metadata['license_link'] == 'https://example.org/license'
    inspect.stdout = json.dumps({'core': {'signatures_verified': False}}).encode()
    with pytest.raises(ValueError, match='authenticated'):
        container.default_model_card(tmp_path, tmp_path / 'profile.json', [{'tensor_parallel': 1}], {'name': 'MIT'})


def test_http_error_detail_is_useful_without_credentials_or_signed_urls():
    settings = {'hf_token': 'hf_liveSecret', 'key': 'private-key-base64', 'password': 'passphrase-base64'}
    response = SimpleNamespace(status_code=400, json=lambda: {'error': (
        'Commit rejected: payload too large. hf_liveSecret private-key-base64 passphrase-base64\n'
        'Bearer opaque-auth https://upload.example/payload?signature=private-query\x1b'
    )})
    error = RuntimeError('Untrusted SDK repr with secrets must not be printed')
    error.response = response
    message = container.failure_details(error, settings)
    assert 'HTTP 400' in message and 'payload too large' in message
    for value in (*settings.values(), 'opaque-auth', 'private-query', 'Untrusted SDK', '\n', '\x1b'):
        assert value not in message
    assert container.failure_details(ValueError('private SDK text'), settings) == ''


def test_http_error_without_json_reports_only_status():
    def non_json():
        raise ValueError('HTML proxy body must not be printed')

    error = RuntimeError('do not print')
    error.response = SimpleNamespace(status_code=502, json=non_json)
    assert container.failure_details(error, {}) == 'HTTP 502'
