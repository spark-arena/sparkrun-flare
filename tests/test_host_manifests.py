"""Receipt compatibility and unsafe/changed payload rejection for host hashing."""

import hashlib
import json
import os
from pathlib import Path

import pytest

from sparkrun_flare import _artifact_host, _prepare_host


@pytest.fixture(params=["prepare", "record"])
def package_check(tmp_path, request):
    root = tmp_path / "cache"
    root.mkdir(mode=0o700)
    key, intent = "a" * 32, "b" * 32
    package = root / "packages" / key
    (package / "payloads").mkdir(parents=True)
    contents = {"model.safetensors": b"abc", "empty": b"", "payloads/weights": b"abcdefgh" * (1024 * 1024 + 1)}
    expected = {}
    for name, data in contents.items():
        (package / name).write_bytes(data)
        expected[name] = {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    os.link(package / "payloads/weights", package / "alias")
    expected["alias"] = expected["payloads/weights"]
    (package / ".sparkrun-flare.json").write_text(json.dumps({"manifest": expected}))
    value = {"version": 1, "intent": intent, "key": key, "image": "serve:fixed", "preparation_image": "prepare:fixed"}
    settings = {"root": str(root), "intent": intent, "record": value}
    _artifact_host.write(settings)

    def check():
        if request.param == "prepare":
            return _prepare_host.manifest({"root": str(package), "filename": "model.safetensors"})
        assert _artifact_host.check(settings) == value
        return expected

    return package, check, expected


def test_manifest_keeps_sha256_receipt_and_hardlink_entries(package_check):
    _, check, expected = package_check
    assert check() == expected
    assert expected["model.safetensors"]["sha256"] == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert expected["empty"]["sha256"] == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


@pytest.mark.parametrize("unsafe", ["symlink", "fifo"])
def test_manifest_rejects_unsafe_entries_before_reading(package_check, unsafe):
    package, check, _ = package_check
    if unsafe == "symlink":
        (package / "unsafe").symlink_to(package / "model.safetensors")
    else:
        os.mkfifo(package / "unsafe")
    with pytest.raises(RuntimeError, match="symlink|file type|special file"):
        check()


def test_manifest_propagates_payload_read_failure(package_check, monkeypatch):
    package, check, _ = package_check
    original = Path.open

    def failed(path, *args, **kwargs):
        if path == package / "payloads/weights":
            raise OSError("payload read failed")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", failed)
    with pytest.raises(OSError, match="payload read failed"):
        check()


def test_large_receipt_settings_use_stdin_with_real_host_helper(tmp_path):
    from sparkrun.transports.session import SshHostSession
    from sparkrun_flare.preparation import _checked, _helper

    stage = tmp_path / "stage"
    (stage / "package").mkdir(parents=True)
    config = tmp_path / "config.toml"
    config.write_text("# fixture\n")
    manifest = {f"payloads/file{i:05d}": {"size": i, "sha256": "ab" * 32} for i in range(5000)}
    settings = {"stage": str(stage), "config": str(config), "manifest": manifest, "fingerprint": "a" * 64}
    assert len(json.dumps(settings)) > 128 * 1024
    session = SshHostSession()
    try:
        _checked(session, "localhost", _helper("stamp", settings))
    finally:
        session.close()
    assert json.loads((stage / "package/.sparkrun-flare.json").read_text())["manifest"] == manifest


def test_managed_large_receipt_settings_map_paths_on_stdin(tmp_path):
    from unittest.mock import Mock
    from sparkrun.transports.session import HostCommandResult
    from sparkrun_flare.managed import ManagedSession
    from sparkrun_flare.preparation import _checked, _helper

    base = Mock()
    base.execute.return_value = HostCommandResult("head", 0)
    session = ManagedSession(base, None, {}, {"head": {"root": str(tmp_path)}}, "prep", "key", 1)
    settings = {"stage": "/sparkrun-flare/stage", "manifest": {"payload": "x" * 200000}}
    _checked(session, "head", _helper("stamp", settings))
    args, kwargs = base.execute.call_args
    assert len(args[1]) == 4 and args[1][-1] == "stamp"
    mapped = json.loads(kwargs["input_data"])
    assert mapped == {**settings, "stage": str(tmp_path / "stage")}
