"""Rank verification receipts retain full scans for new or changed cached files."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from types import SimpleNamespace

import pytest

from sparkrun_flare import _download_host as host
from test_download import settings


@pytest.fixture
def cached_rank(tmp_path, monkeypatch):
    item = settings(tmp_path, "https://example.invalid")
    item["native"] = ["docker", "run", "--rm", "provided:latest"]
    root, _, _, directory = host.layout(item)
    publisher = root / "publishers" / (item["publisher_fingerprint"] + ".json")
    publisher.write_text('[{"key":"fixture-public-key"}]')
    (directory / "model.safetensors").write_bytes(b"signed primary fixture")
    payload = directory / "rank-0.safetensors"
    payload.write_bytes(b"verified weight bytes")
    plan = {"core_id": "core", "envelope_sha256": "envelope", "rank": 0, "tensor_parallel": 2,
            "files": ["model.safetensors", "rank-0.safetensors"]}
    state = {"image": "sha256:" + "a" * 64, "calls": [], "fail": False, "during": None}

    def native(settings, operation):
        state["calls"].append(operation)
        assert settings["native"][-1] == state["image"], "verifier must use the inspected immutable image ID"
        if operation == "verify":
            if state["during"]:
                state["during"]()
            if state["fail"]:
                raise RuntimeError("stored payload digest mismatch")
        return json.loads(json.dumps(plan))

    monkeypatch.setattr(host, "native", native)
    monkeypatch.setattr(host, "verification_image", lambda settings: state["image"])
    receipt = root / "private/verification" / item["key"] / "tp2-rank0.json"
    return SimpleNamespace(item=item, plan=plan, state=state, receipt=receipt, payload=payload, publisher=publisher)


def test_repeat_verification_authenticates_metadata_without_rehashing_payloads(cached_rank, capsys):
    row = cached_rank
    assert host.verify(row.item) == row.plan
    assert row.state["calls"] == ["plan", "verify"]
    assert row.receipt.stat().st_mode & 0o777 == 0o600
    # Setup rewrites the public profile atomically on every launch. Its identical
    # content must not invalidate an otherwise unchanged rank.
    host.atomic(row.publisher, row.publisher.read_bytes())
    assert host.verify(row.item) == row.plan
    assert row.state["calls"] == ["plan", "verify", "plan"]
    assert "native verify reused" in capsys.readouterr().err


@pytest.mark.parametrize("change", ["size", "same-size", "replace", "profile", "revision", "plan", "closure"])
def test_changed_identity_or_rank_files_require_a_full_scan(cached_rank, change):
    row = cached_rank
    host.verify(row.item)
    if change == "size":
        row.payload.write_bytes(b"different size")
    elif change == "same-size":
        before = row.payload.stat()
        row.payload.write_bytes(b"X" * before.st_size)
        os.utime(row.payload, ns=(before.st_atime_ns, before.st_mtime_ns))
        assert row.payload.stat().st_mtime_ns == before.st_mtime_ns
        assert row.payload.stat().st_ctime_ns != before.st_ctime_ns
    elif change == "replace":
        replacement = row.payload.with_suffix(".replacement")
        replacement.write_bytes(row.payload.read_bytes())
        os.replace(replacement, row.payload)
    elif change == "profile":
        row.publisher.write_text('[{"key":"another-fixture-key"}]')
    elif change == "revision":
        row.item["revision"] = "b" * 40
    elif change == "plan":
        row.plan["envelope_sha256"] = "another-envelope"
    elif change == "closure":
        (row.payload.parent / "shared.safetensors").write_bytes(b"shared")
        row.plan["files"].append("shared.safetensors")
    assert host.verify(row.item) == row.plan
    assert row.state["calls"] == ["plan", "verify", "plan", "verify"]


@pytest.mark.parametrize("fault", ["malformed", "version", "permissions", "symlink"])
def test_invalid_receipts_are_replaced_after_a_full_scan(cached_rank, fault):
    row = cached_rank
    host.verify(row.item)
    if fault == "malformed":
        row.receipt.write_text("not JSON")
    elif fault == "version":
        receipt = json.loads(row.receipt.read_text())
        receipt["context"]["format"] = 0
        row.receipt.write_text(json.dumps(receipt))
    elif fault == "permissions":
        row.receipt.chmod(0o644)
    else:
        target = row.receipt.with_suffix(".other")
        row.receipt.rename(target)
        row.receipt.symlink_to(target)
    host.verify(row.item)
    assert row.state["calls"].count("verify") == 2
    assert not row.receipt.is_symlink()
    assert row.receipt.stat().st_mode & 0o777 == 0o600


def test_failed_rescan_does_not_leave_a_reusable_receipt(cached_rank):
    row = cached_rank
    host.verify(row.item)
    row.payload.write_bytes(b"corrupt weights")
    row.state["fail"] = True
    with pytest.raises(RuntimeError, match="digest mismatch"):
        host.verify(row.item)
    assert not row.receipt.exists()
    row.state["fail"] = False
    host.verify(row.item)
    assert row.state["calls"].count("verify") == 3


@pytest.mark.parametrize("change", ["payload", "profile", "plan"])
def test_mutation_during_verification_never_publishes_a_receipt(cached_rank, change):
    row = cached_rank
    if change == "payload":
        row.state["during"] = lambda: row.payload.write_bytes(b"changed during verification")
    elif change == "profile":
        row.state["during"] = lambda: row.publisher.write_text("changed profile")
    else:
        row.state["during"] = lambda: row.plan.update(core_id="changed core")
    with pytest.raises(RuntimeError, match="changed during native verification"):
        host.verify(row.item)
    assert not row.receipt.exists()


def test_concurrent_checks_share_one_full_scan(cached_rank):
    row = cached_rank
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(host.verify, [row.item, row.item])) == [row.plan, row.plan]
    assert row.state["calls"].count("verify") == 1
    assert row.state["calls"].count("plan") == 2


@pytest.mark.parametrize("fault", ["missing", "symlink"])
def test_missing_or_symlinked_payload_never_reuses_a_receipt(cached_rank, fault):
    row = cached_rank
    host.verify(row.item)
    row.payload.unlink()
    if fault == "symlink":
        row.payload.symlink_to(row.publisher)
    with pytest.raises((OSError, RuntimeError)):
        host.verify(row.item)
    assert row.state["calls"].count("verify") == 1


def test_verification_resolves_the_actual_image_id(monkeypatch):
    calls = []
    image = "sha256:" + hashlib.sha256(b"actual-image").hexdigest()

    def run(argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(returncode=0, stdout=image + "\n", stderr="")

    monkeypatch.setattr(host.subprocess, "run", run)
    assert host.verification_image({"native": ["docker", "run", "mutable:latest"]}) == image
    assert calls == [["docker", "image", "inspect", "--format", "{{.Id}}", "mutable:latest"]]


@pytest.mark.parametrize("result", [
    SimpleNamespace(returncode=1, stdout="", stderr="image missing"),
    SimpleNamespace(returncode=0, stdout="mutable:latest", stderr=""),
])
def test_unresolved_image_identity_cannot_reuse_verification(monkeypatch, result):
    monkeypatch.setattr(host.subprocess, "run", lambda *args, **kwargs: result)
    with pytest.raises(RuntimeError, match="cannot resolve native verification image identity"):
        host.verification_image({"native": ["docker", "run", "mutable:latest"]})



def test_same_signed_core_reuses_verification_across_container_updates(cached_rank):
    row = cached_rank
    host.verify(row.item)
    row.state["image"] = "sha256:" + "b" * 64
    # Planner display fields can evolve without changing the authenticated core
    # or the selected rank's file closure.
    row.plan["advisory"] = "metadata returned by another image"
    assert host.verify(row.item) == row.plan
    assert row.state["calls"] == ["plan", "verify", "plan"]
    receipt = json.loads(row.receipt.read_text())
    assert "image" not in receipt["context"]
