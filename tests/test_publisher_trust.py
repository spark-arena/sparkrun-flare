"""Interactive publisher consent and persistent controller trust."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from types import SimpleNamespace

import click
from click.testing import CliRunner
import pytest

from sparkrun_flare import publisher_trust
from test_download import PROFILE, FINGERPRINT, DOWNLOAD


@pytest.fixture
def trust_fixture(tmp_path, monkeypatch):
    path = tmp_path / "config/flare/publishers.json"
    monkeypatch.setattr(publisher_trust, "trust_path", lambda context: path)
    context = SimpleNamespace(sctx=None, plan=SimpleNamespace(recipe=SimpleNamespace(model="org/core")))
    plan = {
        "publisher": PROFILE[0],
        "official_source": "https://huggingface.co/org/core",
        "license": {"name": "Apache-2.0", "link": "https://example.org/license"},
    }
    return path, context, plan


def invoke(context, plan, *, options=DOWNLOAD, explicit=False, answer="y\n"):
    @click.command()
    def command():
        publisher_trust.authorize(context, options, plan, explicit=explicit)

    return CliRunner().invoke(command, input=answer)


def test_yes_prompts_with_verified_identity_and_persists_key(trust_fixture, monkeypatch):
    path, context, plan = trust_fixture
    monkeypatch.setattr(publisher_trust, "interactive", lambda: True)
    result = invoke(context, plan)
    assert result.exit_code == 0, result.output
    for detail in ("Fixture", "example", FINGERPRINT, "Apache-2.0", "https://example.org/license", "[y/N]"):
        assert detail in result.output
    stored = json.loads(path.read_text())
    assert stored["publishers"] == [{"name": "Fixture", "namespace": "example", "fingerprint": FINGERPRINT, "public_key": list(range(32))}]
    assert not path.stat().st_mode & 0o077
    monkeypatch.setattr(publisher_trust, "interactive", lambda: pytest.fail("remembered key must not prompt"))
    assert invoke(context, plan).exit_code == 0
    assert len(json.loads(path.read_text())["publishers"]) == 1


@pytest.mark.parametrize("answer", ["n\n", "\n", ""])
def test_decline_blank_or_eof_does_not_trust_publisher(trust_fixture, monkeypatch, answer):
    path, context, plan = trust_fixture
    monkeypatch.setattr(publisher_trust, "interactive", lambda: True)
    result = invoke(context, plan, answer=answer)
    assert result.exit_code != 0
    assert not path.exists()


def test_noninteractive_requires_explicit_consent(trust_fixture, monkeypatch):
    path, context, plan = trust_fixture
    monkeypatch.setattr(publisher_trust, "interactive", lambda: False)
    result = invoke(context, plan)
    assert isinstance(result.exception, RuntimeError)
    assert "dangerously_approve_key" in str(result.exception)
    assert not path.exists()
    context.options = SimpleNamespace(yes=True, trust=True)
    assert invoke(context, plan).exit_code != 0
    result = invoke(context, plan, explicit=True)
    assert result.exit_code == 0
    assert path.exists()
    assert invoke(context, plan).exit_code == 0


@pytest.mark.parametrize("change", ["key", "namespace"])
def test_different_fingerprint_or_namespace_prompts_again(trust_fixture, monkeypatch, change):
    path, context, plan = trust_fixture
    publisher_trust.authorize(context, DOWNLOAD, plan, explicit=True)
    publisher = dict(plan["publisher"])
    options = dict(DOWNLOAD)
    if change == "key":
        publisher["public_key"] = list(range(1, 33))
        options["publisher_fingerprint"] = hashlib.sha256(bytes(publisher["public_key"])).hexdigest()
    else:
        publisher["namespace"] = "another"
        options["publisher_namespace"] = "another"
    monkeypatch.setattr(publisher_trust, "interactive", lambda: True)
    assert invoke(context, {**plan, "publisher": publisher}, options=options, answer="n\n").exit_code != 0
    assert len(json.loads(path.read_text())["publishers"]) == 1
    assert invoke(context, {**plan, "publisher": publisher}, options=options).exit_code == 0
    assert len(json.loads(path.read_text())["publishers"]) == 2


def test_authentication_mismatch_never_prompts_or_persists(trust_fixture, monkeypatch):
    path, context, plan = trust_fixture
    monkeypatch.setattr(publisher_trust, "interactive", lambda: pytest.fail("unverified key must not prompt"))
    bad = {**plan, "publisher": {**PROFILE[0], "public_key": [0] * 32}}
    with pytest.raises(ValueError, match="authenticated publisher"):
        publisher_trust.authorize(context, DOWNLOAD, bad, explicit=True)
    assert not path.exists()


def test_concurrent_explicit_acceptance_keeps_one_record(trust_fixture):
    path, context, plan = trust_fixture
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: publisher_trust.authorize(context, DOWNLOAD, plan, explicit=True), range(8)))
    assert len(json.loads(path.read_text())["publishers"]) == 1
