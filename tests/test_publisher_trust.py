"""Publisher consent through public request/response callbacks without a terminal."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from types import SimpleNamespace

import pytest

from sparkrun.api import ConfirmationRequired, ConfirmationResponse, confirmation_scope
from sparkrun_flare import publisher_trust
from test_download import PROFILE, FINGERPRINT, DOWNLOAD


@pytest.fixture
def trust_fixture(tmp_path, monkeypatch):
    path = tmp_path / "config/flare/publishers.json"
    monkeypatch.setattr(publisher_trust, "trust_path", lambda context: path)
    context = SimpleNamespace(
        sctx=SimpleNamespace(operation=None, confirmation_handler=None), plan=SimpleNamespace(recipe=SimpleNamespace(model="org/core"))
    )
    plan = {
        "publisher": PROFILE[0],
        "official_source": "https://huggingface.co/org/core",
        "license": {"name": "Apache-2.0", "link": "https://example.org/license"},
    }
    return path, context, plan


def test_api_approval_discloses_verified_identity_and_remembers_key(trust_fixture):
    path, context, plan = trust_fixture
    requests = []

    def handler(request):
        requests.append(request)
        return ConfirmationResponse(request.request_id, True)

    with confirmation_scope(handler, sctx=context.sctx):
        publisher_trust.authorize(context, DOWNLOAD, plan)
        publisher_trust.authorize(context, DOWNLOAD, plan)
    assert len(requests) == 1
    request = requests[0]
    assert request.source == "flare" and request.kind == "publisher_trust" and request.default is False
    text = str(request.details)
    for detail in ("Fixture", "example", FINGERPRINT, "Apache-2.0", "https://example.org/license", "org/core"):
        assert detail in text
    assert len(json.loads(path.read_text())["publishers"]) == 1
    assert not path.stat().st_mode & 0o077
    publisher_trust.authorize(context, DOWNLOAD, plan)  # remembered consent needs no handler


@pytest.mark.parametrize("recipe_trust", [False, True])
def test_missing_handler_and_general_recipe_trust_do_not_approve(trust_fixture, recipe_trust):
    path, context, plan = trust_fixture
    context.options = SimpleNamespace(yes=True, trust=recipe_trust)
    with pytest.raises(ConfirmationRequired):
        publisher_trust.authorize(context, DOWNLOAD, plan)
    assert not path.exists()
    publisher_trust.authorize(context, DOWNLOAD, plan, explicit=True)
    assert len(json.loads(path.read_text())["publishers"]) == 1


@pytest.mark.parametrize("answer", [False, "mismatch", "timeout", "cancel"])
def test_refusal_or_invalid_response_never_persists(trust_fixture, answer):
    path, context, plan = trust_fixture

    def handler(request):
        if answer == "timeout":
            raise TimeoutError("expired")
        if answer == "cancel":
            raise InterruptedError("cancelled")
        return ConfirmationResponse("wrong" if answer == "mismatch" else request.request_id, False)

    with confirmation_scope(handler, sctx=context.sctx), pytest.raises((RuntimeError, ValueError, TimeoutError, InterruptedError)):
        publisher_trust.authorize(context, DOWNLOAD, plan)
    assert not path.exists()


@pytest.mark.parametrize("change", ["key", "namespace"])
def test_new_fingerprint_or_namespace_requires_new_consent(trust_fixture, change):
    path, context, plan = trust_fixture
    publisher_trust.authorize(context, DOWNLOAD, plan, explicit=True)
    publisher, options = dict(plan["publisher"]), dict(DOWNLOAD)
    if change == "key":
        publisher["public_key"] = list(range(1, 33))
        options["publisher_fingerprint"] = hashlib.sha256(bytes(publisher["public_key"])).hexdigest()
    else:
        publisher["namespace"] = "another"
        options["publisher_namespace"] = "another"
    with pytest.raises(ConfirmationRequired):
        publisher_trust.authorize(context, options, {**plan, "publisher": publisher})
    with confirmation_scope(lambda r: ConfirmationResponse(r.request_id, True)):
        publisher_trust.authorize(context, options, {**plan, "publisher": publisher})
    assert len(json.loads(path.read_text())["publishers"]) == 2


def test_authentication_mismatch_never_requests_consent(trust_fixture):
    path, context, plan = trust_fixture
    bad = {**plan, "publisher": {**PROFILE[0], "public_key": [0] * 32}}
    with confirmation_scope(lambda r: pytest.fail("unverified key must not prompt")), pytest.raises(ValueError, match="authenticated"):
        publisher_trust.authorize(context, DOWNLOAD, bad, explicit=True)
    assert not path.exists()


def test_concurrent_explicit_acceptance_keeps_one_record(trust_fixture):
    path, context, plan = trust_fixture
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: publisher_trust.authorize(context, DOWNLOAD, plan, explicit=True), range(8)))
    assert len(json.loads(path.read_text())["publishers"]) == 1
