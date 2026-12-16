"""Local reuse verifies every selected host before activation, concurrently."""

import json
import threading
from unittest.mock import Mock

import pytest

from sparkrun.transports.session import HostCommandResult
from sparkrun_flare import artifacts, _compat
from test_recipe import self_recipe as self_recipe, context


@pytest.fixture
def local_capture(self_recipe, monkeypatch):
    operation = context(self_recipe(4, model="org/checkpoint", flare={"prepare": {}}))
    operation.plan.host_list = ("head", "peer1", "peer2", "peer3")
    facts = {h: {"root": "/cache/" + h, "uid": 1000, "gid": 1000} for h in operation.plan.host_list}
    session = Mock()
    monkeypatch.setattr(_compat, "scope_operation", lambda *a, **k: (None, {}))
    monkeypatch.setattr(artifacts, "open_cluster_host_session", lambda *a, **k: session)
    monkeypatch.setattr(artifacts, "intent", lambda *a: "a" * 32)
    state = {"facts": facts, "key": "b" * 32, "image": "fixture:serve", "preparation_image": "fixture:prepare", "source": "prepare"}
    return operation, facts, session, state


@pytest.mark.parametrize("verify", [False, True])
def test_local_lookup_checks_all_hosts_concurrently(local_capture, monkeypatch, verify):
    operation, facts, session, state = local_capture
    barrier = threading.Barrier(4)
    visited = []

    def check(owned_session, host, action, settings):
        assert owned_session is session
        assert action == ("check" if verify else "read")
        assert settings["root"] == facts[host]["root"]
        visited.append(host)
        barrier.wait(timeout=5)
        return {k: state[k] for k in ("key", "image", "preparation_image", "source")}

    monkeypatch.setattr(artifacts, "call", check)
    result = artifacts.lookup(operation, facts, verify=verify)
    assert result["key"] == state["key"]
    assert set(visited) == set(operation.plan.host_list)
    session.close.assert_called_once()


def test_local_native_verification_is_concurrent_and_rank_correct(local_capture, monkeypatch):
    operation, facts, session, state = local_capture
    monkeypatch.setattr(artifacts, "lookup", lambda *a, **k: state)
    stage = Mock()
    monkeypatch.setattr(_compat, "stage_auxiliary_image", stage)
    barrier = threading.Barrier(4)
    visited = []
    import sparkrun.plugins
    resolved = {host: "sha256:" + f"{rank:064x}" for rank, host in enumerate(operation.plan.host_list)}
    resolver = Mock(side_effect=lambda image, host, **kwargs: resolved[host])
    monkeypatch.setattr(sparkrun.plugins, "resolve_distributed_image", resolver)

    def inspect(host, argv, *, timeout):
        rank = operation.plan.host_list.index(host)
        assert argv[argv.index("--rank") + 1] == str(rank)
        assert argv[argv.index("--publisher-keys") + 1].endswith(state["key"] + "/publisher.json")
        assert "--trust-store" in argv and timeout == 7200
        assert argv[argv.index("--entrypoint") + 2] == resolved[host]
        assert argv[argv.index("--pull") + 1] == "never"
        assert argv[argv.index("--env") + 1] == "HOME=/tmp"
        assert argv[argv.index("--workdir") + 1] == "/tmp"
        assert argv[argv.index("--core-cache") + 1] == "/tmp/sparkrun-flare-inspection"
        visited.append(host)
        barrier.wait(timeout=5)
        result = {"core": {"cluster": {"world": 4}}, "ranks": [{"rank": rank}]}
        return HostCommandResult(host, 0, stdout=json.dumps(result).encode())

    session.execute.side_effect = inspect
    assert artifacts.verify_local(operation, state) is state
    assert set(visited) == set(operation.plan.host_list)
    stage.assert_called_once_with(operation, state["image"], serving=True)
    assert resolver.call_count == 4
    for host in operation.plan.host_list:
        resolver.assert_any_call(state["image"], host, ssh_kwargs={}, session=session)
    session.close.assert_called_once()


def test_layout_scoped_member_lookup_reads_only_head(local_capture, monkeypatch):
    from dataclasses import replace
    operation, facts, session, state = local_capture
    operation = replace(operation, options=replace(operation.options, strategy_options={
        "flare_capture_layout": {"group": "a" * 32, "lcm_shards": 12},
    }))
    visits = []
    def read(owned_session, host, action, settings):
        visits.append(host)
        return {**{k: state[k] for k in ("key", "image", "preparation_image", "source")}, "head_only": True}
    monkeypatch.setattr(artifacts, "call", read)
    result = artifacts.lookup(operation, facts)
    assert result["artifact"]["head_only"]
    assert visits == ["head"]


def test_head_only_member_native_verifies_all_ranks_on_head(local_capture, monkeypatch):
    operation, facts, session, state = local_capture
    state["artifact"] = {"head_only": True}
    monkeypatch.setattr(artifacts, "lookup", lambda *a, **k: state)
    monkeypatch.setattr(_compat, "stage_auxiliary_image", Mock())
    import sparkrun.plugins
    monkeypatch.setattr(sparkrun.plugins, "resolve_distributed_image", lambda *a, **kw: "sha256:fixture")
    visits = []
    def inspect(host, argv, **kwargs):
        rank = int(argv[argv.index("--rank") + 1])
        visits.append((host, rank))
        return HostCommandResult(host, 0, stdout=json.dumps({"core": {"cluster": {"world": 4}}, "ranks": [{"rank": rank}]}).encode())
    session.execute.side_effect = inspect
    artifacts.verify_local(operation, state)
    assert sorted(visits) == [("head", rank) for rank in range(4)]
