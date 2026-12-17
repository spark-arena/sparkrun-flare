"""Benchmark forwarding and GPU acquisition happen without a serving launch."""

from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sparkrun.api import RunOptions
from sparkrun.plugins import ExecutionContext
from sparkrun_flare import benchmark, publishing
from test_recipe import self_recipe as self_recipe


@dataclass(frozen=True)
class Plan:
    recipe: object
    host_list: tuple = ("head", "peer")
    cluster: object = None
    offline: object = None


@pytest.fixture
def bench_setup(self_recipe, monkeypatch):
    recipe = self_recipe(
        model="checkpoint/source",
        model_revision="a" * 40,
        flare={"prepare": {"max_concurrency": 1, "prefill_chunk_size": 2048, "checkpoint_config": {"max_position_embeddings": 10000000}}},
    )
    options = RunOptions(recipe=recipe, trust=True)
    ctx = ExecutionContext(options=options, plan=Plan(recipe), sctx=None)
    facts = {"head": {"root": "/cache/flare", "platform": "linux/arm64", "uid": 1000, "gid": 1000}}
    monkeypatch.setattr(benchmark.operations, "context", lambda *a, **kw: ctx)
    monkeypatch.setattr(benchmark, "require_preparation_trust", lambda *a: None)
    monkeypatch.setattr(benchmark, "inventory", lambda operation: facts)
    monkeypatch.setattr(benchmark, "scope_operation", lambda *a, **kw: (SimpleNamespace(config=None), {}))
    monkeypatch.setattr("sparkrun_flare._compat.scope_operation", lambda *a, **kw: (SimpleNamespace(config=None), {}))
    monkeypatch.setattr(benchmark, "stage_auxiliary_image", lambda *a: None)
    monkeypatch.setattr("sparkrun_flare.builder.FlareBuilder.prepare", lambda *a, **kw: "prepare:immutable")
    monkeypatch.setattr(benchmark, "preparation_seccomp", lambda: "{}")
    monkeypatch.setattr(benchmark, "resolve_hf_token", lambda: "private-hf-token")
    monkeypatch.setattr(benchmark, "host_call", Mock())
    base = Mock()
    base.execute.return_value = SimpleNamespace(returncode=0)
    monkeypatch.setattr(benchmark, "open_cluster_host_session", lambda *a, **kw: base)
    sessions = []

    class Managed:
        def __init__(self, *a, **kw):
            self.seeded_hosts = set()
            self.acquire, self.close = Mock(), Mock()
            self.configure_checkpoint_cache, self.checkpoint_result = Mock(), Mock()
            sessions.append(self)

        def checkpoint_options(self, host, target, config):
            return {"target": target, "config": config}

        def docker(self, host, argv, *, gpu=False):
            return ["docker", "run", *(["--gpu-enabled"] if gpu else []), *argv]

    monkeypatch.setattr(benchmark, "ManagedSession", Managed)
    stream = Mock(return_value=SimpleNamespace(returncode=0, stdout=b"bench result", stderr=b"bench progress"))
    monkeypatch.setattr(benchmark, "host_command", stream)
    return options, base, sessions, stream


def test_bench_prepares_checkpoint_then_runs_only_on_head(bench_setup):
    options, base, sessions, stream = bench_setup
    result = benchmark.run(options, ["--contexts", "128", "--max-concurrency", "2", "--future-flag=1"], sctx=None, timeout=99)
    assert result["host"] == "head" and result["stdout"] == "bench result"
    assert stream.call_count == 2
    sessions[0].configure_checkpoint_cache.assert_called_once()
    sessions[0].checkpoint_result.assert_called_once()
    checkpoint = stream.call_args_list[0].args[2]
    bench = stream.call_args_list[1].args[2]
    assert "--gpu-enabled" not in checkpoint and "--gpu-enabled" in bench
    assert ["ignition", "bench"] == bench[bench.index("ignition") : bench.index("ignition") + 2]
    assert bench[-1].startswith("/sparkrun-flare/checkpoints/")
    assert bench[bench.index("--max-concurrency") + 1] == "1"
    assert bench[bench.index("--future-flag=1") - 1] == "2"
    assert "private-hf-token" not in str(bench)
    assert base.execute.call_args.args[1][-2] == "preflight"
    sessions[0].close.assert_called_once()


def test_busy_gpu_fails_before_checkpoint_or_benchmark(bench_setup):
    options, base, sessions, stream = bench_setup
    base.execute.return_value = SimpleNamespace(returncode=1, stderr=b"GPU busy")
    with pytest.raises(RuntimeError, match="GPU busy"):
        benchmark.run(options, ["--prefill"], sctx=None, timeout=99)
    stream.assert_not_called()
    sessions[0].close.assert_called_once()


def test_upstream_help_never_downloads_or_acquires_gpu(bench_setup):
    options, base, sessions, stream = bench_setup
    benchmark.run(options, ["--help"], sctx=None, timeout=99)
    base.execute.assert_not_called()
    assert stream.call_count == 1
    assert "--gpu-enabled" not in stream.call_args.args[2]
    sessions[0].close.assert_called_once()


@pytest.mark.parametrize("args", [["--config=other"], ["--gpus", "1"], ["--ranks=4"], ["--", "another/model"]])
def test_managed_benchmark_routing_cannot_be_overridden(self_recipe, args):
    with pytest.raises(ValueError, match="manage"):
        benchmark.arguments(self_recipe(model="checkpoint/source"), args, key="a" * 32)


@pytest.mark.parametrize("recorded", [False, True])
def test_publish_sends_secrets_only_on_stdin_and_cleans_owned_container(self_recipe, monkeypatch, recorded):
    import base64
    import json

    recipe = self_recipe(model="checkpoint/source")
    options = RunOptions(recipe=recipe, trust=True)
    ctx = ExecutionContext(options=options, plan=Plan(recipe, ("head", "peer1", "peer2", "peer3")), sctx=None)
    monkeypatch.setattr(publishing.operations, "context", lambda *a, **kw: ctx)
    trust = Mock()
    monkeypatch.setattr(publishing, "require_preparation_trust", trust)
    monkeypatch.setattr(
        publishing, "inventory", lambda *a: {"head": {"root": "/private-cache", "uid": 1000, "gid": 1000, "platform": "linux/arm64"}}
    )
    state = {"preparation_image": "prepare:immutable", "key": "f" * 32, "artifact": {"world": 4}} if recorded else None
    monkeypatch.setattr(publishing.artifacts, "lookup", lambda *a: state)
    monkeypatch.setattr(publishing.artifacts, "call", Mock())
    monkeypatch.setattr(publishing, "scope_operation", lambda *a, **kw: (SimpleNamespace(config=None), {}))
    monkeypatch.setattr("sparkrun_flare._compat.scope_operation", lambda *a, **kw: (SimpleNamespace(config=None), {}))
    build = Mock(return_value="prepare:immutable")
    monkeypatch.setattr("sparkrun_flare._compat.build_flare_image", build)
    stage = Mock()
    monkeypatch.setattr(publishing, "stage_auxiliary_image", stage)
    monkeypatch.setattr(publishing, "resolve_hf_token", lambda: "private-hf-token")
    session = Mock(spec=("execute", "close"))
    token = "a" * 32
    monkeypatch.setattr(publishing.uuid, "uuid4", lambda: SimpleNamespace(hex=token))
    session.execute.side_effect = [
        SimpleNamespace(returncode=0, stdout=json.dumps({"source": "/private-cache/publications/.inputs/" + token}).encode()),
        SimpleNamespace(returncode=0, stdout=json.dumps({"path": "/publications/a", "revision": "b" * 40}).encode()),
        SimpleNamespace(returncode=0, stderr=b""),
        SimpleNamespace(returncode=0),
    ]
    monkeypatch.setattr(publishing, "open_cluster_host_session", lambda *a, **kw: session)
    result = publishing.publish(
        options,
        repo="fixture/core",
        artifact="/existing/bundle",
        namespace="fixture",
        name="Fixture",
        secret={"key": b"private-signing-key", "password": b"password"},
        create_repo=False,
        sctx=None,
    )
    trust.assert_called_once_with(ctx)
    source_call = session.execute.call_args_list[0]
    staged = json.loads(source_call.kwargs["input_data"])
    assert set(staged) == {"root", "source", "token"} and staged["source"] == "/existing/bundle"
    call = session.execute.call_args_list[1]
    command, settings = call.args[1], json.loads(call.kwargs["input_data"])
    assert b"private-signing-key" == base64.b64decode(settings["key"])
    assert "private-hf-token" not in str(command) and "private-signing-key" not in str(command)
    name = command[command.index("--name") + 1]
    assert session.execute.call_args_list[2].args[1] == ["docker", "rm", "-f", name]
    assert session.execute.call_args_list[3].args[1][-1] == "cleanup"
    assert settings["source"] == "/publications/.inputs/" + token
    assert settings["profile"] == settings["source"] + "/publisher.json"
    assert not any("dst=/source," in arg for arg in command)
    assert result["path"] == "/private-cache/publications/a"
    assert ctx.plan.host_list == ("head", "peer1", "peer2", "peer3")
    assert stage.call_args.args[0].plan.host_list == ("head",)
    assert stage.call_args.args[1] == "prepare:immutable"
    assert settings["world"] == 4  # Image scope must not truncate core verification or publication.
    assert command[command.index("--ulimit") + 1] == "nofile=65536:65536"
    if recorded:
        build.assert_not_called()
    else:
        assert build.call_args.args[0].plan.host_list == ("head",)
        assert build.call_args.args[1]["kind"] == "prepare"
