"""Managed image/container preparation with real host helpers and package transfers."""

import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time
import tomllib
from types import SimpleNamespace

import pytest

from sparkrun.api import RunOptions
from sparkrun.core.execution import ExecutionContext
from sparkrun.transports.session import HostCommandResult, SshHostSession
from sparkrun_flare import FlareRuntime
from sparkrun_flare import _managed_host, managed
from sparkrun_flare.recipe import FLARE_STRATEGY
from test_recipe import self_recipe as recipe_factory
from test_preparation import fake_tools as preparation_tools

self_recipe = recipe_factory
fake_tools = preparation_tools
PROFILE = [{"name": "Local development signer", "namespace": "local-development", "development": True, "public_key": list(range(32))}]


class Hosts(SshHostSession):
    def __init__(self, events):
        super().__init__()
        self.events = events

    def execute(self, host, argv, **kwargs):
        self.events.append((host, argv))
        if argv[:2] == ["python3", "-c"] and len(argv) == 4 and argv[-1] == "preflight":
            settings = json.loads(kwargs["input_data"])
            assert settings["managed"]
            assert Path(settings["config"]).is_file()
            if Path(settings["target"]).exists():
                return HostCommandResult(host, 1, stderr=b"output exists")
            return HostCommandResult(host, 0, json.dumps({"gpu_uuid": "gpu-" + host, "token_digest": "shared"}).encode())
        return super().execute("localhost", argv, **kwargs)

    def open_process(self, host, argv):
        self.events.append((host, argv))
        return super().open_process("localhost", argv)


@pytest.fixture
def managed_fixture(tmp_path, monkeypatch, self_recipe, fake_tools):
    docker = tmp_path / "docker"
    events_path = tmp_path / "docker.events"
    docker.write_text(f"""#!{sys.executable}
import json, sys, subprocess
from pathlib import Path
args = sys.argv[1:]
with Path({str(events_path)!r}).open('a') as log: log.write(json.dumps(args) + '\\n')
if args[:2] == ['rm', '-f']: sys.exit(0)
mount = args[args.index('--mount') + 1]
root = mount.split('src=', 1)[1].split(',dst=', 1)[0]
index = next(i for i, arg in enumerate(args) if arg.startswith('prep:'))
argv = args[index+1:]
if argv[:2] == ['python', '-c'] and len(argv) > 3:
    Path(root, 'checkpoint-ready').touch()
    print('Checkpoint ready')
    sys.exit(0)
if argv[:2] == ['python', '-c']:
    print({json.dumps(PROFILE)!r})
    sys.exit(0)
argv = [root + arg[len('/sparkrun-flare'):] if arg.startswith('/sparkrun-flare/') else arg for arg in argv]
if argv[0] == 'ignition' and 'export' in argv and not Path(root, 'checkpoint-ready').exists():
    sys.exit('checkpoint must be fetched before multi-host export')
argv[0] = {fake_tools!r}['executable' if argv[0] == 'ignition' else 'flare_executable']
sys.exit(subprocess.call(argv))
""")
    docker.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("HF_TOKEN", "test-private-hf-token")
    events, build_calls = [], []
    from sparkrun_flare import _compat
    import sparkrun.plugins

    monkeypatch.setattr(_compat, "scope_operation", lambda *a, **k: (SimpleNamespace(config=SimpleNamespace()), {}))
    monkeypatch.setattr(_compat, "preparation_cache_dir", lambda *a: str(tmp_path / "hf"))
    monkeypatch.setattr(_compat, "preparation_address", lambda *a, **k: "127.0.0.1")
    # Real head port selection, while plan validation needs an advertised non-loopback address.
    original_host_call = managed.host_call

    def call(session, host, operation, settings, **kwargs):
        if operation == "port":
            return 29630
        return original_host_call(session, host, operation, settings, **kwargs)

    monkeypatch.setattr(managed, "host_call", call)
    monkeypatch.setattr(_compat, "preparation_address", lambda *a, **k: "10.0.0.1")
    monkeypatch.setattr(_compat, "stage_auxiliary_image", lambda ctx, image: build_calls.append(("stage", image)))

    def build(*args, **kwargs):
        build_calls.append(kwargs["builder_context"])
        return "prep:test"

    monkeypatch.setattr("sparkrun_flare.builder.FlareBuilder.prepare", build)

    def factory(*args, **kwargs):
        return Hosts(events)

    monkeypatch.setattr(managed, "open_cluster_host_session", factory)
    monkeypatch.setattr(sparkrun.plugins, "open_cluster_host_session", factory)

    def setup(world=1, **prepare):
        hosts = ("head", "peer")[:world]
        facts = {
            host: {
                "root": str(tmp_path / host / "cache"),
                "platform": "linux/arm64",
                "uid": os.getuid(),
                "gid": os.getgid(),
                "gpu": "gpu-" + host,
                "rdma": True,
            }
            for host in hosts
        }
        recipe = self_recipe(world, model="org/model", model_revision="a" * 40, flare={"prepare": prepare})
        context = ExecutionContext(
            options=RunOptions(recipe=recipe),
            plan=SimpleNamespace(
                recipe=recipe, runtime=FlareRuntime(), host_list=hosts, cluster=SimpleNamespace(), offline=SimpleNamespace(offline=False)
            ),
            sctx=SimpleNamespace(),
        )
        return context, facts

    return setup, events, events_path, build_calls


@pytest.mark.parametrize("world", [1, 2])
def test_managed_capture_reuses_and_keeps_hf_identity(managed_fixture, world):
    setup, events, docker_events, builds = managed_fixture
    context, facts = setup(world)
    before = context.plan.recipe.to_dict()
    state = managed.prepare_managed(context, facts, "serve:test")
    assert state["managed"] and context.plan.recipe.to_dict() == before
    for row in facts.values():
        root = Path(row["root"])
        package = root / "packages" / state["key"]
        assert (package / "model.safetensors").is_file()
        assert (package / ".sparkrun-flare.json").is_file()
        profile = json.loads((root / "public" / state["key"] / "publisher.json").read_text())
        trust = tomllib.loads((root / "public" / state["key"] / "trust.toml").read_text())["trusted"][0]
        assert profile == PROFILE
        assert trust["fingerprint"] == hashlib.sha256(bytes(range(32))).hexdigest()
        assert trust["name"] == PROFILE[0]["name"]
        assert not (root / "private" / state["key"] / "hf.env").exists()
        assert (root.stat().st_mode & 0o077) == 0
        config = tomllib.loads((root / "private" / state["key"] / "config.toml").read_text())
        assert config["paths"]["core_cache"] == "/sparkrun-flare/exports"
        assert "package_cache" not in config["paths"]
    invocations = [json.loads(line) for line in docker_events.read_text().splitlines()]
    exports = [row for row in invocations if "export" in row]
    assert len(exports) == 1
    assert exports[0][-1] == "org/model@" + "a" * 40
    assert "--gpus" in exports[0]
    assert "type=bind,src=/etc/passwd,dst=/etc/passwd,readonly" in exports[0]
    assert all("test-private-hf-token" not in json.dumps(row) for row in invocations)
    assert sum("join" in row for row in invocations) == world - 1
    context.plan.offline.offline = True
    managed.prepare_managed(context, facts, "serve:test")
    later = [json.loads(line) for line in docker_events.read_text().splitlines()]
    assert sum("export" in row for row in later) == 1
    downloads = [row for row in later if "python" in row and "org/model@" + "a" * 40 in row]
    assert len(downloads) == 1
    assert builds[-2]["offline"]
    assert builds[0]["build_settings"]["platform"] == "linux/arm64"
    assert builds[0]["build_settings"]["kind"] == "prepare"


def test_managed_timeout_removes_owned_containers(managed_fixture, fake_tools):
    setup, events, docker_events, _ = managed_fixture
    Path(fake_tools["executable"]).write_text(f"#!{sys.executable}\nimport time\ntime.sleep(30)\n")
    context, facts = setup(timeout=1)
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="timeout"):
        managed.prepare_managed(context, facts, "serve:test")
    assert time.monotonic() - started < 8
    rows = [json.loads(line) for line in docker_events.read_text().splitlines()]
    started_names = {row[row.index("--name") + 1] for row in rows if row[0] == "run"}
    removed_names = {row[2] for row in rows if row[:2] == ["rm", "-f"]}
    assert removed_names == started_names
    assert all(name.startswith("sparkrun-flare-prepare-") for name in removed_names)


def test_managed_default_schema_and_serving_command(self_recipe):
    recipe = self_recipe(model="org/model", model_revision="b" * 40, flare={})
    settings = recipe.plugin_item("flare")
    assert settings["build"]["platform"] == "auto" and settings["build"]["timeout"] == 3600
    assert settings["prepare"] == {"timeout": 7200}
    command = FlareRuntime().generate_command(recipe, {}, False)
    assert "--served-model-name org/model" in command
    assert "/opt/sparkrun-flare/package/model.safetensors" in command
    assert "--trust-store /opt/sparkrun-flare/trust/trust.toml" in command


@pytest.mark.parametrize("world", [1, 4])
def test_managed_serving_uses_writable_native_store_and_preplaced_ranks(self_recipe, world):
    import shlex

    recipe = self_recipe(world, model="org/model", model_revision="b" * 40, flare={})
    runtime = FlareRuntime()
    for rank in range(world):
        command = (
            runtime.generate_command(recipe, {}, False)
            if world == 1
            else runtime.generate_node_command(recipe, {}, "10.0.0.1", world, rank)
        )
        argv = shlex.split(command)
        assert argv[argv.index("--core-cache") + 1] == "/tmp/sparkrun-flare-cores"
        assert "--offline" in argv
        assert argv[argv.index("--tensor-parallel") + 1] == str(world)
        assert ("--prestaged" in argv) is (world > 1)
        assert argv[argv.index("--publisher-keys") + 1] == "/opt/sparkrun-flare/trust/publisher.json"


@pytest.mark.parametrize(
    "prepare",
    [
        {"model": "alias"},
        {"executable": "/bin/ignition"},
        {"config": "/config"},
        {"rendezvous": "10.0.0.1:1"},
        {"port": 65536},
        {"port": 0},
    ],
)
def test_managed_rejects_ambiguous_manual_settings(self_recipe, prepare):
    from sparkrun.core.recipe import RecipeError

    with pytest.raises(RecipeError):
        self_recipe(model="org/model", flare={"prepare": prepare})


def test_managed_trust_refuses_external_or_changed_keys(tmp_path):
    settings = {"root": str(tmp_path), "key": "test", "profile": PROFILE}
    _managed_host.trust(settings)
    with pytest.raises(RuntimeError, match="changed"):
        _managed_host.trust({**settings, "profile": [{**PROFILE[0], "public_key": list(range(1, 33))}]})
    with pytest.raises(ValueError, match="locally generated"):
        _managed_host.trust({**settings, "profile": [{**PROFILE[0], "namespace": "external"}]})


def test_port_selection_checks_explicit_conflicts():
    with socket.socket() as occupied:
        occupied.bind(("127.0.0.1", 0))
        with pytest.raises(OSError):
            _managed_host.port({"address": "127.0.0.1", "port": occupied.getsockname()[1]})
    assert 0 < _managed_host.port({"address": "127.0.0.1"}) <= 65535


@pytest.mark.parametrize("model", ["org/model", "/srv/prepared/package"])
def test_asset_policy_preserves_model_and_skips_core_hf_download(self_recipe, model):
    recipe = self_recipe(model=model)
    ctx = SimpleNamespace(plan=SimpleNamespace(recipe=recipe, host_list=("head", "peer")))
    prepared = FLARE_STRATEGY.finalize_preparation(
        ctx, {"flare.image": "built:image", "flare.package": {"managed": not model.startswith("/")}}
    )
    assert not prepared.assets.prepare_model and not prepared.assets.run_builder
    assert not prepared.assets.distribute_images
    assert prepared.assets.images_by_node == ("built:image", "built:image")
    assert recipe.model == model


def test_cache_key_uses_rank_order_not_probe_completion_order(self_recipe):
    recipe = self_recipe(2, model="org/model")
    facts = {"head": {"platform": "linux/arm64", "gpu": "gpu-head"}, "peer": {"platform": "linux/arm64", "gpu": "gpu-peer"}}
    key = managed.artifact_key(recipe, facts, "image", preparation_image="prep:test", hosts=("head", "peer"))
    assert key == managed.artifact_key(
        recipe, dict(reversed(list(facts.items()))), "image", preparation_image="prep:test", hosts=("head", "peer")
    )
    assert key != managed.artifact_key(recipe, facts, "image", preparation_image="prep:test", hosts=("peer", "head"))
    assert key != managed.artifact_key(
        recipe, facts, "image", preparation_image="prep:test", hosts=("head", "peer"), overrides={"package_filename": "other.safetensors"}
    )


def test_host_lease_refuses_overlap_and_releases_on_session_close(tmp_path):
    from importlib.resources import files

    command = [
        "python3",
        "-c",
        files("sparkrun_flare").joinpath("_managed_host.py").read_text(),
        "lease",
        json.dumps({"root": str(tmp_path / "cache")}),
    ]
    first = SshHostSession()
    second = SshHostSession()
    try:
        lease = first.open_process("localhost", command)
        assert lease.stdout.readline() == b"ready\n"
        blocked = second.execute("localhost", command, input_data=b"", timeout=3)
        assert blocked.returncode != 0
        first.close()
        released = second.execute("localhost", command, input_data=b"", timeout=3)
        assert released.returncode == 0 and released.stdout == b"ready\n"
    finally:
        first.close()
        second.close()


@pytest.mark.parametrize("fault,match", [("mixed", "matching CPU"), ("amd64", "ARM64"), ("rdma", "infiniband")])
def test_inventory_refuses_incompatible_multi_host_capture(self_recipe, monkeypatch, fault, match):
    from sparkrun_flare import _compat

    recipe = self_recipe(2, model="org/model")
    facts = {host: {"platform": "linux/arm64", "rdma": True} for host in ("head", "peer")}
    if fault == "mixed":
        facts["peer"]["platform"] = "linux/amd64"
    elif fault == "amd64":
        for row in facts.values():
            row["platform"] = "linux/amd64"
    else:
        facts["peer"]["rdma"] = False
    ctx = SimpleNamespace(
        options=SimpleNamespace(dry_run=False), plan=SimpleNamespace(recipe=recipe, host_list=("head", "peer"), cluster=None), sctx=None
    )
    monkeypatch.setattr(_compat, "scope_operation", lambda *a, **k: (None, {}))
    monkeypatch.setattr(managed, "open_cluster_host_session", lambda *a, **k: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(managed, "host_call", lambda session, host, *a, **k: facts[host])
    with pytest.raises(ValueError, match=match):
        managed.inventory(ctx)


def test_activation_injects_only_public_state_before_eviction(self_recipe, monkeypatch):
    from sparkrun_flare import _compat
    from sparkrun_flare.executor import FlareDockerExecutor
    from sparkrun.plugins import ActivationContext, PreparedExecution
    from sparkrun.orchestration import executor as executor_module
    from sparkrun.core.cluster_manager import ClusterDefinition
    from sparkrun.core.scheduler import RankAssignment, RankSlot

    recipe = self_recipe(2, model="org/model")
    original = recipe.to_dict()
    hosts = ("head", "peer")
    cluster = ClusterDefinition(name="test", hosts=list(hosts))
    config = SimpleNamespace()
    sctx = SimpleNamespace(variables=None, progress=None)
    plan = SimpleNamespace(
        recipe=recipe,
        runtime=FlareRuntime(),
        cluster=cluster,
        placement=RankAssignment(by_rank=tuple(RankSlot(host, 0) for host in hosts), hosts_used=hosts),
    )
    execution = ExecutionContext(options=RunOptions(recipe=recipe, dry_run=True), plan=plan, sctx=sctx)
    state = {"managed": True, "key": "artifact", "facts": {"head": {"root": "/home/a/cache"}, "peer": {"root": "/home/b/cache"}}}
    activation = ActivationContext(
        execution=execution,
        prepared=PreparedExecution("flare", state=state),
        cluster_id="test",
        hosts=hosts,
        container_image="image",
        images_by_node=("image", "image"),
        effective_cache_dir="/cache/hf",
        serve_port=8000,
        serve_command="exec flare run /package",
    )
    monkeypatch.setattr(_compat, "scope_operation", lambda *a, **k: (SimpleNamespace(config=config), {}))
    monkeypatch.setattr(executor_module, "resolve_executor", lambda **kw: FlareDockerExecutor())
    runtime, kwargs = FLARE_STRATEGY.prepare_activation(activation)
    assert recipe.to_dict() == original and kwargs["recipe"].model == "org/model"
    assert runtime is not plan.runtime
    for host in hosts:
        settings = runtime.executor.for_host(host).config
        assert settings.network == "host" and "/dev/infiniband" in settings.devices
        assert len(settings.volumes) == 2
        assert all(mount.endswith(":ro") and "/private/" not in mount for mount in settings.volumes)
        assert any(state["facts"][host]["root"] + "/packages/artifact" in mount for mount in settings.volumes)
    monkeypatch.setattr(runtime, "run", lambda **kw: 0)
    assert FLARE_STRATEGY.activate(activation, (runtime, kwargs)).rc == 0


def test_failed_lease_does_not_scrub_another_preparations_credentials(managed_fixture):
    from importlib.resources import files

    setup, _, _, _ = managed_fixture
    context, facts = setup()
    key = managed.artifact_key(context.plan.recipe, facts, "serve:test", preparation_image="prep:test", hosts=context.plan.host_list)
    root = Path(facts["head"]["root"])
    owner = SshHostSession()
    try:
        process = owner.open_process(
            "localhost",
            ["python3", "-c", files("sparkrun_flare").joinpath("_managed_host.py").read_text(), "lease", json.dumps({"root": str(root)})],
        )
        assert process.stdout.readline() == b"ready\n"
        token = root / "private" / key / "hf.env"
        token.parent.mkdir(parents=True)
        token.write_text("owned by another preparation")
        with pytest.raises(RuntimeError, match="another managed preparation"):
            managed.prepare_managed(context, facts, "serve:test")
        assert token.read_text() == "owned by another preparation"
    finally:
        owner.close()


def test_preparation_image_change_reexports_with_same_serving_image(managed_fixture, monkeypatch):
    setup, events, docker_events, _ = managed_fixture
    context, facts = setup()
    first = managed.prepare_managed(context, facts, "serve:test")
    monkeypatch.setattr("sparkrun_flare.builder.FlareBuilder.prepare", lambda *args, **kwargs: "prep:changed")
    second = managed.prepare_managed(context, facts, "serve:test")
    assert first["key"] != second["key"]
    invocations = [json.loads(line) for line in docker_events.read_text().splitlines()]
    assert sum("export" in row for row in invocations) == 2
    for state in (first, second):
        assert (Path(facts["head"]["root"]) / "packages" / state["key"] / ".sparkrun-flare.json").is_file()


def direct_copy_session(*, ssh=None, different_roots=False):
    from unittest.mock import Mock

    base = Mock()
    base.execute.return_value = HostCommandResult("head", 0)
    facts = {"head": {"root": "/cache/flare"}, "peer": {"root": "/other/flare" if different_roots else "/cache/flare"}}
    session = managed.ManagedSession(base, None, ssh or {}, facts, "prep:test", "key", 2)
    return session, base


def test_managed_direct_package_copy_uses_owned_session_and_existing_ssh(monkeypatch):
    from unittest.mock import Mock

    session, base = direct_copy_session()
    transfer = Mock(return_value=HostCommandResult("head", 0))
    monkeypatch.setattr(managed, "host_command", transfer)
    monkeypatch.setattr(managed, "get_feedback", lambda *args, **kwargs: object())
    assert session.copy_prepared_package("head", "peer", "/sparkrun-flare/stage/package", timeout=60)
    call = transfer.call_args
    assert call.args[:2] == (base, "head")
    command = call.args[2]
    assert command[0] == "rsync" and "--protect-args" in command
    assert command[-2:] == ["/cache/flare/stage/package/", "peer:/cache/flare/stage/package/"]
    assert "StrictHostKeyChecking=yes" in command[command.index("--rsh") + 1]
    assert "ForwardAgent=no" in command[command.index("--rsh") + 1]
    assert call.kwargs["timeout"] == 60


@pytest.mark.parametrize(
    "ssh,different_roots", [({"ssh_key": "/controller-only/key"}, False), ({"ssh_options": ["-p", "2222"]}, False), ({}, True)]
)
def test_managed_direct_transfer_preserves_relay_for_unsupported_connections(ssh, different_roots):
    session, base = direct_copy_session(ssh=ssh, different_roots=different_roots)
    assert not session.copy_prepared_package("head", "peer", "/sparkrun-flare/stage/package", timeout=60)
    base.execute.assert_not_called()


def test_unavailable_peer_ssh_selects_controller_relay():
    session, base = direct_copy_session()
    base.execute.side_effect = [HostCommandResult("head", 0), HostCommandResult("head", 255)]
    assert not session.copy_prepared_package("head", "peer", "/sparkrun-flare/stage/package", timeout=60)


def test_started_direct_transfer_failure_is_not_hidden_by_a_relay_retry(monkeypatch):
    from unittest.mock import Mock
    from sparkrun_flare.preparation import _copy

    session, base = direct_copy_session()
    monkeypatch.setattr(managed, "host_command", Mock(return_value=HostCommandResult("head", 12, stderr=b"connection lost")))
    monkeypatch.setattr(managed, "get_feedback", lambda *args, **kwargs: object())
    with pytest.raises(RuntimeError, match="connection lost"):
        _copy(session, "head", "peer", "/sparkrun-flare/stage/package", 60)
    base.open_process.assert_not_called()


def test_checkpoint_hf_mount_is_head_only_and_legacy_selection_survives_capture(managed_fixture, monkeypatch):
    from sparkrun_flare import managed as module

    setup, _, docker_events, _ = managed_fixture
    context, facts = setup(2)
    original = module.host_command

    def legacy(*args, **kwargs):
        result = original(*args, **kwargs)
        return HostCommandResult(result.host, result.returncode, result.stdout + b"Checkpoint cache: legacy\n", result.stderr)

    monkeypatch.setattr(module, "host_command", legacy)
    module.prepare_managed(context, facts, "serve:test")
    invocations = [json.loads(line) for line in docker_events.read_text().splitlines()]
    fetch = next(args for args in invocations if "org/model@" + "a" * 40 in args and "python" in args)
    normal_mount = next(arg for arg in fetch if arg.startswith("type=bind,src=") and arg.endswith("dst=/sparkrun-flare/hub"))
    assert normal_mount.endswith("/hf/hub,dst=/sparkrun-flare/hub")
    export = next(args for args in invocations if "export" in args)
    assert f"type=bind,src={facts['head']['root']}/hub,dst=/sparkrun-flare/hub" in export
    peer = next(args for args in invocations if "join" in args)
    assert not any(arg.endswith("dst=/sparkrun-flare/hub") for arg in peer)


@pytest.mark.parametrize(
    "explicit,cluster,expected", [("/cli/hf", "/cluster/hf", "/cli/hf"), (None, "/cluster/hf", "/cluster/hf"), (None, None, None)]
)
def test_preparation_honors_standard_hf_cache_resolution(monkeypatch, explicit, cluster, expected):
    from sparkrun_flare import _compat
    from sparkrun.core import launcher

    calls = []
    monkeypatch.setattr(_compat, "scope_operation", lambda *a, **kw: (SimpleNamespace(config="config"), {}))
    monkeypatch.setattr(
        launcher, "resolve_effective_cache_dir", lambda value, hosts, ssh, config, dry_run: calls.append((value, hosts)) or "/resolved/hf"
    )
    context = SimpleNamespace(
        options=SimpleNamespace(cache_dir=explicit, dry_run=False),
        plan=SimpleNamespace(cluster=SimpleNamespace(cache_dir=cluster), host_list=("head", "peer")),
        sctx=None,
    )
    assert _compat.preparation_cache_dir(context, {}) == "/resolved/hf"
    assert calls == [(expected, ["head"])]


@pytest.mark.parametrize("fail", [False, True])
def test_session_cleans_checkpoint_view_after_success_or_failure(managed_fixture, monkeypatch, fail):
    from sparkrun_flare._checkpoint import derive_checkpoint

    setup, _, _, _ = managed_fixture
    context, facts = setup(checkpoint_config={"max_position_embeddings": 2048})
    root = Path(facts["head"]["root"])
    key = managed.artifact_key(context.plan.recipe, facts, "serve:test", preparation_image="prep:test", hosts=context.plan.host_list)
    target = root / "checkpoints" / key
    snapshot = root.parent / "hf-snapshot"
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}")
    weight = snapshot / "weights.safetensors"
    weight.write_bytes(b"existing weights")
    original = managed.host_command

    def fetch(*args, **kwargs):
        result = original(*args, **kwargs)
        derive_checkpoint(snapshot, target, {"max_position_embeddings": 2048}, "org/model@revision")
        if fail:
            raise RuntimeError("checkpoint validation interrupted")
        return result

    monkeypatch.setattr(managed, "host_command", fetch)
    if fail:
        with pytest.raises(RuntimeError, match="checkpoint validation interrupted"):
            managed.prepare_managed(context, facts, "serve:test")
    else:
        managed.prepare_managed(context, facts, "serve:test")
    assert not target.exists()
    assert weight.read_bytes() == b"existing weights"
    assert weight.stat().st_nlink == 1
