"""Exercise real export orchestration, host helpers, tar relay, and publication."""

import json
from pathlib import Path
import subprocess
import sys
import time

import pytest

from sparkrun.plugins import Recipe, register_recipe_item
from sparkrun.transports.session import HostCommandResult, SshHostSession
from sparkrun_flare.preparation import IGNITION_ITEM, execute_preparation, plan_preparation
from sparkrun_flare import _prepare_host


@pytest.fixture
def prepare_recipe():
    register_recipe_item("ignition", IGNITION_ITEM, owner="flare")

    def make(world=1, **ignition):
        return Recipe.from_dict(
            {
                "recipe_version": "2",
                "runtime": "flare",
                "container": "flare:local",
                "model": "/packages/new",
                "mode": "cluster" if world > 1 else "solo",
                "defaults": {"tensor_parallel": world},
                "ignition": {"model": "qwen3.8-27b", **ignition},
            }
        )

    return make


class LocalHosts(SshHostSession):
    """Separate host filesystems; real child processes, pipes, tar and helpers."""

    def __init__(self, root, *, token_mismatch=False, corrupt=False, failure=None):
        super().__init__()
        self.root = root
        self.token_mismatch = token_mismatch
        self.corrupt = corrupt
        self.failure = failure
        self.events = []

    def mapped(self, host, value):
        if isinstance(value, dict):
            return {key: self.mapped(host, item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.mapped(host, item) for item in value]
        if isinstance(value, str) and value.startswith("/packages/"):
            return str(self.root / host / value.lstrip("/"))
        return value

    def command(self, host, arguments):
        args = [self.mapped(host, arg) for arg in arguments]
        if args[:2] == ["python3", "-c"] and len(args) == 5:
            args[-1] = json.dumps(self.mapped(host, json.loads(args[-1])))
        return args

    def execute(self, host, arguments, **kwargs):
        if arguments[:2] == ["python3", "-c"]:
            operation = arguments[-1] if len(arguments) == 4 else arguments[-2]
            settings = json.loads(kwargs["input_data"] if len(arguments) == 4 else arguments[-1])
            if len(arguments) == 4:
                kwargs["input_data"] = json.dumps(self.mapped(host, settings)).encode()
            self.events.append((host, operation))
            if operation == "preflight":
                target = Path(self.mapped(host, settings["target"]))
                if target.exists():
                    return HostCommandResult(host, 1, stderr=b"output already exists")
                return HostCommandResult(
                    host,
                    0,
                    json.dumps(
                        {"architecture": "aarch64", "gpu_uuid": "gpu-" + host, "token_digest": host if self.token_mismatch else "same"}
                    ).encode(),
                )
            if operation == "manifest" and host == "peer" and self.corrupt:
                stage = self.mapped(host, settings["stage"])
                (Path(stage) / "package/weights.safetensors").write_bytes(b"corrupted")
            if operation == self.failure:
                return HostCommandResult(host, 1, stderr=b"injected host failure")
        return super().execute("localhost", self.command(host, arguments), **kwargs)

    def open_process(self, host, arguments):
        self.events.append((host, "process"))
        return super().open_process("localhost", self.command(host, arguments))


@pytest.fixture
def fake_tools(tmp_path):
    ignition = tmp_path / "ignition"
    ignition.write_text(f"""#!{sys.executable}
import json, sys, tempfile
from pathlib import Path
args = sys.argv[1:]
if args[0] == "export":
    assert "--output" not in args
    cache = Path(tempfile.mkdtemp(dir={str(tmp_path)!r}))
    output = cache / "model.safetensors"
    world = int(args[args.index("--ranks") + 1]) if "--ranks" in args else 1
    output.write_text(json.dumps({{"world":world}}))
    (output.parent / "weights.safetensors").write_bytes(b"weights" * 400000)
    print("Exported cache entry: " + str(cache))
    print("Hugging Face target: org/model")

""")
    ignition.chmod(0o755)
    flare = tmp_path / "flare"
    flare.write_text(f"""#!{sys.executable}
import json, sys
from pathlib import Path
args=sys.argv[1:]
world=json.loads(Path(args[1]).read_text())["world"]
rank=int(args[args.index("--rank")+1]) if "--rank" in args else 0
print(json.dumps({{"core":{{"ranks":world,"cluster":{{"world":world,"export_id":"same-export"}} if world>1 else None}}, "ranks":[{{"rank":rank}}]}}))
""")
    flare.chmod(0o755)
    return {"executable": str(ignition), "flare_executable": str(flare)}


def test_plan_is_structured_and_does_not_approve_publishers(prepare_recipe):
    recipe = prepare_recipe(2, model="model with 'quotes'", config="/config/flare.toml", max_concurrency=4, no_compile=True)
    plan = plan_preparation(recipe, ["head", "peer"], rendezvous="10.0.0.1:29630", run_id="test")
    assert plan.commands[0][-2:] == ("--", "model with 'quotes'")
    assert "--no-compile" in plan.commands[0]
    assert "--output" not in plan.commands[0]
    assert plan.commands[1][:4] == ("ignition", "join", "10.0.0.1:29630", "--rank")
    assert "--gpu" in plan.commands[1] and "--gpus" not in plan.commands[1]
    for command in (*plan.commands, *plan.inspectors):
        assert command[command.index("--config") + 1] == "/config/flare.toml"
    assert not any("dangerously" in arg for command in (*plan.commands, *plan.inspectors) for arg in command)
    assert plan.describe()["output"] == "/packages/new"
    assert plan.settings["stage"] == "/packages/.new.sparkrun-test"


@pytest.mark.parametrize("world", [1, 2, 4])
def test_full_roundtrip_publishes_identical_complete_packages(tmp_path, prepare_recipe, fake_tools, world):
    hosts = ["head", "peer", "p2", "p3"][:world]
    plan = plan_preparation(prepare_recipe(world, **fake_tools), hosts, rendezvous="10.0.0.1:29630" if world > 1 else None)
    session = LocalHosts(tmp_path)
    execute_preparation(plan, session, report=lambda _: None)
    assert session._closed
    for host in hosts:
        final = tmp_path / host / "packages/new"
        assert json.loads((final / "model.safetensors").read_text())["world"] == world
        assert (final / "weights.safetensors").read_bytes() == b"weights" * 400000
        stage = Path(session.mapped(host, plan.settings["stage"]))
        assert (stage / "prepare.log").exists()
        assert not (stage / "package").exists()
    first_publish = next(i for i, (_, action) in enumerate(session.events) if action == "publish")
    assert len([event for event in session.events[:first_publish] if event[1] == "manifest"]) == world
    # A second invocation cannot overwrite an existing output.
    with pytest.raises(RuntimeError, match="already exists"):
        execute_preparation(plan, LocalHosts(tmp_path), report=lambda _: None)


@pytest.mark.parametrize("fault,match", [("token_mismatch", "tokens differ"), ("corrupt", "integrity mismatch")])
def test_multi_host_failure_never_publishes(tmp_path, prepare_recipe, fake_tools, fault, match):
    plan = plan_preparation(prepare_recipe(2, **fake_tools), ["head", "peer"], rendezvous="10.0.0.1:29630")
    session = LocalHosts(tmp_path, **{fault: True})
    with pytest.raises((ValueError, RuntimeError), match=match):
        execute_preparation(plan, session, report=lambda _: None)
    assert session._closed
    assert not any(action == "publish" for _, action in session.events)
    if fault == "token_mismatch":
        assert not any(action == "stage" for _, action in session.events)


def test_timeout_cancels_ignition_and_retains_diagnostics(tmp_path, prepare_recipe, fake_tools):
    Path(fake_tools["executable"]).write_text(f"#!{sys.executable}\nimport time\ntime.sleep(30)\n")
    plan = plan_preparation(prepare_recipe(**fake_tools), ["head"])
    session = LocalHosts(tmp_path)
    started = time.monotonic()
    with pytest.raises(RuntimeError):
        execute_preparation(plan, session, timeout=0.3, report=lambda _: None)
    assert time.monotonic() - started < 5
    assert session._closed and not session._processes
    assert not (tmp_path / "head/packages/new").exists()
    assert (Path(session.mapped("head", plan.settings["stage"])) / "prepare.log").exists()


@pytest.mark.parametrize(
    "settings", [{"model": "-bad"}, {"unexpected": 1}, {"max_concurrency": True}, {"no_compile": "yes"}, {"config": "relative"}]
)
def test_ignition_schema_rejects_unsafe_or_unknown_values(prepare_recipe, settings):
    from sparkrun.core.recipe import RecipeError

    with pytest.raises(RecipeError):
        prepare_recipe(**settings)


@pytest.mark.parametrize("rendezvous", [None, "localhost:1", "0.0.0.0:1", "127.0.0.1:1", "10.0.0.1:0", "10.0.0.1:65536"])
def test_bad_multi_host_rendezvous(prepare_recipe, rendezvous):
    with pytest.raises(ValueError, match="rendezvous"):
        plan_preparation(prepare_recipe(2), ["head", "peer"], rendezvous=rendezvous)


def test_publish_refuses_a_destination_created_after_preflight(tmp_path):
    stage = tmp_path / "stage"
    (stage / "package").mkdir(parents=True)
    (stage / "package/primary").write_text("new data")
    target = tmp_path / "destination"
    target.mkdir()
    with pytest.raises(FileExistsError):
        _prepare_host.publish({"stage": str(stage), "target": str(target)})
    assert list(target.iterdir()) == []
    assert (stage / "package/primary").exists()


def test_manifest_rejects_external_symlinks(tmp_path):
    (tmp_path / "package").mkdir()
    (tmp_path / "package/model.safetensors").symlink_to("/etc/passwd")
    with pytest.raises(RuntimeError, match="symlink"):
        _prepare_host.manifest({"stage": str(tmp_path), "filename": "model.safetensors"})


def test_preflight_refuses_busy_gpus_before_writing(tmp_path, monkeypatch):
    monkeypatch.setattr(_prepare_host.shutil, "which", lambda _: "/bin/true")
    monkeypatch.setattr(_prepare_host.subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess(a, 0, stdout="1234\n"))
    with pytest.raises(RuntimeError, match="compute processes"):
        _prepare_host.preflight({"target": str(tmp_path / "new"), "ignition": "ignition", "flare": "flare", "world": 1})
    assert not (tmp_path / "new").exists()


def test_failed_export_cancels_waiting_peers(tmp_path, prepare_recipe, fake_tools):
    Path(fake_tools["executable"]).write_text(f"""#!{sys.executable}
import sys, time
if sys.argv[1] == 'export':
    time.sleep(.1)
    print('capture failed', file=sys.stderr)
    sys.exit(3)
time.sleep(30)
""")
    plan = plan_preparation(prepare_recipe(2, **fake_tools), ["head", "peer"], rendezvous="10.0.0.1:29630")
    session = LocalHosts(tmp_path)
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="capture failed"):
        execute_preparation(plan, session, report=lambda _: None)
    assert time.monotonic() - started < 5
    assert session._closed and not session._processes
    assert not any(action == "publish" for _, action in session.events)


@pytest.mark.parametrize("reported", ["", "relative/path", "/cache/a\nExported cache entry: /cache/b"])
def test_export_without_an_unambiguous_entry_never_materializes(tmp_path, prepare_recipe, fake_tools, reported):
    Path(fake_tools["executable"]).write_text(f"#!{sys.executable}\nprint({'Exported cache entry: ' + reported!r})\n")
    plan = plan_preparation(prepare_recipe(**fake_tools), ["head"])
    session = LocalHosts(tmp_path)
    with pytest.raises(RuntimeError, match="exactly one absolute exported cache entry"):
        execute_preparation(plan, session, report=lambda _: None)
    assert not any(action == "publish" for _, action in session.events)
    assert not any(action == "materialize" for _, action in session.events)


def test_materialization_failure_retains_export_logs_and_does_not_publish(tmp_path, prepare_recipe, fake_tools):
    plan = plan_preparation(prepare_recipe(**fake_tools), ["head"])
    session = LocalHosts(tmp_path, failure="materialize")
    with pytest.raises(RuntimeError, match="injected host failure"):
        execute_preparation(plan, session, report=lambda _: None)
    assert not any(action == "publish" for _, action in session.events)
    stage = Path(session.mapped("head", plan.settings["stage"]))
    assert (stage / "export.stdout").is_file()


def test_materialization_preserves_companions_with_nested_primary(tmp_path, prepare_recipe, fake_tools):
    recipe = prepare_recipe(**fake_tools)
    plan = plan_preparation(recipe, ["head"], overrides={"package_filename": "nested/custom.safetensors"})
    execute_preparation(plan, LocalHosts(tmp_path), report=lambda _: None)
    final = tmp_path / "head/packages/new/nested"
    assert json.loads((final / "custom.safetensors").read_text())["world"] == 1
    assert (final / "weights.safetensors").read_bytes() == b"weights" * 400000
    assert not (final / "model.safetensors").exists()


@pytest.mark.parametrize("cross_device", [False, True])
def test_materialization_links_or_copies_without_changing_source(tmp_path, monkeypatch, cross_device):
    import errno

    source = tmp_path / "cache"
    source.mkdir()
    (source / "model.safetensors").write_bytes(b"signed primary")
    (source / "weights").mkdir()
    (source / "weights/layer.safetensors").write_bytes(b"weights")
    stage = tmp_path / "stage"
    stage.mkdir()
    if cross_device:

        def different_filesystem(*args, **kwargs):
            raise OSError(errno.EXDEV, "different filesystem")

        monkeypatch.setattr(_prepare_host.os, "link", different_filesystem)
    settings = {"entry": str(source), "stage": str(stage), "filename": "model.safetensors"}
    _prepare_host.materialize(settings)
    target = stage / "package/weights/layer.safetensors"
    assert target.read_bytes() == b"weights"
    assert (target.stat().st_ino == (source / "weights/layer.safetensors").stat().st_ino) is not cross_device
    with pytest.raises(FileExistsError):
        _prepare_host.materialize(settings)
    assert (source / "model.safetensors").read_bytes() == b"signed primary"


def test_materialization_rejects_external_symlinks(tmp_path):
    source = tmp_path / "cache"
    source.mkdir()
    (source / "model.safetensors").symlink_to("/etc/passwd")
    with pytest.raises(RuntimeError, match="symlink"):
        _prepare_host.materialize({"entry": str(source), "stage": str(tmp_path / "stage"), "filename": "model.safetensors"})


@pytest.mark.parametrize("field", ["core", "package"])
@pytest.mark.parametrize("world", [1, 2])
def test_inspection_accepts_core_and_legacy_package_summaries(field, world):
    from sparkrun_flare.preparation import _validate_inspection

    cluster = {"world": world, "export_id": "export"} if world > 1 else None
    for rank in range(world):
        data = {field: {"ranks": world, "cluster": cluster}, "ranks": [{"rank": rank}]}
        assert _validate_inspection(data, world, rank) == cluster
        with pytest.raises(ValueError, match="rank"):
            _validate_inspection(data, world, rank + 1)
        with pytest.raises(ValueError, match="rank count|single-host"):
            _validate_inspection(data, 2 if world == 1 else 1, rank)


def test_chain_and_tuning_flags_are_preparation_inputs(prepare_recipe):
    recipe = prepare_recipe(2, autotune_effort="audit", lock_gpu_clocks=True, reuse_weights=True)
    recipe.defaults["roce_chain"] = True
    plan = plan_preparation(recipe, ["head", "peer"], rendezvous="10.0.0.1:29630")
    head = plan.commands[0]
    assert {"--roce-chain", "--lock-gpu-clocks", "--reuse-weights"} <= set(head)
    assert head[head.index("--autotune-effort") + 1] == "audit"
    assert "--roce-ring" not in head
    assert "--roce-chain" not in plan.commands[1]  # Peers receive the head's preparation plan.


def test_invalid_tuning_effort_rejected(prepare_recipe):
    from sparkrun.core.recipe import RecipeError

    with pytest.raises(RecipeError, match="autotune_effort"):
        prepare_recipe(autotune_effort="fast")


def test_deepseek_capture_options_reach_export_and_not_join(prepare_recipe):
    options = {
        "max_concurrency": 32, "prefill_chunk_size": 8192, "image_concurrency": 4,
        "mtp_draft_tokens": 7, "speculative_token_capacity": 256, "speculative_graph_budget": 80,
        "row_shard_prefill": True, "row_shard_attention": True, "packed_prefill": True,
        "vocabulary_parallel_sampling": True, "draft_head_quantization": "nvfp4",
        "markov_head_quantization": "fp8", "mla_compute_mode": "bf16", "expert_scale_compression": "csf",
        "speculative_method": "dspark",
    }
    plan = plan_preparation(prepare_recipe(4, **options), ["head", "p1", "p2", "p3"], rendezvous="10.0.0.1:29630")
    head, *peers = plan.commands
    for key, value in options.items():
        flag = "--" + key.replace("_", "-")
        assert flag in head
        if type(value) is not bool:
            assert head[head.index(flag) + 1] == str(value)
        assert all(flag not in peer for peer in peers)
    assert head[-2:] == ("--", "qwen3.8-27b")


@pytest.mark.parametrize("options", [
    {"row_shard_prefill": "yes"}, {"speculative_token_capacity": 0},
    {"draft_head_quantization": "not-a-format"}, {"mla_compute_mode": "fp32"},
])
def test_invalid_deepseek_capture_settings_fail_before_execution(prepare_recipe, options):
    from sparkrun.core.recipe import RecipeError

    with pytest.raises(RecipeError):
        prepare_recipe(**options)


def test_group_member_keeps_full_export_on_head_only(tmp_path, prepare_recipe, fake_tools):
    plan = plan_preparation(prepare_recipe(3, **fake_tools), ["head", "peer", "p2"], rendezvous="10.0.0.1:29630")
    plan.settings["head_only"] = True
    session = LocalHosts(tmp_path)
    execute_preparation(plan, session, report=lambda _: None)
    assert (tmp_path / "head/packages/new/model.safetensors").is_file()
    for host in ("peer", "p2"):
        assert not (tmp_path / host / "packages/new").exists()
    assert [host for host, action in session.events if action == "publish"] == ["head"]


@pytest.mark.parametrize("diagnostic", ["", "connection lost"])
def test_capture_preserves_failure_exit_code(diagnostic):
    import io
    from sparkrun_flare.preparation import _capture

    class Process:
        stdin = io.BytesIO()
        stdout = io.BytesIO()
        stderr = io.BytesIO(diagnostic.encode())
        closed = False

        def wait(self, timeout):
            return 255

        def close(self):
            self.closed = True

    process = Process()

    class Session:
        def open_process(self, host, argv):
            return process

    with pytest.raises(RuntimeError, match="peer: preparation process exited 255") as error:
        _capture(Session(), "peer", ["capture"], 10)
    assert diagnostic in str(error.value)
    assert process.closed
