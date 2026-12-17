"""Generic managed checkpoint overrides, preparation environment, and packed cores."""

import json
import shlex

import pytest
import yaml

from sparkrun.plugins import Recipe
from sparkrun_flare import FlareRuntime, managed
from sparkrun_flare._checkpoint import derive_checkpoint
from test_recipe import self_recipe as recipe_factory
from test_managed import managed_fixture as capture_fixture
from test_preparation import fake_tools as preparation_tools
from test_plugin import cli_env as plugin_environment, cli

self_recipe = recipe_factory
managed_fixture = capture_fixture
fake_tools = preparation_tools
cli_env = plugin_environment


def test_checkpoint_config_preserves_hub_blobs_and_other_rope_settings(tmp_path):
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    blob = tmp_path / "blob"
    blob.write_bytes(b"immutable weight bytes")
    (snapshot / "weights.safetensors").symlink_to(blob)
    original = {
        "text_config": {
            "max_position_embeddings": 1048576,
            "rope_scaling": {"factor": 16, "rope_type": "yarn", "original_max_position_embeddings": 65536},
        }
    }
    (snapshot / "config.json").write_text(json.dumps(original))
    target = tmp_path / "derived" / "extended"
    overrides = {"text_config": {"max_position_embeddings": 2097152, "rope_scaling": {"factor": 32}}}
    derive_checkpoint(snapshot, target, overrides, "org/model@revision")
    config = json.loads((target / "config.json").read_text())["text_config"]
    assert config["max_position_embeddings"] == 2097152
    assert config["rope_scaling"] == {"factor": 32, "rope_type": "yarn", "original_max_position_embeddings": 65536}
    assert json.loads((snapshot / "config.json").read_text()) == original
    assert (target / "weights.safetensors").resolve() == blob
    assert (target / "weights.safetensors").is_symlink()
    assert blob.stat().st_nlink == 1
    assert (target / "config.json").stat().st_ino != (snapshot / "config.json").stat().st_ino
    assert derive_checkpoint(snapshot, target, overrides, "org/model@revision") == target
    with pytest.raises(RuntimeError, match="identity changed"):
        derive_checkpoint(snapshot, target, overrides, "org/model@different")
    (target / "config.json").write_text("{}")
    with pytest.raises(RuntimeError, match="config changed"):
        derive_checkpoint(snapshot, target, overrides, "org/model@revision")


@pytest.mark.parametrize(
    "prepare",
    [
        {"checkpoint_config": []},
        {"checkpoint_config": {}},
        {"checkpoint_config": {1: "wrong"}},
        {"checkpoint_config": {"factor": float("nan")}},
        {"env": []},
        {"env": {"BAD=NAME": "x"}},
        {"env": {"X": "bad\nvalue"}},
        {"env": {"FLARE_KV_PAGES": 20000}},
        {"env": {"HOME": "/tmp"}},
        {"env": {"HF_TOKEN": "secret"}},
    ],
)
def test_invalid_managed_options_fail_before_capture(self_recipe, prepare):
    from sparkrun.core.recipe import RecipeError

    with pytest.raises(RecipeError):
        self_recipe(model="org/model", flare={"prepare": prepare})


def test_checkpoint_options_are_for_managed_preparation(self_recipe):
    from sparkrun.core.recipe import RecipeError

    with pytest.raises(RecipeError, match="managed HF"):
        self_recipe(flare={"prepare": {"model": "org/model", "env": {"FLARE_KV_PAGES": "20000"}}})


def test_managed_capture_uses_derived_model_and_preparation_environment(managed_fixture):
    setup, _, docker_events, _ = managed_fixture
    ctx, facts = setup(
        2,
        max_concurrency=1,
        prefill_chunk_size=2048,
        checkpoint_config={"text_config": {"max_position_embeddings": 2097152}},
        env={"FLARE_KV_PAGES": "20000", "FLARE_GRAPH_BUDGET": "16"},
    )
    state = managed.prepare_managed(ctx, facts, "serve:test")
    events = [json.loads(line) for line in docker_events.read_text().splitlines()]
    for args in events:
        if args[:2] != ["rm", "-f"]:
            assert "FLARE_KV_PAGES=20000" in args and "FLARE_GRAPH_BUDGET=16" in args
    head = next(args for args in events if "export" in args)
    assert head[-1] == "/sparkrun-flare/checkpoints/" + state["key"]
    assert head[head.index("--max-concurrency") + 1] == "1"
    assert "--checkpoint-config" not in head and "--env" not in head[head.index("prep:test") + 1 :]
    fetch = next(args for args in events if args[args.index("prep:test") + 1 :][:2] == ["python", "-c"] and "org/model@" in " ".join(args))
    assert fetch[-2] == "org/model@" + "a" * 40
    assert json.loads(fetch[-1])["target"] == head[-1]
    before = state["key"]
    ctx.plan.recipe.plugin_item("flare")["prepare"]["env"]["FLARE_KV_PAGES"] = "19000"
    assert managed.artifact_key(ctx.plan.recipe, facts, "serve:test", preparation_image="prep:test", hosts=ctx.plan.host_list) != before


def extended_recipe(self_recipe, local):
    return self_recipe(
        4,
        model="/srv/flare/packages/test" if local else "org/model",
        model_revision=None if local else "a" * 40,
        min_nodes=4,
        max_nodes=4,
        flare={}
        if local
        else {
            "prepare": {
                "max_concurrency": 1,
                "prefill_chunk_size": 2048,
                "checkpoint_config": {"text_config": {"max_position_embeddings": 2097152, "rope_scaling": {"factor": 32}}},
                "env": {"FLARE_KV_PAGES": "20000", "FLARE_GRAPH_BUDGET": "16"},
            },
        },
        defaults={
            "tensor_parallel": 4,
            "max_num_seqs": 1,
            "kv_cache_limit": "context",
            "memory_limit": "-16g",
            **({"package_filename": "packed-core"} if local else {}),
        },
        metadata={
            "max_model_len": 2097152,
            "model_params": 1000000,
            "model_dtype": "float16",
            "num_layers": 2,
            "num_kv_heads": 2,
            "head_dim": 64,
        },
        readiness={"inference": False},
    )


@pytest.mark.parametrize("local", [False, True])
def test_extended_checkpoint_and_packed_core_generate_rank_commands(self_recipe, local):
    value = Recipe.from_dict(extended_recipe(self_recipe, local).to_dict())
    runtime = FlareRuntime()
    assert runtime.validate_recipe(value) == []
    assert value.min_nodes == value.max_nodes == 4
    assert value.readiness["inference"] is False
    for rank in range(4):
        argv = shlex.split(runtime.generate_node_command(value, {}, "192.0.2.1", 4, rank))
        assert argv[argv.index("--max-concurrency") + 1] == "1"
        assert argv[argv.index("--kv-cache-limit") + 1] == "context"
        assert "--memory-limit=-16g" in argv
        if local:
            assert argv[3].endswith("/packed-core")
    if not local:
        options = value.plugin_item("flare")["prepare"]
        assert options["checkpoint_config"]["text_config"]["rope_scaling"]["factor"] == 32
        assert options["prefill_chunk_size"] == 2048
        assert options["env"] == {"FLARE_KV_PAGES": "20000", "FLARE_GRAPH_BUDGET": "16"}


@pytest.mark.parametrize("local", [False, True])
def test_checkpoint_options_and_packed_core_cli_dry_run(self_recipe, cli_env, tmp_path, local):
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(extended_recipe(self_recipe, local).to_dict()))
    result = cli(cli_env, "-vvv", "run", str(path), "--hosts", "a.invalid,b.invalid,c.invalid,d.invalid", "--dry-run", "--trust")
    assert result.returncode == 0, result.stdout + result.stderr
    output = result.stdout + result.stderr
    assert "flare run" in output and "--max-concurrency 1" in output
    assert "--kv-cache-limit context" in output and "Starting worker nodes" in output
    if not local:
        assert "--rank 3" in output and "2097152" in output and "FLARE_KV_PAGES" in output and "Flare managed preparation" in output


def test_derived_view_does_not_keep_deleted_hf_weights_allocated(tmp_path):
    snapshot = tmp_path / "hf" / "snapshot"
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}")
    weight = snapshot / "weights.safetensors"
    weight.write_bytes(b"cached checkpoint")
    target = tmp_path / "managed" / "checkpoints" / "key"
    derive_checkpoint(snapshot, target, {"max_position_embeddings": 2048}, "org/model@revision")
    assert weight.stat().st_nlink == 1
    weight.unlink()
    assert (target / "weights.safetensors").is_symlink()
    assert not (target / "weights.safetensors").exists()


@pytest.mark.parametrize("cleanup", [True, False])
def test_owned_checkpoint_view_cleanup_preserves_the_hf_cache(tmp_path, cleanup):
    from sparkrun_flare._managed_host import scrub

    snapshot = tmp_path / "hf" / "snapshot"
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}")
    weight = snapshot / "weights.safetensors"
    weight.write_bytes(b"cached checkpoint")
    managed = tmp_path / "managed"
    target = managed / "checkpoints" / "key"
    derive_checkpoint(snapshot, target, {"max_position_embeddings": 2048}, "org/model@revision")
    scrub({"root": str(managed), "key": "key", "cleanup_checkpoint": cleanup})
    assert target.exists() is not cleanup
    assert weight.read_bytes() == b"cached checkpoint"
    assert weight.stat().st_nlink == 1


def test_checkpoint_cleanup_preserves_unmarked_directories(tmp_path):
    from sparkrun_flare._managed_host import scrub

    view = tmp_path / "checkpoints" / "key"
    view.mkdir(parents=True)
    (view / "user-file").write_text("preserve")
    scrub({"root": str(tmp_path), "key": "key"})
    assert (view / "user-file").read_text() == "preserve"


def test_checkpoint_cleanup_does_not_follow_a_symlinked_parent(tmp_path):
    from sparkrun_flare._managed_host import scrub

    external = tmp_path / "external"
    external.mkdir()
    view = external / "key"
    view.mkdir()
    (view / ".sparkrun-checkpoint.json").write_text(json.dumps({"source": "source", "overrides": {}, "config": {}}))
    root = tmp_path / "managed"
    root.mkdir()
    (root / "checkpoints").symlink_to(external, target_is_directory=True)
    scrub({"root": str(root), "key": "key"})
    assert view.exists()
