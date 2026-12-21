from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from types import SimpleNamespace

import pytest

from sparkrun.plugins import Recipe
from sparkrun_flare import FlareRuntime


def recipe(defaults=None, **fields):
    return Recipe.from_dict(
        {
            "recipe_version": "2",
            "runtime": "flare",
            "model": "/srv/packages/example",
            "container": "flare:local",
            "defaults": defaults or {},
            **fields,
        }
    )


def command(defaults=None, overrides=None, **fields):
    return FlareRuntime().generate_command(recipe(defaults, **fields), overrides or {}, is_cluster=False)


def test_default_package_and_listener():
    assert shlex.split(command()) == [
        "exec",
        "flare",
        "run",
        "/srv/packages/example/model.safetensors",
        "--gpus",
        "0",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
    ]


def test_config_precedence_and_flare_flag_translation():
    argv = shlex.split(
        command(
            {
                "package_filename": "prepared/tp1.safetensors",
                "port": 8000,
                "served_model_name": "qwen local",
                "max_num_seqs": 4,
                "gpu_memory_utilization": 0.8,
                "mtp_draft_tokens": 0,
                "verify_weights": True,
                "publisher_keys": ["/keys/first.json", "/keys/second.json"],
            },
            {"port": 9000, "max_num_seqs": 2},
        )
    )
    assert argv[3] == "/srv/packages/example/prepared/tp1.safetensors"
    assert argv[argv.index("--port") + 1] == "9000"
    assert argv[argv.index("--max-concurrency") + 1] == "2"
    assert "--memory-limit=0.8" in argv
    assert argv[argv.index("--served-model-name") + 1] == "qwen local"
    assert argv[argv.index("--mtp-draft-tokens") + 1] == "0"
    assert "--verify-weights" in argv
    assert [argv[i + 1] for i, value in enumerate(argv) if value == "--publisher-keys"] == ["/keys/first.json", "/keys/second.json"]
    assert "--tensor-parallel-size" not in argv


def test_skip_keys_and_negative_memory_reserve():
    runtime = FlareRuntime()
    value = recipe({"memory_limit": "-4G", "served_model_name": "example", "verify_weights": False, "port": 9000})
    argv = shlex.split(runtime.generate_command(value, {}, False, skip_keys={"served_model_name", "port"}))
    assert "--memory-limit=-4G" in argv
    assert "--served-model-name" not in argv and "--port" not in argv and "--verify-weights" not in argv
    argv = shlex.split(runtime.generate_command(value, {}, False, skip_keys={"gpu_memory_utilization"}))
    assert not any(arg.startswith("--memory-limit") for arg in argv)


def test_generated_shell_passes_literals_to_executable(tmp_path):
    """Run the generated shell, proving values cannot become shell syntax."""
    marker = tmp_path / "should-not-exist"
    label = f"$(touch {marker}) ; a 'quoted' alias"
    binary = tmp_path / "flare"
    binary.write_text("#!" + sys.executable + "\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n")
    binary.chmod(0o755)
    generated = command(
        {
            "served_model_name": label,
            "publisher_keys": ["/keys/a space.json", "/keys/a'quote.json"],
        },
        model="/srv/packages/a space",
    )
    result = subprocess.run(
        ["bash", "--noprofile", "--norc", "-c", generated],
        env={**os.environ, "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"]},
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    argv = json.loads(result.stdout)
    assert argv[1] == "/srv/packages/a space/model.safetensors"
    assert argv[argv.index("--served-model-name") + 1] == label
    assert "/keys/a'quote.json" in argv
    assert not marker.exists()


@pytest.mark.parametrize(
    "defaults,match",
    [
        ({"pipeline_parallel": 2}, "tensor parallelism only"),
        ({"data_parallel": 2}, "tensor parallelism only"),
        ({"expert_parallel": 2}, "tensor parallelism only"),
        ({"context_parallel": 2}, "tensor parallelism only"),
        ({"ep_size": 2}, "tensor parallelism only"),
        ({"tensor_parallel": True}, "integer"),
        ({"tensor_parallel": 1.5}, "integer"),
        ({"max_model_len": 8192}, "prepared package"),
        ({"kv_cache_dtype": "fp8"}, "prepared package"),
        ({"dtype": "bfloat16"}, "prepared package"),
        ({"api_key": "secret"}, "api_key_file"),
        ({"gpus": "0,1"}, "visible GPU"),
        ({"rank": 0}, "assigned"),
        ({"rendezvous": "host:29800"}, "assigned"),
        ({"max_concurrency": 2}, "max_num_seqs"),
        ({"package_filename": "../model.safetensors"}, "relative"),
        ({"prefix_cache_disk_transport": "staged"}, "upstream removed"),
        ({"package_filename": "/outside/model.safetensors"}, "relative"),
        ({"package_filename": "model.bin"}, "relative"),
        ({"package_filename": ""}, "single-line"),
        ({"package_filename": False}, "single-line"),
        ({"port": 0}, "integer"),
        ({"port": 65536}, "port"),
        ({"max_num_seqs": 0}, "integer"),
        ({"mtp_draft_tokens": -1}, "integer"),
        ({"verify_weights": "false"}, "boolean"),
        ({"mtp_adaptive_verification": True, "no_mtp_adaptive_verification": True}, "conflict"),
        ({"memory_limit": "30G", "gpu_memory_utilization": 0.8}, "choose"),
        ({"gpu_memory_utilization": 2}, "fraction"),
        ({"gpu_memory_utilization": "nan"}, "fraction"),
        ({"gpu_memory_utilization": True}, "fraction"),
        ({"kv_cache_limit": "invalid"}, "one of"),
        ({"scheduler_policy": "invalid"}, "one of"),
        ({"scheduler_policy": []}, "one of"),
        ({"publisher_keys": 42}, "path"),
        ({"publisher_keys": ["bad\npath"]}, "single-line"),
    ],
)
def test_bad_config_fails_validation_and_override_generation(defaults, match):
    runtime = FlareRuntime()
    findings = runtime.validate_recipe(recipe(defaults))
    assert any(match in str(issue) and issue.severity == "error" for issue in findings)
    with pytest.raises(ValueError, match=match):
        runtime.generate_command(recipe(), defaults, False)
    with pytest.raises(ValueError, match=match):
        runtime.prepare(recipe(), ["host"], dry_run=True, overrides=defaults)


@pytest.mark.parametrize(
    "fields,match",
    [
        ({"model": "org/checkpoint"}, "absolute package directory"),
        ({"model": "/srv/model.safetensors"}, "absolute package directory"),
        ({"model": "/"}, "absolute package directory"),
        ({"model": "/srv/../packages"}, "absolute package directory"),
        ({"model_revision": "gb10"}, "immutable package"),
        ({"mode": "cluster"}, "tensor_parallel"),
        ({"min_nodes": 2}, "min_nodes"),
        ({"command": "flare run arbitrary"}, "structured"),
        ({"cluster_config": {"resolved_model_path": "/other"}}, "directly"),
    ],
)
def test_invalid_recipe_fails_early(fields, match):
    assert any(match in str(issue) for issue in FlareRuntime().validate_recipe(recipe(**fields)))


def test_topology_guards_and_normal_recipe():
    runtime = FlareRuntime()
    assert runtime.validate_recipe(recipe()) == []
    assert runtime.world_size(SimpleNamespace(tensor_parallel=1), recipe=recipe(), cluster=None) == 1
    assert runtime.world_size(SimpleNamespace(tensor_parallel=2), recipe=recipe(), cluster=None) == 2
    with pytest.raises(ValueError, match="invalid multi-host rank|exactly"):
        runtime.generate_command(recipe(), {}, True, num_nodes=2)
    with pytest.raises(ValueError, match="invalid multi-host rank|exactly"):
        runtime.generate_command(recipe(), {}, False, num_nodes=2)


def test_protocols_readiness_and_image_contract():
    runtime = FlareRuntime()
    assert runtime.native_apis(recipe()) == ["chat_completions", "responses", "messages"]
    assert runtime.native_protocols(recipe()) == ["openai", "anthropic"]
    assert runtime.native_capabilities(recipe()) == ["responses"]
    assert runtime.native_apis(recipe(metadata={"native_apis": ["messages"]})) == ["messages"]
    with pytest.raises(ValueError):
        runtime.native_apis(recipe(metadata={"native_apis": ["unknown"]}))
    assert runtime.readiness_health_path == "/health"
    assert runtime.readiness_styles == ("openai-chat-stream-v1",)
    assert runtime.resolve_container(recipe()) == "flare:local"
    assert runtime.default_image_for().startswith("sparkrun-flare:git-")
    assert runtime.default_executor_config()["entrypoint"] == ""
    assert "memlock=-1:-1" in runtime.default_executor_config()["ulimit"]
    assert runtime.version_commands() == {"flare": "flare --version"}


def test_example_uses_real_recipe_loader():
    value = Recipe.load(Path(__file__).resolve().parents[1] / "examples/prepared.yaml")
    assert not FlareRuntime().validate_recipe(value)
    argv = shlex.split(FlareRuntime().generate_command(value, {}, False))
    assert argv[3] == "/srv/flare/packages/example/model.safetensors"


def test_explicit_zero_storage_budgets_are_preserved():
    argv = shlex.split(command({"prefix_cache_memory": 0, "prefix_cache_disk_limit": 0, "embedding_table_cache_size": 0}))
    for flag in ("--prefix-cache-memory", "--prefix-cache-disk-limit", "--embedding-table-cache-size"):
        assert argv[argv.index(flag) + 1] == "0"


def test_pool_cache_and_speculation_options():
    argv = shlex.split(
        command(
            {
                "pool_vram_memory": "-8G",
                "pool_ram_memory": 0,
                "lossless_kv_compression": "gpu",
                "prefix_cache_pool": "tls:cache.local:29901",
                "prefix_cache_pool_ca": "/trust/ca.pem",
                "prefix_cache_drain_on_shutdown": "90s",
                "prefix_cache_max_age": "2h",
                "mtp_verification_token_budget": 16,
                "mtp_adaptive_verification_alpha": 0.5,
                "embedding_table_workers": 4,
                "no_embedding_table_resident_scales": True,
                "no_embedding_table_prefetch": True,
                "no_advertise": True,
                "scheduler_terminal_value": 0,
                "scheduler_terminal_age_price": 2.5,
                "scheduler_checkpoint_extra_work_fraction": 0.25,
            }
        )
    )
    assert "--pool-vram-memory=-8G" in argv and "--pool-ram-memory=0" in argv
    assert "--prefix-cache-drain-on-shutdown=90s" in argv
    for flag, value in {
        "--lossless-kv-compression": "gpu",
        "--prefix-cache-pool": "tls:cache.local:29901",
        "--prefix-cache-pool-ca": "/trust/ca.pem",
        "--prefix-cache-max-age": "2h",
        "--mtp-verification-token-budget": "16",
        "--mtp-adaptive-verification-alpha": "0.5",
        "--embedding-table-workers": "4",
        "--scheduler-terminal-value": "0.0",
        "--scheduler-terminal-age-price": "2.5",
        "--scheduler-checkpoint-extra-work-fraction": "0.25",
    }.items():
        assert argv[argv.index(flag) + 1] == value
    assert {"--no-embedding-table-resident-scales", "--no-embedding-table-prefetch", "--no-advertise"} <= set(argv)


@pytest.mark.parametrize(
    "defaults,match",
    [
        ({"pool_vram_memory": True}, "single-line"),
        ({"lossless_kv_compression": "lossy"}, "one of"),
        ({"lossless_kv_compression": []}, "one of"),
        ({"embedding_table_workers": 3}, "one of"),
        ({"embedding_table_workers": True}, "integer"),
        ({"mtp_verification_token_budget": 0}, "integer"),
        ({"mtp_max_verification_token_budget": -1}, "integer"),
        ({"mtp_verification_token_budget": 8, "mtp_max_verification_token_budget": 16}, "conflict"),
        ({"embedding_table_resident_scales": True, "no_embedding_table_resident_scales": True}, "conflict"),
        ({"scheduler_terminal_value": "nan"}, "finite"),
        ({"scheduler_terminal_age_price": -1}, "nonnegative"),
        ({"scheduler_checkpoint_extra_work_fraction": 1.1}, "between"),
        ({"mtp_adaptive_verification_alpha": 0}, "greater than zero"),
        ({"mtp_adaptive_verification_alpha": True}, "finite"),
        ({"prefix_cache_pool_ca": "/trust/ca.pem"}, "requires"),
        ({"roce_chain": True}, "multiple hosts"),
        ({"roce_switch_only": True}, "multiple hosts"),
    ],
)
def test_hyperflare_option_validation(defaults, match):
    with pytest.raises(ValueError, match=match):
        command(defaults)


@pytest.mark.parametrize("limit", ["auto", "memory", "context", "concurrency", 4194304, "4194304", 2**64 - 1])
def test_kv_cache_limit_accepts_native_policies_and_explicit_token_counts(limit):
    argv = shlex.split(command({"kv_cache_limit": limit}))
    assert argv[argv.index("--kv-cache-limit") + 1] == str(limit)


@pytest.mark.parametrize("limit", [0, -1, True, False, 1.5, "4M", "+12", "0", "1.0", "-1", "１２", 2**64, [], {}])
def test_kv_cache_limit_rejects_values_the_native_parser_cannot_use(limit):
    with pytest.raises(ValueError, match="kv_cache_limit"):
        command({"kv_cache_limit": limit})
