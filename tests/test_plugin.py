import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def cli_env(tmp_path):
    config = tmp_path / "config"
    config.mkdir()
    (config / "registries.yaml").write_text("config_version: 999\nregistries: []\n")
    (config / "config.yaml").write_text("plugins:\n  enabled:\n    flare: true\n")
    env = {key: value for key, value in os.environ.items() if not key.startswith("SPARKRUN_") and key != "STATEFUL_ROOT"}
    env.update(
        SPARKRUN_CONFIG_DIR=str(config),
        SPARKRUN_APPLICATION_CONFIG=str(config / "config.yaml"),
        SPARKRUN_CACHE_DIR=str(tmp_path / "cache"),
        SPARKRUN_NO_TELEMETRY="1",
        SPARKRUN_NO_EXTERNAL_PLUGINS="1",
        SPARKRUN_NO_DEFAULT_PLUGINS="1",
    )
    return env


def cli(env, *args):
    return subprocess.run([sys.executable, "-m", "sparkrun", *args], env=env, capture_output=True, text=True, timeout=30)


def test_manifest_matches_installed_package():
    import tomllib
    from packaging.requirements import Requirement
    from packaging.specifiers import SpecifierSet
    from sparkrun.core.plugin_manifest import read_manifest
    from sparkrun.core.plugin_compatibility import HostSnapshot, evaluate_plugin_compatibility
    import sparkrun_flare

    manifest = read_manifest(ROOT)
    assert manifest.name == "flare" and manifest.module == "sparkrun_flare"
    assert manifest.version == sparkrun_flare.__version__ and manifest.plugin_api == 1
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["entry-points"]["sparkrun.plugins"]["flare"] == manifest.module
    (core,) = map(Requirement, project["dependencies"])
    assert core.specifier == SpecifierSet(manifest.to_dict()["requires_sparkrun"])
    assert evaluate_plugin_compatibility(manifest.to_dict(), HostSnapshot.current()).status == "compatible"


def test_real_plugin_bootstrap_without_inference_dependencies(cli_env):
    code = """
import sys
from sparkrun.application import initialize
from sparkrun.core.bootstrap import get_runtime, get_builder
from sparkrun.core.installed_plugins import installed_plugin_inventory
context = initialize()
runtime = get_runtime("flare", v=context.variables)
assert type(runtime).__module__ == "sparkrun_flare.runtime"
assert type(get_builder("flare", v=context.variables)).__module__ == "sparkrun_flare.builder"
row, = [row for row in installed_plugin_inventory() if row.name == "flare"]
assert row.loaded and row.selected and not row.failure, row
assert not any(name in sys.modules for name in ("torch", "ignition", "flare_heliopause", "click", "textual"))
"""
    result = subprocess.run([sys.executable, "-c", code], env=cli_env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr


def test_cli_discovery_recipe_validation_and_disable(cli_env):
    result = cli(cli_env, "plugins", "list", "--json")
    assert result.returncode == 0, result.stderr
    row = next(row for row in json.loads(result.stdout) if row["name"] == "flare")
    assert row["source"] == "installed" and row["enabled"]
    result = cli(cli_env, "recipe", "validate", str(ROOT / "examples/prepared.yaml"))
    assert result.returncode == 0, result.stdout + result.stderr
    result = cli(cli_env, "plugins", "disable", "flare")
    assert result.returncode == 0, result.stdout + result.stderr
    result = cli(cli_env, "recipe", "validate", str(ROOT / "examples/prepared.yaml"))
    assert result.returncode != 0 and "flare" in result.stdout + result.stderr


def test_development_verifier(cli_env):
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/dev-environment.py"), "verify"],
        env=cli_env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Flare installed, enabled and registered" in result.stdout


def test_cli_dry_run_uses_shared_launch_pipeline(cli_env):
    result = cli(cli_env, "-vvv", "run", str(ROOT / "examples/prepared.yaml"), "--hosts", "spark.invalid", "--dry-run", "--trust")
    assert result.returncode == 0, result.stdout + result.stderr
    output = result.stdout + result.stderr
    assert "flare run" in output and "model.safetensors" in output
    assert "--entrypoint" in output and "memlock=-1:-1" in output


def test_cli_rejects_parallelism_override(cli_env):
    result = cli(cli_env, "run", str(ROOT / "examples/prepared.yaml"), "--hosts", "spark.invalid", "--dry-run", "--tp", "2")
    assert result.returncode != 0
    assert "single-GPU" in result.stdout + result.stderr


def test_preparation_cli_dry_run_has_no_host_side_effects(cli_env):
    result = cli(
        cli_env,
        "flare",
        "prepare",
        str(ROOT / "examples/multi-node.yaml"),
        "--hosts",
        "head.invalid,peer.invalid",
        "--rendezvous",
        "10.0.0.1:29630",
        "--dry-run",
        "--json",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    plan = json.loads(result.stdout)
    assert plan["hosts"] == ["head.invalid", "peer.invalid"]
    assert plan["commands"][0]["argv"][1] == "export"
    assert plan["commands"][1]["argv"][1] == "join"
    assert plan["output"] == "/srv/flare/packages/example-tp2"


def test_native_multi_host_dry_run_uses_ranked_containers(cli_env):
    result = cli(
        cli_env, "-vvv", "run", str(ROOT / "examples/multi-node.yaml"), "--hosts", "head.invalid,peer.invalid", "--dry-run", "--trust"
    )
    assert result.returncode == 0, result.stdout + result.stderr
    output = result.stdout + result.stderr
    assert "--rank 0" in output
    # Core logs worker script sizes in dry runs. Its actual rank command is
    # exercised directly through the native launcher in test_multi_node.py.
    assert "--rendezvous" in output and "/dev/infiniband" in output
    assert "_node_1_flare" in output and "sparkrun_flare.start" in output


def test_cli_refuses_incompatible_executor(cli_env, tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text((ROOT / "examples/prepared.yaml").read_text() + "\nexecutor: docker\n")
    result = cli(cli_env, "run", str(path), "--hosts", "spark.invalid", "--dry-run")
    assert result.returncode != 0
    assert "flare-docker" in result.stdout + result.stderr


@pytest.mark.parametrize("example,hosts", [
    ("prepared.yaml", "head.invalid"),
    ("multi-node.yaml", "head.invalid,peer.invalid"),
    ("self-contained.yaml", "head.invalid"),
    ("self-contained-multi-node.yaml", "head.invalid,peer.invalid"),
])
def test_cli_clears_page_cache_through_shared_launcher_before_flare_activation(cli_env, example, hosts):
    code = """
import runpy,sys
from sparkrun.orchestration import primitives
from sparkrun_flare import FlareRuntime
calls=[]
def clear(hosts, ssh_kwargs=None, dry_run=False):
    assert dry_run is True  # This test must never change host caches.
    calls.append(list(hosts))
primitives.try_clear_page_cache=clear
serve=FlareRuntime.run
def checked_serve(self, *args, **kwargs):
    assert calls==[list(kwargs['hosts'])], calls
    print('shared page cache clear precedes Flare serving', file=sys.stderr)
    return serve(self, *args, **kwargs)
FlareRuntime.run=checked_serve
sys.argv=['sparkrun', *sys.argv[1:]]
runpy.run_module('sparkrun',run_name='__main__')
"""
    result = subprocess.run(
        [sys.executable, "-c", code, "run", str(ROOT / "examples" / example), "--hosts", hosts, "--dry-run", "--trust"],
        env=cli_env, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "shared page cache clear precedes Flare serving" in result.stderr
