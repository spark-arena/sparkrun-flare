"""Use Sparkrun's real launch materializer; no GPU, SSH, or downloads."""

from types import SimpleNamespace

from sparkrun import api
from sparkrun.core.cluster_manager import ClusterDefinition
from sparkrun.core.hardware import AcceleratorSpec, HostHardware
from sparkrun.core.scheduler import RankAssignment, RankSlot
from sparkrun.plugins import Recipe
from sparkrun_flare import FlareRuntime


def test_prepared_package_mounts_and_runtime_command_survive_materialization(monkeypatch):
    from sparkrun_flare import FlareDockerExecutor
    from sparkrun.orchestration import executor as registry

    original_names, original_get = registry._known_executor_names, registry.get_executor
    monkeypatch.setattr(registry, "_known_executor_names", lambda v=None: original_names(v) | {"flare-docker"})
    monkeypatch.setattr(
        registry, "get_executor", lambda name, v=None: FlareDockerExecutor if name == "flare-docker" else original_get(name, v)
    )
    recipe = Recipe.from_dict(
        {
            "recipe_version": "2",
            "runtime": "flare",
            "container": "example/flare@sha256:" + "a" * 64,
            "model": "/srv/flare/package",
            "mode": "solo",
            "defaults": {
                "package_filename": "export.safetensors",
                "served_model_name": "local-model",
                "trust_store": "/trust/trust.toml",
                "publisher_keys": ["/trust/publisher.json"],
            },
            "executor_config": {"volumes": ["/srv/flare/trust:/trust:ro"]},
        }
    )
    hardware = HostHardware(
        [
            AcceleratorSpec("nvidia", "gb10", count=1, memory_gb=128, capabilities=frozenset({"cuda"})),
        ]
    )
    cluster = ClusterDefinition(name="test", hosts=["spark"], hosts_hardware={"spark": hardware}, cache_dir="/cache/hf")
    runtime = FlareRuntime()
    plan = api.RunPlan(
        recipe=recipe,
        runtime=runtime,
        cluster=cluster,
        candidate_hosts=("spark",),
        host_list=("spark",),
        is_solo=True,
        placement=RankAssignment(by_rank=(RankSlot("spark", 0),), hosts_used=("spark",)),
        workload_id="sparkrun_flare_test",
    )
    options = api.RunOptions(recipe=recipe, hosts=("spark",), overrides={"port": 9001})
    sctx = SimpleNamespace(config=SimpleNamespace(hf_cache_dir="/cache/hf"))
    spec = api.materialize(options, plan=plan, sctx=sctx)
    assert spec.engine == "flare" and spec.world_size == 1
    (unit,) = spec.units
    assert "exec flare run /srv/flare/package/export.safetensors" in unit.command[4]
    assert "--port 9001" in unit.command[4]
    assert "--served-model-name local-model" in unit.command[4]
    assert "--trust-store /trust/trust.toml" in unit.command[4]
    mounts = {mount.target: mount for mount in unit.mounts}
    assert mounts["/srv/flare/package"].source == "/srv/flare/package"
    assert mounts["/srv/flare/package"].read_only
    assert mounts["/trust"].source == "/srv/flare/trust" and mounts["/trust"].read_only
    assert unit.image_digest == "sha256:" + "a" * 64
