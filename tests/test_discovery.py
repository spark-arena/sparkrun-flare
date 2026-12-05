"""Real core status and stop-all dispatch must never force-remove Flare ranks."""

import json

from sparkrun import api
from sparkrun.core.cluster_manager import ClusterDefinition
from sparkrun.orchestration import executor as registry, primitives, ssh
from sparkrun.orchestration.executors.docker import DockerExecutor
from sparkrun.orchestration.ssh import RemoteResult
from sparkrun_flare import FlareDockerExecutor

FLARE_JOB = "sparkrun_" + "a" * 16 + "_" + "b" * 12
OTHER_JOB = "sparkrun_" + "c" * 16 + "_" + "d" * 12


def test_status_and_stop_all_use_the_plugin_even_with_default_docker_and_no_metadata(monkeypatch, tmp_path):
    flare_name = FlareDockerExecutor.node_container_name(FLARE_JOB, 0)
    other_name = DockerExecutor.container_name(OTHER_JOB, "solo")
    rows = [
        {
            "Names": flare_name,
            "ID": "flare-id",
            "Labels": "sparkrun.distribution=sparkrun,sparkrun.runtime=flare,sparkrun.rank=0",
            "Status": "Up",
            "Image": "flare:local",
        },
        {
            "Names": other_name,
            "ID": "other-id",
            "Labels": "sparkrun.distribution=sparkrun,sparkrun.runtime=vllm",
            "Status": "Up",
            "Image": "vllm:local",
        },
    ]
    output = "\n".join(map(json.dumps, rows))
    monkeypatch.setattr(ssh, "run_remote_scripts_parallel", lambda hosts, *a, **kw: [RemoteResult(host, 0, output, "") for host in hosts])
    classes = {"docker": DockerExecutor, "flare-docker": FlareDockerExecutor}
    monkeypatch.setattr(registry, "list_executors", lambda v=None: list(classes))
    monkeypatch.setattr(registry, "_known_executor_names", lambda v=None: set(classes))
    from sparkrun.orchestration.executors import _base

    monkeypatch.setattr(_base, "_registered_executor_names", lambda: set(classes))
    monkeypatch.setattr(registry, "get_executor", lambda name, v=None: classes[name])
    cluster = ClusterDefinition(name="test", hosts=["head"], executor="docker")
    snapshot = registry.query_status_for_cluster(cluster, ["head"])
    workloads = snapshot.hosts[0].workloads
    assert len(workloads) == 2
    attributed = {container.name: container.executor for workload in workloads for container in workload.containers}
    assert attributed == {flare_name: "flare-docker", other_name: "docker"}
    # Exercise API discovery, classification and actual dispatch, without
    # running teardown on a Docker daemon. The scripts themselves have separate
    # process-level tests in test_shutdown.py.
    calls = {}

    def cleanup(host_containers, *, executor, **kwargs):
        calls[executor.executor_name] = host_containers
        return {host: RemoteResult(host, 0, f"sparkrun_removed={len(names)}\n", "") for host, names in host_containers.items()}

    monkeypatch.setattr(primitives, "cleanup_containers_by_host", cleanup)
    result = api.stop_all(cluster=cluster, cache_dir=str(tmp_path))
    assert result.containers_removed == 2
    assert calls == {"docker": {"head": [other_name]}, "flare-docker": {"head": [flare_name]}}


def test_all_generated_names_are_owned_by_the_plugin():
    executor = FlareDockerExecutor()
    names = executor.enumerate_containers(FLARE_JOB, 2)
    assert executor.container_name(FLARE_JOB, "solo") in names
    assert executor.node_container_name(FLARE_JOB, 1) in names
    from sparkrun.orchestration.executors.docker import _CONTAINER_NAME_RE

    assert all(name.endswith("_flare") and not _CONTAINER_NAME_RE.match(name) for name in names)
