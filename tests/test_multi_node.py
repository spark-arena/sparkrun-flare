import shlex
from types import SimpleNamespace

import pytest

from sparkrun.core.scheduler import RankAssignment, RankSlot
from sparkrun.plugins import Recipe
from sparkrun_flare import FlareRuntime, FlareDockerExecutor


def recipe(**defaults):
    return Recipe.from_dict(
        {
            "recipe_version": "2",
            "runtime": "flare",
            "container": "flare:local",
            "model": "/packages/tp2",
            "mode": "cluster",
            "defaults": {"tensor_parallel": 2, **defaults},
        }
    )


def test_rank_commands_share_capacity_and_trust_but_only_head_has_http_options():
    runtime = FlareRuntime()
    item = recipe(max_num_seqs=4, gpu_memory_utilization=0.8, api_key_file="/trust/key", publisher_keys=["/trust/pub"], roce_ring=True)
    placement = RankAssignment(by_rank=(RankSlot("head", 1), RankSlot("peer", 2)), hosts_used=("head", "peer"))
    for rank in range(2):
        argv = shlex.split(runtime.generate_node_command(item, {}, "10.0.0.1", 2, rank, init_port=29800, placement=placement))
        assert argv[argv.index("--rank") + 1] == str(rank)
        assert argv[argv.index("--rendezvous") + 1] == "10.0.0.1:29800"
        assert argv[argv.index("--gpus") + 1] == "0"  # Executor selects the physical GPU.
        assert "--memory-limit=0.8" in argv and "--max-concurrency" in argv
        assert "--publisher-keys" in argv and "--roce-ring" in argv
        assert ("--host" in argv) == (rank == 0)
        assert ("--api-key-file" in argv) == (rank == 0)
    assert runtime.native_rendezvous_port(item, num_nodes=2) is None


def test_multiple_ranks_on_one_host_are_rejected():
    placement = RankAssignment(by_rank=(RankSlot("head", 0), RankSlot("head", 1)), hosts_used=("head",))
    with pytest.raises(ValueError, match="distinct host"):
        FlareRuntime().generate_node_command(recipe(), {}, "10.0.0.1", 2, 0, placement=placement)


@pytest.mark.parametrize("tp", [0, False, 17])
def test_bad_world_sizes_rejected(tp):
    with pytest.raises(ValueError):
        FlareRuntime().generate_node_command(recipe(tensor_parallel=tp), {}, "10.0.0.1", 2, 0)


def test_native_stop_head_first_and_failure_is_propagated(monkeypatch):
    from sparkrun.orchestration import primitives

    calls = []
    monkeypatch.setattr(
        primitives,
        "cleanup_containers_by_host",
        lambda mapping, **kw: calls.extend(mapping) or {host: SimpleNamespace(returncode=7, success=False) for host in mapping},
    )
    runtime = FlareRuntime()
    runtime.executor = FlareDockerExecutor()
    assert runtime._stop_cluster(["head", "peer"], "sparkrun_test") == 7
    assert calls == ["head"]


def test_shared_native_launcher_generates_both_rank_commands(monkeypatch):
    runtime = FlareRuntime()
    runtime.executor = FlareDockerExecutor()
    generated = {}
    original = runtime.generate_node_command

    def record(*args, **kwargs):
        command = original(*args, **kwargs)
        generated[kwargs["node_rank"]] = command
        return command

    monkeypatch.setattr(runtime, "generate_node_command", record)
    assert (
        runtime._run_cluster(
            ["head.invalid", "peer.invalid"], "flare:local", recipe=recipe(), overrides={}, cluster_id="sparkrun_test", dry_run=True
        )
        == 0
    )
    assert "--rank 0" in generated[0] and "--rank 1" in generated[1]
    assert "--rendezvous" in generated[0] and "--rendezvous" in generated[1]


def test_chain_and_switch_routing_reach_every_rank():
    runtime = FlareRuntime()
    item = recipe(roce_chain=True, roce_switch_only=True, no_advertise=True, scheduler_terminal_value=16, pool_ram_memory="-16G")
    for rank in range(2):
        argv = shlex.split(runtime.generate_node_command(item, {}, "10.0.0.1", 2, rank))
        assert {"--roce-chain", "--roce-switch-only", "--pool-ram-memory=-16G"} <= set(argv)
        assert "--roce-ring" not in argv
        assert ("--no-advertise" in argv) == (rank == 0)
        assert ("--scheduler-terminal-value" in argv) == (rank == 0)
    with pytest.raises(ValueError, match="conflict"):
        runtime.generate_node_command(recipe(roce_ring=True, roce_chain=True), {}, "10.0.0.1", 2, 0)
