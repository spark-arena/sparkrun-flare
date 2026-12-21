"""Use the core runtime-cache lifecycle for Flare prefix-cache storage."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sparkrun.api import RunOptions
from sparkrun.core.runtime_cache import RuntimeCacheMounts
from sparkrun_flare import FlareRuntime, _compat
from test_recipe import self_recipe as self_recipe


@pytest.fixture
def activation(self_recipe, monkeypatch, tmp_path):
    def setup(world=2, *, dry_run=False, enabled=None, prefix="/cache/runtime/prefix-tp2"):
        hosts = tuple("node%d" % rank for rank in range(world))
        recipe = self_recipe(world, defaults={"tensor_parallel": world, "prefix_cache_disk": prefix})
        options = RunOptions(recipe=recipe, dry_run=dry_run, runtime_cache=enabled)
        plan = SimpleNamespace(recipe=recipe, runtime=FlareRuntime(), cluster=SimpleNamespace(env=None), placement=None)
        execution = SimpleNamespace(plan=plan, options=options, sctx=SimpleNamespace(variables={}, progress=None))
        ctx = SimpleNamespace(
            execution=execution,
            serve_port=8000,
            hosts=hosts,
            container_image="flare:local",
            images_by_node=("flare:local",) * world,
            serve_command="flare run core",
            cluster_id="test",
            detached=True,
            follow=False,
            effective_cache_dir="/cache/hf",
            comm_env=None,
            ib_ip_map=None,
            ib_iface_map=None,
        )
        executors = {
            host: Mock(executor_name="flare-docker", needs_image=True, config=SimpleNamespace(volumes=[], network="host", devices=[]))
            for host in hosts
        }
        monkeypatch.setattr("sparkrun.orchestration.executor.resolve_executor", Mock(side_effect=list(executors.values())))
        monkeypatch.setattr("sparkrun.plugins.resolve_distributed_image", lambda image, host, **kw: image)
        monkeypatch.setattr(_compat, "scope_operation", lambda *a, **kw: (SimpleNamespace(config=SimpleNamespace()), {}))
        leaf = str(tmp_path / "runtime-cache/flare/model")
        cache = RuntimeCacheMounts(
            leaf=leaf, family_root=str(tmp_path / "runtime-cache/flare"), volumes={leaf: "/cache/runtime"}, dirs=[leaf]
        )
        resolve = Mock(return_value=None if enabled is False else cache)
        monkeypatch.setattr("sparkrun.core.launcher.resolve_launch_runtime_cache", resolve)
        return ctx, executors, cache, resolve

    return setup


@pytest.mark.parametrize("world", [1, 2])
@pytest.mark.parametrize("dry_run", [False, True])
def test_managed_prefix_cache_is_prepared_on_each_host_and_forwarded_to_native_launch(activation, world, dry_run):
    ctx, executors, cache, resolve = activation(world, dry_run=dry_run)
    _, kwargs = _compat.prepare_runtime_activation(ctx, {})
    assert kwargs["runtime_cache"] is cache
    assert resolve.call_args.kwargs["host_list"] == list(ctx.hosts)
    assert resolve.call_args.kwargs["dry_run"] is dry_run
    for host, executor in executors.items():
        if dry_run:
            executor.ensure_runtime_cache.assert_not_called()
        else:
            executor.ensure_runtime_cache.assert_called_once_with(cache, [host], ssh_kwargs={})
    assert kwargs["recipe"].defaults["prefix_cache_disk"].startswith("/cache/runtime/")


def test_disabled_managed_cache_fails_before_serving_in_an_ephemeral_directory(activation):
    ctx, executors, _, resolve = activation(enabled=False)
    with pytest.raises(ValueError, match="requires an enabled, available runtime cache"):
        _compat.prepare_runtime_activation(ctx, {})
    assert resolve.call_args.kwargs["cli_override"] == {"enabled": False}
    for executor in executors.values():
        executor.ensure_runtime_cache.assert_not_called()


def test_explicit_prefix_cache_mount_retains_user_managed_paths(activation):
    ctx, executors, _, resolve = activation(prefix="/my-mounted-prefix-cache")
    _, kwargs = _compat.prepare_runtime_activation(ctx, {})
    assert kwargs["runtime_cache"] is None
    resolve.assert_not_called()
    for executor in executors.values():
        executor.ensure_runtime_cache.assert_not_called()


def test_managed_prefix_path_cannot_escape_cache_root(activation):
    ctx, _, _, resolve = activation(prefix="/cache/runtime/../../elsewhere")
    with pytest.raises(ValueError, match="cannot escape"):
        _compat.prepare_runtime_activation(ctx, {})
    resolve.assert_not_called()
