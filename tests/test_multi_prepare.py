"""Explicit preparation groups retain per-recipe settings and reject unrelated cores."""

from dataclasses import replace
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from sparkrun.api import RunOptions
from sparkrun_flare import artifacts, combined, multi_prepare, managed
from test_recipe import self_recipe as self_recipe, context
from test_plugin import cli_env as cli_env, cli


@pytest.fixture
def pair(self_recipe, monkeypatch):
    def make(tp, prefill, **extra):
        return self_recipe(world=tp, model="checkpoint/source", model_revision="b" * 40,
            flare={"build": {"git_revision": "c" * 40, "recipes_git_revision": "d" * 40},
                   "download": {"repository": "production/core", "revision": "main", "publisher_namespace": "production",
                                "publisher_fingerprint": "a" * 64},
                   "prepare": {"prefill_chunk_size": prefill, "max_concurrency": 32, "autotune_effort": "default"}}, **extra)
    recipes = {"tp3": make(3, 6144), "tp4": make(4, 8192)}
    monkeypatch.setattr(multi_prepare, "resolve_recipe", lambda ref, **kw: recipes[ref])
    return recipes


def test_group_members_keep_distinct_prefills_and_normalize_order(pair):
    options = RunOptions(recipe="tp4")
    first = multi_prepare.members(options, ["tp4", "tp3", "tp4"], sctx=None)
    second = multi_prepare.members(options, ["tp3", "tp4"], sctx=None)
    assert [v for _, v in first] == [v for _, v in second]
    assert [v["prepare"]["prefill_chunk_size"] for _, v in first] == [6144, 8192]


@pytest.mark.parametrize("field", ["model", "revision", "repository", "signer", "engine", "recipes", "quantization", "env"])
def test_unrelated_or_weight_incompatible_recipes_fail_before_planning(pair, monkeypatch, field):
    recipe = pair["tp3"]
    item = recipe.plugin_item("flare")
    if field == "model":
        recipe.model = "unrelated/model"
    elif field == "revision":
        recipe.model_revision = "e" * 40
    elif field == "repository":
        item["download"]["repository"] = "other/core"
    elif field == "signer":
        item["download"]["publisher_fingerprint"] = "e" * 64
    elif field == "engine":
        item["build"]["git_revision"] = "e" * 40
    elif field == "recipes":
        item["build"]["recipes_git_revision"] = "e" * 40
    elif field == "quantization":
        item["prepare"]["expert_scale_compression"] = "native"
    else:
        item["prepare"]["env"] = {"LD_LIBRARY_PATH": "/other/driver"}
    planning = Mock(side_effect=AssertionError("must validate compatibility first"))
    monkeypatch.setattr(multi_prepare.operations, "context", planning)
    with pytest.raises(ValueError, match="incompatible"):
        multi_prepare.prepare(RunOptions(recipe="tp4", dry_run=True), ["tp4", "tp3"], sctx=None)
    planning.assert_not_called()


@pytest.mark.parametrize("tp3_mode,tp4_mode", [(True, False), (False, True), (True, None), (None, True)])
def test_packed_prefill_mismatch_fails_before_planning(pair, monkeypatch, tp3_mode, tp4_mode):
    for name, mode in (("tp3", tp3_mode), ("tp4", tp4_mode)):
        if mode is not None:
            pair[name].plugin_item("flare")["prepare"]["packed_prefill"] = mode
    planning = Mock(side_effect=AssertionError("must validate compatibility first"))
    monkeypatch.setattr(multi_prepare.operations, "context", planning)
    with pytest.raises(ValueError, match="incompatible packed_prefill"):
        multi_prepare.prepare(RunOptions(recipe="tp4", dry_run=True), ["tp4", "tp3"], sctx=None)
    planning.assert_not_called()


@pytest.mark.parametrize("tp3_mode,tp4_mode", [(None, None), (False, None), (None, False), (False, False), (True, True)])
def test_matching_packed_prefill_modes_remain_compatible(pair, tp3_mode, tp4_mode):
    for name, mode in (("tp3", tp3_mode), ("tp4", tp4_mode)):
        if mode is not None:
            pair[name].plugin_item("flare")["prepare"]["packed_prefill"] = mode
    assert len(multi_prepare.members(RunOptions(recipe="tp4"), ["tp4", "tp3"], sctx=None)) == 2


def test_group_rejects_conflicting_tp_and_global_override(pair):
    pair["tp3"].defaults["tensor_parallel"] = 4
    with pytest.raises(ValueError, match="same TP4"):
        multi_prepare.members(RunOptions(recipe="tp4"), ["tp4", "tp3"], sctx=None)
    with pytest.raises(ValueError, match="omit --tp"):
        multi_prepare.members(RunOptions(recipe="tp4", overrides={"tensor_parallel": 4}), ["tp4", "tp3"], sctx=None)


def test_layout_affects_capture_identity_but_not_normal_recipe_intent(pair):
    recipe = pair["tp3"]
    facts = {h: {"platform": "linux/arm64", "gpu": h} for h in ("a", "b", "c")}
    ctx = context(recipe)
    ctx.plan.host_list = tuple(facts)
    normal = artifacts.intent(ctx, facts)
    layout = {"group": "a" * 32, "lcm_shards": 12}
    grouped = replace(ctx, options=replace(ctx.options, strategy_options={"flare_capture_layout": layout}))
    assert artifacts.intent(grouped, facts) != normal
    assert artifacts.intent(ctx, facts) == normal
    assert managed.artifact_key(recipe, facts, "serve", preparation_image="prep") != managed.artifact_key(
        recipe, facts, "serve", preparation_image="prep", capture_layout=layout,
    )


def test_capture_adapter_supplies_common_layout_and_pinned_destination():
    group = "a" * 32
    flags = combined.capture_arguments({"group": group, "lcm_shards": 12}, f"/sparkrun-flare/groups/{group}/member/core")
    assert flags == ["--_lcm-shards", "12", "--_lcm-atom-dir", f"/sparkrun-flare/groups/{group}/atoms",
                     "--_export-destination", f"/sparkrun-flare/groups/{group}/member/core"]
    with pytest.raises(ValueError):
        combined.capture_arguments({"group": group, "lcm_shards": 12}, "/outside/core")


def test_managed_run_retains_container_destination_when_mapping_host_settings():
    session = managed.ManagedSession(Mock(), None, {}, {"head": {"root": "/home/cache", "uid": 1000, "gid": 1000}}, "prep", "key", 1)
    logical = "/sparkrun-flare/groups/group/member/core"
    argv = ["python3", "-c", "helper", "run", json.dumps({"argv": ["ignition", "export"], "export_destination": logical})]
    settings = json.loads(session.command("head", argv)[-1])
    assert settings["export_destination"] == logical
    assert "docker" == settings["argv"][0]


def test_multi_recipe_real_cli_dry_run(cli_env, tmp_path):
    base = {"recipe_version": "2", "runtime": "flare", "model": "checkpoint/source", "model_revision": "b" * 40,
            "min_nodes": 4, "max_nodes": 4, "defaults": {"tensor_parallel": 4},
            "flare": {"build": {"git_revision": "c" * 40, "recipes_git_revision": "d" * 40},
                      "download": {"repository": "production/core", "revision": "main", "publisher_namespace": "production",
                                   "publisher_fingerprint": "a" * 64},
                      "prepare": {"prefill_chunk_size": 8192, "max_concurrency": 32}}}
    (tmp_path / "tp4.yaml").write_text(yaml.safe_dump(base))
    (tmp_path / "tp3.yaml").write_text("include: tp4\nmin_nodes: 3\nmax_nodes: 3\ndefaults:\n  tensor_parallel: 3\nflare:\n  prepare:\n    prefill_chunk_size: 6144\n")
    result = cli(cli_env, "flare", "prepare", str(tmp_path / "tp4.yaml"), str(tmp_path / "tp3.yaml"),
                 "--hosts", "h0.invalid,h1.invalid,h2.invalid,h3.invalid", "--dry-run", "--trust", "--json")
    assert result.returncode == 0, result.stdout + result.stderr
    value = json.loads(result.stdout)
    assert value["lcm_shards"] == 12
    assert [d["prepare"]["prefill_chunk_size"] for d in value["deployments"]] == [6144, 8192]
    assert [len(d["hosts"]) for d in value["deployments"]] == [3, 4]


@pytest.fixture
def execution(pair, monkeypatch):
    contexts = []
    facts = {f"h{i}": {"platform": "linux/arm64", "root": f"/cache/{i}", "gpu": str(i)} for i in range(4)}
    for tp in (3, 4):
        ctx = context(pair[f"tp{tp}"], strategy_options={"flare_rebuild": True})
        ctx.plan.host_list = tuple(facts)[:tp]
        contexts.append(ctx)
    monkeypatch.setattr(combined, "inventory", lambda op: facts)
    monkeypatch.setattr(combined, "require_idle", lambda *a: None)
    monkeypatch.setattr(combined, "scope_operation", lambda *a, **kw: (SimpleNamespace(config=SimpleNamespace(cache_dir="/cache")), {}))
    source = {**multi_prepare.build_settings(pair["tp4"]), "kind": "prepare"}
    monkeypatch.setattr(combined, "resolve_build_source", lambda *a, **kw: dict(source))
    captured = []
    def capture(options, **kwargs):
        captured.append(options)
        source = dict(options.strategy_options["flare_resolved_source"])
        return None, {"source": source, "key": f"member{len(captured)}", "artifact": {}, "image": "serve", "preparation_image": "prep"}
    monkeypatch.setattr(combined.operations, "prepare", capture)
    aliases = Mock()
    monkeypatch.setattr(combined.artifacts, "remember", aliases)
    return contexts, facts, captured, aliases


def test_success_registers_combined_artifact_for_both_recipes_after_assembly(execution, monkeypatch):
    contexts, facts, captured, aliases = execution
    monkeypatch.setattr(combined, "assemble", lambda *a: {"key": "combined", "image": "serve", "preparation_image": "prep"})
    result = combined.execute(contexts[0].options, contexts, {"group": "a" * 32, "lcm_shards": 12}, sctx=None)
    assert len(captured) == 2 and aliases.call_count == 2
    assert all(call.args[1]["key"] == "combined" for call in aliases.call_args_list)
    assert result["combined"]["tensor_parallel_sizes"] == [3, 4]
    assert "kind" not in captured[0].strategy_options["flare_resolved_source"]
    assert captured[0].recipe is not contexts[0].plan.recipe
    assert captured[0].recipe.plugin_item("flare")["build"]["git_revision"] == "c" * 40
    assert captured[1].strategy_options["flare_resolved_source"] == captured[0].strategy_options["flare_resolved_source"]


def test_failed_assembly_keeps_prior_recipe_selections(execution, monkeypatch):
    contexts, facts, captured, aliases = execution
    monkeypatch.setattr(combined, "assemble", Mock(side_effect=RuntimeError("incompatible native manifests")))
    with pytest.raises(RuntimeError, match="incompatible native manifests"):
        combined.execute(contexts[0].options, contexts, {"group": "a" * 32, "lcm_shards": 12}, sctx=None)
    aliases.assert_not_called()


def test_member_capture_failure_cannot_replace_aliases(execution, monkeypatch):
    contexts, facts, captured, aliases = execution
    capture = combined.operations.prepare
    def fail_second(options, **kwargs):
        if captured:
            raise RuntimeError("TP4 capture failed")
        return capture(options, **kwargs)
    monkeypatch.setattr(combined.operations, "prepare", fail_second)
    assembly = Mock()
    monkeypatch.setattr(combined, "assemble", assembly)
    with pytest.raises(RuntimeError, match="TP4 capture failed"):
        combined.execute(contexts[0].options, contexts, {"group": "a" * 32, "lcm_shards": 12}, sctx=None)
    aliases.assert_not_called()
    assembly.assert_not_called()


def test_group_preflights_all_hosts_before_first_capture(execution, monkeypatch):
    contexts, facts, captured, aliases = execution
    check = Mock(side_effect=RuntimeError("fourth host busy"))
    monkeypatch.setattr(combined, "require_idle", check)
    with pytest.raises(RuntimeError, match="fourth host busy"):
        combined.execute(contexts[0].options, contexts, {"group": "a" * 32, "lcm_shards": 12}, sctx=None)
    check.assert_called_once_with(contexts[-1], facts)
    assert not captured
    aliases.assert_not_called()


def test_assembly_keeps_large_request_on_container_stdin(execution, monkeypatch):
    contexts, facts, _, _ = execution
    for row in facts.values():
        row.update(uid=1000, gid=1000)
    states = [{"key": f"member{tp}", "preparation_image": "prep", "image": "serve",
               "artifact": {"provenance": "x" * 150_000}} for tp in (3, 4)]
    seen = []

    def execute(host, command, *, input_data=None, timeout=None):
        assert command[command.index("--network") + 1] == "none"
        if command[-1] == "assemble":
            # Docker closes container stdin unless this flag precedes the image.
            assert command.index("--interactive") < command.index("prep")
            assert len(input_data) > 128 * 1024
            request = json.loads(input_data)
            assert [m["tensor_parallel"] for m in request["members"]] == [3, 4]
            assert [m["source"] for m in request["members"]] == [
                "/sparkrun-flare/packages/member3", "/sparkrun-flare/packages/member4",
            ]
            assert all(m["record"] == state["artifact"] for m, state in zip(request["members"], states, strict=True))
            assert max(len(arg.encode()) for arg in command) < 128 * 1024
            seen.append(request)
            value = {"profile": [{"namespace": "local-development", "development": True}], "core_id": "core"}
        else:
            assert "sparkrun-flare-core" in command and "verify" in command
            assert "--interactive" not in command and input_data is None
            value = {"core_id": "core"}
        return SimpleNamespace(returncode=0, stdout=json.dumps(value).encode(), stderr=b"")

    base = SimpleNamespace(execute=execute)
    monkeypatch.setattr(combined, "open_cluster_host_session", lambda *a, **kw: base)
    monkeypatch.setattr(managed.ManagedSession, "acquire", lambda self: None)
    monkeypatch.setattr(managed.ManagedSession, "close", lambda self: None)
    monkeypatch.setattr(combined, "host_call", lambda *a, **kw: None)
    monkeypatch.setattr(combined, "_checked", lambda *a, **kw: b'{"model.safetensors": "digest"}')
    monkeypatch.setattr(combined, "_copy", lambda *a, **kw: None)
    monkeypatch.setattr("sparkrun_flare._compat.stage_auxiliary_image", lambda *a, **kw: None)
    result = combined.assemble(contexts[-1], contexts, states, facts,
                               {"group": "a" * 32, "tensor_parallel_sizes": [3, 4]}, {})
    assert result["managed"] is True and len(seen) == 1
