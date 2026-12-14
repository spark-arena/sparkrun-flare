"""Original recipe integration exercised through the host's real hook registry."""

import json
from types import SimpleNamespace

import pytest

from sparkrun.plugins import Recipe, register_recipe_item
from sparkrun.core.execution import ExecutionContext, resolve_recipe_execution, run_preparation_steps
from sparkrun.api import RunOptions
from sparkrun_flare.recipe import FLARE_ITEM, FLARE_STRATEGY, build_preparation
from sparkrun_flare.preparation import plan_preparation, execute_preparation, IGNITION_ITEM
from sparkrun_flare.builder import image_reference, parse_build
from test_preparation import LocalHosts, fake_tools as preparation_tools
from test_plugin import cli_env as plugin_environment, cli, ROOT

fake_tools = preparation_tools
cli_env = plugin_environment


@pytest.fixture
def self_recipe(monkeypatch):
    from sparkrun_flare.builder import FlareBuilder
    from sparkrun.core import bootstrap

    original_builder = bootstrap.get_builder
    monkeypatch.setattr(bootstrap, "get_builder", lambda name, v=None: FlareBuilder() if name == "flare" else original_builder(name, v))
    register_recipe_item("flare", FLARE_ITEM, owner="flare", execution_strategy=FLARE_STRATEGY, build_preparation=build_preparation)
    register_recipe_item("ignition", IGNITION_ITEM, owner="flare")

    def make(world=1, flare=None, **extra):
        return Recipe.from_dict(
            {
                "recipe_version": "2",
                "runtime": "flare",
                "model": "/packages/new",
                "mode": "solo" if world == 1 else "cluster",
                "defaults": {"tensor_parallel": world},
                "flare": {} if flare is None else flare,
                **extra,
            }
        )

    return make


def context(recipe, *, dry_run=False, offline=False, **options):
    return ExecutionContext(
        options=RunOptions(recipe=recipe, dry_run=dry_run, **options),
        plan=SimpleNamespace(
            recipe=recipe,
            host_list=("head",),
            placement=None,
            offline=SimpleNamespace(offline=offline),
            cluster=SimpleNamespace(transfer_mode="delegated"),
        ),
        sctx=SimpleNamespace(),
    )


@pytest.mark.parametrize(
    "value",
    [
        None,
        [],
        {"unknown": 1},
        {"version": True},
        {"version": 2},
        {"prepare": {}},
        {"prepare": {"model": "foo", "mystery": 1}},
        {"build": {"git_revision": "unresolved-branch"}},
        {"build": {"platform": "linux/mips"}},
        {"build": {"timeout": False}},
    ],
)
def test_schema_rejects_malformed_settings(self_recipe, value):
    from sparkrun.core.recipe import RecipeError

    with pytest.raises(RecipeError):
        if value is None:
            Recipe.from_dict({"runtime": "flare", "model": "/packages/new", "flare": None})
        else:
            self_recipe(flare=value)


def test_roundtrip_and_fingerprint(self_recipe):
    from sparkrun.orchestration.job_metadata import derive_recipe_fingerprint as recipe_fingerprint

    recipe = self_recipe(flare={"prepare": {"model": "qwen3.8-27b"}})
    exported = recipe.to_dict()
    assert exported["flare"]["build"]["git_revision"] == parse_build({})["git_revision"]
    restored = Recipe.from_dict(exported)
    assert restored.plugin_item("flare") == recipe.plugin_item("flare")
    assert recipe_fingerprint(restored) == recipe_fingerprint(recipe)
    altered = self_recipe(flare={"prepare": {"model": "qwen3.8-flash"}})
    assert recipe_fingerprint(altered) != recipe_fingerprint(recipe)


def test_hook_registry_preserves_runtime_and_order(self_recipe, monkeypatch):
    import sparkrun_flare.recipe as module
    from sparkrun_flare import _compat

    events = []
    monkeypatch.setattr(_compat, "require_preparation_trust", lambda ctx: None)
    monkeypatch.setattr(_compat, "scope_operation", lambda *a, **kw: (None, {}))
    monkeypatch.setattr(module, "inventory", lambda ctx: {"head": {"platform": "linux/arm64"}})
    monkeypatch.setattr(module, "_resolve_source", lambda ctx, receipts: events.append("source") or {"git_revision": "a" * 40})
    monkeypatch.setattr(module, "_prepare_image", lambda ctx, receipts: events.append("image") or "flare:test")
    monkeypatch.setattr("sparkrun.plugins.open_cluster_host_session", lambda *a, **kw: "session")
    monkeypatch.setattr(module, "execute_preparation", lambda *a, **kw: events.append(("package", kw["reuse"], kw["offline"])))
    ctx = context(self_recipe(flare={"prepare": {"model": "qwen3.8-27b"}}))
    strategy, steps = resolve_recipe_execution(ctx)
    assert strategy is FLARE_STRATEGY
    run_preparation_steps(ctx, steps)
    assert events == ["source", "image", ("package", True, False)]


def test_launch_freezes_one_source_commit_for_serving_and_preparation(self_recipe, monkeypatch, tmp_path):
    import sparkrun_flare.recipe as module
    from sparkrun_flare import _compat
    from unittest.mock import Mock

    settings = parse_build({"git_revision": "b" * 40})
    resolver = Mock(return_value=settings)
    monkeypatch.setattr(module, "resolve_build_source", resolver)
    monkeypatch.setattr(_compat, "require_preparation_trust", lambda ctx: None)
    monkeypatch.setattr(_compat, "scope_operation", lambda *a, **kw: (SimpleNamespace(config=SimpleNamespace(cache_dir=tmp_path)), {}))
    monkeypatch.setattr(module, "inventory", lambda ctx: {"head": {"platform": "linux/arm64"}})
    builds = []

    def image(ctx, receipts):
        builds.append(receipts["flare.source"]["git_revision"])
        return "serve:pinned"

    def package(ctx, facts, image, *, source_settings):
        builds.append(source_settings["git_revision"])
        return {"managed": True}

    monkeypatch.setattr(module, "_prepare_image", image)
    monkeypatch.setattr(module, "prepare_managed", package)
    monkeypatch.setattr("sparkrun_flare.artifacts.remember", lambda *args: None)
    ctx = context(self_recipe(model="org/model"))
    _, steps = resolve_recipe_execution(ctx)
    run_preparation_steps(ctx, steps)
    assert resolver.call_count == 1
    assert builds == ["b" * 40, "b" * 40]
    assert ctx.plan.recipe.plugin_item("flare")["build"]["git_revision"] == "main"


def test_explicit_image_skips_build_step(self_recipe, monkeypatch):
    from sparkrun_flare import _compat

    staged = []
    monkeypatch.setattr(_compat, "stage_auxiliary_image", lambda ctx, ref, **kw: staged.append(ref))
    ctx = context(self_recipe(container="provided:pin"), dry_run=True)
    _, steps = resolve_recipe_execution(ctx)
    receipts = run_preparation_steps(ctx, steps)
    assert receipts["flare.image"] == "provided:pin"
    assert staged == ["provided:pin"]


def test_untrusted_recipe_refuses_before_session(self_recipe, monkeypatch):
    from sparkrun.core import launcher

    monkeypatch.setattr(launcher, "resolve_recipe_trust", lambda *a, **kw: False)
    with pytest.raises(ValueError, match="--trust"):
        resolve_recipe_execution(context(self_recipe()))
    _, steps = resolve_recipe_execution(context(self_recipe(), dry_run=True))
    assert steps


def test_gpu_zero_placement_required(self_recipe):
    from dataclasses import replace
    from sparkrun.core.scheduler import RankAssignment, RankSlot

    ctx = context(self_recipe(flare={"prepare": {"model": "qwen3.8-27b"}}), dry_run=True)
    ctx.plan.placement = RankAssignment(by_rank=(RankSlot("head", 1),), hosts_used=("head",))
    with pytest.raises(ValueError, match="GPU 0"):
        resolve_recipe_execution(replace(ctx))


@pytest.mark.parametrize("world", [1, 2])
def test_repeated_preparation_reuses_complete_verified_package(self_recipe, fake_tools, tmp_path, world):
    hosts = ["head", "peer"][:world]
    config = {"model": "qwen3.8-27b", **fake_tools}
    if world > 1:
        config["rendezvous"] = "10.0.0.1:29630"
    recipe = self_recipe(world, flare={"prepare": config})
    plan = plan_preparation(recipe, hosts)
    execute_preparation(plan, LocalHosts(tmp_path), reuse=True, report=lambda _: None)
    for host in hosts:
        receipt = json.loads((tmp_path / host / "packages/new/.sparkrun-flare.json").read_text())
        assert receipt["fingerprint"] == plan.settings["fingerprint"]
    second = LocalHosts(tmp_path)
    execute_preparation(plan_preparation(recipe, hosts), second, reuse=True, offline=True, report=lambda _: None)
    assert second._closed
    assert not any(operation in ("stage", "preflight", "process", "publish") for _, operation in second.events)


@pytest.mark.parametrize("fault", ["changed", "corrupt", "unowned", "partial"])
def test_reuse_rejects_mismatch_without_overwrite(self_recipe, fake_tools, tmp_path, fault):
    world = 2 if fault == "partial" else 1
    hosts = ["head", "peer"][:world]
    settings = {"model": "qwen3.8-27b", **fake_tools}
    if world == 2:
        settings["rendezvous"] = "10.0.0.1:29630"
    plan = plan_preparation(self_recipe(world, flare={"prepare": settings}), hosts)
    execute_preparation(plan, LocalHosts(tmp_path), reuse=True, report=lambda _: None)
    target = tmp_path / "head/packages/new"
    if fault == "changed":
        plan.settings["fingerprint"] = "different"
    elif fault == "corrupt":
        (target / "weights.safetensors").write_bytes(b"bad")
    elif fault == "unowned":
        (target / ".sparkrun-flare.json").unlink()
    else:
        (tmp_path / "peer/packages/new").rename(tmp_path / "peer/packages/moved")
    session = LocalHosts(tmp_path)
    with pytest.raises(RuntimeError):
        execute_preparation(plan, session, reuse=True, report=lambda _: None)
    assert session._closed
    assert not any(operation in ("stage", "preflight", "process", "publish") for _, operation in session.events)
    assert target.exists()


def test_offline_missing_package_does_not_capture(self_recipe, fake_tools, tmp_path):
    plan = plan_preparation(self_recipe(flare={"prepare": {"model": "qwen3.8-27b", **fake_tools}}), ["head"])
    session = LocalHosts(tmp_path)
    with pytest.raises(RuntimeError, match="offline"):
        execute_preparation(plan, session, reuse=True, offline=True, report=lambda _: None)
    assert session.events == [("head", "cached")]


@pytest.mark.parametrize(
    "example,hosts", [("self-contained.yaml", "head.invalid"), ("self-contained-multi-node.yaml", "head.invalid,peer.invalid")]
)
def test_real_cli_single_step_dry_run(cli_env, example, hosts):
    result = cli(cli_env, "-vvv", "run", str(ROOT / "examples" / example), "--hosts", hosts, "--dry-run", "--trust")
    assert result.returncode == 0, result.stdout + result.stderr
    output = result.stdout + result.stderr
    assert "Flare image: reuse" in output
    assert "Flare managed preparation" in output and "flare run" in output
    assert image_reference(parse_build({})) in output
    if "," in hosts:
        assert "join" in output and "--rank 1" in output


def test_validation_rejects_conflicting_ownership(self_recipe):
    assert any("not both" in issue for issue in self_recipe(ignition={"model": "source"}).validate())
    assert any("builder: flare" in issue for issue in self_recipe(builder="eugr").validate())
    assert any("flare.build" in issue for issue in self_recipe(builder_config={"mystery": 1}).validate())
    assert any("linux/arm64" in issue for issue in self_recipe(2, flare={"build": {"platform": "linux/amd64"}}).validate())


def test_preparation_overrides_are_used_in_plan(self_recipe):
    recipe = self_recipe(flare={"prepare": {"model": "source"}})
    plan = plan_preparation(recipe, ["head"], overrides={"package_filename": "nested/output.safetensors"})
    assert plan.settings["filename"] == "nested/output.safetensors"
    assert "--output" not in plan.commands[0]


def test_builder_selection_without_mapping_dry_run(cli_env, tmp_path):
    path = tmp_path / "builder.yaml"
    path.write_text('recipe_version: "2"\nruntime: flare\nbuilder: flare\nmodel: /packages/ready\nmode: solo\n')
    result = cli(cli_env, "-vvv", "run", str(path), "--hosts", "head.invalid", "--dry-run", "--trust")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Flare image: reuse" in result.stdout + result.stderr
    assert "flare run" in result.stdout + result.stderr


def test_preparation_failure_does_not_run_dependent_steps(self_recipe, monkeypatch):
    from sparkrun_flare import _compat
    import sparkrun_flare.recipe as module

    monkeypatch.setattr(_compat, "require_preparation_trust", lambda ctx: None)

    def fail(*args):
        raise RuntimeError("image build failed")

    monkeypatch.setattr(module, "inventory", lambda ctx: {})
    monkeypatch.setattr(module, "_resolve_source", lambda ctx, receipts: {"git_revision": "a" * 40})
    monkeypatch.setattr(module, "_prepare_image", fail)
    monkeypatch.setattr("sparkrun.plugins.open_cluster_host_session", lambda *a, **kw: pytest.fail("must not start capture"))
    ctx = context(self_recipe(flare={"prepare": {"model": "source"}}))
    _, steps = resolve_recipe_execution(ctx)
    with pytest.raises(RuntimeError, match="image build failed"):
        run_preparation_steps(ctx, steps)


def test_published_core_benchmark_export_replays_exact_image(self_recipe, monkeypatch, tmp_path):
    import yaml
    from unittest.mock import Mock
    from sparkrun.benchmarking.base import BenchmarkExecution
    from sparkrun_flare import _compat, builder, download
    import sparkrun_flare.recipe as module

    remote = "ghcr.io/spark-arena/sparkrun-flare@sha256:" + "a" * 64
    recipe = self_recipe(
        model="local-inference-lab/Inkling-2-Mini-FLARE",
        model_revision="5be79544bb1a066220154bdeb8534fd5ffea9a40",
        flare={"download": {"publisher_namespace": "local-inference-lab", "publisher_fingerprint": "b" * 64}},
    )
    staged = []
    published = Mock(return_value={"published": True})
    monkeypatch.setattr(_compat, "require_preparation_trust", lambda ctx: None)
    monkeypatch.setattr(_compat, "scope_operation", lambda *a, **kw: (SimpleNamespace(config=SimpleNamespace(cache_dir=tmp_path)), {}))
    monkeypatch.setattr(_compat, "stage_auxiliary_image", lambda ctx, image, **kw: staged.append(image))
    monkeypatch.setattr(module, "inventory", lambda ctx: {"head": {"platform": "linux/arm64"}})
    monkeypatch.setattr(module, "resolve_build_source", lambda settings, **kw: {**settings, "git_revision": "c" * 40})
    monkeypatch.setattr(builder.FlareBuilder, "prepare", lambda *a, **kw: remote)
    monkeypatch.setattr(download, "prepare_published", published)
    monkeypatch.setattr(module, "prepare_managed", lambda *a, **kw: pytest.fail("published cores must not compile"))
    original_context = context(recipe, dry_run=True)
    _, steps = resolve_recipe_execution(original_context)
    first = run_preparation_steps(original_context, steps)
    measured = BenchmarkExecution(
        recipe=recipe,
        container_image=first["flare.image"],
        container_image_sha="sha256:" + "d" * 64,
        container_image_sha_pinned=True,
    )
    exported = Recipe.from_dict(yaml.safe_load(measured.recipe_provenance()["text"]))
    assert exported.container == remote
    assert exported.model_revision == recipe.model_revision
    assert exported.plugin_item("flare")["download"] == recipe.plugin_item("flare")["download"]
    assert "prepare" not in exported.plugin_item("flare")
    monkeypatch.setattr(builder.FlareBuilder, "prepare", lambda *a, **kw: pytest.fail("replay must use the exact image"))
    monkeypatch.setattr(module, "resolve_build_source", lambda *a, **kw: pytest.fail("replay must not resolve main"))
    replay = context(exported, dry_run=True)
    _, steps = resolve_recipe_execution(replay)
    second = run_preparation_steps(replay, steps)
    assert second["flare.image"] == remote
    assert staged == [remote, remote]
    assert published.call_count == 2
    assert published.call_args.args[2] == remote


@pytest.mark.parametrize("holder", ["node", "control", "wrong_id", "no_digest", "absent"])
def test_legacy_image_id_recovers_only_from_matching_cached_identity(self_recipe, monkeypatch, holder):
    from sparkrun_flare import _compat
    import sparkrun_flare.recipe as module

    image_id = "sha256:" + "a" * 64
    remote = "ghcr.io/spark-arena/sparkrun-flare@sha256:" + "b" * 64
    identity = (image_id if holder != "wrong_id" else "sha256:" + "c" * 64, [] if holder == "no_digest" else [remote])
    monkeypatch.setattr(_compat, "scope_operation", lambda *a, **kw: (None, {}))
    monkeypatch.setattr(
        "sparkrun.containers.distribute._check_remote_image_identities",
        lambda *a, **kw: {"head": identity} if holder in {"node", "wrong_id", "no_digest"} else {},
    )
    monkeypatch.setattr("sparkrun.containers.registry.get_image_identity", lambda *a: identity if holder == "control" else (None, []))
    staged = []
    monkeypatch.setattr(_compat, "stage_auxiliary_image", lambda ctx, image, **kw: staged.append(image))
    ctx = context(self_recipe(container=image_id))
    if holder in {"node", "control"}:
        assert module._prepare_image(ctx, {}) == remote
        assert staged == [remote]
    else:
        with pytest.raises(ValueError, match="bare digest.*registry digest"):
            module._prepare_image(ctx, {})
        assert staged == []


def test_digest_image_probe_uses_verified_local_binding(self_recipe, monkeypatch):
    from unittest.mock import Mock
    from sparkrun_flare import _compat
    from sparkrun_flare.runtime import FlareRuntime

    remote = "ghcr.io/spark-arena/sparkrun-flare@sha256:" + "a" * 64
    installed = "sha256:" + "b" * 64
    ctx = context(self_recipe(container=remote))
    ctx.plan.runtime = FlareRuntime()
    ctx.plan.host_hardware = {}
    ctx.plan.cluster.mgmt_interface = None
    ctx.sctx.variables = {}
    monkeypatch.setattr(
        _compat, "scope_operation", lambda *a, **kw: (SimpleNamespace(config=SimpleNamespace(hf_cache_dir="/cache/hf")), {})
    )
    monkeypatch.setattr("sparkrun.core.image_preparation.prepare_images", lambda *a, **kw: None)
    monkeypatch.setattr("sparkrun.core.image_preparation.stage_prepared_images", lambda *a, **kw: None)
    monkeypatch.setattr(
        "sparkrun.orchestration.distribution.resolve_auto_transfer_mode", lambda *a, **kw: SimpleNamespace(mode="delegated")
    )
    monkeypatch.setattr(
        "sparkrun.plugins.resolve_distributed_image",
        lambda ref, host, **kw: installed if ref == remote and host == "head" else pytest.fail("wrong image binding"),
    )
    probe = Mock()
    monkeypatch.setattr("sparkrun.core.launcher._verify_image_command_passthrough", probe)
    _compat.stage_auxiliary_image(ctx, remote, serving=True)
    assert probe.call_args.args[1:3] == (installed, ["head"])


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("revision", ["a" * 40, "main"])
def test_activation_records_only_the_automatically_resolved_source_commit(self_recipe, explicit, revision):
    from unittest.mock import Mock

    recipe = self_recipe(**({"container": "custom/flare:pin"} if explicit else {}))
    ctx = SimpleNamespace(
        execution=context(recipe),
        prepared=SimpleNamespace(receipts={"flare.source": {"git_revision": revision}}),
    )
    runtime = Mock()
    runtime.run.return_value = 0
    result = FLARE_STRATEGY.activate(ctx, (runtime, {"image": "serving:pin"}))
    assert result.rc == 0
    assert result.runtime_info == ({"flare_git_revision": revision} if not explicit and revision != "main" else {})
    runtime.run.assert_called_once_with(image="serving:pin")


@pytest.mark.parametrize("dry_run", [False, True])
@pytest.mark.parametrize(
    "digest",
    [
        "sha256:398666e7bc70f0c385f5592c1a321e93563f4e278e933020a3936d71dc760e7d",
        "sha256:ede56fd97f2abb35b0ac37ed287cc3766124462f91edc680a1572eb909c47cce",
    ],
)
def test_frozen_publication_fallback_needs_no_cached_image_or_registry_lookup(self_recipe, monkeypatch, digest, dry_run):
    from unittest.mock import Mock
    from sparkrun_flare import _compat, download
    from sparkrun_flare._image import IMAGE_REPOSITORY
    import sparkrun_flare.recipe as module

    recipe = self_recipe(
        model="local-inference-lab/Inkling-2-Mini-FLARE",
        model_revision="5be79544bb1a066220154bdeb8534fd5ffea9a40",
        container=digest,
        flare={"download": {"publisher_namespace": "local-inference-lab", "publisher_fingerprint": "b" * 64}},
    )
    remote = IMAGE_REPOSITORY + "@" + digest
    ctx = context(recipe, dry_run=dry_run)
    monkeypatch.setattr(_compat, "scope_operation", lambda *a, **kw: pytest.fail("frozen fallback must not probe hosts"))
    monkeypatch.setattr(
        "sparkrun.containers.distribute._check_remote_image_identities", lambda *a, **kw: pytest.fail("no image cache required")
    )
    monkeypatch.setattr("sparkrun.containers.registry.get_image_identity", lambda *a, **kw: pytest.fail("no control Docker required"))
    monkeypatch.setattr("sparkrun_flare.registry.document", lambda *a, **kw: pytest.fail("no runtime registry search"))
    monkeypatch.setattr("sparkrun_flare.builder.FlareBuilder.prepare", lambda *a, **kw: pytest.fail("no serving image build"))
    staged = Mock()
    monkeypatch.setattr(_compat, "stage_auxiliary_image", staged)
    image = module._prepare_image(ctx, {})
    assert image == remote
    staged.assert_called_once_with(ctx, remote, serving=True)
    monkeypatch.setattr(module, "prepare_managed", lambda *a, **kw: pytest.fail("no core compilation"))
    published = Mock(return_value={"published": True})
    monkeypatch.setattr(download, "prepare_published", published)
    assert module._prepare_package(ctx, {"flare.image": image, "flare.hosts": {}}) == {"published": True}
    published.assert_called_once_with(ctx, {}, remote)


def test_legacy_publication_allowlist_has_a_fixed_cutoff():
    from sparkrun_flare._image import LEGACY_PUBLISHED_IMAGE_DIGESTS

    assert LEGACY_PUBLISHED_IMAGE_DIGESTS == frozenset(
        {
            "sha256:398666e7bc70f0c385f5592c1a321e93563f4e278e933020a3936d71dc760e7d",
            "sha256:ede56fd97f2abb35b0ac37ed287cc3766124462f91edc680a1572eb909c47cce",
        }
    )


@pytest.mark.parametrize(
    "container",
    [
        None,
        "ghcr.io/spark-arena/sparkrun-flare@sha256:" + "a" * 64,
        "ghcr.io/spark-arena/sparkrun-flare:git-example",
        "sha256:398666e7bc70f0c385f5592c1a321e93563f4e278e933020a3936d71dc760e7d",
        "sha256:ede56fd97f2abb35b0ac37ed287cc3766124462f91edc680a1572eb909c47cce",
    ],
)
def test_untrusted_published_core_does_not_require_general_recipe_trust(self_recipe, monkeypatch, container):
    from sparkrun.core import launcher

    monkeypatch.setattr(launcher, "resolve_recipe_trust", lambda *a, **kw: False)
    recipe = self_recipe(
        model="org/published",
        model_revision="a" * 40,
        flare={"download": {"publisher_namespace": "example", "publisher_fingerprint": "b" * 64}},
        **({"container": container} if container else {}),
    )
    ctx = context(recipe)
    assert not ctx.options.trust
    strategy, steps = resolve_recipe_execution(ctx)
    assert strategy is FLARE_STRATEGY
    assert [step.name for step in steps] == ["flare.hosts", "flare.source", "flare.image", "flare.package"]


@pytest.mark.parametrize("feature", ["managed_core", "explicit_prepare", "custom_source", "volumes", "privileged"])
def test_execution_or_host_overrides_still_require_recipe_trust(self_recipe, monkeypatch, feature):
    from sparkrun.core import launcher

    monkeypatch.setattr(launcher, "resolve_recipe_trust", lambda recipe, trust, **kw: trust)
    flare = {"download": {"publisher_namespace": "example", "publisher_fingerprint": "b" * 64}}
    extra = {"model": "org/published", "model_revision": "a" * 40}
    if feature == "managed_core":
        flare = {}
    elif feature == "explicit_prepare":
        flare = {"prepare": {"model": "qwen3.8-27b"}}
        extra = {}
    elif feature == "custom_source":
        flare["build"] = {"git_url": "https://example.org/custom-flare.git"}
    elif feature == "volumes":
        extra["executor_config"] = {"volumes": ["/private:/private:ro"]}
    else:
        extra["executor_config"] = {"privileged": True}
    from sparkrun.core.recipe import RecipeError

    recipe = self_recipe(flare=flare, **extra)
    error = RecipeError if feature in {"volumes", "privileged"} else ValueError
    with pytest.raises(error, match="--trust"):
        resolve_recipe_execution(context(recipe))
    assert resolve_recipe_execution(context(recipe, trust=True))[1]


def test_published_explicit_image_ignores_unused_custom_build_source(self_recipe, monkeypatch):
    from sparkrun.core import launcher

    monkeypatch.setattr(launcher, "resolve_recipe_trust", lambda *a, **kw: False)
    recipe = self_recipe(
        model="org/published",
        model_revision="a" * 40,
        container="ghcr.io/spark-arena/sparkrun-flare:pinned",
        flare={
            "download": {"publisher_namespace": "example", "publisher_fingerprint": "b" * 64},
            "build": {"git_url": "https://example.org/unused-source.git"},
        },
    )
    assert resolve_recipe_execution(context(recipe))[1]


@pytest.mark.parametrize(
    "container",
    [
        "example/flare:pinned",
        "ghcr.io/spark-arena/sparkrun-flare-fork:pinned",
        "ghcr.io/another-org/sparkrun-flare:pinned",
        "sparkrun-flare:local",
        "sha256:" + "c" * 64,
    ],
)
def test_nonstandard_verifier_image_still_requires_recipe_trust(self_recipe, monkeypatch, container):
    from sparkrun.core import launcher

    monkeypatch.setattr(launcher, "resolve_recipe_trust", lambda recipe, trust, **kw: trust)
    recipe = self_recipe(
        model="org/published",
        model_revision="a" * 40,
        container=container,
        flare={"download": {"publisher_namespace": "example", "publisher_fingerprint": "b" * 64}},
    )
    with pytest.raises(ValueError, match="--trust"):
        resolve_recipe_execution(context(recipe))
    assert resolve_recipe_execution(context(recipe, trust=True))[1]
