"""Real Git checkout, locking and builder publication with a fake Docker daemon."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys

import pytest

from sparkrun_flare import _build_host
from sparkrun_flare.builder import FlareBuilder, build_identity, image_reference, native_assets, parse_build
from test_prepare_host import git, commit
from test_recipe import self_recipe as recipe_factory

self_recipe = recipe_factory


@pytest.fixture(autouse=True)
def unpublished_registry(monkeypatch):
    from sparkrun_flare import registry

    def unavailable(settings):
        raise OSError("registry unavailable in source-build tests")

    monkeypatch.setattr(registry, "latest", unavailable)


@pytest.fixture
def build_fixture(tmp_path, monkeypatch):
    source = tmp_path / "source with 'quotes' $literal"
    source.mkdir()
    git(source, "init", "--initial-branch=main")
    (source / "Dockerfile").write_text("FROM scratch\n")
    (source / "flare-cli/src").mkdir(parents=True)
    (source / "flare-cli/src/main.rs").write_text("fn main() {}\n")
    (source / "flare-cli/Cargo.toml").write_text('[package]\nname = "fixture"\nversion = "0.0.0"\n')
    revision = commit(source, "pinned")
    commit(source, "newer moving head")
    recipes = tmp_path / "recipes with 'quotes' $literal"
    recipes.mkdir()
    git(recipes, "init", "--initial-branch=main")
    (recipes / "catalog.txt").write_text("pinned recipes")
    recipes_revision = commit(recipes, "pinned recipes")
    commit(recipes, "moving recipe head")
    home = tmp_path / "builder"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    docker = bin_dir / "docker"
    docker.write_text(f"""#!{sys.executable}
import json, os, sys, subprocess
from pathlib import Path
args = sys.argv[1:]
path = Path(os.environ['FAKE_DOCKER_STATE'])
state = json.loads(path.read_text()) if path.exists() else {{'images': {{}}, 'builds': []}}
def save(): path.write_text(json.dumps(state))
if args[0] == 'info':
    if os.environ.get('FAKE_DOCKER_DAEMON_DOWN'): sys.exit('daemon unavailable')
    print('linux')
elif args[:2] == ['image', 'inspect']:
    row = state['images'].get(args[2]) or next((row for row in state['images'].values() if row['Id'] == args[2]), None)
    if row is None: sys.exit('Error: No such image: ' + args[2])
    print(json.dumps([row]))
elif args[:2] == ['image', 'ls']:
    print('\\n'.join(dict.fromkeys(row['Id'] for row in state['images'].values())))
elif args[0] == 'pull':
    state.setdefault('pulls', []).append(args)
    row = state.get('registry', {{}}).get(args[-1])
    if row is not None: state['images'][args[-1]] = row
    save()
    if row is None: sys.exit('manifest unknown')
elif args[0] == 'run':
    image = args[args.index('--entrypoint')+2]
    row = state['images'].get(image) or next(row for row in state['images'].values() if row['Id'] == image)
    print(row.get('engine_digest', 'a'*64) + '  /usr/local/bin/flare')
elif args[0] == 'build':
    if '--network' not in args or args[args.index('--network')+1] != 'host':
        sys.exit('Docker bridge is unavailable; host build networking required')
    if os.environ.get('FAKE_DOCKER_FAIL'): sys.exit('injected compilation failure')
    overlay = any(arg.startswith('BASE_IMAGE=') for arg in args)
    labels = dict(args[i+1].split('=', 1) for i, arg in enumerate(args) if arg == '--label')
    head = json.loads(labels['io.sparkrun.flare.build'])['git_revision'] if overlay else subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    state.setdefault('attempts', []).append('overlay' if overlay else 'full')
    state.setdefault('native_contexts', []).append({{'source': Path('flare-cli/Cargo.toml').is_file(),
                                                   'helper': Path('flare-cli/src/sparkrun_core.rs').is_file()}})
    if overlay and os.environ.get('FAKE_DOCKER_OVERLAY_FAIL'):
        save()
        sys.exit('injected recipe-only build failure')
    state['builds'].append(head)
    recipes = Path('sparkrun-recipes')
    if recipes.exists():
        state.setdefault('recipes', []).append(subprocess.check_output(['git', '-C', str(recipes), 'rev-parse', 'HEAD'], text=True).strip())
    selected = args[args.index('-f')+1] if '-f' in args else 'Dockerfile'
    state.setdefault('dockerfiles', []).append(Path(selected).read_text())
    labels = dict(args[i+1].split('=', 1) for i, arg in enumerate(args) if arg == '--label')
    platform = args[args.index('--platform')+1].split('/')
    state['images'][args[args.index('-t')+1]] = {{'Id': 'sha256:' + head, 'Config': {{'Labels': labels}},
                                              'Os': platform[0], 'Architecture': platform[1]}}
    save()
elif args[:2] == ['image', 'tag']:
    state['images'][args[3]] = next(row for row in state['images'].values() if row['Id'] == args[2])
    save()
elif args[:2] == ['image', 'rm']:
    state['images'].pop(args[2], None)
    save()
else: sys.exit('unsupported ' + repr(args))
""")
    docker.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ["PATH"])
    state = tmp_path / "docker.json"
    monkeypatch.setenv("FAKE_DOCKER_STATE", str(state))
    settings = parse_build(
        {
            "git_url": str(source),
            "git_revision": revision,
            "platform": "linux/arm64",
            "recipes_git_url": str(recipes),
            "recipes_git_revision": recipes_revision,
        }
    )
    settings.update(identity=build_identity(settings), image=image_reference(settings), native_assets=native_assets(settings), offline=False)
    return settings, state, source


def test_exact_commit_build_and_reuse_without_git(build_fixture):
    settings, path, source = build_fixture
    assert _build_host.build(settings)["message"].startswith("Built")
    state = json.loads(path.read_text())
    assert state["builds"] == [settings["git_revision"]]
    assert state["dockerfiles"] == ["FROM scratch\n"]
    assert (source / "Dockerfile").read_text() == "FROM scratch\n"
    assert list(state["images"]) == [settings["image"]]
    source.rename(source.with_name("source-unavailable"))
    assert _build_host.build(settings)["message"].startswith("Reusing")
    assert json.loads(path.read_text())["builds"] == state["builds"]


def registry_image(settings):
    return {
        "Id": "sha256:" + "c" * 64,
        "RepoDigests": ["ghcr.io/spark-arena/sparkrun-flare@sha256:" + "b" * 64],
        "Os": "linux",
        "Architecture": "arm64",
        "Config": {"Labels": {"io.sparkrun.flare.build": json.dumps(settings["identity"], sort_keys=True, separators=(",", ":"))}},
    }


def test_prebuilt_image_is_pulled_verified_and_cached_without_source_checkout(build_fixture):
    settings, path, source = build_fixture
    settings["prebuilt_image"] = "ghcr.io/spark-arena/sparkrun-flare:git-example"
    source.rename(source.with_name("unavailable-source"))
    row = registry_image(settings)
    path.write_text(json.dumps({"images": {}, "builds": [], "registry": {settings["prebuilt_image"]: row}}))
    result = _build_host.build(settings)
    assert result["message"].startswith("Pulled")
    assert result["image"] == row["RepoDigests"][0]
    state = json.loads(path.read_text())
    assert state["builds"] == []
    assert state["images"][settings["image"]] == row
    assert state["pulls"] == [["pull", "--platform", "linux/arm64", settings["prebuilt_image"]]]
    cached = _build_host.build({**settings, "offline": True})
    assert cached["message"].startswith("Reusing")
    assert cached["image"] == result["image"]
    assert json.loads(path.read_text())["pulls"] == state["pulls"]


def test_prebuilt_cache_miss_reports_source_build_fallback(build_fixture, capsys):
    settings, path, _ = build_fixture
    settings["prebuilt_image"] = "ghcr.io/spark-arena/sparkrun-flare:git-unpublished"
    assert _build_host.build(settings)["message"].startswith("Built")
    assert "checking compatible engines before a full build" in capsys.readouterr().err
    assert json.loads(path.read_text())["builds"] == [settings["git_revision"]]


@pytest.mark.parametrize("fault", ["identity", "architecture"])
def test_prebuilt_integrity_failure_does_not_build_or_publish_local_tag(build_fixture, fault):
    settings, path, _ = build_fixture
    settings["prebuilt_image"] = "ghcr.io/spark-arena/sparkrun-flare:git-invalid"
    row = registry_image(settings)
    if fault == "identity":
        row["Config"]["Labels"] = {}
    else:
        row["Architecture"] = "amd64"
    path.write_text(json.dumps({"images": {}, "builds": [], "registry": {settings["prebuilt_image"]: row}}))
    with pytest.raises(RuntimeError, match="conflicting build identity|architecture"):
        _build_host.build(settings)
    state = json.loads(path.read_text())
    assert state["builds"] == []
    assert settings["image"] not in state["images"]


def test_offline_prebuilt_cache_miss_never_pulls(build_fixture):
    settings, path, _ = build_fixture
    with pytest.raises(RuntimeError, match="offline"):
        _build_host.build({**settings, "offline": True, "prebuilt_image": "ghcr.io/spark-arena/sparkrun-flare:latest"})
    assert not path.exists()


def test_default_prefers_latest_published_commit_and_reuses_it_offline(tmp_path, monkeypatch):
    from sparkrun_flare import builder, registry

    published = {"git_revision": "a" * 40, "prebuilt_image": "ghcr.io/spark-arena/sparkrun-flare@sha256:" + "b" * 64}
    monkeypatch.setattr(registry, "latest", lambda settings: published)
    monkeypatch.setattr(builder.subprocess, "run", lambda *args, **kwargs: pytest.fail("published latest must not query Git main"))
    settings = parse_build({"platform": "linux/arm64"})
    resolved = builder.resolve_build_source(settings, cache_dir=tmp_path)
    assert resolved == {**settings, **published}
    monkeypatch.setattr(registry, "latest", lambda settings: pytest.fail("offline must not query the registry"))
    assert builder.resolve_build_source(settings, cache_dir=tmp_path, offline=True) == resolved


def test_explicit_source_pin_does_not_query_latest(monkeypatch):
    from sparkrun_flare import builder, registry

    monkeypatch.setattr(registry, "latest", lambda settings: pytest.fail("explicit SHA must not query latest"))
    settings = parse_build({"platform": "linux/arm64", "git_revision": "a" * 40})
    assert builder.resolve_build_source(settings) == settings


def test_preparation_tracks_recipe_main_at_an_exact_commit_and_reuses_it_offline(build_fixture, tmp_path, monkeypatch):
    from sparkrun_flare.builder import resolve_build_source

    settings, _, _ = build_fixture
    assert parse_build({})["recipes_git_url"] == "https://github.com/local-inference-lab/hyperflare-recipes.git"
    assert parse_build({})["recipes_git_revision"] == "main"
    settings = {**settings, "kind": "prepare", "recipes_git_revision": "main"}
    first = resolve_build_source(settings, cache_dir=tmp_path)
    recipes = Path(settings["recipes_git_url"])
    assert first["recipes_git_revision"] == git(recipes, "rev-parse", "main").strip()
    commit(recipes, "new recipe main")
    second = resolve_build_source(settings, cache_dir=tmp_path)
    assert first["recipes_git_revision"] != second["recipes_git_revision"]
    assert image_reference(first) != image_reference(second)
    monkeypatch.setattr("sparkrun_flare.builder.subprocess.run", lambda *args, **kwargs: pytest.fail("offline must not contact Git"))
    assert resolve_build_source(settings, cache_dir=tmp_path, offline=True) == second
    assert settings["recipes_git_revision"] == "main"


def test_unresolved_recipe_main_is_not_used_offline_and_dry_run_does_not_resolve(tmp_path, monkeypatch):
    from sparkrun_flare.builder import resolve_build_source

    settings = {**parse_build({"git_revision": "a" * 40}), "kind": "prepare"}
    monkeypatch.setattr("sparkrun_flare.builder.subprocess.run", lambda *args, **kwargs: pytest.fail("must not contact Git"))
    assert resolve_build_source(settings, cache_dir=tmp_path, dry_run=True) == settings
    with pytest.raises(RuntimeError, match="offline: no resolved recipe main"):
        resolve_build_source(settings, cache_dir=tmp_path, offline=True)


def test_preparation_builder_never_pulls_the_serving_image_digest(self_recipe, monkeypatch):
    from sparkrun_flare import _compat
    from sparkrun.transports.session import HostCommandResult
    from sparkrun_flare._image import PREPARE_IMAGE_REPOSITORY

    received = []

    class Session:
        def execute(self, host, argv, **kwargs):
            payload = json.loads(argv[-1])
            received.append(payload)
            return HostCommandResult(
                host, 0, stdout=json.dumps({"image": payload["image"], "message": "built", "git_revision": "a" * 40}).encode()
            )

        def close(self):
            pass

    monkeypatch.setattr(_compat, "build_session", lambda ssh: Session())
    recipe = self_recipe(flare={"build": {"platform": "linux/arm64", "git_revision": "a" * 40, "recipes_git_revision": "b" * 40}})
    FlareBuilder().prepare(
        "",
        recipe,
        ["head"],
        builder_context={
            "build_settings": {
                "kind": "prepare",
                "prebuilt_image": "ghcr.io/spark-arena/sparkrun-flare@sha256:" + "c" * 64,
            }
        },
    )
    assert received[0]["prebuilt_image"].startswith(PREPARE_IMAGE_REPOSITORY + ":git-")
    assert received[0]["identity"]["recipes_git_revision"] == "b" * 40


def test_concurrent_builds_publish_once(build_fixture):
    settings, path, _ = build_fixture
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(_build_host.build, [settings, settings]))
    assert sum(result["message"].startswith("Built") for result in results) == 1
    assert len(json.loads(path.read_text())["builds"]) == 1


def test_failed_build_is_not_cached_and_can_retry(build_fixture, monkeypatch):
    settings, path, _ = build_fixture
    monkeypatch.setenv("FAKE_DOCKER_FAIL", "1")
    with pytest.raises(RuntimeError, match="injected compilation failure"):
        _build_host.build(settings)
    assert settings["image"] not in json.loads(path.read_text())["images"]
    monkeypatch.delenv("FAKE_DOCKER_FAIL")
    assert _build_host.build(settings)["message"].startswith("Built")


def test_offline_refuses_cache_miss_and_reuses_hit(build_fixture):
    settings, path, _ = build_fixture
    with pytest.raises(RuntimeError, match="offline"):
        _build_host.build({**settings, "offline": True})
    assert not path.exists()
    _build_host.build(settings)
    assert _build_host.build({**settings, "offline": True})["message"].startswith("Reusing")


@pytest.mark.parametrize("fault", ["identity", "architecture", "daemon"])
def test_conflicting_cache_or_daemon_error_never_rebuilds(build_fixture, monkeypatch, fault):
    settings, path, _ = build_fixture
    _build_host.build(settings)
    state = json.loads(path.read_text())
    row = state["images"][settings["image"]]
    if fault == "identity":
        row["Config"]["Labels"] = {}
    elif fault == "architecture":
        row["Architecture"] = "amd64"
    else:
        monkeypatch.setenv("FAKE_DOCKER_DAEMON_DOWN", "1")
    path.write_text(json.dumps(state))
    with pytest.raises(RuntimeError):
        _build_host.build(settings)
    assert json.loads(path.read_text())["builds"] == [settings["git_revision"]]


def test_missing_commit_never_publishes(build_fixture):
    settings, path, _ = build_fixture
    with pytest.raises(RuntimeError, match="git failed"):
        _build_host.build({**settings, "git_revision": "a" * 40})
    assert not path.exists()


def test_explicit_image_is_authoritative_without_host_calls(self_recipe, monkeypatch):
    from sparkrun_flare import _compat

    monkeypatch.setattr(_compat, "resolve_build_host", lambda *a: pytest.fail("must not probe/build supplied image"))
    recipe = self_recipe(container="registry.invalid/provided@sha256:" + "a" * 64)
    assert FlareBuilder().prepare(recipe.container, recipe, ["head"]) == recipe.container


@pytest.mark.parametrize("portable", [False, True])
@pytest.mark.parametrize("mode,host", [("local", "localhost"), ("push", "localhost"), ("delegated", "head")])
def test_builder_uses_distribution_source_and_closes_session(self_recipe, monkeypatch, mode, host, portable):
    from sparkrun_flare import _compat
    from sparkrun.transports.session import HostCommandResult

    calls = []
    remote = "ghcr.io/spark-arena/sparkrun-flare@sha256:" + "b" * 64

    class Session:
        def execute(self, selected, argv, **kwargs):
            calls.append((selected, json.loads(argv[-1]), kwargs["timeout"]))
            return HostCommandResult(
                selected,
                0,
                stdout=json.dumps(
                    {"image": remote if portable else json.loads(argv[-1])["image"], "message": "built", "git_revision": "a" * 40}
                ).encode(),
            )

        def close(self):
            calls.append("closed")

    monkeypatch.setattr(_compat, "build_session", lambda ssh: Session())
    recipe = self_recipe(flare={"build": {"timeout": 42, "platform": "linux/arm64", "git_revision": "a" * 40}})
    ref = FlareBuilder().prepare("", recipe, ["head"], transfer_mode=mode, ssh_kwargs={})
    assert calls[0][0] == host and calls[0][2] == 42
    assert ref == (remote if portable else calls[0][1]["image"])
    payload = calls[0][1]
    assert hashlib.sha256(payload["dockerfile"].encode()).hexdigest() == payload["identity"]["dockerfile"]
    assert calls[-1] == "closed"


def test_dry_run_and_pull_mode(self_recipe, monkeypatch):
    from sparkrun_flare import _compat

    monkeypatch.setattr(_compat, "build_session", lambda ssh: pytest.fail("dry run must not open a session"))
    recipe = self_recipe()
    assert FlareBuilder().prepare("", recipe, ["head"], dry_run=True).startswith("sparkrun-flare:git-")
    with pytest.raises(ValueError, match="explicit container"):
        FlareBuilder().prepare("", recipe, ["head"], transfer_mode="pull", dry_run=True)


def test_builder_cancels_session_after_timeout(self_recipe, monkeypatch):
    from sparkrun_flare import _compat

    closed = []

    class Session:
        def execute(self, *args, **kwargs):
            raise TimeoutError("budget expired")

        def close(self):
            closed.append(True)

    monkeypatch.setattr(_compat, "build_session", lambda ssh: Session())
    with pytest.raises(TimeoutError):
        FlareBuilder().prepare(
            "",
            self_recipe(flare={"build": {"platform": "linux/arm64", "git_revision": "a" * 40}}),
            ["head"],
            transfer_mode="delegated",
            ssh_kwargs={},
        )
    assert closed == [True]


@pytest.mark.parametrize("mode,expected", [("local", {}), ("delegated", {"ssh_user": "cluster-user"})])
def test_delegated_localhost_keeps_cluster_principal(self_recipe, monkeypatch, mode, expected):
    from sparkrun_flare import _compat
    from sparkrun.transports.session import HostCommandResult

    seen = []

    class Session:
        def execute(self, host, argv, **kwargs):
            assert host == "localhost"
            settings = json.loads(argv[-1])
            return HostCommandResult(
                host,
                0,
                stdout=json.dumps(
                    {
                        "image": settings["image"],
                        "message": "built",
                        "git_revision": settings["git_revision"],
                    }
                ).encode(),
            )

        def close(self):
            pass

    def session(ssh):
        seen.append(ssh)
        return Session()

    monkeypatch.setattr(_compat, "build_session", session)
    FlareBuilder().prepare(
        "",
        self_recipe(flare={"build": {"platform": "linux/arm64", "git_revision": "a" * 40}}),
        ["localhost"],
        transfer_mode=mode,
        ssh_kwargs={"ssh_user": "cluster-user"},
    )
    assert seen == [expected]


@pytest.mark.parametrize("kind,filename", [("serve", "Serve.Dockerfile"), ("prepare", "Prepare.Dockerfile")])
def test_dockerfile_change_invalidates_only_its_image(tmp_path, monkeypatch, kind, filename):
    from sparkrun_flare import builder

    for name in ("Serve.Dockerfile", "Prepare.Dockerfile"):
        (tmp_path / name).write_text("FROM scratch\n")
    for name in ("core.rs",):
        (tmp_path / name).write_text("native build input")
    monkeypatch.setattr(builder, "files", lambda package: tmp_path)
    settings = {**parse_build({"platform": "linux/arm64"}), "kind": kind}
    other = {**settings, "kind": "prepare" if kind == "serve" else "serve"}
    original, unchanged = image_reference(settings), image_reference(other)
    (tmp_path / filename).write_text("FROM scratch\nCOPY assets /assets\n")
    assert image_reference(settings) != original
    assert image_reference(other) == unchanged


@pytest.mark.parametrize("kind", ["serve", "prepare"])
def test_host_build_uses_bundled_dockerfile(build_fixture, kind):
    from sparkrun_flare.builder import dockerfile_contents

    settings, path, source = build_fixture
    settings["kind"] = kind
    settings.update(identity=build_identity(settings), image=image_reference(settings), dockerfile=dockerfile_contents(settings))
    _build_host.build(settings)
    state = json.loads(path.read_text())
    assert state["dockerfiles"] == [dockerfile_contents(settings)]
    assert state.get("recipes", []) == ([settings["recipes_git_revision"]] if kind == "prepare" else [])
    assert (source / "Dockerfile").read_text() == "FROM scratch\n"


@pytest.mark.parametrize("overlay_failure", [False, True])
def test_recipe_only_derivation_reuses_engine_and_retries_full_build_on_failure(build_fixture, monkeypatch, overlay_failure):
    from sparkrun_flare._image import container_assets
    from sparkrun_flare.builder import dockerfile_contents

    settings, path, source = build_fixture
    settings = {**settings, "kind": "prepare", "container_assets": container_assets(kind="prepare")}
    settings.update(identity=build_identity(settings), image=image_reference(settings), dockerfile=dockerfile_contents(settings))
    _build_host.build(settings)
    base_tag = settings["image"]
    recipes = Path(settings["recipes_git_url"])
    (recipes / "catalog.txt").write_text("new recipe catalog")
    revision = commit(recipes, "recipe-only update")
    settings["recipes_git_revision"] = revision
    settings.update(identity=build_identity(settings), image=image_reference(settings))
    if overlay_failure:
        monkeypatch.setenv("FAKE_DOCKER_OVERLAY_FAIL", "1")
    else:
        # No engine source is available: success proves derivation did not
        # checkout/recompile the engine to update only the recipe catalog.
        source.rename(source.with_name("engine-unavailable"))
    result = _build_host.build(settings)
    state = json.loads(path.read_text())
    assert result["image"] == settings["image"]
    assert state["attempts"] == (["full", "overlay", "full"] if overlay_failure else ["full", "overlay"])
    expected_contexts = [{"source": True, "helper": True}, {"source": False, "helper": False}]
    if overlay_failure:
        expected_contexts.append({"source": True, "helper": True})
    assert state["native_contexts"] == expected_contexts
    assert state["recipes"][-1] == revision
    assert set(state["images"]) == {base_tag, settings["image"]}
    assert "uv sync" in state["dockerfiles"][-1]


@pytest.mark.parametrize("key", ["recipes_git_url", "recipes_git_revision"])
def test_recipe_source_changes_only_preparation_image(key):
    settings = parse_build({"platform": "linux/arm64"})
    changed = {**settings, key: "a" * 40 if key.endswith("revision") else "https://example.org/recipes.git"}
    assert image_reference(settings) == image_reference(changed)
    assert image_reference({**settings, "kind": "prepare"}) != image_reference({**changed, "kind": "prepare"})


@pytest.mark.parametrize(
    "settings",
    [
        {"recipes_git_url": "-invalid"},
        {"recipes_git_url": ""},
        {"recipes_git_revision": "unresolved-branch"},
        {"recipes_git_revision": "a" * 39},
    ],
)
def test_invalid_recipe_source_is_rejected(settings):
    with pytest.raises(ValueError, match="recipes_git"):
        parse_build(settings)


def test_missing_recipe_commit_never_publishes(build_fixture):
    settings, path, _ = build_fixture
    settings = {**settings, "kind": "prepare", "recipes_git_revision": "a" * 40}
    settings.update(identity=build_identity(settings), image=image_reference(settings))
    with pytest.raises(RuntimeError, match="git failed"):
        _build_host.build(settings)
    assert not path.exists()


def test_default_tracks_main_and_resolves_new_commits_into_distinct_images(build_fixture, tmp_path):
    from sparkrun_flare.builder import resolve_build_source

    settings, _, source = build_fixture
    assert parse_build({})["git_revision"] == "main"
    settings = {**settings, "git_revision": "main"}
    first = resolve_build_source(settings, cache_dir=tmp_path)
    assert first["git_revision"] == git(source, "rev-parse", "main").strip()
    commit(source, "another bug fix")
    second = resolve_build_source(settings, cache_dir=tmp_path)
    assert first["git_revision"] != second["git_revision"]
    assert image_reference(first) != image_reference(second)
    assert settings["git_revision"] == "main"


def test_offline_main_reuses_saved_resolution_without_network(build_fixture, tmp_path, monkeypatch):
    from sparkrun_flare import builder

    settings, _, _ = build_fixture
    settings = {**settings, "git_revision": "main"}
    online = builder.resolve_build_source(settings, cache_dir=tmp_path)
    monkeypatch.setattr(builder.subprocess, "run", lambda *a, **kw: pytest.fail("offline resolution contacted Git"))
    assert builder.resolve_build_source(settings, cache_dir=tmp_path, offline=True) == online
    with pytest.raises(RuntimeError, match="no resolved Flare main"):
        builder.resolve_build_source(settings, cache_dir=tmp_path / "empty", offline=True)
    assert builder.resolve_build_source(settings, cache_dir=tmp_path / "empty", dry_run=True) == settings
    assert builder.resolve_build_source({**settings, "git_revision": "a" * 40}, cache_dir=tmp_path)["git_revision"] == "a" * 40


def test_main_resolution_failure_requires_explicit_offline_or_pin(build_fixture, tmp_path, monkeypatch):
    from sparkrun_flare import builder

    settings, _, _ = build_fixture
    settings = {**settings, "git_revision": "main"}
    builder.resolve_build_source(settings, cache_dir=tmp_path)

    def unavailable(*args, **kwargs):
        raise OSError("unreachable")

    monkeypatch.setattr(builder.subprocess, "run", unavailable)
    with pytest.raises(RuntimeError, match="Cannot resolve Flare main"):
        builder.resolve_build_source(settings, cache_dir=tmp_path)


@pytest.mark.parametrize("digests", [[], ["ghcr.io/spark-arena/sparkrun-flare@sha256:" + "d" * 64]])
def test_cached_image_does_not_claim_a_different_latest_publication(build_fixture, digests):
    settings, path, _ = build_fixture
    settings["prebuilt_image"] = "ghcr.io/spark-arena/sparkrun-flare@sha256:" + "e" * 64
    row = registry_image(settings)
    row["RepoDigests"] = digests
    path.write_text(json.dumps({"images": {settings["image"]: row}, "builds": []}))
    result = _build_host.build(settings)
    assert result["image"] == (digests[0] if digests else settings["image"])
    assert "pulls" not in json.loads(path.read_text())


def test_successful_digest_pull_is_retained_when_docker_omits_repo_digests(build_fixture):
    settings, path, _ = build_fixture
    settings["prebuilt_image"] = "ghcr.io/spark-arena/sparkrun-flare@sha256:" + "b" * 64
    row = registry_image(settings)
    row["RepoDigests"] = []
    path.write_text(json.dumps({"images": {}, "builds": [], "registry": {settings["prebuilt_image"]: row}}))
    assert _build_host.build(settings)["image"] == settings["prebuilt_image"]


@pytest.mark.parametrize("prefix", ["", "library/", "docker.io/library/", "index.docker.io/library/"])
def test_containerd_local_build_digest_is_not_reported_as_a_registry_publication(build_fixture, prefix):
    settings, path, _ = build_fixture
    settings["prebuilt_image"] = "ghcr.io/spark-arena/sparkrun-flare:git-unpublished"
    row = registry_image(settings)
    repository = settings["image"].rsplit(":", 1)[0]
    row["RepoDigests"] = [prefix + repository + "@sha256:" + "d" * 64]
    path.write_text(json.dumps({"images": {settings["image"]: row}, "builds": []}))
    result = _build_host.build(settings)
    assert result["image"] == settings["image"]
    assert "pulls" not in json.loads(path.read_text())
    reference = _build_host.reused_serving_engine(settings, row)["image"]
    assert reference == repository + ":engine-" + row["Id"].removeprefix("sha256:")
    assert json.loads(path.read_text())["images"][reference] == row


def test_reused_local_engine_has_transferable_tag_without_changing_image(build_fixture):
    settings, path, _ = build_fixture
    row = registry_image(settings)
    row["RepoDigests"] = []
    original = json.loads(json.dumps(row))
    path.write_text(json.dumps({"images": {"old-helper:cached":row}, "builds":[]}))
    result = _build_host.reused_serving_engine(settings, row)
    assert not result["image"].startswith("sha256:") and "@" not in result["image"]
    state = json.loads(path.read_text())
    assert state["images"][result["image"]] == original
    assert settings["image"] not in state["images"]
    assert state["builds"] == []


def test_reused_published_engine_retains_registry_pin_without_retagging(build_fixture, monkeypatch):
    settings, _, _ = build_fixture
    row = registry_image(settings)
    monkeypatch.setattr(_build_host, "command", lambda *a, **k: pytest.fail("published pin should not be retagged"))
    assert _build_host.reused_serving_engine(settings, row)["image"] == row["RepoDigests"][0]


def test_reused_local_engine_rejects_invalid_identity_before_tagging(build_fixture, monkeypatch):
    settings, _, _ = build_fixture
    row = registry_image(settings)
    row.update(Id="sha256:invalid", RepoDigests=[])
    monkeypatch.setattr(_build_host, "command", lambda *a, **k: pytest.fail("invalid identity must not be tagged"))
    with pytest.raises(RuntimeError, match="invalid Docker image ID"):
        _build_host.reused_serving_engine(settings, row)
