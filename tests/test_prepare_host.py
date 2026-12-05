import importlib.util
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import venv

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("prepare_host", ROOT / "scripts/prepare-host.py")
host = importlib.util.module_from_spec(spec)
spec.loader.exec_module(host)


def git(root, *args):
    return subprocess.run(
        ["git", "-C", str(root), "-c", "core.hooksPath=/dev/null", *args],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    ).stdout.strip()


def commit(root, contents):
    (root / "version.txt").write_text(contents)
    git(root, "add", ".")
    git(root, "-c", "user.name=Fixture", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false", "commit", "-m", contents)
    return git(root, "rev-parse", "HEAD")


@pytest.fixture
def upstream(tmp_path):
    path = tmp_path / "upstream"
    path.mkdir()
    git(path, "init", "--initial-branch=develop-next")
    (path / "src/sparkrun/runtimes").mkdir(parents=True)
    (path / "src/sparkrun/runtimes/base.py").write_text("")
    (path / "pyproject.toml").write_text('[project]\nname = "sparkrun"\n')
    commit(path, "develop-next")
    git(path, "switch", "-c", "release/beta")
    commit(path, "beta")
    git(path, "switch", "develop-next")
    return path


def test_default_develop_next_updates_and_switches_branches(tmp_path, upstream):
    project = tmp_path / "plugin"
    repository = upstream.as_uri()  # file:// exercises shallow Git transfers instead of local-copy optimization.
    selected = host.prepare_host(project, repository=repository)
    assert selected == project / ".dev/sparkrun"
    assert (selected / "version.txt").read_text() == "develop-next"
    assert git(selected, "rev-parse", "--is-shallow-repository") == "true"
    revision = commit(upstream, "new develop-next")
    host.prepare_host(project, repository=repository)
    assert git(selected, "rev-parse", "HEAD") == revision
    assert git(selected, "rev-list", "--count", "HEAD") == "1"
    host.prepare_host(project, branch="release/beta", repository=repository)
    assert (selected / "version.txt").read_text() == "beta"
    assert git(selected, "rev-list", "--count", "HEAD") == "1"
    host.prepare_host(project, repository=repository)
    assert (selected / "version.txt").read_text() == "new develop-next"
    assert git(selected, "rev-list", "--count", "HEAD") == "1"


@pytest.mark.parametrize("branch", ["develop-next", "release/beta"])
def test_existing_empty_directory_is_cloned(tmp_path, upstream, branch):
    managed = tmp_path / ".dev/sparkrun"
    managed.mkdir(parents=True)

    selected = host.prepare_host(tmp_path, branch=branch, repository=upstream.as_uri())

    assert selected == managed
    assert (managed / ".git").is_dir()
    assert git(managed, "rev-parse", "HEAD") == git(upstream, "rev-parse", "refs/heads/" + branch)
    assert git(managed, "rev-list", "--count", "HEAD") == "1"


def test_explicit_checkout_wins_without_git_changes(tmp_path, upstream, monkeypatch):
    before = git(upstream, "rev-parse", "HEAD")
    (upstream / "version.txt").write_text("local edits")

    def unexpected_git(*args):
        pytest.fail("Explicit checkout must not invoke Git")

    monkeypatch.setattr(host, "git", unexpected_git)
    assert host.prepare_host(tmp_path, checkout=str(upstream), branch="not even a valid branch") == upstream
    assert git(upstream, "rev-parse", "HEAD") == before
    assert (upstream / "version.txt").read_text() == "local edits"
    assert not (tmp_path / ".dev").exists()


def test_missing_explicit_checkout_does_not_fall_back_to_clone(tmp_path):
    with pytest.raises(ValueError, match="SPARKRUN_CHECKOUT is not a directory"):
        host.prepare_host(tmp_path, checkout=str(tmp_path / "missing"))
    assert not (tmp_path / ".dev").exists()


@pytest.mark.parametrize("branch", ["", "-bad", "bad branch", "../develop-next", "@{-1}"])
def test_invalid_branch_rejected_before_clone(tmp_path, branch):
    with pytest.raises(ValueError, match="Invalid SPARKRUN_BRANCH"):
        host.prepare_host(tmp_path, branch=branch)
    assert not (tmp_path / ".dev").exists()


@pytest.mark.parametrize("filename", ["version.txt", "untracked.txt"])
def test_managed_local_changes_are_preserved(tmp_path, upstream, filename):
    project = tmp_path / "plugin"
    selected = host.prepare_host(project, repository=str(upstream))
    before = git(selected, "rev-parse", "HEAD")
    (selected / filename).write_text("local edits")
    with pytest.raises(ValueError, match="local changes"):
        host.prepare_host(project, branch="release/beta", repository=str(upstream))
    assert git(selected, "rev-parse", "HEAD") == before
    assert (selected / filename).read_text() == "local edits"


def test_missing_remote_branch_preserves_current_commit(tmp_path, upstream):
    project = tmp_path / "plugin"
    selected = host.prepare_host(project, repository=str(upstream))
    before = git(selected, "rev-parse", "HEAD")
    with pytest.raises(RuntimeError, match="remote ref"):
        host.prepare_host(project, branch="missing", repository=str(upstream))
    assert git(selected, "rev-parse", "HEAD") == before


def test_managed_origin_change_is_rejected(tmp_path, upstream):
    project = tmp_path / "plugin"
    selected = host.prepare_host(project, repository=str(upstream))
    git(selected, "remote", "set-url", "origin", str(tmp_path / "other"))
    with pytest.raises(ValueError, match="origin differs"):
        host.prepare_host(project, repository=str(upstream))


def test_existing_non_git_directory_is_not_replaced(tmp_path):
    managed = tmp_path / ".dev/sparkrun"
    managed.mkdir(parents=True)
    (managed / "work").write_text("preserve")
    with pytest.raises(ValueError, match="must be a clone"):
        host.prepare_host(tmp_path)
    assert (managed / "work").read_text() == "preserve"


def test_managed_symlink_to_empty_directory_is_not_replaced(tmp_path):
    target = tmp_path / "other-checkout"
    target.mkdir()
    managed = tmp_path / ".dev/sparkrun"
    managed.parent.mkdir()
    managed.symlink_to(target, target_is_directory=True)

    with pytest.raises(ValueError, match="must be a clone"):
        host.prepare_host(tmp_path)

    assert managed.is_symlink()
    assert not list(target.iterdir())


@pytest.mark.parametrize("existing_empty_dir", [False, True])
def test_source_switches_branches_and_preserves_caller_inputs(tmp_path, upstream, existing_empty_dir):
    """Exercise real Git and shell activation; stub only package installation."""
    project = tmp_path / "plugin with spaces"
    (project / "scripts").mkdir(parents=True)
    if existing_empty_dir:
        (project / ".dev/sparkrun").mkdir(parents=True)
    shutil.copyfile(ROOT / "dev.sh", project / "dev.sh")
    shutil.copyfile(ROOT / "scripts/prepare-host.py", project / "scripts/prepare-host.py")
    venv.EnvBuilder(with_pip=False).create(project / ".venv")
    # Use the real preparation helper; skip install/config/bootstrap calls whose
    # contracts are covered separately and would need the full core dependency set.
    python = project / ".venv/bin/python"
    python.unlink()
    python.write_text(
        f'#!/usr/bin/env bash\nif [[ "${{1:-}}" == */prepare-host.py ]]; then\n    exec {shlex.quote(sys.executable)} "$@"\nfi\n'
    )
    python.chmod(0o755)
    commands = tmp_path / "commands"
    commands.mkdir()
    uv = commands / "uv"
    uv.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$*" >> "$INSTALL_LOG"\n')
    uv.chmod(0o755)
    env = dict(os.environ)
    for name in tuple(env):
        if name.startswith(("SPARKRUN_", "GIT_CONFIG_")) or name in {"VIRTUAL_ENV", "VIRTUAL_ENV_PROMPT"}:
            env.pop(name)
    env.update(
        PATH=str(commands) + os.pathsep + env["PATH"],
        PROJECT=str(project),
        UPSTREAM=str(upstream),
        INSTALL_LOG=str(tmp_path / "install.log"),
        SPARKRUN_CONFIG_DIR=str(tmp_path / "user-config"),
        SPARKRUN_APPLICATION_CONFIG=str(tmp_path / "user-config/custom.yaml"),
        SPARKRUN_NO_INSTALLED_PLUGINS="1",
        # Git keeps the official origin URL but fetches this local fixture.
        GIT_CONFIG_COUNT="1",
        GIT_CONFIG_KEY_0="url." + upstream.as_uri() + ".insteadOf",
        GIT_CONFIG_VALUE_0=host.REPOSITORY,
    )
    script = r"""
set -e
original_flare_path="$PATH"
original_flare_config="$SPARKRUN_CONFIG_DIR"
original_flare_application_config="$SPARKRUN_APPLICATION_CONFIG"
source "$PROJECT/dev.sh" init
[[ ! -v SPARKRUN_CHECKOUT && ! -v SPARKRUN_BRANCH ]]
[[ "$(cat "$PROJECT/.dev/sparkrun/version.txt")" == develop-next ]]
[[ "$VIRTUAL_ENV" == "$PROJECT/.venv" ]]
export SPARKRUN_BRANCH=release/beta
source "$PROJECT/dev.sh"
[[ ! -v SPARKRUN_CHECKOUT ]]
[[ "$(cat "$PROJECT/.dev/sparkrun/version.txt")" == beta ]]
[[ "$(git -C "$PROJECT/.dev/sparkrun" rev-list --count HEAD)" == 1 ]]
printf 'local edits' > "$PROJECT/.dev/sparkrun/version.txt"
export SPARKRUN_CHECKOUT="$UPSTREAM"
source "$PROJECT/dev.sh"
[[ "$SPARKRUN_CHECKOUT" == "$UPSTREAM" && "$SPARKRUN_BRANCH" == release/beta ]]
[[ "$(cat "$PROJECT/.dev/sparkrun/version.txt")" == 'local edits' ]]
deactivate
[[ "$PATH" == "$original_flare_path" ]]
[[ "$SPARKRUN_CONFIG_DIR" == "$original_flare_config" ]]
[[ "$SPARKRUN_APPLICATION_CONFIG" == "$original_flare_application_config" ]]
[[ "$SPARKRUN_NO_INSTALLED_PLUGINS" == 1 ]]
[[ "$SPARKRUN_CHECKOUT" == "$UPSTREAM" && "$SPARKRUN_BRANCH" == release/beta ]]
! declare -F deactivate >/dev/null
"""
    result = subprocess.run(
        ["bash", "--noprofile", "--norc", "-c", script], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, result.stdout + result.stderr
    installs = (tmp_path / "install.log").read_text().splitlines()
    assert sum("pip install" in line for line in installs) == 3
    assert "--editable " + str(upstream) in installs[-2]
