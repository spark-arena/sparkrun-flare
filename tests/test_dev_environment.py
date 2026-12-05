import importlib.util
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("dev_environment", ROOT / "scripts/dev-environment.py")
dev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dev)


def test_private_config_preserves_originals_and_dev_edits(tmp_path):
    base, destination = tmp_path / "user", tmp_path / "dev"
    base.mkdir()
    original = b"ssh_user: fixture\nplugins:\n  enabled:\n    flare: false\n    another: true\n"
    (base / "config.yaml").write_bytes(original)
    (base / "clusters").mkdir()
    (base / "clusters/.default").write_text("lab")
    (base / "registries.yaml").write_text("registries: []\n")
    (base / "arena_token").write_text("not copied")
    config = dev.configure(destination, base)
    data = yaml.safe_load(config.read_text())
    assert data["plugins"]["enabled"] == {"flare": True, "another": True}
    assert data["ssh_user"] == "fixture"
    assert (destination / "clusters/.default").read_text() == "lab"
    assert not (destination / "arena_token").exists()
    assert destination.stat().st_mode & 0o777 == 0o700
    assert config.stat().st_mode & 0o777 == 0o600
    data["ssh_user"] = "dev-user"
    config.write_text(yaml.safe_dump(data))
    (destination / "clusters/.default").write_text("dev-lab")
    dev.configure(destination, base)
    assert yaml.safe_load(config.read_text())["ssh_user"] == "dev-user"
    assert (destination / "clusters/.default").read_text() == "dev-lab"
    assert (base / "clusters/.default").read_text() == "lab"
    assert (base / "config.yaml").read_bytes() == original
    dev.configure(destination, destination)  # re-source in the active shell
    assert yaml.safe_load(config.read_text())["ssh_user"] == "dev-user"


def test_config_symlink_cannot_overwrite_user_file(tmp_path):
    original = tmp_path / "user.yaml"
    original.write_text("ssh_user: original\n")
    destination = tmp_path / "dev"
    destination.mkdir()
    (destination / "config.yaml").symlink_to(original)
    with pytest.raises(ValueError, match="symlink"):
        dev.configure(destination, tmp_path)
    assert original.read_text() == "ssh_user: original\n"


@pytest.mark.parametrize("config", ["[]", "plugins: []", "plugins: {enabled: []}"])
def test_bad_config_is_not_overwritten(tmp_path, config):
    base = tmp_path / "user"
    base.mkdir()
    original = base / "config.yaml"
    original.write_text(config)
    with pytest.raises(ValueError, match="mapping"):
        dev.configure(tmp_path / "dev", base)
    assert original.read_text() == config
