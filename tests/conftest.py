"""Keep UI tests and CLI child processes away from user configuration."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

_state = TemporaryDirectory(prefix="sparkrun-flare-tests-")
_environment = pytest.MonkeyPatch()
for name, value in {
    "SPARKRUN_CONFIG_DIR": str(Path(_state.name) / "config"),
    "SPARKRUN_APPLICATION_CONFIG": str(Path(_state.name) / "config/config.yaml"),
    "SPARKRUN_CACHE_DIR": str(Path(_state.name) / "cache"),
    "SPARKRUN_NO_TELEMETRY": "1",
    "SPARKRUN_NO_EXTERNAL_PLUGINS": "1",
    "SPARKRUN_NO_INSTALLED_PLUGINS": "1",
}.items():
    _environment.setenv(name, value)


def pytest_unconfigure(config):
    _environment.undo()
    _state.cleanup()
