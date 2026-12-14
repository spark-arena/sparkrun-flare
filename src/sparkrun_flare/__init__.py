"""External Sparkrun plugin for Ignition preparation and Flare serving."""

from .runtime import FlareRuntime
from .executor import FlareDockerExecutor
from .builder import FlareBuilder

__version__ = "0.1.0"
SPARKRUN_PLUGIN_API_VERSION = 1
SPARKRUN_PLUGIN_SCAN_SUBMODULES = False


def _load_command():
    from .cli import build_command

    return build_command()


def register(v):
    from sparkrun.plugins import register_cli_command, register_recipe_item
    from .preparation import IGNITION_ITEM
    from .recipe import FLARE_ITEM, FLARE_STRATEGY, build_preparation

    register_recipe_item("ignition", IGNITION_ITEM, owner="flare")
    register_recipe_item("flare", FLARE_ITEM, owner="flare", execution_strategy=FLARE_STRATEGY, build_preparation=build_preparation)
    register_cli_command(_load_command, name="flare")


__all__ = ["FlareRuntime", "FlareDockerExecutor", "FlareBuilder"]
