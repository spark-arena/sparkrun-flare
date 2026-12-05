#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Usage: source dev.sh [init]
# SPARKRUN_CHECKOUT uses an existing checkout; otherwise SPARKRUN_BRANCH defaults to develop-next.

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    echo "dev.sh must be sourced: source dev.sh" >&2
    exit 1
fi

if [[ $# -gt 1 || ( $# -eq 1 && "$1" != init ) ]]; then
    echo "Usage: source dev.sh [init]" >&2
    return 2
fi

_flare_dev_setup() {
    local script_dir checkout venv_dir config_dir base_config name definition
    script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)" || return 1
    venv_dir="$script_dir/.venv"
    config_dir="$script_dir/.dev/config"
    base_config="${SPARKRUN_CONFIG_DIR:-$HOME/.config/sparkrun}"
    if ! command -v uv >/dev/null 2>&1; then
        echo "uv is required to create the plugin development environment." >&2
        return 1
    fi
    if [[ ! -x "$venv_dir/bin/python" ]]; then
        uv venv --python 3.12 "$venv_dir" || return 1
    fi
    mkdir -p "$script_dir/.dev" || return 1
    chmod 700 "$script_dir/.dev" || return 1
    checkout="$("$venv_dir/bin/python" "$script_dir/scripts/prepare-host.py" \
        --project "$script_dir" --branch "${SPARKRUN_BRANCH:-develop-next}" \
        --checkout "${SPARKRUN_CHECKOUT:-}")" || return 1
    if [[ ! -f "$checkout/src/sparkrun/runtimes/base.py" || ! -f "$checkout/pyproject.toml" ]]; then
        echo "Select a compatible Sparkrun 0.4 branch with SPARKRUN_BRANCH or provide SPARKRUN_CHECKOUT." >&2
        return 1
    fi
    echo "Installing editable Sparkrun from $checkout and the Flare plugin ..."
    uv pip install --python "$venv_dir/bin/python" --editable "$checkout" \
        --editable "$script_dir[test]" || return 1
    uv pip check --python "$venv_dir/bin/python" || return 1
    "$venv_dir/bin/python" -c 'import sys; from pathlib import Path; import sparkrun; from sparkrun.plugins import RuntimePlugin; assert Path(sparkrun.__file__).resolve() == Path(sys.argv[1]) / "src/sparkrun/__init__.py", "PYTHONPATH shadows the selected Sparkrun checkout"' "$checkout" || return 1
    "$venv_dir/bin/python" "$script_dir/scripts/dev-environment.py" configure \
        --destination "$config_dir" --base "$base_config" || return 1
    SPARKRUN_CONFIG_DIR="$config_dir" SPARKRUN_APPLICATION_CONFIG="$config_dir/config.yaml" \
        SPARKRUN_NO_INSTALLED_PLUGINS=0 SPARKRUN_NO_TELEMETRY=1 \
        "$venv_dir/bin/python" "$script_dir/scripts/dev-environment.py" verify || return 1

    # Activate only after successful setup; restore any earlier dev wrapper first.
    if declare -F deactivate >/dev/null; then
        deactivate || return 1
    fi
    # shellcheck disable=SC1091
    source "$venv_dir/bin/activate" || return 1
    declare -gA _FLARE_DEV_PREVIOUS=() _FLARE_DEV_PRESENT=()
    for name in SPARKRUN_CONFIG_DIR SPARKRUN_APPLICATION_CONFIG SPARKRUN_NO_INSTALLED_PLUGINS; do
        if [[ -v "$name" ]]; then
            _FLARE_DEV_PRESENT["$name"]=1
            _FLARE_DEV_PREVIOUS["$name"]="${!name}"
        fi
    done
    # Only the trusted venv-generated function is evaluated, never user text.
    definition="$(declare -f deactivate)"
    eval "${definition/deactivate ()/_flare_venv_deactivate ()}"
    deactivate() {
        _flare_venv_deactivate nondestructive
        local variable
        for variable in SPARKRUN_CONFIG_DIR SPARKRUN_APPLICATION_CONFIG SPARKRUN_NO_INSTALLED_PLUGINS; do
            if [[ -v "_FLARE_DEV_PRESENT[$variable]" ]]; then
                export "$variable=${_FLARE_DEV_PREVIOUS[$variable]}"
            else
                unset "$variable"
            fi
        done
        unset _FLARE_DEV_PREVIOUS _FLARE_DEV_PRESENT
        unset -f _flare_venv_deactivate
        if [[ "${1:-}" != nondestructive ]]; then
            unset -f deactivate
        fi
    }
    # CHECKOUT and BRANCH are caller inputs. In particular, exporting the
    # managed path as CHECKOUT would mask a branch change on the next source.
    export SPARKRUN_CONFIG_DIR="$config_dir"
    export SPARKRUN_APPLICATION_CONFIG="$config_dir/config.yaml" SPARKRUN_NO_INSTALLED_PLUGINS=0
    echo "Flare development environment active. Run sparkrun recipe validate examples/prepared.yaml; use deactivate to restore your shell."
}

_flare_dev_cleanup() {
    local status="$1"
    unset -f _flare_dev_setup _flare_dev_cleanup
    return "$status"
}

_flare_dev_setup
_flare_dev_cleanup "$?"
return $?
