"""Bind recipe dependencies to the selected engine for full and derived images."""

import json
from pathlib import Path
import re
import sys
import tomllib


def configure(root):
    core = Path(root)
    project = core / "sparkrun-recipes/pyproject.toml"
    sources = tomllib.loads((core / "pyproject.toml").read_text())["tool"]["uv"]["sources"]
    overrides = {
        "ignition": {"path": str(core)},
        "flare-heliopause": {"path": str(core / "heliopause")},
        "flashinfer-python": sources["flashinfer-python"],
    }
    text = project.read_text()
    section = re.search(r"(?ms)^\[tool\.uv\.sources\]\n(.*?)(?=^\[|\Z)", text)
    if section is None:
        raise RuntimeError("recipe project has no uv source declarations")
    lines = section.group(1).splitlines()
    lines = [line for line in lines if not any(re.match(rf"{re.escape(name)}\s*=", line) for name in overrides)]
    for name, source in overrides.items():
        fields = ", ".join(f"{key} = {json.dumps(value)}" for key, value in source.items())
        lines.append(f"{name} = {{ {fields} }}")
    project.write_text(text[: section.start(1)] + "\n".join(lines) + "\n\n" + text[section.end(1) :])


if __name__ == "__main__":
    configure(sys.argv[1])
