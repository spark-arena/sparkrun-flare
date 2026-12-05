# syntax=docker/dockerfile:1
FROM ghcr.io/astral-sh/uv:0.9.5@sha256:f459f6f73a8c4ef5d69f4e6fbbdb8af751d6fa40ec34b39a1ab469acd6e289b7 AS uv
FROM rust:1.94.1-slim-bookworm@sha256:cf9dd0ec73e75f827fe59123fff9dc65af1a1c8363c3c31ee8d7f8ad0b6a5fb2 AS rust
FROM nvidia/cuda:13.2.0-devel-ubuntu24.04@sha256:f9492f2eea77fbc3d0c14fa8738f35946b42da72917bf5959d284ca39b4f209a
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    build-essential cmake ninja-build nasm pkg-config protobuf-compiler libssl-dev \
    python3.12-dev python3.12-venv liburing-dev libibverbs-dev ibverbs-providers \
    git ca-certificates curl && rm -rf /var/lib/apt/lists/*
COPY --from=uv /uv /usr/local/bin/uv
COPY --from=rust /usr/local/cargo /usr/local/cargo
COPY --from=rust /usr/local/rustup /usr/local/rustup
ENV PATH="/opt/flare/.venv/bin:/usr/local/cargo/bin:${PATH}" RUSTUP_HOME=/usr/local/rustup CARGO_HOME=/usr/local/cargo \
    UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy CUDA_HOME=/usr/local/cuda UV_PROJECT_ENVIRONMENT=/opt/flare/.venv
WORKDIR /opt/flare
COPY . .
# The recipe lock supplies the dependency baseline. Use the selected core and
# Heliopause sources, and the FlashInfer revision declared by that core.
RUN python3 - <<'PYTHON'
from pathlib import Path
import json
import re
import tomllib

core = Path("/opt/flare")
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
project.write_text(text[:section.start(1)] + "\n".join(lines) + "\n\n" + text[section.end(1):])
PYTHON
RUN uv sync --project sparkrun-recipes --python /usr/bin/python3.12 --no-dev && \
    uv pip check --python /opt/flare/.venv/bin/python && \
    cargo build --locked --release --manifest-path flare-cli/Cargo.toml --bin flare && \
    install -m 0755 flare-cli/target/release/flare /usr/local/bin/flare && \
    rm -rf flare-cli/target /root/.cache/uv
ENV PYTHONUNBUFFERED=1
ENTRYPOINT []
CMD ["ignition", "--help"]
