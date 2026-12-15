# syntax=docker/dockerfile:1
FROM ghcr.io/astral-sh/uv:0.9.5@sha256:f459f6f73a8c4ef5d69f4e6fbbdb8af751d6fa40ec34b39a1ab469acd6e289b7 AS uv
FROM rust:1.94.1-slim-bookworm@sha256:cf9dd0ec73e75f827fe59123fff9dc65af1a1c8363c3c31ee8d7f8ad0b6a5fb2 AS rust
FROM nvidia/cuda:13.2.0-devel-ubuntu24.04@sha256:f9492f2eea77fbc3d0c14fa8738f35946b42da72917bf5959d284ca39b4f209a
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    build-essential cmake ninja-build nasm pkg-config protobuf-compiler libssl-dev \
    python3.12-dev python3.12-venv liburing-dev libibverbs-dev ibverbs-providers \
    git ca-certificates curl && rm -rf /var/lib/apt/lists/*
COPY --from=rust /usr/local/cargo /usr/local/cargo
COPY --from=rust /usr/local/rustup /usr/local/rustup
ENV PATH="/opt/flare/.venv/bin:/usr/local/cargo/bin:${PATH}" RUSTUP_HOME=/usr/local/rustup CARGO_HOME=/usr/local/cargo \
    UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy CUDA_HOME=/usr/local/cuda UV_PROJECT_ENVIRONMENT=/opt/flare/.venv
WORKDIR /opt/flare
COPY . .
RUN rustup component add rust-docs
# The recipe lock supplies the dependency baseline. Use the selected core and
# Heliopause sources, and the FlashInfer revision declared by that core.
RUN /usr/bin/python3.12 sparkrun-container/prepare-project.py /opt/flare
# Validate native imports: cuSPARSELt 0.8.1 ARM64 has an incorrect internal
# wheel platform tag that makes pip/uv check fail despite compatible binaries.
RUN --mount=from=uv,source=/uv,target=/usr/local/bin/uv \
    --mount=type=cache,target=/root/.cache/uv \
    uv sync --project sparkrun-recipes --python /usr/bin/python3.12 --no-dev && \
    python -c "import torch, flare_heliopause, hyperflare_recipes, cryptography" && \
    cargo build --locked --release --manifest-path flare-cli/Cargo.toml --bin flare --bin sparkrun-flare-core && \
    install -m 0755 flare-cli/target/release/flare /usr/local/bin/flare && \
    install -m 0755 flare-cli/target/release/sparkrun-flare-core /usr/local/bin/sparkrun-flare-core && \
    rm -rf flare-cli/target
RUN python sparkrun-container/collect.py prepare --source /opt/flare --output /usr/share/doc && \
    RUSTUP_PERMIT_COPY_RENAME=1 rustup component remove rust-docs
ENV PYTHONUNBUFFERED=1
ENTRYPOINT []
CMD ["ignition", "--help"]
