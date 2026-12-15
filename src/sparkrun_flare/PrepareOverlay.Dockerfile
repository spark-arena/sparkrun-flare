# syntax=docker/dockerfile:1
ARG BASE_IMAGE=scratch
FROM ghcr.io/astral-sh/uv:0.9.5@sha256:f459f6f73a8c4ef5d69f4e6fbbdb8af751d6fa40ec34b39a1ab469acd6e289b7 AS uv
FROM ${BASE_IMAGE}
WORKDIR /opt/flare
# Keep the engine, compiled native binaries and Python environment. Replace the
# complete recipe tree so deleted modules cannot survive from the base image.
RUN rm -rf sparkrun-recipes
COPY sparkrun-recipes/ sparkrun-recipes/
COPY sparkrun-container/ sparkrun-container/
RUN /usr/bin/python3.12 sparkrun-container/prepare-project.py /opt/flare
# Validate native imports: cuSPARSELt 0.8.1 ARM64 has an incorrect internal
# wheel platform tag that makes pip/uv check fail despite compatible binaries.
RUN --mount=from=uv,source=/uv,target=/usr/local/bin/uv \
    --mount=type=cache,target=/root/.cache/uv \
    uv sync --project sparkrun-recipes --python /usr/bin/python3.12 --no-dev && \
    python -c "import torch, flare_heliopause, hyperflare_recipes, cryptography" && \
    python sparkrun-container/collect.py prepare --source /opt/flare --output /usr/share/doc --reuse-toolchain-notices
ENTRYPOINT []
CMD ["ignition", "--help"]
