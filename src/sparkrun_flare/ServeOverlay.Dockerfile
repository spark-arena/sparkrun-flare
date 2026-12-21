# syntax=docker/dockerfile:1
ARG BASE_IMAGE=scratch

FROM rust:1.94.1-slim-trixie@sha256:cf09adf8c3ebaba10779e5c23ff7fe4df4cccdab8a91f199b0c142c53fef3e1a AS build

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential cmake nasm pkg-config protobuf-compiler python3-minimal \
    && if [ "$(dpkg --print-architecture)" = arm64 ]; then \
        apt-get install -y --no-install-recommends libibverbs-dev; \
    fi \
    && rm -rf /var/lib/apt/lists/*
RUN rustup component add rust-docs

WORKDIR /src
COPY flare/ flare/
COPY flare-cli/ flare-cli/
COPY flare-code/ flare-code/
COPY helios/ helios/
COPY eos/ eos/
COPY selene/ selene/
COPY selene-manager/ selene-manager/
COPY LICENSE NOTICE THIRD_PARTY_NOTICES.md /src/
COPY third_party/rust/ /src/third_party/rust/

ARG TARGETARCH
FROM build AS helper
RUN apt-get update && apt-get install -y --no-install-recommends python3 \
    && rm -rf /var/lib/apt/lists/*
COPY sparkrun-container/ /src/sparkrun-container/
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,id=flare-target-${TARGETARCH},target=/src/flare-cli/target \
    cargo build --locked --release --manifest-path flare-cli/Cargo.toml --bin sparkrun-flare-core \
    && install -Dm755 flare-cli/target/release/sparkrun-flare-core /out/sparkrun-flare-core \
    && strip /out/sparkrun-flare-core
RUN python3 sparkrun-container/collect.py serve --source /src --output /notices

FROM ${BASE_IMAGE}
USER root
COPY --from=helper /out/sparkrun-flare-core /usr/local/bin/
COPY --from=helper /notices/ /usr/share/doc/
RUN dpkg-query -W -f='${binary:Package}\t${Version}\n' > /usr/share/doc/sparkrun-flare/system-packages.tsv
USER flare
