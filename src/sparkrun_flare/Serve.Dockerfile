# syntax=docker/dockerfile:1

FROM rust:1.94.1-slim-trixie@sha256:cf09adf8c3ebaba10779e5c23ff7fe4df4cccdab8a91f199b0c142c53fef3e1a AS build

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential cmake nasm pkg-config protobuf-compiler \
    && if [ "$(dpkg --print-architecture)" = arm64 ]; then \
        apt-get install -y --no-install-recommends libibverbs-dev; \
    fi \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY flare/ flare/
COPY flare-cli/ flare-cli/
COPY helios/ helios/
COPY eos/ eos/
COPY selene/ selene/
COPY selene-manager/ selene-manager/

ARG TARGETARCH
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,id=flare-target-${TARGETARCH},target=/src/flare-cli/target \
    cargo build --locked --release --manifest-path flare-cli/Cargo.toml --bin flare --bin sparkrun-flare-core \
    && install -Dm755 flare-cli/target/release/flare /out/flare \
    && install -Dm755 flare-cli/target/release/sparkrun-flare-core /out/sparkrun-flare-core \
    && strip /out/flare /out/sparkrun-flare-core

# Rank-local startup is provided by upstream; older serving revisions are unsupported.
RUN /out/flare run --help | grep -F -- '--prestaged'

FROM debian:trixie-slim@sha256:62bd423aeee912639ca8ee681c2b762cb3e25137e0a92b20be455898a9f034ad

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgcc-s1 \
    && if [ "$(dpkg --print-architecture)" = arm64 ]; then \
        apt-get install -y --no-install-recommends libibverbs1 ibverbs-providers; \
    fi \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 flare \
    && useradd --uid 10001 --gid flare --create-home --no-log-init \
        --shell /usr/sbin/nologin flare

COPY --from=build /out/ /usr/local/bin/
COPY LICENSE NOTICE THIRD_PARTY_NOTICES.md /usr/share/doc/flare/
COPY helios/licenses/ /usr/share/doc/flare/licenses/
COPY third_party/rust/ /usr/share/doc/flare/third_party/rust/

USER flare
WORKDIR /home/flare
EXPOSE 8000
STOPSIGNAL SIGTERM
ENTRYPOINT ["/usr/local/bin/flare"]
CMD ["--help"]
