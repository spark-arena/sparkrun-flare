# Pinned upstream compatibility backports — 2026-10-21

This is a historical report. The current plugin uses upstream fixes and no longer
bundles these backports; see [latest upstream validation](upstream-validation.md).

At the time of this run, the plugin pinned Flare `5f37bd14062334f7687d168d58ea00567b9aa7fe`, verified as
upstream `main` before contribution. The native graph loader in this revision
still reproduces the failure found during [initial TP2 validation](live-validation.md).

## Included fix

The [proposed patch](https://github.com/NVIDIA/flare-local-inference/issues/2#issuecomment-6324078080)
queries each CUDA function's current dynamic shared-memory limit and increases
it when a captured node requires more, before calling `cuGraphAddKernelNode_v2`.
The limit is cached by CUDA function handle and never lowered. CUDA still
validates the requested limit; errors propagate normally. The patch does not
alter signatures, package formats, graph parameters, or model computation.

The plugin applies it only to the exact default commit, verifies all four source
file hashes, and runs `git apply --check` before building. Patch content and its
SHA-256 are part of both serving and preparation image identities. A source or
patch mismatch aborts the build. Explicit serving images are unchanged; other
Git revisions received no automatic patch. These backports have since been removed.

Patch SHA-256: `bf0f219825b490199ca5e98b40799aff9b81de2c730b8d4a3abff1fd4dd8c5b8`.
Upstream contribution: [short diagnosis, patch, and GPU regression](https://github.com/NVIDIA/flare-local-inference/issues/2#issuecomment-6324078080).
That report uses SM120 hardware; the specific failing node there has not been
confirmed as the same cause.

## Focused validation

On DGX Spark GB10 / SM121, driver 610.43.02 and CUDA 13.2:

- Latest unmodified native runtime: the original signed TP2 model package still
  fails with `cuGraphAddKernelNode_v2: CUDA_ERROR_INVALID_VALUE`.
- Tiny CUDA fixture: export graphs requiring 64 KiB and 32 KiB of dynamic shared
  memory after lowering the function opt-in to 48 KiB. The latest unmodified
  loader fails at graph construction; the backported loader passes repeated
  replay/output checks, including the existing cooperative-grid cases.
- Final native library suite: **537 passed, 15 ignored**. The relevant ignored
  GPU regression was run explicitly and passed.
- Full TP2 model: the backported latest runtime loads the original, unchanged
  signed package, returns a chat completion, and both ranks exit 0 after a
  head-only SIGTERM. No package re-export or re-signing was needed for this check.
- Plugin suite: **204 passed**; lint and formatting checks passed. Real Git tests
  cover patch application, cached reuse, and refusal of changed source, patch
  content, declared identity, or patch context before Docker runs.
- Built wheel and source distribution both contain the exact patch bytes.

The GPU regression uses the existing upstream fixture and needs no checkpoint:

```sh
PYTHONPATH=. python helios/tests/cooperative_package_fixture.py /tmp/shared-limit-fixture
FLARE_COOPERATIVE_TEST_PACKAGE=/tmp/shared-limit-fixture \
  cargo test --locked --release --manifest-path helios/Cargo.toml \
  --features runtime-package --lib \
  cooperative_grids_and_dynamic_shared_memory_replay_at_device_capacity -- --ignored
```

These checks cover SM121. The reporter's SM120 system has not been tested here.
The old model-package compatibility check used cached preparation dependencies;
the normal recipe run builds preparation dependencies from the new source pin.

## Preparation RoCE dependency alignment

A fresh export using the latest Flare commit and its original locked FlashInfer
revision completed all 61 captures, export, verification, and publication. The
backported native loader passed graph construction, then correctly rejected the
package at transport startup: `package RoCE kernels use proxy ABI 10, this runtime
provides 9`. This is reported separately in
[upstream issue #7](https://github.com/NVIDIA/flare-local-inference/issues/7).

The preparation-only [dependency workaround](https://github.com/NVIDIA/flare-local-inference/issues/7)
restores FlashInfer `622cec10eb75da189f4dadddabc2d142a33cd211` in both
`pyproject.toml` and `uv.lock`. Its proxy C source exactly matches Flare's vendored
ABI-9 implementation. Flare itself remains pinned to `5f37bd1`; native ABI
validation is unchanged. This defers the newer dependency's ABI-10 ring changes
until preparation and serving are aligned upstream.

Preparation image builds now reject differing FlashInfer/native proxy sources
before export. The check rejected the incompatible image and passed the prior
compatible image without needing a GPU. Package cache identity now includes the
preparation image, so changing its dependencies cannot reuse the incompatible
export. A functional test verifies a new export with the same serving image and
a changed preparation image.

Dependency patch SHA-256:
`1a374490286a0d75f1c002c9246c8c9e33c6adcb01ea5798377013588e3529ce`.
The same exact-commit, source-hash, and patch-digest checks apply. It is selected
only for preparation builds. Logs, receipts, and public trust from the failed
ABI-10 run are retained locally; its generated payloads were reclaimed for the
aligned preparation run. The initial ABI-9 package remains archived on the spare
host.

## Unchanged managed recipe: passed

The unchanged `examples/self-contained-multi-node.yaml` completed through the
normal CLI with both compatibility backports included in source builds:

```sh
sparkrun -v run examples/self-contained-multi-node.yaml \
  --cluster sparks25 --hosts 10.24.11.13,10.24.11.17 \
  --transfer-mode delegated --no-follow
```

- Serving image: `sparkrun-flare:git-0fa368d37a0cd654909a46f8-arm64`.
- Preparation image: `sparkrun-flare:git-f2177019b1a3a2f7353b5379-arm64`.
- Package key: `76290866ca63dc8a64dcf2a37ceffc3e`.
- Cached checkpoint and kernel tuning, forward compilation, all 61 graph captures,
  signed export, full payload verification, and distribution passed. Total CLI
  elapsed time was 2,417.9 seconds, including the corrected preparation image
  build. The published package is about 103 GiB on each host.
- Both ranks passed native graph reconstruction and connected their RoCE transport.
  Sparkrun verified inference readiness: HTTP-ready at 29.768 seconds and first
  token at 30.079 seconds from container start.
- `/health` and `/v1/models` returned HTTP 200. A separate chat request returned
  `hello from two Sparks` in 0.94 seconds.
- `sparkrun stop` returned 0 in 10.08 seconds. Docker events confirm one SIGTERM
  probe on rank zero, no signal on rank one, and exit code **0** for both native
  serving processes before container removal.
- Container mount inspection confirmed no executable replacement. Preparation
  credential files were scrubbed, and both test hosts finished with no running
  containers or GPU compute processes.

Images, checkpoint/kernel caches, and the verified package are retained for CLI
reuse. Free disk after validation was about 17 GiB on the head and 38 GiB on the
peer. The original pre-backport package archive remains on the spare host under
`~/.cache/sparkrun-flare-validation/2026-10-21/pre-backport-tp2`.

Raw local evidence is in `.dev/validation/2026-10-21/backport/` (ignored by Git).
This is a two-node SM121 smoke test, not model-accuracy, throughput, TP4, or SM120
qualification. Sparkrun core was unchanged. Upstream main was rechecked after
validation and remained `5f37bd14062334f7687d168d58ea00567b9aa7fe`.
