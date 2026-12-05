# Upstream sync — 2026-11-12

The plugin and upstream checkout pin Flare
`8a887202a0ee55d456ddcf7510161e22865505bc`, verified against `origin/main`.
The private Sparkrun checkout uses `develop-next` at `685ad2f3` (0.4.3).

Integration changes:

- Both Dockerfiles build the native executable from the new `flare-cli` crate.
  The serving image also includes upstream's Rust dependency license notices.
- Managed configuration uses `paths.core_cache`. Inspection receives the same
  config as export/join: the new native inspector opens its cache even for local
  files, so an implicit home-directory cache fails in managed containers.
- Rank validation accepts native inspection's new `core` summary and the older
  `package` summary used by previously supplied images.
- The preparation image installs upstream's locked dependencies without the
  removed `ignition.patches` command. Ignition now applies its process-local
  Torch/Triton fixes when preparation starts. No plugin backports are applied.

Validation on the ARM64 controller:

- **215 plugin tests passed**; Ruff lint/format, recipe validation, explicit
  preparation dry-run, and wheel/source-distribution builds passed.
- Serving image: `sparkrun-flare:git-5ec18c36db2d1c552b5fc961-arm64`.
- Preparation image: `sparkrun-flare:git-4ef5df11ec324e700e50d462-arm64`.
- Non-root preparation applied the upstream runtime fixes and generated a
  development signer. Signed TP1/TP2 fixtures passed native cache publication,
  plugin materialization, signature/rank inspection, and immutable publication.
- Both images passed planned TP2 inspection through the actual managed container
  command, with generated config/trust, for staged and cached outputs.
- The native serving CLI parsed generated TP1 and TP2 rank commands, and all
  supported runtime flags remain present. Ignition parsed export/join arguments.

These are CPU-only integration checks with synthetic execution payloads.
Full HF-model preparation, GPU serving, and live coordinated shutdown were
**not rerun**: the previous nodes `10.24.11.13` and `10.24.11.17` still returned
`No route to host`. Earlier live results apply only to their stated revisions.
The new source/image identity requires fresh managed preparation; old receipts
are not relabeled. These checks do not qualify new model families or kernels.

Local build/test/smoke evidence is in `.dev/validation/2026-11-12/` (ignored by Git).

## Previous sync — 2026-11-06

This sync pinned Flare `972e28e44781d8d0c84d70ae434db92c36076a43`, verified
against `origin/main` at the time. The plugin's
private Sparkrun checkout was refreshed to `develop-next` at `1cd48764`
(version 0.4.3). The separate core workspace was not modified.

Integration changes:

- Serving builds include the Eos, Selene, and Selene Manager crates and upstream
  license notices.
- Preparation builds install the locked dependencies and apply Ignition's bundled
  Torch/Triton patches before switching to the host user. Preparation containers
  mount the host passwd file read-only for native UID resolution.
- `ignition export` publishes into its cache and no longer accepts `--output`.
  The plugin stages the exact entry reported by export, preserving its signed
  bytes, companion paths, and hard links. Cross-filesystem destinations use copies.
  Rank inspection, transfer verification, and immutable publication remain required.
- `prefix_cache_disk_transport` is rejected with an explanation because the
  native CLI removed it.

Validation on the ARM64 controller:

- **211 plugin tests passed** against Sparkrun 0.4.3; Ruff lint/format and wheel
  and source-distribution builds passed.
- Both images built from the pin: serving
  `sparkrun-flare:git-7beed1b2a742a3594113611d-arm64`, preparation
  `sparkrun-flare:git-c34d9703b0490093443e1966-arm64`.
- Non-root preparation confirmed that upstream dependency patches were already
  applied and generated a development signing key.
- Small signed TP1/TP2 fixtures passed native cache publication, plugin staging,
  signature/rank inspection, and final publication. Both images inspected the
  fixtures. These are CPU-only package tests with synthetic execution payloads.
- The actual managed container command passed configuration loading and TP2
  inspection with generated public trust. The serving CLI accepts the plugin's
  emitted flags; the preparation CLI accepts its export/join arguments.
- Recipe validation and explicit preparation dry-run passed. `run --dry-run`
  could not place ranks because both previous test nodes were unreachable.

The upstream `ignition convert CACHE_ENTRY --output DIRECTORY` example fails
for an already-directory entry with `package is already in directory form`.
The plugin stages the immutable directory directly; it does not patch upstream
or create an intermediate full-model packed copy.

Full HF-model preparation, GPU serving, and live coordinated shutdown were
**not rerun**: `10.24.11.13` and `10.24.11.17` returned `No route to host`.
Earlier live results below apply only to their stated revisions. The changed
source/image identity requires a fresh managed export for the HF recipe;
previous preparation receipts are not relabeled.

Local test/build/smoke output is in `.dev/validation/2026-11-06/` (ignored by Git).

## Previous sync — 2026-10-24

The plugin and clean upstream checkout now use
`d5fd9824593c2a70f6bdc001b39f16b4c5b3b0b4` from `origin/main`.
Sparkrun remains on `develop-next` (`36d8a44`); core was not modified.
The existing plugin command interface and bundled Dockerfiles work with this revision.
No source patches or host executable overrides are used.

Upstream's locked preparation dependencies now include FlashInfer
`e36134561b80174f29abec41f193f8dc61ce861e`, cuTile **1.6.0**, and its tileiras
compiler **13.2.86**. Managed configuration keeps native CUDA builds on
`/usr/local/cuda` (CUDA **13.2**, nvcc **13.2.51**); cuTile discovers its compiler
from the Python environment independently.

Validation on the two idle DGX Sparks (`10.24.11.13`, `10.24.11.17`):

- **202 plugin tests passed**; Ruff lint and formatting passed.
- Both ARM64 images built from the pinned source:
  serving `sparkrun-flare:git-8f3f6920765489a3fa53abd1-arm64`, preparation
  `sparkrun-flare:git-f572361f666ec3428cf16292-arm64`.
- Preparation-image checks passed for native development signing, actual Ignition
  export/join argument parsing, the cached HF checkpoint, and both signed package ranks.
- A small cuTile kernel compiled and ran on GB10 with **1,024 exact FP32 sums**.
  This exercises compiler discovery and GPU execution, not full model preparation.
- Latest native serving loaded the retained signed TP2 package
  `76290866ca63dc8a64dcf2a37ceffc3e`. Chat returned HTTP 200 and exactly
  `hello from two Sparks` in **1.24 s**.
- Coordinated stop completed in **9.83 s**. Both native ranks exited **0**;
  only rank zero was signalled. Both nodes finished idle.

A fresh full-model export was not repeated: available disk is approximately
**65 GiB on the head and 38 GiB on the peer**, less than another roughly 103 GiB
package plus preparation workspace. The new source/image identity requires a
fresh managed export when running the HF recipe. Existing package receipts are
not relabeled. These checks do not qualify newly added model families or numerical
accuracy of newly prepared kernels.

Raw local output is in `.dev/validation/2026-10-24/` (ignored by Git).

## Previous sync — 2026-10-22

At this earlier sync, the plugin pinned Flare `4d8cb2287c640c2e8b0fd3c3c6519b4c33916e8d`,
checked against `origin/main` again after validation. The source checkout was
fast-forwarded to the same commit. Sparkrun remains on `develop-next` (`36d8a44`).

Upstream includes the [shared-memory fix](https://github.com/NVIDIA/flare-local-inference/commit/37c87e1d2bdef26bd53f6b2a0ebd89d1bdb1d504)
and [RoCE ABI compatibility fix](https://github.com/NVIDIA/flare-local-inference/commit/e350914a3b56a31fd3e965d04ee9a41f0a68b7ae).
Both bundled source patches, their application machinery, and the FlashInfer
downgrade were removed. Preparation uses upstream's locked FlashInfer
`9c9e94ef9aff73ef60949d41d4323652617d7f0f`. Native ABI validation is unchanged.
The old proxy-source equality check was removed because upstream now accepts
compatible ABI 9/10 packages despite differing proxy implementations.

The upstream serving Docker build currently omits a vendored Rust dependency
and embedded chat templates. The plugin supplies its own serving Dockerfile
and build-context exclusions, without modifying runtime source. Both Dockerfiles
contribute to image identity. Exported packages use the plugin's activation
strategy (`flare: {}` for a supplied package) and skip core checkpoint binding;
Flare checks their signed contents when loading.

### Checks

- Plugin regression suite: **202 passed**; Ruff lint and formatting passed.
- Wheel and source distribution contain both Dockerfiles and no runtime patches.
- Both ARM64 images built from the final pin without source patches.
- Preparation-image smoke checks passed: native development signing, real
  Ignition export/join argument parsing, cached HF checkpoint verification, and
  signed-package inspection of both ranks.
- ARM64 serving image: `sparkrun-flare:git-3239e58ad3af440a5d8d7599-arm64`.
- ARM64 preparation image: `sparkrun-flare:git-e664f9d04b330f7e596dc7ed-arm64`.
- Two DGX Sparks (`10.24.11.13`, `10.24.11.17`, SM121, driver 610.43.02):
  latest serving image loaded the retained signed TP2 package
  `76290866ca63dc8a64dcf2a37ceffc3e` and reached HTTP readiness.
- Chat returned HTTP 200 and exactly `hello from two Sparks` in **1.21 s**.
- `sparkrun stop` completed in **9.83 s**. Both native serving processes exited
  **0**; only rank zero received the shutdown signal. Both hosts were left idle.

### Limits

This validates current native serving with the previous ABI-9 export. A fresh
GPU preparation/export of the full example has **not** been repeated at this pin:
the nodes lack room for another approximately 103 GiB package plus preparation
workspace (about 74 GiB free on the head and 38 GiB on the peer at completion).
Only disposable, unlinked export-cache blobs from earlier plugin tests
were removed; the retained signed package and source checkpoint remain intact.

The new source/images correctly produce a new managed package-cache key, so a
normal `sparkrun run examples/self-contained-multi-node.yaml` will require fresh
preparation. Old receipts are not relabeled to skip it. Upstream now defaults to
concurrency 32 and 128 speculative target rows; the example explicitly keeps
concurrency 4. These smoke checks do not qualify model accuracy or new model support.

Raw local test/build/CLI output is under `.dev/validation/2026-10-22/latest/`
(ignored by Git). Earlier reports describe historical source pins.
