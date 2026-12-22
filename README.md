# Sparkrun Flare

An external Sparkrun plugin for
[NVIDIA Hyperflare](https://github.com/NVIDIA/hyperflare-inference): prebuilt serving images with source-build fallback,
Ignition preparation, single-host or multi-host serving, and coordinated shutdown. All
integration code lives in this repository. The upstream CLI and plugin runtime
remain named `flare`.

Each host runs one rank on one visible NVIDIA GPU. Single-host TP1 works with
compatible NVIDIA hardware; multi-host TP requires Linux ARM64 builds and RoCE,
including DGX Spark. The package fixes its topology, GPU architecture and graph
capacities.

## Install the plugin

Install the plugin into an existing compatible Sparkrun environment
(`sparkrun>=0.4.4,<0.5`, Python 3.12 or newer):

```sh
sparkrun plugins add https://github.com/spark-arena/sparkrun-flare --enable
sparkrun plugins list --check
sparkrun flare --help
```

Review and accept Sparkrun's source-trust prompt. Core 0.4.4 or newer is required
for the plugin's structured feedback API integration.

Update an installed copy with:

```sh
sparkrun plugins update flare
```

Git installs use `main` by default. Add `--ref TAG_OR_COMMIT` to select a release
or a full commit ID. The plugin runs on the Sparkrun controller. Serving hosts
need Docker, NVIDIA Container Toolkit, and a compatible NVIDIA driver; the plugin
pulls the latest compatible Flare serving image when a recipe omits `container:`.
If no compatible published image is available, it reports a local source-build fallback. Multi-host serving also
needs working RoCE networking. No developer checkout is needed to use the plugin.

## Run published Flare cores from Hugging Face

Published `*-FLARE` repositories already contain signed runtime cores. Use
`flare.download` to serve them without Ignition preparation:

```yaml
recipe_version: "2"
runtime: flare
model: local-inference-lab/Inkling-2-Mini-FLARE
model_revision: 5be79544bb1a066220154bdeb8534fd5ffea9a40
max_nodes: 1
flare:
  download:
    publisher_namespace: local-inference-lab
    publisher_fingerprint: 937c0143f6856d3ee8ad164f62e3d804bd825d7a8750d0accb9a5849f703a8c1
defaults:
  tensor_parallel: 1
  max_num_seqs: 16
  memory_limit: "-8G"
  mtp_draft_tokens: 7
```

Save the example as `inkling-2-mini-flare.yaml`. The pinned revision is the
single-Spark `gb10` core. A model repository's `main` branch may contain only its
model card; select a commit from the hardware branch containing the actual core.
If `publisher.json` is absent from the pinned hardware commit (HTTP 404), the
plugin reads that public profile from the same repository's `main` branch.
It still requires the recipe's exact publisher namespace and fingerprint and
verifies the pinned core's signatures before requesting approval. The validated
profile is cached with the selected rank for repeat and offline runs. Model
payloads always come from the pinned hardware commit.

When a catalog contains several deployments with the same TP size (for example,
resident and pooled variants), set `flare.download.deployment` to the exact signed
deployment ID. The selection applies to payload planning, verification, publisher
acceptance and every serving rank, and has its own cache directory. An omitted
selection still requires a unique deployment for the requested TP size.

`model_revision` must be a full commit SHA. For a multi-host core, set
`tensor_parallel`, `min_nodes`, and `max_nodes` to its prepared rank count.
For a single-host core, use `max_nodes: 1`; `min_nodes` defaults to one.

The public served-model name defaults to the full HF ID in `model:`, including
for published cores whose metadata contains a shorter alias. Set
`defaults.served_model_name` or pass `-o served_model_name=ALIAS` to choose an
explicit alias.

On the first encounter with a publisher and fingerprint, Sparkrun verifies the
signed metadata, shows the publisher name, namespace, full SHA-256 fingerprint,
and recorded model license, then asks whether to trust them. Answering `yes`
remembers that key for future Flare runs. The prompt defaults to `no`; declining
stops the run before model payload downloads.

```sh
sparkrun run inkling-2-mini-flare.yaml --hosts spark-a
```

Accepted public keys are stored on the controller in
`~/.config/sparkrun/flare/publishers.json` (or under the configured Sparkrun config
root). Approval applies to the exact publisher namespace and fingerprint across
recipes and serving hosts. A different fingerprint or namespace requires a new
confirmation. After each rank is verified, Flare's native trust API records the
acceptance in that host's `<HF cache>/flare/trust.toml`; new hosts receive the
controller's remembered approval without another prompt. Signature checks still
run on every load.

Published-core `flare.download` recipes using the bundled default serving image
or the exact `ghcr.io/spark-arena/sparkrun-flare` repository do not require general
recipe `--trust` for their download/verification workflow. The two frozen legacy
digests below use that same exemption. Publisher consent is still required and
is never granted by `--trust` or `--yes`. Recipe hooks, host-path mounts, privilege
overrides, other serving-image repositories, custom source builds, and core
preparation retain their normal recipe-trust requirements. Pulling or building
the bundled default serving image is part of the published-core workflow; it does
not compile model cores.
For unattended first use, supply both exact publisher overrides explicitly;
previously accepted keys also work without a terminal:

```sh
sparkrun run inkling-2-mini-flare.yaml --hosts spark-a \
  -o dangerously_approve_key=937c0143f6856d3ee8ad164f62e3d804bd825d7a8750d0accb9a5849f703a8c1 \
  -o dangerously_accept_publisher=local-inference-lab
```

Dry runs neither prompt nor save publisher trust.

Each host downloads only the signed companion files its rank consumes. Ranks
download concurrently, with up to **four file transfers per rank** by default.
Set `flare.download.max_workers` to tune this per-host limit (for example, `8`),
or `1` for serial file downloads. Existing recipes use the parallel default
without changes. Cache locks, resumable partial blobs, and per-file hash checks
still apply; integrity errors cancel queued files and active transfers. Files
that finish before a failure remain cached.

The controller first obtains the bounded primary metadata and publisher profile,
authenticates each rank's dependencies with the pinned Helios library, and
shares that metadata. Rank zero also keeps only its own payload closure.
If a peer cannot reach HF, missing files stream from HF through the head and
controller to that peer; the head retains no full peer payload copy. Hash or
signature failures abort acquisition rather than trigger this network fallback.
Shared containers are downloaded where required by the signed file layout.

Files use the configured Sparkrun HF model cache (`--cache-dir`, the cluster's
`cache_dir`, or the host's normal HF location). Downloads populate standard
`hub/models--ORG--REPO/blobs` and commit snapshots. Each rank's snapshot can be
partial. Hard links under `flare/sources/KEY/rank-N` expose the selected files to
Flare without duplicating payload bytes or relying on snapshot symlinks. Flare
configuration, native cache state, and publisher trust live under the same cache
root's `flare` directory. Locally prepared cores retain the separate
`~/.cache/sparkrun/flare` workflow described below.

Downloads resume incomplete blobs, reuse matching cached files, and verify every
selected rank before workload replacement. Per-host messages show rank, file,
bytes, percentage, cache reuse, hashing, native verification, and relay activity.
Long operations also report a heartbeat rather than leaving the terminal silent.
Native verification runs concurrently across TP hosts. Every rank must verify
and agree on the signed core and envelope before any rank records native trust
acceptance; a failure cancels outstanding verification and prevents activation.

For unchanged cached cores, the full native payload scan is reused from a
host-local verification receipt under `<HF cache>/flare/private/verification`.
Each check still authenticates the signed metadata. Reuse requires the same
model revision, TP rank, publisher profile, signed core and envelope, selected
file closure, and file device/inode, size, modification time, and change time.
The full-scan receipt is independent of the container image, so updating Flare
reuses verification of the same unchanged core. Metadata authentication uses
the selected image on every run. New, replaced, or modified files require a full scan. Progress
reports when native verification is reused. Receipts are written only after a
successful scan with stable file metadata and do not grant publisher trust.

This avoids rereading all weights on repeat launches; it assumes cached files
remain unchanged and does not detect storage corruption that leaves file
metadata unchanged. Flare still checks signatures and supporting resources at
startup. Use `-o verify_weights=true` to hash all weights at each startup.

Progress is published through Sparkrun's public `get_feedback` API. With core's
shared CLI progress display, interactive terminals show one aggregate download
bar per rank with throughput and ETA; redirected output receives occasional text
updates. The host determines file sizes before downloading and includes cached
and resumable bytes in the total. Throughput counts newly transferred bytes;
file hashing and native verification remain separate stages. Per-file diagnostics
are available at `-vvv`. Structured phase and byte counters still reach library
and daemon subscribers without activating terminal rendering. Image preparation reports build-lock waits, source checkout,
compilation, cache reuse, verification, and the build host's full log path. Silent
work emits a heartbeat every ten seconds. Use `-vvv` for debug details, including
the resolved build identity. Reporters are bound before worker threads start so
per-host events stay attached to the calling operation. Offline operation requires all of
the selected files and metadata already cached. `flare.download.timeout` bounds
the overall acquisition (default: 14,400 seconds). API tokens travel through
private temporary host files and are removed afterward; serving needs no HF token.

Published and source-built serving images use upstream Flare's `--prestaged`
mode for independently verified rank-local cores. No serving-source patch is
applied. Source pins must include [upstream PR #738](https://github.com/NVIDIA/hyperflare-inference/pull/738),
merged at `48ac3074a7e284e8b2a8c9d075945d5ec51b0300`, or otherwise provide
`--prestaged`. Builds check that the serving CLI exposes this flag.

The images also include a separate CPU signed-metadata planner used to select
and verify each rank's download files. A supplied `container:` must provide
both upstream `--prestaged` support and the `sparkrun-flare-core` helper.
Native signature checks and agreement on the signed envelope remain upstream
responsibilities. Existing images containing the retired patch have a different
build identity and are not selected as compatible prebuilt images.

### Memory planning for prepared cores

Prepared HF repositories may omit Transformers architecture configuration. In
that case, point Sparkrun's estimator at the original checkpoint in the recipe:

```yaml
metadata:
  base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
  base_model_revision: 08c8657f02291e11b6f6b63e0e16014f8e748518
  max_model_len: 1048576
  quantization: mxfp4
```

This requires Sparkrun core with `metadata.base_model` support. It reads small
HF configuration files, including nested text architecture and compressed MLA
cache fields. Metadata values you supply take precedence. `max_model_len` here
is an estimation input, not a Flare flag or a change to the prepared core's
capacity. Downloads, signatures, serving, and the default API model name continue
to use the top-level prepared model ID and its revision.

The base reference does not copy the original checkpoint's weight size or cache
precision into the prepared-core estimate. Set `metadata.model_vram` or
`model_params` plus `model_dtype` only when the prepared core's GPU residency is
known. For the pinned DeepSeek gb10 core, the registry recipe uses the maximum
recorded fixed DEVICE allocation across its four authenticated rank bodies,
multiplied by TP, as `model_vram`. This includes fixed model buffers and excludes
mapped-host allocations and runtime-sized caches. Otherwise weights remain
unknown. Compressed MLA KV estimates remain lower bounds where auxiliary caches
are not sized, so that fit is still unverified.


## One recipe, one run

Use an HF model ID in `model:` and, preferably, pin `model_revision`. A `flare:`
mapping selects managed preparation. No `mode:`, host paths, executable paths,
network addresses, trust files, or executor settings are needed:

```yaml
recipe_version: "2"
runtime: flare
min_nodes: 2
model: local-inference-lab/Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD
model_revision: dc5b8ab2fa14bc4fecd6886273b7ebc6095662e2
flare:
  prepare:
    max_concurrency: 4
    compile_workers: 2
defaults:
  tensor_parallel: 2
  port: 8000
```

Run against the default cluster, a named cluster, or explicit hosts:

```sh
sparkrun run examples/self-contained-multi-node.yaml
sparkrun run examples/self-contained-multi-node.yaml --cluster two-sparks
sparkrun run examples/self-contained-multi-node.yaml --hosts spark-a,spark-b
sparkrun run examples/self-contained-multi-node.yaml --hosts spark-a,spark-b --dry-run
```

See [the single-host example](examples/self-contained.yaml) and
[the multi-host example](examples/self-contained-multi-node.yaml). `flare: {}`
is sufficient when upstream preparation defaults suit the model. Model support
comes from the pinned upstream Ignition implementation; an HF ID is not a promise
that every model architecture is supported. The original model ID remains in
Sparkrun's workload identity, labels, metadata, and default served-model name.

The plugin performs these steps:

1. Discover CPU architecture, GPU 0 identity/capability, and RDMA availability on
   the selected hosts. Detect the preparation head address through Sparkrun's
   interface discovery, preferring the fabric address and then management IP.
2. Build or reuse the serving image and a separate preparation image from the
   pinned core and recipe sources. The preparation image installs Python 3.12,
   Ignition, the selected recipe catalog, Python dependencies (including cuTile
   and its compiler), CUDA development tools,
   Rust, Flare, and compiler/system libraries. Sparkrun distributes the images to the selected hosts.
3. Provision private host state, local signing credentials, a shared preparation
   token, and configuration. Download and verify the pinned HF checkpoint on the
   head before export/join; peers read checkpoint ranges from the head. Export
   and join run in temporary GPU containers.
   Ignition publishes an immutable entry in its core cache; the plugin stages
   that exact entry as a standalone directory, verifies it, and copies and
   atomically publishes the complete package on every host. Eligible managed
   hosts copy packages directly over existing verified peer SSH/rsync connections;
   other connections retain the controller relay. Copies and per-host integrity
   verification run concurrently, and every host validates before publication.
4. Use Sparkrun's runtime launch and shutdown machinery, with automatic host
   networking, multi-host RDMA devices, and read-only package/trust mounts.

Hosts need Linux, Python 3.12+, GNU tar, Docker, the NVIDIA driver and NVIDIA
Container Toolkit. They do **not** need host installations of Ignition, Flare,
uv, Rust, or the CUDA compiler. Preparation containers mount the host passwd
file read-only so native Flare can resolve the SSH user's UID. The image-build machine additionally needs Git,
Docker with BuildKit, and access to the source and image/dependency registries.
Image builds use host networking, including on hosts without a Docker bridge.
`HF_TOKEN` follows Sparkrun's normal credential resolution; it is sent through
the host session into a private temporary environment file and removed after
preparation. It is never put into a recipe, image layer, or serving container.

Source checkpoint downloads use the preparation head's normal HF cache,
respecting `--cache-dir`, the cluster's `cache_dir`, and the resolved host HF
location. Cached weights are used directly; preparation does not seed a second
persistent copy or hardlink tree. A complete checkpoint already in the older
`~/.cache/sparkrun/flare/hub` cache remains reusable in place. Older private-cache
data is not automatically moved or deleted.

`checkpoint_config` overrides create a temporary configuration view with symlinks
to the source weights. The view is removed after capture or benchmark execution,
including handled failures and interruptions. A view left by an abrupt process
termination retains only small metadata and symlinks, not the source weight bytes.
Generated core packages have their own lifetime and remain available for serving.
Keep the source HF checkpoint intact while preparation is using it.

Capture options belong in `flare.prepare`; serving defaults do not add graphs to
an already captured core. In addition to concurrency, prefill chunk size, image
concurrency and compilation settings, preparation supports `mtp_draft_tokens`,
`speculative_method`, `speculative_token_capacity`, `speculative_graph_budget`, `row_shard_prefill`,
`row_shard_attention`, `packed_prefill`, `vocabulary_parallel_sampling`,
`draft_head_quantization`, `markov_head_quantization`, `mla_compute_mode`, and
`expert_scale_compression`. The selected upstream recipe validates which
combinations it supports. These settings participate in local capture identity.

## Core selection and lifecycle commands

`sparkrun run recipe.yaml` and `sparkrun flare run recipe.yaml` use the same
execution API. A recipe can declare both `flare.download` and `flare.prepare`.
Automatic selection tries its published core first, then a compatible recorded
local capture, then managed preparation. A missing repository, missing required
files, unsupported TP selection, GPU architecture mismatch, or insufficient
signed context/concurrency can select preparation. Invalid signatures, checksum
failures, publisher consent rejection, and HTTP authorization failures stop the
operation. Network failures can reuse a verified local capture, but never start
a new capture merely because HF is unreachable. Neither run nor prepare uploads
anything.

The existing shorthand stays valid, including when combined with preparation:

```yaml
model: owner/model
model_revision: FULL_LOWERCASE_40_CHARACTER_HF_COMMIT
flare:
  download:
    publisher_namespace: owner
    publisher_fingerprint: LOWERCASE_64_CHARACTER_KEY_FINGERPRINT
  prepare:
    max_concurrency: 1
```

Shorthand uses the top-level repository/revision for **both** download and
preparation. Existing shorthand serialization, recipe fingerprints, download
cache identities and publisher consent stay unchanged. `metadata.base_model`
remains an estimation hint; it never silently becomes a preparation source.

For a distinct checkpoint and published core, keep the checkpoint in top-level
`model`/`model_revision` and add **both** `flare.download.repository` and
`flare.download.revision`. The nested revision accepts a full lowercase HF SHA
or `main`; main resolves to an immutable commit before acquisition, with the
resolution cached for offline reuse. Omitting one member of the pair is an
error. Legacy top-level download revisions still require a full SHA. The default
served-model name and Sparkrun workload identity continue to use the top-level
model. There is no second `flare.core` schema.

```sh
# Ensure a core is ready; no serving workload is launched.
sparkrun flare prepare recipe.yaml --cluster lab --trust
# Select source capture, or force a fresh immutable capture.
sparkrun flare prepare recipe.yaml --cluster lab --from-source --trust
sparkrun flare prepare recipe.yaml --cluster lab --rebuild --trust
# Show provenance records and the next selection route, without capture.
sparkrun flare inspect recipe.yaml --cluster lab --json
# Thin run alias; explicit local/published/prepare selection is also available.
sparkrun flare run recipe.yaml --cluster lab --source local --trust
# Export an existing core to a new directory on the first selected host.
sparkrun flare export recipe.yaml --cluster lab --output /srv/cores/review --trust
# Sign and publish an existing local capture (or pass --artifact /srv/cores/review).
sparkrun flare publish recipe.yaml --cluster lab --trust --repo owner/core \
  --signing-key /secure/publisher.pem --namespace owner --publisher-name 'Owner'
```

Publishing prepares its CPU helper image only on the first selected host; it does
not distribute that image to the other serving ranks. The container allows
65,536 open files. Disposable input links and signed output share its publication
workspace so native promotion can reuse payloads without another model-sized copy;
sources on a different filesystem are copied into that workspace first. It reports
each rank verification, source hashing, local signing, staged publication checks,
upload-metadata preparation, blob upload/reuse, and the final
repository commit. Hashing and upload-metadata preparation show byte counters;
these describe local reads, not network transfer. Upload and other opaque SDK
work emit a heartbeat every ten seconds without claiming an upload percentage.
Progress stays on stderr; `--json` keeps the final result on stdout. Default model
cards include YAML frontmatter with the signed checkpoint as `base_model`, its
license, and the `flare` tag; verified GB10 targets also get `gb10`. Supplied model
cards are preserved. HTTP failures report sanitized server details without tokens,
request headers, or signed URLs.

Prepare compatible recipes together to produce one local multi-deployment core:

```sh
sparkrun flare prepare tp4.yaml tp3.yaml --rebuild --trust --dry-run
sparkrun flare prepare tp4.yaml tp3.yaml --rebuild --trust
```

Each recipe retains its own `flare.prepare` settings. For example, the TP4 base
can capture `prefill_chunk_size: 8192` and its TP3 `include:` child can override
that to `6144`. The group validates checkpoint, destination, signer, source pins,
weight-affecting options, and ordered host placement before capture. Multiple
recipes must select distinct TP sizes; `--tp` cannot override them as a group.
Packed prefill must match across members because current upstream assigns it the
`COMBINE` scope. Matching the HF destination alone never combines unrelated
captures.

Captures run sequentially with explicit per-recipe Ignition flags and one common
LCM weight layout. A capability-checked adapter uses the pinned exporter's
internal canonical-layout controls and Flare's native `payload_assemble_lcm`;
it does not modify upstream source. Unsupported preparation images fail before
capture instead of falling back to separate, unshared exports. Source revisions
are resolved once for the group. GPUs on every selected host must be idle.

Completed members remain separately cached for retries. Only after native
assembly, complete transfer, and verification of every TP/rank does the plugin
register the combined core for both normal recipe identities. Thus `flare run
RECIPE --source local` selects that recipe's deployment from the same local core.
Single-recipe preparation and automatic run fallback keep their existing scope.
`--rebuild` deliberately recaptures all requested members; omit it to reuse
verified matching work. No command silently recaptures siblings based solely on
sharing a repository name.

Portable export and publication preserve and verify all registered deployments.
The CPU metadata helper reports the complete signed TP catalog so exporting a
rank-filtered cache cannot silently omit another deployment's required files.
Published-cache exports need all deployment payloads locally; missing bytes fail
rather than trigger a capture or publish an incomplete core.

Preparation records retain the exact serving/preparation images, resolved
preparation source revisions, settings and ordered GPU identities. Subsequent
local reuse checks these records before resolving moving engine/recipe main
branches or building a preparation image. Changed capture requirements create a
new identity. `--rebuild` creates a fresh capture without replacing the previous
core. Corrupt or partial local records stop with an error.

Export verifies all selected ranks and copies only the native-selected file
closure, public profile, provenance and checksums. Its output owns its bytes;
editing it does not change the cached core. Cached published cores can be
exported offline, gathering already-cached peer payloads onto the first host.
Export never downloads missing model bytes, captures, signs or uploads. Allow
space for a full independent copy on the first host.

The publish destination defaults to `flare.download.repository` in the recipe;
`--repo` overrides it. If that field is absent, `--repo` is required. Publishing
does not infer a destination from the top-level checkpoint `model`.

The publisher namespace defaults to `flare.download.publisher_namespace`. Set up
its display name and signing-key path once in your local Sparkrun config directory
(usually `~/.config/sparkrun/flare/signing.json`, or below `SPARKRUN_CONFIG_DIR`):

```json
{
  "version": 1,
  "publishers": {
    "owner": {
      "name": "Owner",
      "signing_key": "/secure/publisher.pem"
    }
  }
}
```

Keep this file and the private key owner-only (`chmod 600`). Relative key paths
are resolved against the directory containing `signing.json`; `~` is expanded.
This signing configuration is separate from the download publisher trust store.
`--namespace`, `--publisher-name`, and `--signing-key` override these defaults.
The actual signing key must match the recipe's expected publisher fingerprint
when publishing with that namespace. Changing namespace for the recipe's declared
destination is rejected; use an explicit different destination for another publisher.

With a default cluster and a recipe declaring its destination and publisher:

```sh
sparkrun flare publish recipe.yaml --create-repo
# Preview destination and identity without reading the signing key or uploading.
sparkrun flare publish recipe.yaml --dry-run
```

The standard published-core source/image path does not require general `--trust`;
custom sources/images and recipe mounts retain the normal trust requirements.

Publish operates on an existing capture record, or an explicit standalone
bundle; it never captures or starts inference. A CPU-only preparation container
promotes it to a production signer, preserves the signed checkpoint license,
verifies every rank, and stages the public profile, provenance, license metadata
and full SHA-256 manifest. Missing checkpoint license metadata is an error.
Supplied model cards, full model licenses, notice archives, qualification records,
and `licenses/`, `notices/`, and `docs/` trees are preserved during promotion.
An already production-signed bundle with the requested identity and repository
is verified and uploaded without re-signing. Staged publications persist under
the head's Flare cache for retries. The HF client preuploads/deduplicates large blobs, then makes one parent-guarded commit
containing the complete publication. The result includes a commit-pinned
`flare.download` mapping. `--create-repo` explicitly permits creation of a private
repository; existing repository visibility is retained.

Signing keys and passphrase files must be owner-only controller files. Encrypted
keys prompt for a passphrase, or accept `--passphrase-file`. Credentials travel
on private stdin, never command arguments or bundle files. Publication also
needs HF write access through Sparkrun's normal token resolution. Publish dry
runs perform no upload or signing. Image workflows publish container artifacts
separately; they never publish model cores.

### Ignition graph benchmarks

```sh
sparkrun flare ignition-bench recipe.yaml --cluster lab --trust -- \
  --prefill --contexts 0 --repetitions 30 --output prefill.json
```

This configures the selected preparation image, checkpoint revision, derived
checkpoint config, preparation environment and caches from the recipe. Recipe
preparation flags supply defaults; benchmark arguments after `--` pass through
to the selected Ignition version and can override those defaults. Sparkrun owns
the model, config and GPU/topology flags. Normal `--help` documents the wrapper;
`-- --help` requests the upstream benchmark help.

Upstream bench currently runs on local GPUs and has no export/join protocol.
The wrapper uses **GPU 0 on the first selected host**, even for a multi-host
serving recipe; it does not simulate a distributed benchmark. Use an HF recipe
with `flare.prepare`, rather than a published-only core recipe. The GPU must be
idle; the command does not evict serving workloads. It exports no core and
starts no HTTP server. Relative output paths persist in
`~/.cache/sparkrun/flare/home` on that host; absolute paths refer to the container
mounts. `--dry-run --json` shows the exact upstream argv and selected host.

## Defaults and overrides

| Setting | Default / behavior |
| --- | --- |
| `flare.version` | `1` |
| `flare.build.git_url` | `https://github.com/NVIDIA/hyperflare-inference.git` |
| `flare.build.git_revision` | `main`: prefer the latest compatible published serving image; otherwise resolve upstream main to a full commit SHA |
| `flare.build.recipes_git_url` | `https://github.com/local-inference-lab/hyperflare-recipes.git` |
| `flare.build.recipes_git_revision` | `main`: resolve the default recipe repository main to a full commit SHA for preparation |
| `flare.build.platform` | `auto`, detected on the serving hosts; an explicit `linux/arm64` or `linux/amd64` must match |
| `flare.build.timeout` | **3600 seconds per image build**, including its lock wait |
| `flare.prepare.timeout` | **7200 seconds** for checkpoint download, package capture, staging, transfer, and verification |
| `flare.prepare.port` | Try **29630**, otherwise select an available head port; an explicitly supplied busy port is rejected |
| `defaults.port` | **8000**, the serving HTTP port |
| `--init-port` | **25000**, Sparkrun's separate serving-rank rendezvous port |

Managed `flare.prepare` accepts `max_concurrency`, `compile_workers`,
`prefill_chunk_size`, `image_concurrency`, `no_compile`, `no_mtp`, and
`language_model_only`, `autotune_effort` (`off`, `default`, `audit`),
`lock_gpu_clocks`, and `reuse_weights`, plus the timeout and optional preparation
port above. `reuse_weights` requires a compatible core in Ignition's cache.
Omitted capacity/compiler settings use upstream defaults and automatic sizing.
Managed preparation also accepts `checkpoint_config`, a recursive JSON-object
merge into a separate checkpoint config with hardlinked weights, and `env`, a
mapping of environment names to single-line strings for preparation containers.
Both affect the artifact identity. The original HF snapshot stays unchanged;
`HOME`, HF cache environment variables, and `HF_TOKEN` remain managed.
`compile_workers` controls Ignition's forward-compilation pool. PyTorch CUDA
extensions can start a separate Ninja build late in preparation. On hosts with
limited available memory, set `flare.prepare.env.MAX_JOBS` to `"1"` to compile
those extensions serially.
Do not repeat the source model in `flare.prepare.model`: use top-level `model`
and `model_revision`. Host executable/config paths and a hard-coded rendezvous
are unnecessary in managed recipes. Unknown settings are rejected.

An explicit `container:` supplies the **serving** image and disables its fallback
build. A failed pull never silently switches to a source build. Managed HF
preparation still needs its separate preparation image. Omit `container:` to
prepare both images automatically. `builder: flare` is registered for explicitly
selected builder workflows; it is unnecessary with the `flare:` mapping.

The default first checks `ghcr.io/spark-arena/sparkrun-flare:latest`. It requires
both Linux architectures and authenticates the selected manifest/config by
digest. Exact image matches are reused directly. A separate serving-engine
contract checks upstream source/revision, CPU architecture and the engine's
build/runtime definition. Known older published image definitions have an
explicit compatibility mapping; arbitrary old or patched images are rejected.

Ordinary serving can reuse a compatible published image unchanged. Hybrid
`download` plus `prepare` selection needs additional signed capacity and GPU
architecture metadata from the verification helper. An explicit
`flare.download.deployment` also requires the helper's deployment-selection CLI,
even when preparation capacity checks are disabled. Both requirements prevent
unchanged reuse of an older compatible image. If the serving engine is
compatible but that helper/packaging is behind, the builder derives an image
from the pinned base and updates only the helper/notices. It fingerprints
`/usr/local/bin/flare` before and after augmentation and refuses to cache an
image if that executable changed. Source capture selected explicitly does not
require the extra published-core capacity metadata. Explicit `container:` references
remain authoritative; an old verifier missing required selection metadata can
reuse a verified local capture, or gives an actionable error if none exists.
Missing verifier metadata never triggers an expensive capture.

If no exact image or compatible engine base is available, the builder falls back
to a full pinned source build. A serving-helper augmentation failure stops with
its build log; recompiling the same engine would not repair that failure.
Preparation-only Python recipe changes use the separate preparation base path
below. The selected engine commit remains shared by serving and preparation.

Set `flare.build.git_revision` to a full commit SHA to pin source explicitly and
skip `latest` selection. Recipe `main` is resolved separately during preparation;
set `flare.build.recipes_git_revision` to a full commit SHA to pin that source
explicitly. Dry runs do not contact Git. Offline runs reuse saved resolutions
under the controller cache's `flare/source-*.json` and
`flare/recipes-source-*.json` and require the corresponding images to be cached. An online resolution failure does not silently use stale
source: retry, select offline mode, or supply an explicit commit.

Preparation does not apply compatibility fixes to upstream recipe implementation
code. Fix source defects upstream, or select a maintained fork with
`flare.build.recipes_git_url` and `flare.build.recipes_git_revision`.

### Published serving images

The [container image workflow](.github/workflows/container-images.yml) polls
official upstream main every 30 minutes and also runs when bundled build inputs
change on this repository's main branch. Native ARM64 and AMD64 runners build
the unmodified upstream serving CLI and the separate CPU metadata helper. It
publishes the combined manifest only after both builds and CPU startup checks
succeed. An unchanged, complete publication skips compilation. Manual dispatch
supports an exact upstream commit and forced rebuilding.

| Reference under `ghcr.io/spark-arena/sparkrun-flare` | Purpose |
| --- | --- |
| `latest` | Latest successful build tracking upstream main; default discovery alias |
| `git-<24-hex-build-hash>` | Exact upstream commit plus bundled serving inputs, shared by both architectures |
| `git-<24-hex-build-hash>-arm64` / `-amd64` | Individual native build outputs used to assemble the manifest |
| `upstream-<full-commit-SHA>` | Convenience alias for the latest plugin build at that upstream commit |
| `engine-<compatibility-hash>` | Reusable serving engine; helper/notices changes do not change this alias |
| `@sha256:<index-digest>` | Immutable image selected from `latest` for a run |

The build hash includes the Dockerfile, helper, notices and collection code; it is not a shortened
upstream SHA. Per-platform image labels retain the complete identity and upstream
SHA. Local cache tags remain `sparkrun-flare:git-<platform-build-hash>-arm64` or
`-amd64`; these include CPU architecture in their hash and differ from registry
tags. Registry tags can move, including after a forced rebuild. Immutable image
digests identify the exact distributed artifact.

The serving image excludes model weights and the Python/CUDA preparation stack.
Normal prepared-core recipes use the smaller published serving image and download
model files separately into the HF cache.

### Build images ahead of core preparation

Both image roles use Sparkrun's registered builder and shared distribution path:

```sh
sparkrun build recipe.yaml --cluster lab --trust
sparkrun build recipe.yaml --cluster lab --trust --builder-option kind=prepare
# Image builds can target one host even if the serving recipe uses TP4.
sparkrun build recipe.yaml --hosts spark-a --trust --builder-option kind=prepare
```

The default role is `serve`; `kind=prepare` selects the Python/Ignition image.
These operations build or obtain images and stage them on the selected hosts.
They do not download model weights, capture GPU graphs, acquire a model core,
start inference or upload anything. Busy GPUs and inference node-count limits
do not prevent image preparation. `--rebuild` requests an image rebuild;
`flare prepare --rebuild` instead requests a fresh model-core capture.

The Flare lifecycle calls the same registered builder machinery when an image
is actually needed. `flare prepare` continues to acquire/capture without
serving; `run` selects published → verified local → capture as before.
Preparation images remain lazy: a usable published or local core does not cause
a preparation-image build. Export/publish still consume existing artifacts.

### Published preparation images

The [preparation workflow](.github/workflows/prepare-container-images.yml) runs
after successful serving-image publication, daily to catch recipe-only updates,
and when its build inputs change. Native ARM64 and AMD64 runners publish to
`ghcr.io/spark-arena/sparkrun-flare-prepare`. Its default engine revision follows
the compatible published serving `latest`, while its recipe repository defaults
to `local-inference-lab/hyperflare-recipes` tracking `main`. Both are resolved to
full commit SHAs once in the resolve job and passed unchanged to both builds.
Manual dispatch also accepts engine `main` or an exact engine SHA, a different
public GitHub recipe repository, and recipe `main` or an exact recipe SHA.

Preparation tags use `git-<24-hex-build-hash>` and per-architecture suffixes,
with the recipe URL/commit included in the hash. There is no mutable preparation
`latest` alias: managed preparation computes its exact required identity and
tries that published image first. It verifies labels and architecture after
pulling, retains the registry digest, and falls back to a local source build
when the exact publication is unavailable. A mismatched pulled image fails
validation. The serving image's digest cannot be used as a preparation image.
Offline runs require a matching resident image and cached main resolutions.

Before a full preparation build, the builder checks resident preparation images,
then the published `engine-<compatibility-hash>` alias. Only recipe URL/revision
may differ: engine commit/source, platform, full Dockerfile, build format,
notice/collector inputs and recipe-update helper must all match. Local bases are
pinned by image ID under an owned temporary tag; registry bases are pulled and
validated before use, and CI derives from their immutable registry digest.

The derived Dockerfile replaces the entire recipe checkout and runs `uv sync`
against the new project/lock using the inherited Python environment. Unchanged
dependencies and native engine binaries are reused; changed dependencies are
installed and obsolete ones removed. The effective lock, Python licenses and
inventories are regenerated, with the inherited Rust toolchain notices checked
against the actual compiler version. A failed local derivation retries a full
source build. With no compatible base, the build starts from scratch. CI also
uses this route when a compatible published base exists; manual `force` bypasses
base reuse. The engine alias is a discovery hint, never an exact-recipe image
or the identity used to authorize one.

The workflow checks Ignition help, Flare version, Python/native imports and
notice files on each architecture without a GPU. The combined manifest is
published only after both builds and checks succeed. GPU export and kernel
capture remain target-host operations; these CPU checks do not qualify a model.
Custom recipe-source publications do not alter the default source selection.

### Container licenses and notices

[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) documents the different serving
and preparation image contents. Both retain upstream Flare/native dependency
licenses, notices from the compiler used to build them, OS copyright files,
a version inventory and our integration LICENSE/NOTICE. Preparation additionally
collects actual installed Python license files, CUDA EULAs, recipe notices,
the effective dependency lock, and Heliopause's additional Rust dependency
licenses. Missing required notices or package license texts fail the build.
The preparation image includes components governed by NVIDIA terms; the plugin's
Apache-2.0 license does not relicense the container as a whole.

Read `/usr/share/doc/sparkrun-flare/THIRD_PARTY_NOTICES.md` inside either image
for the inventories and full license-text locations. Both workflows attach
SPDX SBOM and build-provenance attestations. uv is a build-only mount, so its
binary is not included in the preparation image. Notice and collector changes
invalidate both image identities.

Published-image launches retain the actual registry manifest reference, including
when reusing a cached image. Automatically resolved upstream commits are recorded
as `flare_git_revision` in runtime provenance. With the matching core benchmark
provenance fix,
Spark Arena recipe exports use that pullable reference instead of Docker's local
image ID. Published cores remain on the `flare.download` path; replay does not
invoke Ignition or compile model weights.

Two existing public bare-digest exports have a frozen compatibility fallback:

| Bare digest | Verified publication artifact |
| --- | --- |
| `sha256:398666e7bc70f0c385f5592c1a321e93563f4e278e933020a3936d71dc760e7d` | Image index |
| `sha256:ede56fd97f2abb35b0ac37ed287cc3766124462f91edc680a1572eb909c47cce` | Linux ARM64 manifest in that index |

Both belong to publication `git-3f238fdde5d7d78b36ae4e4f`. For exactly these two
values, Flare restores `ghcr.io/spark-arena/sparkrun-flare@` without querying a
registry or requiring a cached image, including during dry runs. The allowlist
is closed; new exports must carry the complete repository and digest. There is
no runtime registry scan or fallback to the latest image.

For other bare values, Flare can recover the registry reference from a matching
cached image's `RepoDigests` on the launch hosts or orchestrating machine. If none
records the reference, supply the original complete registry reference. A local
Docker config ID cannot substitute for a registry manifest digest.

Maintainers: after pushing this workflow to the default branch, run it once and
set both resulting GHCR packages' visibility to **Public** so end users can pull
anonymously. The workflow uses the repository's `GITHUB_TOKEN` with package-write
permission; no separate registry secret is needed. Package visibility is separate
from repository visibility; see [GitHub's Container registry documentation](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry).

Images are cached by source,
resolved architecture, purpose, build format, and the corresponding bundled
Dockerfile. The preparation image identity also includes the resolved recipe source;
changing only that source preserves the serving image cache. The recipe lockfile
supplies the Python dependency baseline. During the image build, uv resolves it
with Ignition and Heliopause from the selected core checkout and FlashInfer from
that core's source declaration, then checks the installed dependencies.
The effective resolved lock and installed-package inventories are retained in
the preparation image. Labels and architecture are checked before reuse,
builds are serialized, and failed builds do not publish their final cache tag.
Build logs remain under `~/.cache/sparkrun-flare/images/` on the build machine.

Build location follows Sparkrun's transfer mode: `delegated` builds on the head;
`local` and `push` build on the controller; `auto` uses Sparkrun's choice. For a
controller with a different CPU architecture, use `--transfer-mode delegated`
or configure Docker cross-platform emulation. Managed source builds cannot use
pull-only transfer mode. Multi-host Flare requires ARM64 and RoCE on every host.

`prefix_cache_disk_transport` is rejected because the pinned native CLI removed
that option. Omit it to use upstream's disk cache transport.

## Managed cache and trust

State lives under `~/.cache/sparkrun/flare` for each host's SSH user. Upstream calls
prepared packages **cores**. The plugin configures `paths.core_cache` and uses
the same configuration for export, join, and inspection. Existing plugin recipe
keys such as `package_filename` and managed directory names are unchanged. Package
identity includes the HF model/revision, source/image, capture settings, and
ordered GPU topology. A changed identity gets a new directory automatically.
Repeat runs verify the receipt, hash the payloads, and inspect each rank before
reuse. Corrupt, incomplete, or mismatched existing outputs are never overwritten.
Use pinned model revisions: mutable HF branches are not polled for new weights
when a matching package is already cached.

The plugin creates the upstream local-development signing key on the preparation
head and accepts **that local export key** in its managed trust store. Only the
public verification profile and trust entry are sent to peers and mounted into
serving containers. Private signing keys stay in host-private state and are
available only to preparation containers. Neither arbitrary external publishers
nor downloaded prebuilt packages receive automatic approval. The plugin refuses
a changed key at an existing managed trust location.

`trust_store`, `publisher_keys`, and trust volumes therefore do not belong in a
managed HF recipe. They remain available for externally prepared packages,
using the absolute-directory workflow below. Sparkrun's trust gate also applies:
URL recipes and untrusted registry recipes need `--trust` before executing the
plugin's build/preparation steps.

A cache miss requires idle GPUs. Capture runs before Sparkrun's replacement
barrier and never evicts a serving workload; stop that workload first if a fresh
capture needs its GPU. Reuse performs no GPU capture. Managed preparation owns
physical GPU 0 on each host and rejects other placements. A host lock prevents
overlapping managed preparations; it does not reserve the GPU against unrelated
applications. Failure or timeout removes only the operation's temporary
preparation containers and retains logs/staging for diagnosis.

Offline runs require the matching images and complete packages already cached;
no Git fetch, image build, or new capture is performed. Preparation dry runs show deferred architecture/address discovery and the
planned rank commands without building images or preparing models. Sparkrun's
`run --dry-run` planner can still probe host availability and cluster capacity. Declarative env templates are currently rejected
by this execution strategy; ordinary recipe/cluster environment values work.

## Manually prepare a serving image and package

Build the serving-only image from an upstream Flare checkout containing
`--prestaged`, using the plugin's bundled Dockerfile and a source context
containing its native crates and assets:

```sh
build_context=$(mktemp -d)
git -C /home/drew/oss/inference/hyperflare-local-inference archive HEAD | tar -x -C "$build_context"
cp src/sparkrun_flare/Serve.Dockerfile "$build_context/Dockerfile"
cp src/sparkrun_flare/core.rs "$build_context/flare-cli/src/sparkrun_core.rs"
cat >> "$build_context/flare-cli/Cargo.toml" <<'TOML'

[[bin]]
name = "sparkrun-flare-core"
path = "src/sparkrun_core.rs"
TOML
printf '.git\n.venv\n**/target\n**/__pycache__\n' > "$build_context/.dockerignore"
docker build --network host -t flare:local "$build_context"
rm -rf "$build_context"
docker run --rm flare:local --version
```

Use an image already present on the selected host, or publish it to your own
registry and set `container:` to that reference, preferably pinned by digest.
For a custom source build, build on the serving CPU architecture:
ARM64 for DGX Spark, AMD64 for an appropriate workstation.

Prepare a package with the command below, or obtain a compatible prepared
package. See upstream
[model preparation](https://github.com/NVIDIA/hyperflare-inference/blob/45e1c1ad684fa35216e4d29fdf55e9775e3fba3b/docs/model-preparation.md).
DGX Spark requires **SM121**, while an SM120 workstation package is different.
The Flare loader checks package architecture, topology, capacities, and trust.

Place the complete package on the serving host:

```text
/srv/flare/packages/example/
  model.safetensors
  ...all companion payload files, with their original names...
/srv/flare/trust/
  publisher.json
  trust.toml
```

Include `flare: {}` in an already-prepared package recipe to select the plugin's
activation strategy without running Ignition. Flare verifies the package at load.

`model:` names the **directory**; `package_filename:` names the primary file
relative to that directory. This ensures the whole package is mounted, including
companions. Keep symlink targets reachable inside the container as well; for a
Hub cache snapshot, mount the relevant cache root through
`executor_config.volumes` or stage a self-contained copy. Ordinary `sparkrun run`
uses a package present on every selected host. Recipe preparation hooks or the
explicit preparation command create and distribute a self-contained export.

Approve the package publisher using Flare's own trust workflow before launching.
Mount its public publisher profile and approved trust store read-only, as in the
example. Sparkrun's recipe trust and Flare's execution trust are separate.
For externally prepared packages, publisher approval remains explicit. Serving
containers never receive private signing keys.

## Explicit Ignition preparation

This workflow requires the cache-export CLI used by the pinned source revision. Older Ignition releases with `export --output` are not
supported by this preparation adapter.

Install matching upstream core libraries, the official `hyperflare-recipes`
package (which supplies `ignition`), and Flare binaries on every preparation host.
The core-only `ignition-core` command has no model recipe catalog. The serving
image contains neither Ignition nor its compiler stack; preparation runs in the host's configured environment. The controller
needs only this plugin and Sparkrun. Hosts need Linux, Python 3.12+, GNU tar,
`nvidia-smi`, and the upstream CUDA/toolchain dependencies.

Edit [examples/ignition.yaml](examples/ignition.yaml) for one host, or
[examples/multi-node.yaml](examples/multi-node.yaml) for two Sparks. `model:` is
the new **output directory**. `ignition.model:` selects the upstream source model
recipe/checkpoint. The executable and config paths are host paths and must exist
on every host. Preparation also reads `publisher_keys` and `trust_store` directly
on each host, so use identical host/container paths as in the examples.

```sh
sparkrun flare prepare examples/ignition.yaml --hosts spark-host --dry-run
sparkrun flare prepare examples/ignition.yaml --hosts spark-host

sparkrun flare prepare examples/multi-node.yaml --hosts spark-a,spark-b \
  --rendezvous 192.168.100.10:29630 --dry-run
sparkrun flare prepare examples/multi-node.yaml --hosts spark-a,spark-b \
  --rendezvous 192.168.100.10:29630
```

`--cluster NAME` uses a named cluster's hosts, transport and SSH settings;
`--hosts` can narrow that list. Preparation uses the supplied order as rank order,
requires exactly `tensor_parallel` distinct hosts, and selects GPU 0 on each.
The rendezvous address must belong to the first host and be reachable from all
peers. `--json --dry-run` emits a machine-readable plan without contacting hosts.

For multi-host preparation, pre-provision the same random checkpoint token
(at least 32 bytes, mode 600) on every host. Configure its path under
`[preparation].checkpoint_token_file` in Flare's TOML config, or use the upstream
default `~/.config/flare/agent.token`. The plugin compares fingerprints without
copying tokens. Rank zero must already have the source checkpoint in Ignition's
configured cache. Additional dynamic coordination ports must be reachable, as
specified in upstream's
[multi-host preparation guide](https://github.com/NVIDIA/hyperflare-inference/blob/45e1c1ad684fa35216e4d29fdf55e9775e3fba3b/docs/multi-host.md#prepare-the-core).
Configure unattended signing and public publisher profiles before running;
interactive production-key passphrase prompts cannot be answered by this command.

The command checks for idle GPUs, runs `ignition export` and concurrent
`ignition join` peers, then stages the exact immutable cache entry reported by
export. Export no longer accepts `--output`. The plugin hardlinks the entry into
its staging directory on the same filesystem, or copies it across filesystems.
Signed bytes and relative companion paths are preserved. It verifies every rank
with `flare inspect`, relays
the complete package to peers through the controller, compares SHA-256 file
manifests, and publishes it without overwriting existing directories. It copies
all ranks to each host; rank-specific storage optimization is not implemented.
Transfers stream with bounded controller memory, but hashing and full copies
add disk I/O. Preparation outputs must contain regular files or hard links;
external symlinks are rejected.

The default overall timeout is two hours (`--timeout SECONDS`). Failure, timeout,
or Ctrl-C cancels the command's owned processes. Logs and partial files remain
under a sibling `.NAME.sparkrun-ID/` directory, with `prepare.log` on each host and `export.stdout` on the head.
An interrupted final publication can leave valid completed outputs on some
hosts; the command reports each publication and never deletes or overwrites
those outputs. Inspect retained state before retrying with a new output path.

This command is an explicit GPU operation, separate from `sparkrun build` and
`run`. It never evicts a serving workload. Keep the hosts idle for the operation;
the idle check is not a scheduler reservation against other controllers. Ignition
owns compilation/cache reuse and signed package construction. Preparation
settings support `model`, `executable`, `flare_executable`, `config`,
`max_concurrency`, `compile_workers`, `prefill_chunk_size`, `image_concurrency`,
`no_compile`, `no_mtp`, and `language_model_only`. Unknown keys are rejected.

## Launch

Edit the paths, image, and served name in [examples/prepared.yaml](examples/prepared.yaml),
then run:

```sh
sparkrun recipe validate examples/prepared.yaml
sparkrun run examples/prepared.yaml --hosts spark-host --dry-run
sparkrun run examples/prepared.yaml --hosts spark-host --trust
```

Here `--trust` authorizes the reviewed recipe's host-path mounts. The package
and trust paths refer to the serving host, including when the controller is a
different machine. The usual Sparkrun workload status, logs, readiness, and stop
operations apply. Readiness uses `/health` and a streaming Chat Completions probe.

The shared launcher performs its usual best-effort host page-cache clear after
core download/preparation and verification, before serving starts. No separate
cache-clear command is needed per launch. If passwordless cache clearing is not
configured, the launcher warns and continues; `sparkrun setup clear-cache --save-sudo`
can enable it. Dry runs do not clear caches.

The runtime clears the upstream executable ENTRYPOINT so Sparkrun can manage
the container, allows locked memory, and executes `flare run` with explicit
arguments. The plugin's `flare-docker` executor inherits Docker launch behavior and its
io_uring seccomp profile.
Overriding the executor's security policy may require enabling io_uring for
disk-backed tables or prefix caches.

For multi-host serving:

```sh
sparkrun run examples/multi-node.yaml --hosts spark-a,spark-b --dry-run
sparkrun run examples/multi-node.yaml --hosts spark-a,spark-b --trust --init-port 29800
```

Use a **multi-host** package matching the selected TP count; a single-host
multi-GPU package cannot be split across hosts. The native launcher starts
rank zero and peers directly, without Orbit agents. Only rank zero exposes HTTP.
The example exposes `/dev/infiniband`, uses host networking, and allows locked
memory. Configure compatible drivers, active RoCEv2 ports and reachable IPv4
GIDs on the hosts. Flare uses its native RoCE transport, not Sparkrun's NCCL
settings. Serving peers retry rendezvous themselves; the plugin avoids an empty
TCP probe against the rank-handshake port.

## Graceful shutdown

Use the normal Sparkrun stop, replacement, and bulk-stop operations. The runtime
requires `flare-docker`; a recipe or cluster pin to another executor must be
updated. Plugin containers have an `_flare` suffix so stock Docker discovery
cannot claim them and bypass their lifecycle. Status, logs and teardown still
use the normal Sparkrun workload ID.

The executor validates ownership and the tracked serving PID's start time and
executable. It waits for Flare to install its SIGTERM handler, signals rank zero,
and waits for peers to exit through Flare's coordinated drain. It then removes
the inert container supervisor. A peer is never independently signalled.

This coordinates GPU/RoCE cleanup. The pinned upstream server cancels active
requests during shutdown, so an in-flight stream may end without a final SSE
`[DONE]`; stop does not promise to finish every generation.

The drain budget is 20 seconds, within core's 30-second cleanup timeout. A live
process, unready signal handler, uncertain process identity, unavailable daemon,
or failed removal produces a failed teardown; live Flare processes are not
force-killed. Retry stop after an incomplete drain. A peer left behind after a
head crash may require operator recovery. Hosts need `python3` for teardown;
the serving image only needs the existing Bash utilities. Workloads launched by
the earlier adapter retain their old Docker names/executor and should be stopped
before switching to this lifecycle.

## Configuration

Settings belong in the recipe's `defaults:` or normal `-o key=value` overrides.

| Setting | Flare behavior |
| --- | --- |
| `tensor_parallel` | Number of hosts/ranks (1–16); one GPU per host |
| `roce_ring`, `roce_chain` | Mutually exclusive experimental multi-host topologies; also passed to preparation |
| `roce_switch_only` | Restrict serving traffic to subnets shared by every rank |
| `package_filename` | Relative primary filename; defaults to `model.safetensors` |
| `host`, `port` | Default to `0.0.0.0`, `8000` |
| `served_model_name` | Optional public alias; HF recipes default to the full `model` repository ID |
| `max_num_seqs` | `--max-concurrency`; must fit prepared capacity |
| `memory_limit` | Flare limit, e.g. `30G`, `-4G`, `0.8` |
| `gpu_memory_utilization` | Alternative fraction for `--memory-limit`; conflicts with `memory_limit` |
| `pool_vram_memory`, `pool_ram_memory` | Runtime device/pinned-host pool limits, e.g. `12G`, `-8G`, `0.2`, or `0` |
| `kv_cache_limit` | `memory`, `context`, or `concurrency` |
| `trust_store`, `publisher_keys` | Paths inside the workload; publishers accept one path or a list |
| `api_key_file` | Mounted serving API-key file |
| `dangerously_approve_key`, `dangerously_accept_publisher` | Explicit first-use signing-key fingerprint and publisher/license acceptance |
| `scheduler_policy` | `balanced` or `throughput` |
| `scheduler_terminal_value`, `scheduler_terminal_age_price` | Nonnegative scheduler coefficients on rank zero |
| `scheduler_checkpoint_extra_work_fraction` | Rank-zero checkpoint work allowance, between zero and one |
| `no_advertise`, `bypass_performance_check` | Rank-zero mDNS and host-check controls |
| `mtp_draft_tokens` | Select a prepared speculation depth, including zero |
| `mtp_adaptive_verification`, `no_mtp_adaptive_verification` | Mutually exclusive booleans |
| `mtp_verification_token_budget`, `mtp_max_verification_token_budget` | Mutually exclusive positive prepared verification-row limits |
| `mtp_adaptive_verification_alpha` | Positive prefix-survival exponent |
| `lossless_kv_compression` | `cpu`, `gpu`, or `off` |
| `prefix_cache_memory`, `prefix_cache_disk`, `prefix_cache_disk_limit` | Explicit prefix cache storage/budgets |
| `prefix_cache_drain_on_shutdown`, `prefix_cache_max_age` | Shutdown drain (`on`, `off`, or duration) and record expiry (`off` or duration) |
| `prefix_cache_pool`, `prefix_cache_pool_ca` | Shared Selene endpoint and optional TLS CA file; CA requires an endpoint |
| `embedding_table_storage`, `embedding_table_cache_size`, `embedding_table_resident_scales` | Prepared auxiliary table storage |
| `no_embedding_table_resident_scales`, `no_embedding_table_prefetch` | Disable resident scales or row-cache prefetch; resident-scale flags conflict |
| `embedding_table_workers` | Disk workers per table: `1`, `2`, `4`, or `8` |
| `verify_weights` | Boolean enabling Flare's stored-weight verification |

For a persistent disk prefix cache, set `prefix_cache_disk` to a path under
`/cache/runtime`, such as `/cache/runtime/prefix-tp1`, and set
`prefix_cache_disk_limit` to its desired size. The plugin uses Sparkrun's normal
runtime-cache settings to create the host directory and mount it read/write on
every serving host. Cache roots and model isolation follow `runtime_cache`;
TP variants can use separate subdirectories. Disabling or failing to resolve
this managed cache produces an error before serving. Other disk paths require
your own writable `executor_config.volumes` mount.

`kv_cache_limit` accepts `auto`, `memory`, `context`, `concurrency`, or a positive
64-bit token count such as `4194304`, matching the native Flare CLI.

Mount API-key files separately; the
plugin does not read a remote key back onto the controller or automatically
configure proxy/readiness authentication from `api_key_file`. Configure client
credentials explicitly when using authenticated serving.

The adapter advertises Chat Completions, Responses, and Anthropic Messages.
Responses is stateless: supply the complete conversation; stored responses and
`previous_response_id` are unsupported upstream.

## Scope and validation

The bundled serving Dockerfile builds upstream Flare without source patches
and adds the separate CPU metadata helper. The preparation image adds the managed toolchain.
Orbit management and single-host multi-GPU packages are outside this adapter. PP/DP/EP/CP values other than
one are rejected. Select a serving GPU through the executor; Flare receives visible
GPU `0`. `max_model_len`, `kv_cache_dtype`, and weight `dtype` cannot change a
prepared package and are rejected. Custom `command:` templates are unsupported.

Flare checks that a pre-placed package is accessible and verifies
signatures, architecture, topology and capacities when loading it. Ordinary
`run` without `flare.prepare` does not inspect a pre-existing package's complete
signed inventory before replacement. Recipe preparation verifies new and reused
outputs before the shared launcher starts.
Publisher verification is distinct from execution trust. Managed HF exports
receive trust only for their own locally generated signer; external publishers
require explicit approval.

The plugin uses a develop-next compatibility bridge for Docker subclassing,
status parsing, host/network discovery, image staging, and executor resolution,
in addition to the public recipe/execution APIs.
Tests exercise real plugin discovery, CLI dry runs, native rank generation,
core status/bulk-stop dispatch, real subprocess signals, preparation cancellation,
package transfer/integrity, managed credentials/trust, and atomic non-overwriting
publication. The [initial live validation](docs/live-validation.md) records real
image builds, distributed GPU capture, signed package transfer, cached startup,
and the upstream graph-import failure. The [backport report](docs/backport-validation.md)
records an earlier pin and its temporary fixes. The
[November validation](docs/upstream-validation.md) covers its stated upstream pins
and plugin builds. A serving smoke test on upstream `9ea70af6`, using the
unpatched serving CLI and this plugin, passed on four DGX Sparks with the
DeepSeek-V4.1-Flash-1017-FLARE published core at revision
`83d81800620ce1ad3a6b0dbf0b091276f348726d`: concurrent buffered and streaming
requests, directory-based `--prestaged --stage-only`, and coordinated shutdown
with all four native ranks exiting successfully. Each host retained only its own
rank's payloads and shared files. This qualifies that published-core serving path;
source-checkpoint preparation, other models or revisions, accuracy, tool calls,
and performance require separate validation on the target hardware.

## Development

Development targets Sparkrun's `develop-next` branch. The package declares
`sparkrun>=0.4.4,<0.5`; development and integration checks should use the branch
until its plugin contracts are released. Multi-host published-core serving
requires upstream `--prestaged`. The default recipe catalog tracks
`local-inference-lab/hyperflare-recipes` main and resolves it to an exact commit.

Preparation uses the resolved core commit and the pinned model-recipe source.
Serving images add the CPU signed-metadata planner described above without
patching the upstream serving code. Both images use bundled Dockerfiles with the required native crates
and license notices. Official model recipes and the `ignition` entry point come
from [hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes);
the core repository provides the recipe-free preparation library. Ignition applies
its own process-local Torch/Triton fixes when preparation starts; it no longer modifies installed
dependency files. Preparation runs as the host user. See [upstream validation](docs/upstream-validation.md) for checks and
limitations. The [backport report](docs/backport-validation.md) is historical.

The development environment workflow is based on
[OCI Relay](https://github.com/spark-arena/oci-relay).
Requires Bash, Git, uv, and Python 3.12 (uv can provision Python).

```sh
source dev.sh init
pytest
ruff check .
ruff format --check .
```

`source dev.sh` is equivalent. The script creates this repository's `.venv`,
clones/refreshes `develop-next` into `.dev/sparkrun`, installs both projects
editable, and verifies that the installed plugin registers the `flare` runtime.
It uses a private config under `.dev/config`, preserving existing cluster,
recipe, and registry definitions on first setup. It does not modify your normal
Sparkrun config. `deactivate` restores the previous shell environment.

To use an existing checkout:

```sh
export SPARKRUN_CHECKOUT=/home/drew/scitrera-dgx-spark-commander/oss-sparkrun
source dev.sh init
```

The image-only Flare build integration requires the accompanying core build
capability/runtime-hook changes. Until those changes are released, use the local
updated core checkout as shown above; the separately installed 0.4.4 CLI does
not gain those changes automatically.

An explicit checkout is used as-is; the helper does not switch, pull, or reset
it. Without that override, set `SPARKRUN_BRANCH` to select another branch.
The managed checkout refuses to refresh over local changes.

The wheel provides a `sparkrun.plugins` entry point. For an existing compatible
Python environment, install with `uv pip install -e .` and enable with
`sparkrun plugins enable flare`. `plugin.toml` also supplies the managed-plugin
manifest for installation from a published Git revision.

## License and attribution

Copyright 2026 Spark Arena contributors. Licensed under the
[Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE) for OCI Relay and
NVIDIA Hyperflare attribution; third-party material retains its original
copyrights and license notices.

## Runtime metrics and publisher confirmation

Requires the Sparkrun 0.4.4 alpha checkout containing the public metrics API.
`sparkrun metrics WORKLOAD_ID --watch` reads
Flare's rank-zero JSON counters and gauges through the public runtime metrics
API. TP service totals are collected once. Host resource monitoring and native
rank logs remain available separately. Flare's accepted drafts per round and
planned depth are ratios, not percentages.

Publisher consent uses `ConfirmationRequest` / `ConfirmationResponse` through
Sparkrun's public API. The CLI renders a terminal prompt; daemon jobs expose the
same disclosure in their pending input event. Python and UI clients can use
`confirmation_scope` with a callback or `ConfirmationBroker`. No handler means no
approval. General recipe `--trust` does not approve a model publisher, and an
explicit refusal or cancelled request never persists its key.
