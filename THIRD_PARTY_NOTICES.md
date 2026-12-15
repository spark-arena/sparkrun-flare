# Container third-party notices

The Sparkrun Flare Python plugin and its own container integration code are
Apache-2.0 (see LICENSE and NOTICE). That license does not relicense the software
included in its OCI images. The serving and preparation images have different
contents and terms. No model checkpoints, generated cores, private signing keys
or HF credentials are bundled in either image.

## Notice locations in published images

`/usr/share/doc/sparkrun-flare/` contains this document, the plugin LICENSE and
NOTICE, and `build.json` recording the selected engine commit, recipe source
(preparation only), platform, and bundled build-input hashes. The build-input
identity includes these notices and their collection code. Changes require a
new image identity.

`/usr/share/doc/flare/` preserves the selected upstream engine's LICENSE,
NOTICE, THIRD_PARTY_NOTICES.md, complete `third_party/rust/` inventory and
license texts, and `helios/licenses/` under `licenses/`. It includes notices
for code adapted from PyTorch, FlashInfer/b12x and the OpenIB.org libibverbs
interface, and native transitive dependencies. Rust standard-library and
toolchain notices from the actual compiler are in
`/usr/share/doc/flare/third_party/rust-standard-library/` with compiler version
information. Upstream's notice descriptions concern its native archive; this
document describes what our containers additionally distribute.

The native inventory includes the MPL-2.0 `option-ext` dependency. Its unmodified
covered source is available at the exact source URL recorded in upstream's
THIRD_PARTY_NOTICES.md and native package inventory (currently
https://crates.io/api/v1/crates/option-ext/0.2.0/download).

Both images retain the OS packages' copyright/license files under
`/usr/share/doc/<package>/copyright` and their package database. The actual
installed versions are listed in
`/usr/share/doc/sparkrun-flare/system-packages.tsv`. These include GNU libc and
other system libraries under their respective terms; our Apache-2.0 license
does not cover them. Corresponding OS package sources are available from the
Debian/Ubuntu source archives for the versions in that inventory:
https://sources.debian.org/ and https://launchpad.net/ubuntu/+source.

## Serving image

The serving image contains the upstream native Flare executable, our CPU
metadata helper, the Debian runtime and selected system libraries/providers.
It excludes the Python preparation environment, CUDA toolkit, uv and Rust
compiler. The NVIDIA driver is supplied by the host/container runtime rather
than this image. Native binaries link Rust dependencies and the standard
library; their full upstream notice bundle is retained as described above.

## Preparation image

The preparation image additionally distributes the pinned NVIDIA CUDA
development image, Ubuntu userland, Rust toolchain, Python 3.12, Ignition,
Heliopause, the selected recipe source, and installed Python/CUDA dependencies.
This includes PyTorch/torchvision, Transformers, FlashInfer/b12x, NVIDIA CUDA
Python and compiler wheels, tokenizers, safetensors and their transitive
dependencies. Individual licenses apply, including NVIDIA proprietary terms.
The image is not licensed as a whole under Apache-2.0.

The NVIDIA CUDA toolkit is governed by its SDK EULA and CUDA supplement:
https://docs.nvidia.com/cuda/eula/index.html. The EULA supplied by the actual
base image is retained in its original toolkit/package location and copied under
`/usr/share/doc/sparkrun-flare/cuda/`; `sources.json` records the original
paths. Any `/NGC-DL-CONTAINER-LICENSE` is preserved and copied there as well.
Installed NVIDIA wheels retain their own license/EULA files, collected with
the other Python packages. These notices do not expand NVIDIA's redistribution
grant or replace its component-specific distribution conditions.

`/usr/share/doc/sparkrun-flare/python-packages.json` inventories the actual
installed Python distributions, versions, declared license expressions and
license-file paths. `python/<name-version>/` contains the distributed METADATA
and every discovered LICENSE, COPYING, NOTICE and COPYRIGHT file, including
nested vendored component notices. Publication fails if a distribution supplies
no license text; add a reviewed supplement instead of silently omitting it.
Reviewed, release-specific supplements recover the BSD-3-Clause notice embedded
in `nvidia-ml-py==13.620.70` and the Apache-2.0 license from the published
`tokenizers==0.23.2` source archive. Their artifact URLs, hashes, and installed
metadata hashes are recorded in `license_review` entries. `cuda-toolkit==13.2.2`
is a reviewed metadata-only dependency selector: its wheel has no executable or
library payload and declares no independent license. Its exact metadata hash and
metadata-only file list are checked, and a REVIEWED-NOTICE.json is retained;
the actual CUDA components retain their own licenses and the SDK EULA. Unknown
releases, altered metadata, changed supplemental texts, or unexpected payloads
remain errors.
An inventory or SBOM is not a substitute for the full license texts. Recipe-only
derived images refresh the resolved lock and Python/Rust inventories after
syncing the replacement project, and remove stale collected notices for packages
that are no longer installed. Inherited toolchain notices are reused only after
checking the compiler version; the compatible base must use the same build and
notice inputs.

Recipe LICENSE/NOTICE and the effective resolved `uv.lock` and project
declarations are under `/usr/share/doc/sparkrun-flare/preparation/`. The complete
locked Rust dependency graphs of both Flare and the Heliopause extension are
collected for the image's Linux target under `preparation/rust/`, including
the PyO3 dependencies absent from the native CLI's own inventory. The complete
selected engine and recipe source trees, including embedded DeepSeek MIT assets
and other third-party source notices, remain under `/opt/flare/` and
`/opt/flare/sparkrun-recipes/`. Custom recipe sources retain their own terms;
their source URL and commit are recorded rather than assuming that all forks
share the default recipe repository's license.

uv 0.9.5 is used from the pinned Astral image as a build-only mount; the uv
binary is not copied into the resulting preparation image. Its own terms are
MIT or Apache-2.0: https://github.com/astral-sh/uv/tree/0.9.5. Build-stage software
can appear in provenance/SBOMs without being present in the final image.

## Publication and maintenance

CI attaches SPDX SBOM and build-provenance attestations to the architecture
images. The combined manifest retains their descriptors. Exact image digests
identify the distributed artifacts; package versions and license terms can
differ between rebuilds. OCI source labels identify this packaging repository,
while `build.json` identifies the engine and recipe sources.

Preserve these notice directories and upstream component licenses when
redistributing the images. Changes to base images, source revisions,
dependencies or build features require review of the resulting inventories and
applicable distribution conditions. The automated collectors ensure notice
presence and record installed contents; they do not make a legal determination
that a new dependency or feature is distributable.
