# DGX Spark live validation — 2026-10-21

This records the initial run before the plugin included a compatibility backport.
See [latest upstream validation](upstream-validation.md) for the current default
and [the subsequent backport validation](backport-validation.md) for the earlier fix.

At the original source pin, the self-contained recipe completed preparation and package distribution,
but the pinned upstream serving binary failed during CUDA graph reconstruction.
A temporary native-runtime correction allowed the same signed package to serve a
real chat response on two Sparks. No automatic source patch was included at that
stage; upstream now includes the fix.

## Environment and reproduction

- Sparkrun `develop-next`, commit `36d8a44`.
- Flare source `47581ccac82660953a5b59cb04b2750d64edc97d`.
- Recipe: `examples/self-contained-multi-node.yaml`, unchanged.
- Two GB10 / SM121 hosts: `10.24.11.13` and `10.24.11.17`, NVIDIA driver
  `610.43.02` on both. The recipe requests TP2, so two of the four available nodes
  were used. Preparation discovered fabric IPs `192.168.12.13` and `192.168.12.17`.
- Preparation image: PyTorch `2.14.1+cu132`, CUDA `13.2`.

From the plugin development environment:

```sh
sparkrun -v run examples/self-contained-multi-node.yaml \
  --cluster sparks25 --hosts 10.24.11.13,10.24.11.17 \
  --transfer-mode delegated --no-follow
```

Explicit host selection does not inherit the saved cluster's transfer policy in
this Sparkrun revision. Retain `--transfer-mode delegated` to build on the head.

## Results

- Both source images built successfully and were distributed by Sparkrun.
- The head downloaded and verified the pinned HF checkpoint; peers read checkpoint
  ranges over the authenticated preparation connection.
- Distributed tuning, compilation, warmup, all 61 graph captures, and native export
  completed. Cold preparation, including download and package verification/copy,
  took about 71 minutes after the images were available.
- The plugin verified signatures, both rank identities, and complete payload
  hashes; then published the approximately 103 GiB package on both hosts.
- An offline repeat reused the images and verified package, without downloading
  the checkpoint or repeating capture.
- The stock serving binary joined both ranks and loaded weights, then failed with
  `cuGraphAddKernelNode_v2: CUDA_ERROR_INVALID_VALUE`.
- The same failure occurred in both the serving and preparation images, including
  when the serving rendezvous used the fabric IP.

Managed package key: `eeac50abad587cc6f153cf764dd386f9`. The package was originally
retained under `~/.cache/sparkrun/flare/packages/<key>` on each test host. Before
testing the new source pin, its package, receipt, and public trust were archived
on the spare host and all eight payload hashes were verified. The original
generated package/export files were then removed from the test pair to make
space for a fresh export. Checkpoint and kernel caches were retained. Private
preparation state is not needed for serving and was not copied to the archive.

## Native-runtime diagnosis

Both ranks reject `prefill4096`, node 199: function 159, module `module-156`,
symbol `_f0`, grid `[128, 8, 1]`, block `[128, 1, 1]`. The graph requests 57,600
bytes of dynamic shared memory, while the package restores function attribute 8
(`CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES`) to 49,152 bytes.

CUDA requires the requested dynamic shared memory to fit the function limit;
see [NVIDIA's function-attribute reference](https://docs.nvidia.com/cuda/archive/12.4.1/cuda-driver-api/group__CUDA__TYPES.html).

[The diagnostic patch](diagnostics/dynamic-shared-memory.patch) raises each
function's limit to the largest graph requirement encountered before adding its
kernel nodes. It applies to the pinned source with `git apply`. This is an
early diagnostic correction. The current plugin ships a refined, revision-scoped
backport with a failing-before/passing-after GPU regression; see the report above.

An isolated build with this correction, plus diagnostic logging, used the
original signed package without modifying or re-signing it. Both ranks connected
over two RoCE rails. `/health` and `/v1/models` returned HTTP 200; a chat request
returned `hello from two Sparks` in about 1.3 seconds. Sending SIGTERM only to rank
zero drained the cluster; both processes exited with code 0.

The same managed recipe was then tested through Sparkrun with a temporary
read-only mount replacing `/usr/local/bin/flare` with that corrected executable.
The source image and package identities stayed unchanged. The offline run took
179.3 seconds, including 154.3 seconds verifying the package; HTTP readiness was
18.670 seconds and first-token readiness 18.913 seconds after container start.

A stop during an active streaming request exercised the real plugin helper.
Docker events confirmed one signal probe on rank zero, only wait probes on rank
one, and exit code 0 for both serving processes before container removal.
`sparkrun stop` returned 0. The active stream ended without `[DONE]`: upstream
`Server::close` closes the model worker and cancels active requests. Coordinated
GPU/RoCE drain therefore does not guarantee completion of in-flight generations.
The container supervisor's final Docker exit code 137 is expected after the
plugin removes it; the serving process exit codes are the relevant drain evidence.

A second offline restart also passed a complete chat request. The subsequent idle
`sparkrun stop` took 9.83 seconds and again recorded serving exit code 0 on both
hosts, with only rank zero signalled. Both test hosts ended with no running
containers or GPU compute processes. The diagnostic build container was removed.
Images, checkpoint/kernel/export caches, and published packages were retained.
Available disk after the test was approximately 42 GiB on the head and 48 GiB on
the peer.

Detailed local evidence is retained in `.dev/validation/2026-10-21/` (ignored by
Git): build/run logs, chat responses, the temporary recipe overlay, and Docker
event summaries distinguishing native-process exits from supervisor removal.
The experimental executable is `flare-diagnostic-native` in that directory;
its digest is recorded in `diagnostic-binary.sha256`. The temporary overlay uses
its copies at `/tmp/flare-diagnostic-native-20261021` on the two test hosts.

## Plugin fixes from this run

1. Use host networking for source image builds, supporting hosts without a Docker
   bridge.
2. Download and verify the HF checkpoint on the preparation head before invoking
   upstream export/join. The pinned multi-host export path requires a cached
   checkpoint. Offline/cache-hit paths skip this step.
3. Use Bash's `kill` builtin for the detached serving process probe: the minimal
   upstream image does not provide an external `kill` executable.

The plugin suite passed: **196 tests**. Lint and formatting checks also passed.
The core Sparkrun workspace was not changed.
