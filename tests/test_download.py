"""Published core schema, HF cache transfer, rank commands, and head relay."""

import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import shlex
import sys
import threading
from types import SimpleNamespace

import pytest

from sparkrun_flare import FlareRuntime
from sparkrun_flare import _download_host as host
from sparkrun_flare.download import primary_path, source_key, relay, call, streamed_call
from sparkrun.transports.session import SshHostSession
from test_recipe import self_recipe as recipe_factory

self_recipe = recipe_factory
PROFILE = [{"name": "Fixture", "namespace": "example", "development": False, "public_key": list(range(32))}]
FINGERPRINT = hashlib.sha256(bytes(range(32))).hexdigest()
DOWNLOAD = {"publisher_namespace": "example", "publisher_fingerprint": FINGERPRINT}


def test_native_verification_and_acceptance_are_parallel_with_a_verification_barrier(monkeypatch):
    from sparkrun_flare import download

    hosts = [f"node-{rank}" for rank in range(4)]
    settings = {name: {"rank": rank} for rank, name in enumerate(hosts)}
    expected = {"core_id": "same-core", "envelope_sha256": "same-envelope"}
    barrier = threading.Barrier(4, timeout=5)
    verified = set()
    accepted = set()
    lock = threading.Lock()

    def call(session, host, operation, item, timeout, **kwargs):
        assert item == settings[host]
        if operation == "verify":
            barrier.wait()  # A sequential implementation cannot pass this barrier.
            with lock:
                verified.add(host)
            return expected
        assert operation == "accept"
        with lock:
            assert verified == set(hosts)
        barrier.wait()
        with lock:
            accepted.add(host)

    monkeypatch.setattr(download, "call", call)
    session = SimpleNamespace(close=lambda: pytest.fail("successful verification must not cancel the session"))
    feedback = SimpleNamespace(progress=lambda *args, **kwargs: None)
    download.verify_and_accept(session, hosts, settings, expected, 10, feedback)
    assert accepted == set(hosts)


@pytest.mark.parametrize("fault", ["core_id", "envelope_sha256", "native failure"])
def test_failed_parallel_verification_cancels_peers_without_accepting(monkeypatch, fault):
    from sparkrun_flare import download

    hosts = [f"node-{rank}" for rank in range(4)]
    settings = {name: {"rank": rank} for rank, name in enumerate(hosts)}
    expected = {"core_id": "same-core", "envelope_sha256": "same-envelope"}
    started = threading.Barrier(4, timeout=5)
    cancelled = threading.Event()

    def call(session, host, operation, item, timeout, **kwargs):
        assert operation == "verify", "no rank may accept when another rank fails"
        started.wait()
        if host == hosts[1]:
            if fault == "native failure":
                raise RuntimeError("native verification failed")
            return {**expected, fault: "different"}
        assert cancelled.wait(5), "failed verification did not cancel other ranks"
        raise RuntimeError("peer cancelled")

    monkeypatch.setattr(download, "call", call)
    feedback = SimpleNamespace(progress=lambda *args, **kwargs: None)
    with pytest.raises(RuntimeError, match="native verification failed|identity differs"):
        download.verify_and_accept(SimpleNamespace(close=cancelled.set), hosts, settings, expected, 10, feedback)
    assert cancelled.is_set()


def test_published_recipe_keeps_hf_identity_and_generates_rank_local_commands(self_recipe):
    recipe = self_recipe(4, model="org/core", model_revision="a" * 40, flare={"download": DOWNLOAD})
    assert "prepare" not in recipe.plugin_item("flare")
    runtime = FlareRuntime()
    assert not [issue for issue in recipe.validate() if issue.severity == "error"]
    for rank in range(4):
        argv = shlex.split(runtime.generate_node_command(recipe, {}, "10.0.0.1", 4, rank))
        assert argv[3] == primary_path(recipe, rank, 4)
        assert "--prestaged" in argv and "--offline" in argv
        assert "--sparkrun-preplaced-ranks" not in argv
        assert argv[argv.index("--rank") + 1] == str(rank)
        assert argv[argv.index("--tensor-parallel") + 1] == "4"
        assert argv[argv.index("--publisher-keys") + 1].endswith(FINGERPRINT + ".json")
        assert ("--host" in argv) == (rank == 0)
    assert recipe.model == "org/core"
    assert source_key(recipe, 4) != source_key(recipe, 2)


@pytest.mark.parametrize(
    "change",
    [
        {"model_revision": "gb10"},
        {"model": "/local/core"},
        {"flare": {"download": {**DOWNLOAD, "publisher_fingerprint": "bad"}}},
        {"flare": {"download": {**DOWNLOAD, "unknown": 1}}},
    ],
)
def test_invalid_published_recipe_is_rejected(self_recipe, change):
    from sparkrun.core.recipe import RecipeError

    with pytest.raises(RecipeError):
        self_recipe(**{"model": "org/core", "model_revision": "a" * 40, "flare": {"download": DOWNLOAD}, **change})


def test_acceptance_must_match_the_pinned_publisher(self_recipe):
    recipe = self_recipe(model="org/core", model_revision="a" * 40, flare={"download": DOWNLOAD})
    runtime = FlareRuntime()
    for overrides in (
        {"dangerously_approve_key": FINGERPRINT},
        {"dangerously_approve_key": "b" * 64, "dangerously_accept_publisher": "example"},
    ):
        with pytest.raises(ValueError, match="publisher|together"):
            runtime.generate_command(recipe, overrides, False)


@pytest.fixture
def hf_server():
    files = {
        "model.safetensors": b"metadata",
        "publisher.json": json.dumps(PROFILE).encode(),
        "rank-0.safetensors": b"rank zero" * 5000,
        "rank-1.safetensors": b"rank one" * 6000,
    }
    events = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self, body):
            parts = self.path.split("/", 5)
            revision, name = parts[-2:]
            events.append((self.command, name, self.headers.get("Range")))
            data = files.get((revision, name), files.get(name))
            if data is None:
                self.send_error(404)
                return
            digest = hashlib.sha256(data).hexdigest()
            start = int(self.headers.get("Range", "bytes=0-").removeprefix("bytes=").split("-")[0])
            self.send_response(206 if start else 200)
            self.send_header("ETag", '"' + digest + '"')
            self.send_header("Content-Length", str(len(data) - start))
            if start:
                self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
            self.end_headers()
            if body:
                self.wfile.write(data[start:])

        def do_HEAD(self):
            self.respond(False)

        def do_GET(self):
            self.respond(True)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", files, events
    finally:
        server.shutdown()
        worker.join()
        server.server_close()


def settings(tmp_path, endpoint, rank=0):
    result = {
        **DOWNLOAD,
        "cache_home": str(tmp_path),
        "model": "org/core",
        "revision": "a" * 40,
        "key": "fixed",
        "operation": "test",
        "rank": rank,
        "world": 2,
        "approve": True,
        "endpoint": endpoint,
    }
    host.setup(result)
    return result


def test_metadata_prefers_pinned_profile(tmp_path, hf_server, monkeypatch):
    endpoint, _, _ = hf_server
    item = settings(tmp_path, endpoint)
    original = host.request

    def request(config, name, **kwargs):
        assert config["revision"] == item["revision"], "pinned profile must not fall back to main"
        return original(config, name, **kwargs)

    monkeypatch.setattr(host, "request", request)
    monkeypatch.setattr(host, "native", lambda config, operation, rank: {"rank": rank})
    assert host.metadata(item) == {"plans": [{"rank": 0}, {"rank": 1}], "profile": PROFILE}


def test_metadata_main_profile_is_pinned_and_cached_for_offline_use(tmp_path, hf_server, monkeypatch):
    endpoint, files, _ = hf_server
    del files["publisher.json"]
    files[("main", "publisher.json")] = json.dumps(PROFILE).encode()
    item = settings(tmp_path, endpoint)
    original = host.request
    requests = []

    def request(config, name, **kwargs):
        requests.append((config["revision"], name))
        return original(config, name, **kwargs)

    def native(config, operation, rank):
        assert config["revision"] == item["revision"]
        root, _, _, _ = host.layout(config)
        assert json.loads((root / "publishers" / (FINGERPRINT + ".json")).read_text()) == PROFILE
        assert not (root / "trust.toml").exists()
        return {"rank": rank}

    monkeypatch.setattr(host, "request", request)
    monkeypatch.setattr(host, "native", native)
    expected = {"plans": [{"rank": 0}, {"rank": 1}], "profile": PROFILE}
    assert host.metadata(item) == expected
    assert (item["revision"], "publisher.json") in requests
    assert ("main", "publisher.json") in requests
    assert all(revision == item["revision"] for revision, name in requests if name == "model.safetensors")
    _, _, snapshot, _ = host.layout(item)
    assert not (snapshot / "publisher.json").exists()
    before = list(requests)
    assert host.metadata({**item, "offline": True}) == expected
    assert requests == before


@pytest.mark.parametrize("on_main", [False, True])
@pytest.mark.parametrize("change", [{"public_key": [0] * 32}, {"namespace": "other"}, {"development": True}])
def test_metadata_rejects_wrong_publisher_without_native_planning(tmp_path, hf_server, monkeypatch, on_main, change):
    endpoint, files, _ = hf_server
    invalid = json.dumps([{**PROFILE[0], **change}]).encode()
    if on_main:
        del files["publisher.json"]
        files[("main", "publisher.json")] = invalid
    else:
        files["publisher.json"] = invalid
        files[("main", "publisher.json")] = json.dumps(PROFILE).encode()
    item = settings(tmp_path, endpoint)
    monkeypatch.setattr(host, "native", lambda *args: pytest.fail("invalid publisher cannot reach native planning"))
    with pytest.raises(ValueError, match="publisher profile does not match"):
        host.metadata(item)
    root, _, _, rank = host.layout(item)
    assert not (root / "publishers" / (FINGERPRINT + ".json")).exists()
    if on_main:
        assert not (rank / "publisher.json").exists()


@pytest.mark.parametrize("code", [401, 403, 429, 500])
def test_metadata_does_not_fall_back_on_non_404_errors(tmp_path, hf_server, monkeypatch, code):
    from urllib.error import HTTPError

    endpoint, _, _ = hf_server
    item = settings(tmp_path, endpoint)
    host.acquire(item, "model.safetensors")
    requests = []

    class Opener:
        def open(self, request, timeout):
            requests.append(request.full_url)
            raise HTTPError(request.full_url, code, "fixture", {}, None)

    monkeypatch.setattr(host, "build_opener", lambda *args: Opener())
    monkeypatch.setattr(host, "native", lambda *args: pytest.fail("failed acquisition cannot reach native planning"))
    monkeypatch.setattr(host.time, "sleep", lambda delay: None)
    error_type = RuntimeError if code in (401, 403, 429) else host.NetworkFailure
    message = f"authorization denied: HTTP {code}" if code in (401, 403) else f"HF HTTP {code}"
    if code == 429:
        message = "rate-limit retries exhausted"
    with pytest.raises(error_type, match=message):
        host.metadata(item)
    assert len(requests) == (6 if code == 429 else 1) and "/resolve/" + item["revision"] + "/publisher.json" in requests[0]


def test_missing_core_does_not_fall_back_to_main(tmp_path, hf_server, monkeypatch):
    endpoint, files, _ = hf_server
    del files["model.safetensors"]
    item = settings(tmp_path, endpoint)
    original = host.request

    def request(config, name, **kwargs):
        assert config["revision"] == item["revision"]
        return original(config, name, **kwargs)

    monkeypatch.setattr(host, "request", request)
    with pytest.raises(host.HubFileNotFound, match="model.safetensors"):
        host.metadata(item)


def test_direct_download_caches_only_rank_files_and_resumes(tmp_path, hf_server):
    endpoint, data, events = hf_server
    item = settings(tmp_path, endpoint)
    info = host.identity(item, "rank-0.safetensors")
    root, hub, snapshot, rank = host.layout(item)
    partial = hub / "blobs" / (info["etag"] + ".incomplete")
    partial.parent.mkdir(parents=True, exist_ok=True)
    partial.write_bytes(data["rank-0.safetensors"][:100])
    result = host.download({**item, "files": ["rank-0.safetensors"]})
    assert result == {"missing": []}
    assert (rank / "rank-0.safetensors").read_bytes() == data["rank-0.safetensors"]
    assert (snapshot / "rank-0.safetensors").is_symlink()
    assert (rank / "rank-0.safetensors").stat().st_ino == (hub / "blobs" / info["etag"]).stat().st_ino
    assert not (rank / "rank-1.safetensors").exists()
    assert ("GET", "rank-0.safetensors", "bytes=100-") in events
    before = list(events)
    host.download({**item, "files": ["rank-0.safetensors"], "offline": True})
    assert events == before
    assert not (root / "private/test.token").stat().st_mode & 0o077


def test_offline_peer_receives_only_its_file_without_head_copy(tmp_path, hf_server):
    endpoint, data, _ = hf_server
    source = settings(tmp_path / "head", endpoint)
    peer = settings(tmp_path / "peer", "http://127.0.0.1:1", rank=1)
    assert host.download({**peer, "files": ["rank-1.safetensors"]}) == {"missing": ["rank-1.safetensors"]}
    session = SshHostSession()
    try:
        relay(session, "localhost", "localhost", source, peer, "rank-1.safetensors", 20)
    finally:
        session.close()
    _, _, _, rank = host.layout(peer)
    assert (rank / "rank-1.safetensors").read_bytes() == data["rank-1.safetensors"]
    _, head_hub, _, head_rank = host.layout(source)
    assert not (head_rank / "rank-1.safetensors").exists()
    assert not (head_hub / "blobs").exists()
    assert not (rank / "rank-0.safetensors").exists()


def test_publisher_and_offline_failures_are_not_network_fallbacks(tmp_path):
    item = settings(tmp_path, "http://127.0.0.1:1")
    with pytest.raises(ValueError, match="publisher"):
        host.profile(item, [{**PROFILE[0], "public_key": [0] * 32}])
    with pytest.raises(RuntimeError, match="offline"):
        host.acquire({**item, "offline": True}, "rank-0.safetensors")
    host.setup({**item, "approve": False})
    root, _, _, _ = host.layout(item)
    assert not (root / "trust.toml").exists()
    for name in ("../escape", "/absolute", "a/../bad", "a\\b"):
        with pytest.raises(ValueError):
            host.relative(name)


def test_published_cache_resolution_honors_cli_override(monkeypatch):
    from sparkrun_flare import _compat
    from sparkrun.core import launcher

    calls = []
    monkeypatch.setattr(_compat, "scope_operation", lambda *a, **k: (SimpleNamespace(config="config"), {}))
    monkeypatch.setattr(
        launcher, "resolve_effective_cache_dir", lambda explicit, hosts, ssh, config, dry_run: calls.append((explicit, hosts)) or explicit
    )
    context = SimpleNamespace(
        options=SimpleNamespace(cache_dir="/custom/hf", dry_run=False),
        plan=SimpleNamespace(cluster=SimpleNamespace(cache_dir="/cluster/hf"), host_list=("head", "peer")),
        sctx=None,
    )
    assert _compat.published_cache_dirs(context, {}) == {"head": "/custom/hf", "peer": "/custom/hf"}
    assert calls == [("/custom/hf", ["head"]), ("/custom/hf", ["peer"])]


def test_corrupt_payload_does_not_trigger_network_fallback(tmp_path, hf_server, monkeypatch):
    endpoint, data, _ = hf_server
    item = settings(tmp_path, endpoint)
    info = host.identity(item, "rank-0.safetensors")
    data["rank-0.safetensors"] = b"x" * len(data["rank-0.safetensors"])
    monkeypatch.setattr(host, "identity", lambda *args: info)
    with pytest.raises(RuntimeError, match="content hash mismatch"):
        host.download({**item, "files": ["rank-0.safetensors"]})
    _, _, _, rank = host.layout(item)
    assert not (rank / "rank-0.safetensors").exists()


def test_streamed_download_reports_bytes_and_preserves_json_result(tmp_path, hf_server, caplog):
    endpoint, data, _ = hf_server
    item = settings(tmp_path, endpoint, rank=1)
    item["files"] = ["rank-1.safetensors"]
    session = SshHostSession()
    try:
        with caplog.at_level("INFO", logger="sparkrun_flare.download"):
            assert call(session, "localhost", "download", item, 20) == {"missing": []}
        assert "TP2 rank 1: downloading" in caplog.text
        assert "verifying downloaded files" in caplog.text
        assert "100.0%" in caplog.text
        _, _, _, rank = host.layout(item)
        assert (rank / "rank-1.safetensors").read_bytes() == data["rank-1.safetensors"]
    finally:
        session.close()


def test_streamed_host_failure_keeps_diagnostic(tmp_path):
    item = settings(tmp_path, "http://127.0.0.1:1")
    session = SshHostSession()
    try:
        with pytest.raises(RuntimeError, match="offline: rank payload"):
            call(session, "localhost", "download", {**item, "files": ["missing"], "offline": True}, 20)
    finally:
        session.close()


def test_streamed_operation_timeout_terminates_owned_process(monkeypatch):
    from sparkrun_flare import download as module

    monkeypatch.setattr(module, "helper", lambda *args: [sys.executable, "-c", "import sys,time; sys.stdin.read(); time.sleep(60)"])
    session = SshHostSession()
    try:
        with pytest.raises(TimeoutError, match="exceeded"):
            streamed_call(session, "localhost", "verify", {"rank": 0, "world": 1}, 0.1)
        assert not session._processes
    finally:
        session.close()


def test_hf_bearer_token_is_removed_when_redirecting_to_another_host():
    from urllib.request import Request

    request = Request("https://huggingface.co/org/core/resolve/commit/file", headers={"Authorization": "Bearer private"})
    redirected = host.Redirect().redirect_request(request, None, 302, "found", {}, "https://cdn.example/file")
    assert not redirected.has_header("Authorization")
    assert request.has_header("Authorization")


def test_download_setup_does_not_grant_native_execution_trust(tmp_path):
    item = settings(tmp_path, "http://127.0.0.1:1")
    root, _, _, _ = host.layout(item)
    assert not (root / "trust.toml").exists()


@pytest.mark.parametrize("world", [1, 4])
def test_published_hf_id_default_with_inferred_node_mode(self_recipe, world):
    from sparkrun.plugins import Recipe

    # Register the plugin, then construct the same mode-free shape as registry recipes.
    self_recipe()
    fields = {
        "recipe_version": "2",
        "runtime": "flare",
        "model": "org/published-core",
        "model_revision": "a" * 40,
        "max_nodes": world,
        "defaults": {"tensor_parallel": world},
        "flare": {"download": DOWNLOAD},
    }
    if world > 1:
        fields["min_nodes"] = world
    recipe = Recipe.from_dict(fields)
    runtime = FlareRuntime()
    assert recipe.mode == ("solo" if world == 1 else "cluster")
    assert recipe.effective_served_model_name == recipe.model
    command = runtime.generate_command(recipe, {}, world > 1, num_nodes=world, head_ip="192.0.2.1")
    argv = shlex.split(command)
    assert argv[argv.index("--served-model-name") + 1] == recipe.model
    if world > 1:
        peer = shlex.split(runtime.generate_node_command(recipe, {}, "192.0.2.1", world, 1))
        assert "--served-model-name" not in peer
    recipe.defaults["served_model_name"] = "recipe-alias"
    argv = shlex.split(runtime.generate_command(recipe, {}, world > 1, num_nodes=world, head_ip="192.0.2.1"))
    assert argv[argv.index("--served-model-name") + 1] == "recipe-alias"
    argv = shlex.split(
        runtime.generate_command(recipe, {"served_model_name": "cli-alias"}, world > 1, num_nodes=world, head_ip="192.0.2.1")
    )
    assert argv[argv.index("--served-model-name") + 1] == "cli-alias"


def test_published_core_verifier_uses_each_hosts_resident_image(self_recipe, monkeypatch):
    from unittest.mock import Mock
    from sparkrun_flare import _compat, download
    from sparkrun_flare.runtime import FlareRuntime
    from test_recipe import context

    recipe = self_recipe(2, model="org/published", model_revision="a" * 40, flare={"download": DOWNLOAD})
    ctx = context(recipe)
    ctx.plan.host_list = ("head", "peer")
    ctx.plan.runtime = FlareRuntime()
    remote = "ghcr.io/spark-arena/sparkrun-flare@sha256:" + "b" * 64
    installed = {"head": "sha256:" + "c" * 64, "peer": "sha256:" + "d" * 64}
    session = Mock()
    monkeypatch.setattr(_compat, "scope_operation", lambda *a, **kw: (None, {}))
    monkeypatch.setattr(_compat, "published_cache_dirs", lambda *a: {host: "/cache/hf" for host in installed})
    monkeypatch.setattr("sparkrun.plugins.open_cluster_host_session", lambda *a, **kw: session)
    monkeypatch.setattr("sparkrun.plugins.resolve_hf_token", lambda: None)
    monkeypatch.setattr("sparkrun_flare.publisher_trust.authorize", lambda *a, **kw: None)
    monkeypatch.setattr(download, "get_feedback", lambda *a, **kw: Mock())

    def resolve(image, host, **kwargs):
        assert image == remote and kwargs["session"] is session
        return installed[host]

    monkeypatch.setattr("sparkrun.plugins.resolve_distributed_image", resolve)
    seen = set()

    def call(session, host, operation, settings, timeout, **kwargs):
        assert settings["native"][-1] == installed[host]
        seen.add(host)
        if operation == "metadata":
            return {"plans": [{"files": ["model.safetensors"]}] * 2, "profile": {}}
        return {"missing": []}

    monkeypatch.setattr(download, "call", call)
    accepted = Mock()
    monkeypatch.setattr(download, "verify_and_accept", accepted)
    state = download.prepare_published(ctx, {host: {"uid": 1000, "gid": 1000} for host in installed}, remote)
    assert state["image"] == remote and seen == set(installed)
    assert {host: settings["native"][-1] for host, settings in accepted.call_args.args[2].items()} == installed


def test_large_rank_relay_settings_use_stdin_and_preserve_binary_payload(tmp_path, hf_server):
    endpoint, data, _ = hf_server
    data['rank-1.safetensors'] = bytes(range(256)) * 8192
    source = settings(tmp_path / 'head', endpoint)
    peer = settings(tmp_path / 'peer', 'http://127.0.0.1:1', rank=1)
    manifest = [f'weights/shard-{i:05d}/' + 'x' * 80 + '.safetensors' for i in range(6000)]
    source['files'] = peer['files'] = manifest
    assert len(json.dumps(source)) > 512 * 1024
    commands = []

    class Session(SshHostSession):
        def open_process(self, target, arguments):
            commands.append(arguments)
            assert len(arguments) == 4  # Program and operation only; no manifest in argv.
            return super().open_process(target, arguments)

    session = Session()
    try:
        relay(session, 'localhost', 'localhost', source, peer, 'rank-1.safetensors', 20)
    finally:
        session.close()
    assert {cmd[-1] for cmd in commands} == {'relay', 'receive'}
    assert (host.layout(peer)[3] / 'rank-1.safetensors').read_bytes() == data['rank-1.safetensors']
    assert not (host.layout(source)[3] / 'rank-1.safetensors').exists()


@pytest.mark.parametrize("headers, expected_delay", [({"Retry-After": "2"}, 2), ({"RateLimit": '"resolvers";r=0;t=79'}, 79)])
def test_hf_rate_limit_waits_then_retries(tmp_path, monkeypatch, headers, expected_delay):
    from urllib.error import HTTPError

    item = settings(tmp_path, "https://example.invalid")
    attempts, sleeps, events = [], [], []
    response = object()

    class Opener:
        def open(self, request, timeout):
            attempts.append(request.full_url)
            if len(attempts) == 1:
                raise HTTPError(request.full_url, 429, "fixture", headers, None)
            return response

    monkeypatch.setattr(host, "build_opener", lambda *args: Opener())
    monkeypatch.setattr(host.time, "sleep", sleeps.append)
    monkeypatch.setattr(host, "progress", lambda stage, **kw: events.append((stage, kw)))
    assert host.request(item, "weights.bin") is response
    assert len(attempts) == 2 and sleeps == [expected_delay]
    assert events[0][0] == "rate_limit" and f"in {expected_delay}s" in events[0][1]["message"]


def test_repository_catalog_uses_pinned_revision_and_lfs_or_git_identity(tmp_path, monkeypatch):
    from io import BytesIO

    item = settings(tmp_path, "https://example.invalid")
    value = {"sha": item["revision"], "siblings": [
        {"rfilename": "large.bin", "size": 12, "blobId": "b" * 40, "lfs": {"sha256": "c" * 64}},
        {"rfilename": "small.json", "size": 2, "blobId": "d" * 40},
        {"rfilename": "missing-size", "blobId": "e" * 40},
    ]}
    urls = []

    class Opener:
        def open(self, request, timeout):
            urls.append(request.full_url)
            return BytesIO(json.dumps(value).encode())

    monkeypatch.setattr(host, "build_opener", lambda *args: Opener())
    assert host.repository_identities(item) == {
        "large.bin": {"etag": "c" * 64, "size": 12}, "small.json": {"etag": "d" * 40, "size": 2}}
    assert urls == [f"https://example.invalid/api/models/org/core/revision/{item['revision']}?blobs=true"]
    value["sha"] = "f" * 40
    with pytest.raises(RuntimeError, match="pinned revision"):
        host.repository_identities(item)


@pytest.mark.parametrize("catalog_available", [True, False])
def test_large_download_uses_one_catalog_instead_of_per_file_heads(tmp_path, hf_server, monkeypatch, catalog_available):
    endpoint, data, events = hf_server
    names = [f"weights/{i}.bin" for i in range(40)]
    for i, name in enumerate(names):
        data[name] = f"payload-{i}".encode()
    item = {**settings(tmp_path, endpoint), "files": names}
    calls = []

    def catalog(config):
        calls.append(config["revision"])
        if not catalog_available:
            raise host.HubFileNotFound("no catalog on mirror")
        return {name: {"etag": hashlib.sha256(data[name]).hexdigest(), "size": len(data[name])} for name in names}

    monkeypatch.setattr(host, "repository_identities", catalog)
    assert host.download(item) == {"missing": []}
    assert calls == [item["revision"]]
    assert sum(method == "HEAD" for method, *_ in events) == (0 if catalog_available else len(names))
    assert sum(method == "GET" for method, *_ in events) == len(names)
    for name in names:
        assert (host.layout(item)[3] / name).read_bytes() == data[name]
    events.clear()
    assert host.download(item) == {"missing": []}
    assert not events and len(calls) == 1


@pytest.mark.parametrize("failure", ["dns", "timeout", "reset"])
def test_transient_connection_failure_retries_without_leaking_url(tmp_path, monkeypatch, failure):
    import socket
    from urllib.error import URLError

    item = settings(tmp_path, "https://example.invalid")
    causes = {"dns": socket.gaierror(socket.EAI_AGAIN, "fixture"), "timeout": TimeoutError(),
              "reset": ConnectionResetError(104, "fixture")}
    attempts, sleeps, events = [], [], []
    response = object()

    class Opener:
        def open(self, request, timeout):
            attempts.append(request.full_url)
            if len(attempts) < 3:
                raise URLError(causes[failure])
            return response

    monkeypatch.setattr(host, "build_opener", lambda *args: Opener())
    monkeypatch.setattr(host.time, "sleep", sleeps.append)
    monkeypatch.setattr(host, "progress", lambda stage, **kw: events.append((stage, kw)))
    assert host.request(item, "weights.bin") is response
    assert sleeps == [2, 4] and len(attempts) == 3
    assert all(event[0] == "network_retry" for event in events)
    assert all(type(causes[failure]).__name__ in event[1]["message"] for event in events)


def test_connection_retry_exhaustion_and_safe_error_detail(tmp_path, monkeypatch):
    from urllib.error import URLError

    item = settings(tmp_path, "https://example.invalid")
    sleeps = []

    class Opener:
        def open(self, request, timeout):
            raise URLError(ConnectionRefusedError(111, "https://private.invalid/?token=private-marker"))

    monkeypatch.setattr(host, "build_opener", lambda *args: Opener())
    monkeypatch.setattr(host.time, "sleep", sleeps.append)
    with pytest.raises(host.NetworkFailure, match="ConnectionRefusedError.*errno 111") as exc:
        host.request(item, "weights.bin")
    assert "private-marker" not in str(exc.value) and sleeps == [2, 4]


def test_certificate_error_is_diagnostic_without_retries(tmp_path, monkeypatch):
    import ssl
    from urllib.error import URLError

    item = settings(tmp_path, "https://example.invalid")
    error = ssl.SSLCertVerificationError(1, "fixture")
    error.verify_code = 20

    class Opener:
        def open(self, request, timeout):
            raise URLError(error)

    monkeypatch.setattr(host, "build_opener", lambda *args: Opener())
    monkeypatch.setattr(host.time, "sleep", lambda delay: pytest.fail("certificate errors must not retry"))
    with pytest.raises(host.NetworkFailure, match="TLS certificate verification failed.*20"):
        host.request(item, "weights.bin")


@pytest.mark.parametrize("operation", ["plan", "verify", "accept"])
def test_explicit_deployment_reaches_native_helper_after_trust_argument(tmp_path, monkeypatch, operation):
    item = settings(tmp_path, "https://example.invalid")
    item.update(native=["native-helper"], deployment="gb10-tp1")
    calls = []
    def invoke(argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(returncode=0, stdout='{"deployment":"gb10-tp1"}', stderr="")
    monkeypatch.setattr(host.subprocess, "run", invoke)
    assert host.native(item, operation)["deployment"] == "gb10-tp1"
    argv = calls[0]
    assert argv[-2:] == ["--deployment", "gb10-tp1"]
    assert (argv[-3].endswith("/trust.toml")) == (operation == "accept")


def test_published_deployment_binds_cache_identity_and_serve_commands(self_recipe):
    base = dict(world=4, model="org/core", model_revision="a" * 40)
    resident = self_recipe(**base, flare={"download": {**DOWNLOAD, "deployment": "resident"}})
    pooled = self_recipe(**base, flare={"download": {**DOWNLOAD, "deployment": "pooled"}})
    assert source_key(resident, 4) != source_key(pooled, 4)
    runtime = FlareRuntime()
    for rank in range(4):
        argv = shlex.split(runtime.generate_node_command(resident, {}, "10.0.0.1", 4, rank))
        assert argv[argv.index("--deployment") + 1] == "resident"
        assert argv[3] == primary_path(resident, rank, 4)
    with pytest.raises(ValueError, match="flare.download.deployment"):
        runtime.generate_node_command(resident, {"deployment": "pooled"}, "10.0.0.1", 4, 0)
    from sparkrun.core.recipe import RecipeError
    with pytest.raises(RecipeError, match="deployment"):
        self_recipe(**base, flare={"download": {**DOWNLOAD, "deployment": ""}})
