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
        {"flare": {"download": DOWNLOAD, "prepare": {}}},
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
            name = self.path.split("/", 5)[-1]
            events.append((self.command, name, self.headers.get("Range")))
            if name not in files:
                self.send_error(404)
                return
            data = files[name]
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
        assert "TP2 rank 1: downloading rank-1.safetensors" in caplog.text
        assert "checking content hash rank-1.safetensors" in caplog.text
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
