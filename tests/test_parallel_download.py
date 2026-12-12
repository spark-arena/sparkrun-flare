"""Bounded per-rank transfers exercise real HTTP, shared blobs, and cancellation."""

from concurrent.futures import CancelledError, ThreadPoolExecutor
import fcntl
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from types import SimpleNamespace

import pytest

from sparkrun_flare import _download_host as host
from sparkrun_flare.download import call
from sparkrun.transports.session import SshHostSession
from test_download import DOWNLOAD, settings, self_recipe as self_recipe


@pytest.fixture
def parallel_hf():
    state = SimpleNamespace(
        files={f"layer-{i}": bytes([i]) * 16384 for i in range(8)},
        gate=None,
        lock=threading.Lock(),
        active=0,
        peak=0,
        gets=[],
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self, body):
            name = self.path.split("/", 5)[-1]
            data = state.files[name]
            start = int(self.headers.get("Range", "bytes=0-").removeprefix("bytes=").split("-")[0])
            self.send_response(206 if start else 200)
            self.send_header("ETag", '"' + hashlib.sha256(data).hexdigest() + '"')
            self.send_header("Content-Length", str(len(data) - start))
            if start:
                self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
            self.end_headers()
            if body:
                with state.lock:
                    state.gets.append((name, start))
                    state.active += 1
                    state.peak = max(state.peak, state.active)
                try:
                    if state.gate is not None:
                        state.gate.wait(timeout=5)
                    self.wfile.write(data[start:])
                finally:
                    with state.lock:
                        state.active -= 1

        def do_HEAD(self):
            self.respond(False)

        def do_GET(self):
            self.respond(True)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    state.endpoint = f"http://127.0.0.1:{server.server_port}"
    try:
        yield state
    finally:
        if state.gate is not None:
            state.gate.abort()
        server.shutdown()
        worker.join()
        server.server_close()


@pytest.mark.parametrize("workers", [None, 1, 2, 8])
def test_recipe_configures_per_rank_workers(self_recipe, workers):
    options = dict(DOWNLOAD)
    if workers is not None:
        options["max_workers"] = workers
    recipe = self_recipe(model="org/core", model_revision="a" * 40, flare={"download": options})
    assert recipe.plugin_item("flare")["download"]["max_workers"] == (4 if workers is None else workers)


@pytest.mark.parametrize("workers", [0, -1, True, 1.5, "bad"])
def test_recipe_rejects_invalid_worker_count(self_recipe, workers):
    from sparkrun.core.recipe import RecipeError

    with pytest.raises(RecipeError, match="max_workers"):
        self_recipe(model="org/core", model_revision="a" * 40, flare={"download": {**DOWNLOAD, "max_workers": workers}})


@pytest.mark.parametrize("workers, expected", [(None, 4), (1, 1), (2, 2)])
def test_http_transfers_overlap_within_worker_limit_and_resume(tmp_path, parallel_hf, workers, expected):
    item = settings(tmp_path, parallel_hf.endpoint)
    names = list(parallel_hf.files)
    if workers is not None:
        item["max_workers"] = workers
    info = host.identity(item, names[0])
    _, hub, _, rank = host.layout(item)
    partial = hub / "blobs" / (info["etag"] + ".incomplete")
    partial.parent.mkdir(parents=True, exist_ok=True)
    partial.write_bytes(parallel_hf.files[names[0]][:107])
    # A sequential downloader cannot pass a multi-party server-side GET barrier.
    parallel_hf.gate = threading.Barrier(expected)
    assert host.download({**item, "files": names}) == {"missing": []}
    assert parallel_hf.peak == expected
    assert (names[0], 107) in parallel_hf.gets
    for name in names:
        assert (rank / name).read_bytes() == parallel_hf.files[name]
    before = list(parallel_hf.gets)
    assert host.download({**item, "files": names, "offline": True}) == {"missing": []}
    assert parallel_hf.gets == before


def test_streamed_host_helper_runs_parallel_transfers(tmp_path, parallel_hf):
    item = settings(tmp_path, parallel_hf.endpoint)
    names = list(parallel_hf.files)[:4]
    parallel_hf.gate = threading.Barrier(4)
    session = SshHostSession()
    try:
        assert call(session, "localhost", "download", {**item, "files": names}, 20) == {"missing": []}
    finally:
        session.close()
    assert parallel_hf.peak == 4
    _, _, _, rank = host.layout(item)
    for name in names:
        assert (rank / name).read_bytes() == parallel_hf.files[name]


def test_concurrent_aliases_share_one_blob_transfer(tmp_path, parallel_hf):
    names = list(parallel_hf.files)[:4]
    for name in names[1:]:
        parallel_hf.files[name] = parallel_hf.files[names[0]]
    item = settings(tmp_path, parallel_hf.endpoint)
    assert host.download({**item, "files": names + names}) == {"missing": []}
    assert len(parallel_hf.gets) == 1
    _, _, _, rank = host.layout(item)
    assert len({(rank / name).stat().st_ino for name in names}) == 1


def test_network_failure_skips_queued_uncached_files_but_keeps_cached_files(tmp_path, parallel_hf, monkeypatch):
    item = settings(tmp_path, parallel_hf.endpoint)
    host.acquire(item, "layer-0")
    requested = []
    gate = threading.Barrier(2, timeout=5)

    def identity(config, name):
        requested.append(name)
        gate.wait()
        raise host.NetworkFailure("unreachable")

    monkeypatch.setattr(host, "identity", identity)
    names = ["missing-a", "missing-b", "layer-0", "missing-c"]
    assert host.download({**item, "files": names, "max_workers": 2}) == {"missing": ["missing-a", "missing-b", "missing-c"]}
    assert set(requested) == {"missing-a", "missing-b"}


def test_integrity_failure_cancels_other_workers_without_becoming_relay_missing(tmp_path, parallel_hf, monkeypatch):
    active = threading.Event()
    stopped = threading.Event()

    def acquire(config, name, *, cancelled):
        if name == "corrupt":
            assert active.wait(5)
            raise RuntimeError("HF file content hash mismatch")
        active.set()
        assert cancelled.wait(5), "integrity failure did not cancel active workers"
        stopped.set()
        raise CancelledError("cancelled")

    monkeypatch.setattr(host, "acquire", acquire)
    item = settings(tmp_path, parallel_hf.endpoint)
    for name in ("corrupt", "slow", "queued"):
        parallel_hf.files[name] = b"test weights"
    with pytest.raises(RuntimeError, match="content hash mismatch"):
        host.download({**item, "files": ["corrupt", "slow", "queued"], "max_workers": 2})
    assert stopped.is_set()


def test_cancelled_transfer_keeps_partial_blob_for_resume(tmp_path, parallel_hf, monkeypatch):
    item = settings(tmp_path, parallel_hf.endpoint)
    name = "layer-0"
    info = host.identity(item, name)
    _, hub, _, rank = host.layout(item)
    cancelled = threading.Event()
    original = host.progress

    def progress(stage, name=None, completed=0, total=None):
        original(stage, name, completed, total)
        if stage == "downloading" and completed:
            cancelled.set()

    monkeypatch.setattr(host, "CHUNK", 1024)
    monkeypatch.setattr(host, "progress", progress)
    with pytest.raises(CancelledError):
        host.acquire(item, name, cancelled=cancelled)
    partial = hub / "blobs" / (info["etag"] + ".incomplete")
    assert partial.stat().st_size == 1024
    assert not (hub / "blobs" / info["etag"]).exists()
    assert not (rank / name).exists()
    monkeypatch.setattr(host, "progress", original)
    assert host.download({**item, "files": [name]}) == {"missing": []}
    assert (name, 1024) in parallel_hf.gets
    assert (rank / name).read_bytes() == parallel_hf.files[name]


def test_cancelled_worker_stops_waiting_for_shared_blob_lock(tmp_path, parallel_hf, monkeypatch):
    item = settings(tmp_path, parallel_hf.endpoint)
    name = "layer-0"
    info = host.identity(item, name)
    _, hub, _, _ = host.layout(item)
    blobs = hub / "blobs"
    blobs.mkdir(parents=True, exist_ok=True)
    cancelled = threading.Event()
    waiting = threading.Event()
    original = host.lock_blob

    def lock_blob(lock, event):
        waiting.set()
        return original(lock, event)

    monkeypatch.setattr(host, "lock_blob", lock_blob)
    with (blobs / (info["etag"] + ".lock")).open("a") as lock, ThreadPoolExecutor(max_workers=1) as pool:
        fcntl.flock(lock, fcntl.LOCK_EX)
        future = pool.submit(host.acquire, item, name, cancelled=cancelled)
        try:
            assert waiting.wait(5)
            cancelled.set()
            with pytest.raises(CancelledError):
                future.result(timeout=2)
            assert not parallel_hf.gets
        finally:
            cancelled.set()
            fcntl.flock(lock, fcntl.LOCK_UN)


def test_parallel_progress_records_remain_valid_json(capsys):
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda n: host.progress("downloading", f"file-{n}", n, 100), range(100)))
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == 100
    events = [json.loads(line.removeprefix("SPARKRUN_FLARE_PROGRESS ")) for line in lines]
    assert {event["file"] for event in events} == {f"file-{n}" for n in range(100)}


def test_rank_plan_precedes_transfers_and_cached_files_need_no_head(tmp_path, parallel_hf, monkeypatch):
    item = settings(tmp_path, parallel_hf.endpoint)
    host.acquire(item, "layer-0")
    original = host.progress
    plans = []

    def progress(stage, name=None, completed=0, total=None, **fields):
        if stage == "download_plan":
            assert parallel_hf.gets == [("layer-0", 0)]
            plans.append(fields["files"])
        original(stage, name, completed, total, **fields)

    monkeypatch.setattr(host, "progress", progress)
    assert host.download({**item, "files": list(parallel_hf.files)}) == {"missing": []}
    assert len(plans) == 1
    assert plans[0]["layer-0"] == {"current": 16384, "total": 16384}
    assert sum(row["total"] for row in plans[0].values()) == 8 * 16384
