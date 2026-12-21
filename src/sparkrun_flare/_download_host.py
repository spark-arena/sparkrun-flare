"""Host-local HF cache downloads and bounded file relay for signed rank closures."""

from __future__ import annotations

from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
import fcntl
import hashlib
from http.client import IncompleteRead
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import socket
import ssl
import stat
import subprocess
import sys
import tempfile
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

MOUNT = "/opt/sparkrun-flare/hf"
CHUNK = 4 * 1024 * 1024
_PROGRESS_LOCK = threading.Lock()


def progress(stage, name=None, completed=0, total=None, **fields):
    with _PROGRESS_LOCK:
        print(
            "SPARKRUN_FLARE_PROGRESS " + json.dumps({"stage": stage, "file": name, "bytes": completed, "total": total, **fields}),
            file=sys.stderr,
            flush=True,
        )


class NetworkFailure(RuntimeError):
    pass


class HubFileNotFound(RuntimeError):
    pass


class Redirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        result = super().redirect_request(req, fp, code, msg, headers, newurl)
        if result is not None and urlsplit(req.full_url).netloc != urlsplit(newurl).netloc:
            result.remove_header("Authorization")
        return result


class NoRedirect(Redirect):
    def redirect_request(self, *args):
        return None


def relative(name):
    path = PurePosixPath(name)
    if not name or path.is_absolute() or any(part in ("", ".", "..") for part in name.split("/")) or "\\" in name:
        raise ValueError("unsafe HF file path")
    return str(path)


def layout(settings):
    home = Path(settings["cache_home"])
    if not home.is_absolute():
        raise ValueError("model cache must be an absolute host path")
    root = home / "flare"
    hub = home / "hub" / ("models--" + settings["model"].replace("/", "--"))
    snapshot = hub / "snapshots" / settings["revision"]
    rank = root / "sources" / settings["key"] / ("rank-" + str(settings["rank"]))
    return root, hub, snapshot, rank


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            os.fchmod(stream.fileno(), 0o600)
            stream.write(data)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def profile(settings, value):
    if not isinstance(value, list):
        raise ValueError("invalid publisher profile")
    matches = [
        row
        for row in value
        if row.get("namespace") == settings["publisher_namespace"]
        and row.get("development") is False
        and hashlib.sha256(bytes(row.get("public_key", []))).hexdigest() == settings["publisher_fingerprint"]
    ]
    if len(matches) != 1:
        raise ValueError("publisher profile does not match the recipe's expected production signing key")
    return matches


def setup(settings):
    root, _, snapshot, rank = layout(settings)
    root.mkdir(parents=True, exist_ok=True)
    if root.is_symlink() or root.stat().st_uid != os.getuid():
        raise RuntimeError("Flare model cache must be owned by the host user and cannot be a symlink")
    for directory in (root / "private", root / "publishers", root / "cores", rank, snapshot):
        directory.mkdir(parents=True, exist_ok=True)
    (root / "private").chmod(0o700)
    token = settings.get("token") or ""
    if any(char in token for char in "\n\r\x00"):
        raise ValueError("HF token contains a control character")
    atomic(root / "private" / (settings["operation"] + ".token"), token.encode())
    config = '[paths]\ncore_cache = "' + MOUNT + '/flare/cores"\nhub_cache = "' + MOUNT + '/hub"\n'
    atomic(root / "config.toml", config.encode())
    if settings.get("profile") is not None:
        atomic(
            root / "publishers" / (settings["publisher_fingerprint"] + ".json"), json.dumps(profile(settings, settings["profile"])).encode()
        )
    return {"root": str(root), "rank": str(rank)}


def scrub(settings):
    root, _, _, _ = layout(settings)
    (root / "private" / (settings["operation"] + ".token")).unlink(missing_ok=True)


def network_reason(error):
    """Describe connection failures without echoing signed URLs or credentials."""
    cause = error.reason if isinstance(error, URLError) else error
    if isinstance(cause, socket.gaierror):
        return "DNS lookup failed (" + type(cause).__name__ + ", errno " + str(cause.errno) + ")"
    if isinstance(cause, ssl.SSLCertVerificationError):
        return "TLS certificate verification failed (code " + str(cause.verify_code) + ")"
    if isinstance(cause, OSError) and isinstance(cause.errno, int):
        return type(cause).__name__ + " (errno " + str(cause.errno) + ": " + os.strerror(cause.errno) + ")"
    return type(cause).__name__


def request(settings, name, *, method="GET", offset=0, metadata=False, catalog=False):
    root, _, _, _ = layout(settings)
    token = (root / "private" / (settings["operation"] + ".token")).read_text()
    endpoint = settings.get("endpoint", "https://huggingface.co").rstrip("/")
    if catalog:
        url = endpoint + "/api/models/" + settings["model"] + "/revision/" + quote(settings["revision"], safe="") + "?blobs=true"
    else:
        url = endpoint + "/" + settings["model"] + "/resolve/" + settings["revision"] + "/" + quote(relative(name), safe="/")
    headers = {"User-Agent": "sparkrun-flare", "Accept-Encoding": "identity"}
    if token:
        headers["Authorization"] = "Bearer " + token
    if offset:
        headers["Range"] = f"bytes={offset}-"
    opener = build_opener(NoRedirect() if metadata else Redirect())
    connection_attempts = 0
    for attempt in range(6):
        try:
            return opener.open(Request(url, headers=headers, method=method), timeout=30)
        except HTTPError as error:
            if metadata and error.code in (301, 302, 303, 307, 308):
                return error
            if error.code == 429:
                if attempt == 5:
                    raise RuntimeError(f"HF rate-limit retries exhausted for {name}") from None
                try:
                    delay = int(float(error.headers.get("Retry-After", "")))
                except (ValueError, OverflowError):
                    reset = re.search(r"(?:^|;)t=(\d+)", error.headers.get("RateLimit", ""))
                    delay = int(reset.group(1)) if reset else 5 * 2**attempt
                delay = max(1, min(300, delay))
                progress("rate_limit", message=f"HF rate limited; retrying {name} in {delay}s")
                error.close()
                time.sleep(delay)
                continue
            if error.code == 404:
                raise HubFileNotFound(f"HF HTTP 404 for {name}") from None
            if error.code in (401, 403):
                raise RuntimeError(f"HF authorization denied: HTTP {error.code} for {name}") from None
            if error.code == 408 or error.code >= 500:
                raise NetworkFailure(f"HF HTTP {error.code} for {name}") from None
            raise RuntimeError(f"HF HTTP {error.code} for {name}") from None
        except (URLError, TimeoutError, ConnectionError, IncompleteRead) as error:
            reason = network_reason(error)
            connection_attempts += 1
            # Certificate errors require a configuration fix, not repeated requests.
            cause = error.reason if isinstance(error, URLError) else error
            if connection_attempts >= 3 or attempt == 5 or isinstance(cause, ssl.SSLCertVerificationError):
                raise NetworkFailure(f"HF is unreachable for {name}: {reason}") from None
            delay = connection_attempts * 2
            progress("network_retry", message=f"HF connection failed for {name}: {reason}; retrying in {delay}s")
            time.sleep(delay)


def repository_identities(settings):
    """Get pinned identities in one request instead of a HEAD for every rank file."""
    with request(settings, "repository metadata", catalog=True) as response:
        data = response.read(64 * 1024 * 1024 + 1)
    if len(data) > 64 * 1024 * 1024:
        raise RuntimeError("HF repository metadata exceeds the planning limit")
    value = json.loads(data)
    if value.get("sha") != settings["revision"] or not isinstance(value.get("siblings"), list):
        raise RuntimeError("HF repository metadata does not match the pinned revision")
    identities = {}
    for entry in value["siblings"]:
        name, size = entry.get("rfilename"), entry.get("size")
        lfs = entry.get("lfs") or {}
        etag = lfs.get("sha256") or entry.get("blobId")
        if not isinstance(name, str) or type(size) is not int or size < 0 or not isinstance(etag, str):
            continue
        if len(etag) not in (40, 64) or not re.fullmatch("[0-9a-f]+", etag):
            continue
        identities[relative(name)] = {"etag": etag, "size": size}
    return identities


def identity(settings, name):
    with request(settings, name, method="HEAD", metadata=True) as response:
        headers = response.headers
        etag = (headers.get("X-Linked-Etag") or headers.get("ETag") or "").strip('"')
        size = int(headers.get("X-Linked-Size") or headers.get("Content-Length") or -1)
    if len(etag) not in (40, 64) or any(c not in "0123456789abcdef" for c in etag) or size < 0:
        raise RuntimeError("HF file has no valid content identity: " + name)
    return {"etag": etag, "size": size}


def check_cancelled(cancelled):
    if cancelled is not None and cancelled.is_set():
        raise CancelledError("rank download cancelled")


def lock_blob(lock, cancelled):
    if cancelled is None:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return
    while True:
        check_cancelled(cancelled)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            cancelled.wait(0.1)


def verify_blob(path, info, name=None, *, cancelled=None):
    if path.stat().st_size != info["size"]:
        raise RuntimeError("HF file length mismatch")
    digest = hashlib.sha256() if len(info["etag"]) == 64 else hashlib.sha1()
    if len(info["etag"]) == 40:
        digest.update(f"blob {info['size']}\x00".encode())
    with path.open("rb") as source:
        completed, reported = 0, 0.0
        while chunk := source.read(CHUNK):
            check_cancelled(cancelled)
            digest.update(chunk)
            completed += len(chunk)
            if name and time.monotonic() - reported >= 5:
                progress("checking content hash", name, completed, info["size"])
                reported = time.monotonic()
    if digest.hexdigest() != info["etag"]:
        raise RuntimeError("HF file content hash mismatch")


def link_snapshot(settings, name, blob):
    _, _, snapshot, rank = layout(settings)
    target = snapshot / relative(name)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        try:
            target.symlink_to(os.path.relpath(blob, target.parent))
        except FileExistsError:
            pass
    destination = rank / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        try:
            os.link(blob, destination)
        except FileExistsError:
            pass
    return destination


def cached(settings, name):
    _, _, snapshot, rank = layout(settings)
    destination = rank / relative(name)
    if destination.is_file() and not destination.is_symlink():
        return destination
    candidate = snapshot / name
    if candidate.is_file():
        return link_snapshot(settings, name, candidate.resolve())
    return None


def acquire(settings, name, *, cancelled=None):
    check_cancelled(cancelled)
    present = cached(settings, name)
    if present:
        progress("cached", name, present.stat().st_size, present.stat().st_size)
        return present
    if settings.get("offline"):
        raise RuntimeError("offline: rank payload is not cached: " + name)
    info = settings.get("_identities", {}).get(name) or identity(settings, name)
    progress("waiting for cache lock", name, 0, info["size"])
    _, hub, _, _ = layout(settings)
    blobs = hub / "blobs"
    blobs.mkdir(parents=True, exist_ok=True)
    blob = blobs / info["etag"]
    with (blobs / (info["etag"] + ".lock")).open("a") as lock:
        lock_blob(lock, cancelled)
        if not blob.exists():
            partial = blobs / (info["etag"] + ".incomplete")
            offset = partial.stat().st_size if partial.exists() else 0
            if offset > info["size"]:
                offset = 0
            if offset != info["size"]:
                try:
                    with request(settings, name, offset=offset) as response:
                        resumed = (
                            offset and response.status == 206 and response.headers.get("Content-Range", "").startswith(f"bytes {offset}-")
                        )
                        with partial.open("ab" if resumed else "wb") as target:
                            completed, reported = (offset if resumed else 0), 0.0
                            progress("downloading", name, completed, info["size"])
                            while chunk := response.read(CHUNK):
                                check_cancelled(cancelled)
                                target.write(chunk)
                                completed += len(chunk)
                                if time.monotonic() - reported >= 5:
                                    progress("downloading", name, completed, info["size"])
                                    reported = time.monotonic()
                except (URLError, TimeoutError, ConnectionError, IncompleteRead) as error:
                    raise NetworkFailure(f"HF transfer interrupted for {name}: {network_reason(error)}") from None
            progress("downloaded", name, info["size"], info["size"])
            verify_blob(partial, info, name, cancelled=cancelled)
            check_cancelled(cancelled)
            os.replace(partial, blob)
        else:
            verify_blob(blob, info, name, cancelled=cancelled)
    check_cancelled(cancelled)
    progress("download complete", name, info["size"], info["size"])
    return link_snapshot(settings, name, blob)


def native(settings, operation, rank=None):
    progress("native " + operation)
    root, _, _, directory = layout(settings)
    primary = directory / "model.safetensors"
    pub = root / "publishers" / (settings["publisher_fingerprint"] + ".json")

    def convert(path):
        return MOUNT + "/" + str(path.relative_to(Path(settings["cache_home"])))

    argv = [
        *settings["native"],
        operation,
        convert(primary),
        convert(pub),
        str(settings["world"]),
        str(settings["rank"] if rank is None else rank),
    ]
    if operation == "accept":
        argv.append(convert(root / "trust.toml"))
    if settings.get("deployment") is not None:
        argv.extend(["--deployment", settings["deployment"]])
    result = subprocess.run(argv, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if result.returncode:
        raise RuntimeError("native core verification failed: " + result.stderr[-8192:])
    progress("native " + operation + " complete")
    return json.loads(result.stdout)


def verification_image(settings):
    image = settings["native"][-1]
    result = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", image],
                            capture_output=True, text=True, stdin=subprocess.DEVNULL)
    identity = result.stdout.strip()
    if result.returncode or not re.fullmatch(r"sha256:[0-9a-f]{64}", identity):
        raise RuntimeError("cannot resolve native verification image identity: " + result.stderr[-4096:])
    return identity


def verification_files(settings, plan):
    _, _, _, directory = layout(settings)
    result = {}
    for name in sorted({"model.safetensors", *plan["files"]}):
        info = (directory / relative(name)).lstat()
        if not stat.S_ISREG(info.st_mode):
            raise RuntimeError("native verification requires a regular rank file: " + name)
        result[name] = [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]
    return result


def verification_receipt(path):
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077 or info.st_size > 4 * 1024 * 1024:
            return None
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def verify(settings):
    """Reuse a full verification only while the signed selection and local files match."""
    root, _, _, _ = layout(settings)
    image = verification_image(settings)
    # Pin the verifier itself, including explicitly supplied mutable image tags.
    settings = {**settings, "native": [*settings["native"][:-1], image]}
    path = root / "private" / "verification" / settings["key"] / f"tp{settings['world']}-rank{settings['rank']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    progress("waiting for native verification cache lock")
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # Metadata authentication remains cheap and runs even on a cache hit.
        plan = native(settings, "plan")
        pub = root / "publishers" / (settings["publisher_fingerprint"] + ".json")
        context = {"format": 1, "profile_sha256": hashlib.sha256(pub.read_bytes()).hexdigest(),
                   **{key: settings[key] for key in ("model", "revision", "world", "rank", "publisher_namespace", "publisher_fingerprint")}}
        before = verification_files(settings, plan)
        selection = {key: plan[key] for key in ("core_id", "envelope_sha256", "rank", "tensor_parallel")}
        selection["files"] = sorted(set(plan["files"]))
        receipt = {"context": context, "selection": selection, "files": before}
        if verification_receipt(path) == receipt:
            progress("native verify reused; signed core and rank files unchanged")
            return plan
        path.unlink(missing_ok=True)
        result = native(settings, "verify")
        if result != plan or verification_files(settings, plan) != before:
            raise RuntimeError("rank files or signed core changed during native verification")
        if hashlib.sha256(pub.read_bytes()).hexdigest() != context["profile_sha256"]:
            raise RuntimeError("publisher profile changed during native verification")
        atomic(path, json.dumps(receipt, sort_keys=True).encode())
        progress("native verification cached for unchanged rank files")
        return result


def metadata(settings):
    root, _, _, _ = layout(settings)
    primary = acquire(settings, "model.safetensors")
    del primary
    try:
        value = json.loads(acquire(settings, "publisher.json").read_text())
    except HubFileNotFound:
        # Hardware branches can contain only the core; the public signing profile
        # then lives on main. The recipe's fingerprint and namespace still pin
        # the key, and native planning verifies the core's signatures below.
        progress("publisher.json missing at pinned revision; checking main")
        with request({**settings, "revision": "main"}, "publisher.json") as response:
            value = json.load(response)
        selected = profile(settings, value)
        # Keep the validated profile with this rank for repeat and offline runs,
        # without attributing main's file to the pinned Hub commit snapshot.
        _, _, _, directory = layout(settings)
        atomic(directory / "publisher.json", json.dumps(selected).encode())
    else:
        selected = profile(settings, value)
    atomic(root / "publishers" / (settings["publisher_fingerprint"] + ".json"), json.dumps(selected).encode())
    plans = [native(settings, "plan", rank) for rank in range(settings["world"])]
    return {"plans": plans, "profile": selected}


def download(settings):
    names = tuple(dict.fromkeys(settings["files"]))
    workers = settings.get("max_workers", 4)
    if type(workers) is not int or workers < 1:
        raise ValueError("max_workers must be an integer >= 1")
    if not names:
        return {"missing": []}
    unreachable = threading.Event()
    cancelled = threading.Event()
    planned = {}

    def unavailable(error):
        if not unreachable.is_set():
            progress("network_unavailable", message="HF request unavailable; preserving cached files for relay: " + str(error))
        unreachable.set()

    def fetch(name):
        check_cancelled(cancelled)
        if unreachable.is_set() and not cached(settings, name):
            return False
        try:
            acquire(settings, name, cancelled=cancelled)
        except NetworkFailure as error:
            unavailable(error)
            return False
        return True

    def describe(name):
        check_cancelled(cancelled)
        present = cached(settings, name)
        if present:
            size = present.stat().st_size
            return name, None, {"total": size, "current": size}
        if settings.get("offline"):
            raise RuntimeError("offline: rank payload is not cached: " + name)
        if unreachable.is_set():
            return name, None, {"total": None, "current": 0}
        try:
            info = planned.get(name) or identity(settings, name)
        except NetworkFailure as error:
            unavailable(error)
            return name, None, {"total": None, "current": 0}
        _, hub, _, _ = layout(settings)
        blob = hub / "blobs" / info["etag"]
        partial = blob.with_name(blob.name + ".incomplete")
        try:
            current = info["size"] if blob.exists() else partial.stat().st_size
        except FileNotFoundError:
            # Another operation may finish/replace its partial during planning.
            current = 0
        if current > info["size"]:
            current = 0
        return name, info, {"total": info["size"], "current": current}

    missing = set()
    pool = ThreadPoolExecutor(max_workers=min(workers, len(names)))
    try:
        progress("planning download sizes")
        if len(names) >= 32 and not settings.get("offline") and any(not cached(settings, name) for name in names):
            try:
                planned = repository_identities(settings)
            except HubFileNotFound:
                pass  # Mirrors without the metadata API retain per-file HEAD planning.
            except NetworkFailure as error:
                unavailable(error)
        descriptions = list(pool.map(describe, names))
        settings = {**settings, "_identities": {name: info for name, info, _ in descriptions if info is not None}}
        progress("download_plan", files={name: counters for name, _, counters in descriptions})
        pending = {pool.submit(fetch, name): name for name in names}
        for future in as_completed(pending):
            if not future.result():
                missing.add(pending[future])
    finally:
        # Stop queued files and interrupt active transfers/hashing/lock waits on
        # integrity errors. Partial blobs remain available for a later resume.
        cancelled.set()
        pool.shutdown(wait=True, cancel_futures=True)
    return {"missing": [name for name in names if name in missing]}


def relay(settings):
    name = settings["file"]
    present = cached(settings, name)
    if present:
        size = present.stat().st_size
        digest = hashlib.sha256()
        with present.open("rb") as source:
            while chunk := source.read(CHUNK):
                digest.update(chunk)
        info = {"etag": digest.hexdigest(), "size": size}
        source = present.open("rb")
    else:
        if settings.get("offline"):
            raise RuntimeError("offline: relay source is not cached")
        info = identity(settings, name)
        source = request(settings, name)
    output = sys.stdout.buffer
    output.write((json.dumps(info) + "\n").encode())
    with source:
        shutil.copyfileobj(source, output, CHUNK)


def receive(settings):
    raw = sys.stdin.buffer.readline(4097)
    if len(raw) > 4096 or not raw.endswith(b"\n"):
        raise RuntimeError("invalid relay header")
    info = json.loads(raw)
    etag = info["etag"]
    if len(etag) not in (40, 64) or any(c not in "0123456789abcdef" for c in etag) or type(info["size"]) is not int or info["size"] < 0:
        raise RuntimeError("invalid relay identity")
    _, hub, _, _ = layout(settings)
    blobs = hub / "blobs"
    blobs.mkdir(parents=True, exist_ok=True)
    blob = blobs / etag
    with (blobs / (etag + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        fd, temporary = tempfile.mkstemp(dir=blobs)
        try:
            with os.fdopen(fd, "wb") as target:
                remaining = info["size"]
                while remaining:
                    chunk = sys.stdin.buffer.read(min(CHUNK, remaining))
                    if not chunk:
                        raise RuntimeError("relay ended before the complete file arrived")
                    target.write(chunk)
                    remaining -= len(chunk)
                if sys.stdin.buffer.read(1):
                    raise RuntimeError("relay exceeded the declared file length")
            verify_blob(Path(temporary), info)
            if not blob.exists():
                os.replace(temporary, blob)
            verify_blob(blob, info)
        finally:
            Path(temporary).unlink(missing_ok=True)
    link_snapshot(settings, settings["file"], blob)


def main():
    operation = sys.argv[1]
    if len(sys.argv) > 2:
        settings = json.loads(sys.argv[2])  # Compatibility with older finite callers.
    elif operation == "receive":
        raw = sys.stdin.buffer.readline(16 * 1024 * 1024 + 1)
        if len(raw) > 16 * 1024 * 1024 or not raw.endswith(b"\n"):
            raise ValueError("rank relay settings exceed the finite request limit")
        settings = json.loads(raw)
    else:
        settings = json.load(sys.stdin)
    operations = {
        "setup": setup,
        "metadata": metadata,
        "download": download,
        "verify": verify,
        "accept": lambda s: native(s, "accept"),
        "scrub": scrub,
        "relay": relay,
        "receive": receive,
    }
    result = operations[operation](settings)
    if result is not None:
        print(json.dumps(result))


if __name__ == "__main__":
    try:
        main()
    except HubFileNotFound as error:
        print("SPARKRUN_FLARE_UNAVAILABLE " + str(error), file=sys.stderr)
        sys.exit(1)
    except NetworkFailure as error:
        print("SPARKRUN_FLARE_NETWORK " + str(error), file=sys.stderr)
        sys.exit(1)
    except Exception as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
