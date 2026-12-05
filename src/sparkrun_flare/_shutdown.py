"""Standalone host helper, sent over SSH; depends only on Python's standard library."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time

# Flare replaces the tracked bash process with exec. Never signal a recycled
# PID, a peer, or an unrelated process. A live process with unknown identity is
# an error, not an excuse to remove its container.
PROBE = r"""
set -eu
file=/tmp/sparkrun_serve.pid
[ -f "$file" ] || exit 0
read -r pid < "$file"
case "$pid" in ''|*[!0-9]*) exit 43;; esac
[ "$pid" -gt 1 ] || exit 43
[ -d "/proc/$pid" ] || exit 0
read -r stat < "/proc/$pid/stat" || exit 43
stat=${stat##*) }
read -r -a fields <<< "$stat"
[ "${fields[0]}" != Z ] || exit 0
read -r started < /tmp/sparkrun_flare.start || exit 43
[ "$started" = "${fields[19]}" ] || exit 43
exe=$(readlink "/proc/$pid/exe") || exit 43
case "$exe" in */flare|*/flare\ \(deleted\)) ;; *) exit 43;; esac
if [ "$1" = signal ]; then
    # Flare installs its SIGTERM handler only after server startup. Sending
    # TERM earlier would bypass rank draining. Wait for the handler instead.
    caught=0
    while read -r key value rest; do
        if [ "$key" = SigCgt: ]; then caught=$value; break; fi
    done < "/proc/$pid/status"
    (( (16#$caught & 16384) != 0 )) || exit 45
    kill -TERM "$pid" || exit 43
fi
exit 42
"""


def teardown(names, owner, *, remove=True, timeout=20):
    deadline = time.monotonic() + timeout

    def docker(*args, check=True):
        result = subprocess.run(["docker", *args], capture_output=True, text=True, timeout=max(0.1, deadline - time.monotonic()))
        if check and result.returncode:
            raise RuntimeError(result.stderr.strip() or "docker operation failed")
        return result

    def census():
        return set(docker("ps", "-aq", "--no-trunc").stdout.split())

    ids = census()  # A failed daemon query must never mean 'nothing to stop'.
    targets = []
    for name in dict.fromkeys(names):
        result = docker("inspect", name, check=False)
        if result.returncode:
            # Distinguish absence from a lost daemon/permission error.
            rows = docker("ps", "-a", "--format", "{{.Names}}").stdout.splitlines()
            if name in rows:
                raise RuntimeError(f"cannot inspect {name}")
            continue
        (item,) = json.loads(result.stdout)
        if item["Id"] not in ids:
            raise RuntimeError(f"container changed during teardown: {name}")
        labels = item["Config"].get("Labels") or {}
        if labels.get("sparkrun.distribution") != owner or labels.get("sparkrun.runtime") != "flare":
            raise RuntimeError(f"refusing teardown of foreign or non-Flare container: {name}")
        rank = int(labels.get("sparkrun.rank", (re.search(r"_node_(\d+)(?:_flare)?$", name) or [None, "0"])[1]))
        targets.append((rank, item["Id"], name))
    pending = []
    removed = 0
    # Signal every rank zero before waiting, even if multiple solos share a host.
    for rank, identity, name in sorted(targets):
        if identity not in census():
            removed += 1
            continue
        (item,) = json.loads(docker("inspect", identity).stdout)
        if item["State"]["Running"]:
            result = docker("exec", identity, "bash", "-c", PROBE, "flare-shutdown", "signal" if rank == 0 else "wait", check=False)
            if result.returncode not in (0, 42, 45):
                if identity not in census():
                    removed += 1
                    continue
                raise RuntimeError(f"cannot safely identify serving process in {name}; container retained")
            pending.append((identity, name, result.returncode in (42, 45), result.returncode == 45))
        else:
            pending.append((identity, name, False, False))
    while pending:
        remaining = []
        for identity, name, alive, needs_signal in pending:
            if identity not in census():
                removed += 1
                continue
            if alive:
                result = docker("exec", identity, "bash", "-c", PROBE, "flare-shutdown", "signal" if needs_signal else "wait", check=False)
                if result.returncode in (42, 45):
                    remaining.append((identity, name, True, result.returncode == 45))
                    continue
                if result.returncode != 0:
                    # The watchdog may have exited between census and exec.
                    if identity not in census():
                        removed += 1
                        continue
                    (item,) = json.loads(docker("inspect", identity).stdout)
                    if item["State"]["Running"]:
                        raise RuntimeError(f"cannot confirm drain of {name}; container retained")
            # Only the inert container supervisor may be killed after Flare exits.
            if remove:
                result = docker("rm", "-f", identity, check=False)
                if result.returncode and identity in census():
                    raise RuntimeError(f"container removal failed: {name}")
            else:
                docker("stop", "--time", "1", identity)
            if remove and identity in census():
                raise RuntimeError(f"container removal failed: {name}")
            removed += 1
        pending = remaining
        if pending:
            if time.monotonic() >= deadline - 0.5:
                raise RuntimeError("Flare drain timed out; containers retained: " + ", ".join(name for _, name, _, _ in pending))
            time.sleep(0.1)
    print(f"sparkrun_removed={removed}")


if __name__ == "__main__":
    try:
        teardown(**json.loads(sys.argv[1]))
    except Exception as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
