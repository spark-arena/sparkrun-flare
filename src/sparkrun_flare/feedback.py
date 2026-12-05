"""Stream host-side status into Sparkrun's operation-bound feedback API."""

import json
import subprocess
import threading

from sparkrun.plugins import HostCommandResult


PREFIX = b"SPARKRUN_FLARE_PROGRESS "


def host_command(session, host, arguments, *, feedback, label, timeout, input_data=None, prefix=None, metrics=None):
    """Drain both pipes while a bound reporter delivers progress and heartbeats."""
    process = session.open_process(host, arguments)
    stdout, stderr = [], []
    activity = feedback.child(host=host)
    current_label = [label]

    def read_status():
        for line in process.stderr:
            if line.startswith(PREFIX):
                try:
                    event = json.loads(line[len(PREFIX) :])
                    stage = event["stage"]
                    message = event.get("message") or stage
                    if event.get("file"):
                        message += " " + event["file"]
                    fields = {"stage": stage, "status": "running", "metrics": metrics or {}}
                    if event.get("total") is not None:
                        done, total = event.get("bytes", 0), event["total"]
                        fields.update(current=done, total=total, total_kind="exact", unit="bytes")
                        message += " %.1f / %.1f GiB (%.1f%%)" % (done / 1024**3, total / 1024**3, 100 * done / total if total else 100)
                    current_label[0] = "%s: %s" % (prefix or host, message)
                    activity.progress(current_label[0], **fields)
                    continue
                except (ValueError, KeyError, TypeError):
                    pass
            stderr.append(line)

    readers = [
        threading.Thread(target=lambda: stdout.append(process.stdout.read()), daemon=True),
        threading.Thread(target=read_status, daemon=True),
    ]
    try:
        for reader in readers:
            reader.start()
        if input_data:
            process.stdin.write(input_data)
        process.stdin.close()
        activity.progress(label, stage="start", status="running")
        with activity.heartbeat(lambda: current_label[0], interval=10):
            try:
                code = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                activity.error(label + " timed out", stage="finish", status="failed")
                raise TimeoutError(f"{label} exceeded {timeout}s") from None
        for reader in readers:
            reader.join()
        activity.progress(label + (" complete" if not code else " failed"), stage="finish", status="succeeded" if not code else "failed")
        return HostCommandResult(host, code, b"".join(stdout), b"".join(stderr))
    finally:
        process.cancel()
        for reader in readers:
            if reader.ident is not None:
                reader.join(timeout=2)
        process.close()
