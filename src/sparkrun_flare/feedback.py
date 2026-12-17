"""Stream host-side status into Sparkrun's operation-bound feedback API."""

import json
import subprocess
import threading

from sparkrun.plugins import HostCommandResult


PREFIX = b"SPARKRUN_FLARE_PROGRESS "


class _RankProgress:
    """Aggregate logical file positions; hashing never advances download bytes."""

    def __init__(self, files, label):
        self.files = {name: dict(values) for name, values in files.items()}
        self.label = label
        self.completed = {
            name for name, values in self.files.items() if values["total"] is not None and values["current"] == values["total"]
        }
        self.verifying = set()
        self.transferred = 0
        self.downloading = set()

    def update(self, event):
        name, stage = event.get("file"), event["stage"]
        if name not in self.files:
            return
        counters = self.files[name]
        if stage in {"downloading", "downloaded", "cached", "download complete"}:
            current = event.get("bytes", 0)
            if stage == "downloading":
                self.downloading.add(name)
                self.completed.discard(name)
            if name in self.downloading and stage in {"downloading", "downloaded", "download complete"}:
                self.transferred += max(0, current - counters["current"])
            counters.update(current=current, total=event.get("total"))
        if stage in {"downloaded", "checking content hash"}:
            self.verifying.add(name)
        if stage in {"cached", "download complete"}:
            self.completed.add(name)
            self.verifying.discard(name)
            self.downloading.discard(name)

    def fields(self, metrics):
        known = all(values["total"] is not None for values in self.files.values())
        current = sum(values["current"] for values in self.files.values())
        total = sum(values["total"] for values in self.files.values()) if known else None
        verifying = total is not None and current == total and bool(self.verifying)
        message = self.label + (": verifying downloaded files" if verifying else ": downloading")
        message += " %.2f / %s GiB" % (current / 2**30, "%.2f" % (total / 2**30) if total is not None else "?")
        if total:
            message += " (%.1f%%)" % (100 * current / total)
        return message, dict(
            stage="verify_download" if verifying else "download",
            current=current,
            total=None if verifying else total,
            total_kind="unknown" if verifying or total is None else "exact",
            unit="bytes",
            metrics={
                **(metrics or {}),
                "total_files": len(self.files),
                "completed_files": len(self.completed),
                "verifying_files": len(self.verifying),
                "transferred_bytes": self.transferred,
                "progress_label": self.label + (": verifying downloads" if verifying else ": downloading"),
            },
        )


def host_command(session, host, arguments, *, feedback, label, timeout, input_data=None, prefix=None, metrics=None):
    """Drain both pipes while a bound reporter delivers progress and heartbeats."""
    process = session.open_process(host, arguments)
    stdout, stderr = [], []
    activity = feedback.child(host=host)
    current_label = [label]
    aggregate = [None]

    def read_status():
        for line in process.stderr:
            if line.startswith(PREFIX):
                try:
                    event = json.loads(line[len(PREFIX) :])
                    stage = event["stage"]
                    if stage == "download_plan":
                        aggregate[0] = _RankProgress(event["files"], prefix or label)
                    if aggregate[0] is not None and stage not in {"rate_limit", "network_retry", "network_unavailable"}:
                        if event.get("file"):
                            activity.report(stage + " " + event["file"], level="debug", stage=stage)
                        aggregate[0].update(event)
                        message, fields = aggregate[0].fields(metrics)
                        current_label[0] = message
                        activity.progress(message, status="running", **fields)
                        continue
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
        finish_status = "succeeded" if not code else "failed"
        finish_message = label + (" complete" if not code else " failed")
        if aggregate[0] is not None and not code and len(aggregate[0].completed) < len(aggregate[0].files):
            finish_status = "skipped"
            finish_message = label + " incomplete; missing files require relay"
        activity.progress(finish_message, stage="finish", status=finish_status)
        return HostCommandResult(host, code, b"".join(stdout), b"".join(stderr))
    finally:
        process.cancel()
        for reader in readers:
            if reader.ident is not None:
                reader.join(timeout=2)
        process.close()
