"""Plugin host progress reaches the default CLI and bound API subscribers."""

import json
import logging
import sys

import pytest

from sparkrun.core.operation import OperationState, operation_scope
from sparkrun.plugins import get_feedback
from sparkrun.transports.session import SshHostSession
from sparkrun_flare.feedback import host_command


def test_host_progress_is_visible_at_default_verbosity_and_structured(caplog):
    events = []
    script = """
import json,sys
print('SPARKRUN_FLARE_PROGRESS ' + json.dumps({'stage':'image_build','message':'Compiling Flare; log: /cache/build.log'}), file=sys.stderr, flush=True)
print('SPARKRUN_FLARE_PROGRESS ' + json.dumps({'stage':'download','file':'weights.bin','bytes':4,'total':8}), file=sys.stderr, flush=True)
print(json.dumps({'ok':True}))
"""
    session = SshHostSession()
    try:
        with caplog.at_level(25), operation_scope(state=OperationState(id="flare-feedback", events=events.append)):
            reporter = get_feedback("flare", logger=logging.getLogger("sparkrun_flare.feedback"))
            result = host_command(
                session, "localhost", [sys.executable, "-c", script], feedback=reporter, label="Preparing Flare image", timeout=10
            )
        assert result.returncode == 0 and json.loads(result.stdout) == {"ok": True}
        assert "Compiling Flare; log:" in caplog.text
        assert "50.0%" in caplog.text
        progress = [e for e in events if e.get("type") == "feedback"]
        assert progress and all(e["operation_id"] == "flare-feedback" for e in progress)
        assert all(e["host"] == "localhost" and e["parent_id"] == reporter.activity_id for e in progress)
        counter = next(e for e in progress if e.get("unit") == "bytes")
        assert (counter["current"], counter["total"], counter["total_kind"]) == (4, 8, "exact")
    finally:
        session.close()


def test_silent_build_heartbeat_uses_bound_public_reporter(monkeypatch, caplog):
    from sparkrun.plugins import FeedbackReporter

    original = FeedbackReporter.heartbeat
    monkeypatch.setattr(FeedbackReporter, "heartbeat", lambda self, label, **kw: original(self, label, interval=0.02))
    events = []
    session = SshHostSession()
    try:
        with caplog.at_level(25), operation_scope(state=OperationState(id="silent-build", events=events.append)):
            reporter = get_feedback("flare")
            result = host_command(
                session,
                "localhost",
                [sys.executable, "-c", "import time; time.sleep(0.12)"],
                feedback=reporter,
                label="Waiting for Flare compilation",
                timeout=10,
            )
        assert result.returncode == 0
        heartbeats = [event for event in events if event.get("stage") == "heartbeat"]
        assert heartbeats and all(event["operation_id"] == "silent-build" for event in heartbeats)
        assert "Waiting for Flare compilation" in caplog.text and "still running" in caplog.text
    finally:
        session.close()


def test_rank_progress_handles_parallel_files_cache_resume_and_hashing():
    from sparkrun_flare.feedback import _RankProgress

    rank = _RankProgress(
        {"cached": {"current": 100, "total": 100}, "resumed": {"current": 50, "total": 200}, "new": {"current": 0, "total": 300}}, "rank 0"
    )

    def report(stage, name, current, total):
        rank.update({"stage": stage, "file": name, "bytes": current, "total": total})
        return rank.fields({"rank": 0})[1]

    assert rank.fields({})[1]["current"] == 150
    assert report("downloading", "resumed", 80, 200)["current"] == 180
    fields = report("downloading", "new", 40, 300)
    assert fields["current"] == 220 and fields["total"] == 600
    assert fields["metrics"]["transferred_bytes"] == 70
    # Hash counters describe reads, never an additional network transfer.
    assert report("checking content hash", "resumed", 150, 200)["current"] == 220
    assert report("downloaded", "resumed", 200, 200)["current"] == 340
    fields = report("downloaded", "new", 300, 300)
    assert fields["current"] == 600 and fields["metrics"]["transferred_bytes"] == 450
    assert fields["stage"] == "verify_download" and fields["total_kind"] == "unknown"
    assert fields["metrics"]["completed_files"] == 1
    report("download complete", "resumed", 200, 200)
    fields = report("download complete", "new", 300, 300)
    assert fields["metrics"]["completed_files"] == 3
    assert fields["metrics"]["transferred_bytes"] == 450


def test_rank_progress_does_not_claim_known_total_for_unreachable_files():
    from sparkrun_flare.feedback import _RankProgress

    rank = _RankProgress({"cached": {"current": 100, "total": 100}, "missing": {"current": 0, "total": None}}, "rank 1")
    message, fields = rank.fields({})
    assert fields["total"] is None and fields["total_kind"] == "unknown"
    assert "%" not in message


@pytest.mark.parametrize("exit_code, status", [(0, "skipped"), (1, "failed")])
def test_rank_progress_finishes_missing_or_failed_download_without_success(exit_code, status):
    events = []
    script = (
        """
import json,sys
plan = {'stage':'download_plan', 'files':{'missing':{'current':0,'total':None}}}
print('SPARKRUN_FLARE_PROGRESS ' + json.dumps(plan), file=sys.stderr, flush=True)
print(json.dumps({'missing':['missing']}))
sys.exit(%d)
"""
        % exit_code
    )
    session = SshHostSession()
    try:
        with operation_scope(state=OperationState(events=events.append)):
            result = host_command(
                session, "localhost", [sys.executable, "-c", script], feedback=get_feedback("flare"), label="download", timeout=10
            )
        assert result.returncode == exit_code
        final = next(event for event in reversed(events) if event.get("stage") == "finish")
        assert final["status"] == status
    finally:
        session.close()
