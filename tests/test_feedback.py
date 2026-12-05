"""Plugin host progress reaches the default CLI and bound API subscribers."""

import json
import logging
import sys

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
