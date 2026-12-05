"""Run generated teardown against a fake Docker CLI and probe real processes."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import pytest

from sparkrun_flare import FlareDockerExecutor
from sparkrun_flare._shutdown import PROBE


def container(name="job_node_0", *, rank=0, owner="sparkrun", runtime="flare", **extra):
    return {
        "Id": "id-" + name,
        "Name": "/" + name,
        "Config": {"Labels": {"sparkrun.distribution": owner, "sparkrun.runtime": runtime, "sparkrun.rank": str(rank)}},
        "State": {"Running": True},
        "alive": True,
        "ticks": 2,
        **extra,
    }


@pytest.fixture
def docker(tmp_path, monkeypatch):
    state = tmp_path / "state.json"
    binary = tmp_path / "docker"
    binary.write_text(f"""#!{sys.executable}
import json, os, sys
from pathlib import Path
path=Path(os.environ["FAKE_DOCKER_STATE"])
s=json.loads(path.read_text()); a=sys.argv[1:]; code=0; output=""
s["events"].append(a)
if s.get("unavailable"):
    print("daemon unavailable", file=sys.stderr); sys.exit(1)
rows=s["containers"]
if a[0]=="ps":
    output="\\n".join(row["Name"].lstrip("/") if "--format" in a else row["Id"] for row in rows)
elif a[0]=="inspect":
    row=next((r for r in rows if a[1] in (r["Id"],r["Name"].lstrip("/"))),None)
    code=0 if row else 1; output=json.dumps([row]) if row else ""
elif a[0]=="exec":
    row=next(r for r in rows if r["Id"]==a[1])
    if row.get("unsafe"): code=43
    elif a[-1]=="signal":
        s["signalled"]=True; code=42
    elif row["alive"] and (s.get("signalled") or row.get("natural")):
        row["ticks"]-=1
        row["alive"]=row["ticks"]>0
        code=42 if row["alive"] else 0
    else: code=42 if row["alive"] else 0
elif a[0]=="rm":
    row=next(r for r in rows if r["Id"]==a[-1])
    if row["alive"] or row.get("fail_remove"): code=9
    else: rows.remove(row)
else: code=2
path.write_text(json.dumps(s)); print(output); sys.exit(code)
""")
    binary.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("FAKE_DOCKER_STATE", str(state))

    def run(rows, *, timeout=3, unavailable=False, names=None):
        state.write_text(json.dumps({"containers": rows, "events": [], "unavailable": unavailable}))
        executor = FlareDockerExecutor()
        script = executor.teardown_script(names or [row["Name"].lstrip("/") for row in rows])
        # Exercise the exact serialized helper and payload; shorten only budget.
        script = script.replace("timeout=20", f"timeout={timeout}")
        result = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=10)
        return result, json.loads(state.read_text())

    return run


def test_signals_head_and_waits_for_every_peer_before_removal(docker):
    result, state = docker([container("job_node_1", rank=1), container()])
    assert result.returncode == 0, result.stderr
    assert "sparkrun_removed=2" in result.stdout
    assert not state["containers"]
    signals = [event[1] for event in state["events"] if event[0] == "exec" and event[-1] == "signal"]
    assert signals == ["id-job_node_0"]
    assert all(event[-1].startswith("id-") for event in state["events"] if event[0] == "rm")


def test_missing_container_is_idempotent_but_daemon_failure_is_not(docker):
    result, _ = docker([], names=["missing"])
    assert result.returncode == 0 and "sparkrun_removed=0" in result.stdout
    result, _ = docker([], unavailable=True, names=["missing"])
    assert result.returncode != 0 and "daemon unavailable" in result.stderr


@pytest.mark.parametrize(
    "row,match",
    [
        (container(owner="other"), "foreign"),
        (container(runtime="vllm"), "non-Flare"),
        (container(unsafe=True), "safely identify"),
        (container(alive=False, fail_remove=True), "removal failed"),
    ],
)
def test_unsafe_teardown_fails_and_retains_container(docker, row, match):
    result, state = docker([row])
    assert result.returncode != 0 and match in result.stderr
    assert state["containers"]
    assert "sparkrun_removed=" not in result.stdout


def test_peer_is_never_signalled_even_when_drain_times_out(docker):
    result, state = docker([container("job_node_1", rank=1)], timeout=1)
    assert result.returncode != 0 and "timed out" in result.stderr
    assert state["containers"]
    assert not any(event[0] == "rm" or (event[0] == "exec" and event[-1] == "signal") for event in state["events"])


def test_idle_and_exited_containers_can_be_cleaned(docker):
    result, _ = docker([container(alive=False)])
    assert result.returncode == 0 and "sparkrun_removed=1" in result.stdout
    result, _ = docker([container(alive=False, State={"Running": False})])
    assert result.returncode == 0


def start_process(tmp_path, *, handler=True):
    binary = tmp_path / "flare"
    shutil.copyfile("/bin/bash" if handler else "/bin/sleep", binary)
    binary.chmod(0o755)
    ready = tmp_path / "ready"
    drained = tmp_path / "drained"
    command = (
        [str(binary), "-c", f"trap 'sleep 0.1; touch {drained}; exit 0' TERM; touch {ready}; while :; do sleep 0.05; done"]
        if handler
        else [str(binary), "30"]
    )
    process = subprocess.Popen(command, start_new_session=True)
    if handler:
        deadline = time.monotonic() + 3
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert ready.exists()
    (tmp_path / "pid").write_text(str(process.pid) + "\n")
    stat = Path(f"/proc/{process.pid}/stat").read_text().rsplit(") ", 1)[1].split()
    (tmp_path / "started").write_text(stat[19] + "\n")
    return process, drained


def probe(tmp_path):
    script = PROBE.replace("/tmp/sparkrun_serve.pid", str(tmp_path / "pid")).replace("/tmp/sparkrun_flare.start", str(tmp_path / "started"))
    return subprocess.run(["bash", "-c", script, "probe", "signal"], capture_output=True, text=True, timeout=3)


def test_real_signal_probe_waits_for_handler_and_preserves_recycled_pid(tmp_path):
    process, _ = start_process(tmp_path, handler=False)
    try:
        assert probe(tmp_path).returncode == 45
        assert process.poll() is None
        (tmp_path / "started").write_text("0\n")
        assert probe(tmp_path).returncode == 43
        assert process.poll() is None
    finally:
        process.terminate()
        process.wait(timeout=3)


def test_real_signal_probe_invokes_registered_handler(tmp_path):
    process, drained = start_process(tmp_path)
    try:
        result = probe(tmp_path)
        assert result.returncode == 42, result.stderr
        assert process.wait(timeout=3) == 0
        assert drained.exists()
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


@pytest.mark.parametrize("detached", [True, False])
def test_launch_script_records_both_pid_and_start_time(tmp_path, detached):
    import base64
    import re

    executor = FlareDockerExecutor()
    script = executor.generate_exec_serve_script("test", "exec flare run /package/model.safetensors", detached=detached)
    payload = re.search(r"printf '%s' '([A-Za-z0-9+/=]+)'", script)[1]
    serve = base64.b64decode(payload).decode()
    assert '"$$" > /tmp/sparkrun_serve.pid' in serve
    assert '"${_flare_fields[19]}" > /tmp/sparkrun_flare.start' in serve
    assert serve.endswith("exec flare run /package/model.safetensors")
    result = subprocess.run(["bash", "-n"], input=serve, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("alive", [True, False])
def test_launch_probe_uses_bash_builtin_without_external_kill(tmp_path, monkeypatch, alive):
    binary = tmp_path / "docker"
    binary.write_text(f"""#!{sys.executable}
import subprocess, sys
args = sys.argv[1:]
assert args[:2] == ['exec', 'test-container']
if args[2] == 'kill': sys.exit(127)
sys.exit(subprocess.call(args[2:]))
""")
    binary.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    process = subprocess.Popen(["sleep", "30"])
    try:
        if not alive:
            process.terminate()
            process.wait(timeout=5)
        script = FlareDockerExecutor().generate_exec_serve_script("test-container", "exec flare --help")
        check = next(line for line in script.splitlines() if line.startswith('if [ -n "$SERVE_PID" ]'))
        result = subprocess.run(
            ["bash", "-c", check + "\nexit 1\nfi\nexit 0\n"],
            env={**os.environ, "SERVE_PID": str(process.pid)},
            capture_output=True,
            text=True,
        )
        assert result.returncode == (0 if alive else 1), result.stderr
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=5)
