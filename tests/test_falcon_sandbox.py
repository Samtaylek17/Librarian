"""FALCON isolation against real Docker (spec 0004, AC-2, AC-5, AC-6, AC-12).

Runs ``validate_patch`` end to end through :class:`FalconMASRunner` with no
model: a SWE-bench task container is the candidate, and every check looks
at actual containers, images, and files. Skipped when Docker or the task
image is unavailable. Override the image with ``FALCON_TEST_IMAGE``.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import tempfile
import time
import uuid
from types import SimpleNamespace

import pytest

from eval_pipeline.agents import create_agent
from eval_pipeline.agents.execution.falcon_sandbox import LABEL_EPISODE
from eval_pipeline.agents.runtime.falcon import RoundAllowance
from eval_pipeline.utils.docker import DockerExecutor

IMAGE = os.environ.get(
    "FALCON_TEST_IMAGE", "swebench/sweb.eval.x86_64.sympy_1776_sympy-24213:latest",
)
ACTIVATE = "source /opt/miniconda3/bin/activate && conda activate testbed"


def _docker(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *args], capture_output=True, text=True, check=check, timeout=120)


def _image_available() -> bool:
    if not shutil.which("docker"):
        return False
    try:
        return _docker("image", "inspect", IMAGE, check=False).returncode == 0
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _image_available(), reason=f"Docker image {IMAGE} unavailable")

FAILING_TEST = """\
import unittest
from sympy import Integer

class T(unittest.TestCase):
    def test_add(self):
        self.assertEqual(Integer(1) + 1, 3)

if __name__ == "__main__":
    unittest.main()
"""


@pytest.fixture(autouse=True)
def capture_tmp(tmp_path, monkeypatch):
    """Capture directories go under the test's own folder: most tests here
    never reach the episode end that removes them."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))


@pytest.fixture
def container():
    name = f"falcon-test-main-{uuid.uuid4().hex[:8]}"
    _docker("run", "-d", "--name", name, "--network", "host", "-w", "/testbed",
            "--cpus", "2", "--memory", "4g", "--pids-limit", "2048",
            IMAGE, "sleep", "infinity")
    subprocess.run(["docker", "exec", "-i", name, "bash", "-c", "cat > /testbed/test_falcon_probe.py"],
                   input=FAILING_TEST, text=True, check=True)
    yield name
    _docker("rm", "-f", name, check=False)


def _runner(container: str, tmp_path, *, bash_timeout=120, limits=None, mode="falcon_validation"):
    runner = create_agent(mode, run_timeout=900, bash_timeout=bash_timeout,
                          falcon_limits=limits)
    runner.docker = DockerExecutor(container, "/testbed")
    runner._live_log_dir = str(tmp_path)
    runner._run_started = time.monotonic()
    runtime = SimpleNamespace(run_timeout=900, bash_timeout=bash_timeout, max_observation_length=30000)
    return runner, runtime


async def _prepared(container, tmp_path, **kw):
    runner, runtime = _runner(container, tmp_path, **kw)
    await runner._prepare_episode("/testbed", runtime, None)
    assert runner._falcon.initial is not None, runner._falcon.initial_error
    return runner


def _labeled(episode_id: str) -> list[str]:
    label = f"label={LABEL_EPISODE}={episode_id}"
    ps = _docker("ps", "-aq", "--filter", label).stdout.split()
    im = _docker("images", "-q", "--filter", label).stdout.split()
    return ps + im


def _assert_clean(runner, container):
    st = runner._falcon
    assert _labeled(st.episode_id) == []
    assert all(e.state == "removed" for e in st.sandbox.ledger.entries), st.sandbox.ledger.to_list()
    assert _docker("inspect", "-f", "{{.State.Paused}}", container).stdout.strip() == "false"


def _last(runner):
    return runner._falcon.validations[-1]


async def test_unittest_failure_on_initial_source_reserves_no_round(container, tmp_path):
    runner = await _prepared(container, tmp_path)
    out = await runner._validate_patch("c1", "python -m unittest test_falcon_probe", "unittest", ACTIVATE, None)
    ev = _last(runner)
    assert ev.status == "completed", out
    assert ev.classification["status"] == "failed"
    assert ev.classification["signature"] == [["FAIL", "test_falcon_probe.T.test_add"]]
    assert ev.trigger == {"eligible": False, "reason": "unchanged_from_initial_source", "round_number": None}
    assert "result: failed (unittest" in out
    assert ev.state == "resources_released" and ev.snapshot_id
    _assert_clean(runner, container)
    saved = json.loads((tmp_path / "falcon" / "falcon.json").read_text())
    assert saved["schema_version"] == 10 and saved["coverage"]["recognized_failures"] == 1


async def test_distinct_source_changes_reserve_at_most_two_rounds(container, tmp_path):
    runner = await _prepared(container, tmp_path)
    cmd = "python -m unittest test_falcon_probe"

    def edit(n: int) -> None:
        _docker("exec", container, "bash", "-c", f"echo '# falcon edit {n}' >> /testbed/sympy/__init__.py")

    edit(1)
    await runner._validate_patch("c1", cmd, "unittest", ACTIVATE, None)
    assert _last(runner).trigger["round_number"] == 1
    await runner._validate_patch("c2", cmd, "unittest", ACTIVATE, None)
    assert _last(runner).trigger["reason"] == "repeat_source_fingerprint"
    # A test-only change cannot buy a round.
    _docker("exec", container, "bash", "-c", "echo '# t' >> /testbed/test_falcon_probe.py")
    await runner._validate_patch("c3", cmd, "unittest", ACTIVATE, None)
    assert _last(runner).trigger["reason"] == "repeat_source_fingerprint"
    edit(2)
    await runner._validate_patch("c4", cmd, "unittest", ACTIVATE, None)
    assert _last(runner).trigger["round_number"] == 2
    edit(3)
    await runner._validate_patch("c5", cmd, "unittest", ACTIVATE, None)
    assert _last(runner).trigger["reason"] == "round_limit"
    rounds = runner._falcon.rounds
    assert [(r.round_number, r.state, r.terminal_reason) for r in rounds] == [
        (1, "declined", "validation_only_arm"), (2, "declined", "validation_only_arm"),
    ]
    _assert_clean(runner, container)


async def test_validation_writes_never_reach_candidate(container, tmp_path):
    runner = await _prepared(container, tmp_path)
    _docker("exec", container, "bash", "-c", "echo '# edit' >> /testbed/sympy/__init__.py")
    cmd = ("python -m unittest test_falcon_probe; rc=$?; "
           "echo leaked > /testbed/sympy/falcon_leak.py; exit $rc")
    await runner._validate_patch("c1", cmd, "unittest", ACTIVATE, None)
    ev = _last(runner)
    assert ev.classification["status"] == "failed"
    # The write happened in the clone, which changed classified source, so
    # this event cannot trigger a round.
    assert ev.clone_source_stable is False
    assert ev.trigger["reason"] == "clone_source_changed"
    assert _docker("exec", container, "test", "-e", "/testbed/sympy/falcon_leak.py", check=False).returncode == 1
    assert ev.candidate_stable is True
    _assert_clean(runner, container)


async def test_setup_exports_and_cwd_survive_to_command(container, tmp_path):
    runner = await _prepared(container, tmp_path)
    out = await runner._validate_patch(
        "c1", 'echo "VALUE=$FALCON_VALUE PWD=$PWD"; exit 3', "reproduction",
        "export FALCON_VALUE=42; cd /tmp", "VALUE=42 PWD=/tmp",
    )
    ev = _last(runner)
    assert ev.status == "completed", out
    assert ev.classification["status"] == "failed"
    assert ev.exit_status == 3 and ev.setup_status == 0
    _assert_clean(runner, container)


async def test_bash_session_state_is_not_inherited(container, tmp_path):
    runner = await _prepared(container, tmp_path)
    # Starts the runtime tmux shell in the candidate; an idle one is allowed.
    await runner.docker.exec_in_persistent_shell("export FALCON_SESSION=1")
    await runner._validate_patch("c1", 'echo "X=${FALCON_SESSION:-unset}"; exit 1', "reproduction", "", "X=unset")
    assert _last(runner).classification["status"] == "failed"
    _assert_clean(runner, container)


async def test_setup_failure_skips_command(container, tmp_path):
    runner = await _prepared(container, tmp_path)
    out = await runner._validate_patch("c1", "echo RAN; exit 1", "reproduction", "echo preparing; false", "RAN")
    ev = _last(runner)
    assert ev.status == "setup_failed" and ev.setup_status == 1
    assert "RAN" not in ev.output["stdout"]["stored"]
    assert "setup_failed" in out
    assert not ev.trigger["eligible"]
    _assert_clean(runner, container)


async def test_setup_exiting_the_shell_is_setup_failure(container, tmp_path):
    runner = await _prepared(container, tmp_path)
    await runner._validate_patch("c1", "echo RAN; exit 1", "reproduction", "exit 0", "RAN")
    ev = _last(runner)
    assert ev.status == "setup_failed" and ev.setup_status is None
    _assert_clean(runner, container)


async def test_descendants_are_blocked_and_terminated(container, tmp_path):
    runner = await _prepared(container, tmp_path)
    await runner._validate_patch("c1", "sleep 300 & echo BUG; exit 1", "reproduction", "", "BUG")
    ev = _last(runner)
    assert ev.status == "descendants"
    assert "sleep" in ev.error_reason
    assert not ev.trigger["eligible"]
    _assert_clean(runner, container)


async def test_command_timeout_removes_clone(container, tmp_path):
    runner = await _prepared(container, tmp_path, bash_timeout=30,
                             limits={"cleanup_reserve_seconds": 8.0})
    t0 = time.monotonic()
    await runner._validate_patch("c1", "sleep 200", "reproduction", "", "BUG")
    ev = _last(runner)
    assert ev.status == "timeout"
    assert time.monotonic() - t0 < 30 + 8 + 5
    assert not ev.trigger["eligible"]
    _assert_clean(runner, container)


async def test_setup_sublimit(container, tmp_path):
    runner = await _prepared(container, tmp_path, limits={"setup_seconds": 3.0})
    await runner._validate_patch("c1", "echo BUG; exit 1", "reproduction", "sleep 60", "BUG")
    assert _last(runner).status == "setup_timeout"
    _assert_clean(runner, container)


async def test_clone_has_no_network(container, tmp_path):
    runner = await _prepared(container, tmp_path)
    cmd = ("python -c \"import socket\n"
           "try:\n socket.create_connection(('1.1.1.1', 53), 3); print('NET_OPEN')\n"
           "except OSError: print('NET_BLOCKED'); raise SystemExit(1)\"")
    await runner._validate_patch("c1", cmd, "reproduction", ACTIVATE, "NET_BLOCKED")
    ev = _last(runner)
    assert ev.classification["status"] == "failed", ev.output
    _assert_clean(runner, container)


async def test_background_process_in_candidate_blocks_capture(container, tmp_path):
    runner = await _prepared(container, tmp_path)
    _docker("exec", "-d", container, "sleep", "300")
    await asyncio.sleep(0.5)
    out = await runner._validate_patch("c1", "echo BUG; exit 1", "reproduction", "", "BUG")
    ev = _last(runner)
    assert ev.status == "capture_blocked" and "background processes" in ev.error_reason
    assert "capture_blocked" in out
    _assert_clean(runner, container)


@pytest.mark.parametrize("kind,marker,reason", [
    ("tox", None, "unrecognized kind"),
    ("reproduction", None, "failure_marker"),
])
async def test_rejected_requests_touch_nothing(container, tmp_path, kind, marker, reason):
    runner = await _prepared(container, tmp_path)
    await runner._validate_patch("c1", "true", kind, "", marker)
    ev = _last(runner)
    assert ev.status == "rejected" and reason in ev.error_reason
    assert runner._falcon.sandbox.ledger.entries == []


async def test_cancellation_mid_validation_reconciles(container, tmp_path):
    runner = await _prepared(container, tmp_path)
    task = asyncio.create_task(
        runner._validate_patch("c1", "sleep 100", "reproduction", "", "BUG"))
    for _ in range(100):
        await asyncio.sleep(0.2)
        if any(e.kind == "container" and e.state == "acknowledged"
               for e in runner._falcon.sandbox.ledger.entries):
            break
    await asyncio.sleep(1.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    _assert_clean(runner, container)
    assert await runner._falcon.sandbox.reconcile_episode() == []


async def test_finish_episode_records_clean_ledger(container, tmp_path):
    runner = await _prepared(container, tmp_path)
    await runner._validate_patch("c1", "echo BUG; exit 1", "reproduction", "", "BUG")
    await runner._finish_episode()
    meta = runner._extra_raw_output()["falcon"]
    assert meta["quarantine"] is None and meta["cleanup_problems"] == []
    assert {e["state"] for e in meta["resource_ledger"]} == {"removed"}
    assert not getattr(runner, "_episode_window_invalid", None)


async def test_analyzer_and_orchestrator_share_round_allowance(container, tmp_path):
    runner = await _prepared(container, tmp_path)
    cmd = "python -m unittest test_falcon_probe"
    _docker("exec", container, "bash", "-c", "echo '# analyzer edit' >> /testbed/sympy/__init__.py")
    await runner._validate_patch("ia1", cmd, "unittest", ACTIVATE, None, caller_role="issue_analyzer")
    first = _last(runner)
    assert first.caller_role == "issue_analyzer" and first.trigger["round_number"] == 1
    await runner._validate_patch("o1", cmd, "unittest", ACTIVATE, None)
    second = _last(runner)
    assert second.caller_role == "orchestrator"
    assert second.trigger["reason"] == "repeat_source_fingerprint"
    _assert_clean(runner, container)


async def test_gate_against_real_workspace(container, tmp_path):
    from types import SimpleNamespace

    from eval_pipeline.agents.runtime.falcon import SUBMIT_REMINDER

    async def original(ctx, raw):
        return "SUBMITTED"

    runner = await _prepared(container, tmp_path)
    tool = SimpleNamespace(name="submit", on_invoke_tool=original)
    runner._register_role_tools("orchestrator", [tool])
    # Unchanged source: allowed.
    assert await tool.on_invoke_tool(SimpleNamespace(tool_call_id="s0"), "{}") == "SUBMITTED"
    # A committed source change is still a candidate change.
    _docker("exec", container, "bash", "-c",
            "cd /testbed && echo '# gate edit' >> sympy/__init__.py && "
            "git -c user.email=a@b -c user.name=t commit -qam edit")
    other = await _prepared(container, tmp_path / "fresh")
    other._falcon.initial = runner._falcon.initial
    other._falcon.allowance = runner._falcon.allowance
    tool2 = SimpleNamespace(name="submit", on_invoke_tool=original)
    other._register_role_tools("orchestrator", [tool2])
    assert await tool2.on_invoke_tool(SimpleNamespace(tool_call_id="s1"), "{}") == SUBMIT_REMINDER
    # After validating the current source in a fresh episode state, the gate allows.
    third = await _prepared(container, tmp_path / "third")
    third._falcon.initial = runner._falcon.initial
    third._falcon.allowance = RoundAllowance(runner._falcon.initial.repair_fingerprint)
    await third._validate_patch("v", "python -m unittest test_falcon_probe", "unittest", ACTIVATE, None)
    tool3 = SimpleNamespace(name="submit", on_invoke_tool=original)
    third._register_role_tools("orchestrator", [tool3])
    assert await tool3.on_invoke_tool(SimpleNamespace(tool_call_id="s2"), "{}") == "SUBMITTED"
    g = third._falcon.gate_decisions[-1]
    assert (g.reason, g.matched_validation_id) == ("validated", third._falcon.validations[-1].validation_id)
    assert [d.reason for d in runner._falcon.gate_decisions] == ["unchanged_from_initial"]
    _assert_clean(third, container)


# ── Clone environment parity (spec 0005) ─────────────────────────────────
TESTBED_PYTHON = "/opt/miniconda3/envs/testbed/bin/python"

# The smoke 3 reproduction (logs/falcon_smoke3), run before the fix with
# empty setup, where it died importing sympy under the base conda python.
SMOKE3_REPRODUCTION = '''python -c "
from sympy.physics import units
from sympy.physics.units.systems.si import SI

v1 = units.Quantity('v1')
SI.set_quantity_dimension(v1, units.velocity)
SI.set_quantity_scale_factor(v1, 2 * units.meter / units.second)

a1 = units.Quantity('a1')
SI.set_quantity_dimension(a1, units.acceleration)
SI.set_quantity_scale_factor(a1, -9.8 * units.meter / units.second**2)

t1 = units.Quantity('t1')
SI.set_quantity_dimension(t1, units.time)
SI.set_quantity_scale_factor(t1, 5 * units.second)

expr1 = a1*t1 + v1
result = SI._collect_factor_and_dimension(expr1)
print('Result:', result)
print('SUCCESS: equivalent dimensions detected correctly')
"'''


def _append_bashrc(container: str, text: str) -> None:
    subprocess.run(["docker", "exec", "-i", container, "bash", "-c", "cat >> /root/.bashrc"],
                   input=text, text=True, check=True)


async def test_environment_real_image_activates_testbed_and_smoke3_imports(container, tmp_path):
    runner = await _prepared(container, tmp_path)
    out = await runner._validate_patch("c1", SMOKE3_REPRODUCTION, "reproduction", "",
                                       "ValueError: Dimension")
    ev = _last(runner)
    assert ev.status == "completed", out
    env = ev.environment
    assert env["preamble_status"] == "ok"
    assert env["python_path"] == TESTBED_PYTHON
    assert env["conda_default_env"] == "testbed"
    assert env["home"] == "/root" and env["uid"] == 0
    assert env["startup_files"][1]["path"] == "/root/.bashrc"
    assert env["startup_files"][1]["status"] == 0
    text = ev.output["stdout"]["stored"] + ev.output["stderr"]["stored"]
    assert "ModuleNotFoundError" not in text and "depends on mpmath" not in text
    # It reached its own logic: the bug's ValueError (unpatched) or the result line.
    assert "ValueError: Dimension" in text or "Result:" in text
    assert out.splitlines()[-1] == f"environment: python={TESTBED_PYTHON}"
    _assert_clean(runner, container)


async def test_environment_failed_rc_on_real_image(container, tmp_path):
    runner = await _prepared(container, tmp_path)
    _append_bashrc(container, "echo rc-broke >&2\nreturn 3\n")
    out = await runner._validate_patch("c1", "echo RAN; exit 1", "reproduction", "touch /tmp/SETUP_RAN",
                                       "RAN")
    ev = _last(runner)
    assert ev.status == "environment_failed" and ev.error_reason == "startup_file_failed", out
    assert ev.output is None and ev.setup_status is None
    assert ev.environment["startup_files"][1]["status"] == 3
    assert "rc-broke" in ev.environment["preamble_log"]
    assert "infrastructure problem" in out and "RAN" not in out.split("startup log:")[0]
    assert not ev.trigger["eligible"] and runner._falcon.rounds == []
    assert runner._falcon.to_dict()["coverage"]["environment_failed"] == 1
    _assert_clean(runner, container)


async def test_environment_slow_rc_times_out_as_environment(container, tmp_path):
    runner = await _prepared(container, tmp_path, limits={"setup_seconds": 3.0})
    _append_bashrc(container, "sleep 60\n")
    t0 = time.monotonic()
    await runner._validate_patch("c1", "echo BUG; exit 1", "reproduction", "", "BUG")
    ev = _last(runner)
    assert ev.status == "environment_failed" and ev.error_reason == "timeout"
    assert ev.environment["preamble_status"] == "timeout"
    assert ev.environment["python_path"] is None
    assert time.monotonic() - t0 < 60
    _assert_clean(runner, container)


async def test_environment_fast_preamble_then_slow_setup_is_setup_timeout(container, tmp_path):
    runner = await _prepared(container, tmp_path, limits={"setup_seconds": 5.0})
    await runner._validate_patch("c1", "echo BUG; exit 1", "reproduction", "sleep 60", "BUG")
    ev = _last(runner)
    assert ev.status == "setup_timeout"
    assert ev.environment["preamble_status"] == "ok"
    assert ev.environment["python_path"] == TESTBED_PYTHON
    _assert_clean(runner, container)


# ── Diagnostic round on real Docker (spec 0004 build plan step 2) ────────
# The diagnostic model is scripted; reproduction and probes are real clones.
PROBE_SCRIPT = """\
import os
value = "yes" if os.environ.get("FALCON_PROBE") == "from_setup" else "no"
print("FALCON_OBSERVATION=" + '{"value": "%s", "evidence": "env=%s"}' % (value, os.environ.get("FALCON_PROBE")))
"""


def _graph(command: str, *, deps=("sympy/__init__.py",), instrumentation=None) -> dict:
    return {
        "decision": "graph",
        "hypotheses": [
            {"id": "h1", "explanation": "setup state reaches the probe", "predictions": {"p1": "yes"}},
            {"id": "h2", "explanation": "setup state is lost", "predictions": {"p1": "no"}},
        ],
        "root": ["p1"],
        "probes": [{
            "id": "p1", "command": command, "cost_family": "python_reproduction",
            "labels": ["yes", "no"], "branches": {"yes": [], "no": []},
            "dependencies": list(deps), "instrumentation": instrumentation or [],
        }],
    }


async def _graph_runner(container, tmp_path, graph: dict, **kw):
    runner, runtime = _runner(container, tmp_path, mode="falcon_graph", **kw)
    await runner._prepare_episode("/testbed", runtime, None)
    assert runner._falcon.initial is not None
    runner._instruction = "diagnose"
    calls = []

    async def generate(rnd, context, timeout):
        calls.append(rnd.round_id)
        rnd.generation = {"agent_id": f"issue_analyzer_diag_{rnd.round_id}", "seconds": 0.0, "error": None}
        return json.dumps(graph), None

    runner._generate = generate
    _docker("exec", container, "bash", "-c", "echo '# falcon round edit' >> /testbed/sympy/__init__.py")
    return runner, calls


async def _failing_validation(runner, setup="export FALCON_PROBE=from_setup"):
    return await runner._validate_patch("c1", "echo BUG; exit 1", "reproduction", setup, "BUG")


async def test_round_real_probe_gets_setup_exports_and_instrumentation(container, tmp_path):
    instrumentation = [
        {"op": "create_file", "path": "falcon_probe_check.py", "content": PROBE_SCRIPT},
        {"op": "replace_text", "path": "sympy/__init__.py", "old": "# falcon round edit",
         "new": "# falcon round edit (instrumented)"},
    ]
    runner, calls = await _graph_runner(
        container, tmp_path, _graph("python falcon_probe_check.py", instrumentation=instrumentation))
    out = await _failing_validation(runner)
    [rnd] = runner._falcon.rounds
    assert rnd.reproduction["same_signature"] is True, rnd.reproduction
    [res] = rnd.probe_results
    assert res["status"] == "observed" and res["observation"] == "yes", res
    assert res["evidence"] == "env=from_setup"
    assert res["environment"]["python_path"] == TESTBED_PYTHON
    assert (rnd.state, rnd.terminal_reason) == ("completed", "favored")
    assert rnd.surviving_hypotheses == ["h1"] and len(calls) == 1
    assert "h1: setup state reaches the probe" in out
    # Probe files never reach the candidate.
    assert _docker("exec", container, "test", "-e", "/testbed/falcon_probe_check.py", check=False).returncode == 1
    assert "(instrumented)" not in _docker("exec", container, "cat", "/testbed/sympy/__init__.py").stdout
    assert rnd.cleanup_outcome == "archive_removed"
    _assert_clean(runner, container)


async def test_round_real_dependency_changed_by_setup_is_inconclusive(container, tmp_path):
    # A setup edit to classified source would block the round (clone source
    # unstable), so setup edits a test file the probe depends on.
    runner, _ = await _graph_runner(container, tmp_path,
                                    _graph("echo unused  # FALCON_OBSERVATION=", deps=("test_falcon_probe.py",)))
    await _failing_validation(runner, setup="echo '# setup touched it' >> test_falcon_probe.py")
    [rnd] = runner._falcon.rounds
    [res] = rnd.probe_results
    assert res["status"] == "stale_dependency" and "after setup" in res["error_reason"], res
    assert (rnd.state, rnd.terminal_reason) == ("inconclusive", "unknown_observation")
    _assert_clean(runner, container)


async def test_round_real_probe_descendants_are_blocked(container, tmp_path):
    cmd = "sleep 300 & echo 'FALCON_OBSERVATION={\"value\": \"yes\", \"evidence\": \"bg\"}'"
    runner, _ = await _graph_runner(container, tmp_path, _graph(cmd))
    await _failing_validation(runner)
    [rnd] = runner._falcon.rounds
    [res] = rnd.probe_results
    assert res["status"] == "descendants" and res["observation"] is None
    assert rnd.state == "inconclusive" and rnd.surviving_hypotheses == ["h1", "h2"]
    _assert_clean(runner, container)


async def test_round_real_cancellation_during_probe_reconciles(container, tmp_path):
    runner, _ = await _graph_runner(container, tmp_path, _graph("sleep 100  # FALCON_OBSERVATION="))
    task = asyncio.create_task(_failing_validation(runner))
    for _ in range(300):
        await asyncio.sleep(0.2)
        if any(e.purpose == "probe" and e.state == "acknowledged"
               for e in runner._falcon.sandbox.ledger.entries):
            break
    await asyncio.sleep(1.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    [rnd] = runner._falcon.rounds
    assert (rnd.state, rnd.terminal_reason) == ("cancelled", "parent_cancelled")
    _assert_clean(runner, container)
    assert await runner._falcon.sandbox.reconcile_episode() == []
