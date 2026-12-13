"""FALCON submit gate and caller roles through the runner (spec 0004, AC-13).

The sandbox's workspace read is stubbed, so these run without Docker; the
real-Docker path is covered in ``test_falcon_sandbox.py``.
"""

from __future__ import annotations

import asyncio
import io
import tarfile
import time
from types import SimpleNamespace

import pytest

from eval_pipeline.agents import create_agent
from eval_pipeline.agents.execution.falcon_sandbox import FalconCaptureBlocked, FalconSandbox
from eval_pipeline.agents.mas.falcon import _EpisodeState
from eval_pipeline.agents.runtime.falcon import (
    SUBMIT_REMINDER,
    FalconLimits,
    RoundAllowance,
    ValidationEvent,
    parse_workspace_tar,
)


def tar_of(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for path, data in files.items():
            info = tarfile.TarInfo(path)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


INITIAL = tar_of({"pkg/a.py": b"x = 1\n"})
CHANGED = tar_of({"pkg/a.py": b"x = 2\n"})


def make_runner(tmp_path, *, current: bytes | None = CHANGED, remaining: float = 900.0):
    runner = create_agent("falcon_validation")
    sandbox = FalconSandbox("unused", "/testbed", episode_id="ep")

    async def read_workspace(*_a, **_k):
        if current is None:
            raise FalconCaptureBlocked("read failed")
        return current

    sandbox.read_workspace = read_workspace
    st = _EpisodeState(mode="validation", limits=FalconLimits(), sandbox=sandbox,
                       artifact_dir=tmp_path, deadline=time.monotonic() + remaining,
                       bash_timeout=60, max_observation_length=1000)
    st.initial = parse_workspace_tar(INITIAL)
    st.allowance = RoundAllowance(st.initial.repair_fingerprint)
    runner._falcon = st
    return runner, st


def submit_tool(runner):
    calls = []

    async def original(ctx, raw):
        calls.append(ctx.tool_call_id)
        return "SUBMITTED"

    tool = SimpleNamespace(name="submit", on_invoke_tool=original)
    runner._register_role_tools("orchestrator", [tool])
    return tool, calls


def result_for(call_id: str, output: str, name: str = "submit"):
    return SimpleNamespace(tool=SimpleNamespace(name=name), output=output,
                           run_item=SimpleNamespace(raw_item={"call_id": call_id}))


async def test_unvalidated_change_is_withheld_once_then_accepted(tmp_path):
    runner, st = make_runner(tmp_path)
    tool, calls = submit_tool(runner)
    orch = SimpleNamespace(tool_use_behavior={"stop_at_tool_names": ["submit"]})
    runner._configure_orchestrator(orch)

    first = await tool.on_invoke_tool(SimpleNamespace(tool_call_id="c1"), "{}")
    assert first == SUBMIT_REMINDER and calls == []
    verdict = orch.tool_use_behavior(None, [result_for("c1", first)])
    assert verdict.is_final_output is False

    second = await tool.on_invoke_tool(SimpleNamespace(tool_call_id="c2"), "{}")
    assert second == "SUBMITTED" and calls == ["c2"]
    verdict = orch.tool_use_behavior(None, [result_for("c2", second)])
    assert verdict.is_final_output is True and verdict.final_output == "SUBMITTED"

    assert [(g.decision, g.reason) for g in st.gate_decisions] == [
        ("withheld", "unvalidated_change"), ("allowed", "already_reminded"),
    ]
    meta = st.to_dict()
    assert meta["coverage"]["submits_withheld"] == 1
    assert meta["coverage"]["gate_decisions"] == {
        "allowed:already_reminded": 1, "withheld:unvalidated_change": 1,
    }
    assert meta["submit_reminder_digest"].startswith("sha256:")


async def test_validated_source_is_allowed_with_matched_id(tmp_path):
    runner, st = make_runner(tmp_path)
    ev = ValidationEvent("ep-v1", "ep", "t", "cmd", "", "reproduction", "BUG",
                         caller_role="issue_analyzer")
    ev.status = "completed"
    ev.repair_fingerprint = parse_workspace_tar(CHANGED).repair_fingerprint
    st.validations.append(ev)
    tool, calls = submit_tool(runner)
    assert await tool.on_invoke_tool(SimpleNamespace(tool_call_id="c1"), "{}") == "SUBMITTED"
    g = st.gate_decisions[0]
    assert (g.decision, g.reason, g.matched_validation_id) == ("allowed", "validated", "ep-v1")


@pytest.mark.parametrize("kwargs,decision,reason", [
    ({"current": INITIAL}, "allowed", "unchanged_from_initial"),
    ({"current": None}, "skipped", "read_failed"),
    ({"remaining": 60.0}, "skipped", "insufficient_time"),
])
async def test_gate_lets_submit_through(tmp_path, kwargs, decision, reason):
    runner, st = make_runner(tmp_path, **kwargs)
    tool, calls = submit_tool(runner)
    assert await tool.on_invoke_tool(SimpleNamespace(tool_call_id="c1"), "{}") == "SUBMITTED"
    assert (st.gate_decisions[0].decision, st.gate_decisions[0].reason) == (decision, reason)


def test_behavior_ends_on_any_other_submit_and_ignores_other_tools(tmp_path):
    runner, st = make_runner(tmp_path)
    orch = SimpleNamespace(tool_use_behavior=None)
    runner._configure_orchestrator(orch)
    assert orch.tool_use_behavior(None, [result_for("x", "out", name="bash")]).is_final_output is False
    assert orch.tool_use_behavior(None, [result_for("x", "done")]).is_final_output is True


def test_only_orchestrator_submit_is_gated(tmp_path):
    runner, _ = make_runner(tmp_path)

    async def original(ctx, raw):
        return "x"

    sub = SimpleNamespace(name="submit_subagent", on_invoke_tool=original)
    ia_submit = SimpleNamespace(name="submit", on_invoke_tool=original)
    runner._register_role_tools("issue_analyzer", [sub, ia_submit])
    assert sub.on_invoke_tool is original and ia_submit.on_invoke_tool is original


async def test_gate_waits_for_lock_without_deadlock(tmp_path):
    runner, st = make_runner(tmp_path)
    tool, _ = submit_tool(runner)
    await st.lock.acquire()
    task = asyncio.create_task(tool.on_invoke_tool(SimpleNamespace(tool_call_id="c1"), "{}"))
    await asyncio.sleep(0.05)
    assert not task.done()
    st.lock.release()
    assert await asyncio.wait_for(task, 2) == SUBMIT_REMINDER
    assert not st.lock.locked()


async def test_caller_role_recorded_and_counted(tmp_path):
    runner, st = make_runner(tmp_path)
    await runner._validate_patch("t1", "true", "tox", "", None, caller_role="issue_analyzer")
    await runner._validate_patch("t2", "true", "tox", "", None)
    roles = [(v.caller_role, v.status) for v in st.validations]
    assert roles == [("issue_analyzer", "rejected"), ("orchestrator", "rejected")]
    cov = st.to_dict()["coverage"]
    assert cov["validations_by_role"] == {"issue_analyzer": 1, "orchestrator": 1}
    assert cov["validations_by_role_status"] == {
        "issue_analyzer:rejected": 1, "orchestrator:rejected": 1,
    }


def test_instruction_digests_recorded_per_role(tmp_path):
    runner, st = make_runner(tmp_path)
    runner._orchestrator_system_suffix("/testbed")
    runner._issue_analyzer_system_suffix("/testbed")
    digests = st.to_dict()["instruction_digests"]
    assert set(digests) == {"orchestrator", "issue_analyzer"}
    assert digests["orchestrator"] != digests["issue_analyzer"]
