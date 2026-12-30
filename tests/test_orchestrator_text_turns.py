"""Orchestrator turns without a tool call (spec 0012, AC-91 to AC-100, AC-104).

``Runner.run`` is replaced by a scripted fake, so the loop in
``safe_runner_run`` runs for real without a model or Docker. The FALCON gate
uses the stubbed workspace from ``test_falcon_gate``.
"""

from __future__ import annotations

import dataclasses
import inspect
from types import SimpleNamespace

import agents
import pytest
from agents.exceptions import MaxTurnsExceeded

from eval_pipeline.agents import AGENT_REGISTRY, create_agent
from eval_pipeline.agents.llm.vllm import VllmLLM
from eval_pipeline.agents.mas import boad_librarian
from eval_pipeline.agents.mas.boad_librarian import BOADLibrarianMASRunner
from eval_pipeline.agents.observability.call_log import LLMCallLog
from eval_pipeline.agents.observability.hooks import LAST_RESPONSE_META, LLMCallLogHooks
from eval_pipeline.agents.runtime.exceptions import StuckRollback
from eval_pipeline.agents.runtime.falcon import SCHEMA_VERSION, SUBMIT_REMINDER, ValidationEvent, parse_workspace_tar
from eval_pipeline.agents.runtime.safe_run import safe_runner_run
from eval_pipeline.agents.runtime.text_only_policy import (
    EPISODE_NUDGE_CAP,
    STREAK_LIMIT,
    STREAK_NUDGE_MESSAGE,
    NudgePolicy,
    StreakNudgePolicy,
)
from eval_pipeline.benchmarks import falcon_study

from test_falcon_gate import CHANGED, make_runner, submit_tool

FALCON_KEYS = ("falcon_validation", "falcon_prose", "falcon_graph", "falcon")


# ── scripted results ─────────────────────────────────────────────────────
class MessageOutputItem:
    def __init__(self, text="I will check related.py"):
        self.text = text

    def to_input_item(self):
        return {"role": "assistant", "content": self.text}


class ReasoningItem:
    def to_input_item(self):
        return {"type": "reasoning", "summary": []}


class ToolCallItem:
    def __init__(self, name="bash"):
        self.name = name

    def to_input_item(self):
        return {"type": "function_call", "name": self.name, "call_id": "c", "arguments": "{}"}


class ToolCallOutputItem:
    def to_input_item(self):
        return {"type": "function_call_output", "call_id": "c", "output": "ok"}


def resp(*kinds):
    return SimpleNamespace(output=[{"type": k} for k in kinds])


def text_end(tools_first=False, turns=1):
    items = ([ToolCallItem(), ToolCallOutputItem()] if tools_first else []) + [MessageOutputItem()]
    responses = [resp("function_call")] * (turns - 1) + [resp("message")]
    return {"items": items, "responses": responses}


def reasoning_end():
    return {"items": [ReasoningItem()], "responses": [resp("reasoning")]}


def empty_end(tools_first=False):
    items = [ToolCallItem(), ToolCallOutputItem()] if tools_first else []
    responses = ([resp("function_call")] if tools_first else []) + [resp()]
    return {"items": items, "responses": responses}


def submit_end(turns=1):
    return {"items": [ToolCallItem("submit"), ToolCallOutputItem()],
            "responses": [resp("message")] * (turns - 1) + [resp("function_call")]}


class FakeRunner:
    """Each ``Runner.run`` call takes the next scripted step. A step is a
    result spec, or an exception class with its turn count."""

    def __init__(self, steps):
        self.steps = list(steps)
        self.calls: list[dict] = []

    async def run(self, agent, input_data, **kwargs):
        step = self.steps.pop(0)
        self.calls.append({"input": input_data, "max_turns": kwargs.get("max_turns")})
        hooks = kwargs.get("hooks")
        turns = len(step["responses"]) if isinstance(step, dict) else step[1]
        for _ in range(turns):
            if hooks is not None:
                await hooks.on_llm_end(None, agent, None)
        if not isinstance(step, dict):
            raise step[0]
        return SimpleNamespace(input=input_data, new_items=step["items"],
                               raw_responses=step["responses"], final_output=None)

    def user_messages(self, i):
        data = self.calls[i]["input"]
        return [m["content"] for m in data if isinstance(m, dict) and m.get("role") == "user"]


@pytest.fixture
def fake(monkeypatch):
    def install(steps):
        runner = FakeRunner(steps)

        async def run(agent, input_data, **kwargs):
            return await runner.run(agent, input_data, **kwargs)

        monkeypatch.setattr(agents.Runner, "run", run)
        return runner
    return install


def rollback_step(turns):
    exc = StuckRollback("stuck", input_items=[{"role": "user", "content": "go"}],
                        rollback_turns=1, rollback_count=1)
    return (exc, turns)


# ── AC-91: the published loop is unchanged ───────────────────────────────
async def test_per_episode_ends_on_third_text_turn_and_empty_ends_at_once(fake):
    run = fake([text_end(), text_end(), text_end()])
    await safe_runner_run("orch", "go", text_only_policy=NudgePolicy(max_retries=2), max_turns=50)
    assert len(run.calls) == 3
    assert {c["max_turns"] for c in run.calls} == {50}

    run = fake([empty_end(), text_end()])
    await safe_runner_run("orch", "go", text_only_policy=NudgePolicy(max_retries=2), max_turns=50)
    assert len(run.calls) == 1


def test_published_keys_run_per_episode_and_write_no_record():
    for name in AGENT_REGISTRY:
        if name in FALCON_KEYS or name == "boad_librarian_caveman_streak":
            continue
        agent = create_agent(name)
        if not isinstance(agent, BOADLibrarianMASRunner):
            continue
        assert agent.orchestrator_text_turns == "per_episode", name
        policy = agent._orchestrator_policy()
        assert type(policy) is NudgePolicy and policy.max_retries == 2
        assert "orchestrator_text_turns" not in agent._extra_raw_output()


def test_unknown_switch_value_raises():
    with pytest.raises(ValueError):
        create_agent("boad_librarian_caveman", orchestrator_text_turns="always")


# ── AC-92: the new key and the forced switch ─────────────────────────────
def test_streak_control_is_caveman_control_plus_switch():
    base = create_agent("boad_librarian_caveman")
    new = create_agent("boad_librarian_caveman_streak")
    assert type(new) is type(base) is BOADLibrarianMASRunner
    assert new.base_name == base.base_name == "oh_caveman"
    for f in dataclasses.fields(boad_librarian.BOADLibrarianConfig):
        if f.name != "orchestrator_text_turns":
            assert getattr(new, f.name) == getattr(base, f.name), f.name
    assert new.orchestrator_text_turns == "streak"
    assert isinstance(new._orchestrator_policy(), StreakNudgePolicy)
    with pytest.raises(ValueError):
        create_agent("boad_librarian_caveman_streak", orchestrator_text_turns="per_episode")


@pytest.mark.parametrize("key", FALCON_KEYS)
def test_falcon_keys_force_streak(key):
    assert create_agent(key).orchestrator_text_turns == "streak"
    with pytest.raises(ValueError):
        create_agent(key, orchestrator_text_turns="per_episode")


# ── AC-93 and AC-94: what counts, and the nudges ─────────────────────────
@pytest.mark.parametrize("end", [text_end(), reasoning_end(), empty_end(), empty_end(tools_first=True)])
async def test_text_reasoning_and_empty_ends_all_count(fake, end):
    run = fake([end, submit_end()])
    policy = StreakNudgePolicy()
    await safe_runner_run("orch", "go", text_only_policy=policy, max_turns=50)
    assert len(run.calls) == 2 and policy.nudges == 1


async def test_two_nudges_per_streak_then_final_end(fake):
    run = fake([text_end(), text_end(), text_end(), submit_end()])
    policy = StreakNudgePolicy()
    await safe_runner_run("orch", "go", text_only_policy=policy, max_turns=50)
    assert len(run.calls) == 3
    assert run.user_messages(1)[-1] == STREAK_NUDGE_MESSAGE
    assert STREAK_NUDGE_MESSAGE == NudgePolicy.DEFAULT_MESSAGE + " If your change is complete, call `submit`."
    assert policy.record() == {"policy": "streak", "nudges": 2, "empty_turns": 0,
                               "streak_ends": 1, "cap_reached": False, "end": "text_end"}


async def test_tool_call_restarts_the_streak_at_one(fake):
    # text, text (streak 2), then a result with tool calls ending in text:
    # the streak restarts, so that nudge makes it 1 and two more follow.
    run = fake([text_end(), text_end(), text_end(tools_first=True, turns=2),
                text_end(), text_end()])
    policy = StreakNudgePolicy()
    await safe_runner_run("orch", "go", text_only_policy=policy, max_turns=50)
    assert len(run.calls) == 5
    assert (policy.nudges, policy.streak_ends) == (4, 1)


async def test_episode_cap_of_ten_nudges(fake):
    # Every result has a tool call then text, so the streak never reaches 2.
    run = fake([text_end(tools_first=True, turns=2)] * 12)
    policy = StreakNudgePolicy()
    await safe_runner_run("orch", "go", text_only_policy=policy, max_turns=500)
    assert EPISODE_NUDGE_CAP == 10 and STREAK_LIMIT == 2
    assert len(run.calls) == 11 and policy.nudges == 10
    assert policy.cap_reached is True and policy.end == "text_end"


async def test_empty_turns_count_final_ones(fake):
    # Nudge, tool call resets then nudge, nudge (streak 2), final.
    run = fake([empty_end(), empty_end(tools_first=True), empty_end(), empty_end()])
    policy = StreakNudgePolicy()
    await safe_runner_run("orch", "go", text_only_policy=policy, max_turns=50)
    assert len(run.calls) == 4
    assert policy.record()["empty_turns"] == 4 and policy.end == "text_end"


# ── AC-104: one turn budget ──────────────────────────────────────────────
async def test_reruns_get_the_turns_left(fake):
    run = fake([text_end(turns=3), text_end(turns=2), submit_end()])
    policy = StreakNudgePolicy()
    await safe_runner_run("orch", "go", text_only_policy=policy, max_turns=10)
    assert [c["max_turns"] for c in run.calls] == [10, 7, 5]
    assert policy.end == "submit_call" and policy.turns_used == 6


async def test_out_of_turns_ends_with_error_and_no_gate(fake, tmp_path):
    runner, st = make_runner(tmp_path)
    fake([text_end(turns=4)])
    policy = runner._orchestrator_policy()
    with pytest.raises(MaxTurnsExceeded):
        await safe_runner_run("orch", "go", text_only_policy=policy, max_turns=4)
    assert policy.end == "error" and st.gate_decisions == []
    assert runner._extra_raw_output()["orchestrator_text_turns"]["end"] == "error"


async def test_stuck_rollback_keeps_counters_and_counts_its_turns(fake):
    run = fake([text_end(), rollback_step(3), text_end(), text_end(), submit_end()])
    policy = StreakNudgePolicy()
    await safe_runner_run("orch", "go", text_only_policy=policy, max_turns=20)
    assert [c["max_turns"] for c in run.calls] == [20, 19, 16, 15]
    # Nudge 1, then the rollback; the streak carries over, so the next text
    # turn is nudge 2 and the one after is final.
    assert (policy.nudges, policy.streak_ends, policy.end) == (2, 1, "text_end")
    assert len(run.calls) == 4


async def test_exception_ends_with_error(fake):
    fake([(RuntimeError("boom"), 1)])
    policy = StreakNudgePolicy()
    with pytest.raises(RuntimeError):
        await safe_runner_run("orch", "go", text_only_policy=policy, max_turns=20)
    assert policy.end == "error"


# ── AC-95 and AC-96: the final end through the FALCON gate ───────────────
async def test_control_final_end_terminates(fake):
    run = fake([text_end()] * 3 + [submit_end()])
    runner = create_agent("boad_librarian_caveman_streak")
    policy = runner._orchestrator_policy()
    await safe_runner_run("orch", "go", text_only_policy=policy, max_turns=50)
    assert len(run.calls) == 3
    assert runner._extra_raw_output()["orchestrator_text_turns"]["end"] == "text_end"


async def test_falcon_withholds_once_then_ends(fake, tmp_path):
    runner, st = make_runner(tmp_path)
    run = fake([text_end()] * 6 + [submit_end()])
    policy = runner._orchestrator_policy()
    await safe_runner_run("orch", "go", text_only_policy=policy, max_turns=50)
    assert len(run.calls) == 6
    assert run.user_messages(3)[-1] == SUBMIT_REMINDER
    assert [(g.trigger, g.decision, g.reason, g.tool_call_id) for g in st.gate_decisions] == [
        ("text_end", "withheld", "unvalidated_change", None),
        ("text_end", "allowed", "already_reminded", None),
    ]
    # The reminder starts a new streak and is not a nudge.
    assert policy.record() == {"policy": "streak", "nudges": 4, "empty_turns": 0,
                               "streak_ends": 2, "cap_reached": False, "end": "text_end"}
    saved = st.gate_decisions[0].to_dict()
    assert saved["schema_version"] == SCHEMA_VERSION == 10 and saved["trigger"] == "text_end"
    assert st.to_dict()["coverage"]["gate_decisions_by_trigger"] == {
        "text_end:allowed": 1, "text_end:withheld": 1}
    assert runner._extra_raw_output()["orchestrator_text_turns"]["streak_ends"] == 2


async def test_falcon_validated_text_end_is_allowed(fake, tmp_path):
    runner, st = make_runner(tmp_path)
    ev = ValidationEvent("ep-v1", "ep", "t", "cmd", "", "reproduction", "BUG", caller_role="orchestrator")
    ev.status = "completed"
    ev.repair_fingerprint = parse_workspace_tar(CHANGED).repair_fingerprint
    st.validations.append(ev)
    run = fake([text_end()] * 3)
    await safe_runner_run("orch", "go", text_only_policy=runner._orchestrator_policy(), max_turns=50)
    assert len(run.calls) == 3
    assert [(g.decision, g.reason) for g in st.gate_decisions] == [("allowed", "validated")]


async def test_falcon_short_time_text_end_is_skipped(fake, tmp_path):
    runner, st = make_runner(tmp_path, remaining=60.0)
    fake([text_end()] * 3)
    await safe_runner_run("orch", "go", text_only_policy=runner._orchestrator_policy(), max_turns=50)
    assert [(g.decision, g.reason) for g in st.gate_decisions] == [("skipped", "insufficient_time")]


async def test_submit_after_text_end_withhold_is_allowed(tmp_path):
    runner, st = make_runner(tmp_path)
    tool, calls = submit_tool(runner)
    assert await runner._gate_text_end() == "continue"
    assert await tool.on_invoke_tool(SimpleNamespace(tool_call_id="c1"), "{}") == "SUBMITTED"
    assert [(g.trigger, g.decision, g.reason, g.tool_call_id) for g in st.gate_decisions] == [
        ("text_end", "withheld", "unvalidated_change", None),
        ("submit_call", "allowed", "already_reminded", "c1"),
    ]


async def test_text_end_after_submit_withhold_is_already_reminded(tmp_path):
    runner, st = make_runner(tmp_path)
    tool, _ = submit_tool(runner)
    assert await tool.on_invoke_tool(SimpleNamespace(tool_call_id="c1"), "{}") == SUBMIT_REMINDER
    assert await runner._gate_text_end() == "end"
    assert [(g.trigger, g.decision, g.reason) for g in st.gate_decisions] == [
        ("submit_call", "withheld", "unvalidated_change"),
        ("text_end", "allowed", "already_reminded"),
    ]


async def test_text_turns_after_the_reminder_count_toward_the_cap(fake, tmp_path):
    runner, st = make_runner(tmp_path)
    # Reach the cap with a tool call before every text end, then the final
    # end is withheld; the reminder turn's text end can't be nudged (cap
    # used), so the next final end is already_reminded.
    run = fake([text_end(tools_first=True, turns=2)] * 13)
    policy = runner._orchestrator_policy()
    await safe_runner_run("orch", "go", text_only_policy=policy, max_turns=500)
    assert len(run.calls) == 12
    assert run.user_messages(11)[-1] == SUBMIT_REMINDER
    assert policy.nudges == 10 and policy.streak_ends == 2 and policy.cap_reached is True
    assert [g.reason for g in st.gate_decisions] == ["unvalidated_change", "already_reminded"]


async def test_reminder_turn_is_nudged(fake, tmp_path):
    runner, st = make_runner(tmp_path)
    run = fake([text_end()] * 4 + [submit_end()])
    policy = runner._orchestrator_policy()
    await safe_runner_run("orch", "go", text_only_policy=policy, max_turns=50)
    assert run.user_messages(4)[-1] == STREAK_NUDGE_MESSAGE
    assert policy.nudges == 3 and policy.end == "submit_call"


# ── AC-98: finish_reason and reasoning_chars ─────────────────────────────
def _completion(message: dict, finish_reason="stop"):
    from openai.types.chat import ChatCompletion
    return ChatCompletion.model_validate({
        "id": "x", "object": "chat.completion", "created": 0, "model": "m",
        "choices": [{"index": 0, "finish_reason": finish_reason,
                     "message": {"role": "assistant", "content": None, **message}}]})


@pytest.mark.parametrize("message,chars", [
    ({"reasoning": "abcd"}, 4),
    ({"reasoning_content": "abc"}, 3),
    ({"reasoning": ""}, 0),
    ({"reasoning": None}, 0),
    ({}, None),
])
def test_response_meta(message, chars):
    meta = VllmLLM._response_meta(_completion(message, "tool_calls"))
    assert meta == {"finish_reason": "tool_calls", "reasoning_chars": chars}


async def test_get_response_puts_meta_on_provider_data_and_hooks_copy_it():
    class Inner:
        async def get_response(self, *args):
            LAST_RESPONSE_META.set({"finish_reason": "stop", "reasoning_chars": 2847})
            return SimpleNamespace(output=[], usage=None)

    model = VllmLLM.__new__(VllmLLM)
    model._inner, model._quirk = Inner(), None
    response = await model.get_response(None, [], None, [], None, [], None)
    assert response.provider_data == {"finish_reason": "stop", "reasoning_chars": 2847}

    log = LLMCallLog()
    hooks = LLMCallLogHooks(log, "a", "orchestrator")
    await hooks.on_llm_end(None, None, response)
    stats = log.turns[0].llm_stats
    assert (stats.finish_reason, stats.reasoning_chars) == ("stop", 2847)


async def test_hooks_leave_fields_null_without_provider_data():
    log = LLMCallLog()
    await LLMCallLogHooks(log, "a", "orchestrator").on_llm_end(
        None, None, SimpleNamespace(output=[], usage=None))
    stats = log.turns[0].llm_stats
    assert (stats.finish_reason, stats.reasoning_chars) == (None, None)


# ── AC-99 and AC-100 ─────────────────────────────────────────────────────
def test_subagent_policies_are_unchanged():
    source = inspect.getsource(BOADLibrarianMASRunner.run_with_executor)
    assert source.count("text_only_policy=NudgePolicy(max_retries=2)") == 3
    assert source.count("text_only_policy=orch_policy") == 1


def test_study_control_is_the_streak_key():
    assert falcon_study.SCORED_ARMS[0] == "boad_librarian_caveman_streak"
    assert "boad_librarian_caveman" not in falcon_study.SCORED_ARMS
