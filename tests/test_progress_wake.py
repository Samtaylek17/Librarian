"""Choice of a full call, a skip, or a shorter call."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import yaml

from eval_pipeline.agents import AGENT_REGISTRY, create_agent
from eval_pipeline.agents.observability.call_log import LLMCallLog
from eval_pipeline.agents.observability.hooks import LLMCallLogHooks
from eval_pipeline.agents.runtime.progress_score import ProgressSignals, score_progress
from eval_pipeline.agents.runtime.progress_wake import (
    ACTIVE_CHOICE,
    NOTE,
    TOKEN_CAP,
    WakeChoice,
    append_note,
    choose_wake,
    count_skips,
    flags_from_turns,
    plan_wake,
    reading_or_none,
)
from eval_pipeline.agents.runtime.thrift_model import (
    SKIP_RESPONSE_ID,
    ThriftModel,
    _skip_flag,
    install_skip_continuation,
)
from eval_pipeline.agents.runtime.turn import (
    ExecStats,
    LLMStats,
    Observation,
    ProgressChoice,
    Turn,
)

_PUBLISHED = (
    "vanilla",
    "hyperagent",
    "hyperagent_librarian",
    "hyperagent_lastn",
    "hyperagent_caveman",
    "hyperagent_librarian_caveman",
    "boad",
    "boad_librarian",
    "boad_lastn",
    "boad_caveman",
    "boad_librarian_caveman",
)


def _reading(regime: str):
    bits = dict(
        stuck_cap_hit=False,
        tests_blocked=False,
        has_edit=False,
        test_passed_after_edit=False,
        new_span_count=0,
    )
    if regime == "broken":
        bits["stuck_cap_hit"] = True
    elif regime == "partial":
        bits["has_edit"] = True
    elif regime == "done":
        bits["has_edit"] = True
        bits["test_passed_after_edit"] = True
    return score_progress(ProgressSignals(**bits))


def _choose(reading, **overrides):
    flags = dict(
        skip_count=0,
        first_test_seen=True,
        new_failure=False,
        previous_was_skip=False,
        previous_shorten_truncated=False,
    )
    flags.update(overrides)
    return choose_wake(reading, **flags)


def _obs(tool, args, payload, exit_code=None):
    return Observation(
        tool_name=tool,
        args=args,
        payload=payload,
        exec_stats=ExecStats(exit_code=exit_code),
    )


def _turn(tools, choice=None, output_tokens=0):
    observations = []
    actions = []
    for tool, args, payload, exit_code in tools:
        observations.append(_obs(tool, args, payload, exit_code))
        actions.append({
            "type": "function_call",
            "name": tool,
            "arguments": json.dumps(args),
        })
    progress = None
    if choice is not None:
        progress = ProgressChoice(action=choice, rule="test")
    return Turn(
        observations=observations,
        parsed_actions=actions,
        llm_stats=LLMStats(output_tokens=output_tokens),
        progress_choice=progress,
    )


# covers: AC-1
def test_same_inputs_return_the_same_choice():
    reading = _reading("done")
    first = _choose(reading, skip_count=1)
    second = _choose(reading, skip_count=1)
    assert first == second
    assert first.action == "skip"
    assert first.rule == "done_skip"
    assert first.max_tokens is None
    assert first.note is None


# covers: AC-2
def test_missing_reading_is_a_full_call():
    choice = _choose(None, previous_was_skip=True, skip_count=1)
    assert choice.action == "full"
    assert choice.rule == "score_unavailable"
    assert choice.regime is None
    assert choice.score is None
    assert choice.max_tokens is None
    assert choice.note is None


# covers: AC-4
def test_retry_after_skip_and_truncated_shorten():
    done = _reading("done")
    retry = _choose(done, previous_was_skip=True)
    assert (retry.action, retry.rule) == ("full", "retry_after_skip")
    truncated = _choose(done, previous_shorten_truncated=True)
    assert (truncated.action, truncated.rule) == ("full", "truncated_shorten")


# covers: AC-3, AC-5
def test_new_failure_and_unseen_test_stay_full():
    done = _reading("done")
    failure = _choose(done, new_failure=True)
    assert (failure.action, failure.rule) == ("full", "new_failure")
    unseen = _choose(done, first_test_seen=False)
    assert (unseen.action, unseen.rule) == ("full", "first_test_unseen")


# covers: AC-6
def test_broken_and_recoverable_are_full():
    for regime in ("broken", "recoverable"):
        choice = _choose(_reading(regime))
        assert choice.action == "full"
        assert choice.rule == "regime_full"
        assert choice.regime == regime
        assert choice.max_tokens is None


# covers: AC-7
def test_partial_shortens_and_never_skips():
    choice = _choose(_reading("partial"), skip_count=0)
    assert choice.action == "shorten"
    assert choice.rule == "partial_shorten"
    assert choice.max_tokens == TOKEN_CAP
    assert choice.note == NOTE


# covers: AC-8
def test_done_skips_with_no_submit_needed():
    choice = _choose(_reading("done"), skip_count=0)
    assert (choice.action, choice.rule) == ("skip", "done_skip")
    assert choice.max_tokens is None
    assert choice.note is None


# covers: AC-9, AC-10
def test_skip_cap_shortens_and_legal_done_skips():
    done = _reading("done")
    capped = _choose(done, skip_count=2)
    assert (capped.action, capped.rule) == ("shorten", "skip_cap_spent")
    assert capped.max_tokens == TOKEN_CAP
    treated = _choose(done, skip_count=3)
    assert treated.rule == "skip_cap_spent"
    for count in (0, 1):
        choice = _choose(done, skip_count=count)
        assert choice.action == "skip"
        assert choice.rule == "done_skip"
        assert choice.max_tokens is None
        assert choice.note is None


def test_negative_skip_count_and_bool_are_errors():
    with pytest.raises(ValueError):
        _choose(_reading("done"), skip_count=-1)
    with pytest.raises(ValueError):
        _choose(_reading("done"), skip_count=True)


def test_flags_from_an_empty_log_are_false():
    flags = flags_from_turns([])
    assert flags == type(flags)(False, False, False, False)


def test_flags_see_the_test_the_submit_and_the_previous_wake():
    turns = [
        _turn([("submit", {}, "Error: no", 0)], choice="full"),
        _turn([("bash", {"command": "pytest -q"}, "ok", 0)], choice="full"),
        _turn([("submit_result", {}, "spans", 0)], choice="full"),
        _turn([("submit", {}, "submitted", 0)], choice="shorten", output_tokens=TOKEN_CAP),
    ]
    flags = flags_from_turns(turns)
    assert flags.first_test_seen is True
    assert flags.previous_shorten_truncated is True
    below_cap = turns[:-1] + [
        _turn([("submit", {}, "submitted", 0)], choice="shorten", output_tokens=TOKEN_CAP - 1),
    ]
    assert flags_from_turns(below_cap).previous_shorten_truncated is False
    assert flags.new_failure is False

    skipped = turns + [_turn([], choice="skip")]
    assert flags_from_turns(skipped).previous_was_skip is True
    assert count_skips(skipped) == 1


# covers: AC-5
def test_a_failure_since_the_last_full_call_is_a_new_failure():
    earlier = _turn([("bash", {"command": "pytest"}, "boom", 1)], choice="full")
    later = _turn([("bash", {"command": "ls"}, "ok", 0)], choice="full")
    assert flags_from_turns([earlier, later]).new_failure is False
    fresh = _turn([("str_replace_editor", {}, "REJECTED", None)], choice="shorten")
    assert flags_from_turns([later, fresh]).new_failure is True


# covers: AC-11
def test_append_note_leaves_the_original_prompt_alone():
    original = [{"role": "user", "content": "prefix"}]
    updated = append_note(original)
    assert original[0]["content"] == "prefix"
    assert updated[-1]["content"] == "prefix\n" + NOTE
    assert append_note("prefix") == "prefix\n" + NOTE


# covers: AC-2
def test_a_score_error_still_chooses_a_full_call():
    assert reading_or_none([], 1, {}) is None
    choice = plan_wake([], 1, {}, 0)
    assert choice.action == "full"
    assert choice.rule == "score_unavailable"


class _Inner:
    def __init__(self):
        self.calls = []

    async def get_response(self, system_instructions, input, model_settings, tools,
                           output_schema, handoffs, tracing,
                           previous_response_id=None, conversation_id=None, prompt=None):
        self.calls.append((input, getattr(model_settings, "max_tokens", None), tools))
        from agents.items import ModelResponse
        from agents.usage import Usage

        return ModelResponse(output=[], usage=Usage(), response_id="real")


def _runner(turns):
    return SimpleNamespace(
        call_log=SimpleNamespace(turns=list(turns)),
        _thrift_skip_count=None,
        docker=None,
        _work_dir="/testbed",
        thrift=True,
    )


def _done_turns():
    return [
        _turn([
            ("str_replace_editor", {"command": "str_replace", "path": "/testbed/pkg/mod.py"},
             "The file /testbed/pkg/mod.py has been edited.", None),
        ]),
        _turn([("bash", {"command": "pytest -q"}, "ok", 0)]),
        _turn([("submit", {}, "submitted", 0)]),
    ]


def _partial_turns():
    return [
        _turn([("bash", {"command": "pytest -q"}, "ok", 0)]),
        _turn([
            ("str_replace_editor", {"command": "str_replace", "path": "/testbed/pkg/mod.py"},
             "The file /testbed/pkg/mod.py has been edited.", None),
        ]),
    ]


@pytest.mark.asyncio
# covers: AC-9, AC-11
async def test_model_wrapper_full_shorten_and_skip():
    inner = _Inner()
    runtime = SimpleNamespace(consec_stuck={})
    runner = _runner([])
    model = ThriftModel(inner, runner=runner, runtime=runtime)
    prompt = [{"role": "user", "content": "prefix"}]
    settings = SimpleNamespace(max_tokens=None, temperature=0.2)
    await model.get_response(None, prompt, settings, ["bash"], None, [], None)
    assert len(inner.calls) == 1
    sent, cap, tools = inner.calls[0]
    assert sent is prompt
    assert cap is None
    assert tools == ["bash"]
    assert settings.max_tokens is None

    inner.calls.clear()
    runner = _runner(_partial_turns())
    model = ThriftModel(inner, runner=runner, runtime=runtime)
    await model.get_response(None, prompt, settings, ["bash"], None, [], None)
    sent, cap, tools = inner.calls[-1]
    assert cap == TOKEN_CAP
    assert sent[-1]["content"].endswith("\n" + NOTE)
    assert prompt[0]["content"] == "prefix"
    assert tools == ["bash"]
    assert settings.temperature == 0.2

    inner.calls.clear()
    runner = _runner(_done_turns())
    model = ThriftModel(inner, runner=runner, runtime=runtime)
    reply = await model.get_response(None, prompt, settings, ["bash"], None, [], None)
    assert inner.calls == []
    assert reply.response_id == SKIP_RESPONSE_ID
    assert runner._thrift_skip_count == 1
    assert _skip_flag().get() is True
    _skip_flag().set(False)


@pytest.mark.asyncio
async def test_skip_reply_continues_without_adding_a_message():
    install_skip_continuation()
    import agents.run_internal.turn_resolution as turn_resolution
    from agents.items import ModelResponse
    from agents.usage import Usage

    _skip_flag().set(True)
    response = ModelResponse(output=[], usage=Usage(), response_id=SKIP_RESPONSE_ID)
    result = await turn_resolution.execute_final_output(
        public_agent=None,
        original_input="hi",
        new_response=response,
        pre_step_items=["kept"],
        new_step_items=["drop me"],
        final_output="",
        hooks=None,
        context_wrapper=None,
        tool_input_guardrail_results=[],
        tool_output_guardrail_results=[],
    )
    assert type(result.next_step).__name__ == "NextStepRunAgain"
    assert result.new_step_items == []
    assert result.session_step_items == []
    assert result.pre_step_items == ["kept"]
    assert _skip_flag().get() is False


@pytest.mark.asyncio
# covers: AC-12
async def test_skip_turn_log_is_empty_and_totals_survive():
    log = LLMCallLog()
    hooks = LLMCallLogHooks(log, "a", "orchestrator")
    hooks._current_input = [{"role": "user", "content": "secret prompt"}]
    ACTIVE_CHOICE.set(WakeChoice("skip", "done", 1.0, "done_skip"))

    class _Usage:
        input_tokens = 9
        output_tokens = 4
        input_tokens_details = None

    class _Response:
        usage = _Usage()
        output = [{"type": "message", "content": "hello"}]

    await hooks.on_llm_end(None, None, _Response())
    turn = log.turns[0]
    assert turn.llm_input == []
    assert turn.llm_output_text == ""
    assert turn.raw_output == []
    assert turn.parsed_actions == []
    assert turn.llm_stats is None
    assert turn.progress_choice.action == "skip"
    assert turn.progress_choice.rule == "done_skip"
    assert log.total() == {"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0}
    assert ACTIVE_CHOICE.get() is None


# covers: AC-13
def test_thrift_is_a_new_key_and_the_published_names_stay():
    assert "thrift" in AGENT_REGISTRY
    thrift = create_agent("thrift")
    published = create_agent("boad_librarian")
    assert thrift.thrift is True
    assert published.thrift is False
    for name in _PUBLISHED:
        assert name in AGENT_REGISTRY
        agent = create_agent(name)
        assert getattr(agent, "thrift", False) is False


# covers: AC-14
def test_matrix_file_copies_the_100_tasks_and_runs_only_thrift():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    source = yaml.safe_load((root / "configs/experiments/librarian_ablation_100.yaml").read_text())
    matrix = yaml.safe_load((root / "configs/experiments/thrift_100.yaml").read_text())
    assert matrix["base"]["model"] == "RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic"
    source_base = dict(source["base"])
    matrix_base = dict(matrix["base"])
    source_base.pop("model")
    matrix_base.pop("model")
    assert matrix_base == source_base
    assert matrix["matrix"]["task_id"] == source["matrix"]["task_id"]
    assert matrix["matrix"]["agent"] == ["thrift"]
    assert matrix["matrix"]["seed"] == source["matrix"]["seed"]
    text = (root / "configs/experiments/thrift_100.yaml").read_text()
    assert "boad_librarian" in text
    assert "boad_librarian" not in matrix["matrix"]["agent"]
    assert list((root / "configs/experiments").glob("*thrift*500*")) == []


# covers: AC-3
@pytest.mark.parametrize("token", ["pytest", "py.test", "tox", "unittest", "nose", "nox"])
def test_each_test_token_marks_the_first_reproduction_as_seen(token):
    flags = flags_from_turns([
        _turn([("bash", {"command": f"please run {token} now"}, "ok", 0)]),
    ])
    assert flags.first_test_seen is True


# covers: AC-3
def test_a_bash_command_without_a_test_token_is_unseen():
    flags = flags_from_turns([
        _turn([("bash", {"command": "echo hello"}, "ok", 0)]),
    ])
    assert flags.first_test_seen is False


# covers: AC-4
def test_a_shorten_under_the_cap_can_still_skip():
    turns = _done_turns() + [_turn([], choice="shorten", output_tokens=255)]
    choice = plan_wake(turns, "", {}, 0)
    assert choice.action == "skip"
    assert choice.rule == "done_skip"


# covers: AC-5
def test_an_older_failure_does_not_keep_forcing_a_full_call():
    turns = [
        _turn([("bash", {"command": "pytest -q"}, "boom", 1)], choice="full"),
        _turn([
            ("str_replace_editor", {"command": "str_replace", "path": "/testbed/pkg/mod.py"},
             "The file /testbed/pkg/mod.py has been edited.", None),
        ], choice="full"),
        _turn([("bash", {"command": "pytest -q"}, "ok", 0)], choice="full"),
        _turn([("submit", {}, "submitted", 0)], choice="full"),
    ]
    choice = plan_wake(turns, "", {}, 0)
    assert choice.rule == "done_skip"


# covers: AC-5
def test_a_rejected_edit_since_the_last_full_call_is_a_new_failure():
    turns = _done_turns() + [
        _turn(
            [("str_replace_editor", {}, "REJECTED by the tool", None)],
            choice="shorten",
            output_tokens=10,
        ),
    ]
    choice = plan_wake(turns, "", {}, 0)
    assert choice.action == "full"
    assert choice.rule == "new_failure"


# covers: AC-12
def test_an_old_turn_serializes_an_empty_choice_and_a_skip_adds_no_tokens():
    log = LLMCallLog()
    log.record_turn(Turn(llm_stats=LLMStats(input_tokens=3, output_tokens=4, cached_tokens=1)))
    log.record_turn(Turn(llm_stats=None, progress_choice=ProgressChoice("skip", "done", 1.0, "done_skip")))
    assert log.to_dicts()[0]["progress_choice"] is None
    assert log.total() == {"input_tokens": 3, "output_tokens": 4, "cached_tokens": 1}


class _Usage:
    input_tokens = 2
    output_tokens = 1
    input_tokens_details = None


class _Response:
    usage = _Usage()
    output = []


# covers: AC-12
@pytest.mark.asyncio
async def test_full_and_shorten_wakes_record_the_choice_they_obeyed():
    runtime = SimpleNamespace(consec_stuck={})
    prompt = [{"role": "user", "content": "prefix"}]
    settings = SimpleNamespace(max_tokens=None, temperature=0.2)

    full = ThriftModel(_Inner(), runner=_runner([]), runtime=runtime)
    await full.get_response(None, prompt, settings, ["bash"], None, [], None)
    full_choice = ACTIVE_CHOICE.get()
    log = LLMCallLog()
    hooks = LLMCallLogHooks(log, "a", "orchestrator")
    hooks._current_input = [{"role": "user", "content": "prefix"}]
    await hooks.on_llm_end(None, None, _Response())
    recorded = log.turns[0]
    assert full_choice.action == "full"
    assert recorded.progress_choice.action == "full"
    assert recorded.progress_choice.rule == full_choice.rule
    assert recorded.llm_stats is not None
    assert recorded.llm_input[-1]["content"] == "prefix"

    short = ThriftModel(_Inner(), runner=_runner(_partial_turns()), runtime=runtime)
    await short.get_response(None, prompt, settings, ["bash"], None, [], None)
    short_choice = ACTIVE_CHOICE.get()
    log = LLMCallLog()
    hooks = LLMCallLogHooks(log, "a", "orchestrator")
    hooks._current_input = [{"role": "user", "content": "prefix"}]
    await hooks.on_llm_end(None, None, _Response())
    recorded = log.turns[0]
    assert short_choice.action == "shorten"
    assert recorded.progress_choice.rule == "partial_shorten"
    assert recorded.llm_input[-1]["content"] == "prefix\n" + NOTE
    assert set(recorded.progress_choice.__dict__) == {"action", "regime", "score", "rule"}


# covers: AC-2
@pytest.mark.asyncio
async def test_a_bad_stuck_count_stays_a_full_call_and_keeps_the_skip_count():
    inner = _Inner()
    runner = _runner([])
    runner._thrift_skip_count = 1
    runtime = SimpleNamespace(consec_stuck={"orchestrator": "nope"})
    model = ThriftModel(inner, runner=runner, runtime=runtime)
    await model.get_response(None, [{"role": "user", "content": "prefix"}], SimpleNamespace(max_tokens=None), ["bash"], None, [], None)
    choice = ACTIVE_CHOICE.get()
    assert choice.action == "full"
    assert choice.rule == "score_unavailable"
    assert runner._thrift_skip_count == 1
    assert len(inner.calls) == 1
    ACTIVE_CHOICE.set(None)


# covers: AC-9
@pytest.mark.asyncio
async def test_a_logged_skip_makes_the_next_wake_a_full_call():
    inner = _Inner()
    runner = _runner(_done_turns() + [_turn([], choice="skip")])
    runner._thrift_skip_count = 1
    model = ThriftModel(inner, runner=runner, runtime=SimpleNamespace(consec_stuck={}))
    await model.get_response(None, [{"role": "user", "content": "prefix"}], SimpleNamespace(max_tokens=None), ["bash"], None, [], None)
    choice = ACTIVE_CHOICE.get()
    assert choice.rule == "retry_after_skip"
    assert runner._thrift_skip_count == 1
    assert len(inner.calls) == 1
    ACTIVE_CHOICE.set(None)


# covers: AC-9, AC-10
@pytest.mark.asyncio
async def test_a_second_legal_skip_then_the_cap_shortens():
    inner = _Inner()
    runner = _runner(_done_turns() + [_turn([], choice="full")])
    runner._thrift_skip_count = 1
    runtime = SimpleNamespace(consec_stuck={})
    model = ThriftModel(inner, runner=runner, runtime=runtime)
    prompt = [{"role": "user", "content": "prefix"}]
    await model.get_response(None, prompt, SimpleNamespace(max_tokens=None), ["bash"], None, [], None)
    assert ACTIVE_CHOICE.get().action == "skip"
    assert runner._thrift_skip_count == 2
    assert inner.calls == []
    ACTIVE_CHOICE.set(None)

    runner.call_log.turns.append(_turn([], choice="full"))
    await model.get_response(None, prompt, SimpleNamespace(max_tokens=None), ["bash"], None, [], None)
    assert ACTIVE_CHOICE.get().rule == "skip_cap_spent"
    assert runner._thrift_skip_count == 2
    assert inner.calls[-1][1] == TOKEN_CAP
    ACTIVE_CHOICE.set(None)


# covers: AC-12
@pytest.mark.asyncio
async def test_the_skip_count_rebuilds_from_logged_skips():
    turns = _done_turns() + [
        _turn([], choice="skip"),
        _turn([], choice="skip"),
        _turn([("bash", {"command": "ls"}, "ok", 0)], choice="full"),
    ]
    runner = _runner(turns)
    model = ThriftModel(_Inner(), runner=runner, runtime=SimpleNamespace(consec_stuck={}))
    await model.get_response(None, [{"role": "user", "content": "prefix"}], SimpleNamespace(max_tokens=None), ["bash"], None, [], None)
    assert runner._thrift_skip_count == 2
    assert ACTIVE_CHOICE.get().rule == "skip_cap_spent"
    ACTIVE_CHOICE.set(None)


@pytest.mark.asyncio
async def test_a_negative_skip_count_on_the_runner_is_clamped():
    runner = _runner([])
    runner._thrift_skip_count = -3
    model = ThriftModel(_Inner(), runner=runner, runtime=SimpleNamespace(consec_stuck={}))
    await model.get_response(None, [{"role": "user", "content": "prefix"}], SimpleNamespace(max_tokens=None), ["bash"], None, [], None)
    assert runner._thrift_skip_count == 0
    assert ACTIVE_CHOICE.get().rule == "first_test_unseen"
    ACTIVE_CHOICE.set(None)


# covers: AC-11
@pytest.mark.asyncio
async def test_a_shorter_call_sets_the_cap_on_a_copy_of_the_settings():
    from agents.model_settings import ModelSettings

    inner = _Inner()
    settings = ModelSettings(temperature=0.2)
    model = ThriftModel(inner, runner=_runner(_partial_turns()), runtime=SimpleNamespace(consec_stuck={}))
    await model.get_response(None, [{"role": "user", "content": "prefix"}], settings, ["bash", "submit"], None, [], None)
    assert settings.max_tokens is None
    assert inner.calls[-1][1] == TOKEN_CAP
    ACTIVE_CHOICE.set(None)


@pytest.mark.asyncio
async def test_a_diff_that_cannot_be_read_still_chooses():
    class _Docker:
        async def exec_shell(self, command):
            raise RuntimeError("no git")

    runner = _runner([])
    runner.docker = _Docker()
    model = ThriftModel(_Inner(), runner=runner, runtime=SimpleNamespace(consec_stuck={}))
    await model.get_response(None, [{"role": "user", "content": "prefix"}], SimpleNamespace(max_tokens=None), ["bash"], None, [], None)
    assert ACTIVE_CHOICE.get().rule == "first_test_unseen"
    ACTIVE_CHOICE.set(None)


@pytest.mark.asyncio
async def test_a_failed_model_call_clears_the_pending_choice():
    class _Boom:
        async def get_response(self, *args, **kwargs):
            raise RuntimeError("down")

    _skip_flag().set(False)
    model = ThriftModel(_Boom(), runner=_runner([]), runtime=SimpleNamespace(consec_stuck={}))
    with pytest.raises(RuntimeError, match="down"):
        await model.get_response(None, [{"role": "user", "content": "prefix"}], SimpleNamespace(max_tokens=None), ["bash"], None, [], None)
    assert ACTIVE_CHOICE.get() is None
    assert _skip_flag().get() is False


def test_the_agents_sdk_accepts_thrift_model():
    from agents.models.interface import Model

    wrapped = ThriftModel(object(), runner=SimpleNamespace(), runtime=SimpleNamespace())
    assert isinstance(wrapped, Model)


# covers: AC-13
def test_only_the_thrift_runner_wraps_the_model():
    marker = object()
    thrift = create_agent("thrift")
    published = create_agent("boad_librarian")
    wrapped = thrift._maybe_thrift(marker, SimpleNamespace())
    assert type(wrapped).__name__ == "ThriftModel"
    assert published._maybe_thrift(marker, SimpleNamespace()) is marker
