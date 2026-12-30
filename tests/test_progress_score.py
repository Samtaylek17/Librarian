"""Episode progress score: regime, bases, span bump, and signal collection."""

from __future__ import annotations

import json
from dataclasses import asdict

import pytest

from eval_pipeline.agents import AGENT_REGISTRY, create_agent
from eval_pipeline.agents.mas._delegation import _CONSECUTIVE_STUCK_BUDGET
from eval_pipeline.agents.runtime.progress_score import (
    ProgressSignals,
    collect_signals,
    score_progress,
)
from eval_pipeline.agents.runtime.turn import ExecStats, Observation, Turn

# The 11 published methods, in the order the scope names them.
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

# Registry snapshot. The 11 published names stay. thrift is the later energy method.
_REGISTRY_KEYS = {
    "vanilla",
    "librarian",
    "librarian_caveman",
    "librarian_rag",
    "hyperagent",
    "hyperagent_caveman",
    "hyperagent_lastn",
    "hyperagent_librarian",
    "hyperagent_librarian_caveman",
    "hyperagent_librarian_rag",
    "hyperagent_librarian_nopersist",
    "hyperagent_librarian_nopointer",
    "hyperagent_librarian_noscope",
    "hyperagent_librarian_nofresh",
    "hyperagent_exec_librarian",
    "boad",
    "boad_caveman",
    "boad_lastn",
    "boad_librarian",
    "boad_librarian_caveman",
    "boad_librarian_rag",
    "boad_librarian_nopersist",
    "boad_librarian_nopointer",
    "boad_librarian_noscope",
    "boad_librarian_nofresh",
    "thrift",
    "reprise",
    "falcon_validation",
    "falcon_prose",
    "falcon_graph",
    "falcon",
    "boad_librarian_caveman_streak",
}

_SPAN = ("/testbed/pkg/mod.py", 10, 20)


def _signals(**overrides) -> ProgressSignals:
    bits = dict(
        stuck_cap_hit=False,
        tests_blocked=False,
        has_edit=False,
        test_passed_after_edit=False,
        new_span_count=0,
    )
    bits.update(overrides)
    return ProgressSignals(**bits)


def _obs(tool, args, payload, exit_code=None):
    return Observation(
        tool_name=tool,
        args=args,
        payload=payload,
        exec_stats=ExecStats(exit_code=exit_code),
    )


def _action(tool, arguments):
    return {
        "type": "function_call",
        "name": tool,
        "arguments": json.dumps(arguments),
    }


def _turn(agent_type, tools):
    """tools: (tool, obs_args, payload, exit_code, action_args or None)."""
    observations = []
    actions = []
    for spec in tools:
        tool, obs_args, payload, exit_code = spec[:4]
        action_args = spec[4] if len(spec) > 4 else obs_args
        observations.append(_obs(tool, obs_args, payload, exit_code))
        actions.append(_action(tool, action_args))
    return Turn(
        agent_type=agent_type,
        observations=observations,
        parsed_actions=actions,
    )


def _editor(payload="The file /testbed/pkg/mod.py has been edited."):
    return _turn("editor", [(
        "str_replace_editor",
        {"command": "str_replace", "path": "/testbed/pkg/mod.py"},
        payload,
        None,
    )])


def _bash(command, exit_code, payload="", agent_type="executor"):
    return _turn(agent_type, [(
        "bash",
        {"command": command},
        payload,
        exit_code,
    )])


def _submit(agent_type, view_commands, *, args_on_observation=True):
    raw = view_commands if isinstance(view_commands, str) else json.dumps(view_commands)
    action_args = {"result": "found it", "view_commands": raw}
    obs_args = {"view_commands": raw} if args_on_observation else {}
    return _turn(agent_type, [(
        "submit_result",
        obs_args,
        "found it",
        None,
        action_args,
    )])


def _score(turns, diff="", stuck=None):
    return score_progress(collect_signals(turns, diff, stuck or {}))


# ── score_progress ──────────────────────────────────────────────────────

def test_same_bits_replay_to_the_same_reading():
    """covers: AC-1"""
    bits = _signals(has_edit=True, new_span_count=2)
    first = score_progress(bits)
    second = score_progress(bits)
    assert first == second
    assert first.signals == bits


def test_stuck_or_blocked_is_broken_even_when_a_test_passed():
    """covers: AC-2"""
    stuck = score_progress(_signals(
        stuck_cap_hit=True, has_edit=True, test_passed_after_edit=True,
    ))
    blocked = score_progress(_signals(
        tests_blocked=True, has_edit=True, test_passed_after_edit=True,
    ))
    assert stuck.regime == "broken" and stuck.score == 0
    assert blocked.regime == "broken" and blocked.score == 0


def test_no_edit_is_recoverable():
    """covers: AC-3"""
    reading = score_progress(_signals())
    assert reading.regime == "recoverable"
    assert reading.score == 0.25


def test_edit_without_a_later_pass_is_partial():
    """covers: AC-4"""
    reading = score_progress(_signals(has_edit=True, test_passed_after_edit=False))
    assert reading.regime == "partial"
    assert reading.score == 0.6


def test_pass_after_edit_is_done_and_ignores_spans():
    """covers: AC-5"""
    reading = score_progress(_signals(
        has_edit=True, test_passed_after_edit=True, new_span_count=5,
    ))
    assert reading.regime == "done"
    assert reading.score == 1


def test_span_bump_is_capped_and_stays_below_the_next_base():
    """covers: AC-6"""
    recoverable = score_progress(_signals(new_span_count=1))
    capped = score_progress(_signals(new_span_count=50))
    partial = score_progress(_signals(has_edit=True, new_span_count=1))
    partial_cap = score_progress(_signals(has_edit=True, new_span_count=50))
    broken = score_progress(_signals(stuck_cap_hit=True, new_span_count=50))
    assert recoverable.score == pytest.approx(0.27)
    assert capped.score == pytest.approx(0.35)
    assert partial.score == pytest.approx(0.62)
    assert partial_cap.score == pytest.approx(0.7)
    assert broken.score == pytest.approx(0.1)
    assert capped.score < 0.6
    assert partial_cap.score < 1
    assert broken.score < 0.25


def test_negative_span_count_raises():
    """covers: AC-6"""
    with pytest.raises(ValueError):
        score_progress(_signals(new_span_count=-1))


def test_boolean_span_count_raises():
    with pytest.raises(ValueError):
        score_progress(_signals(new_span_count=True))


# ── collect_signals ─────────────────────────────────────────────────────

def test_first_wake_with_no_signals_is_recoverable():
    """covers: AC-3"""
    reading = _score([])
    assert reading.regime == "recoverable"
    assert reading.score == 0.25
    assert reading.signals == _signals()


def test_prose_is_not_an_edit_or_a_test():
    """covers: AC-7"""
    turn = Turn(
        agent_type="planner",
        llm_output_text="I edited the file and pytest passed.",
        observations=[],
    )
    reading = _score([turn])
    assert reading.regime == "recoverable"
    assert reading.signals.has_edit is False
    assert reading.signals.test_passed_after_edit is False


def test_editor_error_and_rejection_are_not_edits():
    error = _editor("Error: old_str did not appear.")
    rejected = _editor("REJECTED: str_replace_editor command='str_replace' is not allowed.")
    assert _score([error]).regime == "recoverable"
    assert _score([rejected]).regime == "recoverable"


def test_successful_editor_view_counts_as_an_edit():
    view = _editor("Here's the result of running `cat -n` on /testbed/pkg/mod.py:\n1\tok")
    reading = _score([view])
    assert reading.regime == "partial"
    assert reading.signals.has_edit is True


def test_non_empty_diff_counts_as_an_edit():
    """covers: AC-7"""
    reading = _score([], diff="diff --git a/pkg/mod.py b/pkg/mod.py\n+x\n")
    assert reading.signals.has_edit is True
    assert reading.regime == "partial"
    blank = _score([], diff=" \n")
    assert blank.signals.has_edit is False


def test_happy_path_edit_then_passing_pytest():
    """covers: AC-3, AC-4, AC-5"""
    none = _score([])
    edited = _score([_editor()])
    passed = _score([_editor(), _bash("pytest -q", 0, "1 passed")])
    assert none.regime == "recoverable" and none.score == 0.25
    assert edited.regime == "partial" and edited.score == 0.6
    assert passed.regime == "done" and passed.score == 1


def test_edit_after_a_pass_returns_to_partial():
    """covers: AC-4"""
    reading = _score([
        _editor(),
        _bash("pytest -q", 0, "1 passed"),
        _editor(),
    ])
    assert reading.regime == "partial"
    assert reading.signals.test_passed_after_edit is False


def test_only_the_latest_test_after_the_edit_sets_the_pass():
    fail_then_pass = _score([
        _editor(),
        _bash("pytest -q", 1, "1 failed"),
        _bash("pytest -q", 0, "1 passed"),
    ])
    pass_then_fail = _score([
        _editor(),
        _bash("pytest -q", 0, "1 passed"),
        _bash("pytest -q", 1, "1 failed"),
    ])
    assert fail_then_pass.regime == "done"
    assert pass_then_fail.regime == "partial"
    assert pass_then_fail.signals.tests_blocked is False


def test_exit_127_blocks_even_after_an_earlier_pass():
    reading = _score([
        _editor(),
        _bash("pytest -q", 0, "1 passed"),
        _bash("pytest -q", 127, "bash: pytest: command not found"),
    ])
    assert reading.regime == "broken"
    assert reading.score == 0
    assert reading.signals.tests_blocked is True


def test_cannot_start_phrases_block_and_other_failures_do_not():
    """covers: AC-7"""
    missing_program = _score([_editor(), _bash("pytest -q", 1, "pytest: command not found")])
    missing_file = _score([_editor(), _bash("pytest -q", 2, "python: No such file or directory")])
    denied = _score([_editor(), _bash("pytest -q", 1, "Permission denied")])
    failed = _score([_editor(), _bash("pytest -q", 1, "1 failed in 0.2s")])
    assert missing_program.signals.tests_blocked is True
    assert missing_file.signals.tests_blocked is True
    assert denied.signals.tests_blocked is True
    assert failed.signals.tests_blocked is False
    assert failed.regime == "partial"


def test_a_passing_test_that_mentions_permission_denied_still_passes():
    reading = _score([
        _editor(),
        _bash("pytest -q", 0, "Permission denied is the assertion text\n1 passed"),
    ])
    assert reading.regime == "done"
    assert reading.signals.tests_blocked is False


def test_blocked_test_before_an_edit_does_not_latch():
    reading = _score([
        _bash("pytest -q", 127, "command not found"),
        _editor(),
    ])
    assert reading.signals.tests_blocked is False
    assert reading.regime == "partial"


def test_blocked_test_with_no_edit_is_broken():
    reading = _score([_bash("pytest -q", 127, "command not found")])
    assert reading.regime == "broken"
    assert reading.signals.has_edit is False


def test_diff_after_a_logged_pass_is_partial():
    reading = _score(
        [_bash("pytest -q", 0, "1 passed")],
        diff="diff --git a/pkg/mod.py b/pkg/mod.py\n+x\n",
    )
    assert reading.signals.has_edit is True
    assert reading.signals.test_passed_after_edit is False
    assert reading.regime == "partial"


@pytest.mark.parametrize("command", [
    "pytest -q",
    "py.test tests",
    "tox -e py",
    "python -m unittest discover",
    "nosetests",
    "nox -s tests",
])
def test_fixed_test_tokens_count(command):
    """covers: AC-7"""
    reading = _score([_editor(), _bash(command, 0, "ok")])
    assert reading.signals.test_passed_after_edit is True


def test_a_bash_command_without_a_test_token_does_not_count():
    reading = _score([
        _editor(),
        _bash("ls /tmp", 0, "ok"),
        _bash("git status", 0, "clean"),
    ])
    assert reading.signals.test_passed_after_edit is False
    assert reading.regime == "partial"


def test_command_text_is_read_from_the_action_when_observation_args_are_empty():
    turn = _turn("executor", [(
        "bash",
        {},
        "1 passed",
        0,
        {"command": "pytest -q"},
    )])
    reading = _score([_editor(), turn])
    assert reading.regime == "done"


def test_same_span_twice_adds_one_and_a_new_span_adds_another():
    """covers: AC-6"""
    first = _submit("librarian", [[*_SPAN]])
    repeat = _submit("librarian", [[*_SPAN], [*_SPAN]])
    fresh = _submit("librarian", [["/testbed/pkg/other.py", 1, 4]])
    once = collect_signals([first, repeat], "", {})
    twice = collect_signals([first, fresh], "", {})
    assert once.new_span_count == 1
    assert twice.new_span_count == 2
    reading = _score([first, fresh])
    assert reading.score == pytest.approx(0.25 + 0.04)


def test_navigator_label_counts_and_a_planner_submit_does_not():
    librarian = collect_signals([_submit("navigator", [[*_SPAN]])], "", {})
    planner = collect_signals([_submit("planner", [[*_SPAN]])], "", {})
    assert librarian.new_span_count == 1
    assert planner.new_span_count == 0


def test_view_commands_live_on_the_action_when_the_observation_args_are_empty():
    turn = _submit("librarian", [[*_SPAN]], args_on_observation=False)
    assert turn.observations[0].args == {}
    signals = collect_signals([turn], "", {})
    assert signals.new_span_count == 1


def test_unparseable_or_absent_view_commands_add_zero_spans():
    bad = _submit("librarian", "{not json")
    missing = _turn("librarian", [(
        "submit_result",
        {},
        "prose only, no spans",
        None,
        {"result": "prose only"},
    )])
    mixed = _submit("librarian", [
        ["/testbed/pkg/mod.py", 1, 2],
        "skip me",
        ["/testbed/pkg/mod.py", "nope", "nope"],
        ["/testbed/pkg/ok.py", 3, 4],
    ])
    assert collect_signals([bad], "", {}).new_span_count == 0
    assert collect_signals([missing], "", {}).new_span_count == 0
    assert collect_signals([mixed], "", {}).new_span_count == 2


def test_dict_turns_match_turn_objects():
    turns = [_editor(), _bash("pytest -q", 0, "1 passed"), _submit("librarian", [[*_SPAN]])]
    as_dicts = [asdict(turn) for turn in turns]
    assert collect_signals(turns, "", {}) == collect_signals(as_dicts, "", {})


def test_stuck_cap_uses_the_delegation_budget():
    at_cap = collect_signals([], "", {"editor": _CONSECUTIVE_STUCK_BUDGET})
    under = collect_signals([], "", {"editor": _CONSECUTIVE_STUCK_BUDGET - 1, "nav": 0})
    assert at_cap.stuck_cap_hit is True
    assert under.stuck_cap_hit is False
    reading = score_progress(ProgressSignals(
        stuck_cap_hit=at_cap.stuck_cap_hit,
        tests_blocked=False,
        has_edit=True,
        test_passed_after_edit=True,
        new_span_count=0,
    ))
    assert reading.regime == "broken"
    assert reading.score == 0


def test_collecting_the_same_turns_twice_is_the_same_score():
    turns = [_editor(), _bash("pytest -q", 1, "1 failed"), _submit("librarian", [[*_SPAN]])]
    first = _score(turns, diff="diff --git a/x b/x\n")
    second = _score(turns, diff="diff --git a/x b/x\n")
    assert first == second


# ── registry ────────────────────────────────────────────────────────────

def test_published_names_still_build_and_no_new_key_appears():
    """covers: AC-8"""
    assert set(AGENT_REGISTRY) == _REGISTRY_KEYS
    for name in _PUBLISHED:
        agent = create_agent(name)
        assert agent is not None
        assert callable(AGENT_REGISTRY[name])


def test_the_reading_hands_back_the_bits():
    """covers: AC-1"""
    bits = _signals(has_edit=True, new_span_count=3)
    reading = score_progress(bits)
    assert reading.signals is bits
    assert reading.regime == "partial"
    assert reading.score == pytest.approx(0.66)


def test_wrong_input_types_are_rejected():
    """covers: AC-7"""
    with pytest.raises(TypeError):
        collect_signals("not a turn list", "", {})
    with pytest.raises(TypeError):
        collect_signals([], None, {})
    with pytest.raises(TypeError):
        collect_signals([], "", ["editor"])
    with pytest.raises(TypeError):
        collect_signals([1], "", {})


def test_editor_then_pytest_inside_one_turn_is_done():
    """covers: AC-5, AC-7"""
    combined = _turn("executor", [
        (
            "str_replace_editor",
            {"command": "str_replace", "path": "/testbed/pkg/mod.py"},
            "The file /testbed/pkg/mod.py has been edited.",
            None,
        ),
        ("bash", {"command": "pytest -q"}, "1 passed", 0),
    ])
    reading = _score([combined])
    assert reading.regime == "done"
    assert reading.score == 1
    assert reading.signals.test_passed_after_edit is True


def test_not_found_text_blocks_when_the_exit_code_is_not_127():
    """covers: AC-2, AC-7"""
    reading = _score([_editor(), _bash("pytest -q", 1, "pytest: not found")])
    assert reading.signals.tests_blocked is True
    assert reading.regime == "broken"
    assert reading.score == 0


def test_every_regime_score_stays_from_zero_to_one():
    """covers: AC-6"""
    shapes = (
        (_signals(stuck_cap_hit=True), 0.25),
        (_signals(), 0.6),
        (_signals(has_edit=True), 1.0),
        (_signals(has_edit=True, test_passed_after_edit=True), None),
    )
    for shape, ceiling in shapes:
        for count in (0, 1, 5, 50):
            reading = score_progress(_signals(
                stuck_cap_hit=shape.stuck_cap_hit,
                tests_blocked=shape.tests_blocked,
                has_edit=shape.has_edit,
                test_passed_after_edit=shape.test_passed_after_edit,
                new_span_count=count,
            ))
            assert 0 <= reading.score <= 1
            if ceiling is None:
                assert reading.score == 1
            else:
                assert reading.score < ceiling


def test_a_json_object_of_view_commands_adds_no_spans():
    """covers: AC-7"""
    signals = collect_signals([_submit("librarian", "{}")], "", {})
    assert signals.new_span_count == 0
