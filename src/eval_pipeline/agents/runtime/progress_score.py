"""Regime and score for one wake, from bits already in the run.

``score_progress`` maps those bits to a regime and a score from 0 to 1.
``collect_signals`` is the only reader of turns, the git diff, and stuck
counts. This module does not register an agent.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Literal, Mapping, Sequence

from eval_pipeline.agents.runtime.turn import Observation, Turn

Regime = Literal["broken", "recoverable", "partial", "done"]

# Decided in spec 0001. Not environment variables.
_TEST_TOKENS = ("pytest", "py.test", "tox", "unittest", "nose", "nox")
_EDITOR_TOOL = "str_replace_editor"
_BASH_TOOL = "bash"
_SUBMIT_TOOL = "submit_result"
# Overlays log the librarian as "librarian". The standalone librarian keeps
# the historical label "navigator" (mas/librarian.py).
_LIBRARIAN_AGENT_TYPES = frozenset({"librarian", "navigator"})

_BASE = {
    "broken": 0.0,
    "recoverable": 0.25,
    "partial": 0.6,
    "done": 1.0,
}
_NEXT_BASE = {
    "broken": 0.25,
    "recoverable": 0.6,
    "partial": 1.0,
}
_SPAN_BUMP = 0.02
_SPAN_CAP = 0.1

# A command that did not start. Exit 127 is decided on its own. These
# phrases cover the same fact when the text says the program is missing,
# the file is missing, or permission was denied.
_CANNOT_START_PHRASES = (
    "command not found",
    ": not found",
    "no such file or directory",
    "permission denied",
)


@dataclass(frozen=True)
class ProgressSignals:
    """The five bits that produce one reading. All required."""

    stuck_cap_hit: bool
    tests_blocked: bool
    has_edit: bool
    test_passed_after_edit: bool
    new_span_count: int


@dataclass(frozen=True)
class ProgressReading:
    """Regime, score, and the bits that produced them."""

    regime: Regime
    score: float
    signals: ProgressSignals


def score_progress(signals: ProgressSignals) -> ProgressReading:
    """Map bits to a regime and a score from 0 to 1.

    The same bits always return the same reading. Broken outranks done,
    partial, and recoverable. A negative span count is a ``ValueError``.
    """
    count = signals.new_span_count
    if type(count) is not int or count < 0:
        raise ValueError("new_span_count must be an integer of 0 or more")

    if signals.stuck_cap_hit or signals.tests_blocked:
        regime: Regime = "broken"
    elif signals.test_passed_after_edit:
        regime = "done"
    elif signals.has_edit:
        regime = "partial"
    else:
        regime = "recoverable"

    return ProgressReading(
        regime=regime,
        score=_score_for(regime, count),
        signals=signals,
    )


def collect_signals(
    turns: Sequence[Turn | Mapping[str, Any]],
    diff_text: str,
    stuck_counts: Mapping[str, int],
) -> ProgressSignals:
    """Read logged turns, the current git diff, and stuck counts.

    Missing or unparseable ``view_commands`` adds no spans. It is not an error.
    """
    if isinstance(turns, (str, bytes)) or not isinstance(turns, Sequence):
        raise TypeError("turns must be a sequence of turn records")
    if not isinstance(diff_text, str):
        raise TypeError("diff_text must be a string")
    if not isinstance(stuck_counts, Mapping):
        raise TypeError("stuck_counts must be a mapping of role to count")

    events = _tool_events(turns)
    last_editor = _last_editor_index(events)
    diff_nonempty = bool(diff_text.strip())
    has_edit = last_editor is not None or diff_nonempty
    latest_test = _latest_test_after_edit(events, last_editor, diff_nonempty)
    test_passed = False
    tests_blocked = False
    if latest_test is not None:
        if latest_test.exit_code == 0 and last_editor is not None:
            test_passed = True
        elif _command_cannot_start(latest_test.exit_code, latest_test.payload):
            tests_blocked = True

    return ProgressSignals(
        stuck_cap_hit=_stuck_cap_hit(stuck_counts),
        tests_blocked=tests_blocked,
        has_edit=has_edit,
        test_passed_after_edit=test_passed,
        new_span_count=_new_span_count(events),
    )


def _score_for(regime: Regime, span_count: int) -> float:
    if regime == "done":
        return 1.0
    bump = min(_SPAN_CAP, _SPAN_BUMP * span_count)
    score = _BASE[regime] + bump
    ceiling = _NEXT_BASE[regime]
    # A non done score stays strictly below the next regime base.
    if score >= ceiling:
        score = math.nextafter(ceiling, 0.0)
    return score


def _stuck_budget() -> int:
    from eval_pipeline.agents.mas._delegation import _CONSECUTIVE_STUCK_BUDGET

    return _CONSECUTIVE_STUCK_BUDGET


def _stuck_cap_hit(stuck_counts: Mapping[str, int]) -> bool:
    budget = _stuck_budget()
    return any(count >= budget for count in stuck_counts.values())


@dataclass(frozen=True)
class _ToolEvent:
    agent_type: str
    tool_name: str
    command: str
    payload: str
    exit_code: int | None
    view_commands: Any


def _tool_events(turns: Sequence[Turn | Mapping[str, Any]]) -> list[_ToolEvent]:
    events: list[_ToolEvent] = []
    for turn in turns:
        agent_type, observations, actions = _unpack_turn(turn)
        for index, obs in enumerate(observations):
            action = actions[index] if index < len(actions) else {}
            action_args = _action_arguments(action)
            tool_name, obs_args, payload, exit_code = _unpack_observation(obs)
            if not tool_name and isinstance(action, Mapping):
                tool_name = str(action.get("name") or "")
            events.append(
                _ToolEvent(
                    agent_type=agent_type,
                    tool_name=tool_name,
                    command=_command_text(obs_args, action_args),
                    payload=payload,
                    exit_code=exit_code,
                    view_commands=_view_commands_raw(obs_args, action_args),
                )
            )
    return events


def _unpack_turn(
    turn: Turn | Mapping[str, Any],
) -> tuple[str, list[Any], list[Any]]:
    if isinstance(turn, Turn):
        return turn.agent_type, list(turn.observations), list(turn.parsed_actions)
    if isinstance(turn, Mapping):
        return (
            str(turn.get("agent_type") or ""),
            list(turn.get("observations") or []),
            list(turn.get("parsed_actions") or []),
        )
    raise TypeError("each turn must be a Turn or a dict")


def _unpack_observation(
    obs: Observation | Mapping[str, Any],
) -> tuple[str, Mapping[str, Any], str, int | None]:
    if isinstance(obs, Observation):
        return obs.tool_name, obs.args or {}, obs.payload or "", obs.exec_stats.exit_code
    if not isinstance(obs, Mapping):
        raise TypeError("each observation must be an Observation or a dict")
    args = obs.get("args") or {}
    if not isinstance(args, Mapping):
        args = {}
    payload = obs.get("payload")
    if payload is None:
        payload = obs.get("output")
    if not isinstance(payload, str):
        payload = "" if payload is None else str(payload)
    stats = obs.get("exec_stats") or {}
    if isinstance(stats, Mapping):
        exit_code = stats.get("exit_code")
    else:
        exit_code = getattr(stats, "exit_code", None)
    return str(obs.get("tool_name") or ""), args, payload, exit_code


def _action_arguments(action: Any) -> dict[str, Any]:
    if not isinstance(action, Mapping):
        return {}
    raw = action.get("arguments")
    if isinstance(raw, str):
        try:
            loaded = json.loads(raw)
        except json.JSONDecodeError:
            return {}
        return dict(loaded) if isinstance(loaded, dict) else {}
    if isinstance(raw, Mapping):
        return dict(raw)
    return {}


def _command_text(obs_args: Mapping[str, Any], action_args: Mapping[str, Any]) -> str:
    for source in (obs_args, action_args):
        command = source.get("command")
        if isinstance(command, str) and command:
            return command
    return ""


def _view_commands_raw(obs_args: Mapping[str, Any], action_args: Mapping[str, Any]) -> Any:
    for source in (action_args, obs_args):
        if "view_commands" not in source:
            continue
        raw = source.get("view_commands")
        if raw is None or raw == "":
            continue
        return raw
    return None


def _last_editor_index(events: Sequence[_ToolEvent]) -> int | None:
    last = None
    for index, event in enumerate(events):
        if _is_editor_success(event):
            last = index
    return last


def _is_editor_success(event: _ToolEvent) -> bool:
    if event.tool_name != _EDITOR_TOOL:
        return False
    text = event.payload.lstrip()
    if text.startswith("Error") or text.startswith("REJECTED"):
        return False
    return True


def _latest_test_after_edit(
    events: Sequence[_ToolEvent],
    last_editor: int | None,
    diff_nonempty: bool,
) -> _ToolEvent | None:
    """The latest test that can set a pass or a cannot run bit.

    A successful editor call places the edit at that point. Only a test
    strictly after it covers the edit. A non empty diff with no editor
    call is an edit seen at collection time, after every logged command,
    so no logged test covers it. With no edit at all, the latest test in
    the log can still show that tests cannot run.
    """
    if last_editor is not None:
        window = events[last_editor + 1 :]
    elif diff_nonempty:
        window = ()
    else:
        window = events
    latest = None
    for event in window:
        if event.tool_name == _BASH_TOOL and _is_test_command(event.command):
            latest = event
    return latest


def _is_test_command(command: str) -> bool:
    return any(token in command for token in _TEST_TOKENS)


def _command_cannot_start(exit_code: int | None, payload: str) -> bool:
    if exit_code == 0:
        return False
    if exit_code == 127:
        return True
    text = payload.casefold()
    return any(phrase in text for phrase in _CANNOT_START_PHRASES)


def _new_span_count(events: Sequence[_ToolEvent]) -> int:
    seen: set[tuple[str, int, int]] = set()
    count = 0
    for event in events:
        if event.agent_type not in _LIBRARIAN_AGENT_TYPES:
            continue
        if event.tool_name != _SUBMIT_TOOL:
            continue
        for triple in _parse_spans(event.view_commands):
            if triple in seen:
                continue
            seen.add(triple)
            count += 1
    return count


def _parse_spans(raw: Any) -> list[tuple[str, int, int]]:
    if raw is None:
        return []
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return []
    if not isinstance(raw, list):
        return []
    spans: list[tuple[str, int, int]] = []
    for entry in raw:
        if not isinstance(entry, (list, tuple)) or len(entry) != 3:
            continue
        path, start, end = entry
        if isinstance(start, bool) or isinstance(end, bool):
            continue
        if isinstance(path, bool) or path is None:
            continue
        try:
            start_i = int(start)
            end_i = int(end)
        except (TypeError, ValueError):
            continue
        spans.append((str(path), start_i, end_i))
    return spans
