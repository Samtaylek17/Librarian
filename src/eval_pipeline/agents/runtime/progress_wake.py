"""Choose a full call, a skip, or a shorter call before one wake.

``choose_wake`` is pure. The same inputs always return the same plan.
The runner computes the flags and the progress reading. This module
does not call the model.
"""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Literal, Mapping, Sequence

from eval_pipeline.agents.runtime.progress_score import (
    ProgressReading,
    _command_cannot_start,
    _is_test_command,
    _tool_events,
    collect_signals,
    score_progress,
)
from eval_pipeline.agents.runtime.turn import ProgressChoice, Turn

Action = Literal["full", "skip", "shorten"]

TOKEN_CAP = 512
SKIP_CAP = 2
NOTE = "This wake may use at most 512 output tokens. Take one next action."

# Set for the model call that is about to be logged. Empty when this
# wake is not a thrift wake.
ACTIVE_CHOICE: ContextVar[WakeChoice | None] = ContextVar(
    "thrift_active_choice", default=None
)


@dataclass(frozen=True)
class WakeChoice:
    """The four fields written onto the turn, plus the cap and the note."""

    action: Action
    regime: str | None
    score: float | None
    rule: str
    max_tokens: int | None = None
    note: str | None = None

    def logged(self) -> ProgressChoice:
        return ProgressChoice(
            action=self.action,
            regime=self.regime,
            score=self.score,
            rule=self.rule,
        )


@dataclass(frozen=True)
class WakeFlags:
    first_test_seen: bool
    new_failure: bool
    previous_was_skip: bool
    previous_shorten_truncated: bool


def choose_wake(
    reading: ProgressReading | None,
    skip_count: int,
    first_test_seen: bool,
    new_failure: bool,
    previous_was_skip: bool,
    previous_shorten_truncated: bool,
) -> WakeChoice:
    """Pick the action for one wake. First matching rule wins.

    A negative ``skip_count`` is a ``ValueError``. A count above 2 is
    treated as 2. The skip count itself is not changed here.
    """
    if type(skip_count) is not int or skip_count < 0:
        raise ValueError("skip_count must be an integer of 0 or more")
    count = SKIP_CAP if skip_count > SKIP_CAP else skip_count

    regime = None if reading is None else reading.regime
    score = None if reading is None else reading.score

    def plan(action: Action, rule: str, shorten: bool = False) -> WakeChoice:
        return WakeChoice(
            action=action,
            regime=regime,
            score=score,
            rule=rule,
            max_tokens=TOKEN_CAP if shorten else None,
            note=NOTE if shorten else None,
        )

    if reading is None:
        return plan("full", "score_unavailable")
    if previous_was_skip:
        return plan("full", "retry_after_skip")
    if previous_shorten_truncated:
        return plan("full", "truncated_shorten")
    if new_failure:
        return plan("full", "new_failure")
    if not first_test_seen:
        return plan("full", "first_test_unseen")
    if regime in ("broken", "recoverable"):
        return plan("full", "regime_full")
    if regime == "partial":
        return plan("shorten", "partial_shorten", shorten=True)
    if regime == "done" and count >= SKIP_CAP:
        return plan("shorten", "skip_cap_spent", shorten=True)
    if regime == "done":
        return plan("skip", "done_skip")
    return plan("full", "regime_full")


def reading_or_none(
    turns: Sequence[Turn | Mapping[str, Any]],
    diff_text: str,
    stuck_counts: Mapping[str, int],
) -> ProgressReading | None:
    """Run the progress score. Any failure becomes a missing reading."""
    try:
        return score_progress(collect_signals(turns, diff_text, stuck_counts))
    except Exception:
        return None


def flags_from_turns(turns: Sequence[Turn | Mapping[str, Any]]) -> WakeFlags:
    """Read the five flags off logged turns. Does not score them."""
    events = _tool_events(list(turns))
    first_test_seen = any(
        event.tool_name == "bash" and _is_test_command(event.command)
        for event in events
    )
    previous = turns[-1] if turns else None
    action = _choice_action(previous)
    return WakeFlags(
        first_test_seen=first_test_seen,
        new_failure=any(
            _is_error_event(event) for event in _tool_events(_since_last_full(turns))
        ),
        previous_was_skip=action == "skip",
        previous_shorten_truncated=(
            action == "shorten" and _output_tokens(previous) >= TOKEN_CAP
        ),
    )


def count_skips(turns: Sequence[Turn | Mapping[str, Any]]) -> int:
    """How many logged choices are skips, clamped to 0 through 2."""
    found = sum(1 for turn in turns if _choice_action(turn) == "skip")
    if found < 0:
        return 0
    return SKIP_CAP if found > SKIP_CAP else found


def plan_wake(
    turns: Sequence[Turn | Mapping[str, Any]],
    diff_text: str,
    stuck_counts: Mapping[str, int],
    skip_count: int,
) -> WakeChoice:
    """Flags, then the score, then the choice. A score error still chooses."""
    flags = flags_from_turns(turns)
    reading = reading_or_none(turns, diff_text, stuck_counts)
    return choose_wake(
        reading,
        skip_count,
        flags.first_test_seen,
        flags.new_failure,
        flags.previous_was_skip,
        flags.previous_shorten_truncated,
    )


def append_note(prompt: Any, note: str = NOTE) -> Any:
    """Append a newline and the note as the last bytes. Earlier items stay put."""
    suffix = "\n" + note
    if isinstance(prompt, str):
        return prompt + suffix
    if not isinstance(prompt, list):
        return prompt
    items = list(prompt)
    if not items:
        return [{"role": "user", "content": note}]
    last = items[-1]
    if isinstance(last, dict) and isinstance(last.get("content"), str):
        copied = dict(last)
        copied["content"] = copied["content"] + suffix
        items[-1] = copied
        return items
    items.append({"role": "user", "content": note})
    return items


def _choice_action(turn: Turn | Mapping[str, Any] | None) -> str | None:
    if turn is None:
        return None
    if isinstance(turn, Turn):
        choice = turn.progress_choice
    elif isinstance(turn, Mapping):
        choice = turn.get("progress_choice")
    else:
        return None
    if choice is None:
        return None
    if isinstance(choice, ProgressChoice):
        return choice.action
    if isinstance(choice, Mapping):
        action = choice.get("action")
        return action if isinstance(action, str) else None
    return None


def _output_tokens(turn: Turn | Mapping[str, Any] | None) -> int:
    if isinstance(turn, Turn):
        stats = turn.llm_stats
        if stats is None:
            return 0
        return int(stats.output_tokens or 0)
    if isinstance(turn, Mapping):
        stats = turn.get("llm_stats") or {}
        if isinstance(stats, Mapping):
            return int(stats.get("output_tokens") or 0)
    return 0


def _since_last_full(
    turns: Sequence[Turn | Mapping[str, Any]],
) -> list[Turn | Mapping[str, Any]]:
    start = 0
    for index, turn in enumerate(turns):
        if _choice_action(turn) == "full":
            start = index
    return list(turns[start:])


def _is_error_event(event: Any) -> bool:
    """A non zero exit, or an observation spec 0001 already treats as an error."""
    if event.exit_code not in (None, 0):
        return True
    text = (event.payload or "").lstrip()
    if text.startswith("Error") or text.startswith("REJECTED"):
        return True
    return _command_cannot_start(event.exit_code, event.payload or "")
