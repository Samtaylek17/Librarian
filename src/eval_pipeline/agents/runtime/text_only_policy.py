"""Per-agent policy for handling text-only LLM responses.

Different agent roles need different responses to a turn that emitted
message content but no tool_call:

  - file_agent / vanilla single-agent: text IS the answer. Terminate
    and return ``result.final_output``. Matches upstream openhands
    ``MessageAction(wait_for_response=True) → STOPPED`` in autonomous mode.

  - orchestrator (BOAD, HyperAgent planner, etc.): text-only on the
    first turn means "I thought but didn't act". A user-nudge retry is
    needed; without it the orchestrator dies before delegating to any
    sub-agent.

A policy is a small object passed to ``safe_runner_run`` via
``text_only_policy=...``. Defaults to :class:`TerminatePolicy`
(matches upstream OH).
"""

from __future__ import annotations

from typing import Any


class TextOnlyPolicy:

    def handle(self, result, attempt_n: int):
        return ("terminate", None)


class TerminatePolicy(TextOnlyPolicy):
    pass


class NudgePolicy(TextOnlyPolicy):

    DEFAULT_MESSAGE = (
        "Your previous response had no tool call. Please take an action "
        "by calling one of the available tools — do not just describe "
        "what you would do."
    )

    def __init__(self, max_retries: int = 2, message: str | None = None) -> None:
        self.max_retries = max_retries
        self.message = message or self.DEFAULT_MESSAGE

    def handle(self, result, attempt_n: int):
        if attempt_n >= self.max_retries:
            return ("terminate", None)
        from agents.items import ItemHelpers
        new_input = ItemHelpers.input_to_new_input_list(result.input)
        for item in result.new_items:
            try:
                new_input.append(item.to_input_item())
            except Exception:
                pass
        new_input.append({"role": "user", "content": self.message})
        return ("retry", new_input)


def _continue_input(result: Any, message: str) -> list:
    """The run's conversation so far, plus one user message."""
    from agents.items import ItemHelpers
    new_input = ItemHelpers.input_to_new_input_list(result.input)
    for item in result.new_items:
        try:
            new_input.append(item.to_input_item())
        except Exception:
            pass
    new_input.append({"role": "user", "content": message})
    return new_input


def _is_tool_call_item(item: Any) -> bool:
    name = type(item).__name__
    return "ToolCall" in name and "Output" not in name


def _output_items(response: Any) -> list:
    return list(getattr(response, "output", None) or [])


def _is_function_call(out: Any) -> bool:
    kind = out.get("type") if isinstance(out, dict) else getattr(out, "type", None)
    return kind in ("function_call", "custom_tool_call")


# Spec 0012: the orchestrator's streak policy. Limits are fixed by the spec.
STREAK_LIMIT = 2
EPISODE_NUDGE_CAP = 10
STREAK_NUDGE_MESSAGE = (
    NudgePolicy.DEFAULT_MESSAGE + " If your change is complete, call `submit`."
)


class _TurnCounter:
    """Run hooks child that counts every orchestrator model call. It is
    never reset by a stuck rollback, so reruns share one turn budget."""

    def __init__(self, policy: "StreakNudgePolicy") -> None:
        self._policy = policy

    async def on_llm_end(self, context, agent, response) -> None:
        self._policy.turns_used += 1


class StreakNudgePolicy(TextOnlyPolicy):
    """Two nudges per streak of text only turns, at most 10 per episode
    (spec 0012, AC-93 to AC-97, AC-104).

    ``attempt_n`` is ignored: the policy keeps its own counts, outside the
    conversation history, so a stuck rollback never resets them. When a
    text only turn can't be nudged, ``on_final`` (FALCON's submit gate)
    decides: ``"continue"`` sends ``reminder`` and starts a new streak
    without counting toward the cap; anything else ends the run. With no
    ``on_final`` (the control), the final end ends the run.
    """

    counts_turns = True

    def __init__(self, on_final=None, reminder: str | None = None) -> None:
        self.on_final = on_final
        self.reminder = reminder
        self.streak = 0
        self.nudges = 0
        self.empty_turns = 0
        self.streak_ends = 0
        self.cap_reached = False
        self.turns_used = 0
        self.end = "error"

    # ── turn budget (AC-104) ─────────────────────────────────────────────
    def turn_counter(self) -> _TurnCounter:
        return _TurnCounter(self)

    def turns_left(self, max_turns: int) -> int:
        return int(max_turns) - self.turns_used

    # ── what counts as a text only end (AC-93) ───────────────────────────
    @staticmethod
    def _last_response(result: Any):
        responses = getattr(result, "raw_responses", None) or []
        return responses[-1] if responses else None

    def is_empty(self, result: Any) -> bool:
        last = self._last_response(result)
        if last is not None:
            return not _output_items(last)
        return not (getattr(result, "new_items", None) or [])

    def ended_without_tool_call(self, result: Any) -> bool:
        """True when the run's last model response called no tool: it
        ended on text, on reasoning only, or with no output item."""
        last = self._last_response(result)
        if last is not None:
            return not any(_is_function_call(o) for o in _output_items(last))
        new_items = getattr(result, "new_items", None) or []
        if not new_items:
            return True
        return _terminated_without_tool_call(result)

    # ── decisions ────────────────────────────────────────────────────────
    def note_tool_end(self) -> None:
        self.end = "submit_call"

    async def handle(self, result, attempt_n: int):
        if self.is_empty(result):
            self.empty_turns += 1
        if any(_is_tool_call_item(i) for i in (getattr(result, "new_items", None) or [])):
            self.streak = 0
        if self.streak < STREAK_LIMIT and self.nudges < EPISODE_NUDGE_CAP:
            self.streak += 1
            self.nudges += 1
            return ("retry", _continue_input(result, STREAK_NUDGE_MESSAGE))
        self.streak_ends += 1
        if self.streak < STREAK_LIMIT:
            self.cap_reached = True
        if self.on_final is not None and await self.on_final() == "continue":
            self.streak = 0
            return ("retry", _continue_input(result, self.reminder or STREAK_NUDGE_MESSAGE))
        self.end = "text_end"
        return ("terminate", None)

    def record(self) -> dict[str, Any]:
        return {
            "policy": "streak", "nudges": self.nudges, "empty_turns": self.empty_turns,
            "streak_ends": self.streak_ends, "cap_reached": self.cap_reached, "end": self.end,
        }


def _terminated_without_tool_call(result: Any) -> bool:
    new_items = getattr(result, "new_items", []) or []
    if not new_items:
        return False
    for item in reversed(new_items):
        name = type(item).__name__
        if "ToolCall" in name and "Output" not in name:
            return False
        if "MessageOutputItem" in name or "ReasoningItem" in name:
            return True
    return False
