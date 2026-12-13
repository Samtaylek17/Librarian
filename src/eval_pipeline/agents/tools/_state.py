from __future__ import annotations

import contextvars
import json

from eval_pipeline.agents.runtime.turn import LedgerDecision


# to build typed history entries (matching upstream OH stuck.py
_LAST_TOOL_EVENT_PAIR: contextvars.ContextVar = contextvars.ContextVar(
    "last_tool_event_pair", default=None,
)
REPRISE_TOOL_DECISION: contextvars.ContextVar[LedgerDecision | None] = (
    contextvars.ContextVar("reprise_tool_decision", default=None)
)
REPRISE_PROMPT_SUFFIX: contextvars.ContextVar[str | None] = (
    contextvars.ContextVar("reprise_prompt_suffix", default=None)
)


def _canonical_args(d: dict) -> str:
    try:
        clean = {k: v for k, v in d.items() if v is not None}
        return json.dumps(clean, sort_keys=True, default=str)
    except Exception:
        return repr(d)
