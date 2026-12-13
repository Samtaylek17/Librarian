"""Episode scoped result reuse for the Reprise benchmark arm."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

from agents.models.interface import Model

from eval_pipeline.agents.runtime.turn import LedgerDecision
from eval_pipeline.agents.stuck_detection import CmdOutputObservation, ToolOutputObservation
from eval_pipeline.agents.tools._state import (
    REPRISE_PROMPT_SUFFIX,
    REPRISE_TOOL_DECISION,
    _LAST_TOOL_EVENT_PAIR,
)

# Match complete, simple commands. The original tool still controls execution.
_PATH = r"[A-Za-z0-9_./+~-]+"
_READ = re.compile(
    rf"(?:cat(?: -n)?|(?:head|tail)(?: -n [0-9]+)?|ls(?: -l)?) (?:-- )?({_PATH})"
)
_RANGE = re.compile(rf"sed -n '[0-9]+(?:,[0-9]+)?p' ({_PATH})")
_TEST = re.compile(
    r"(?:(?:python(?:3)? -m )?pytest|py\.test|python(?:3)? -m unittest|tox|nose|nosetests|nox)"
    r"(?: [A-Za-z0-9_./:=+@,-]+)*"
)


def _workspace_path(path: str, cwd: str, root: str) -> bool:
    candidate = PurePosixPath(cwd) / path
    return (
        ".." not in candidate.parts
        and "~" not in path
        and candidate.is_relative_to(PurePosixPath(root))
    )


def classify(name: str, args: dict, cwd: str | None, root: str) -> str | None:
    """Return a reusable operation kind, or None for a potential mutation."""
    if not cwd or not PurePosixPath(cwd).is_absolute():
        return None
    command = args.get("command")
    if not isinstance(command, str):
        return None
    if name == "str_replace_editor":
        path = args.get("path")
        if (
            command == "view"
            and isinstance(path, str)
            and re.fullmatch(_PATH, path)
            and _workspace_path(path, cwd, root)
            and not any(args.get(k) is not None for k in (
                "file_text", "old_str", "new_str", "insert_line",
            ))
            and not args.get("enable_linting")
        ):
            return "read"
        return None
    if name != "bash":
        return None
    match = _READ.fullmatch(command) or _RANGE.fullmatch(command)
    if match and not match[1].startswith("-") and _workspace_path(match[1], cwd, root):
        return "read"
    if _TEST.fullmatch(command) and _workspace_path(cwd, cwd, root):
        return "test"
    return None


@dataclass
class LedgerEntry:
    label: str
    result: str
    events: tuple
    source_agent: str
    source_turn: int
    replayed: bool = False


class EpisodeLedger:
    def __init__(self, runner: Any, work_dir: str):
        self.runner = runner
        self.work_dir = work_dir
        self.generation = 0
        self.entries: dict[tuple[str, str], LedgerEntry] = {}
        self.lock = asyncio.Lock()

    def _invalidate(self) -> None:
        self.generation += 1
        self.entries.clear()

    def _source(self, role: str, call_id: str) -> tuple[str, int] | None:
        log = getattr(self.runner, "call_log", None)
        for turn in reversed(log.turns if log else ()):
            if turn.agent_type == role and any(
                action.get("call_id") == call_id for action in turn.parsed_actions
            ):
                return turn.agent_id, turn.turn_index
        return None

    def summary(self, role: str) -> str:
        lines = ["Recent tool results in this workspace. Reuse when sufficient; rerun if you need fresh evidence."]
        for (entry_role, _), entry in reversed(self.entries.items()):
            if entry_role != role:
                continue
            status = "already replayed" if entry.replayed else "available to replay"
            line = f"{entry.label[:180]} | successful | {entry.source_agent}:{entry.source_turn} | {status}"
            if len(lines) == 9 or sum(len(s) + 1 for s in lines) + len(line) > 1500:
                break
            lines.append(line)
        return "\n".join(lines) if len(lines) > 1 else ""

    def wrap_tools(self, tools: list, role: str) -> None:
        for tool in tools:
            if tool.name in {"bash", "str_replace_editor"}:
                tool.on_invoke_tool = self._wrap(tool.name, tool.on_invoke_tool, role)

    def _wrap(self, name: str, invoke, role: str):
        async def wrapped(ctx, raw_input):
            # Serialize workspace tools across roles, including mutations, so a
            # replay cannot race a write or record a result under a later epoch.
            async with self.lock:
                REPRISE_TOOL_DECISION.set(None)
                _LAST_TOOL_EVENT_PAIR.set(None)
                try:
                    args = json.loads(raw_input)
                    cwd = (
                        self.work_dir if name == "str_replace_editor" else
                        getattr(self.runner.docker, "_runtime_cwd", None)
                    )
                    kind = classify(name, args, cwd, self.work_dir)
                    canonical = json.dumps([name, cwd, args], sort_keys=True)
                    fingerprint = hashlib.sha256(canonical.encode()).hexdigest()
                    key = (role, fingerprint)
                    entry = self.entries.get(key) if kind else None
                except Exception:
                    kind, fingerprint, entry = None, None, None

                if entry is not None and not entry.replayed:
                    entry.replayed = True
                    # Both the call logger and the stuck detector consume this.
                    _LAST_TOOL_EVENT_PAIR.set(entry.events)
                    REPRISE_TOOL_DECISION.set(LedgerDecision(
                        "replay", "cached_success", fingerprint, self.generation,
                        entry.source_agent, entry.source_turn,
                    ))
                    return entry.result

                if kind is None or kind == "test":
                    self._invalidate()
                reason = (
                    "potential_mutation" if kind is None else
                    "test_execution" if kind == "test" else
                    "replay_spent" if entry else "cache_miss"
                )
                REPRISE_TOOL_DECISION.set(LedgerDecision(
                    "execute" if kind else "bypass", reason, fingerprint, self.generation,
                ))
                result = await invoke(ctx, raw_input)
                try:
                    pair = _LAST_TOOL_EVENT_PAIR.get()
                    source = self._source(role, ctx.tool_call_id)
                    if kind and pair and source and isinstance(result, str):
                        obs = pair[1]
                        success = (
                            isinstance(obs, CmdOutputObservation) and obs.exit_code == 0
                            if name == "bash" else isinstance(obs, ToolOutputObservation)
                        )
                        if success:
                            label = args["command"] if name == "bash" else f'view {args["path"]}'
                            self.entries[key] = LedgerEntry(
                                label, result, pair, *source,
                                replayed=bool(entry and entry.replayed and kind == "read"),
                            )
                except Exception:
                    # A completed tool may have side effects. Never rerun it here.
                    pass
                return result
        return wrapped


class RepriseModel:
    def __init__(self, inner, ledger: EpisodeLedger, role: str):
        self._inner = inner
        self._ledger = ledger
        self._role = role

    async def get_response(self, system_instructions, input, *args, **kwargs):
        suffix = self._ledger.summary(self._role)
        if suffix:
            items = [{"role": "user", "content": input}] if isinstance(input, str) else input
            input = [*items, {"role": "user", "content": suffix}]
        REPRISE_PROMPT_SUFFIX.set(None)
        response = await self._inner.get_response(system_instructions, input, *args, **kwargs)
        REPRISE_PROMPT_SUFFIX.set(suffix or None)
        return response

    def __getattr__(self, name):
        return getattr(self._inner, name)


Model.register(RepriseModel)
