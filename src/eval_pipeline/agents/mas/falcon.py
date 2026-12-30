"""FALCON runner (spec 0004): Caveman BOAD Librarian plus isolated validation.

Every mode gives ``validate_patch`` to the orchestrator and the ordinary
issue analyzer: it captures the candidate container, runs explicit setup and
the validation command in a disposable sibling container, classifies the
result with a named adapter, and records deterministic round eligibility.
What an eligible failure then gets depends on the mode, fixed by the
registry key:

- ``validation`` (``falcon_validation``): no diagnosis; the reserved round is
  recorded as declined, so uptake and allowance semantics match the others.
- ``prose`` (``falcon_prose``): the graph arms' request and checks, but the
  accepted graph is returned as text and never run (spec 0009).
- ``fixed`` (``falcon_graph``): an executable graph, fixed probe order.
- ``ranked`` (``falcon``): the same graph, separation per estimated second,
  with the zero separation stop.

The original control's prompts and tools are untouched: this runner only
uses the no-op hooks on :class:`BOADLibrarianMASRunner`.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections import Counter
import logging
import os
import tempfile
import time
import uuid
from functools import cached_property
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from agents import function_tool
from agents.agent import ToolsToFinalOutputResult
from agents.tool_context import ToolContext

from eval_pipeline.agents.bases.delegation import invoke_agent_logged
from eval_pipeline.agents.execution.falcon_sandbox import (
    PREAMBLE_DIGEST,
    FalconCaptureBlocked,
    ProbeFiles,
    Snapshot,
    FalconQuarantine,
    FalconSandbox,
    IsolatedResult,
    LedgerEntry,
    new_episode_id,
    settle,
)
from eval_pipeline.agents.mas.boad_librarian import (
    BOADLibrarianConfig,
    BOADLibrarianMASRunner,
)
from eval_pipeline.agents.runtime import CreateMode
from eval_pipeline.agents.runtime.agent_registry import current_agent_id
from eval_pipeline.agents.runtime.falcon_calibration import CostEstimates
from eval_pipeline.agents.runtime.falcon_graph import (
    POLICY_FIXED,
    POLICY_RANKED,
    Graph,
    GraphRejected,
    Traversal,
    build_context,
    dependency_manifest,
    evidence_card,
    prose_card,
    instrumentation_plan,
    parse_observation,
    parse_submission,
    verified_spans,
)
from eval_pipeline.agents.runtime.falcon_related import (
    OUTDATED_NOTE,
    RELATED_TESTS_REMINDER,
    RELATED_TESTS_TEMPLATE,
    CountedFiles,
    FileRun,
    SlowFiles,
    batch_script,
    check_record,
    check_seconds,
    detect_runner,
    failure_block,
    file_command,
    new_failures,
    parse_batch,
    render_message,
    render_reminder,
    select_files,
)
from eval_pipeline.agents.runtime.safe_run import safe_runner_run
from eval_pipeline.agents.runtime.falcon import (
    FALCON_MODES,
    SCHEMA_VERSION,
    SUBMIT_REMINDER,
    VALIDATION_KINDS,
    DiagnosticRound,
    FalconLimits,
    GateDecision,
    ReadProvenance,
    RoundAllowance,
    RoundTrigger,
    ValidationEvent,
    Workspace,
    classify,
    decide_gate,
    render_diff,
    parse_workspace_tar,
)

logger = logging.getLogger(__name__)

DIAGNOSTIC_MODES = ("prose", "fixed", "ranked")
GRAPH_MODES = ("fixed", "ranked")
POLICIES = {"prose": None, "fixed": POLICY_FIXED, "ranked": POLICY_RANKED}

# Frozen instruction block (spec 0004): role neutral, appended to the
# orchestrator's and the ordinary issue analyzer's system prompts before the
# Caveman overlay. Digests are recorded in episode metadata.
VALIDATION_BLOCK = """

<VALIDATION>
You MUST call `validate_patch` to check a candidate change before reporting or submitting it, and again after every further source change. Only `validate_patch` counts as validation: test runs done through bash do not. Changes that were committed with git are still candidate changes.
`validate_patch` runs your command in a disposable copy of the current repository at {work_dir}; nothing it writes reaches your workspace.
- kind="pytest" or kind="unittest": a test runner command. Use these only if that runner is installed.
- kind="reproduction": a script that prints a literal failure_marker string only while the bug is present and exits nonzero, and exits 0 once fixed. Use this when no test runner is available.
- setup_command runs first, in the same shell as the command. That shell starts like a fresh bash session of yours: your shell startup files run, so the default environment is already active. It has no network. Files you installed or edited carry over; exports, cd, or environment activations you typed later in bash do not, so put those in setup_command.
Plain bash remains available for exploring and setting up.{extra}
</VALIDATION>"""
ORCHESTRATOR_EXTRA = (
    "\nIf you submit a changed source that was never validated, the submit may be "
    "returned to you once with a reminder."
)


# Diagnostic mode of the issue analyzer (spec 0004, "Round lifecycle and
# diagnostic context"). Identical for every graph arm, so only the probe
# selection policy differs between them. Digest recorded per episode.
DIAGNOSTIC_SYSTEM = """\
You are the issue analyzer, in diagnostic mode. A candidate change failed a validation. Propose two or three competing explanations for the failure and a small graph of cheap experiments (probes) that tell them apart. The host runs the probes in disposable copies of the repository and follows your branches without asking you again.

<pr_description>
{problem_statement}
</pr_description>

You have exactly one tool, `submit_diagnostic_graph`. Call it once with one JSON object and do nothing else. In this mode you cannot read files, run commands, or edit code: use only the context you are given. If that context is not enough to write useful probes, submit a decline instead of guessing file contents.

Graph:
{{"decision": "graph",
 "hypotheses": [{{"id": "h1", "explanation": "...", "predictions": {{"p1": "yes"}}, "evidence": []}}],
 "root": ["p1"],
 "probes": [{{"id": "p1", "command": "python falcon_probe_p1.py", "cost_family": "python_reproduction", "labels": ["yes", "no"], "branches": {{"yes": [], "no": ["p2"]}}, "dependencies": ["pkg/mod.py"], "instrumentation": [{{"op": "create_file", "path": "falcon_probe_p1.py", "content": "import json\\nfrom pkg.mod import parse\\nout = parse('')\\nprint('FALCON_OBSERVATION=' + json.dumps({{'value': 'yes' if out is None else 'no', 'evidence': repr(out)[:200]}}))\\n"}}]}},
  {{"id": "p2", "command": "python falcon_probe_p2.py", "cost_family": "inspection", "labels": ["present", "absent"], "branches": {{"present": [], "absent": []}}, "dependencies": ["pkg/mod.py"], "instrumentation": [{{"op": "create_file", "path": "falcon_probe_p2.py", "content": "import json\\nsrc = open('pkg/mod.py').read()\\nv = 'present' if 'strict=True' in src else 'absent'\\nprint('FALCON_OBSERVATION=' + json.dumps({{'value': v, 'evidence': v}}))\\n"}}]}}]}}
Decline:
{{"decision": "decline", "reason": "..."}}

Rules:
- 2 or 3 hypotheses and at most 6 probes. Ids start with a letter, then letters, digits, or _.
- Each hypothesis predicts, per probe, one of that probe's labels or "unknown". A probe is useful when hypotheses predict different labels for it.
- A probe's command runs from the repository root, after the failed validation's setup_command in the same shell, in a fresh copy of the repository as it was when the validation failed. It must print exactly one line FALCON_OBSERVATION={{"value": "<one of its labels>", "evidence": "<short text>"}} and exit 0. Anything else counts as unknown.
- A probe is dropped before anything runs unless the text FALCON_OBSERVATION= appears in its command, in a file it creates with instrumentation and runs by name in its command, or in the new text of a replace_text. The safest way is a small Python script you create with instrumentation and run from the command, as in the example, so its JSON needs no shell quoting.
- cost_family: "inspection" (reads state), "python_reproduction" (runs a short Python snippet), or "targeted_test" (runs one or a few tests).
- labels are the probe's possible outcomes ("unknown" is reserved and implicit). branches give, for each label, the probe ids to consider next (may be empty). After an observation, that label's branch replaces the candidates. The graph must not loop.
- root lists the probes to consider first. The host chooses which candidate runs next.
- dependencies: repository relative files the probe relies on. instrumentation is optional: {{"op": "create_file", "path": "...", "content": "..."}} or {{"op": "replace_text", "path": "...", "old": "<text that occurs exactly once>", "new": "..."}}. It changes only the disposable copy.
- Each probe starts from the same copy and never sees another probe's files.
"""
DIAGNOSTIC_INPUT = "{context}\nCall submit_diagnostic_graph now."


def validation_block(work_dir: str, role: str) -> str:
    return VALIDATION_BLOCK.format(
        work_dir=work_dir, extra=ORCHESTRATOR_EXTRA if role == "orchestrator" else "",
    )


def _digest(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()


@dataclass
class FalconConfig(BOADLibrarianConfig):
    falcon_mode: str = "validation"
    falcon_limits: dict | None = None
    falcon_calibration_path: str | None = None
    falcon_artifact_dir: str = "falcon"


# Parity mode (spec 0007): every validation also runs through the commit path
# and ``docker diff``. Such an episode never counts for energy or scores.
PARITY_ENV = "FALCON_CAPTURE_PARITY"


def capture_parity_enabled() -> bool:
    return os.environ.get(PARITY_ENV) == "1"


class _EpisodeState:
    def __init__(self, *, mode: str, limits: FalconLimits, sandbox: FalconSandbox,
                 artifact_dir: Path, deadline: float, bash_timeout: float,
                 max_observation_length: int):
        self.mode = mode
        self.limits = limits
        self.sandbox = sandbox
        self.episode_id = sandbox.ledger.episode_id
        self.artifact_dir = artifact_dir
        self.deadline = deadline
        self.bash_timeout = bash_timeout
        self.max_observation_length = max_observation_length
        # One episode scheduling lock for every new-arm workspace tool,
        # read provenance capture, validation, and snapshot capture.
        self.lock = asyncio.Lock()
        self.initial: Workspace | None = None
        self.initial_error: str | None = None
        self.initial_seconds: float | None = None
        self.allowance: RoundAllowance | None = None
        self.validations: list[ValidationEvent] = []
        self.rounds: list[DiagnosticRound] = []
        self.provenance: list[ReadProvenance] = []
        self.quarantine: str | None = None
        self.cleanup_problems: list[str] = []
        self.gate_decisions: list[GateDecision] = []
        self.withheld_call_ids: set[str] = set()
        self.instruction_digests: dict[str, str] = {}
        self.capture_parity = capture_parity_enabled()
        # Ranked arm only: the cost estimates every round used (spec 0004,
        # "Fixed limits and policy"); null in the other arms.
        self.calibration: dict[str, Any] | None = None
        # Spec 0008: the original code never changes, so each test file's
        # recognized result on it is kept for the episode.
        self.original_runs: dict[str, FileRun] = {}
        self.slow_files = SlowFiles()

    @cached_property
    def counted(self) -> CountedFiles:
        """Which files the related check looks at, fixed by ``initial``."""
        return CountedFiles(self.initial)

    def to_dict(self) -> dict[str, Any]:
        eligible = [v for v in self.validations if (v.trigger or {}).get("eligible")]
        checks = [v.related_check for v in self.validations if v.related_check]
        return {
            "schema_version": SCHEMA_VERSION,
            "episode_id": self.episode_id,
            "mode": self.mode,
            "capture_parity": self.capture_parity,
            "limits": asdict(self.limits),
            "calibration": self.calibration,
            "initial": {
                "repair_fingerprint": self.initial.repair_fingerprint if self.initial else None,
                "freshness_digest": self.initial.freshness_digest if self.initial else None,
                "n_entries": len(self.initial.entries) if self.initial else None,
                "seconds": self.initial_seconds,
                "error": self.initial_error,
                "artifact": "initial_workspace.tar" if self.initial else None,
            },
            "coverage": {
                "validations": len(self.validations),
                "completed": sum(v.status == "completed" for v in self.validations),
                # Spec 0005: host startup failures, kept apart from setup_failed.
                "environment_failed": sum(v.status == "environment_failed" for v in self.validations),
                "recognized_failures": sum(v.recognized_failure for v in self.validations),
                "eligible_failures": len(eligible),
                "triggered_rounds": len(self.rounds),
                "validations_by_role": dict(Counter(v.caller_role for v in self.validations)),
                "validations_by_role_status": {
                    f"{r}:{s}": n for (r, s), n in sorted(
                        Counter((v.caller_role, v.status) for v in self.validations).items())
                },
                "gate_decisions": {
                    f"{d}:{r}": n for (d, r), n in sorted(
                        Counter((g.decision, g.reason) for g in self.gate_decisions).items())
                },
                "submits_withheld": sum(g.decision == "withheld" for g in self.gate_decisions),
                # Spec 0012: decisions by trigger, for the AC-101 smoke report.
                "gate_decisions_by_trigger": {
                    f"{t}:{d}": n for (t, d), n in sorted(
                        Counter((g.trigger, g.decision) for g in self.gate_decisions).items())
                },
                # Spec 0006: how often the model misses the observation contract.
                "probes_dropped": sum(len(r.dropped_probes) for r in self.rounds),
                # Spec 0009, AC-59: prose cards cut at the cap, read per arm.
                "prose_cards_truncated": sum(bool(r.prose and r.prose.get("truncated"))
                                             for r in self.rounds),
                "rounds_by_terminal_reason": dict(sorted(Counter(
                    _reason_key(r.terminal_reason) for r in self.rounds if r.terminal_reason
                ).items())),
                # Spec 0007: which capture path ran, why, and what it cost.
                "validations_by_capture_method": dict(sorted(Counter(
                    v.capture_method for v in self.validations if v.capture_method).items())),
                "validations_by_fallback_reason": dict(sorted(Counter(
                    v.fallback_reason for v in self.validations if v.fallback_reason).items())),
                "capture_seconds_total": sum(v.capture_seconds or 0.0 for v in self.validations),
                "clone_prepare_seconds_total": (
                    sum(v.clone_prepare_seconds or 0.0 for v in self.validations)
                    + sum((x or {}).get("clone_prepare_seconds") or 0.0 for r in self.rounds
                          for x in (r.reproduction, *r.probe_results))
                ),
                **({
                    "parity_comparisons": dict(sorted(Counter(
                        v.parity["comparison"] for v in self.validations if v.parity).items())),
                    "parity_scan_checks": dict(sorted(Counter(
                        v.parity["scan_check"] for v in self.validations if v.parity).items())),
                } if self.capture_parity else {}),
                # Spec 0008: the related test check, and what opened each round.
                "related_checks": {
                    "completed": sum(c["status"] == "completed" for c in checks),
                    "skipped": dict(sorted(Counter(
                        c["skip_reason"] for c in checks if c["status"] == "skipped").items())),
                    "errors": sum(c["status"] == "error" for c in checks),
                    "with_new_failures": sum(bool(c["new_failures"]) for c in checks),
                    "seconds_total": sum(c["total_seconds"] or 0.0 for c in checks),
                },
                "rounds_by_trigger_source": dict(sorted(Counter(
                    r.trigger_source for r in self.rounds).items())),
                "probe_unknown_reasons": dict(sorted(Counter(
                    _unknown_key(x.get("error_reason")) for r in self.rounds
                    for x in r.probe_results if x.get("status") == "unknown"
                ).items())),
            },
            "instruction_digests": self.instruction_digests,
            "environment_preamble_digest": PREAMBLE_DIGEST,
            "submit_reminder_digest": _digest(SUBMIT_REMINDER),
            "gate_decisions": [g.to_dict() for g in self.gate_decisions],
            "validations": [v.to_dict() for v in self.validations],
            "rounds": [r.to_dict() for r in self.rounds],
            "read_provenance": [asdict(p) for p in self.provenance],
            "resource_ledger": self.sandbox.ledger.to_list(),
            "cleanup_problems": self.cleanup_problems,
            "quarantine": self.quarantine,
        }


def _reason_key(reason: str) -> str:
    return "infrastructure" if reason.startswith("infrastructure:") else reason


def _unknown_key(reason: str | None) -> str:
    reason = reason or "none"
    return "nonzero_exit" if reason.startswith("exit ") else reason


def _excerpt(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = limit // 5
    tail = limit - head
    return f"{text[:head]}\n[... {len(text) - limit} chars omitted ...]\n{text[-tail:]}"


class FalconMASRunner(BOADLibrarianMASRunner):
    CONFIG = FalconConfig
    LABEL = "FalconMAS"

    def _post_init(self, kwargs: dict[str, Any]) -> None:
        super()._post_init(kwargs)
        if self.falcon_mode not in FALCON_MODES:
            raise ValueError(f"unknown falcon_mode {self.falcon_mode!r}")
        self.falcon_limits_resolved = FalconLimits.from_overrides(self.falcon_limits)
        # Only the ranked policy reads estimates. A missing path selects the
        # cold start for every family, recorded on each round.
        self.falcon_estimates = (CostEstimates.load(self.falcon_calibration_path)
                                 if self.falcon_mode == "ranked" else None)
        self._falcon: _EpisodeState | None = None
        self._run_started: float | None = None
        self._instruction = ""
        self._diagnostic: dict[str, Any] | None = None

    async def run(self, container_name: str, instruction: str, work_dir: str):
        self._run_started = time.monotonic()
        self._instruction = instruction
        return await super().run(container_name, instruction, work_dir)

    # ── artifacts ────────────────────────────────────────────────────────
    def _artifact_dir(self) -> Path:
        name = PurePosixPath(self.falcon_artifact_dir or "falcon")
        if name.is_absolute() or ".." in name.parts:
            raise ValueError("falcon_artifact_dir must be a relative name under the episode log dir")
        base = getattr(self, "_live_log_dir", None)
        root = Path(base) if base else Path(tempfile.mkdtemp(prefix="falcon_episode_"))
        path = root / name
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _persist(self) -> None:
        st = self._falcon
        if st is None:
            return
        try:
            (st.artifact_dir / "falcon.json").write_text(json.dumps(st.to_dict(), indent=1, default=str))
        except OSError as e:
            logger.warning("falcon persist failed: %s", e)

    def _extra_raw_output(self) -> dict[str, Any]:
        extra = super()._extra_raw_output()
        if self._falcon:
            extra["falcon"] = self._falcon.to_dict()
        return extra

    # ── hooks ────────────────────────────────────────────────────────────
    async def _prepare_episode(self, work_dir, runtime, mr) -> None:
        limits = self.falcon_limits_resolved
        started = self._run_started or time.monotonic()
        sandbox = FalconSandbox(
            self.docker.container_name, work_dir, episode_id=new_episode_id(),
            docker_host=self.docker_host, stream_limit=limits.stored_stream_bytes,
            cleanup_reserve=limits.cleanup_reserve_seconds,
        )
        st = self._falcon = _EpisodeState(
            mode=self.falcon_mode, limits=limits, sandbox=sandbox,
            artifact_dir=self._artifact_dir(), deadline=started + float(runtime.run_timeout),
            bash_timeout=float(runtime.bash_timeout),
            max_observation_length=int(runtime.max_observation_length),
        )
        if self.falcon_estimates is not None:
            st.calibration = self.falcon_estimates.to_dict()
        st.instruction_digests["related_tests_message"] = _digest(RELATED_TESTS_TEMPLATE)
        st.instruction_digests["related_tests_reminder"] = _digest(RELATED_TESTS_REMINDER)
        print(f"[{self.label}] FALCON mode={st.mode} episode={st.episode_id} artifacts={st.artifact_dir}")
        if st.capture_parity:
            print(f"[{self.label}] FALCON capture parity is on: not for energy, calibration, or scores")
        t0 = time.monotonic()
        try:
            data = await sandbox.read_workspace()
            (st.artifact_dir / "initial_workspace.tar").write_bytes(data)
            st.initial = parse_workspace_tar(data)
            st.allowance = RoundAllowance(st.initial.repair_fingerprint, limits.rounds_per_episode)
        except (FalconCaptureBlocked, OSError) as e:
            st.initial_error = str(e)
            logger.warning("FALCON initial manifest unavailable: %s", e)
        st.initial_seconds = time.monotonic() - t0
        self._persist()

    def _register_role_tools(self, role: str, tools: list) -> None:
        for tool in tools:
            if tool.name in ("bash", "str_replace_editor"):
                tool.on_invoke_tool = self._lock_tool(tool.name, tool.on_invoke_tool, role)
            elif tool.name == "submit" and role == "orchestrator":
                tool.on_invoke_tool = self._gate_tool(tool.on_invoke_tool)

    def _make_validate_tool(self, role: str):
        """One ``validate_patch`` instance per role, so ``caller_role`` is
        fixed at construction (spec 0004, AC-13)."""
        runner = self

        async def validate_patch(
            ctx: ToolContext, command: str, kind: str,
            setup_command: str = "", failure_marker: str | None = None,
        ) -> str:
            """Validate the candidate change in a disposable copy of the repository.

            Args:
                command: Shell command to run from the repository root, e.g. a pytest invocation or `python reproduce.py`.
                kind: One of "pytest", "unittest", or "reproduction".
                setup_command: Shell commands run first in the same shell, e.g. environment activation. Nothing from your bash session is inherited.
                failure_marker: Required for kind="reproduction": literal text your script prints only while the bug is present.
            """
            return await runner._validate_patch(
                getattr(ctx, "tool_call_id", None), command, kind, setup_command, failure_marker,
                caller_role=role,
            )

        # failure_error_function=None: a quarantine must end the episode, not
        # be turned into a tool message for the model.
        return function_tool(validate_patch, failure_error_function=None)

    def _orchestrator_extra_tools(self, work_dir, runtime) -> list:
        return [self._make_validate_tool("orchestrator")]

    def _issue_analyzer_extra_tools(self, work_dir, runtime) -> list:
        return [self._make_validate_tool("issue_analyzer")]

    def _role_suffix(self, work_dir, role: str) -> str:
        block = validation_block(work_dir, role)
        if self._falcon is not None:
            self._falcon.instruction_digests[role] = _digest(block)
        return block

    def _orchestrator_system_suffix(self, work_dir) -> str:
        return self._role_suffix(work_dir, "orchestrator")

    def _issue_analyzer_system_suffix(self, work_dir) -> str:
        return self._role_suffix(work_dir, "issue_analyzer")

    # ── submit gate ──────────────────────────────────────────────────────
    def _configure_orchestrator(self, orchestrator) -> None:
        """Replace the stop on ``submit`` with a function that continues
        the run only for a submit the gate withheld."""
        runner = self

        def tool_use_behavior(context, tool_results):
            for result in tool_results:
                if getattr(result.tool, "name", None) != "submit":
                    continue
                if runner._was_withheld(result):
                    continue
                return ToolsToFinalOutputResult(is_final_output=True, final_output=result.output)
            return ToolsToFinalOutputResult(is_final_output=False, final_output=None)

        orchestrator.tool_use_behavior = tool_use_behavior

    def _was_withheld(self, result) -> bool:
        st = self._falcon
        if st is None:
            return False
        raw = getattr(getattr(result, "run_item", None), "raw_item", None)
        call_id = raw.get("call_id") if isinstance(raw, dict) else getattr(raw, "call_id", None)
        return call_id is not None and call_id in st.withheld_call_ids

    def _gate_tool(self, invoke):
        runner = self

        async def gated(ctx, raw_input):
            st = runner._falcon
            if st is None:
                return await invoke(ctx, raw_input)
            decision = await runner._gate_submit(
                st, getattr(ctx, "tool_call_id", None), trigger="submit_call",
            )
            if decision.decision == "withheld":
                return SUBMIT_REMINDER
            return await invoke(ctx, raw_input)
        return gated

    def _text_end_gate(self):
        return self._gate_text_end

    def _text_end_reminder(self) -> str | None:
        return SUBMIT_REMINDER

    async def _gate_text_end(self) -> str:
        """The final end of the orchestrator's text only turns, treated as
        an attempted submit (spec 0012, AC-95). ``"continue"`` after
        ``withheld`` (the policy sends ``SUBMIT_REMINDER``), else ``"end"``."""
        st = self._falcon
        if st is None:
            return "end"
        decision = await self._gate_submit(st, None, trigger="text_end")
        return "continue" if decision.decision == "withheld" else "end"

    async def _gate_submit(self, st: _EpisodeState, call_id: str | None,
                           *, trigger: str) -> GateDecision:
        # The lock covers only the workspace read and the decision; it never
        # nests with a validation.
        async with st.lock:
            fingerprint, read_failed = None, False
            already = bool(st.withheld_call_ids)
            if not already:
                try:
                    if st.initial is None:
                        raise FalconCaptureBlocked("initial manifest unavailable")
                    fingerprint = parse_workspace_tar(await st.sandbox.read_workspace()).repair_fingerprint
                except (FalconCaptureBlocked, OSError, ValueError) as e:
                    logger.warning("submit gate workspace read failed: %s", e)
                    read_failed = True
            remaining = st.deadline - time.monotonic()
            decision, reason, matched = decide_gate(
                already_withheld=already, current_fingerprint=fingerprint, read_failed=read_failed,
                initial_fingerprint=st.initial.repair_fingerprint if st.initial else "",
                validations=st.validations, remaining_seconds=remaining, limits=st.limits,
            )
            record = GateDecision(
                gate_id=f"{st.episode_id}-g{len(st.gate_decisions) + 1}", episode_id=st.episode_id,
                tool_call_id=call_id, trigger=trigger, repair_fingerprint=fingerprint,
                decision=decision,
                reason=reason, matched_validation_id=matched, remaining_seconds=remaining,
            )
            st.gate_decisions.append(record)
            if decision == "withheld":
                st.withheld_call_ids.add(call_id or record.gate_id)
            self._persist()
            return record

    async def _finish_episode(self) -> None:
        st = self._falcon
        if st is None:
            return
        problems = await settle(st.sandbox.reconcile_episode())
        if problems:
            st.cleanup_problems.extend(problems)
            st.quarantine = st.quarantine or "; ".join(problems)
        invalid = (["falcon_capture_parity"] if st.capture_parity else []) + (
            ["falcon_quarantine"] if st.quarantine else [])
        if invalid:
            self._episode_window_invalid = invalid
        self._persist()

    # ── ordinary tools under the episode lock ────────────────────────────
    def _lock_tool(self, name: str, invoke, role: str):
        runner = self

        async def wrapped(ctx, raw_input):
            st = runner._falcon
            if st is None:
                return await invoke(ctx, raw_input)
            async with st.lock:
                out = await invoke(ctx, raw_input)
                if name == "str_replace_editor":
                    await runner._record_view(st, ctx, raw_input, role)
                return out
        return wrapped

    async def _record_view(self, st: _EpisodeState, ctx, raw_input: str, role: str) -> None:
        """Attach read-time provenance to structured editor views."""
        try:
            args = json.loads(raw_input)
            path = args.get("path")
            if args.get("command") != "view" or not isinstance(path, str):
                return
            p = PurePosixPath(path)
            root = PurePosixPath(st.sandbox.work_dir)
            if p.is_absolute():
                if not p.is_relative_to(root):
                    return
                p = p.relative_to(root)
            if ".." in p.parts:
                return
            digest = await st.sandbox.file_digest(str(p))
            if digest:
                rng = args.get("view_range")
                st.provenance.append(ReadProvenance(
                    getattr(ctx, "tool_call_id", None), role, str(p),
                    list(rng) if isinstance(rng, list) else None, digest,
                ))
        except Exception as e:  # noqa: BLE001 — provenance never breaks a read
            logger.debug("read provenance skipped: %s", e)

    # ── validate_patch ───────────────────────────────────────────────────
    async def _validate_patch(self, parent_tool_id: str | None, command: str, kind: str,
                              setup_command: str, failure_marker: str | None,
                              *, caller_role: str = "orchestrator") -> str:
        st = self._falcon
        if st is None:
            return "validate_patch is unavailable: FALCON state was not initialized."
        t0 = time.monotonic()
        ev = ValidationEvent(
            validation_id=f"{st.episode_id}-v{len(st.validations) + 1}",
            episode_id=st.episode_id, parent_tool_id=parent_tool_id,
            command=command or "", setup_command=setup_command or "", kind=kind,
            failure_marker=failure_marker, caller_role=caller_role,
            invocation_agent_id=current_agent_id(),
        )
        st.validations.append(ev)
        async with st.lock:
            try:
                await self._run_validation(st, ev, t0)
            except FalconQuarantine as e:
                ev.state = "quarantined"
                if (ev.related_check or {}).get("status") != "error":
                    # A failed related check leaves the validation as it was.
                    ev.status, ev.error_reason = "resource_error", str(e)
                st.quarantine = str(e)
                raise
            finally:
                if ev.related_check is None:  # every early return
                    ev.related_check = check_record(ev.check_fingerprint)
                    self._skip_related(ev.related_check, *self._related_skip_reason(st, ev))
                ev.elapsed_seconds = time.monotonic() - t0
                self._persist()
        return self._render(ev, st)

    async def _run_validation(self, st: _EpisodeState, ev: ValidationEvent, t0: float) -> None:
        lim = st.limits
        reserve = lim.cleanup_reserve_seconds
        op_deadline = min(t0 + st.bash_timeout, st.deadline)

        def reject(status: str, reason: str) -> None:
            ev.status, ev.state, ev.error_reason = status, "rejected", reason

        if ev.kind not in VALIDATION_KINDS:
            return reject("rejected", f"unrecognized kind {ev.kind!r}; use one of {', '.join(VALIDATION_KINDS)}")
        if not ev.command.strip():
            return reject("rejected", "missing command")
        if ev.kind == "reproduction" and not (ev.failure_marker or "").strip():
            return reject("rejected", "kind=reproduction requires a nonempty failure_marker")
        if st.initial is None or st.allowance is None:
            return reject("capture_blocked", f"initial workspace manifest unavailable: {st.initial_error}")
        if op_deadline - time.monotonic() <= 2 * reserve:
            return reject("budget_exhausted", "not enough episode time left for an isolated validation")

        sandbox = st.sandbox
        snapshot = reference = None
        try:
            try:
                before = parse_workspace_tar(await sandbox.read_workspace())
                ev.repair_fingerprint = before.repair_fingerprint
                ev.check_fingerprint = st.counted.fingerprint(before)
                ev.freshness_digest = before.freshness_digest
                cap_t = min(lim.snapshot_seconds, op_deadline - reserve - time.monotonic())
                snapshot = await sandbox.capture(timeout=cap_t)
            except FalconCaptureBlocked as e:
                return self._capture_blocked(ev, e)
            self._record_capture(ev, snapshot)
            if st.capture_parity:
                t_parity = time.monotonic()
                reference = await self._parity_capture(sandbox, ev, snapshot)
                op_deadline = min(op_deadline + time.monotonic() - t_parity, st.deadline)
            if not await self._candidate_unchanged(sandbox, ev):
                self._void_parity(ev, "candidate changed during capture")
                return
            budget = op_deadline - reserve - time.monotonic()

            async def validate(snap: Snapshot):
                res = await sandbox.run_isolated(
                    snap, setup=ev.setup_command, command=ev.command,
                    deadline=op_deadline - reserve,
                    setup_seconds=lim.setup_seconds, purpose="validation",
                    read_workspace_after=True,
                )
                ev.clone_prepare_seconds = (ev.clone_prepare_seconds or 0.0) + (res.clone_prepare_seconds or 0.0)
                return res

            ev.state = "validating"
            res = await validate(snapshot)
            if res.prepare_failed and snapshot.method == "transplant":
                # Spec 0007: fall back once, on what is left of the capture
                # clock. Nothing ran in the failed clone.
                logger.info("FALCON clone preparation failed, committing instead: %s", res.error)
                ev.resource_operation_ids.append(res.op_id)
                ev.state = "capturing"
                spent, failed, snapshot = snapshot.capture_seconds, snapshot, None
                await settle(self._release_snapshot(sandbox, failed))
                if not await self._candidate_unchanged(sandbox, ev):
                    return
                try:
                    snapshot = await sandbox.capture_commit(
                        reason="clone_prepare_failed", started=time.monotonic() - spent,
                        clock=failed.clock, scan_seconds=failed.scan_seconds)
                except FalconCaptureBlocked as e:
                    return self._capture_blocked(ev, e)
                self._record_capture(ev, snapshot)
                if not await self._candidate_unchanged(sandbox, ev):
                    return
                ev.state = "validating"
                res = await validate(snapshot)
            ev.resource_operation_ids.append(res.op_id)
            ev.exit_status, ev.setup_status = res.exit_status, res.setup_status
            ev.environment = res.environment
            if res.status == "environment_failed":
                # Spec 0005: nothing the model wrote ran, so there is no
                # output to store and no source change to check.
                ev.status, ev.error_reason = res.status, res.reason
            else:
                ev.output = {"stdout": res.stdout.to_dict(), "stderr": res.stderr.to_dict()}
                if res.status != "completed":
                    ev.status = res.status
                    ev.error_reason = res.error or (
                        f"processes left running: {', '.join(res.leftover)}" if res.leftover else None
                    )
                else:
                    cls = classify(ev.kind, res.exit_status, res.classification_text(), ev.failure_marker)
                    ev.classification = asdict(cls)
                    ev.status, ev.state = "completed", "classified"
                    if res.workspace_tar is not None:
                        clone = parse_workspace_tar(res.workspace_tar)
                        ev.clone_source_stable = clone.repair_fingerprint == ev.repair_fingerprint

                after = parse_workspace_tar(await sandbox.read_workspace())
                ev.candidate_stable = after.freshness_digest == ev.freshness_digest
                if ev.status == "completed" and not ev.candidate_stable:
                    ev.status, ev.error_reason = "invalidated", "candidate changed during validation"
            if reference is not None:
                if snapshot.method != "transplant":
                    ev.parity["void_reason"] = f"capture fell back: {snapshot.fallback_reason}"
                elif ev.candidate_stable is False:
                    self._void_parity(ev, "candidate changed during validation")
                else:
                    await self._parity_compare(st, ev, res, reference, budget)
                done, reference = reference, None
                await settle(self._release_snapshot(sandbox, done))
            trigger = RoundTrigger.from_validation(ev)
            decision = self._decide_round(st, ev, trigger)
            related = await self._related_check(st, ev, before, snapshot)
            if related is not None:
                trigger, decision = related, self._decide_round(st, ev, related)
            if decision.eligible and st.mode in DIAGNOSTIC_MODES:
                # The round runs synchronously inside this tool call and
                # keeps the prevalidation snapshot until it ends.
                rnd = self._open_round(st, ev, trigger, snapshot, decision.round_number)
                await self._run_round(st, ev, trigger, rnd, snapshot, before)
        except FalconCaptureBlocked as e:
            # A failed read of the live candidate after capture.
            ev.status, ev.error_reason = "resource_error", str(e)
        finally:
            if reference is not None:
                await settle(self._release_snapshot(sandbox, reference))
            if snapshot is not None:
                entry = await settle(self._release_snapshot(sandbox, snapshot))
                rnd = self._round_for(st, ev)
                if rnd is not None and rnd.cleanup_outcome is None:
                    rnd.cleanup_outcome = f"{entry.kind}_removed" if entry.state == "removed" else "unverified"
            if ev.state in ("classified", "validating"):
                ev.state = "resources_released"

        if ev.trigger is None:
            self._decide_round(st, ev, RoundTrigger.from_validation(ev))

    # ── related test check (spec 0008) ───────────────────────────────────
    @staticmethod
    def _related_skip_reason(st: _EpisodeState, ev: ValidationEvent) -> tuple[str | None, ValidationEvent | None]:
        """The first reason that needs no file selection, and the matched
        validation for ``already_checked``."""
        if st.limits.related_check_seconds <= 0:
            return "disabled", None
        if ev.status != "completed" or (ev.classification or {}).get("status") != "passed":
            return "validation_not_passed", None
        if ev.clone_source_stable is not True:
            return "clone_source_changed", None
        if st.capture_parity:
            return "parity_mode", None
        if st.initial is None or ev.check_fingerprint == st.counted.initial_fingerprint:
            return "unchanged_source", None
        for v in st.validations:
            if (v.check_fingerprint == ev.check_fingerprint
                    and (v.related_check or {}).get("status") == "completed"):
                return "already_checked", v
        return None, None

    @staticmethod
    def _skip_related(rec: dict[str, Any], reason: str | None, matched: ValidationEvent | None = None) -> None:
        rec.update(status="skipped", skip_reason=reason)
        if matched is not None:
            rec["matched_validation_id"] = matched.validation_id
            found = len(matched.related_check["new_failures"])
            if found:
                rec["message"] = render_reminder(matched.validation_id, found)

    async def _related_check(self, st: _EpisodeState, ev: ValidationEvent, before: Workspace,
                             snapshot: Snapshot) -> RoundTrigger | None:
        """Run related existing tests after a passed validation. Returns a
        trigger when tests newly fail. An error is recorded and never changes
        the validation; only a failed cleanup or a cancellation goes on."""
        t0 = time.monotonic()
        reason, matched = self._related_skip_reason(st, ev)
        rec = check_record(ev.check_fingerprint)
        if reason is not None:
            self._skip_related(rec, reason, matched)
            ev.related_check = rec
            return None
        ev.related_check = rec
        try:
            return await self._compare_related(st, ev, rec, before, snapshot, t0)
        except (asyncio.CancelledError, FalconQuarantine) as e:
            rec.update(status="error", error=f"{type(e).__name__}: {e}"[:500])
            raise
        except Exception as e:  # noqa: BLE001 — recorded; the validation stands
            logger.warning("FALCON related test check failed: %s", e)
            rec.update(status="error", error=f"{type(e).__name__}: {e}"[:500], new_failures=[], message=None)
            return None
        finally:
            rec["total_seconds"] = time.monotonic() - t0

    async def _compare_related(self, st: _EpisodeState, ev: ValidationEvent, rec: dict[str, Any],
                               before: Workspace, snapshot: Snapshot, t0: float) -> RoundTrigger | None:
        lim, initial = st.limits, st.initial
        changed = rec["changed_files"] = st.counted.changed(before)
        rec["ignored_files"] = st.counted.ignored(before)
        if not changed:
            return self._skip_related(rec, "no_python_change")
        runner = rec["runner"] = detect_runner(initial)
        # Off the event loop: this reads every test file in the repository.
        matched = await asyncio.to_thread(select_files, initial, before, changed, runner)
        rec["matched_count"], rec["select_seconds"] = len(matched), time.monotonic() - t0
        rec["matched_files"] = [{"path": p, "rank": rank} for p, rank in matched]
        if not matched:
            return self._skip_related(rec, "no_related_tests")
        rec["slow_files"] = [p for p, _ in matched if p in st.slow_files]
        chosen = [m for m in matched if m[0] not in st.slow_files][:lim.related_max_files]
        if not chosen:
            return self._skip_related(rec, "only_slow_tests")
        rec["files"] = [{
            "path": p, "rank": rank, "patch_result": "not_run", "patch_seconds": None,
            "patch_limit": None, "original_result": None, "original_seconds": None, "original_limit": None,
            "original_reused": False, "new_failures": [],
        } for p, rank in chosen]
        if st.deadline - time.monotonic() < check_seconds(lim) + lim.round_seconds:
            return self._skip_related(rec, "insufficient_time")

        deadline = t0 + check_seconds(lim) - lim.cleanup_reserve_seconds
        clock = round(lim.related_check_seconds * 1000)
        rec["clone_prepare_seconds"] = 0.0

        async def run(side: str, snap: Snapshot, paths: list[str], ms: int, **kw: Any):
            res, runs, left = await self._run_batch(
                st, snap, runner, paths, clock_ms=ms, hold=side == "patch", deadline=deadline,
                purpose="related_tests" if side == "patch" else "related_baseline", **kw)
            rec["operation_ids"].append(res.op_id)
            rec["clone_prepare_seconds"] += res.clone_prepare_seconds or 0.0
            rec["output"][side] = {"stdout": res.stdout.to_dict(), "stderr": res.stderr.to_dict()}
            if left is None:
                left = ms - round(sum(r.seconds or 0.0 for r in runs) * 1000)
            rec["test_seconds"] = (clock - left) / 1000
            return res, runs, left

        res, patch_runs, left = await run("patch", snapshot, [p for p, _ in chosen], clock)
        for row, r in zip(rec["files"], patch_runs):
            row.update(patch_result=r.result, patch_seconds=r.seconds, patch_limit=r.limit)
        if res.status != "completed":
            raise RuntimeError(f"patch run {res.status}: {res.error or res.reason or ', '.join(res.leftover)}")

        failed = [r for r in patch_runs if r.failed]
        todo = [r.path for r in failed if r.path not in st.original_runs]
        original = {r.path: st.original_runs[r.path] for r in failed if r.path in st.original_runs}
        reused = set(original)
        if todo:
            res, runs, _ = await run("original", await st.sandbox.original_snapshot(), todo, left,
                                     read_workspace_after=True)
            if res.status != "completed":
                rec["original_error"] = f"original run {res.status}: {res.error or res.reason}"
            elif parse_workspace_tar(res.workspace_tar).repair_fingerprint != initial.repair_fingerprint:
                rec["original_error"] = "baseline_mismatch"
            else:
                original.update({r.path: r for r in runs})
                st.original_runs.update({r.path: r for r in runs if r.recognized})

        fresh: list[tuple[FileRun, list[str]]] = []
        for row, r in zip(rec["files"], patch_runs):
            base = original.get(r.path)
            if base is not None:
                row.update(original_result=base.result, original_seconds=base.seconds,
                           original_limit=base.limit, original_reused=r.path in reused)
            source = initial.contents[r.path].decode(errors="replace") if r.path in changed else None
            row["new_failures"] = new_failures(r, base, runner=runner, original_source=source)
            if row["new_failures"]:
                fresh.append((r, row["new_failures"]))
        if not fresh:
            self._complete_related(st, rec, [*patch_runs, *original.values()])
            return None
        ids = rec["new_failures"] = [i for _, new in fresh for i in new]
        commands = [file_command(runner, r.path) for r, _ in fresh]
        first, first_new = fresh[0]
        rec["message"] = render_message(ids, command=commands[0], cap_bytes=lim.related_message_bytes,
                                        block=failure_block(runner, first, first_new[0]))
        self._complete_related(st, rec, [*patch_runs, *original.values()])
        return RoundTrigger(
            source="related_tests", kind=runner, command="\n".join(commands), setup_command="",
            output="\n".join(r.output for r, _ in fresh), exit_status=first.exit_status,
            classification={"status": "failed", "adapter": runner, "reason": f"{len(ids)} new failure(s)",
                            "signature": [[i] for i in ids]},
            failing_ids=tuple(ids), failed_files=tuple(r.path for r in failed),
        )

    @staticmethod
    def _complete_related(st: _EpisodeState, rec: dict[str, Any], runs: list[FileRun]) -> None:
        """Only a completed check counts its timeouts. ``runs`` holds original
        code runs only when their clone was accepted; kept results are never
        timeouts, so none is counted twice."""
        st.slow_files.add(runs, round(st.limits.related_file_seconds * 1000))
        rec["status"] = "completed"

    @staticmethod
    async def _run_batch(st: _EpisodeState, snapshot: Snapshot, runner: str, paths: list[str], *,
                         clock_ms: int, hold: bool, deadline: float, purpose: str, **kw: Any):
        """Run test files one by one in one clone, on one clock. The clone's
        hard stop is the startup limit plus that clock (and the second
        ``timeout`` may add), within ``deadline``."""
        lim, token = st.limits, f"falcon-{uuid.uuid4().hex}"
        res = await st.sandbox.run_isolated(
            snapshot, setup="", command=batch_script(
                runner, paths, token=token, clock_ms=clock_ms, hold=hold,
                file_ms=round(lim.related_file_seconds * 1000)),
            deadline=min(time.monotonic() + lim.setup_seconds + clock_ms / 1000 + 1, deadline),
            setup_seconds=lim.setup_seconds, purpose=purpose, **kw)
        runs, left = parse_batch(res.stdout.classification_text(), token=token, runner=runner, paths=paths)
        return res, runs, left

    # ── capture parity (spec 0007, AC-35 and AC-37) ──────────────────────
    @staticmethod
    def _void_parity(ev: ValidationEvent, reason: str) -> None:
        """A changed candidate voids the result and the scan comparison."""
        if ev.parity is not None:
            ev.parity.update(comparison="void", void_reason=reason,
                             scan_check="void", scan_void_reason=reason)

    @staticmethod
    async def _parity_capture(sandbox: FalconSandbox, ev: ValidationEvent,
                              snapshot: Snapshot) -> Snapshot | None:
        """Check the scan against ``docker diff``, then commit the same state
        as the reference. ``void`` means there was nothing to compare."""
        p = ev.parity = {
            "comparison": "void", "void_reason": None,
            "transplant": None, "commit": None, "commit_rerun": None,
            "scan_check": "void", "scan_void_reason": None, "scan_missed": [],
            "deletions_kept": [], "scan_extra_count": None,
            "diff_seconds": None, "commit_seconds": None,
        }
        if snapshot.method != "transplant":
            p["void_reason"] = p["scan_void_reason"] = f"capture fell back: {snapshot.fallback_reason}"
            return None
        p.update(await sandbox.compare_with_diff(snapshot))
        try:
            reference = await sandbox.capture_reference()
        except FalconCaptureBlocked as e:
            p["void_reason"] = f"commit failed: {e}"
            return None
        p["commit_seconds"] = reference.capture_seconds
        ev.resource_operation_ids.append(reference.op_id)
        return reference

    async def _parity_compare(self, st: _EpisodeState, ev: ValidationEvent, transplant: IsolatedResult,
                              reference: Snapshot, budget: float) -> None:
        """Run the command in a commit clone and compare, with the commit as
        the reference. A mismatch runs the commit clone once more: two commit
        runs that disagree mean the command itself is flaky."""
        p, reserve = ev.parity, st.limits.cleanup_reserve_seconds

        def observe(res: IsolatedResult) -> dict[str, Any]:
            cls = None
            if res.status == "completed":
                cls = asdict(classify(ev.kind, res.exit_status, res.classification_text(), ev.failure_marker))
            return {"status": res.status, "exit_status": res.exit_status,
                    "setup_status": res.setup_status, "classification": cls}

        async def run_commit() -> dict[str, Any] | None:
            deadline = min(time.monotonic() + budget, st.deadline - reserve)
            short = deadline - time.monotonic() < budget - 1
            res = await st.sandbox.run_isolated(
                reference, setup=ev.setup_command, command=ev.command, deadline=deadline,
                setup_seconds=st.limits.setup_seconds, purpose="parity", read_workspace_after=True)
            ev.resource_operation_ids.append(res.op_id)
            if res.status == "resource_error":
                p["void_reason"] = f"commit clone failed: {res.error}"
            elif short and res.status in ("timeout", "setup_timeout", "environment_failed"):
                p["void_reason"] = "not enough episode time for the commit clone"
            else:
                return observe(res)
            return None

        p["transplant"] = observe(transplant)
        p["commit"] = await run_commit()
        if p["commit"] is None:
            return
        if p["transplant"] == p["commit"]:
            p["comparison"] = "pass"
            return
        p["commit_rerun"] = await run_commit()
        if p["commit_rerun"] is not None:
            p["comparison"] = "fail" if p["commit_rerun"] == p["commit"] else "flaky"

    @staticmethod
    async def _release_snapshot(sandbox: FalconSandbox, snapshot: Snapshot) -> LedgerEntry:
        entry = next(e for e in sandbox.ledger.entries if e.op_id == snapshot.op_id)
        await sandbox.release(entry)
        return entry

    @staticmethod
    def _record_capture(ev: ValidationEvent, snapshot: Snapshot) -> None:
        ev.snapshot_id, ev.snapshot_digest = snapshot.snapshot_id, snapshot.digest
        ev.capture_method, ev.fallback_reason = snapshot.method, snapshot.fallback_reason
        ev.capture_seconds, ev.capture_scan_seconds = snapshot.capture_seconds, snapshot.scan_seconds
        ev.capture_archive_bytes = snapshot.archive_bytes
        ev.resource_operation_ids.append(snapshot.op_id)

    @staticmethod
    def _capture_blocked(ev: ValidationEvent, e: FalconCaptureBlocked) -> None:
        ev.status, ev.state, ev.error_reason = "capture_blocked", "capture_failed", str(e)
        if e.fallback_reason:
            # The transplant fell back and then the commit was blocked too.
            ev.capture_method, ev.fallback_reason = "commit", e.fallback_reason
            ev.capture_seconds, ev.capture_scan_seconds = e.capture_seconds, e.scan_seconds
            ev.snapshot_id = ev.snapshot_digest = ev.capture_archive_bytes = None

    @staticmethod
    async def _candidate_unchanged(sandbox: FalconSandbox, ev: ValidationEvent) -> bool:
        now = parse_workspace_tar(await sandbox.read_workspace())
        if now.freshness_digest == ev.freshness_digest:
            return True
        ev.status, ev.state = "invalidated", "capture_failed"
        ev.error_reason, ev.candidate_stable = "candidate changed during capture", False
        return False

    def _decide_round(self, st: _EpisodeState, ev: ValidationEvent, trigger: RoundTrigger):
        decision = st.allowance.decide(ev, trigger)
        ev.trigger = asdict(decision)
        if decision.eligible and st.mode not in DIAGNOSTIC_MODES:
            self._record_declined_round(st, ev, trigger, decision.round_number)
        return decision

    @staticmethod
    def _round_for(st: _EpisodeState, ev: ValidationEvent) -> DiagnosticRound | None:
        return next((r for r in st.rounds if r.validation_id == ev.validation_id), None)

    # ── diagnostic round (spec 0004, "Round lifecycle") ──────────────────
    def _bind_diagnostic_analyzer(self, *, mr, model, work_dir, instruction, caveman, runtime) -> None:
        """Build the issue analyzer's diagnostic mode: one tool, no edit or
        execution tools, and no ``validate_patch``."""
        if self.falcon_mode not in DIAGNOSTIC_MODES:
            return
        slot: dict[str, Any] = {"submissions": []}

        async def submit_diagnostic_graph(graph_json: str) -> str:
            """Submit your diagnostic graph, or a decline, as one JSON object.

            Args:
                graph_json: The graph or decline JSON object described in your instructions.
            """
            slot["submissions"].append(graph_json)
            return "received"

        system = caveman(DIAGNOSTIC_SYSTEM.format(problem_statement=instruction))
        agent, _tools = self.base_agent_builder(
            docker=self.docker, work_dir=work_dir, llm_model=model,
            agent_name="issue_analyzer", system_prompt=system,
            extra_tools=[function_tool(submit_diagnostic_graph)],
            stop_at_tool_names=["submit_diagnostic_graph"],
            max_observation_length=runtime.max_observation_length,
            bash_timeout=runtime.bash_timeout, base_tools=[],
        )
        slot.update(agent=agent, mr=mr)
        self._diagnostic = slot
        if self._falcon is not None:
            self._falcon.instruction_digests["issue_analyzer_diagnostic"] = _digest(system)

    async def _generate(self, rnd: DiagnosticRound, context: str, timeout: float) -> tuple[str | None, str | None]:
        """Exactly one measured model request. Returns ``(submission, error)``.
        No nudges, no model error retries, no JSON repair request."""
        slot = self._diagnostic
        if slot is None:
            return None, "diagnostic analyzer not bound"
        slot["submissions"].clear()
        agent, mr = slot["agent"], slot["mr"]
        agent_id = f"issue_analyzer_diag_{rnd.round_id}"
        rnd.generation = {"agent_id": agent_id, "seconds": None, "error": None}
        t0 = time.monotonic()

        async def execute(inst, hooks):
            return await safe_runner_run(agent, DIAGNOSTIC_INPUT.format(context=context),
                                         hooks=hooks, max_turns=1, max_model_errors=0)

        error = None
        try:
            await asyncio.wait_for(invoke_agent_logged(**mr.logged(
                agent_type="issue_analyzer", agent_obj_factory=lambda: agent, execute=execute,
                agent_id=agent_id, mode=CreateMode.CREATE, max_nudges=0,
            )), timeout=max(timeout, 0.1))
        except asyncio.TimeoutError:
            error = "generation_timeout"
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 — recorded; ordinary repair continues
            if not slot["submissions"]:
                error = f"generation_failed: {type(e).__name__}: {e}"[:500]
        rnd.generation["seconds"] = time.monotonic() - t0
        subs = slot["submissions"]
        if error is None and not subs:
            error = "no_submission"
        if len(subs) > 1:
            error = "multiple_submissions"
        rnd.generation["error"] = error
        return (subs[0] if subs and error is None else None), error

    def _open_round(self, st: _EpisodeState, ev: ValidationEvent, trigger: RoundTrigger,
                    snapshot: Snapshot, number: int) -> DiagnosticRound:
        rnd = DiagnosticRound(
            round_id=f"{st.episode_id}-r{number}", round_number=number,
            validation_id=ev.validation_id, source_fingerprint=ev.repair_fingerprint or "",
            filesystem_fingerprint=snapshot.digest, state="eligible",
            policy_id=POLICIES[st.mode], calibration_digest=None, limits=asdict(st.limits),
            caller_role=ev.caller_role, trigger_source=trigger.source,
            failing_ids=list(trigger.failing_ids),
        )
        if self.falcon_estimates is not None:
            rnd.calibration_digest = self.falcon_estimates.digest
            rnd.estimates = self.falcon_estimates.to_dict()
        st.rounds.append(rnd)
        return rnd

    def _end_round(self, rnd: DiagnosticRound, state: str, reason: str) -> None:
        rnd.state, rnd.terminal_reason, rnd.ended_at = state, reason, time.time()

    async def _run_round(self, st: _EpisodeState, ev: ValidationEvent, trigger: RoundTrigger,
                         rnd: DiagnosticRound, snapshot: Snapshot, before: Workspace) -> None:
        lim = st.limits
        reserve = lim.cleanup_reserve_seconds
        t_round = time.monotonic()
        deadline = min(t_round + lim.round_seconds, st.deadline)

        def left() -> float:
            return deadline - reserve - time.monotonic()

        graph: Graph | None = None
        trav: Traversal | None = None
        try:
            rnd.state = "generating"
            ctx = self._diagnostic_context(st, ev, trigger, before)
            rnd.context_digest, rnd.context_omissions = ctx.digest, ctx.omissions
            (st.artifact_dir / f"{rnd.round_id}_context.txt").write_text(ctx.text)
            if left() <= 0:
                return self._end_round(rnd, "budget_exhausted", "no_time_for_generation")
            raw, error = await self._generate(rnd, ctx.text, left())
            rnd.costs["generation_seconds"] = rnd.generation["seconds"]
            if raw is None:
                return self._end_round(rnd, "blocked", error or "generation_failed")
            (st.artifact_dir / f"{rnd.round_id}_submission.json").write_text(raw)
            try:
                sub = parse_submission(raw, lim, before)
            except GraphRejected as e:
                rnd.graph_rejection = str(e)
                return self._end_round(rnd, "blocked", "graph_rejected")
            if sub.decision == "decline":
                rnd.graph_rejection = sub.reason
                return self._end_round(rnd, "declined", "model_declined")
            # Spec 0006 storage table: submitted graph always, the pruned
            # graph only when something was dropped.
            rnd.graph = sub.graph.to_dict()
            rnd.dropped_probes = [dict(d) for d in sub.dropped]
            if sub.decision == "no_observable_probes":
                return self._end_round(rnd, "blocked", "no_observable_probes")
            graph = sub.effective
            rnd.pruned_graph = sub.pruned.to_dict() if sub.pruned is not None else None
            rnd.dependency_manifests = {
                p.id: [asdict(d) for d in dependency_manifest(p, before)] for p in graph.probes
            }
            rnd.state = "graph_validated"
            if st.mode == "prose":
                # Spec 0009, AC-57: never run; no reproduction, probe, or clone.
                await self._check_round_fresh(st, ev, rnd, before)
                if rnd.state != "invalidated":
                    self._end_round(rnd, "completed", "prose_returned")
                return

            if left() < lim.reproduction_seconds:
                return self._end_round(rnd, "budget_exhausted", "no_time_for_reproduction")
            reproduce = self._reproduce_related if trigger.source == "related_tests" else self._reproduce
            same = await reproduce(st, ev, trigger, rnd, snapshot, deadline)
            if not same:
                return self._end_round(rnd, "declined", "nonreproducible")
            rnd.state = "reproduction_checked"

            rnd.state = "probing"
            trav = Traversal.start(graph)
            executed = 0
            while trav.terminal is None:
                scores = None
                if st.mode == "ranked":
                    pid, scores = trav.select_ranked(self.falcon_estimates.estimate)
                    if trav.terminal is not None:
                        break  # every candidate scored zero: abstain
                else:
                    pid = trav.select_fixed()
                if pid is None:
                    trav.end("frontier_exhausted")
                    break
                if executed >= lim.probe_executions_per_round:
                    trav.end("probe_limit")
                    break
                if left() < lim.probe_seconds:
                    trav.end("budget_exhausted")
                    break
                result = await self._execute_probe(st, trigger, rnd, snapshot, graph, pid, before, deadline)
                executed += 1
                trav.observe(pid, result.get("observation"),
                             budget_left=lim.probe_executions_per_round - executed, scores=scores)
            rnd.traversal = [asdict(step) for step in trav.steps]
            rnd.surviving_hypotheses = list(trav.surviving)
            if trav.terminal == "budget_exhausted":
                self._end_round(rnd, "budget_exhausted", "no_time_for_probe")
            else:
                self._end_round(rnd, trav.outcome, trav.terminal)

            await self._check_round_fresh(st, ev, rnd, before)
        except asyncio.CancelledError:
            self._end_round(rnd, "cancelled", "parent_cancelled")
            raise
        except FalconQuarantine:
            self._end_round(rnd, "blocked", "quarantine")
            raise
        except (FalconCaptureBlocked, OSError, ValueError) as e:
            # Recoverable: ordinary repair continues once cleanup verifies.
            self._end_round(rnd, "blocked", f"infrastructure: {e}"[:300])
        finally:
            rnd.costs["round_seconds"] = time.monotonic() - t_round
            if trav is not None and not rnd.traversal:
                rnd.traversal = [asdict(step) for step in trav.steps]
            card_args = dict(
                round_id=rnd.round_id, validation_id=ev.validation_id,
                terminal_state=rnd.state, terminal_reason=rnd.terminal_reason or rnd.state,
                repair_fingerprint=ev.repair_fingerprint or "", snapshot_digest=snapshot.digest,
                cap_bytes=lim.evidence_card_bytes,
                dropped=[d["probe_id"] for d in rnd.dropped_probes],
            )
            if st.mode == "prose" and graph is not None and rnd.state == "completed":
                card, truncated = prose_card(
                    graph=graph, artifact=f"{st.artifact_dir}/{rnd.round_id}_submission.json",
                    **card_args)
                rnd.evidence_card = card
                rnd.prose = {"card_bytes": len(card.encode()), "truncated": truncated}
            else:
                rnd.evidence_card = evidence_card(
                    graph=graph if rnd.state in ("completed", "inconclusive") else None,
                    traversal=trav, results=rnd.probe_results,
                    artifact=f"{st.artifact_dir}/falcon.json", **card_args)
            self._persist()

    async def _check_round_fresh(self, st: _EpisodeState, ev: ValidationEvent, rnd: DiagnosticRound,
                                 before: Workspace) -> None:
        """Evidence is returned only for the source it was observed on."""
        now = parse_workspace_tar(await st.sandbox.read_workspace())
        fresh = (now.repair_fingerprint == ev.repair_fingerprint
                 and now.freshness_digest == before.freshness_digest)
        rnd.freshness = {"repair_fingerprint": now.repair_fingerprint,
                         "freshness_digest": now.freshness_digest, "fresh": fresh}
        if not fresh:
            self._end_round(rnd, "invalidated", "candidate_changed")

    def _diagnostic_context(self, st: _EpisodeState, ev: ValidationEvent, trigger: RoundTrigger,
                            before: Workspace):
        lim = st.limits
        diff = render_diff(st.initial, before, lim.context_bytes // 2)
        roles = (ev.caller_role, "librarian") if ev.caller_role == "orchestrator" else (ev.caller_role,)
        spans, omitted = verified_spans(st.provenance, before, roles)
        facts = {"validation_id": ev.validation_id, "kind": trigger.kind, "command": trigger.command,
                 "setup_command": trigger.setup_command, "failure_marker": ev.failure_marker,
                 "exit_status": trigger.exit_status, "classification": trigger.classification}
        extra: dict[str, Any] = {}
        if trigger.source == "related_tests":
            # One change can break hundreds of tests: the IDs must not push
            # the facts over the context cap.
            facts["classification"] = _excerpt(str(trigger.classification), lim.context_bytes // 8)
            facts["failure_marker"] = None
            extra = {"tag": "failed_related_tests", "note": OUTDATED_NOTE + "\n"}
        return build_context(
            issue=self._instruction, validation=facts, failure_output=trigger.output, **extra,
            diff_text=diff.text, diff_digest=diff.digest,
            repair_fingerprint=ev.repair_fingerprint or "", spans=spans,
            span_omissions=omitted + [{"part": "diff", "path": p, "reason": "diff_cap"}
                                      for p in diff.omitted_paths],
            cap_bytes=lim.context_bytes,
        )

    async def _reproduce_related(self, st: _EpisodeState, ev: ValidationEvent, trigger: RoundTrigger,
                                 rnd: DiagnosticRound, snapshot: Snapshot, round_deadline: float) -> bool:
        """Run the files that failed on the patch once more and keep the new
        failures that fail again (spec 0008)."""
        lim = st.limits
        t0 = time.monotonic()
        res, runs, _ = await self._run_batch(
            st, snapshot, trigger.kind, list(trigger.failed_files),
            clock_ms=round(lim.related_check_seconds * 1000), hold=False, purpose="reproduction",
            deadline=min(t0 + lim.reproduction_seconds, round_deadline) - lim.cleanup_reserve_seconds)
        again = {i for r in runs for i in r.failing_ids} if res.status == "completed" else set()
        rnd.reproduced_ids = [i for i in trigger.failing_ids if i in again]
        self._record_reproduction(rnd, res, None, bool(rnd.reproduced_ids))
        return bool(rnd.reproduced_ids)

    async def _reproduce(self, st: _EpisodeState, ev: ValidationEvent, trigger: RoundTrigger,
                         rnd: DiagnosticRound, snapshot: Snapshot, round_deadline: float) -> bool:
        """Replay the exact validation on a fresh clone of the same snapshot
        and require the same recognized failure signature."""
        lim = st.limits
        t0 = time.monotonic()
        res = await st.sandbox.run_isolated(
            snapshot, setup=ev.setup_command, command=ev.command,
            deadline=min(t0 + lim.reproduction_seconds, round_deadline) - lim.cleanup_reserve_seconds,
            setup_seconds=lim.setup_seconds, purpose="reproduction",
        )
        first = ev.classification or {}
        cls = None
        if res.status == "completed":
            cls = asdict(classify(ev.kind, res.exit_status, res.classification_text(), ev.failure_marker))
        same = (cls is not None and cls["status"] == "failed" and first.get("status") == "failed"
                and cls.get("signature") is not None and cls.get("signature") == first.get("signature"))
        self._record_reproduction(rnd, res, cls, same)
        return same

    @staticmethod
    def _record_reproduction(rnd: DiagnosticRound, res: IsolatedResult, cls: dict[str, Any] | None,
                             same: bool) -> None:
        rnd.reproduction = {
            "execution_id": f"{rnd.round_id}-x0", "op_id": res.op_id, "status": res.status,
            "exit_status": res.exit_status, "classification": cls, "same_signature": same,
            "error_reason": res.error or res.reason, "environment": res.environment,
            "output": {"stdout": res.stdout.to_dict(), "stderr": res.stderr.to_dict()},
            "seconds": res.elapsed_seconds, "clone_prepare_seconds": res.clone_prepare_seconds,
        }
        rnd.costs["reproduction_seconds"] = res.elapsed_seconds

    async def _execute_probe(self, st: _EpisodeState, trigger: RoundTrigger, rnd: DiagnosticRound,
                             snapshot: Snapshot, graph: Graph, pid: str, before: Workspace,
                             round_deadline: float) -> dict[str, Any]:
        lim = st.limits
        probe = graph.probe(pid)
        deps = dependency_manifest(probe, before)
        plan = instrumentation_plan(probe, before)
        files = ProbeFiles(
            dependencies=tuple((d.kind, d.path, d.mode, d.digest, d.target) for d in deps),
            instrumented=tuple((f.path, f.after_digest, f.after) for f in plan),
        )
        n = len(rnd.probe_results) + 1
        t0 = time.monotonic()
        res = await st.sandbox.run_isolated(
            snapshot, setup=trigger.setup_command, command=probe.command,
            deadline=min(t0 + lim.probe_seconds, round_deadline) - lim.cleanup_reserve_seconds,
            setup_seconds=lim.setup_seconds, purpose="probe", probe_files=files,
        )
        stdout = res.stdout.classification_text()
        obs = parse_observation(stdout, probe.labels)
        label = None
        if res.status != "completed":
            status, reason = res.status, res.error or res.reason or res.status
        elif res.exit_status != 0:
            status, reason = "unknown", f"exit {res.exit_status}"
        elif obs.value is None:
            status, reason = "unknown", obs.reason
        else:
            status, reason, label = "observed", None, obs.value
        excerpt = _excerpt(stdout + ("\n[stderr]\n" + res.stderr.classification_text()
                                     if res.stderr.total else ""), 1200)
        result = {
            "execution_id": f"{rnd.round_id}-x{n}", "round_id": rnd.round_id, "probe_id": pid,
            "op_id": res.op_id, "snapshot_digest": snapshot.digest,
            "dependency_digest": _digest(json.dumps([asdict(d) for d in deps], sort_keys=True)),
            "instrumentation": [{"path": f.path, "before": f.before_digest, "after": f.after_digest}
                                for f in plan],
            "status": status, "exit_status": res.exit_status, "observation": label,
            "matched_branch": list(probe.branches[label]) if label else None,
            "evidence": obs.evidence, "error_reason": reason, "duration_seconds": res.elapsed_seconds,
            "clone_prepare_seconds": res.clone_prepare_seconds,
            "environment": res.environment, "excerpt": excerpt,
            "output": {"stdout": res.stdout.to_dict(), "stderr": res.stderr.to_dict()},
            "cost_family": probe.cost_family,
        }
        rnd.probe_results.append(result)
        rnd.costs["probe_seconds"] = rnd.costs.get("probe_seconds", 0.0) + res.elapsed_seconds
        self._persist()
        return result

    def _record_declined_round(self, st: _EpisodeState, ev: ValidationEvent, trigger: RoundTrigger,
                               number: int) -> None:
        """Validation-only arm: reserve the round exactly as the diagnostic
        arms would, then decline it without diagnosis."""
        now = time.time()
        st.rounds.append(DiagnosticRound(
            round_id=f"{st.episode_id}-r{number}", round_number=number,
            validation_id=ev.validation_id, source_fingerprint=ev.repair_fingerprint or "",
            filesystem_fingerprint=ev.snapshot_digest, state="declined",
            policy_id=None, calibration_digest=None, limits=asdict(st.limits),
            terminal_reason="validation_only_arm",  # cleanup_outcome follows the release
            started_at=now, ended_at=now, trigger_source=trigger.source,
            failing_ids=list(trigger.failing_ids),
        ))

    def _render(self, ev: ValidationEvent, st: _EpisodeState) -> str:
        cls = ev.classification or {}
        env = ev.environment or {}
        if ev.status == "environment_failed":
            return _render_environment_failed(ev, env)
        if ev.status == "completed":
            result = f"{cls.get('status')} ({cls.get('adapter')}: {cls.get('reason')})"
        elif ev.status == "setup_failed":
            result = f"setup_failed (setup status {ev.setup_status}); the command did not run"
        else:
            result = f"{ev.status}" + (f": {ev.error_reason}" if ev.error_reason else "")
        lines = [
            f"validation_id: {ev.validation_id}",
            f"kind: {ev.kind}",
            f"result: {result}",
        ]
        if ev.exit_status is not None:
            lines.append(f"exit_status: {ev.exit_status}")
        if ev.elapsed_seconds is not None:
            lines.append(f"elapsed_seconds: {ev.elapsed_seconds:.1f}")
        if ev.output:
            text = ev.output["stdout"]["stored"]
            err = ev.output["stderr"]["stored"]
            if err.strip():
                text = f"{text}\n[stderr]\n{err}"
            if any(ev.output[s]["truncated"] for s in ("stdout", "stderr")):
                text += "\n[stored output truncated]"
            limit = max(2000, min(st.max_observation_length, 30000))
            lines.append("output:")
            lines.append(_excerpt(text, limit) or "(no output)")
        if (ev.related_check or {}).get("message"):
            lines.append(ev.related_check["message"])
        rnd = self._round_for(st, ev)
        if rnd is not None and rnd.evidence_card:
            lines.append(rnd.evidence_card)
        lines.append(f"environment: python={env.get('python_path') or 'none'}")
        return "\n".join(lines)


# Frozen model text for a startup failure (spec 0005, "Status flow").
ENVIRONMENT_FAILED_TEMPLATE = (
    "environment_failed: the validation copy's shell startup failed ({file}, {reason}); "
    "this is an infrastructure problem, not your setup_command."
)
PREAMBLE_LOG_SHOWN_BYTES = 2048


def _failed_startup_file(env: dict[str, Any]) -> str:
    """The startup file the preamble stopped in, or ``none``."""
    for f in reversed(env.get("startup_files") or []):
        if f.get("status") not in (0, "unreadable", "no_home", "not_reached"):
            return str(f.get("path"))
    return "none"


def _render_environment_failed(ev: ValidationEvent, env: dict[str, Any]) -> str:
    """No stdout or stderr: setup and command never ran."""
    log = (env.get("preamble_log") or "").encode()[-PREAMBLE_LOG_SHOWN_BYTES:]
    lines = [
        f"validation_id: {ev.validation_id}",
        f"kind: {ev.kind}",
        "result: " + ENVIRONMENT_FAILED_TEMPLATE.format(
            file=_failed_startup_file(env), reason=ev.error_reason or "unknown"),
    ]
    if ev.elapsed_seconds is not None:
        lines.append(f"elapsed_seconds: {ev.elapsed_seconds:.1f}")
    lines.append("startup log:")
    lines.append(log.decode(errors="replace") or "(empty)")
    return "\n".join(lines)
