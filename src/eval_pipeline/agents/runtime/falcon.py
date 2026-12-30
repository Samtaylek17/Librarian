"""FALCON episode state: identities, validation adapters, records, eligibility.

Spec: ``docs/specs/0004-falcon-executable-diagnosis``. This module is pure
logic. It never talks to Docker or a model; the sandbox in
``eval_pipeline.agents.execution.falcon_sandbox`` supplies workspace tar
streams and process results, and this module turns them into versioned
records and trigger decisions.
"""

from __future__ import annotations

import difflib
import hashlib
import io
import json
import re
import tarfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import PurePosixPath
from typing import Any, Iterable

# 2: clone ``environment`` and ``environment_failed`` (spec 0005).
# 6: ``related_check`` and what opened each round (spec 0008).
# 9: round ``estimates`` (ranked arm) and ``prose`` (prose arm), spec 0004 step 3;
#    ``prose`` is ``{card_bytes, truncated}`` since spec 0009.
SCHEMA_VERSION = 10
RESERVED_SCRATCH = ".falcon"
VALIDATION_KINDS = ("pytest", "unittest", "reproduction")
FALCON_MODES = ("validation", "prose", "fixed", "ranked")
CALLER_ROLES = ("orchestrator", "issue_analyzer")

# Frozen submit gate reminder (spec 0004, "Submit gate"). Its digest is
# recorded in episode metadata and study manifests; do not edit in place.
SUBMIT_REMINDER = (
    "Submit withheld once: the current source has changed and has not been "
    "validated with `validate_patch`. Call `validate_patch` on it now, then "
    "submit again. Your next submit will be accepted."
)

# Frozen source classifier (spec: "Candidate identity and validation interface").
_TEST_DIRS = frozenset({"test", "tests", "testing"})


def is_reserved_path(path: str) -> bool:
    parts = PurePosixPath(path).parts
    return bool(parts) and (parts[0] == ".git" or parts[0] == RESERVED_SCRATCH)


def is_source_path(path: str) -> bool:
    """True when ``path`` belongs to the repair fingerprint.

    Excludes any path component named test/tests/testing, basenames
    ``test_*``, ``*_test.py`` and ``conftest.py``, and reserved scratch.
    All other repository files count, not only Python files. This is an
    explicit approximation of repair identity, not an inference of intent.
    """
    if is_reserved_path(path):
        return False
    parts = PurePosixPath(path).parts
    if not parts or any(p in _TEST_DIRS for p in parts):
        return False
    name = parts[-1]
    return not (
        name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py"
    )


# ── Limits ───────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class FalconLimits:
    """Initial engineering defaults from the spec's limits table."""

    rounds_per_episode: int = 2
    generation_calls_per_round: int = 1
    min_hypotheses: int = 2
    max_hypotheses: int = 3
    max_probe_nodes: int = 6
    probe_executions_per_round: int = 3
    graph_json_bytes: int = 32 * 1024
    instrumentation_bytes: int = 32 * 1024
    context_bytes: int = 24 * 1024
    evidence_card_bytes: int = 8 * 1024
    stored_stream_bytes: int = 1024 * 1024
    snapshot_seconds: float = 60.0
    setup_seconds: float = 30.0
    reproduction_seconds: float = 60.0
    probe_seconds: float = 60.0
    round_seconds: float = 240.0
    cleanup_reserve_seconds: float = 15.0
    # Spec 0008, the related test check. 0 seconds turns it off.
    related_check_seconds: float = 30.0
    related_file_seconds: float = 10.0
    related_max_files: int = 10
    related_message_bytes: int = 2048

    @classmethod
    def from_overrides(cls, overrides: dict[str, Any] | None) -> "FalconLimits":
        if not overrides:
            return cls()
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(overrides) - known
        if unknown:
            raise ValueError(f"unknown falcon_limits keys: {sorted(unknown)}")
        return cls(**overrides)


# ── Workspace manifests ──────────────────────────────────────────────────
@dataclass(frozen=True)
class FileEntry:
    path: str
    kind: str  # "file" | "symlink" | "dir" (gitlinks) | "other"
    mode: int
    target: str | None
    digest: str | None
    size: int

    def canonical(self) -> list:
        return [self.path, self.kind, self.mode, self.target, self.digest]


@dataclass
class Workspace:
    """Enumerated repository state: entries plus retained file bytes."""

    entries: dict[str, FileEntry]
    contents: dict[str, bytes]

    @property
    def repair_fingerprint(self) -> str:
        return manifest_digest(e for p, e in self.entries.items() if is_source_path(p))

    @property
    def freshness_digest(self) -> str:
        return manifest_digest(self.entries.values())

    def file_digest(self, path: str) -> str | None:
        entry = self.entries.get(path)
        return entry.digest if entry else None


def _sha256(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def manifest_digest(entries: Iterable[FileEntry]) -> str:
    rows = sorted(e.canonical() for e in entries)
    return _sha256(json.dumps(rows, separators=(",", ":")).encode())


def normalize_member_path(name: str) -> str | None:
    path = PurePosixPath(name.lstrip("/"))
    parts = [p for p in path.parts if p != "."]
    if not parts or ".." in parts:
        return None
    return "/".join(parts)


def parse_workspace_tar(data: bytes) -> Workspace:
    """Parse the tar stream produced by the sandbox's enumeration script.

    Symlinks record their target without being followed. Reserved paths are
    dropped defensively even though the producer already excludes them.
    """
    entries: dict[str, FileEntry] = {}
    contents: dict[str, bytes] = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tar:
        for member in tar:
            path = normalize_member_path(member.name)
            if path is None or is_reserved_path(path):
                continue
            mode = member.mode & 0o7777
            if member.issym():
                target = member.linkname
                entries[path] = FileEntry(
                    path, "symlink", mode, target, _sha256(target.encode()), 0,
                )
            elif member.isfile():
                fh = tar.extractfile(member)
                blob = fh.read() if fh else b""
                contents[path] = blob
                entries[path] = FileEntry(path, "file", mode, None, _sha256(blob), len(blob))
            elif member.isdir():
                entries[path] = FileEntry(path, "dir", mode, None, None, 0)
            else:
                entries[path] = FileEntry(path, "other", mode, None, None, 0)
    return Workspace(entries, contents)


# ── Nonmutating baseline diff ────────────────────────────────────────────
@dataclass
class DiffResult:
    text: str
    digest: str
    changed_paths: list[str]
    omitted_paths: list[str]
    truncated: bool


def _decode(blob: bytes | None) -> str | None:
    if blob is None:
        return ""
    if b"\0" in blob:
        return None
    try:
        return blob.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _render_one(path: str, before: FileEntry | None, after: FileEntry | None,
                old: bytes | None, new: bytes | None) -> str:
    textual = (
        (before is None or before.kind == "file")
        and (after is None or after.kind == "file")
    )
    old_text, new_text = (_decode(old), _decode(new)) if textual else (None, None)
    if old_text is not None and new_text is not None:
        lines = difflib.unified_diff(
            old_text.splitlines(keepends=True), new_text.splitlines(keepends=True),
            fromfile="/dev/null" if before is None else f"a/{path}",
            tofile="/dev/null" if after is None else f"b/{path}", n=3,
        )
        body = "".join(l if l.endswith("\n") else l + "\n\\ No newline at end of file\n"
                       for l in lines)
        mode_note = ""
        if before and after and before.mode != after.mode:
            mode_note = f"mode {before.mode:o} -> {after.mode:o}\n"
        return f"diff {path}\n{mode_note}{body}"

    def describe(e: FileEntry | None) -> str:
        if e is None:
            return "absent"
        target = f" -> {e.target}" if e.target is not None else ""
        return f"{e.kind} mode {e.mode:o}{target} {e.digest}"

    return f"diff {path} (binary or non-text)\n  before: {describe(before)}\n  after:  {describe(after)}\n"


def render_diff(initial: Workspace, current: Workspace, cap_bytes: int) -> DiffResult:
    """Diff current bytes against retained initial bytes, independent of git.

    The digest covers the complete change set; the cap applies afterwards
    and omitted paths are recorded.
    """
    paths = sorted(set(initial.entries) | set(current.entries))
    changed = [
        p for p in paths
        if (initial.entries.get(p) and initial.entries[p].canonical())
        != (current.entries.get(p) and current.entries[p].canonical())
    ]
    chunks = [
        _render_one(p, initial.entries.get(p), current.entries.get(p),
                    initial.contents.get(p), current.contents.get(p))
        for p in changed
    ]
    full = "".join(chunks)
    kept: list[str] = []
    omitted: list[str] = []
    used = 0
    for path, chunk in zip(changed, chunks):
        size = len(chunk.encode())
        if used + size <= cap_bytes:
            kept.append(chunk)
            used += size
        else:
            omitted.append(path)
    text = "".join(kept)
    if omitted:
        text += f"[diff truncated: {len(omitted)} changed path(s) omitted: {', '.join(omitted)}]\n"
    return DiffResult(text, _sha256(full.encode()), changed, omitted, bool(omitted))


# ── Validation adapters ──────────────────────────────────────────────────
@dataclass
class Classification:
    status: str  # "failed" | "passed" | "blocked" | "unknown"
    adapter: str
    reason: str
    signature: list[list[str]] | None = None


_ADDR = re.compile(r"0x[0-9a-fA-F]+")
# Matches both the padded default summary and the bare ``-q`` summary.
_PYTEST_SUMMARY = re.compile(
    r"^(?:=+ )?(?P<body>\d+ [a-z]+(?:, \d+ [a-z]+)*|no tests ran)"
    r" in [0-9.]+ ?s(?:econds)?(?: \([^)]*\))?(?: =+)?\s*$",
    re.M,
)
_PYTEST_COUNT = re.compile(
    r"(\d+) (failed|passed|errors?|skipped|xfailed|xpassed|warnings?|deselected|rerun)"
)
_PYTEST_SHORT = re.compile(r"^(FAILED|ERROR) (\S+)", re.M)
_PYTEST_SECTION = re.compile(r"^=+ (FAILURES|ERRORS) =+\s*$", re.M)
_PYTEST_HEADER = re.compile(r"^_{3,} (.+?) _{3,}\s*$", re.M)
_UNITTEST_RAN = re.compile(r"^Ran (\d+) tests? in [0-9.]+s\s*$", re.M)
_UNITTEST_RESULT = re.compile(r"^(OK|FAILED)(?: \((.*)\))?\s*$", re.M)
_UNITTEST_CASE = re.compile(r"^(FAIL|ERROR): (\S+) \(([^)]+)\)", re.M)


def _stable_id(raw: str) -> str:
    return _ADDR.sub("0x?", raw)


def _signal_or_shell(exit_status: int, adapter: str) -> Classification | None:
    if exit_status >= 128:
        return Classification("blocked", adapter, f"signal exit {exit_status}")
    if exit_status in (126, 127):
        return Classification("blocked", adapter, f"command not runnable (exit {exit_status})")
    return None


def _pytest_signature(output: str) -> list[list[str]] | None:
    found = {(cat, _stable_id(test)) for cat, test in _PYTEST_SHORT.findall(output)}
    if not found:
        # Older pytest without a short summary: use section headers.
        sections = list(_PYTEST_SECTION.finditer(output))
        for i, sec in enumerate(sections):
            end = sections[i + 1].start() if i + 1 < len(sections) else len(output)
            cat = "FAILED" if sec.group(1) == "FAILURES" else "ERROR"
            for header in _PYTEST_HEADER.findall(output[sec.end():end]):
                header = re.sub(r"^ERROR at (?:setup|teardown) of ", "", header)
                found.add((cat, _stable_id(header)))
    return [list(x) for x in sorted(found)] or None


def classify_pytest(exit_status: int, output: str) -> Classification:
    blocked = _signal_or_shell(exit_status, "pytest")
    if blocked:
        return blocked
    summaries = list(_PYTEST_SUMMARY.finditer(output))
    if not summaries:
        return Classification("unknown", "pytest", "no pytest summary")
    counts: dict[str, int] = {}
    for n, word in _PYTEST_COUNT.findall(summaries[-1].group("body")):
        key = word.rstrip("s") if word in ("errors", "warnings") else word
        counts[key] = counts.get(key, 0) + int(n)
    failed, errors, passed = counts.get("failed", 0), counts.get("error", 0), counts.get("passed", 0)
    if "ERROR collecting" in output or "error during collection" in output.lower():
        return Classification("unknown", "pytest", "collection error")
    if exit_status == 1 and (failed or errors):
        return Classification(
            "failed", "pytest", f"{failed} failed, {errors} error(s), {passed} passed",
            _pytest_signature(output),
        )
    if exit_status == 0 and passed and not failed and not errors:
        return Classification("passed", "pytest", f"{passed} passed")
    names = {2: "interrupted", 3: "internal error", 4: "usage error", 5: "no tests collected"}
    return Classification(
        "unknown", "pytest", names.get(exit_status, f"exit {exit_status} with summary {counts}"),
    )


def classify_unittest(exit_status: int, output: str) -> Classification:
    blocked = _signal_or_shell(exit_status, "unittest")
    if blocked:
        return blocked
    ran = _UNITTEST_RAN.findall(output)
    results = _UNITTEST_RESULT.findall(output)
    if not ran or not results:
        return Classification("unknown", "unittest", "no unittest summary")
    n_ran = int(ran[-1])
    verdict, detail = results[-1]
    if n_ran == 0:
        return Classification("unknown", "unittest", "ran 0 tests")
    cases = _UNITTEST_CASE.findall(output)
    if any("_FailedTest" in where or "ModuleImportFailure" in where or "unittest.loader" in where
           for _, _, where in cases):
        return Classification("unknown", "unittest", "import failure")
    counts = dict(
        (k.strip(), int(v)) for k, v in re.findall(r"(\w+)=(\d+)", detail or "")
    )
    if verdict == "FAILED" and exit_status != 0 and (counts.get("failures") or counts.get("errors")):
        sig = sorted({
            (cat, _stable_id(where if where.endswith("." + name) else f"{where}.{name}"))
            for cat, name, where in cases
        })
        return Classification(
            "failed", "unittest",
            f"ran {n_ran}: failures={counts.get('failures', 0)} errors={counts.get('errors', 0)}",
            [list(x) for x in sig] or None,
        )
    if verdict == "OK" and exit_status == 0:
        return Classification("passed", "unittest", f"ran {n_ran}: OK")
    return Classification("unknown", "unittest", f"{verdict} with exit {exit_status}")


def classify_reproduction(exit_status: int, output: str, marker: str | None) -> Classification:
    if not marker:
        return Classification("unknown", "reproduction", "no failure marker declared")
    blocked = _signal_or_shell(exit_status, "reproduction")
    if blocked:
        return blocked
    present = marker in output
    if present and exit_status != 0:
        return Classification(
            "failed", "reproduction", f"marker present, exit {exit_status}",
            [["MARKER", marker], ["EXIT", str(exit_status)]],
        )
    if not present and exit_status == 0:
        return Classification("passed", "reproduction", "marker absent, exit 0")
    return Classification(
        "unknown", "reproduction",
        f"marker {'present' if present else 'absent'} with exit {exit_status}",
    )


def classify(kind: str, exit_status: int, output: str, failure_marker: str | None = None) -> Classification:
    if kind == "pytest":
        return classify_pytest(exit_status, output)
    if kind == "unittest":
        return classify_unittest(exit_status, output)
    if kind == "reproduction":
        return classify_reproduction(exit_status, output, failure_marker)
    raise ValueError(f"unrecognized validation kind {kind!r}")


# ── Records ──────────────────────────────────────────────────────────────
@dataclass
class ValidationEvent:
    """One ``validate_patch`` operation."""

    validation_id: str
    episode_id: str
    parent_tool_id: str | None
    command: str
    setup_command: str
    kind: str
    failure_marker: str | None
    caller_role: str = "orchestrator"
    invocation_agent_id: str | None = None
    # ``state`` walks capturing → validating → classified → resources_released
    # or ends in a recorded failure state.
    state: str = "capturing"
    # Operation outcome: completed | rejected | capture_blocked |
    # environment_failed | setup_failed | setup_timeout | timeout | cancelled |
    # descendants | resource_error | invalidated. ``environment_failed`` is a
    # host startup problem (spec 0005): blocked, never eligible or validated.
    status: str = "pending"
    classification: dict[str, Any] | None = None
    repair_fingerprint: str | None = None
    freshness_digest: str | None = None
    snapshot_id: str | None = None
    snapshot_digest: str | None = None
    resource_operation_ids: list[str] = field(default_factory=list)
    exit_status: int | None = None
    setup_status: int | None = None
    output: dict[str, Any] | None = None
    elapsed_seconds: float | None = None
    # Total capture time: scan, archive, and any fallback commit (spec 0007).
    capture_seconds: float | None = None
    capture_method: str | None = None  # transplant | commit
    fallback_reason: str | None = None
    capture_scan_seconds: float | None = None
    capture_archive_bytes: int | None = None
    clone_prepare_seconds: float | None = None
    clone_source_stable: bool | None = None
    candidate_stable: bool | None = None
    trigger: dict[str, Any] | None = None
    error_reason: str | None = None
    # Spec 0005 clone startup environment; never part of any signature.
    environment: dict[str, Any] | None = None
    # Spec 0007 parity mode only: both capture paths' results and the scan check.
    parity: dict[str, Any] | None = None
    # Spec 0008: hash of the files that can change the related test check's
    # result, and the check, or why it did not run.
    check_fingerprint: str | None = None
    related_check: dict[str, Any] | None = None
    started_at: float = field(default_factory=time.time)

    @property
    def recognized_failure(self) -> bool:
        return (
            self.status == "completed"
            and bool(self.classification)
            and self.classification.get("status") == "failed"
        )

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": SCHEMA_VERSION, "record": "validation_event", **asdict(self)}


@dataclass
class DiagnosticRound:
    round_id: str
    round_number: int
    validation_id: str
    source_fingerprint: str
    filesystem_fingerprint: str | None
    state: str
    policy_id: str | None
    calibration_digest: str | None
    limits: dict[str, Any]
    graph: dict[str, Any] | None = None
    context_digest: str | None = None
    terminal_reason: str | None = None
    cleanup_outcome: str | None = None
    started_at: float = field(default_factory=time.time)
    ended_at: float | None = None
    # Diagnostic arms (spec 0004 "Round lifecycle"); empty in the
    # validation only arm.
    caller_role: str | None = None
    context_omissions: list[dict[str, Any]] = field(default_factory=list)
    generation: dict[str, Any] | None = None
    graph_rejection: str | None = None
    # Spec 0006: ``graph`` is always the graph as submitted. Probes that
    # cannot print the marker are listed here, and ``pruned_graph`` is the
    # graph traversal ran on (null when nothing was dropped).
    dropped_probes: list[dict[str, str]] = field(default_factory=list)
    pruned_graph: dict[str, Any] | None = None
    dependency_manifests: dict[str, Any] | None = None
    reproduction: dict[str, Any] | None = None
    traversal: list[dict[str, Any]] = field(default_factory=list)
    probe_results: list[dict[str, Any]] = field(default_factory=list)
    surviving_hypotheses: list[str] | None = None
    freshness: dict[str, Any] | None = None
    evidence_card: str | None = None
    costs: dict[str, float] = field(default_factory=dict)
    # Spec 0008: what opened the round, its failing tests at that moment, and
    # for the related check the ones that failed again in reproduction.
    trigger_source: str = "validation"
    failing_ids: list[str] = field(default_factory=list)
    reproduced_ids: list[str] | None = None
    # Build plan step 3: the ranked arm's per family estimates and their
    # sources, so replay can recompute its scores. Prose arm (spec 0009):
    # ``{card_bytes, truncated}`` of the card returned.
    estimates: dict[str, Any] | None = None
    prose: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": SCHEMA_VERSION, "record": "diagnostic_round", **asdict(self)}


@dataclass(frozen=True)
class RoundTrigger:
    """The failure a round diagnoses (spec 0008, "Starting a round")."""

    source: str  # "validation" | "related_tests"
    kind: str
    command: str
    setup_command: str
    output: str
    exit_status: int | None
    classification: dict[str, Any] | None
    failing_ids: tuple[str, ...] = ()
    # Related check only: the files that failed on the patch, for reproduction.
    failed_files: tuple[str, ...] = ()

    @classmethod
    def from_validation(cls, ev: ValidationEvent) -> "RoundTrigger":
        out = ev.output or {}
        signature = (ev.classification or {}).get("signature") or []
        return cls(
            source="validation", kind=ev.kind, command=ev.command, setup_command=ev.setup_command,
            output=(out.get("stdout", {}).get("stored", "") + "\n" + out.get("stderr", {}).get("stored", "")),
            exit_status=ev.exit_status, classification=ev.classification,
            failing_ids=() if ev.kind == "reproduction" else tuple(sorted({i for _, i in signature})),
        )


@dataclass
class TriggerDecision:
    eligible: bool
    reason: str
    round_number: int | None = None


class RoundAllowance:
    """Deterministic round eligibility (AC-2).

    A round needs a completed validation with a recognized failure, its own
    or one the related test check found, whose repair fingerprint differs
    from the initial source and from every previously reserved fingerprint,
    with stable candidate and clone source, and an unused allowance. A later
    round opened by the related check also needs a failing test that no
    earlier round had (spec 0008, AC-43).
    """

    def __init__(self, initial_fingerprint: str, max_rounds: int = 2):
        self.initial_fingerprint = initial_fingerprint
        self.max_rounds = max_rounds
        self.reserved: list[str] = []
        self.failing_ids: set[str] = set()

    def decide(self, event: ValidationEvent, trigger: RoundTrigger) -> TriggerDecision:
        if event.status != "completed":
            return TriggerDecision(False, f"operation_{event.status}")
        status = (trigger.classification or {}).get("status")
        if status != "failed":
            return TriggerDecision(False, f"not_failed_{status}")
        if event.candidate_stable is not True:
            return TriggerDecision(False, "candidate_changed")
        if event.clone_source_stable is not True:
            return TriggerDecision(False, "clone_source_changed")
        fp = event.repair_fingerprint
        if fp is None or fp == self.initial_fingerprint:
            return TriggerDecision(False, "unchanged_from_initial_source")
        if fp in self.reserved:
            return TriggerDecision(False, "repeat_source_fingerprint")
        if len(self.reserved) >= self.max_rounds:
            return TriggerDecision(False, "round_limit")
        if trigger.source == "related_tests" and self.reserved and self.failing_ids.issuperset(trigger.failing_ids):
            return TriggerDecision(False, "no_new_failing_test")
        self.reserved.append(fp)
        self.failing_ids.update(trigger.failing_ids)
        return TriggerDecision(True, "eligible", len(self.reserved))


@dataclass
class GateDecision:
    """One attempted submit seen by the submit gate: an orchestrator
    ``submit`` call, or the final end of its text only turns (spec 0012)."""

    gate_id: str
    episode_id: str
    tool_call_id: str | None  # null for a "text_end"
    trigger: str  # "submit_call" | "text_end"
    repair_fingerprint: str | None
    decision: str  # "withheld" | "allowed" | "skipped"
    reason: str
    matched_validation_id: str | None
    remaining_seconds: float
    recorded_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": SCHEMA_VERSION, "record": "submit_gate_decision", **asdict(self)}


def gate_threshold_seconds(limits: "FalconLimits") -> float:
    """Snapshot capture plus one setup script plus two cleanup reserves."""
    return limits.snapshot_seconds + limits.setup_seconds + 2 * limits.cleanup_reserve_seconds


def decide_gate(*, already_withheld: bool, current_fingerprint: str | None, read_failed: bool,
                initial_fingerprint: str, validations: Iterable[ValidationEvent],
                remaining_seconds: float, limits: "FalconLimits") -> tuple[str, str, str | None]:
    """Apply the spec's ordered gate table; first matching row wins.

    Returns ``(decision, reason, matched_validation_id)``.
    """
    if already_withheld:
        return "allowed", "already_reminded", None
    if read_failed or current_fingerprint is None:
        return "skipped", "read_failed", None
    if current_fingerprint == initial_fingerprint:
        return "allowed", "unchanged_from_initial", None
    for ev in validations:
        if ev.status == "completed" and ev.repair_fingerprint == current_fingerprint:
            return "allowed", "validated", ev.validation_id
    if remaining_seconds < gate_threshold_seconds(limits):
        return "skipped", "insufficient_time", None
    return "withheld", "unvalidated_change", None


@dataclass
class ReadProvenance:
    observation_id: str | None
    role: str
    path: str
    view_range: list[int] | None
    file_digest: str
    recorded_at: float = field(default_factory=time.time)


def stream_capture_dict(*, stored: str, digest: str, total_bytes: int, truncated: bool) -> dict[str, Any]:
    return {"stored": stored, "digest": digest, "total_bytes": total_bytes, "truncated": truncated}
