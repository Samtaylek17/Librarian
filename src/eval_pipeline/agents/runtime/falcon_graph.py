"""FALCON diagnostic graphs: contract, traversal, context, evidence.

Spec: ``docs/specs/0004-falcon-executable-diagnosis`` ("Graph contract and
execution", "Round lifecycle and diagnostic context"). Pure logic: no Docker
and no model. The runner feeds it the submitted JSON, the immutable
prevalidation workspace, and observed probe results; every decision made
here is recorded so a replay can recompute it from persisted artifacts.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field, replace
from pathlib import PurePosixPath
from typing import Any

from eval_pipeline.agents.runtime.falcon import (
    FalconLimits,
    FileEntry,
    Workspace,
    is_reserved_path,
)

UNKNOWN = "unknown"
COST_FAMILIES = ("inspection", "python_reproduction", "targeted_test")
OBSERVATION_PREFIX = "FALCON_OBSERVATION="
POLICY_FIXED = "fixed_order_v1"
POLICY_RANKED = "separation_per_second_v1"
ZERO_SEPARATION = "zero_separation"
_ID = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,31}$")
_LABEL = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")
MAX_PATH_BYTES = 1024


class GraphRejected(ValueError):
    """The submission broke the graph contract; ``reason`` is recorded."""


def _sha256(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


# ── Contract ─────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Instrumentation:
    op: str  # "create_file" | "replace_text"
    path: str
    content: str | None = None
    old: str | None = None
    new: str | None = None

    def size(self) -> int:
        return sum(len((s or "").encode()) for s in (self.content, self.old, self.new))


@dataclass(frozen=True)
class ProbeNode:
    id: str
    command: str
    cost_family: str
    labels: tuple[str, ...]
    branches: dict[str, tuple[str, ...]]
    dependencies: tuple[str, ...] = ()
    instrumentation: tuple[Instrumentation, ...] = ()


@dataclass(frozen=True)
class Hypothesis:
    id: str
    explanation: str
    predictions: dict[str, str]
    evidence: tuple[str, ...] = ()

    def predicts(self, probe_id: str) -> str:
        return self.predictions.get(probe_id, UNKNOWN)


@dataclass(frozen=True)
class Graph:
    hypotheses: tuple[Hypothesis, ...]
    probes: tuple[ProbeNode, ...]  # declared order, used for tie breaks
    root: tuple[str, ...]

    def probe(self, probe_id: str) -> ProbeNode:
        return next(p for p in self.probes if p.id == probe_id)

    def hypothesis(self, hyp_id: str) -> Hypothesis:
        return next(h for h in self.hypotheses if h.id == hyp_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "root": list(self.root),
            "hypotheses": [
                {"id": h.id, "explanation": h.explanation,
                 "predictions": {p.id: h.predicts(p.id) for p in self.probes},
                 "evidence": list(h.evidence)}
                for h in self.hypotheses
            ],
            "probes": [
                {"id": p.id, "command": p.command, "cost_family": p.cost_family,
                 "labels": list(p.labels),
                 "branches": {k: list(v) for k, v in p.branches.items()},
                 "dependencies": list(p.dependencies),
                 "instrumentation": [asdict(i) for i in p.instrumentation]}
                for p in self.probes
            ],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Graph":
        """Rebuild a persisted graph (``to_dict`` output) for replay. The
        record was validated when it was submitted, so no checks run here."""
        probes = tuple(
            ProbeNode(p["id"], p["command"], p["cost_family"], tuple(p["labels"]),
                      {k: tuple(v) for k, v in p["branches"].items()},
                      tuple(p.get("dependencies", [])),
                      tuple(Instrumentation(**i) for i in p.get("instrumentation", [])))
            for p in d["probes"]
        )
        hyps = tuple(Hypothesis(h["id"], h["explanation"], dict(h["predictions"]),
                                tuple(h.get("evidence", []))) for h in d["hypotheses"])
        return cls(hyps, probes, tuple(d["root"]))


@dataclass
class Submission:
    decision: str  # "graph" | "decline" | "no_observable_probes"
    graph: Graph | None = None  # always the graph as submitted
    reason: str | None = None
    # Spec 0006: probes that cannot print the marker, in declared order,
    # and the graph traversal runs on (None when nothing was dropped).
    dropped: tuple[dict[str, str], ...] = ()
    pruned: Graph | None = None

    @property
    def effective(self) -> Graph | None:
        """The graph every later step uses: pruned when there is one."""
        return self.pruned if self.pruned is not None else self.graph


DROP_REASON = "no_observation_marker"


def is_observable(probe: ProbeNode) -> bool:
    """Spec 0006 AC-20: plain substring tests on the submitted text only. A
    created file counts only when the command names its path; any
    ``replace_text`` ``new`` counts, since the command may import it."""
    if OBSERVATION_PREFIX in probe.command:
        return True
    for op in probe.instrumentation:
        if op.op == "create_file" and op.path in probe.command \
                and OBSERVATION_PREFIX in (op.content or ""):
            return True
        if op.op == "replace_text" and OBSERVATION_PREFIX in (op.new or ""):
            return True
    return False


def prune_graph(graph: Graph, drop: set[str]) -> Graph:
    """Remove ``drop`` from probes, root, every branch list, and every
    prediction. Each kept probe keeps every label key in ``branches``."""
    probes = tuple(
        replace(p, branches={k: tuple(t for t in v if t not in drop) for k, v in p.branches.items()})
        for p in graph.probes if p.id not in drop
    )
    hyps = tuple(
        replace(h, predictions={k: v for k, v in h.predictions.items() if k not in drop})
        for h in graph.hypotheses
    )
    return Graph(hyps, probes, tuple(r for r in graph.root if r not in drop))


def _req(obj: dict, key: str, kind: type, where: str) -> Any:
    if key not in obj:
        raise GraphRejected(f"{where}: missing {key!r}")
    value = obj[key]
    if not isinstance(value, kind) or isinstance(value, bool) and kind is not bool:
        raise GraphRejected(f"{where}: {key!r} must be {kind.__name__}")
    return value


def _str_list(value: Any, where: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise GraphRejected(f"{where} must be a list of strings")
    return value


def _check_id(value: str, where: str, seen: set[str]) -> str:
    if not _ID.match(value):
        raise GraphRejected(f"{where}: invalid id {value!r}")
    if value in seen:
        raise GraphRejected(f"{where}: duplicate id {value!r}")
    seen.add(value)
    return value


def parse_submission(raw: str, limits: FalconLimits, snapshot: Workspace) -> Submission:
    """Strict structural and path validation of one ``submit_diagnostic_graph``
    payload. Raises :class:`GraphRejected` with the first broken rule."""
    if len(raw.encode()) > limits.graph_json_bytes:
        raise GraphRejected(f"graph JSON exceeds {limits.graph_json_bytes} bytes")
    try:
        obj = json.loads(raw)
    except ValueError as e:
        raise GraphRejected(f"not valid JSON: {e}") from None
    if not isinstance(obj, dict):
        raise GraphRejected("submission must be a JSON object")
    decision = obj.get("decision")
    if decision == "decline":
        reason = obj.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise GraphRejected("decline: missing 'reason'")
        return Submission("decline", reason=reason.strip()[:2000])
    if decision != "graph":
        raise GraphRejected("'decision' must be \"graph\" or \"decline\"")

    ids: set[str] = set()
    raw_probes = _req(obj, "probes", list, "graph")
    if not 1 <= len(raw_probes) <= limits.max_probe_nodes:
        raise GraphRejected(f"graph: 1 to {limits.max_probe_nodes} probes required")
    probes: list[ProbeNode] = []
    for i, rp in enumerate(raw_probes):
        where = f"probes[{i}]"
        if not isinstance(rp, dict):
            raise GraphRejected(f"{where} must be an object")
        pid = _check_id(_req(rp, "id", str, where), where, ids)
        command = _req(rp, "command", str, where)
        if not command.strip():
            raise GraphRejected(f"{where}: empty command")
        family = _req(rp, "cost_family", str, where)
        if family not in COST_FAMILIES:
            raise GraphRejected(f"{where}: cost_family must be one of {', '.join(COST_FAMILIES)}")
        labels = _str_list(_req(rp, "labels", list, where), f"{where}.labels")
        if not labels or len(set(labels)) != len(labels):
            raise GraphRejected(f"{where}: labels must be nonempty and distinct")
        for label in labels:
            if label == UNKNOWN or not _LABEL.match(label):
                raise GraphRejected(f"{where}: invalid label {label!r}")
        raw_branches = _req(rp, "branches", dict, where)
        extra = set(raw_branches) - set(labels) - {UNKNOWN}
        if extra or set(labels) - set(raw_branches):
            raise GraphRejected(f"{where}: branches must have exactly one entry per label")
        if raw_branches.get(UNKNOWN, []) != []:
            raise GraphRejected(f"{where}: the unknown branch is terminal and must be empty")
        branches = {
            label: tuple(_str_list(raw_branches[label], f"{where}.branches.{label}"))
            for label in labels
        }
        deps = tuple(_str_list(rp.get("dependencies", []), f"{where}.dependencies"))
        instr = tuple(_parse_instrumentation(rp.get("instrumentation", []), where))
        if sum(op.size() for op in instr) > limits.instrumentation_bytes:
            raise GraphRejected(f"{where}: instrumentation exceeds {limits.instrumentation_bytes} bytes")
        probes.append(ProbeNode(pid, command, family, tuple(labels), branches, deps, instr))
    by_id = {p.id: p for p in probes}

    raw_hyps = _req(obj, "hypotheses", list, "graph")
    if not limits.min_hypotheses <= len(raw_hyps) <= limits.max_hypotheses:
        raise GraphRejected(
            f"graph: {limits.min_hypotheses} to {limits.max_hypotheses} hypotheses required")
    hyps: list[Hypothesis] = []
    for i, rh in enumerate(raw_hyps):
        where = f"hypotheses[{i}]"
        if not isinstance(rh, dict):
            raise GraphRejected(f"{where} must be an object")
        hid = _check_id(_req(rh, "id", str, where), where, ids)
        explanation = _req(rh, "explanation", str, where).strip()
        if not explanation:
            raise GraphRejected(f"{where}: empty explanation")
        preds = rh.get("predictions", {})
        if not isinstance(preds, dict):
            raise GraphRejected(f"{where}: predictions must be an object")
        for pid, label in preds.items():
            if pid not in by_id:
                raise GraphRejected(f"{where}: prediction for unknown probe {pid!r}")
            if label != UNKNOWN and label not in by_id[pid].labels:
                raise GraphRejected(f"{where}: prediction {label!r} is not a label of {pid}")
        evidence = tuple(_str_list(rh.get("evidence", []), f"{where}.evidence"))
        full = {p.id: preds.get(p.id, UNKNOWN) for p in probes}
        hyps.append(Hypothesis(hid, explanation, full, evidence))

    root = _str_list(_req(obj, "root", list, "graph"), "root")
    if not root or len(set(root)) != len(root):
        raise GraphRejected("root must be a nonempty list of distinct probe ids")
    for pid in root:
        if pid not in by_id:
            raise GraphRejected(f"root references unknown probe {pid!r}")
    for p in probes:
        for label, targets in p.branches.items():
            for t in targets:
                if t not in by_id:
                    raise GraphRejected(f"{p.id}.branches.{label} references unknown probe {t!r}")
    _check_acyclic(root, by_id)

    graph = Graph(tuple(hyps), tuple(probes), tuple(root))
    # Spec 0006: structural rules ran on the submitted graph above, so
    # dropped probes still counted toward the limits. Now the marker check,
    # then path and instrumentation checks on kept probes only.
    dropped = tuple({"probe_id": p.id, "reason": DROP_REASON}
                    for p in probes if not is_observable(p))
    if not dropped:
        pruned = None
    else:
        pruned = prune_graph(graph, {d["probe_id"] for d in dropped})
        if not pruned.root:
            return Submission("no_observable_probes", graph=graph, dropped=dropped)
    for p in (pruned or graph).probes:
        dependency_manifest(p, snapshot)  # raises on bad paths or targets
    return Submission("graph", graph=graph, dropped=dropped, pruned=pruned)


def _parse_instrumentation(raw: Any, where: str) -> list[Instrumentation]:
    if not isinstance(raw, list):
        raise GraphRejected(f"{where}.instrumentation must be a list")
    ops = []
    for j, ro in enumerate(raw):
        w = f"{where}.instrumentation[{j}]"
        if not isinstance(ro, dict):
            raise GraphRejected(f"{w} must be an object")
        op = _req(ro, "op", str, w)
        path = _req(ro, "path", str, w)
        if op == "create_file":
            ops.append(Instrumentation(op, path, content=_req(ro, "content", str, w)))
        elif op == "replace_text":
            old = _req(ro, "old", str, w)
            if not old:
                raise GraphRejected(f"{w}: empty 'old'")
            ops.append(Instrumentation(op, path, old=old, new=_req(ro, "new", str, w)))
        else:
            raise GraphRejected(f"{w}: op must be create_file or replace_text")
    return ops


def _check_acyclic(root: list[str], by_id: dict[str, ProbeNode]) -> None:
    """Every reachable path must be acyclic, so no path runs a probe twice."""
    state: dict[str, int] = {}  # 1 = on stack, 2 = done

    def visit(pid: str, trail: list[str]) -> None:
        if state.get(pid) == 1:
            raise GraphRejected("cycle: " + " -> ".join(trail + [pid]))
        if state.get(pid) == 2:
            return
        state[pid] = 1
        for targets in by_id[pid].branches.values():
            for t in targets:
                visit(t, trail + [pid])
        state[pid] = 2

    for pid in root:
        visit(pid, [])


# ── Paths and host computed dependency manifests ─────────────────────────
def _norm_path(path: str, where: str) -> str:
    if not path or len(path.encode()) > MAX_PATH_BYTES or "\0" in path or "\n" in path or "\t" in path:
        raise GraphRejected(f"{where}: invalid path {path!r}")
    p = PurePosixPath(path)
    if p.is_absolute() or ".." in p.parts or str(p) != path.rstrip("/") or path.endswith("/"):
        raise GraphRejected(f"{where}: path must be repository relative and normalized: {path!r}")
    if is_reserved_path(path):
        raise GraphRejected(f"{where}: reserved path {path!r}")
    return str(p)


def _through_symlink(path: str, snapshot: Workspace) -> str | None:
    parts = PurePosixPath(path).parts
    for i in range(1, len(parts)):
        prefix = "/".join(parts[:i])
        entry = snapshot.entries.get(prefix)
        if entry is not None and entry.kind != "dir":
            return prefix
    return None


def _escapes(entry: FileEntry) -> bool:
    target = entry.target or ""
    if target.startswith("/"):
        return True
    depth = len(PurePosixPath(entry.path).parts) - 1
    for part in PurePosixPath(target).parts:
        depth += -1 if part == ".." else (0 if part == "." else 1)
        if depth < 0:
            return True
    return False


@dataclass(frozen=True)
class DependencyExpectation:
    path: str
    kind: str  # "file" | "symlink" | "absent"
    mode: int | None
    digest: str | None  # file bytes, or the symlink target text
    target: str | None


@dataclass(frozen=True)
class InstrumentedFile:
    path: str
    before_digest: str | None  # None when created
    after_digest: str
    after: bytes


def dependency_manifest(probe: ProbeNode, snapshot: Workspace) -> list[DependencyExpectation]:
    """Expected modes, targets, and digests for every declared dependency
    and every instrumentation target, from the prevalidation snapshot only.
    Model output never supplies these values."""
    out: dict[str, DependencyExpectation] = {}
    created = {op.path for op in probe.instrumentation if op.op == "create_file"}
    for path in probe.dependencies:
        _add_existing(out, _norm_path(path, f"{probe.id}.dependencies"), snapshot, probe.id)
    for op in probe.instrumentation:
        path = _norm_path(op.path, f"{probe.id}.instrumentation")
        via = _through_symlink(path, snapshot)
        if via:
            raise GraphRejected(f"{probe.id}: {path!r} passes through non directory {via!r}")
        if op.op == "create_file":
            if path in snapshot.entries:
                raise GraphRejected(f"{probe.id}: create_file target exists: {path!r}")
            out[path] = DependencyExpectation(path, "absent", None, None, None)
        elif path not in created:
            _add_existing(out, path, snapshot, probe.id)
            if out[path].kind != "file":
                raise GraphRejected(f"{probe.id}: replace_text target is not a regular file: {path!r}")
    instrumentation_plan(probe, snapshot)  # uniqueness of replacements
    return list(out.values())


def _add_existing(out: dict, path: str, snapshot: Workspace, pid: str) -> None:
    via = _through_symlink(path, snapshot)
    if via:
        raise GraphRejected(f"{pid}: {path!r} passes through non directory {via!r}")
    entry = snapshot.entries.get(path)
    if entry is None:
        raise GraphRejected(f"{pid}: dependency not in the repository snapshot: {path!r}")
    if entry.kind == "symlink":
        if _escapes(entry) or any(c in (entry.target or "") for c in "\t\n\0"):
            raise GraphRejected(f"{pid}: dependency is an escaping or unsupported symlink: {path!r}")
        out[path] = DependencyExpectation(path, "symlink", entry.mode, entry.digest, entry.target)
    elif entry.kind == "file":
        out[path] = DependencyExpectation(path, "file", entry.mode, entry.digest, None)
    else:
        raise GraphRejected(f"{pid}: unsupported dependency kind {entry.kind!r}: {path!r}")


def instrumentation_plan(probe: ProbeNode, snapshot: Workspace) -> list[InstrumentedFile]:
    """Apply the probe's operations, in order, to snapshot bytes. The clone
    only receives the resulting files after its dependency checks pass, so
    the host's expected hashes cannot be overridden by model output."""
    current: dict[str, bytes] = {}
    before: dict[str, str | None] = {}
    for op in probe.instrumentation:
        path = op.path
        if path not in current:
            if op.op == "create_file":
                before[path] = None
                current[path] = b""
            else:
                if path not in snapshot.contents:
                    raise GraphRejected(f"{probe.id}: replace_text target missing: {path!r}")
                before[path] = snapshot.entries[path].digest
                current[path] = snapshot.contents[path]
        if op.op == "create_file":
            if before[path] is not None or current[path]:
                raise GraphRejected(f"{probe.id}: create_file would overwrite {path!r}")
            current[path] = (op.content or "").encode()
        else:
            old, new = (op.old or "").encode(), (op.new or "").encode()
            n = current[path].count(old)
            if n != 1:
                raise GraphRejected(
                    f"{probe.id}: replace_text 'old' must occur exactly once in {path!r} (found {n})")
            current[path] = current[path].replace(old, new, 1)
    return [InstrumentedFile(p, before[p], _sha256(b), b) for p, b in current.items()]


# ── Observations ─────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Observation:
    value: str | None
    evidence: str | None
    reason: str  # "ok" or why the probe follows the unknown branch


def parse_observation(stdout: str, labels: tuple[str, ...]) -> Observation:
    lines = [ln for ln in stdout.splitlines() if ln.startswith(OBSERVATION_PREFIX)]
    if not lines:
        return Observation(None, None, "missing_marker")
    if len(lines) > 1:
        return Observation(None, None, "multiple_markers")
    try:
        obj = json.loads(lines[0][len(OBSERVATION_PREFIX):])
    except ValueError:
        return Observation(None, None, "malformed_marker")
    if not isinstance(obj, dict) or not isinstance(obj.get("value"), str) \
            or not isinstance(obj.get("evidence"), str):
        return Observation(None, None, "malformed_marker")
    if obj["value"] not in labels:
        return Observation(None, obj["evidence"][:2000], "unexpected_label")
    return Observation(obj["value"], obj["evidence"][:2000], "ok")


# ── Traversal ────────────────────────────────────────────────────────────
@dataclass
class TraversalStep:
    incoming_frontier: list[str]
    surviving: list[str]
    scores: dict[str, Any] | None
    selected: str | None
    observed: str | None
    outgoing_frontier: list[str]
    surviving_after: list[str]
    reason: str


@dataclass
class Traversal:
    """Frontier and surviving hypotheses. Deterministic: replaying the same
    graph and observations gives the same steps."""

    graph: Graph
    frontier: list[str] = field(default_factory=list)
    surviving: list[str] = field(default_factory=list)
    executed: list[str] = field(default_factory=list)
    steps: list[TraversalStep] = field(default_factory=list)
    terminal: str | None = None  # "favored" | inconclusive reasons

    @classmethod
    def start(cls, graph: Graph) -> "Traversal":
        return cls(graph, list(graph.root), [h.id for h in graph.hypotheses])

    @property
    def outcome(self) -> str | None:
        if self.terminal is None:
            return None
        return "completed" if self.terminal == "favored" else "inconclusive"

    def candidates(self) -> list[str]:
        """Reachable nodes not yet executed, in declared order."""
        return [p.id for p in self.graph.probes if p.id in self.frontier and p.id not in self.executed]

    def select_fixed(self) -> str | None:
        """First declared reachable node not yet executed."""
        found = self.candidates()
        return found[0] if found else None

    def separation(self, probe_id: str) -> float:
        """Pairs of surviving hypotheses whose predictions for the probe are
        different known labels, over all pairs. Unknown separates nothing."""
        preds = [self.graph.hypothesis(h).predicts(probe_id) for h in self.surviving]
        n = len(preds)
        if n < 2:
            return 0.0
        apart = sum(1 for i in range(n) for j in range(i + 1, n)
                    if UNKNOWN not in (preds[i], preds[j]) and preds[i] != preds[j])
        return apart / (n * (n - 1) / 2)

    def score(self, estimate: Any) -> dict[str, dict[str, Any]]:
        """Separation per estimated second for every candidate.
        ``estimate(family)`` gives ``(seconds, source)``."""
        out = {}
        for pid in self.candidates():
            seconds, source = estimate(self.graph.probe(pid).cost_family)
            sep = self.separation(pid)
            out[pid] = {"separation": sep, "estimated_seconds": seconds, "estimate_source": source,
                        "score": sep / max(seconds, 0.001)}
        return out

    def select_ranked(self, estimate: Any) -> tuple[str | None, dict[str, dict[str, Any]]]:
        """The greatest score, ties by declared order. When every candidate
        scores zero the traversal abstains: it records the scores, ends
        inconclusive, and spends no probe."""
        scores = self.score(estimate)
        if not scores:
            return None, scores
        best = max(s["score"] for s in scores.values())
        if best <= 0:
            self.steps.append(TraversalStep(list(self.frontier), list(self.surviving), scores, None,
                                            None, list(self.frontier), list(self.surviving),
                                            ZERO_SEPARATION))
            self.end(ZERO_SEPARATION)
            return None, scores
        return next(pid for pid, s in scores.items() if s["score"] == best), scores

    def end(self, reason: str) -> None:
        self.terminal = self.terminal or reason

    def observe(self, probe_id: str, label: str | None, *, budget_left: int,
                scores: dict[str, Any] | None = None) -> str | None:
        """Apply one probe result. ``label`` is None for the unknown branch.
        Returns the terminal reason, or None to keep probing."""
        if probe_id in self.executed:
            raise ValueError(f"probe {probe_id} already executed")
        incoming, before = list(self.frontier), list(self.surviving)
        self.executed.append(probe_id)
        probe = self.graph.probe(probe_id)
        if label is None:
            reason = "unknown_observation"
            self.frontier = []
        else:
            self.surviving = [
                h for h in self.surviving
                if self.graph.hypothesis(h).predicts(probe_id) in (label, UNKNOWN)
            ]
            self.frontier = [t for t in probe.branches[label] if t not in self.executed]
            if not self.surviving:
                reason = "no_hypothesis_survived"
            elif len(self.surviving) == 1:
                reason = "favored"
            elif not self.frontier:
                reason = "frontier_exhausted"
            elif budget_left <= 0:
                reason = "probe_limit"
            else:
                reason = "continue"
        self.steps.append(TraversalStep(incoming, before, scores, probe_id, label,
                                        list(self.frontier), list(self.surviving), reason))
        if reason != "continue":
            self.end(reason)
            return reason
        return None


# ── Replay ───────────────────────────────────────────────────────────────
def replay_round(record: dict[str, Any], estimate: Any = None) -> dict[str, Any]:
    """Recompute one persisted round's traversal decisions from its graph,
    policy, recorded estimates, and probe results, with no model and no
    Docker, and compare them with the persisted steps.

    ``estimate(family) -> (seconds, source)`` is needed for the ranked
    policy; the caller builds it from the round's ``estimates`` record."""
    out: dict[str, Any] = {"round_id": record.get("round_id"), "policy_id": record.get("policy_id")}
    raw = record.get("pruned_graph") or record.get("graph")
    if raw is None or record.get("reproduction") is None or not (
            record.get("probe_results") or record.get("traversal")):
        return {**out, "replayed": False, "reason": "no_traversal"}
    ranked = record.get("policy_id") == POLICY_RANKED
    if ranked and estimate is None:
        return {**out, "replayed": False, "reason": "no_estimates"}
    graph = Graph.from_dict(raw)
    limit = int(record["limits"]["probe_executions_per_round"])
    results = list(record.get("probe_results") or [])
    trav = Traversal.start(graph)
    problems: list[str] = []
    executed = 0
    while trav.terminal is None:
        scores = None
        if ranked:
            pid, scores = trav.select_ranked(estimate)
            if trav.terminal is not None:
                break
        else:
            pid = trav.select_fixed()
        if pid is None:
            trav.end("frontier_exhausted")
            break
        if not results:
            break  # the runner stopped before running ``pid``: time budget
        res = results.pop(0)
        if res.get("probe_id") != pid:
            problems.append(f"selected {pid}, recorded {res.get('probe_id')}")
            break
        executed += 1
        trav.observe(pid, res.get("observation"), budget_left=limit - executed, scores=scores)
    steps = [asdict(s) for s in trav.steps]
    stored = record.get("traversal") or []
    if len(steps) != len(stored):
        problems.append(f"{len(steps)} steps recomputed, {len(stored)} recorded")
    for i, (a, b) in enumerate(zip(steps, stored)):
        for key in a:
            if a[key] != b.get(key):
                problems.append(f"step {i} {key}: recomputed {a[key]!r}, recorded {b.get(key)!r}")
    if results:
        problems.append(f"{len(results)} recorded probe results were never selected")
    if record.get("surviving_hypotheses") is not None and \
            list(trav.surviving) != list(record["surviving_hypotheses"]):
        problems.append(f"surviving {trav.surviving}, recorded {record['surviving_hypotheses']}")
    return {**out, "replayed": True, "matches": not problems, "problems": problems,
            "terminal": trav.terminal, "steps": len(steps)}


# ── Diagnostic context ───────────────────────────────────────────────────
@dataclass
class Span:
    observation_id: str | None
    path: str
    view_range: list[int] | None
    text: str


def verified_spans(provenance: list[Any], snapshot: Workspace, roles: tuple[str, ...]) -> tuple[list[Span], list[dict]]:
    """Code spans whose read time digest still matches the prevalidation
    snapshot, latest observation per span, newest first. Others are omitted
    and recorded, never shown as verified code."""
    latest: dict[tuple, Any] = {}
    omitted: list[dict] = []
    for rec in provenance:
        if rec.role not in roles:
            continue
        key = (rec.path, tuple(rec.view_range) if rec.view_range else None)
        latest[key] = rec
    spans: list[Span] = []
    for (path, rng), rec in sorted(latest.items(), key=lambda kv: -kv[1].recorded_at):
        if snapshot.file_digest(path) != rec.file_digest or path not in snapshot.contents:
            omitted.append({"path": path, "view_range": rec.view_range, "reason": "stale_or_unverified"})
            continue
        try:
            lines = snapshot.contents[path].decode("utf-8").splitlines()
        except UnicodeDecodeError:
            omitted.append({"path": path, "view_range": rec.view_range, "reason": "not_text"})
            continue
        lo, hi = 1, len(lines)
        if rng:
            lo = max(1, int(rng[0]))
            hi = len(lines) if len(rng) < 2 or int(rng[1]) == -1 else min(len(lines), int(rng[1]))
        text = "\n".join(f"{n:6}\t{lines[n - 1]}" for n in range(lo, hi + 1))
        spans.append(Span(rec.observation_id, path, list(rng) if rng else None, text))
    return spans, omitted


@dataclass
class DiagnosticContext:
    text: str
    digest: str
    omissions: list[dict]


def build_context(*, issue: str, validation: dict[str, Any], failure_output: str, diff_text: str,
                  diff_digest: str, repair_fingerprint: str, spans: list[Span],
                  span_omissions: list[dict], cap_bytes: int, tag: str = "failed_validation",
                  note: str = "") -> DiagnosticContext:
    """Issue and failure facts first, then the diff, then newest verified
    spans, within ``cap_bytes``. Every omission is recorded. ``tag`` names
    the failure section, which ends with ``note`` when there is one."""
    omissions = list(span_omissions)
    parts: list[str] = []
    used = 0

    def add(text: str, what: dict) -> bool:
        nonlocal used
        size = len(text.encode())
        if used + size > cap_bytes:
            omissions.append({**what, "reason": "context_cap"})
            return False
        parts.append(text)
        used += size
        return True

    facts = (
        f"<issue>\n{_clip(issue, cap_bytes // 3)}\n</issue>\n"
        f"<{tag}>\nvalidation_id: {validation['validation_id']}\n"
        f"kind: {validation['kind']}\nsetup_command: {validation['setup_command'] or '(none)'}\n"
        f"command: {validation['command']}\n"
        f"failure_marker: {validation.get('failure_marker') or '(none)'}\n"
        f"exit_status: {validation.get('exit_status')}\n"
        f"classification: {validation.get('classification')}\n"
        f"repair_fingerprint: {repair_fingerprint}\n"
        f"output (excerpt):\n{_clip(failure_output, cap_bytes // 4)}\n{note}</{tag}>\n"
    )
    add(facts, {"part": "facts"})
    add(f"<candidate_diff digest=\"{diff_digest}\">\n{diff_text or '(no change)'}</candidate_diff>\n",
        {"part": "diff"})
    for s in spans:
        rng = f" lines {s.view_range[0]}-{s.view_range[1] if len(s.view_range) > 1 else ''}" if s.view_range else ""
        add(f"<code path=\"{s.path}\"{rng} observation=\"{s.observation_id}\">\n{s.text}\n</code>\n",
            {"part": "span", "path": s.path, "view_range": s.view_range})
    text = "".join(parts)
    return DiagnosticContext(text, _sha256(text.encode()), omissions)


def _clip(text: str, limit: int) -> str:
    data = text.encode()
    if len(data) <= limit:
        return text
    head = limit // 3
    return (data[:head].decode(errors="ignore") + "\n[... clipped ...]\n"
            + data[-(limit - head):].decode(errors="ignore"))


# ── Evidence card ────────────────────────────────────────────────────────
CARD_TRUNCATED = "[evidence truncated; full records in the artifact]"


def _card_head(round_id: str, validation_id: str, terminal_state: str, terminal_reason: str,
               dropped: list[str] | None, repair_fingerprint: str, snapshot_digest: str | None) -> list[str]:
    return [
        f"<falcon_evidence round=\"{round_id}\" validation=\"{validation_id}\">",
        f"outcome: {terminal_state} ({terminal_reason})",
        *([f"dropped probes (no FALCON_OBSERVATION line): {', '.join(dropped)}"] if dropped else []),
        f"repair_fingerprint: {repair_fingerprint}",
        f"snapshot: {snapshot_digest}",
    ]


def _fit_card(head: list[str], body: list[str], tail: list[str], cap_bytes: int) -> tuple[str, bool]:
    """Join the card; over the cap, cut ``body`` from its end (never the head
    or the tail) and add the notice. A cut never splits a UTF-8 character."""
    text = "\n".join(head + body + tail)
    if len(text.encode()) <= cap_bytes:
        return text, False
    room = cap_bytes - len("\n".join(head + [CARD_TRUNCATED] + tail).encode()) - 2
    clipped = "\n".join(body).encode()[:max(room, 0)].decode(errors="ignore")
    return "\n".join(head + [clipped, CARD_TRUNCATED] + tail), True


def evidence_card(*, round_id: str, validation_id: str, terminal_state: str, terminal_reason: str,
                  graph: Graph | None, traversal: Traversal | None, results: list[dict[str, Any]],
                  repair_fingerprint: str, snapshot_digest: str | None, cap_bytes: int,
                  artifact: str, dropped: list[str] | None = None) -> str:
    """The bounded text returned to the calling role. Observed results and
    remaining explanations come first; never a success instruction."""
    head = _card_head(round_id, validation_id, terminal_state, terminal_reason, dropped,
                      repair_fingerprint, snapshot_digest)
    body: list[str] = []
    if graph is not None and traversal is not None:
        label = "favored explanation (consistent with the observations, not proven)" \
            if traversal.terminal == "favored" else "remaining explanations"
        body.append(f"{label}:")
        for hid in traversal.surviving:
            body.append(f"- {hid}: {graph.hypothesis(hid).explanation}")
        ruled = [h.id for h in graph.hypotheses if h.id not in traversal.surviving]
        for hid in ruled:
            body.append(f"- ruled out by observation: {hid}: {graph.hypothesis(hid).explanation}")
    if results:
        body.append("observations:")
    for r in results:
        body.append(
            f"- probe {r['probe_id']} [{r['execution_id']}] status={r['status']} "
            f"value={r.get('observation') or 'unknown'} exit={r.get('exit_status')}"
            + (f" reason={r['error_reason']}" if r.get("error_reason") else "")
        )
        if r.get("evidence"):
            body.append(f"  evidence: {r['evidence']}")
        if r.get("excerpt"):
            body.append("  output excerpt:\n" + "\n".join("    " + ln for ln in r["excerpt"].splitlines()))
    tail = [
        "note: observations come from disposable copies; they do not show that any patch is correct.",
        f"artifact: {artifact}",
        "</falcon_evidence>",
    ]
    return _fit_card(head, body, tail, cap_bytes)[0]


def _indent(text: str, prefix: str) -> list[str]:
    return [prefix + ln for ln in text.splitlines()] or [prefix]


def prose_card(*, round_id: str, validation_id: str, terminal_state: str, terminal_reason: str,
               graph: Graph, repair_fingerprint: str, snapshot_digest: str | None, cap_bytes: int,
               artifact: str, dropped: list[str] | None = None) -> tuple[str, bool]:
    """The prose arm's card (spec 0009, AC-58): the accepted graph as text,
    never run. Four parts in order: the evidence card header, every
    hypothesis, one line per probe with every expected label, then script
    text. Over the cap, script text is cut first, then the probe lines.
    Returns the card and whether it was truncated."""
    head = _card_head(round_id, validation_id, terminal_state, terminal_reason, dropped,
                      repair_fingerprint, snapshot_digest)
    hyps = [f"- {h.id}: {h.explanation}" for h in graph.hypotheses]
    probes: list[str] = []
    for p in graph.probes:
        probes.append(f"- probe {p.id} [{p.cost_family}] labels={'|'.join(p.labels)} command: {p.command}")
        probes.append("  expects: " + ", ".join(f"{h.id}={h.predicts(p.id)}" for h in graph.hypotheses))
    scripts: list[str] = []
    for p in graph.probes:
        for ins in p.instrumentation:
            scripts.append(f"  {ins.op} {ins.path}:")
            if ins.op == "create_file":
                scripts.extend(_indent(ins.content or "", "    "))
            else:
                scripts.append("    old:")
                scripts.extend(_indent(ins.old or "", "      "))
                scripts.append("    new:")
                scripts.extend(_indent(ins.new or "", "      "))
    tail = [
        "note: the host ran none of these probes; they do not show that any patch is correct.",
        f"artifact: {artifact}",
        "</falcon_evidence>",
    ]
    # Cutting the joined body from its end removes script text first, then
    # probe lines, so the order of the parts is the cut order.
    return _fit_card(head, hyps + probes + scripts, tail, cap_bytes)
