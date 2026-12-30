"""FALCON diagnostic round through the runner (spec 0004, AC-2, AC-3, AC-4, AC-6, AC-7).

The sandbox and the diagnostic model are scripted, so the whole round
lifecycle runs without Docker or a model: generation, graph validation,
reproduction, probes, freshness, evidence, and image release. The real
Docker path is in ``test_falcon_sandbox.py``.
"""

from __future__ import annotations

import json
import time

from eval_pipeline.agents import create_agent
from eval_pipeline.agents.execution.falcon_sandbox import (
    FalconSandbox,
    IsolatedResult,
    Snapshot,
    StreamCapture,
)
from eval_pipeline.agents.mas.falcon import _EpisodeState
from eval_pipeline.agents.runtime.falcon import FalconLimits, RoundAllowance, parse_workspace_tar

from test_falcon_gate import tar_of

INITIAL = tar_of({"pkg/a.py": b"x = 1\n"})
CHANGED = tar_of({"pkg/a.py": b"x = 2\n"})
CHANGED2 = tar_of({"pkg/a.py": b"x = 3\n"})


def stream(text: str) -> StreamCapture:
    s = StreamCapture(1 << 20)
    s.feed(text.encode())
    return s


def done(op_id, stdout, exit_status, status="completed"):
    return IsolatedResult(status, exit_status, 0, stream(stdout), stream(""), 0.5, op_id,
                          environment={"python_path": "/py", "preamble_status": "ok"})


def obs(value):
    return f'FALCON_OBSERVATION={json.dumps({"value": value, "evidence": "seen " + value})}\n'


GRAPH = {
    "decision": "graph",
    "hypotheses": [
        {"id": "h1", "explanation": "x is read before assignment", "predictions": {"p1": "yes"}},
        {"id": "h2", "explanation": "the constant is wrong", "predictions": {"p1": "no", "p2": "b"}},
        {"id": "h3", "explanation": "import order", "predictions": {"p1": "no", "p2": "a"}},
    ],
    "root": ["p1"],
    "probes": [
        {"id": "p1", "command": "probe-one FALCON_OBSERVATION=", "cost_family": "inspection", "labels": ["yes", "no"],
         "branches": {"yes": [], "no": ["p2"]}, "dependencies": ["pkg/a.py"]},
        {"id": "p2", "command": "probe-two FALCON_OBSERVATION=", "cost_family": "python_reproduction", "labels": ["a", "b"],
         "branches": {"a": [], "b": []},
         "instrumentation": [{"op": "replace_text", "path": "pkg/a.py", "old": "x = 2", "new": "x = 2  # probe"}]},
    ],
}


class Script:
    """The scripted sandbox and model for one episode."""

    def __init__(self, tmp_path, *, mode="falcon_graph", limits=None, graph=GRAPH,
                 probe_out=None, repro=("BUG\n", 1), workspaces=None):
        self.runner = create_agent(mode)
        sb = FalconSandbox("unused", "/testbed", episode_id="ep")
        self.calls: list[tuple[str, dict]] = []
        self.generations = 0
        self.graph = graph
        self.probe_out = probe_out or {"probe-one FALCON_OBSERVATION=": (obs("no"), 0), "probe-two FALCON_OBSERVATION=": (obs("b"), 0)}
        self.repro = repro
        self.workspaces = list(workspaces or [])
        self.current = CHANGED

        async def read_workspace(*_a, **_k):
            return self.workspaces.pop(0) if self.workspaces else self.current

        async def check(*_a, **_k):
            return None

        async def capture(*, timeout):
            entry = sb.ledger.reserve("image", "prevalidation")
            return Snapshot(entry.name, "sha256:img", "sha256:snap", entry.op_id, 0.1)

        async def run_isolated(snapshot, **kw):
            entry = sb.ledger.reserve("container", kw["purpose"])
            entry.state = "removed"
            self.calls.append((kw["purpose"], kw))
            if kw["purpose"] in ("validation", "reproduction"):
                out, code = ("BUG\n", 1) if kw["purpose"] == "validation" else self.repro
                res = done(entry.op_id, out, code)
                if kw["purpose"] == "validation":
                    res.workspace_tar = self.current
                return res
            out, code = self.probe_out[kw["command"]]
            return done(entry.op_id, out, code)

        async def release(entry):
            entry.state = "removed"

        sb.read_workspace, sb.check_capturable, sb.capture = read_workspace, check, capture
        sb.run_isolated, sb.release = run_isolated, release
        st = _EpisodeState(mode=self.runner.falcon_mode, limits=limits or FalconLimits(), sandbox=sb,
                           artifact_dir=tmp_path, deadline=time.monotonic() + 900,
                           bash_timeout=300, max_observation_length=30000)
        st.initial = parse_workspace_tar(INITIAL)
        st.allowance = RoundAllowance(st.initial.repair_fingerprint)
        self.runner._falcon, self.st = st, st
        self.runner._instruction = "x should be 2"

        async def generate(rnd, context, timeout):
            self.generations += 1
            self.context = context
            rnd.generation = {"agent_id": f"issue_analyzer_diag_{rnd.round_id}", "seconds": 0.1, "error": None}
            if self.graph is None:
                rnd.generation["error"] = "no_submission"
                return None, "no_submission"
            return json.dumps(self.graph), None

        self.runner._generate = generate

    async def validate(self, role="orchestrator"):
        return await self.runner._validate_patch("c1", "python r.py", "reproduction", "", "BUG",
                                                 caller_role=role)

    def probes(self):
        return [kw for purpose, kw in self.calls if purpose == "probe"]


async def test_full_round_follows_branches_with_one_model_request(tmp_path):
    s = Script(tmp_path)
    text = await s.validate()
    st = s.st
    [rnd] = st.rounds
    assert s.generations == 1  # no model call between probes
    assert rnd.state == "completed" and rnd.terminal_reason == "favored"
    assert rnd.surviving_hypotheses == ["h2"]
    assert [c[0] for c in s.calls] == ["validation", "reproduction", "probe", "probe"]
    assert rnd.reproduction["same_signature"] is True
    assert [r["probe_id"] for r in rnd.probe_results] == ["p1", "p2"]
    assert [r["observation"] for r in rnd.probe_results] == ["no", "b"]
    assert [step["selected"] for step in rnd.traversal] == ["p1", "p2"]
    assert rnd.cleanup_outcome == "image_removed"
    assert all(e.state == "removed" for e in st.sandbox.ledger.entries)
    # Host computed dependency manifest and instrumented bytes reach the probe.
    p1, p2 = s.probes()
    assert p1["probe_files"].dependencies[0][:2] == ("file", "pkg/a.py")
    assert p2["probe_files"].instrumented[0][0] == "pkg/a.py"
    assert p2["probe_files"].instrumented[0][2] == b"x = 2  # probe\n"
    assert p1["setup"] == "" and p1["purpose"] == "probe"
    # Evidence returns in the validation result, before the environment line.
    assert "<falcon_evidence" in text and "h2: the constant is wrong" in text
    assert "evidence: seen no" in text
    assert text.splitlines()[-1] == "environment: python=/py"
    assert rnd.context_digest and "x should be 2" in s.context and "python r.py" in s.context
    assert (tmp_path / f"{rnd.round_id}_submission.json").exists()
    saved = json.loads((tmp_path / "falcon.json").read_text())
    assert saved["rounds"][0]["evidence_card"] == rnd.evidence_card


async def test_nonreproducible_failure_declines_round(tmp_path):
    s = Script(tmp_path, repro=("fine\n", 0))
    await s.validate()
    [rnd] = s.st.rounds
    assert (rnd.state, rnd.terminal_reason) == ("declined", "nonreproducible")
    assert s.probes() == [] and rnd.cleanup_outcome == "image_removed"


async def test_rejected_graph_and_decline_and_generation_failure_consume_round(tmp_path):
    bad = dict(GRAPH, root=["zz"])
    s = Script(tmp_path, graph=bad)
    text = await s.validate()
    [rnd] = s.st.rounds
    assert (rnd.state, rnd.terminal_reason) == ("blocked", "graph_rejected")
    assert "unknown probe" in rnd.graph_rejection
    assert [c[0] for c in s.calls] == ["validation"]
    assert "outcome: blocked (graph_rejected)" in text
    assert s.st.allowance.reserved == [rnd.source_fingerprint]

    s = Script(tmp_path, graph={"decision": "decline", "reason": "not enough context"})
    await s.validate()
    assert (s.st.rounds[0].state, s.st.rounds[0].terminal_reason) == ("declined", "model_declined")

    s = Script(tmp_path, graph=None)
    await s.validate()
    assert (s.st.rounds[0].state, s.st.rounds[0].terminal_reason) == ("blocked", "no_submission")


async def test_unknown_probe_result_is_inconclusive(tmp_path):
    s = Script(tmp_path, probe_out={"probe-one FALCON_OBSERVATION=": ("no marker here\n", 0), "probe-two FALCON_OBSERVATION=": (obs("a"), 0)})
    text = await s.validate()
    [rnd] = s.st.rounds
    assert (rnd.state, rnd.terminal_reason) == ("inconclusive", "unknown_observation")
    assert rnd.probe_results[0]["status"] == "unknown"
    assert rnd.probe_results[0]["error_reason"] == "missing_marker"
    assert rnd.surviving_hypotheses == ["h1", "h2", "h3"]
    assert "remaining explanations" in text


async def test_nonzero_probe_exit_follows_unknown_branch(tmp_path):
    s = Script(tmp_path, probe_out={"probe-one FALCON_OBSERVATION=": (obs("no"), 3), "probe-two FALCON_OBSERVATION=": (obs("a"), 0)})
    await s.validate()
    rnd = s.st.rounds[0]
    assert rnd.terminal_reason == "unknown_observation" and rnd.probe_results[0]["error_reason"] == "exit 3"


async def test_candidate_change_during_round_invalidates_evidence(tmp_path):
    # Reads: before capture, mid capture, after validation, then after the round.
    s = Script(tmp_path, workspaces=[CHANGED, CHANGED, CHANGED, CHANGED2])
    text = await s.validate()
    [rnd] = s.st.rounds
    assert (rnd.state, rnd.terminal_reason) == ("invalidated", "candidate_changed")
    assert rnd.freshness["fresh"] is False
    assert "favored explanation" not in text and "outcome: invalidated" in text


async def test_round_budget_exhaustion_starts_no_probe(tmp_path):
    # 70 - 15 reserve = 55 seconds: enough for a 50 second reproduction, not a 60 second probe.
    lim = FalconLimits(round_seconds=70.0, reproduction_seconds=50.0)
    s = Script(tmp_path, limits=lim)
    await s.validate()
    [rnd] = s.st.rounds
    assert (rnd.state, rnd.terminal_reason) == ("budget_exhausted", "no_time_for_probe")
    assert s.probes() == [] and rnd.reproduction["same_signature"] is True


async def test_issue_analyzer_caller_shares_allowance_and_gets_evidence(tmp_path):
    s = Script(tmp_path)
    text = await s.validate(role="issue_analyzer")
    assert s.st.rounds[0].caller_role == "issue_analyzer" and "<falcon_evidence" in text
    # Same source again: no second round, by either role.
    await s.validate(role="orchestrator")
    assert len(s.st.rounds) == 1
    assert s.st.validations[-1].trigger["reason"] == "repeat_source_fingerprint"
    s.current = CHANGED2
    await s.validate(role="orchestrator")
    assert [r.round_number for r in s.st.rounds] == [1, 2]
    assert s.generations == 2


async def test_validation_only_arm_never_generates(tmp_path):
    s = Script(tmp_path, mode="falcon_validation")
    text = await s.validate()
    [rnd] = s.st.rounds
    assert (rnd.state, rnd.terminal_reason) == ("declined", "validation_only_arm")
    assert s.generations == 0 and "<falcon_evidence" not in text


# ── observation marker check through the round (spec 0006) ───────────────
import copy  # noqa: E402
import hashlib  # noqa: E402

from eval_pipeline.agents.mas.falcon import DIAGNOSTIC_SYSTEM, validation_block  # noqa: E402
from eval_pipeline.agents.runtime.falcon import SCHEMA_VERSION, DiagnosticRound  # noqa: E402
from eval_pipeline.agents.runtime.falcon_graph import parse_submission  # noqa: E402


def _without_marker(*pids):
    g = copy.deepcopy(GRAPH)
    for p in g["probes"]:
        if p["id"] in pids:
            p["command"] = p["command"].replace(" FALCON_OBSERVATION=", "")
    return g


async def test_dropped_probe_is_pruned_and_never_runs(tmp_path):
    s = Script(tmp_path, graph=_without_marker("p2"))
    text = await s.validate()
    [rnd] = s.st.rounds
    assert rnd.dropped_probes == [{"probe_id": "p2", "reason": "no_observation_marker"}]
    assert [p["id"] for p in rnd.graph["probes"]] == ["p1", "p2"]  # as submitted
    assert [p["id"] for p in rnd.pruned_graph["probes"]] == ["p1"]
    assert rnd.pruned_graph["probes"][0]["branches"] == {"yes": [], "no": []}
    assert list(rnd.dependency_manifests) == ["p1"]
    # p1 observes "no": its only branch target was dropped, so traversal ends.
    assert [c[0] for c in s.calls] == ["validation", "reproduction", "probe"]
    assert (rnd.state, rnd.terminal_reason) == ("inconclusive", "frontier_exhausted")
    assert all(r["probe_id"] != "p2" for r in rnd.probe_results)
    lines = rnd.evidence_card.splitlines()
    assert lines[1].startswith("outcome: inconclusive")
    assert lines[2] == "dropped probes (no FALCON_OBSERVATION line): p2"
    assert lines[2] in text
    saved = json.loads((tmp_path / "falcon.json").read_text())
    assert saved["schema_version"] == SCHEMA_VERSION == 10
    assert saved["rounds"][0]["schema_version"] == 10
    assert saved["coverage"]["probes_dropped"] == 1
    assert saved["coverage"]["rounds_by_terminal_reason"] == {"frontier_exhausted": 1}


async def test_nothing_dropped_stores_null_pruned_graph(tmp_path):
    s = Script(tmp_path)
    text = await s.validate()
    [rnd] = s.st.rounds
    assert rnd.dropped_probes == [] and rnd.pruned_graph is None
    assert list(rnd.dependency_manifests) == ["p1", "p2"]
    assert "dropped probes" not in text


async def test_no_observable_probes_ends_before_reproduction(tmp_path):
    s = Script(tmp_path, graph=_without_marker("p1", "p2"))
    text = await s.validate()
    [rnd] = s.st.rounds
    assert (rnd.state, rnd.terminal_reason) == ("blocked", "no_observable_probes")
    assert [c[0] for c in s.calls] == ["validation"]  # no reproduction, no probe clone
    assert s.generations == 1 and rnd.reproduction is None
    assert [d["probe_id"] for d in rnd.dropped_probes] == ["p1", "p2"]
    assert rnd.graph is not None and rnd.pruned_graph is None and rnd.dependency_manifests is None
    assert rnd.graph_rejection is None
    assert s.st.allowance.reserved == [rnd.source_fingerprint]  # round consumed
    assert "outcome: blocked (no_observable_probes)\ndropped probes (no FALCON_OBSERVATION line): p1, p2" in text
    assert "explanation" not in rnd.evidence_card


async def test_nonreproducible_card_still_names_dropped_probes(tmp_path):
    s = Script(tmp_path, graph=_without_marker("p2"), repro=("fine\n", 0))
    await s.validate()
    [rnd] = s.st.rounds
    assert rnd.terminal_reason == "nonreproducible"
    assert rnd.evidence_card.splitlines()[2] == "dropped probes (no FALCON_OBSERVATION line): p2"


def test_coverage_groups_terminal_and_unknown_reasons(tmp_path):
    s = Script(tmp_path)

    def rnd(n, reason, results=()):
        return DiagnosticRound(f"r{n}", n, "v", "f", None, "blocked", None, None, {},
                               terminal_reason=reason, probe_results=list(results),
                               dropped_probes=[{"probe_id": "p9", "reason": "no_observation_marker"}] * n)
    s.st.rounds = [
        rnd(1, "infrastructure: OSError boom", [
            {"status": "unknown", "error_reason": "exit 3"},
            {"status": "unknown", "error_reason": "exit 1"},
            {"status": "unknown", "error_reason": "missing_marker"},
            {"status": "timeout", "error_reason": "timeout"},
            {"status": "environment_failed", "error_reason": "rc"},
            {"status": "observed", "error_reason": None},
        ]),
        rnd(2, "infrastructure: ValueError other"),
        rnd(3, "validation_only_arm"),
        rnd(0, None),
    ]
    cov = s.st.to_dict()["coverage"]
    assert cov["probes_dropped"] == 6
    assert cov["rounds_by_terminal_reason"] == {"infrastructure": 2, "validation_only_arm": 1}
    assert cov["probe_unknown_reasons"] == {"missing_marker": 1, "nonzero_exit": 2}


# ── prompt (spec 0006 AC-26) ──────────────────────────────────────────────
OLD_DIAGNOSTIC_DIGEST = "sha256:c5dd57f31e09e08cf012c43e136c3de11f1a20f6cc71eec1f38ed82d1b61f09f"
VALIDATION_BLOCK_DIGESTS = {
    "orchestrator": "sha256:82ae9d2c8a839e05a55a77180ba1685176f2b5838ea4dba7a83a38aa3372f6dc",
    "issue_analyzer": "sha256:98eb4e4c447ad1bc3ede62b5fdaa8edb1b309b6f0481caf06cab4455b44c93af",
}


def _sha(text):
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()


def test_rendered_prompt_example_is_a_valid_observable_graph():
    rendered = DIAGNOSTIC_SYSTEM.format(problem_statement="issue")
    example = rendered.split("Graph:\n", 1)[1].split("\nDecline:", 1)[0]
    obj = json.loads(example)
    assert [p["id"] for p in obj["probes"]] == ["p1", "p2"]
    assert "\n" in obj["probes"][0]["instrumentation"][0]["content"]  # \n decodes to a newline
    snap = parse_workspace_tar(tar_of({"pkg/mod.py": b"def parse(s, strict=True):\n    return None\n"}))
    # Fill the example into a complete graph: the contract needs 2 or 3 hypotheses.
    obj["hypotheses"].append({"id": "h2", "explanation": "strict mode is off",
                              "predictions": {"p1": "no", "p2": "absent"}})
    sub = parse_submission(json.dumps(obj), FalconLimits(), snap)
    assert sub.decision == "graph" and sub.dropped == () and sub.pruned is None
    assert "- A probe is dropped before anything runs unless the text FALCON_OBSERVATION= appears" in rendered


def test_prompt_digests():
    assert _sha(DIAGNOSTIC_SYSTEM) != OLD_DIAGNOSTIC_DIGEST
    for role, digest in VALIDATION_BLOCK_DIGESTS.items():
        assert _sha(validation_block("/testbed", role)) == digest
