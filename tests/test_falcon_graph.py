"""FALCON graph contract, traversal, context, and evidence (spec 0004, AC-4, AC-6, AC-7).

Pure logic: no Docker and no model.
"""

from __future__ import annotations

import copy
import json

import pytest

from eval_pipeline.agents.runtime.falcon import FalconLimits, ReadProvenance, parse_workspace_tar
from eval_pipeline.agents.runtime.falcon_graph import (
    GraphRejected,
    Traversal,
    build_context,
    dependency_manifest,
    evidence_card,
    instrumentation_plan,
    parse_observation,
    parse_submission,
    verified_spans,
)

from test_falcon_runtime import make_tar

SNAP = parse_workspace_tar(make_tar({
    "pkg/core.py": b"def f(x):\n    return x + 1\n",
    "pkg/util.py": b"A = 1\nB = 2\n",
    "pkg/link.py": ("symlink", "core.py"),
    "pkg/escape.py": ("symlink", "../../etc/passwd"),
    "linkdir": ("symlink", "pkg"),
}))
LIMITS = FalconLimits()


def probe(pid, labels=("yes", "no"), branches=None, **kw):
    return {"id": pid, "command": f"echo FALCON_OBSERVATION={pid}", "cost_family": "inspection",
            "labels": list(labels), "branches": branches or {l: [] for l in labels}, **kw}


def graph(**over):
    g = {
        "decision": "graph",
        "hypotheses": [
            {"id": "h1", "explanation": "off by one in f", "predictions": {"p1": "yes", "p2": "a"}},
            {"id": "h2", "explanation": "wrong constant", "predictions": {"p1": "no", "p2": "unknown"}},
            {"id": "h3", "explanation": "import order", "predictions": {"p1": "no", "p2": "b"}},
        ],
        "root": ["p1"],
        "probes": [
            probe("p1", branches={"yes": [], "no": ["p2", "p3"]}, dependencies=["pkg/core.py"]),
            probe("p2", labels=("a", "b")),
            probe("p3"),
        ],
    }
    g.update(over)
    return g


def parse(obj):
    return parse_submission(json.dumps(obj), LIMITS, SNAP)


# ── contract ─────────────────────────────────────────────────────────────
def test_valid_graph_and_decline():
    sub = parse(graph())
    assert sub.decision == "graph" and [p.id for p in sub.graph.probes] == ["p1", "p2", "p3"]
    assert sub.graph.hypothesis("h1").predicts("p3") == "unknown"
    assert parse({"decision": "decline", "reason": "no spans"}).reason == "no spans"


def _mut(fn):
    g = graph()
    fn(g)
    return g


@pytest.mark.parametrize("bad,match", [
    (_mut(lambda g: g["probes"][1]["branches"].update(a=["p1"])), "cycle"),
    (_mut(lambda g: g["probes"][2]["branches"].update(yes=["p3"])), "cycle"),
    (_mut(lambda g: g["probes"][0].update(id="1bad")), "invalid id"),
    (_mut(lambda g: g["probes"][1].update(id="p1")), "duplicate"),
    (_mut(lambda g: g.update(root=["zz"])), "unknown probe"),
    (_mut(lambda g: g["probes"][0]["branches"].update(no=["zz"])), "unknown probe"),
    (_mut(lambda g: g["probes"][0].update(labels=["yes", "unknown"])), "invalid label"),
    (_mut(lambda g: g["probes"][0]["branches"].pop("no")), "one entry per label"),
    (_mut(lambda g: g["probes"][0]["branches"].update(unknown=["p2"])), "terminal"),
    (_mut(lambda g: g["hypotheses"][0]["predictions"].update(p1="maybe")), "not a label"),
    (_mut(lambda g: g["hypotheses"][0]["predictions"].update(zz="yes")), "unknown probe"),
    (_mut(lambda g: g.update(hypotheses=g["hypotheses"][:1])), "hypotheses required"),
    (_mut(lambda g: g.update(probes=[probe(f"p{i}") for i in range(7)])), "probes required"),
    (_mut(lambda g: g["probes"][0].update(cost_family="cheap")), "cost_family"),
    (_mut(lambda g: g["probes"][0].update(command="  ")), "empty command"),
    (_mut(lambda g: g["probes"][0].update(dependencies=["../outside.py"])), "normalized"),
    (_mut(lambda g: g["probes"][0].update(dependencies=["/etc/passwd"])), "normalized"),
    (_mut(lambda g: g["probes"][0].update(dependencies=[".git/config"])), "reserved"),
    (_mut(lambda g: g["probes"][0].update(dependencies=["pkg/missing.py"])), "not in the repository"),
    (_mut(lambda g: g["probes"][0].update(dependencies=["pkg/escape.py"])), "escaping"),
    (_mut(lambda g: g["probes"][0].update(dependencies=["linkdir/core.py"])), "non directory"),
    (_mut(lambda g: g["probes"][0].update(instrumentation=[
        {"op": "replace_text", "path": "pkg/util.py", "old": "= ", "new": "="}])), "exactly once"),
    (_mut(lambda g: g["probes"][0].update(instrumentation=[
        {"op": "replace_text", "path": "pkg/nope.py", "old": "x", "new": "y"}])), "not in the repository"),
    (_mut(lambda g: g["probes"][0].update(instrumentation=[
        {"op": "create_file", "path": "pkg/core.py", "content": ""}])), "exists"),
    (_mut(lambda g: g["probes"][0].update(instrumentation=[
        {"op": "delete", "path": "pkg/core.py"}])), "op must be"),
    (_mut(lambda g: g["probes"][0].update(instrumentation=[
        {"op": "create_file", "path": "pkg/big.py", "content": "x" * (33 * 1024)}])), "bytes"),
])
def test_rejections(bad, match):
    with pytest.raises(GraphRejected, match=match):
        parse(bad)


def test_rejects_oversized_and_malformed_json():
    with pytest.raises(GraphRejected, match="exceeds"):
        parse_submission("x" * (LIMITS.graph_json_bytes + 1), LIMITS, SNAP)
    with pytest.raises(GraphRejected, match="not valid JSON"):
        parse_submission("{oops", LIMITS, SNAP)
    with pytest.raises(GraphRejected, match="decision"):
        parse({"decision": "maybe"})


def test_dependency_manifest_comes_from_snapshot_only():
    g = graph()
    g["probes"][0]["dependencies"] = ["pkg/core.py", "pkg/link.py"]
    g["probes"][0]["instrumentation"] = [
        {"op": "replace_text", "path": "pkg/util.py", "old": "B = 2", "new": "B = 3"},
        {"op": "create_file", "path": "pkg/new_probe.py", "content": "print(1)\n"},
    ]
    p = parse(g).graph.probe("p1")
    deps = {d.path: d for d in dependency_manifest(p, SNAP)}
    assert deps["pkg/core.py"].digest == SNAP.file_digest("pkg/core.py") and deps["pkg/core.py"].mode == 0o644
    assert deps["pkg/link.py"].kind == "symlink" and deps["pkg/link.py"].target == "core.py"
    assert deps["pkg/util.py"].kind == "file"  # implicit: instrumentation target
    assert deps["pkg/new_probe.py"].kind == "absent"
    plan = {f.path: f for f in instrumentation_plan(p, SNAP)}
    assert plan["pkg/util.py"].after == b"A = 1\nB = 3\n"
    assert plan["pkg/util.py"].before_digest == SNAP.file_digest("pkg/util.py")
    assert plan["pkg/new_probe.py"].before_digest is None and plan["pkg/new_probe.py"].after == b"print(1)\n"


# ── traversal ────────────────────────────────────────────────────────────
def test_fixed_order_branch_replaces_frontier_and_keeps_unknown_predictions():
    g = parse(graph()).graph
    t = Traversal.start(g)
    assert t.select_fixed() == "p1"
    assert t.observe("p1", "no", budget_left=2) is None
    assert t.frontier == ["p2", "p3"] and t.surviving == ["h2", "h3"]
    assert t.select_fixed() == "p2"
    # h2 predicted unknown for p2, so it survives either label.
    assert t.observe("p2", "a", budget_left=1) == "favored"
    assert t.surviving == ["h2"] and t.outcome == "completed"
    assert [s.selected for s in t.steps] == ["p1", "p2"]
    assert t.steps[0].incoming_frontier == ["p1"] and t.steps[0].outgoing_frontier == ["p2", "p3"]


def test_unknown_observation_ends_inconclusive_without_removing_hypotheses():
    t = Traversal.start(parse(graph()).graph)
    assert t.observe("p1", None, budget_left=2) == "unknown_observation"
    assert t.surviving == ["h1", "h2", "h3"] and t.outcome == "inconclusive"


def test_no_survivor_and_frontier_exhausted_and_probe_limit():
    g = graph()
    g["hypotheses"][0]["predictions"]["p1"] = "no"
    g["hypotheses"][1]["predictions"]["p1"] = "no"
    g["hypotheses"][2]["predictions"]["p1"] = "no"
    t = Traversal.start(parse(g).graph)
    assert t.observe("p1", "yes", budget_left=2) == "no_hypothesis_survived"

    g = graph()
    g["hypotheses"][0]["predictions"]["p1"] = "no"
    t = Traversal.start(parse(g).graph)
    assert t.observe("p1", "no", budget_left=0) == "probe_limit"

    g = graph()
    g["probes"][0]["branches"] = {"yes": [], "no": []}
    g["hypotheses"][0]["predictions"]["p1"] = "no"
    t = Traversal.start(parse(g).graph)
    assert t.observe("p1", "no", budget_left=2) == "frontier_exhausted"


def test_traversal_is_deterministic_for_replay():
    g = parse(graph()).graph
    runs = []
    for _ in range(2):
        t = Traversal.start(g)
        t.observe("p1", "no", budget_left=2)
        t.observe(t.select_fixed(), "b", budget_left=1)
        runs.append([vars(s) for s in t.steps])
    assert runs[0] == runs[1]


def test_cannot_execute_a_probe_twice():
    t = Traversal.start(parse(graph()).graph)
    t.observe("p1", "no", budget_left=2)
    with pytest.raises(ValueError):
        t.observe("p1", "no", budget_left=1)


# ── observations ─────────────────────────────────────────────────────────
@pytest.mark.parametrize("out,value,reason", [
    ('noise\nFALCON_OBSERVATION={"value": "yes", "evidence": "x=1"}\n', "yes", "ok"),
    ("no marker\n", None, "missing_marker"),
    ('FALCON_OBSERVATION={"value": "yes", "evidence": ""}\nFALCON_OBSERVATION={"value": "no", "evidence": ""}', None, "multiple_markers"),
    ("FALCON_OBSERVATION={bad", None, "malformed_marker"),
    ('FALCON_OBSERVATION={"value": "yes"}', None, "malformed_marker"),
    ('FALCON_OBSERVATION={"value": "maybe", "evidence": ""}', None, "unexpected_label"),
])
def test_parse_observation(out, value, reason):
    obs = parse_observation(out, ("yes", "no"))
    assert (obs.value, obs.reason) == (value, reason)


# ── context and evidence ─────────────────────────────────────────────────
def test_verified_spans_omit_stale_reads_and_keep_latest():
    core = SNAP.file_digest("pkg/core.py")
    prov = [
        ReadProvenance("o1", "orchestrator", "pkg/core.py", [1, 2], "sha256:old", recorded_at=1),
        ReadProvenance("o2", "orchestrator", "pkg/core.py", [1, 2], core, recorded_at=2),
        ReadProvenance("o3", "orchestrator", "pkg/util.py", None, "sha256:stale", recorded_at=3),
        ReadProvenance("o4", "issue_analyzer", "pkg/core.py", None, core, recorded_at=4),
    ]
    spans, omitted = verified_spans(prov, SNAP, ("orchestrator",))
    assert [(s.observation_id, s.path) for s in spans] == [("o2", "pkg/core.py")]
    assert "return x + 1" in spans[0].text
    assert omitted == [{"path": "pkg/util.py", "view_range": None, "reason": "stale_or_unverified"}]


def test_context_keeps_facts_first_and_records_omissions():
    spans, _ = verified_spans(
        [ReadProvenance("o1", "orchestrator", "pkg/core.py", None, SNAP.file_digest("pkg/core.py"))],
        SNAP, ("orchestrator",))
    val = {"validation_id": "v1", "kind": "reproduction", "setup_command": "", "command": "python r.py",
           "failure_marker": "BUG", "exit_status": 1, "classification": {"status": "failed"}}
    ctx = build_context(issue="Issue text", validation=val, failure_output="BUG\n", diff_text="d" * 5000,
                        diff_digest="sha256:d", repair_fingerprint="sha256:r", spans=spans,
                        span_omissions=[], cap_bytes=3000)
    assert ctx.text.startswith("<issue>\nIssue text") and "python r.py" in ctx.text
    assert len(ctx.text.encode()) <= 3000
    # The oversized diff is omitted and recorded; the smaller span still fits.
    assert [o["part"] for o in ctx.omissions] == ["diff"]
    assert '<code path="pkg/core.py"' in ctx.text
    assert ctx.digest.startswith("sha256:")


def test_evidence_card_has_explanations_observations_and_no_success_instruction():
    g = parse(graph()).graph
    t = Traversal.start(g)
    t.observe("p1", "no", budget_left=2)
    t.observe("p2", "a", budget_left=1)
    results = [{"probe_id": "p1", "execution_id": "r1-x1", "status": "observed", "observation": "no",
                "exit_status": 0, "evidence": "x=2", "excerpt": "FALCON_OBSERVATION=..."}]
    card = evidence_card(round_id="r1", validation_id="v1", terminal_state="completed",
                         terminal_reason="favored", graph=g, traversal=t, results=results,
                         repair_fingerprint="sha256:r", snapshot_digest="sha256:s", cap_bytes=8192,
                         artifact="falcon.json")
    assert "h2: wrong constant" in card and "not proven" in card
    assert "ruled out by observation: h1: off by one in f" in card
    assert "value=no" in card and "evidence: x=2" in card
    lowered = card.lower()
    assert "skip" not in lowered and "submit" not in lowered and "no need" not in lowered
    small = evidence_card(round_id="r1", validation_id="v1", terminal_state="completed",
                          terminal_reason="favored", graph=g, traversal=t, results=results * 200,
                          repair_fingerprint="sha256:r", snapshot_digest="sha256:s", cap_bytes=2048,
                          artifact="falcon.json")
    assert len(small.encode()) <= 2048 and "truncated" in small and small.endswith("</falcon_evidence>")


def test_graph_round_trips_to_dict():
    g = parse(graph()).graph
    again = parse_submission(json.dumps({"decision": "graph", **copy.deepcopy(g.to_dict())}), LIMITS, SNAP)
    assert again.graph == g


# ── observation marker check (spec 0006, AC-20 to AC-23, AC-25, AC-27) ──
MARK = "FALCON_OBSERVATION="


def _marked(pid, **kw):
    return probe(pid, **kw)  # the helper's command already prints the marker


def _bare(pid, **kw):
    return {**probe(pid, **kw), "command": f"grep foo pkg/core.py  # {pid}"}


def test_probe_without_marker_is_dropped_and_rest_goes_on():
    g = graph(probes=[_marked("p1", branches={"yes": [], "no": ["p2", "p3"]}), _bare("p2", labels=("a", "b")),
                      _marked("p3")])
    sub = parse(g)
    assert sub.decision == "graph"
    assert sub.dropped == ({"probe_id": "p2", "reason": "no_observation_marker"},)
    assert [p.id for p in sub.graph.probes] == ["p1", "p2", "p3"]  # submitted graph kept whole
    pruned = sub.pruned
    assert [p.id for p in pruned.probes] == ["p1", "p3"] and sub.effective is pruned
    assert pruned.probe("p1").branches == {"yes": (), "no": ("p3",)}
    assert all("p2" not in h.predictions for h in pruned.hypotheses)
    assert [h.id for h in pruned.hypotheses] == ["h1", "h2", "h3"]


def test_nothing_dropped_keeps_submitted_graph():
    sub = parse(graph())
    assert sub.dropped == () and sub.pruned is None and sub.effective is sub.graph


@pytest.mark.parametrize("p,kept", [
    ({**_bare("p1"), "command": "python falcon_probe_p1.py", "instrumentation": [
        {"op": "create_file", "path": "falcon_probe_p1.py", "content": f"print('{MARK}' + '{{}}')"}]}, True),
    ({**_bare("p1"), "instrumentation": [
        {"op": "replace_text", "path": "pkg/util.py", "old": "B = 2", "new": f"print('{MARK}')"}]}, True),
    # A marker script the command never names: the exact miss this check exists for.
    ({**_bare("p1"), "instrumentation": [
        {"op": "create_file", "path": "falcon_probe_p1.py", "content": f"print('{MARK}')"}]}, False),
    # A marker built at run time is an accepted false drop.
    ({**_bare("p1"), "command": "python -c \"print('FALCON_' + 'OBSERVATION=x')\""}, False),
    # Case sensitive.
    ({**_bare("p1"), "command": "echo falcon_observation="}, False),
])
def test_observable_sources(p, kept):
    g = graph(root=["p1", "p9"], probes=[p, _marked("p9")],
              hypotheses=[{"id": "h1", "explanation": "a", "predictions": {"p1": "yes"}},
                          {"id": "h2", "explanation": "b", "predictions": {"p1": "no"}}])
    sub = parse(g)
    assert ([d["probe_id"] for d in sub.dropped] == []) is kept


def test_only_root_probe_dropped_ends_with_no_observable_probes():
    # p2 is kept but reachable only through dropped p1: no root promotion.
    g = graph(probes=[_bare("p1", branches={"yes": [], "no": ["p2"]}), _marked("p2", labels=("a", "b"))])
    g["hypotheses"] = g["hypotheses"][:2]
    g["hypotheses"][1]["predictions"] = {"p1": "no"}
    sub = parse(g)
    assert sub.decision == "no_observable_probes" and sub.pruned is None
    assert [d["probe_id"] for d in sub.dropped] == ["p1"] and sub.graph is not None


def test_second_root_runs_and_orphaned_kept_probe_stays_unreachable():
    g = graph(root=["p1", "p3"],
              probes=[_bare("p1", branches={"yes": [], "no": ["p2"]}), _marked("p2", labels=("a", "b")),
                      _marked("p3")])
    sub = parse(g)
    assert sub.pruned.root == ("p3",) and [p.id for p in sub.pruned.probes] == ["p2", "p3"]
    t = Traversal.start(sub.pruned)
    assert t.select_fixed() == "p3"
    t.observe("p3", "yes", budget_left=2)
    assert "p2" not in t.executed and t.select_fixed() is None


def test_emptied_branch_keeps_label_key_and_ends_traversal():
    g = graph(probes=[_marked("p1", branches={"yes": [], "no": ["p2"]}), _bare("p2", labels=("a", "b"))])
    g["hypotheses"][0]["predictions"] = {"p2": "a"}  # h1's only known prediction was for p2
    g["hypotheses"][1]["predictions"] = {"p1": "no"}
    g["hypotheses"][2]["predictions"] = {"p1": "no"}
    sub = parse(g)
    p1 = sub.pruned.probe("p1")
    assert set(p1.branches) == {"yes", "no"} and p1.branches["no"] == ()
    assert sub.pruned.hypothesis("h1").predictions == {"p1": "unknown"}
    t = Traversal.start(sub.pruned)
    assert t.observe("p1", "no", budget_left=2) == "frontier_exhausted"  # no KeyError


@pytest.mark.parametrize("bad,match", [
    # Cycle through a dropped probe.
    (graph(probes=[_marked("p1", branches={"yes": [], "no": ["p2"]}),
                   _bare("p2", labels=("a", "b"), branches={"a": ["p1"], "b": []})]), "cycle"),
    # Seven probes, one of which would be dropped: limits count the submitted graph.
    (graph(probes=[_marked(f"p{i}") for i in range(1, 7)] + [_bare("p7")]), "probes required"),
])
def test_structural_rules_apply_to_submitted_graph(bad, match):
    with pytest.raises(GraphRejected, match=match):
        parse(bad)


def test_path_checks_apply_only_to_kept_probes():
    g = graph(probes=[_marked("p1", branches={"yes": [], "no": ["p2", "p3"]}),
                      _bare("p2", labels=("a", "b"), dependencies=["../outside.py"]),
                      _bare("p3", instrumentation=[
                          {"op": "replace_text", "path": "pkg/util.py", "old": "= ", "new": "="}])])
    sub = parse(g)
    assert sub.decision == "graph" and [d["probe_id"] for d in sub.dropped] == ["p2", "p3"]


def test_drop_and_prune_replay_deterministically():
    g = graph(probes=[_marked("p1", branches={"yes": [], "no": ["p2", "p3"]}), _bare("p2", labels=("a", "b")),
                      _marked("p3")])
    raw = json.dumps(g)
    a, b = parse_submission(raw, LIMITS, SNAP), parse_submission(raw, LIMITS, SNAP)
    assert a.dropped == b.dropped and a.pruned.to_dict() == b.pruned.to_dict()


def test_card_dropped_line_follows_outcome():
    kw = dict(round_id="r1", validation_id="v1", traversal=None, results=[], graph=None,
              repair_fingerprint="sha256:r", snapshot_digest="sha256:s", cap_bytes=8192, artifact="f")
    card = evidence_card(terminal_state="blocked", terminal_reason="no_observable_probes",
                         dropped=["p2", "p4"], **kw).splitlines()
    assert card[1] == "outcome: blocked (no_observable_probes)"
    assert card[2] == "dropped probes (no FALCON_OBSERVATION line): p2, p4"
    assert not any("explanation" in ln for ln in card)
    plain = evidence_card(terminal_state="declined", terminal_reason="nonreproducible", **kw)
    assert "dropped probes" not in plain
