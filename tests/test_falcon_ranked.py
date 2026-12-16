"""FALCON build plan step 3 (spec 0004, AC-1, AC-4, AC-6, AC-7, AC-8): the
ranked policy and its zero separation stop, the frozen cost table and its
producer, replay from records, and the prose arm.

Rounds run through the scripted sandbox and model from
``test_falcon_round.py``, so no Docker and no model are needed.
"""

from __future__ import annotations

import copy
import json

import pytest

from eval_pipeline.agents import create_agent
from eval_pipeline.agents.mas import falcon as falcon_mod
from eval_pipeline.agents.runtime.falcon_calibration import (
    COLD_START_SECONDS,
    CalibrationError,
    CostEstimates,
    build_table,
    table_digest,
)
from eval_pipeline.agents.runtime.falcon_graph import (
    POLICY_FIXED,
    POLICY_RANKED,
    ZERO_SEPARATION,
    Graph,
    Traversal,
    evidence_card,
    replay_round,
)

from test_falcon_round import GRAPH, Script, obs

from analysis import falcon_calibration as producer
from analysis import falcon_replay


def _probe(pid, family, labels, cmd=None):
    return {"id": pid, "command": cmd or f"run-{pid} FALCON_OBSERVATION=", "cost_family": family,
            "labels": labels, "branches": {lb: [] for lb in labels}, "dependencies": ["pkg/a.py"]}


# p1 splits h3 from the rest (2 of 3 pairs); p2 splits all three (3 of 3).
RANKED_GRAPH = {
    "decision": "graph",
    "hypotheses": [
        {"id": "h1", "explanation": "first", "predictions": {"p1": "yes", "p2": "a"}},
        {"id": "h2", "explanation": "second", "predictions": {"p1": "yes", "p2": "b"}},
        {"id": "h3", "explanation": "third", "predictions": {"p1": "no", "p2": "c"}},
    ],
    "root": ["p1", "p2"],
    "probes": [_probe("p1", "inspection", ["yes", "no"]),
               _probe("p2", "targeted_test", ["a", "b", "c"])],
}
RANKED_OUT = {"run-p1 FALCON_OBSERVATION=": (obs("yes"), 0), "run-p2 FALCON_OBSERVATION=": (obs("a"), 0)}

# Every hypothesis predicts the same label, or unknown: nothing separates.
FLAT_GRAPH = {
    "decision": "graph",
    "hypotheses": [
        {"id": "h1", "explanation": "first", "predictions": {"p1": "yes"}},
        {"id": "h2", "explanation": "second", "predictions": {"p1": "yes"}},
        {"id": "h3", "explanation": "third", "predictions": {"p1": "unknown"}},
    ],
    "root": ["p1"],
    "probes": [_probe("p1", "inspection", ["yes", "no"])],
}


def _graph(d):
    return Graph.from_dict({**d, "hypotheses": [
        {**h, "predictions": {p["id"]: h["predictions"].get(p["id"], "unknown") for p in d["probes"]}}
        for h in d["hypotheses"]]})


def cold(_family):
    return COLD_START_SECONDS, "cold_start"


def _table(tmp_path, **medians):
    """A table whose named families each have five samples at that value."""
    execs = [{"cost_family": fam, "duration_seconds": sec, "status": "observed"}
             for fam, sec in medians.items() for _ in range(5)]
    table = build_table(execs, task_ids=["dev__a-1"], episodes=[], excluded=[])
    path = tmp_path / "cal.json"
    path.write_text(json.dumps(table))
    return path, table


# ── separation and selection ─────────────────────────────────────────────
def test_separation_counts_pairs_with_different_known_labels():
    trav = Traversal.start(_graph(RANKED_GRAPH))
    assert trav.separation("p1") == pytest.approx(2 / 3)
    assert trav.separation("p2") == 1.0
    flat = Traversal.start(_graph(FLAT_GRAPH))
    assert flat.separation("p1") == 0.0  # same label, and unknown separates nothing


def test_ranked_selects_greatest_score_and_records_sources():
    trav = Traversal.start(_graph(RANKED_GRAPH))
    pid, scores = trav.select_ranked(cold)
    assert pid == "p2"  # fixed order would pick p1
    assert trav.select_fixed() == "p1"
    assert scores["p2"] == {"separation": 1.0, "estimated_seconds": 60.0,
                            "estimate_source": "cold_start", "score": pytest.approx(1 / 60)}


def test_ranked_cost_estimate_can_outweigh_separation():
    est = {"inspection": (2.0, "calibration_median"), "targeted_test": (200.0, "calibration_median")}
    pid, scores = Traversal.start(_graph(RANKED_GRAPH)).select_ranked(lambda f: est[f])
    assert pid == "p1" and scores["p1"]["score"] > scores["p2"]["score"]


def test_ranked_ties_break_by_declared_order():
    g = copy.deepcopy(RANKED_GRAPH)
    g["probes"][1]["cost_family"] = "inspection"
    for h, lb in zip(g["hypotheses"], ["yes", "yes", "no"]):
        h["predictions"]["p2"] = {"yes": "a", "no": "c"}[lb]  # p2 now splits exactly like p1
    pid, scores = Traversal.start(_graph(g)).select_ranked(cold)
    assert scores["p1"]["score"] == scores["p2"]["score"] and pid == "p1"


def test_zero_separation_abstains_without_a_probe():
    trav = Traversal.start(_graph(FLAT_GRAPH))
    pid, scores = trav.select_ranked(cold)
    assert pid is None and scores["p1"]["score"] == 0
    assert trav.terminal == ZERO_SEPARATION and trav.outcome == "inconclusive"
    [step] = trav.steps
    assert step.selected is None and step.reason == ZERO_SEPARATION and step.scores == scores
    assert trav.executed == []


# ── calibration table ────────────────────────────────────────────────────
def test_no_table_is_cold_start_for_every_family():
    est = CostEstimates.load(None)
    assert est.digest is None and est.to_dict()["cold_start"] is True
    assert all(est.estimate(f) == (60.0, "cold_start") for f in est.seconds)


def test_table_uses_median_from_five_executions_and_cold_start_below(tmp_path):
    execs = ([{"cost_family": "inspection", "duration_seconds": s, "status": "observed"} for s in (1, 2, 3, 4, 9)]
             + [{"cost_family": "targeted_test", "duration_seconds": 5, "status": "timeout"}] * 4)
    table = build_table(execs, task_ids=["b", "a", "a"], episodes=[], excluded=["x"])
    assert table["task_ids"] == ["a", "b"] and table["digest"] == table_digest(table)
    est = CostEstimates.from_table(table)
    assert est.estimate("inspection") == (3.0, "calibration_median")
    assert est.estimate("targeted_test") == (60.0, "cold_start")  # only four
    assert est.estimate("python_reproduction") == (60.0, "cold_start")
    assert table["families"]["targeted_test"]["statuses"] == {"timeout": 4}


def test_tampered_or_wrong_table_is_refused(tmp_path):
    path, table = _table(tmp_path, inspection=2.0)
    table["families"]["inspection"]["samples_seconds"] = [0.1] * 5
    with pytest.raises(CalibrationError, match="digest"):
        CostEstimates.from_table(table)
    with pytest.raises(CalibrationError, match="record"):
        CostEstimates.from_table({"record": "other"})
    with pytest.raises(CalibrationError, match="cannot read"):
        CostEstimates.load(str(tmp_path / "missing.json"))


def test_registry_keys_force_modes_and_load_the_table_up_front(tmp_path):
    assert create_agent("falcon_prose").falcon_mode == "prose"
    ranked = create_agent("falcon")
    assert ranked.falcon_mode == "ranked" and ranked.falcon_estimates.digest is None
    path, table = _table(tmp_path, inspection=2.0)
    assert create_agent("falcon", falcon_calibration_path=str(path)).falcon_estimates.digest == table["digest"]
    assert create_agent("falcon_graph").falcon_estimates is None  # only ranked reads estimates
    with pytest.raises(ValueError, match="forces"):
        create_agent("falcon", falcon_mode="fixed")
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({**table, "min_samples": 1}))
    with pytest.raises(CalibrationError):
        create_agent("falcon", falcon_calibration_path=str(bad))


# ── ranked rounds through the runner ─────────────────────────────────────
async def test_ranked_round_picks_by_score_and_records_estimates(tmp_path):
    s = Script(tmp_path, mode="falcon", graph=RANKED_GRAPH, probe_out=RANKED_OUT)
    text = await s.validate()
    [rnd] = s.st.rounds
    assert s.generations == 1
    assert [kw["command"] for kw in s.probes()] == ["run-p2 FALCON_OBSERVATION="]
    assert (rnd.state, rnd.terminal_reason) == ("completed", "favored")
    assert rnd.policy_id == POLICY_RANKED and rnd.calibration_digest is None
    assert rnd.estimates["cold_start"] is True
    [step] = rnd.traversal
    assert step["selected"] == "p2" and set(step["scores"]) == {"p1", "p2"}
    assert "h1: first" in text and "not proven" in text


async def test_ranked_round_uses_the_frozen_table(tmp_path):
    path, table = _table(tmp_path, inspection=2.0, targeted_test=200.0)
    s = Script(tmp_path, mode="falcon", graph=RANKED_GRAPH, probe_out=RANKED_OUT)
    s.runner.falcon_estimates = CostEstimates.load(str(path))
    await s.validate()
    [rnd] = s.st.rounds
    assert rnd.calibration_digest == table["digest"]
    assert s.probes()[0]["command"] == "run-p1 FALCON_OBSERVATION="
    assert rnd.traversal[0]["scores"]["p1"]["estimate_source"] == "calibration_median"


async def test_ranked_round_abstains_on_zero_separation(tmp_path):
    s = Script(tmp_path, mode="falcon", graph=FLAT_GRAPH,
               probe_out={"run-p1 FALCON_OBSERVATION=": (obs("yes"), 0)})
    text = await s.validate()
    [rnd] = s.st.rounds
    assert s.probes() == [] and s.generations == 1
    assert rnd.reproduction is not None  # the mandatory round overhead still ran
    assert (rnd.state, rnd.terminal_reason) == ("inconclusive", ZERO_SEPARATION)
    assert rnd.traversal[0]["reason"] == ZERO_SEPARATION
    assert "inconclusive (zero_separation)" in text


# ── replay ───────────────────────────────────────────────────────────────
async def _saved_round(tmp_path, **kw):
    s = Script(tmp_path, **kw)
    await s.validate()
    saved = json.loads((tmp_path / "falcon.json").read_text())
    return saved["rounds"][0]


@pytest.mark.parametrize("kw", [
    {"mode": "falcon_graph"},
    {"mode": "falcon", "graph": RANKED_GRAPH, "probe_out": RANKED_OUT},
    {"mode": "falcon", "graph": FLAT_GRAPH},
])
async def test_replay_matches_persisted_rounds(tmp_path, kw):
    rnd = await _saved_round(tmp_path, **kw)
    res = falcon_replay.replay(rnd)
    assert res["replayed"] and res["matches"], res["problems"]
    assert res["terminal"] == rnd["terminal_reason"]


async def test_replay_reports_a_record_that_disagrees(tmp_path):
    rnd = await _saved_round(tmp_path, mode="falcon", graph=RANKED_GRAPH, probe_out=RANKED_OUT)
    bad = copy.deepcopy(rnd)
    bad["estimates"]["seconds"]["targeted_test"] = 1000.0  # now p1 would have been chosen
    res = falcon_replay.replay(bad)
    assert res["replayed"] and not res["matches"]
    assert any("selected p1, recorded p2" in p for p in res["problems"])
    assert replay_round(rnd)["reason"] == "no_estimates"


async def test_replay_command_over_a_folder(tmp_path, capsys):
    await _saved_round(tmp_path, mode="falcon_graph")
    assert falcon_replay.main([str(tmp_path), "--json", str(tmp_path / "out.json")]) == 0
    assert "1 rounds, 1 replayed, 0 differ" in capsys.readouterr().out
    assert json.loads((tmp_path / "out.json").read_text())[0]["policy_id"] == POLICY_FIXED


# ── producer ─────────────────────────────────────────────────────────────
def _result(tmp_path, name, mode, task, results, parity=False):
    data = {"task_id": task, "seed": 0, "agent_raw_output": {"falcon": {
        "mode": mode, "episode_id": name, "capture_parity": parity,
        "rounds": [{"probe_results": results}]}}}
    path = tmp_path / "logs" / name / "result.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(data))
    return path


def test_producer_counts_executions_whose_command_ran(tmp_path, capsys):
    run = [{"execution_id": f"x{i}", "cost_family": "inspection", "duration_seconds": 2.0 + i,
            "status": st} for i, st in enumerate(["observed", "unknown", "timeout", "observed", "observed"])]
    stale = {"execution_id": "x9", "cost_family": "inspection", "duration_seconds": 0.2,
             "status": "stale_dependency"}
    _result(tmp_path, "e1", "fixed", "dev__a-1", run[:3] + [stale])
    _result(tmp_path, "e2", "ranked", "dev__b-2", run[3:])
    _result(tmp_path, "e3", "fixed", "dev__c-3", run, parity=True)
    _result(tmp_path, "e4", "prose", "dev__d-4", [])
    out = tmp_path / "cal.json"
    assert producer.main([str(tmp_path / "logs"), "--out", str(out)]) == 0
    table = json.loads(out.read_text())
    assert table["families"]["inspection"]["samples"] == 5
    assert CostEstimates.load(str(out)).estimate("inspection") == (4.0, "calibration_median")
    assert table["task_ids"] == ["dev__a-1", "dev__b-2"]
    assert any("parity" in x for x in table["excluded"]) and any("stale_dependency" in x for x in table["excluded"])
    with pytest.raises(SystemExit, match="never overwritten"):
        producer.main([str(tmp_path / "logs"), "--out", str(out)])


# ── prose arm (spec 0009, AC-56 to AC-60) ───────────────────────────────
from types import SimpleNamespace  # noqa: E402

from eval_pipeline.agents.runtime.falcon_graph import CARD_TRUNCATED, prose_card  # noqa: E402

from test_falcon_round import CHANGED2, _without_marker  # noqa: E402


async def test_prose_round_validates_the_graph_and_runs_nothing(tmp_path):
    s = Script(tmp_path, mode="falcon_prose")
    text = await s.validate()
    [rnd] = s.st.rounds
    assert s.generations == 1
    assert [p for p, _ in s.calls] == ["validation"]  # no reproduction, no probe clone
    assert (rnd.state, rnd.terminal_reason) == ("completed", "prose_returned")
    assert rnd.policy_id is None and rnd.freshness["fresh"]
    assert rnd.graph == Graph.from_dict(GRAPH).to_dict() and rnd.pruned_graph is None
    assert set(rnd.dependency_manifests) == {"p1", "p2"}
    assert rnd.reproduction is None and rnd.probe_results == [] and rnd.traversal == []
    assert rnd.prose == {"card_bytes": len(rnd.evidence_card.encode()), "truncated": False}
    assert (tmp_path / f"{rnd.round_id}_submission.json").exists()
    assert not list(tmp_path.glob("*_prose.txt"))
    assert rnd.evidence_card in text
    assert s.runner._falcon.to_dict()["coverage"]["prose_cards_truncated"] == 0


async def test_prose_card_lists_the_graph_in_order(tmp_path):
    s = Script(tmp_path, mode="falcon_prose")
    await s.validate()
    card = s.st.rounds[0].evidence_card
    lines = card.splitlines()
    assert lines[1] == "outcome: completed (prose_returned)"
    order = [
        "- h1: x is read before assignment",
        "- h3: import order",
        "- probe p1 [inspection] labels=yes|no command: probe-one FALCON_OBSERVATION=",
        "  expects: h1=yes, h2=no, h3=no",
        "- probe p2 [python_reproduction] labels=a|b command: probe-two FALCON_OBSERVATION=",
        "  expects: h1=unknown, h2=b, h3=a",
        "  replace_text pkg/a.py:",
        "    old:",
        "      x = 2",
        "    new:",
        "      x = 2  # probe",
        "note: the host ran none of these probes; they do not show that any patch is correct.",
    ]
    assert [lines.index(x) for x in order] == sorted(lines.index(x) for x in order)
    assert lines[-2].startswith("artifact: ") and lines[-2].endswith("_submission.json")
    assert "succe" not in card.lower()  # no success instruction


@pytest.mark.parametrize("graph,state", [
    (dict(GRAPH, root=["zz"]), ("blocked", "graph_rejected")),
    ({"decision": "decline", "reason": "not enough context"}, ("declined", "model_declined")),
    (_without_marker("p1", "p2"), ("blocked", "no_observable_probes")),
])
async def test_prose_ends_like_the_graph_arm(tmp_path, graph, state):
    ends = []
    for mode in ("falcon_prose", "falcon_graph"):
        s = Script(tmp_path / mode, mode=mode, graph=graph)
        (tmp_path / mode).mkdir()
        await s.validate()
        [rnd] = s.st.rounds
        ends.append((rnd.state, rnd.terminal_reason))
        assert [p for p, _ in s.calls] == ["validation"] and rnd.prose is None
    assert ends == [state, state]


async def test_prose_invalid_json_is_rejected(tmp_path):
    s = Script(tmp_path, mode="falcon_prose")

    async def generate(rnd, context, timeout):
        rnd.generation = {"agent_id": "a", "seconds": 0.1, "error": None}
        return "h1: plain text, not JSON", None

    s.runner._generate = generate
    await s.validate()
    [rnd] = s.st.rounds
    assert (rnd.state, rnd.terminal_reason) == ("blocked", "graph_rejected")


async def test_prose_round_ends_after_the_freshness_check(tmp_path):
    s = Script(tmp_path, mode="falcon_prose")
    generate = s.runner._generate

    async def generate_then_edit(rnd, context, timeout):
        out = await generate(rnd, context, timeout)
        s.current = CHANGED2  # the agent edits while the graph is checked
        return out

    s.runner._generate = generate_then_edit
    await s.validate()
    [rnd] = s.st.rounds
    assert (rnd.state, rnd.terminal_reason) == ("invalidated", "candidate_changed")
    assert rnd.graph is not None and rnd.prose is None
    assert "the host ran none" not in rnd.evidence_card


def _big_graph(script_bytes):
    g = copy.deepcopy(GRAPH)
    g["probes"][0]["instrumentation"] = [
        {"op": "create_file", "path": "falcon_probe_p1.py", "content": "é" * script_bytes}]
    return Graph.from_dict({k: v for k, v in g.items() if k != "decision"})


def _card(graph, cap):
    return prose_card(round_id="r1", validation_id="v1", terminal_state="completed",
                      terminal_reason="prose_returned", graph=graph, repair_fingerprint="f",
                      snapshot_digest="s", cap_bytes=cap, artifact="a/r1_submission.json",
                      dropped=["p9"])


def test_prose_card_over_the_cap_cuts_script_text_first():
    card, truncated = _card(_big_graph(9000), 8192)
    assert truncated and len(card.encode()) <= 8192
    assert card.encode().decode() == card  # never a split character
    for keep in ("outcome: completed (prose_returned)", "dropped probes (no FALCON_OBSERVATION line): p9",
                 "- h2: the constant is wrong", "- probe p1 [", "- probe p2 [", "  expects: h1=unknown",
                 "  create_file falcon_probe_p1.py:", CARD_TRUNCATED,
                 "note: the host ran none of these probes", "artifact: a/r1_submission.json"):
        assert keep in card
    assert "  replace_text pkg/a.py:" not in card  # the end of the script text went first


def test_prose_card_under_the_cap_is_whole_and_tiny_caps_keep_head_and_note():
    card, truncated = _card(_big_graph(10), 8192)
    assert not truncated and CARD_TRUNCATED not in card and "      x = 2  # probe" in card
    card, truncated = _card(_big_graph(10), 450)
    assert truncated and card.startswith('<falcon_evidence round="r1"')
    assert "- probe p2 [" not in card and "note: the host ran none" in card


def _bind(mode):
    runner = create_agent(mode)
    runner._falcon = SimpleNamespace(instruction_digests={})
    built = {}

    def builder(**kw):
        built.update(kw)
        return object(), []

    runner.base_agent_builder = builder
    runner._bind_diagnostic_analyzer(mr=None, model="m", work_dir="/testbed", instruction="issue",
                                     caveman=lambda t: t, runtime=SimpleNamespace(
                                         max_observation_length=1, bash_timeout=1))
    return runner, built


def test_prose_binds_the_graph_agent_with_the_same_digest():
    prose, p = _bind("falcon_prose")
    graph, g = _bind("falcon_graph")
    assert p["system_prompt"] == g["system_prompt"] == falcon_mod.DIAGNOSTIC_SYSTEM.format(problem_statement="issue")
    assert [t.name for t in p["extra_tools"]] == [t.name for t in g["extra_tools"]] == ["submit_diagnostic_graph"]
    assert p["stop_at_tool_names"] == g["stop_at_tool_names"] == ["submit_diagnostic_graph"]
    assert p["base_tools"] == g["base_tools"] == []
    assert (prose._falcon.instruction_digests["issue_analyzer_diagnostic"]
            == graph._falcon.instruction_digests["issue_analyzer_diagnostic"])
    assert set(prose._diagnostic) == {"submissions", "agent", "mr"}


async def test_prose_generation_is_the_graph_request(tmp_path, monkeypatch):
    runner, _ = _bind("falcon_prose")
    calls = []

    async def fake_run(agent, prompt, **kw):
        calls.append((prompt, kw))
        runner._diagnostic["submissions"].append('{"decision": "decline", "reason": "r"}')

    async def fake_invoke(**kw):
        return await kw["execute"](None, None)

    monkeypatch.setattr(falcon_mod, "safe_runner_run", fake_run)
    monkeypatch.setattr(falcon_mod, "invoke_agent_logged", fake_invoke)
    runner._diagnostic["mr"] = SimpleNamespace(logged=lambda **kw: kw)
    from eval_pipeline.agents.runtime.falcon import DiagnosticRound
    rnd = DiagnosticRound("ep-r1", 1, "v1", "f", None, "generating", None, None, {})
    assert (await runner._generate(rnd, "CONTEXT", 30)) == ('{"decision": "decline", "reason": "r"}', None)
    [(prompt, kw)] = calls
    assert prompt == falcon_mod.DIAGNOSTIC_INPUT.format(context="CONTEXT")
    assert kw["max_turns"] == 1 and kw["max_model_errors"] == 0


def test_free_text_prompt_is_gone():
    for name in ("DIAGNOSTIC_PROSE_SYSTEM", "DIAGNOSTIC_PROSE_INPUT", "PROSE_DECLINE"):
        assert not hasattr(falcon_mod, name)
