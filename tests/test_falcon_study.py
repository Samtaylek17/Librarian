"""Spec 0010: study setup, freeze records, pinned images, calibration passes."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import httpx
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from eval_pipeline.benchmarks import falcon_study as study  # noqa: E402


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


run_matrix = _load("run_matrix_0010", "scripts/run_matrix.py")
freeze = _load("freeze_0010", "scripts/freeze_falcon_study.py")
pins = _load("pins_0010", "scripts/pin_falcon_verified.py")

D = "sha256:" + "a" * 64
D2 = "sha256:" + "b" * 64


# --- fixtures -----------------------------------------------------------------

def _manifest(snapshot: str = "configs/experiments/falcon/snap.json", outcome: str = "passed") -> dict:
    cands = {"django/django": [
        {"id": f"django__django-{i}", "outcome": outcome if i == 1 else "passed",
         "image_digest": "sha256:" + f"{i:x}" * 64, "attempts": 1, "reason": None,
         "image": "x"} for i in range(1, 5)]}
    m = {"record": "falcon_dev_tasks", "schema_version": 1,
         "calibration": [{"id": "django__django-1", "repo": "django/django"},
                         {"id": "django__django-2", "repo": "django/django"}],
         "scored": [{"id": "django__django-3", "repo": "django/django"},
                    {"id": "django__django-4", "repo": "django/django"}],
         "candidates": cands,
         "development_dataset": {"snapshot_file": snapshot, "snapshot_sha256": None},
         "verified_dataset": {"name": "princeton-nlp/SWE-bench_Verified", "split": "test",
                              "revision": "r"},
         "created_at": "now"}
    m["digest"] = study.record_digest(m)
    return m


def _spec(**extra) -> dict:
    spec = {"title": "t", "base": {"benchmark": "swe_bench", "model": study.MODEL},
            "matrix": {"task_id": ["a__a-1", "b__b-2"], "seed": [0],
                       "agent": ["falcon", "falcon_graph"]}}
    spec.update(extra)
    return spec


# --- AC-70, AC-71: matrix fields ------------------------------------------------

def test_images_map_passes_each_runs_digest():
    runs = run_matrix.expand_spec(_spec(images={"a__a-1": D, "b__b-2": D2}))
    for r in runs:
        cmd = run_matrix.build_cmd(r, "http://w/v1", Path("/tmp/x"))
        assert cmd[cmd.index("--image-digest") + 1] == {"a__a-1": D, "b__b-2": D2}[r["task_id"]]


@pytest.mark.parametrize("extra, message", [
    ({"images": {"a__a-1": D}}, "images keys differ"),
    ({"images": {"a__a-1": D, "b__b-2": D, "c__c-3": D}}, "images keys differ"),
    ({"images": {"a__a-1": D, "b__b-2": "sha256:abc"}}, "not 'sha256:<64 hex>'"),
    ({"base": {"benchmark": "swe_bench", "image_digest": D}}, "image_digest"),
    ({"other": 1}, "Unknown top level"),
    ({"source": {"set": "pilot"}}, "source.set"),
    ({"dispatch": {"group_by": "agent", "order_seed": 1}}, "dispatch must be"),
    ({"agent_fields": {"vanilla": {"seed": 1}}}, "not in the matrix"),
    ({"agent_fields": {"falcon": {"color": 1}}}, "not allowed"),
    ({"agent_fields": {"falcon_graph": {"falcon_calibration_path": "t.json"}}}, "only for agent 'falcon'"),
    ({"base": {"benchmark": "swe_bench", "falcon_calibration_path": "t.json"}}, "agent_fields.falcon"),
])
def test_matrix_refusals(extra, message, capsys):
    with pytest.raises(SystemExit) as e:
        run_matrix.expand_spec(_spec(**extra))
    assert message in str(e.value)


def test_agent_fields_reach_only_the_named_agent():
    runs = run_matrix.expand_spec(_spec(agent_fields={"falcon": {"falcon_calibration_path": "t.json"}}))
    for r in runs:
        assert ("falcon_calibration_path" in r) == (r["agent"] == "falcon")


def test_benchmark_dataset_is_allowed_and_log_dir_still_accepted():
    runs = run_matrix.expand_spec(_spec(log_dir="logs/x",
                                        base={"benchmark": "swe_bench", "benchmark_dataset": "s.json"}))
    cmd = run_matrix.build_cmd(runs[0], "http://w/v1", Path("/tmp/x"))
    assert cmd[cmd.index("--benchmark-dataset") + 1] == "s.json"


def test_published_matrices_expand_as_before():
    for path in sorted((REPO_ROOT / "configs/experiments").glob("*.yaml")):
        spec = yaml.safe_load(path.read_text())
        if not isinstance(spec, dict) or not ({"matrix", "runs"} & set(spec)):
            continue
        runs = run_matrix.expand_spec(spec)
        assert runs and all("image_digest" not in r for r in runs), path
        cmd = run_matrix.build_cmd(runs[0], "http://w/v1", Path("/tmp/x"))
        assert "--image-digest" not in cmd and "--study-freeze" not in cmd


# --- AC-69, AC-72: the generator ------------------------------------------------

def test_generator_writes_calibration_and_scored_matrices(tmp_path):
    m = _manifest()
    for seed in study.CALIBRATION_SEEDS:
        mat = study.make_matrix(m, manifest_path="dev.json", set_name="calibration", seed=seed)
        path = study.write_matrix(tmp_path / study.calibration_matrix_name(seed), mat)
        loaded = yaml.safe_load(path.read_text())
        assert loaded["matrix"] == {"task_id": ["django__django-1", "django__django-2"],
                                    "seed": [seed], "agent": ["falcon_graph"]}
        assert loaded["base"] == {**study.BASE, "benchmark_dataset": m["development_dataset"]["snapshot_file"]}
        assert loaded["images"]["django__django-1"] == "sha256:" + "1" * 64
        assert loaded["source"] == {"manifest": "dev.json", "manifest_digest": m["digest"], "set": "calibration"}
        assert loaded["dispatch"] == {"group_by": "task_id", "order_seed": 20261202}
        assert "agent_fields" not in loaded
        assert len(run_matrix.expand_spec(loaded)) == 2
    scored = study.make_matrix(m, manifest_path="dev.json", set_name="scored", table_path="t.json")
    assert scored["matrix"]["agent"] == list(study.SCORED_ARMS)
    assert scored["agent_fields"] == {"falcon": {"falcon_calibration_path": "t.json"}}
    assert len(run_matrix.expand_spec(scored)) == 10
    with pytest.raises(study.StudyError, match="never overwritten"):
        study.write_matrix(tmp_path / study.calibration_matrix_name(0), scored)


def test_generator_refuses_task_not_passed_and_edited_manifest():
    with pytest.raises(study.StudyError, match="not 'passed'"):
        study.make_matrix(_manifest(outcome="gold_failed"), manifest_path="d", set_name="calibration", seed=0)
    m = _manifest()
    m["seed"] = 1
    with pytest.raises(study.StudyError, match="edited"):
        study.make_matrix(m, manifest_path="d", set_name="calibration", seed=0)


def test_generator_refuses_when_profile_temperature_differs(monkeypatch):
    from eval_pipeline.agents.llm import profiles

    monkeypatch.setitem(profiles._GEMMA4.sampling, "temperature", 0.7)
    with pytest.raises(study.StudyError, match="temperature"):
        study.make_matrix(_manifest(), manifest_path="d", set_name="calibration", seed=0)


def test_study_model_is_locked_gemma_and_spec_row_names_it():
    lock = json.loads((REPO_ROOT / "scripts/serving/reproduction_lock.json").read_text())
    assert study.MODEL in lock["models"]
    assert study.BASE["model"] == study.MODEL
    row = (REPO_ROOT / "docs/specs/0004-falcon-executable-diagnosis/index.md").read_text()
    assert f"| Model and revision | `{study.MODEL}`" in row


# --- AC-73: grouped dispatch ------------------------------------------------------

def _plan():
    spec = _spec(dispatch=dict(study.DISPATCH))
    spec["matrix"]["task_id"] = ["a__a-1", "b__b-2", "c__c-3"]
    runs = run_matrix.expand_spec(spec)
    return [(i, r) for i, r in enumerate(runs)]


def test_grouped_order_is_seeded_by_task_then_run():
    plan = _plan()
    groups = [r["task_id"] for _, r in plan]
    order = sorted({t for t in groups}, key=lambda t: study.group_key(study.ORDER_SEED, t))
    assert [t for i, t in enumerate(groups) if i == 0 or groups[i - 1] != t] == order
    for t in order:
        inside = [r for _, r in plan if r["task_id"] == t]
        assert inside == sorted(inside, key=lambda r: study.run_key(study.ORDER_SEED, t, r["agent"], 0))


def test_two_workers_keep_groups_and_a_lost_worker_hands_over(tmp_path):
    plan, owners, in_progress, attempts = _plan(), {}, set(), {}

    def take(url):
        picked = run_matrix.pick_next_grouped(plan, tmp_path, in_progress, attempts, 3, owners, url)
        if picked:
            rid = run_matrix._run_id(picked[1])
            in_progress.add(rid)
            attempts[rid] = attempts.get(rid, 0) + 1
        return picked

    def finish(run):
        d = run_matrix.run_log_dir(tmp_path, run)
        d.mkdir(parents=True, exist_ok=True)
        (d / "SWEBenchEvaluator_x.json").write_text("{}")
        in_progress.discard(run_matrix._run_id(run))

    _, a1 = take("A")
    _, b1 = take("B")
    assert a1["task_id"] != b1["task_id"]
    group_a = a1["task_id"]
    # A's run fails: the retry stays in A's group, on A.
    in_progress.discard(run_matrix._run_id(a1))
    _, again = take("A")
    assert again == a1
    finish(again)
    _, a2 = take("A")
    assert a2["task_id"] == group_a
    # A is lost partway through: B takes the rest of A's group after its own.
    in_progress.discard(run_matrix._run_id(a2))
    run_matrix.release_groups(owners, "A")
    finish(b1)
    _, b2 = take("B")
    assert b2["task_id"] == b1["task_id"]
    finish(b2)
    _, b3 = take("B")
    assert b3 == a2


# --- AC-74: code freeze in a temporary git repo ----------------------------------

def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    for d in (*study.FROZEN_TREES, "docs", "configs/experiments/falcon"):
        (r / d).mkdir(parents=True)
        if d in study.FROZEN_TREES:
            (r / d / "f.py").write_text("x = 1\n")
    (r / "pyproject.toml").write_text("[project]\n")
    snap = r / "configs/experiments/falcon/snap.json"
    snap.write_text("[]")
    m = _manifest()
    m["development_dataset"]["snapshot_sha256"] = study.sha256_file(snap)
    m["digest"] = study.record_digest(m)
    (r / "configs/experiments/falcon/dev_tasks.json").write_text(json.dumps(m))
    for s in study.CALIBRATION_SEEDS:
        study.write_matrix(r / "configs/experiments/falcon" / study.calibration_matrix_name(s),
                           study.make_matrix(m, manifest_path="configs/experiments/falcon/dev_tasks.json",
                                             set_name="calibration", seed=s))
    _git(r, "init", "-q")
    _git(r, "-c", "user.email=t@t", "-c", "user.name=t", "add", "-A")
    _git(r, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "init")
    return r


LOCK = json.loads((REPO_ROOT / "scripts/serving/reproduction_lock.json").read_text())


def _info(repo=None, **over) -> dict:
    entry = LOCK["models"][study.MODEL]
    info = {"model": study.MODEL, "model_revision": entry["revision"],
            "tokenizer_revision": entry["revision"], "tool_call_parser": entry["tool_call_parser"],
            "reproduction_status": LOCK["reproduction_status"], "software": {"vllm": LOCK["vllm_version"]},
            "launch_argv": ["--reasoning-parser", entry["reasoning_parser"],
                            "--chat-template", entry["chat_template"]],
            "image_digest": D, "gpu_count": 1, "fingerprint": "f" * 64, "driver_version": "1",
            "gpu_contract": [], "cuda_compatibility_enabled": False,
            "repository_commit": study.git(repo, "rev-parse", "HEAD") if repo else "0" * 40,
            "repository_dirty": True}
    info.update(over)
    return info


def _code_freeze(repo, info=None):
    rec = freeze.build_code_freeze(
        repo, info=info or _info(repo), lock=LOCK, harness="4.1.0",
        manifest_path=Path("configs/experiments/falcon/dev_tasks.json"),
        matrix_paths=[Path("configs/experiments/falcon") / study.calibration_matrix_name(s)
                      for s in study.CALIBRATION_SEEDS])
    n, out = study.next_version(repo / study.FALCON_CONFIG_DIR, "freeze_code_v")
    rec.update(version=n, created_at="now")
    rec["digest"] = study.record_digest(rec)
    study.write_once(out, rec)
    return rec, out


def test_code_freeze_records_trees_and_refuses_untracked_code(repo):
    rec, out = _code_freeze(repo)
    assert rec["trees"]["src"] == study.git(repo, "rev-parse", "HEAD:src")
    assert [m["seed"] for m in rec["matrices"]] == [0, 1, 2]
    assert rec["serving_contract"]["serving_scripts_tree"] == rec["trees"]["scripts"]
    assert out.name == "freeze_code_v1.json"
    (repo / "docs/note.md").write_text("docs may move")
    assert study.dirty_frozen_paths(repo) == []
    (repo / "src/new.py").write_text("y = 2\n")
    with pytest.raises(study.StudyError, match="uncommitted or untracked"):
        _code_freeze(repo)


def test_code_freeze_refuses_a_worker_off_the_lock(repo):
    with pytest.raises(study.StudyError, match="tool_call_parser"):
        _code_freeze(repo, _info(repo, tool_call_parser="mistral"))
    with pytest.raises(study.StudyError, match="model"):
        _code_freeze(repo, _info(repo, model="mistralai/Devstral-Small-2-24B-Instruct-2512"))


# --- AC-78, AC-80: dispatch preflight --------------------------------------------

def test_preflight_lists_every_mismatch(repo):
    rec, out = _code_freeze(repo)
    fz = study.FrozenStudy(repo, out)
    mpath = repo / "configs/experiments/falcon" / study.calibration_matrix_name(0)
    spec = yaml.safe_load(mpath.read_text())
    assert fz.check_dispatch(spec=spec, spec_path=mpath, reset_prefix_cache=True,
                             installed_harness="4.1.0") == []
    (repo / "src/f.py").write_text("x = 2\n")
    _git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qam", "edit")
    other = repo / "other.yaml"
    other.write_text("x: 1\n")
    spec["base"]["temperature"] = 0.5
    problems = fz.check_dispatch(spec=spec, spec_path=other, reset_prefix_cache=False,
                                 installed_harness="4.0.0")
    text = "\n".join(problems)
    for needle in ("tree src", "matrix", "base temperature", "swebench version", "--reset-prefix-cache"):
        assert needle in text
    assert all("frozen" in p and "current" in p for p in problems)


def test_preflight_rejects_a_worker_with_another_contract(repo):
    rec, out = _code_freeze(repo)
    fz = study.FrozenStudy(repo, out)
    assert fz.check_worker("w", _info(repo)) == []
    assert any("tool_call_parser" in p for p in fz.check_worker("w", _info(repo, tool_call_parser="mistral")))
    with pytest.raises(ValueError, match="model"):
        run_matrix.validate_server_pool(
            [{"url": "w", "model_ids": ["mistralai/Devstral-Small-2-24B-Instruct-2512"],
              "experiment_info": _info(repo, model="mistralai/Devstral-Small-2-24B-Instruct-2512")}],
            study.MODEL, frozen=fz)
    # A docs commit restarts the worker on a new commit: the contract hash holds.
    (repo / "docs/n.md").write_text("n")
    _git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "add", "-A")
    _git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "docs")
    later = _info(repo, fingerprint="e" * 64)
    assert fz.check_worker("w", later) == []
    assert run_matrix.validate_server_pool(
        [{"url": "w", "model_ids": [study.MODEL], "experiment_info": later}], study.MODEL,
        frozen=fz) == fz.contract_hash


def test_edited_freeze_record_is_refused(repo):
    rec, out = _code_freeze(repo)
    data = json.loads(out.read_text())
    data["reset_prefix_cache"] = False
    out.write_text(json.dumps(data))
    with pytest.raises(study.StudyError, match="edited"):
        study.FrozenStudy(repo, out)


def test_scored_matrix_without_freeze_is_refused(tmp_path):
    spec = study.make_matrix(_manifest(), manifest_path="d", set_name="scored", table_path="t.json")
    path = tmp_path / "s.yaml"
    path.write_text(study.dump_matrix(spec))
    proc = subprocess.run([sys.executable, str(REPO_ROOT / "scripts/run_matrix.py"), "--spec", str(path),
                           "--urls", "http://127.0.0.1:9/v1"], capture_output=True, text=True,
                          env={"OPENHANDS_SUPPRESS_BANNER": "1", "PATH": "/usr/bin:/bin"})
    assert proc.returncode != 0
    assert "refused without --freeze" in proc.stderr


def test_resume_under_another_freeze_is_refused(tmp_path):
    from types import SimpleNamespace

    args = SimpleNamespace(only_agent=None, reset_prefix_cache=True)
    run_matrix.write_manifest(spec={}, spec_path="s", args=args, urls=["u"], runs=[], root_log=tmp_path,
                              serving_fingerprint="1" * 64, study_freeze_digest=D)
    with pytest.raises(SystemExit, match="different freeze"):
        run_matrix.write_manifest(spec={}, spec_path="s", args=args, urls=["u"], runs=[],
                                  root_log=tmp_path, serving_fingerprint="1" * 64,
                                  study_freeze_digest=D2)


# --- AC-76, AC-77, AC-75: study freeze -------------------------------------------

def _counts(n):
    return {f: n for f in study.families()}


def test_stopping_rule():
    assert freeze.check_passes([0], {0: _counts(5)}) == ([], [])
    problems, _ = freeze.check_passes([0, 1], {0: _counts(5), 1: _counts(9)})
    assert "should not have run" in problems[0]
    problems, _ = freeze.check_passes([0], {0: _counts(4)})
    assert "run s1" in problems[0]
    short = {**_counts(6), "targeted_test": 2}
    assert freeze.check_passes([0, 1, 2], {0: _counts(1), 1: _counts(3), 2: short}) == ([], ["targeted_test"])
    problems, _ = freeze.check_passes([1], {1: _counts(5)})
    assert "start at s0" in problems[0]


def _ep(rounds=(), digests=None):
    return {"falcon": {"rounds": list(rounds), "instruction_digests": digests or {}}}


def test_json_gate_judges_at_eight_rounds():
    gen = {"generation": {"agent_id": "x"}}
    bad = {**gen, "graph_rejection": "not valid JSON: Expecting value"}
    g = freeze.json_gate([_ep([bad] * 3 + [gen] * 5)])
    assert g["judged"] and not g["passed"] and g["rate"] == 3 / 8
    g = freeze.json_gate([_ep([bad] * 3 + [gen] * 4, ), _ep([{"generation": None}])])
    assert not g["judged"] and g["passed"] and g["note"] == "too few"


def test_instruction_digests_must_agree():
    same, problems = freeze.instruction_digests([_ep(digests={"orchestrator": "x"}),
                                                 _ep(digests={"orchestrator": "x"})])
    assert same == {"orchestrator": "x"} and problems == []
    _, problems = freeze.instruction_digests([_ep(digests={"orchestrator": "x"}),
                                              _ep(digests={"orchestrator": "y"})])
    assert problems


def _episode(dirpath: Path, task, seed, sf, *, execs=1, eid=None, partial=False, extra=None):
    d = dirpath / task / f"falcon_graph_seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    falcon = {"mode": "fixed", "episode_id": eid or f"{task}-{seed}", "instruction_digests": {"orchestrator": "o"},
              "coverage": {"validations_by_role": {"orchestrator": 1}},
              "rounds": [{"generation": {"agent_id": "a"}, "probe_results": [
                  {"cost_family": f, "duration_seconds": 3.0, "status": "observed"}
                  for f in study.families() for _ in range(execs)]}]}
    name = "SWEBenchEvaluator_x" + (".partial" if partial else "") + ".json"
    data = {"task_id": task, "seed": seed,
            "agent_raw_output": {"falcon": falcon, "study_freeze": sf}}
    for k, v in (extra or {}).items():
        if k == "agent_raw_output":
            data[k].update(v)
        else:
            data[k] = v
    (d / name).write_text(json.dumps(data))


def _study_inputs(repo, execs=5):
    from analysis.falcon_calibration import collect
    from eval_pipeline.agents.runtime.falcon_calibration import build_table, table_digest

    rec, out = _code_freeze(repo)
    sf = {"record": rec["record"], "version": 1, "digest": rec["digest"],
          "matrix_sha256": rec["matrices"][0]["sha256"]}
    logs = repo / "logs/s0"
    for t in ("django__django-1", "django__django-2"):
        _episode(logs, t, 0, sf, execs=execs)
    files = freeze.episode_files([logs])
    table = build_table(*collect(files)[:1], task_ids=collect(files)[1], episodes=collect(files)[2],
                        excluded=[])
    tpath = repo / "configs/experiments/falcon/cost_table_v1.json"
    tpath.write_text(json.dumps(table))
    p = {"record": study.PINS_RECORD, "images": {}, "created_at": "now"}
    p["digest"] = study.record_digest(p)
    (repo / "configs/experiments/falcon/verified_pins.json").write_text(json.dumps(p))
    kw = dict(code_path=out, episode_dirs=[logs], table_path=tpath,
              pins_path=Path("configs/experiments/falcon/verified_pins.json"),
              collect=collect, build_table=build_table, table_digest=table_digest,
              identity=study.code_identity(repo), dirty=[], harness="4.1.0")
    return kw, sf, logs


def test_study_freeze_builds_from_a_complete_pass(repo):
    kw, _, _ = _study_inputs(repo)
    record, scored = freeze.build_study_freeze(repo, **kw)
    cal = record["calibration"]
    assert cal["passes_run"] == [0] and cal["cold_start_families"] == []
    assert all(n == 10 for n in cal["counts"].values())
    assert cal["uptake"] == {"orchestrator": 2, "issue_analyzer": 0}
    assert record["table"]["path"] == "configs/experiments/falcon/cost_table_v1.json"
    assert scored["agent_fields"]["falcon"]["falcon_calibration_path"] == record["table"]["path"]


def test_study_freeze_refusals(repo):
    kw, sf, logs = _study_inputs(repo)
    # An episode from another code freeze.
    _episode(logs, "django__django-9", 0, {**sf, "digest": D})
    with pytest.raises(study.StudyError, match="from code freeze"):
        freeze.build_study_freeze(repo, **kw)
    import shutil
    shutil.rmtree(logs / "django__django-9")
    # An unfinished pass.
    shutil.rmtree(logs / "django__django-2")
    _episode(logs, "django__django-2", 0, sf, partial=True)
    with pytest.raises(study.StudyError, match="unfinished"):
        freeze.build_study_freeze(repo, **kw)


def test_study_freeze_refuses_a_table_from_other_episodes_and_missing_pins(repo):
    kw, sf, logs = _study_inputs(repo)
    table = json.loads(kw["table_path"].read_text())
    table["episodes"] = table["episodes"][:1]
    from eval_pipeline.agents.runtime.falcon_calibration import table_digest
    table["digest"] = table_digest(table)
    kw["table_path"].write_text(json.dumps(table))
    with pytest.raises(study.StudyError, match="not built from exactly"):
        freeze.build_study_freeze(repo, **kw)


def test_study_freeze_refuses_without_pins(repo):
    kw, _, _ = _study_inputs(repo)
    (repo / "configs/experiments/falcon/verified_pins.json").unlink()
    with pytest.raises(study.StudyError, match="pin_falcon_verified"):
        freeze.build_study_freeze(repo, **kw)


# --- spec 0011, AC-88: graded on the pin -------------------------------------------

_ID = "sha256:" + "11" * 32
_GOOD_IMAGE = {"reference": "r:pin-x", "digest": D, "expected": _ID, "image_id": _ID}


def _graded(image, *, digest=D, patch="diff"):
    extra = {"patch": patch, "agent_raw_output": {"image": {"reference": "r", "digest": digest}}}
    if image is not None:
        extra["eval_metadata"] = {"image": image}
    return extra


@pytest.mark.parametrize("extra, match", [
    (_graded(None), "without a pinned image record"),
    (_graded({**_GOOD_IMAGE, "image_id": "sha256:" + "22" * 32}), "graded on image"),
    (_graded({**_GOOD_IMAGE, "image_id": None}), "null image_id"),
    (_graded({**_GOOD_IMAGE, "expected": None}), "null image_id or expected"),
    (_graded(_GOOD_IMAGE, digest=D2), "the agent ran on"),
])
def test_study_freeze_refuses_a_grade_off_the_pin(repo, extra, match):
    kw, sf, logs = _study_inputs(repo)
    _episode(logs, "django__django-2", 0, sf, execs=5, extra=extra)
    with pytest.raises(study.StudyError, match=match):
        freeze.build_study_freeze(repo, **kw)


def test_study_freeze_accepts_pinned_grades_and_empty_patches(repo):
    kw, sf, logs = _study_inputs(repo)
    _episode(logs, "django__django-1", 0, sf, execs=5, extra=_graded(_GOOD_IMAGE))
    _episode(logs, "django__django-2", 0, sf, execs=5, extra={"patch": ""})
    freeze.build_study_freeze(repo, **kw)


def test_study_freeze_requires_s1_when_short(repo):
    kw, _, _ = _study_inputs(repo, execs=1)
    with pytest.raises(study.StudyError, match="run s1"):
        freeze.build_study_freeze(repo, **kw)


# --- AC-79: registry lookups -------------------------------------------------------

def _client(responses):
    calls = iter(responses)

    def handler(request):
        if request.url.host == "auth.docker.io":
            return httpx.Response(200, json={"token": "t"})
        assert request.method == "HEAD"
        assert "repository:" not in str(request.url)
        assert "application/vnd.oci.image.index.v1+json" in request.headers["accept"]
        return next(calls)
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_registry_lookup_statuses():
    ok = httpx.Response(200, headers={"Docker-Content-Digest": D})
    assert pins.lookup(_client([ok]), "django__django-1", sleep=lambda s: None) == D
    assert pins.lookup(_client([httpx.Response(404)]), "django__django-1", sleep=lambda s: None) is None
    waits = []
    assert pins.lookup(_client([httpx.Response(429), ok]), "django__django-1", sleep=waits.append) == D
    assert waits == [2]
    waits = []
    with pytest.raises(pins.RegistryStopped):
        pins.lookup(_client([httpx.Response(503)] * 4), "django__django-1", sleep=waits.append)
    assert waits == [2, 4, 8]


def test_repository_name():
    assert pins.repository("django__django-11099") == "swebench/sweb.eval.x86_64.django_1776_django-11099"


def test_real_task_lists_are_consistent():
    manifest = json.loads((REPO_ROOT / "configs/experiments/falcon/dev_tasks.json").read_text())
    full, pilot = pins.task_lists(REPO_ROOT, manifest)
    assert len(full) == 500 and len(pilot) == 100


# --- AC-81: episode records ---------------------------------------------------------

def test_study_freeze_argument_round_trips_and_malformed_is_refused():
    arg = study.study_freeze_arg({"record": study.CODE_RECORD, "version": 1, "digest": D}, D2)
    assert study.parse_study_freeze(arg) == {"record": study.CODE_RECORD, "version": 1,
                                             "digest": D, "matrix_sha256": D2}
    for bad in ("{", json.dumps({"record": "x"}), arg.replace(D2, "sha256:1")):
        with pytest.raises(study.StudyError):
            study.parse_study_freeze(bad)


def test_episode_records_sit_beside_agent_output_only():
    from eval_pipeline.pipeline.episode import EpisodeRunner

    rec = {"study_freeze": {"digest": D}, "image": {"reference": "r", "digest": D}}
    runner = EpisodeRunner.__new__(EpisodeRunner)
    runner.episode_records = rec
    raw = {"totals": {}, "falcon": {"mode": "fixed"}}
    assert runner._raw_output(raw) == {**raw, **rec}
    assert raw == {"totals": {}, "falcon": {"mode": "fixed"}}
    runner.episode_records = {}
    assert runner._raw_output(raw) is raw
