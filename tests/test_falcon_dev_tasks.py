"""Spec 0009 development task selection (AC-61 to AC-67): exclusions, quotas,
hash order, the draw with skips and moves, the check log, the manifest, the
gold check's outcome mapping, and loading a task from a snapshot file by
image digest. No Docker, no network: the harness and Docker are scripted."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from eval_pipeline.benchmarks import falcon_dev_tasks as dev
from eval_pipeline.benchmarks.swe_bench import SWEBenchEvaluator, _get_image_name

# Verified repository counts at the revision checked on 2026-12-15.
VERIFIED_COUNTS = {"django/django": 231, "sympy/sympy": 75, "sphinx-doc/sphinx": 44,
                   "matplotlib/matplotlib": 34, "scikit-learn/scikit-learn": 32,
                   "pydata/xarray": 22, "astropy/astropy": 22, "pytest-dev/pytest": 19,
                   "pylint-dev/pylint": 10, "psf/requests": 8, "mwaskom/seaborn": 2,
                   "pallets/flask": 1}
SHORT = {k: k.split("/")[1] for k in VERIFIED_COUNTS}


# ── AC-62 ────────────────────────────────────────────────────────────────
def test_quotas_match_the_spec_table():
    cal = {SHORT[r]: n for r, n in dev.quotas(VERIFIED_COUNTS, 10).items()}
    scored = {SHORT[r]: n for r, n in dev.quotas(VERIFIED_COUNTS, 30).items()}
    assert cal == {"django": 5, "sympy": 2, "sphinx": 1, "matplotlib": 1, "scikit-learn": 1}
    assert scored == {"django": 14, "sympy": 5, "sphinx": 3, "matplotlib": 2, "scikit-learn": 2,
                      "xarray": 1, "astropy": 1, "pytest": 1, "pylint": 1}
    assert list(cal) == ["django", "sympy", "matplotlib", "scikit-learn", "sphinx"]  # quota, then name


def test_quota_ties_go_to_more_verified_tasks_then_name():
    assert dev.quotas({"a": 1, "b": 1}, 1) == {"a": 1}
    assert dev.quotas({"a": 1, "b": 2, "c": 2}, 2) == {"b": 1, "c": 1}


# ── AC-61 ────────────────────────────────────────────────────────────────
def _task(iid, text=None, repo=None):
    return {"instance_id": iid, "problem_statement": text or f"issue {iid}",
            "repo": repo or iid.split("__")[0] + "/" + iid.split("__")[0], "patch": f"gold {iid}"}


def test_exclusions_by_id_text_and_repeats():
    verified = [_task("a__a-1", "Bug  in\nparse()"), _task("a__a-2")]
    pool = [_task("a__a-1", "Bug in parse()"), _task("a__a-3", " Bug in parse() "),
            _task("a__a-4", "Bug in Parse()"), _task("a__a-5", "same"), _task("a__a-6", "same\t"),
            _task("a__a-7")]
    remaining, ex = dev.exclude(pool, verified)
    ids = [t["instance_id"] for t in remaining]
    assert ex.verified_ids_excluded == 1
    assert ex.duplicate_problem_text == [{"id": "a__a-3", "verified_id": "a__a-1"}]
    assert "a__a-4" in ids  # no case folding
    kept = min(("a__a-5", "a__a-6"), key=dev.hash_key)
    dropped = ({"a__a-5", "a__a-6"} - {kept}).pop()
    assert ex.repeated_in_pool == [{"id": dropped, "kept_id": kept}]
    assert ids == sorted(ids, key=dev.hash_key) and dropped not in ids


# ── AC-63, AC-65 ─────────────────────────────────────────────────────────
def _pool(sizes):
    tasks = [_task(f"{SHORT[r]}__{SHORT[r]}-{i}", repo=r) for r, n in sizes.items() for i in range(n)]
    return dev.orders(tasks)


def _scripted(outcomes=None):
    calls = []

    def check(iid):
        calls.append(iid)
        return {"id": iid, "outcome": (outcomes or {}).get(iid, dev.PASSED), "image": dev.image_name(iid),
                "image_digest": "sha256:" + "0" * 64, "reason": None, "attempts": 1}
    return check, calls


def test_hash_order_calibration_first_then_scored_continues():
    order = _pool({r: 40 for r in VERIFIED_COUNTS})
    check, calls = _scripted()
    d = dev.draw(order, VERIFIED_COUNTS, check)
    assert d.blocked is None and d.moves == []
    assert (len(d.calibration), len(d.scored)) == (10, 30)
    dj = order["django/django"]
    assert [m["id"] for m in d.calibration if m["repo"] == "django/django"] == dj[:5]
    assert [m["id"] for m in d.scored if m["repo"] == "django/django"] == dj[5:19]
    assert not {m["id"] for m in d.calibration} & {m["id"] for m in d.scored}
    assert len(calls) == 40  # only as many checks as needed


def test_skips_are_replaced_from_the_same_repo():
    order = _pool({r: 40 for r in VERIFIED_COUNTS})
    dj = order["django/django"]
    check, _ = _scripted({dj[0]: dev.GOLD_FAILED, dj[2]: dev.IMAGE_UNAVAILABLE})
    d = dev.draw(order, VERIFIED_COUNTS, check)
    assert [m["id"] for m in d.calibration if m["repo"] == "django/django"] == [dj[1]] + dj[3:7]
    assert [c["outcome"] for c in d.candidates["django/django"][:3]] == [
        dev.GOLD_FAILED, dev.PASSED, dev.IMAGE_UNAVAILABLE]


def test_a_repo_running_out_moves_its_slot_to_the_largest_remaining_share():
    sizes = {r: 40 for r in VERIFIED_COUNTS}
    sizes["sphinx-doc/sphinx"] = 2  # 1 calibration, then only 1 left for 3 scored slots
    order = _pool(sizes)
    check, _ = _scripted()
    d = dev.draw(order, VERIFIED_COUNTS, check)
    assert d.blocked is None
    # Scored, after the quota picks, exact share minus held: requests 0.48,
    # then astropy and xarray 0.32 tie on share and count (22): name decides.
    assert d.moves == [
        {"set": "scored", "from_repo": "sphinx-doc/sphinx", "to_repo": "psf/requests", "slots": 1},
        {"set": "scored", "from_repo": "sphinx-doc/sphinx", "to_repo": "astropy/astropy", "slots": 1}]
    repos = [m["repo"] for m in d.scored]
    assert repos.count("sphinx-doc/sphinx") == 1 and len(d.scored) == 30
    assert repos.count("psf/requests") == 1 and repos.count("astropy/astropy") == 2


def test_repeated_moves_to_one_repo_are_one_record():
    moves = []
    for _ in range(3):
        dev._record_move(moves, "scored", "a/a", "b/b")
    dev._record_move(moves, "scored", "a/a", "c/c")
    assert moves == [{"set": "scored", "from_repo": "a/a", "to_repo": "b/b", "slots": 3},
                     {"set": "scored", "from_repo": "a/a", "to_repo": "c/c", "slots": 1}]


def test_a_zero_quota_repo_receives_a_slot_only_with_candidates(monkeypatch):
    counts = {"a/a": 9, "b/b": 1}
    monkeypatch.setattr(dev, "SET_SIZES", (("calibration", 2), ("scored", 1)))
    order = {"a/a": ["a__a-1"], "b/b": ["b__b-1", "b__b-2"], "z/z": ["z__z-1"]}
    check, _ = _scripted()
    d = dev.draw(order, counts, check)
    assert d.quotas["calibration"] == {"a/a": 2}
    # a runs out after one: its slot goes to b (share 0.2 > z's 0).
    assert d.moves[0] == {"set": "calibration", "from_repo": "a/a", "to_repo": "b/b", "slots": 1}
    # Scored: a has none left; b (share 0.1) beats z (share 0, zero quota).
    assert [m["repo"] for m in d.scored] == ["b/b"]
    # With b exhausted too, z (zero quota, but candidates) gets the slot.
    order = {"a/a": ["a__a-1"], "b/b": ["b__b-1"], "z/z": ["z__z-1"]}
    d = dev.draw(order, counts, _scripted()[0])
    assert d.scored == [{"id": "z__z-1", "repo": "z/z"}] and d.blocked is None


def test_too_small_a_pool_writes_the_blocked_report(tmp_path):
    order = _pool({"django/django": 12})
    check, _ = _scripted()
    d = dev.draw(order, VERIFIED_COUNTS, check)
    assert d.blocked and len(d.calibration) == 10 and len(d.scored) == 2
    m = dev.build_manifest(sources={}, verified_counts=VERIFIED_COUNTS, exclusions=dev.Exclusions(),
                           result=d, created_at="t")
    out = tmp_path / "dev_tasks.json"
    written = dev.write_manifest(out, m)
    assert written == tmp_path / "dev_tasks.blocked.json" and not out.exists()
    dev.write_manifest(out, m)  # the blocked report may be overwritten
    assert json.loads(written.read_text())["scored"] == d.scored


# ── AC-64 and the check log (AC-66) ──────────────────────────────────────
def test_harness_error_is_retried_once_then_skipped_and_logged(tmp_path):
    log = dev.CheckLog(tmp_path / "x.checks.jsonl")
    seen = []

    def attempt(iid, n):
        seen.append((iid, n))
        return dev.Attempt(iid, n, dev.HARNESS_ERROR if iid == "a__a-1" or n == 1 else dev.PASSED)

    check = dev.checker(log, attempt)
    assert check("a__a-1")["outcome"] == dev.HARNESS_ERROR and check("a__a-1")["attempts"] == 2
    assert check("a__a-2") == {"id": "a__a-2", "outcome": dev.PASSED, "image": dev.image_name("a__a-2"),
                               "image_digest": None, "reason": None, "attempts": 2}
    assert seen == [("a__a-1", 1), ("a__a-1", 2), ("a__a-2", 1), ("a__a-2", 2)]
    lines = [json.loads(x) for x in (tmp_path / "x.checks.jsonl").read_text().splitlines()]
    assert [(x["id"], x["attempt"]) for x in lines] == seen
    assert set(lines[0]) == {"id", "attempt", "outcome", "image_digest", "reason", "seconds", "at"}


def test_an_interrupted_preparation_resumes_from_the_log(tmp_path):
    order = _pool({r: 40 for r in VERIFIED_COUNTS})
    path = tmp_path / "dev_tasks.checks.jsonl"
    calls = []

    def attempt(iid, n):
        calls.append(iid)
        if len(calls) == 7:
            raise KeyboardInterrupt
        return dev.Attempt(iid, n, dev.GOLD_FAILED if len(calls) % 5 == 0 else dev.PASSED)

    with pytest.raises(KeyboardInterrupt):
        dev.draw(order, VERIFIED_COUNTS, dev.checker(dev.CheckLog(path), attempt))
    first = list(calls)
    resumed = dev.draw(order, VERIFIED_COUNTS, dev.checker(dev.CheckLog(path), attempt))
    assert not set(calls[len(first):]) & set(first[:-1])  # the 6 logged checks are not run again
    again_calls = len(calls)
    again = dev.draw(order, VERIFIED_COUNTS, dev.checker(dev.CheckLog(path), attempt))
    assert len(calls) == again_calls  # a full log checks nothing
    assert (again.calibration, again.scored) == (resumed.calibration, resumed.scored)


class _Proc:
    def __init__(self, rc=0, stdout="", stderr=""):
        self.returncode, self.stdout, self.stderr = rc, stdout, stderr


DIGEST = "sha256:" + "ab" * 32


MISSING = ("Error response from daemon: manifest for swebench/sweb.eval.x86_64.dj_1776_dj-1:latest "
           "not found: manifest unknown: manifest unknown")
DENIED = ("Error response from daemon: pull access denied for swebench/x, repository does not exist "
          "or may require 'docker login'")
NO_SPACE = ("failed to register layer: write /var/lib/docker/overlay2/abc/diff/usr/lib/x.so: "
            "no space left on device")
NO_DAEMON = "Cannot connect to the Docker daemon at unix:///var/run/docker.sock. Is the docker daemon running?"
PLATFORM = "no matching manifest for linux/amd64 in the manifest list entries"
GB = 10**9


class _Usage:
    def __init__(self, free):
        self.free = free


def _disk(free_gb=400, seen=None):
    def disk_usage(path):
        if seen is not None:
            seen.append(path)
        return _Usage(free_gb * GB)
    return disk_usage


def _docker(pull_rc=0, digests=None, pull_err=MISSING, pull_timeout=False, info=(0, "/var/lib/docker")):
    def docker(args, env, timeout):
        if args[0] == "info":
            return _Proc(info[0], info[1], "daemon down" if info[0] else "")
        if args[0] == "pull":
            if pull_timeout:
                raise subprocess.TimeoutExpired(["docker", *args], timeout)
            return _Proc(pull_rc, stderr=pull_err if pull_rc else "")
        return _Proc(0, json.dumps(digests if digests is not None else [f"swebench/x@{DIGEST}"]))
    return docker


def _harness(report=None, timeout=False, seen=None):
    def run(cmd, **kw):
        if seen is not None:
            pred = Path(cmd[cmd.index("--predictions_path") + 1])
            seen.update(cmd=cmd, kw=kw, pred=pred, pred_text=pred.read_text())
        if timeout:
            raise subprocess.TimeoutExpired(cmd, kw["timeout"])
        run_id = cmd[cmd.index("--run_id") + 1]
        if report is not None:
            d = Path(kw["cwd"]) / "logs" / "run_evaluation" / run_id / "agent" / "dj__dj-1"
            d.mkdir(parents=True)
            (d / "report.json").write_text(json.dumps({"dj__dj-1": {"resolved": report}}))
        return _Proc(0)
    return run


SAMPLE = {"instance_id": "dj__dj-1", "patch": "diff --git a/x b/x\nGOLD\n"}


@pytest.mark.parametrize("kw,outcome", [
    (dict(run=_harness(True)), dev.PASSED),
    (dict(run=_harness(False)), dev.GOLD_FAILED),
    (dict(run=_harness(timeout=True)), dev.HARNESS_ERROR),
    (dict(run=_harness(None)), dev.HARNESS_ERROR),
    # Each marker means the image does not exist for this host: final.
    (dict(run=_harness(True), docker=_docker(pull_rc=1)), dev.IMAGE_UNAVAILABLE),
    (dict(run=_harness(True), docker=_docker(pull_rc=1, pull_err=DENIED)), dev.IMAGE_UNAVAILABLE),
    (dict(run=_harness(True), docker=_docker(pull_rc=1, pull_err=PLATFORM)), dev.IMAGE_UNAVAILABLE),
    (dict(run=_harness(True), docker=_docker(pull_rc=1, pull_err=MISSING.upper())), dev.IMAGE_UNAVAILABLE),
])
def test_gold_check_outcome_mapping(tmp_path, kw, outcome):
    snap = tmp_path / "snap.json"
    snap.write_text("[]")
    kw.setdefault("docker", _docker())
    a = dev.gold_check(SAMPLE, snapshot_file=str(snap), attempt=1, disk_usage=_disk(), **kw)
    assert a.outcome == outcome
    if outcome in (dev.PASSED, dev.GOLD_FAILED):
        assert a.image_digest == DIGEST
    if outcome == dev.IMAGE_UNAVAILABLE:
        assert a.image_digest is None and a.reason.lower().startswith("docker pull: ")


@pytest.mark.parametrize("kw,says", [
    (dict(docker=_docker(pull_rc=1, pull_err=NO_SPACE)), "no space left on device"),
    (dict(docker=_docker(pull_rc=1, pull_err=NO_DAEMON)), "Cannot connect to the Docker daemon"),
    (dict(docker=_docker(pull_timeout=True)), "exceeded 1800s"),
    (dict(docker=_docker(digests=[])), "no swebench/ RepoDigests"),
    (dict(docker=_docker(info=(1, ""))), "docker info failed"),
    (dict(disk_usage=_disk(free_gb=19.9)), "below 20 GB"),
])
def test_host_trouble_before_the_harness_stops_instead_of_an_outcome(tmp_path, kw, says):
    snap = tmp_path / "snap.json"
    snap.write_text("[]")
    kw.setdefault("docker", _docker())
    kw.setdefault("disk_usage", _disk())
    ran = []
    with pytest.raises(dev.HostTrouble, match=says):
        dev.gold_check(SAMPLE, snapshot_file=str(snap), attempt=1, run=lambda *a, **k: ran.append(a), **kw)
    assert ran == []  # the harness never ran


def test_the_disk_check_reads_dockers_root_and_can_be_skipped(tmp_path):
    snap = tmp_path / "snap.json"
    snap.write_text("[]")
    seen = []
    a = dev.gold_check(SAMPLE, snapshot_file=str(snap), attempt=1, run=_harness(True),
                       docker=_docker(), disk_usage=_disk(seen=seen))
    assert a.outcome == dev.PASSED and seen == ["/var/lib/docker"]
    a = dev.gold_check(SAMPLE, snapshot_file=str(snap), attempt=1, run=_harness(True),
                       docker=_docker(info=(1, "")), disk_usage=_disk(free_gb=0), enforce_disk=False)
    assert a.outcome == dev.PASSED  # a remote daemon: no local disk to read


@pytest.mark.parametrize("host,enforced", [
    (None, True), ("unix:///var/run/docker.sock", True), ("tcp://localhost:2375", True),
    ("tcp://127.0.0.1:2376", True), ("ssh://user@gpu-box", False), ("tcp://10.0.0.7:2375", False),
])
def test_disk_check_runs_only_for_a_daemon_on_this_machine(host, enforced):
    assert dev.disk_check_enforced(host) is enforced


def test_gold_check_uses_the_evaluate_call_path_and_deletes_the_patch(tmp_path):
    snap = tmp_path / "snap.json"
    snap.write_text("[]")
    seen = {}
    dev.gold_check(SAMPLE, snapshot_file=str(snap), attempt=2, run=_harness(True, seen=seen),
                   docker=_docker(), disk_usage=_disk())
    cmd = seen["cmd"]
    assert cmd[cmd.index("--dataset_name") + 1] == str(snap)
    assert cmd[cmd.index("--run_id") + 1] == "falcon_dev_gold_dj__dj-1_2"
    assert cmd[cmd.index("--timeout") + 1] == "900" and seen["kw"]["timeout"] == 1800
    assert cmd[cmd.index("--namespace") + 1] == "swebench"
    assert cmd[cmd.index("--force_rebuild") + 1] == "False"
    assert json.loads(seen["pred_text"])["model_patch"] == SAMPLE["patch"]
    assert not seen["pred"].exists()  # the temporary predictions file is gone


# ── AC-66 manifest ───────────────────────────────────────────────────────
def test_same_outcomes_same_lists_write_once_and_digest_detects_edits(tmp_path):
    order = _pool({r: 40 for r in VERIFIED_COUNTS})
    check, _ = _scripted({order["django/django"][3]: dev.GOLD_FAILED})
    a = dev.draw(order, VERIFIED_COUNTS, check)
    b = dev.draw(order, VERIFIED_COUNTS, _scripted({order["django/django"][3]: dev.GOLD_FAILED})[0])
    assert (a.calibration, a.scored) == (b.calibration, b.scored)
    m = dev.build_manifest(sources={"arch": "x86_64"}, verified_counts=VERIFIED_COUNTS,
                           exclusions=dev.Exclusions(), result=a, created_at="2026-12-15T00:00:00+00:00")
    out = tmp_path / "dev_tasks.json"
    dev.write_manifest(out, m)
    with pytest.raises(FileExistsError):
        dev.write_manifest(out, m)
    stored = json.loads(out.read_text())
    assert dev.manifest_digest(stored) == stored["digest"]
    assert dev.manifest_digest(dict(stored, created_at="later")) == stored["digest"]
    stored["scored"][0]["id"] = "other"
    assert dev.manifest_digest(stored) != m["digest"]
    for repo, members in a.candidates.items():
        assert [c["id"] for c in members] == order[repo][:len(members)]
    assert "gold" not in out.read_text().lower().replace("gold_failed", "")


# ── AC-67 ────────────────────────────────────────────────────────────────
def test_adapter_loads_a_snapshot_file_and_pins_the_image(tmp_path, monkeypatch):
    snap = tmp_path / "swe_bench_test_rev.json"
    snap.write_text(json.dumps([dict(_task("dj__dj-1"), base_commit="c")]))
    monkeypatch.chdir(tmp_path)
    ev = SWEBenchEvaluator(dataset=snap.name, image_digest=DIGEST)
    assert ev.dataset == str(snap)  # absolute: the harness runs in a temporary cwd
    [s] = ev.get_samples()
    assert s.id == "dj__dj-1" and s.metadata["patch"] == "gold dj__dj-1"
    assert "gold" not in s.instruction
    assert _get_image_name("dj__dj-1", DIGEST).endswith(f"sweb.eval.x86_64.dj_1776_dj-1@{DIGEST}")
    assert _get_image_name("dj__dj-1").endswith(":latest")
    with pytest.raises(ValueError):
        SWEBenchEvaluator(dataset=str(snap), image_digest="latest")
    with pytest.raises(FileNotFoundError):
        SWEBenchEvaluator(dataset=str(tmp_path / "missing.json"))


async def test_adapter_starts_the_container_by_digest(tmp_path, monkeypatch):
    import asyncio

    from eval_pipeline.benchmarks import swe_bench

    snap = tmp_path / "s.json"
    snap.write_text(json.dumps([_task("dj__dj-1")]))
    ran = []

    class P:
        returncode = 0

        async def communicate(self):
            # Every inspect answers one image ID, so setup's pin tag check
            # (spec 0011, AC-82) passes.
            return b"sha256:" + b"1" * 64, b""

    async def fake_exec(*args, **kw):
        ran.append(args)
        return P()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(swe_bench, "_get_arch", lambda: "x86_64")
    ev = SWEBenchEvaluator(dataset=str(snap), image_digest=DIGEST)
    [s] = ev.get_samples()
    await ev.setup_container(s)
    run = next(a for a in ran if a[:2] == ("docker", "run"))
    assert f"swebench/sweb.eval.x86_64.dj_1776_dj-1@{DIGEST}" in run


def test_host_trouble_logs_nothing_and_the_next_run_checks_the_task_again(tmp_path):
    snap = tmp_path / "snap.json"
    snap.write_text("[]")
    pulls = iter([NO_SPACE, None])

    def docker(args, env, timeout):
        if args[0] == "info":
            return _Proc(0, "/var/lib/docker")
        if args[0] == "pull":
            err = next(pulls)
            return _Proc(1 if err else 0, stderr=err or "")
        return _Proc(0, json.dumps([f"swebench/x@{DIGEST}"]))

    path = tmp_path / "x.checks.jsonl"

    def attempt(iid, n):
        return dev.gold_check(SAMPLE, snapshot_file=str(snap), attempt=n, run=_harness(True),
                              docker=docker, disk_usage=_disk())

    with pytest.raises(dev.HostTrouble):
        dev.checker(dev.CheckLog(path), attempt)("dj__dj-1")
    assert not path.exists() or path.read_text() == ""  # no log line for host trouble
    rec = dev.checker(dev.CheckLog(path), attempt)("dj__dj-1")  # the rerun, host fixed
    assert (rec["outcome"], rec["attempts"]) == (dev.PASSED, 1)


def test_log_entries_are_reused_as_recorded(tmp_path):
    path = tmp_path / "x.checks.jsonl"
    path.write_text(json.dumps({"id": "a__a-1", "attempt": 1, "outcome": dev.IMAGE_UNAVAILABLE,
                                "image_digest": None, "reason": "docker pull: old rule text",
                                "seconds": 1.0, "at": 0.0}) + "\n")

    def attempt(iid, n):
        raise AssertionError("a logged task must not be checked again")

    assert dev.checker(dev.CheckLog(path), attempt)("a__a-1")["outcome"] == dev.IMAGE_UNAVAILABLE


def test_prepare_script_stops_on_host_trouble_without_writing(tmp_path, monkeypatch, capsys):
    import importlib.util
    import platform

    spec = importlib.util.spec_from_file_location(
        "prepare_falcon_dev_tasks", Path(__file__).resolve().parents[1] / "scripts" / "prepare_falcon_dev_tasks.py")
    prep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prep)
    dev_pool = [_task(f"django__django-{i}", repo="django/django") for i in range(3)]
    verified = [_task("django__django-v", repo="django/django")]
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(prep, "_revision", lambda name: "rev")
    monkeypatch.setattr(prep, "_load", lambda name, rev: dev_pool if name == prep.DEV_DATASET else verified)
    monkeypatch.setattr(prep, "SNAPSHOT_DIR", tmp_path)

    def trouble(*a, **k):
        raise dev.HostTrouble("docker pull of x failed: no space left on device")

    monkeypatch.setattr(prep.dev, "gold_check", trouble)
    out = tmp_path / "dev_tasks.json"
    assert prep.main(["--out", str(out)]) == 2
    assert "host trouble" in capsys.readouterr().err
    assert not out.exists() and not dev.blocked_path(out).exists()
    log = dev.check_log_path(out)
    assert not log.exists() or log.read_text() == ""
