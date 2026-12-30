"""FALCON related test check (spec 0008, AC-38 to AC-48, AC-50 to AC-54).

Pure parts first, on output captured from the conan, Django 17087, and sympy
24213 images. Then scripted episodes without Docker, then the recorded
patches replayed in real containers.
"""

from __future__ import annotations

import json
import re
import subprocess
import time
import uuid
from pathlib import Path

import pytest

from eval_pipeline.agents.runtime.falcon import (
    FalconLimits,
    RoundAllowance,
    RoundTrigger,
    ValidationEvent,
    parse_workspace_tar,
)
from eval_pipeline.agents.runtime import falcon_related as fr
from eval_pipeline.agents.runtime.falcon_related import FileRun
from test_falcon_gate import tar_of
from test_falcon_round import Script, done, obs
from test_falcon_sandbox import _assert_clean, _docker, _prepared, capture_tmp  # noqa: F401

FIXTURES = Path(__file__).parent / "fixtures" / "falcon_related"


def ws(files):
    return parse_workspace_tar(tar_of({k: v.encode() for k, v in files.items()}))


# ── Choosing the files (AC-39, AC-40) ────────────────────────────────────
def select(initial, edits, runner="pytest"):
    before = ws({**initial, **edits})
    first = ws(initial)
    return fr.select_files(first, before, fr.CountedFiles(first).changed(before), runner)


def test_ranks_follow_the_table():
    initial = {
        "src/pkg/core/mod.py": "x = 1\n",
        "checks/test_edited.py": "",
        "checks/mod_test.py": "",
        "checks/test_direct.py": "import pkg.core.mod\n",
        "checks/test_paren.py": "from pkg.core import (\n    other,\n    mod,\n)\n",
        "checks/test_package.py": "from pkg.core import other\n",
        "checks/test_unrelated.py": "from pkg import core2\n",
        "src/pkg/tests/test_near.py": "",
        "src/pkg/deep/tests/test_far.py": "",
        "checks/helper.py": "import pkg.core.mod\n",
    }
    got = dict(select(initial, {"src/pkg/core/mod.py": "x = 2\n", "checks/test_edited.py": "y = 1\n",
                                "checks/test_mod.py": "added by the agent\n"}))
    assert got == {"checks/test_edited.py": 0, "checks/mod_test.py": 1, "checks/test_direct.py": 2,
                   "checks/test_paren.py": 2, "checks/test_package.py": 3, "src/pkg/tests/test_near.py": 4}


def test_top_level_package_and_folder_do_not_match_everything():
    initial = {"pkg/mod.py": "1", "tests/test_a.py": "from pkg import other\n", "tests/test_b.py": ""}
    assert select(initial, {"pkg/mod.py": "2"}) == []


def test_order_within_a_rank_is_shared_words_then_size_then_path():
    initial = {"a/b/mod.py": "1", "t/test_z.py": "import a.b.mod\n", "t/test_y.py": "import a.b.mod\n",
               "t/test_big.py": "import a.b.mod\n# long\n", "a/b/test_far.py": "import a.b.mod\n# longer\n"}
    got = [p for p, _ in select(initial, {"a/b/mod.py": "2"})]
    assert got == ["a/b/test_far.py", "t/test_y.py", "t/test_z.py", "t/test_big.py"]


def test_django_files_come_from_tests_and_runner_is_detected():
    initial = {"tests/runtests.py": "", "bin/test": "", "django/db/q.py": "1",
               "tests/q/tests.py": "from django.db.q import Q\n", "other/test_q.py": ""}
    assert fr.detect_runner(ws(initial)) == "django"
    assert select(initial, {"django/db/q.py": "2"}, "django") == [("tests/q/tests.py", 2)]
    assert fr.detect_runner(ws({"bin/test": ""})) == "sympy" and fr.detect_runner(ws({"a.py": ""})) == "pytest"


# ── Which files count (AC-39, AC-51) ─────────────────────────────────────
SOURCES = {"setup.py": "", "setup.cfg": "a", "pkg/mod.py": "x = 1\n", "pkg/data.txt": "a", "docs/a.rst": "a",
           "pkg/tests/test_mod.py": "", "pkg/tests/helper.py": "a"}


@pytest.mark.parametrize("edits,counts", [
    ({"setup.cfg": "b"}, True), ({"pkg/data.txt": None}, True), ({"pkg/mod.py": None}, True),
    ({"pkg/new.py": ""}, True), ({"pkg/deep/er/new.py": ""}, True),
    ({"debug.py": ""}, False), ({"scratch/new.py": ""}, False), ({"docs/new.py": ""}, False),
    ({"pkg/mod.py.bak": ""}, False), ({"pkg/new.txt": ""}, False),
    ({"pkg/tests/test_mod.py": "b"}, False), ({"pkg/tests/helper.py": "b"}, False), ({"pkg/test_new.py": ""}, False),
])
def test_files_that_count(edits, counts):
    counted = fr.CountedFiles(ws(SOURCES))
    now = ws({k: v for k, v in {**SOURCES, **edits}.items() if v is not None})
    assert (counted.fingerprint(now) != counted.initial_fingerprint) is counts


def test_scratch_files_do_not_change_the_choice():
    initial = {**SOURCES, "checks/test_mod.py": "", "checks/test_debug.py": "", "checks/test_x.py": "import pkg.mod\n"}
    edit = {"pkg/mod.py": "x = 2\n"}
    scratch = {"debug.py": "", "test_issue.py": "", "pkg/mod.py.bak": ""}
    assert select(initial, {**edit, **scratch}) == select(initial, edit) != []
    counted, now = fr.CountedFiles(ws(initial)), ws({**initial, **edit, **scratch, "pkg/tests/test_mod.py": "b",
                                                     "pkg/tests/new_helper.py": ""})
    assert counted.changed(now) == ["pkg/mod.py", "pkg/tests/test_mod.py"]
    assert counted.ignored(now) == ["debug.py", "pkg/tests/new_helper.py"]


def test_commands():
    assert fr.file_command("django", "tests/q/tests.py") == "python tests/runtests.py --parallel 1 q.tests"
    assert fr.file_command("sympy", "a/tests/test_b.py") == "python bin/test -C --seed 0 a/tests/test_b.py"
    assert fr.file_command("pytest", "a b/test_c.py").endswith("-p no:cacheprovider 'a b/test_c.py'")


# ── File results on real output (AC-40) ──────────────────────────────────
CONAN = "test/unittests/client/build/cpp_std_flags_test.py"
UNITS = "sympy/physics/units/tests/test_unitsystem.py"
DATES = "tests/utils_tests/test_dateparse.py"


def real(name, path, **kw):
    [file] = FIXTURES.glob(f"{name}_exit*.txt")
    args = dict(exit_status=int(file.stem[-1]), ms=100, limit_ms=10000, output=file.read_text(), cut=False)
    return fr.interpret(name.split("_")[0], path, **{**args, **kw})


@pytest.mark.parametrize("name,path,result,ids", [
    ("pytest_failed", CONAN, "failed", [f"{CONAN}::CompilerFlagsTest::test_clang_cppstd_flags",
                                         f"{CONAN}::CompilerFlagsTest::test_intel_cppstd_flag"]),
    ("pytest_import_failed", "test/unittests/client/build/zz_test.py", "import_failed",
     ["test/unittests/client/build/zz_test.py::import"]),
    ("django_passed", DATES, "passed", []),
    ("django_failed", DATES, "failed", ["utils_tests.test_dateparse.Z.test_e",
                                         "utils_tests.test_dateparse.Z.test_zz"]),
    ("django_import_failed", DATES, "import_failed", [f"{DATES}::import"]),
    ("sympy_passed", UNITS, "passed", []),
    ("sympy_failed", UNITS, "failed", [f"{UNITS}:test_yy", f"{UNITS}:test_zz"]),
    ("sympy_import_failed", UNITS, "import_failed", [f"{UNITS}::import"]),
    ("sympy_skipped", UNITS, "unknown", []),
])
def test_real_output_is_recognized(name, path, result, ids):
    run = real(name, path)
    assert (run.result, run.failing_ids) == (result, ids)


def test_results_that_never_count_as_failures():
    def run(code, out, ms=100, runner="pytest"):
        return fr.interpret(runner, "t/test_a.py", exit_status=code, ms=ms, limit_ms=1000, output=out, cut=False).result
    assert run(124, "") == "timeout" and run(137, "", ms=2000) == "timeout" and run(137, "") == "unknown"
    assert run(1, "garbage") == "unknown" and run(1, "1 failed in 0.1s") == "unknown"
    assert run(0, "3 skipped in 0.1s") == "unknown" and run(5, "no tests ran in 0.1s") == "unknown"
    assert run(0, "Ran 2 tests in 0.1s\n\nOK (skipped=2)\n", runner="django") == "unknown"
    assert run(0, "Ran 3 tests in 0.1s\n\nOK (skipped=2)\n", runner="django") == "passed"
    # A failing test that prints another pytest run is not an import failure.
    quoted = "E   ___ ERROR collecting test_x.py ___\nFAILED t/test_a.py::test_q\n1 failed in 0.1s"
    assert run(1, quoted) != "import_failed"


def test_sympy_title_wider_than_the_line_is_read():
    out = ("_" * 80 + "\n sympy/a/very/long/path/that/fills/the/line/tests/test_x.py:test_" + "n" * 40 + " \n"
           "Traceback\n===== tests finished: 1 passed, 1 failed, in 0.1 seconds =====\n")
    assert fr.interpret("sympy", "p", exit_status=1, ms=1, limit_ms=9, output=out, cut=False).failing_ids \
        == ["sympy/a/very/long/path/that/fills/the/line/tests/test_x.py:test_" + "n" * 40]


# ── New failures (AC-42) ─────────────────────────────────────────────────
def test_new_failure_rules():
    def new(patch_ids, original, source=None, runner="pytest", result="failed"):
        return fr.new_failures(FileRun("t.py", result, failing_ids=patch_ids), original, runner=runner,
                               original_source=source)
    ok, a, b = FileRun("t.py", "passed"), "t.py::T::test_a[x-1]", "t.py::test_b"
    assert new([a, b], ok) == [a, b]
    assert new([a, b], FileRun("t.py", "failed", failing_ids=[b])) == [a]
    for result in ("import_failed", "timeout", "not_run", "unknown"):
        assert new([a], FileRun("t.py", result)) == []
    assert new([a], None) == [] and new([a], FileRun("t.py", "passed", cut=True)) == []
    # The agent changed the file: only tests it already had count.
    source = "class T:\n    def test_a(self): pass\n"
    assert new([a, b, "t.py::U::test_a"], ok, source) == [a]
    assert new(["t.py::import"], ok, source, result="import_failed") == ["t.py::import"]
    assert new(["m.T.test_a", "m.T.test_c"], ok, source, "django") == ["m.T.test_a"]
    assert new(["t.py:test_b"], ok, "def test_b():\n", "sympy") == ["t.py:test_b"]


# ── The batch script, run for real (AC-41) ───────────────────────────────
def batch(tmp_path, monkeypatch, commands, *, clock=4000, file_ms=1000, hold=True):
    monkeypatch.setattr(fr, "file_command", lambda _r, p: f"bash -c '{commands[int(p)]}'")
    paths = [str(i) for i in range(len(commands))]
    script = fr.batch_script("pytest", paths, token="tok", clock_ms=clock, file_ms=file_ms, hold=hold,
                             out=str(tmp_path / "out"))
    t0 = time.monotonic()
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True)
    runs, left = fr.parse_batch(r.stdout, token="tok", runner="pytest", paths=paths)
    return runs, left, time.monotonic() - t0


PASS, FAIL = "echo 1 passed in 0.1s", "echo FAILED x::t; echo 1 failed in 0.1s; exit 1"


def test_batch_records_every_file(tmp_path, monkeypatch):
    runs, left, _ = batch(tmp_path, monkeypatch, [
        PASS, FAIL, "echo $PYTHONHASHSEED; sleep 9", "yes | head -c 100000; printf \"\\n2 passed in 0.1s\""])
    assert [r.result for r in runs] == ["passed", "failed", "timeout", "passed"]
    assert [r.cut for r in runs] == [False, False, False, True]
    assert runs[2].output.strip() == "0" and 2000 < left < 3000


def test_clock_holds_back_failed_time_and_is_never_passed(tmp_path, monkeypatch):
    slow_fail = "sleep 0.8; " + FAIL
    runs, left, seconds = batch(tmp_path, monkeypatch, [slow_fail, "sleep 9", "sleep 9", PASS], clock=4000)
    # 4.0 → 0.8 used and 0.8 held leaves 2.4 → a 1 s timeout leaves 1.4, half of it is under a second.
    assert [r.result for r in runs] == ["failed", "timeout", "not_run", "not_run"]
    assert 1900 < left < 2300 and seconds < 4
    again, _, _ = batch(tmp_path, monkeypatch, [slow_fail], clock=left, hold=False)
    assert again[0].result == "failed"


def test_unfinished_output_is_unknown():
    runs, left = fr.parse_batch("\ntok begin 0\nhalf", token="tok", runner="pytest", paths=["a", "b"])
    assert [r.result for r in runs] == ["unknown", "not_run"] and left is None


# ── The message (AC-45) ──────────────────────────────────────────────────
@pytest.mark.parametrize("name,path,index,has,lacks", [
    ("pytest_failed", CONAN, 0, "UnboundLocalError", "NameError"),
    ("pytest_failed", CONAN, 1, "NameError", "short test summary"),
    ("pytest_import_failed", "test/unittests/client/build/zz_test.py", 0, "nope_x", "short test summary"),
    ("django_failed", DATES, 0, "ValueError: 3", "AssertionError"),
    ("django_failed", DATES, 1, "1 != 9", "2 != 9"),
    ("django_import_failed", DATES, 0, "nope_x", "Ran 1 test"),
    ("sympy_failed", UNITS, 0, "ValueError: 3", "AssertionError"),
    ("sympy_failed", UNITS, 1, "AssertionError", "tests finished"),
    ("sympy_import_failed", UNITS, 0, "nope_x", "tests finished"),
])
def test_failure_block_is_one_tests_output(name, path, index, has, lacks):
    run = real(name, path)
    block = fr.failure_block(name.split("_")[0], run, run.failing_ids[index])
    assert has in block and lacks not in block


def test_message_fits_the_cap_and_shrinks_the_excerpt_first():
    ids = [f"t/test_a.py::test_{i}" for i in range(12)]
    text = fr.render_message(ids, command="cmd", block="é" * 3000, cap_bytes=2048)
    lines = text.splitlines()
    assert lines[0].startswith("related_tests: 12 existing test(s) fail") and lines[11] == "and 2 more"
    assert lines[12] == "command: cmd" and len(lines[13].encode()) == 800 and lines[-1] == fr.OUTDATED_NOTE
    long = [f"t/{'n' * 150}_{i}" for i in range(12)]
    text = fr.render_message(long, command="cmd", block="e" * 3000, cap_bytes=2048)
    assert len(text.encode()) <= 2048 and long[9] in text and "\neee" in text
    huge = fr.render_message(["n" * 5000], command="cmd", block="e" * 3000, cap_bytes=2048)
    assert len(huge.encode()) <= 2048 and "and 1 more" in huge and fr.OUTDATED_NOTE in huge


# ── Round allowance (AC-43) ──────────────────────────────────────────────
def test_later_related_round_needs_a_test_no_earlier_round_had():
    allow = RoundAllowance("initial", 3)

    def decide(fp, source, ids):
        ev = ValidationEvent("v", "e", None, "c", "", "pytest", None, status="completed", repair_fingerprint=fp,
                             candidate_stable=True, clone_source_stable=True)
        return allow.decide(ev, RoundTrigger(source, "pytest", "c", "", "", 1, {"status": "failed"}, tuple(ids)))
    assert decide("p1", "validation", ["a", "b"]).eligible
    assert decide("p2", "related_tests", ["a"]).reason == "no_new_failing_test"
    assert allow.reserved == ["p1"]
    assert decide("p3", "related_tests", ["b", "c"]).eligible
    assert decide("p4", "related_tests", ["a", "c"]).reason == "no_new_failing_test"  # across rounds
    assert decide("p5", "validation", ["a"]).eligible


# ── Scripted episodes ────────────────────────────────────────────────────
TEST_A, TEST_B = "pkg/tests/test_a.py", "pkg/tests/test_b.py"
BASE = {"pkg/a.py": "x = 1\n", TEST_A: "def test_one(): pass\n", TEST_B: "def test_two(): pass\n"}
GRAPH = {
    "decision": "graph",
    "hypotheses": [{"id": "h1", "explanation": "one", "predictions": {"p1": "yes"}},
                   {"id": "h2", "explanation": "two", "predictions": {"p1": "no"}}],
    "root": ["p1"],
    "probes": [{"id": "p1", "command": "echo FALCON_OBSERVATION=", "cost_family": "inspection",
                "labels": ["yes", "no"], "branches": {"yes": [], "no": []}}],
}


def tree(**edits):
    return tar_of({k: v.encode() for k, v in {**BASE, **{k.replace("__", "/") + ".py": v for k, v in edits.items()}}.items()})


def fails(*tests):
    return "".join(f"FAILED {t}\n" for t in tests) + f"{len(tests)} failed in 0.1s", 1


class Related(Script):
    """``Script`` with a passing agent command and scripted test files.
    ``patch``, ``original``, and ``repro`` map a path to ``(output, exit)``
    or ``(output, exit, cut)``; other files pass."""

    def __init__(self, tmp_path, *, mode="falcon_graph", patch=None, original=None, repro=None,
                 initial=None, verdict=("fine\n", 0), **kw):
        super().__init__(tmp_path, mode=mode, graph=GRAPH, probe_out={"echo FALCON_OBSERVATION=": (obs("no"), 0)}, **kw)
        self.sides = {"related_tests": patch or {}, "related_baseline": original or {}, "reproduction": repro}
        self.status, self.after, self.verdict, self.limit_ms = {}, None, verdict, {}
        self.current = tree(pkg__a="x = 2\n")
        self.st.initial = parse_workspace_tar(initial or tree())
        self.st.allowance = RoundAllowance(self.st.initial.repair_fingerprint)
        sb, inner = self.st.sandbox, self.st.sandbox.run_isolated

        async def run_isolated(snapshot, **k):
            purpose = k["purpose"]
            token = re.search(r"(falcon-[0-9a-f]{32}) begin", k["command"])
            if purpose == "validation":
                res = await inner(snapshot, **k)
                out = done(res.op_id, *self.verdict)
                out.workspace_tar = self.clone_after or self.current
                return out
            if not token:
                return await inner(snapshot, **k)
            e = sb.ledger.reserve("container", purpose)
            e.state = "removed"
            self.calls.append((purpose, k))
            answers = self.sides[purpose]
            if answers is None:
                answers = self.sides["related_tests"]
            text = ""
            for i, path in re.findall(r"^__fr_run (\d+) .* (\S+)$", k["command"], re.M):
                body, code, *cut = answers.get(path, ("1 passed in 0.1s", 0))
                limit = self.limit_ms.get(path, 10000)
                text += f"\n{token[1]} begin {i}\n{body}\n{token[1]} end {i} {code} 500 {limit} {int(bool(cut))}\n"
            res = done(e.op_id, text + f"\n{token[1]} left 20000\n", 0, self.status.get(purpose, "completed"))
            res.workspace_tar = self.after or tree()
            return res

        async def original_snapshot():
            return "original"

        self.clone_after = None
        sb.run_isolated, sb.original_snapshot = run_isolated, original_snapshot

    def purposes(self):
        return [p for p, _ in self.calls]

    def last(self):
        return self.st.validations[-1]


ONE, TWO = f"{TEST_A}::test_one", f"{TEST_B}::test_two"


async def test_new_failure_opens_a_round_and_is_shown(tmp_path):
    s = Related(tmp_path, patch={TEST_A: fails(ONE)})
    text = await s.validate()
    [rnd] = s.st.rounds
    check = s.last().related_check
    assert s.purposes() == ["validation", "related_tests", "related_baseline", "reproduction", "probe"]
    assert (check["status"], check["new_failures"], check["runner"]) == ("completed", [ONE], "pytest")
    assert [(f["path"], f["patch_result"], f["original_result"]) for f in check["files"]] == [
        (TEST_A, "failed", "passed"), (TEST_B, "passed", None)]
    assert (rnd.trigger_source, rnd.failing_ids, rnd.reproduced_ids) == ("related_tests", [ONE], [ONE])
    assert rnd.state == "completed" and s.last().trigger["eligible"] is True
    # The agent's own result stands, and the section sits before the evidence.
    assert "result: passed (reproduction" in text and s.last().classification["status"] == "passed"
    assert text.index("output:") < text.index("related_tests: 1 existing") < text.index("<falcon_evidence")
    # The round is about the related command, not the agent's.
    command = fr.file_command("pytest", TEST_A)
    assert "<failed_related_tests>" in s.context and f"command: {command}\n" in s.context
    assert "python r.py" not in s.context and f"{fr.OUTDATED_NOTE}\n</failed_related_tests>" in s.context
    assert s.probes()[0]["setup"] == ""
    saved = json.loads((tmp_path / "falcon.json").read_text())
    assert saved["schema_version"] == 10 and saved["rounds"][0]["trigger_source"] == "related_tests"
    cov = saved["coverage"]
    assert cov["rounds_by_trigger_source"] == {"related_tests": 1}
    assert cov["related_checks"]["completed"] == cov["related_checks"]["with_new_failures"] == 1


async def test_validation_arm_shows_the_tests_and_declines(tmp_path):
    s = Related(tmp_path, mode="falcon_validation", patch={TEST_A: fails(ONE)})
    text = await s.validate()
    [rnd] = s.st.rounds
    assert (rnd.state, rnd.trigger_source, rnd.failing_ids) == ("declined", "related_tests", [ONE])
    assert "related_tests: 1 existing" in text and s.generations == 0 and "reproduction" not in s.purposes()


@pytest.mark.parametrize("kw", [
    dict(patch={}), dict(limits=FalconLimits(related_check_seconds=0), patch={TEST_A: fails(ONE)}),
])
async def test_result_is_unchanged_without_new_failures_or_when_off(tmp_path, kw):
    s = Related(tmp_path, **kw)
    text = await s.validate()
    lines = [x for x in text.splitlines() if not x.startswith("elapsed_seconds")]
    assert lines == ["validation_id: ep-v1", "kind: reproduction",
                     "result: passed (reproduction: marker absent, exit 0)", "exit_status: 0", "output:",
                     "fine", "", "environment: python=/py"]
    assert s.st.rounds == [] and s.last().trigger["reason"] == "not_failed_passed"


@pytest.mark.parametrize("kw,status,after,original_error", [
    (dict(original={TEST_A: fails(ONE)}), {}, None, None),
    (dict(original={TEST_A: ("1 passed in 0.1s", 0, True)}), {}, None, None),
    (dict(original={TEST_A: ("", 124)}), {}, None, None),
    ({}, {}, tree(pkg__a="x = 9\n"), "baseline_mismatch"),
    ({}, {"related_baseline": "timeout"}, None, "original run timeout: None"),
])
async def test_untrusted_or_failing_original_gives_no_new_failure(tmp_path, kw, status, after, original_error):
    s = Related(tmp_path, patch={TEST_A: fails(ONE)}, **kw)
    s.status, s.after = status, after
    await s.validate()
    check = s.last().related_check
    assert (check["status"], check["new_failures"]) == ("completed", []) and s.st.rounds == []
    assert check["original_error"] == original_error
    if original_error:
        assert s.st.original_runs == {} and check["files"][0]["original_result"] is None


async def test_agents_own_new_test_is_not_an_existing_test(tmp_path):
    s = Related(tmp_path, patch={TEST_A: fails(ONE, f"{TEST_A}::test_mine")})
    s.current = tree(pkg__a="x = 2\n", pkg__tests__test_a="def test_one(): 1\ndef test_mine(): 0\n")
    await s.validate()
    assert s.last().related_check["new_failures"] == [ONE]


async def test_one_check_per_source_and_original_results_are_kept(tmp_path):
    s = Related(tmp_path, patch={TEST_A: fails(ONE)}, mode="falcon_validation")
    await s.validate()
    await s.validate()
    second = s.last().related_check
    assert (second["skip_reason"], second["matched_validation_id"]) == ("already_checked", "ep-v1")
    # Same failing test after another change: shown, but no second round.
    s.current = tree(pkg__a="x = 3\n")
    assert "related_tests: 1 existing" in await s.validate()
    assert s.last().trigger["reason"] == "no_new_failing_test" and len(s.st.rounds) == 1
    assert s.last().related_check["files"][0]["original_reused"] is True
    assert s.purposes().count("related_baseline") == 1
    # A different failing test opens one, and runs only its own file again.
    s.current, s.sides["related_tests"] = tree(pkg__a="x = 4\n"), {TEST_A: fails(ONE), TEST_B: fails(TWO)}
    await s.validate()
    assert [r.failing_ids for r in s.st.rounds] == [[ONE], [ONE, TWO]]
    assert TEST_A not in s.calls[-1][1]["command"] and TEST_B in s.calls[-1][1]["command"]


def files(**extra):
    """The edited tree plus other files, by path."""
    return tar_of({k: v.encode() for k, v in {**BASE, "pkg/a.py": "x = 2\n", **extra}.items()})


async def test_only_a_change_that_counts_causes_a_new_check(tmp_path):
    s = Related(tmp_path, mode="falcon_validation")

    async def skip(current):
        s.current = current
        await s.validate()
        rec = s.last().related_check
        assert rec["check_fingerprint"] == s.last().check_fingerprint is not None
        return rec["skip_reason"]
    assert await skip(files(**{"debug.py": "", "pkg/a.py.bak": ""})) is None
    assert s.last().related_check["ignored_files"] == ["debug.py"]
    assert s.last().related_check["changed_files"] == ["pkg/a.py"]
    for scratch in ({"pkg/a.py.bak": ""}, {"debug.py": ""}, {}, {"other.py": ""}):
        assert await skip(files(**scratch)) == "already_checked"
        assert s.last().related_check["matched_validation_id"] == "ep-v1"
    assert s.purposes().count("related_tests") == 1
    assert len({v.repair_fingerprint for v in s.st.validations}) == 5  # still changes for the gate and rounds
    for counted in ({"pkg/new.py": ""}, {"pkg/sub/new.py": ""}, {"pkg/a.py": "x = 3\n"}):
        assert await skip(files(**counted)) is None
    assert s.purposes().count("related_tests") == 4


async def test_reminder_after_a_cleanup_opens_no_round(tmp_path):
    s = Related(tmp_path, patch={TEST_A: fails(ONE)})
    s.current = files(**{"debug.py": ""})
    await s.validate()
    s.current = files()
    text = await s.validate()
    assert ("related_tests: ep-v1 reported 1 new failure(s) for this same source. The check was not run again."
            in text.splitlines())
    assert "existing test(s) fail" not in text and "<falcon_evidence" not in text and len(s.st.rounds) == 1
    check = s.last().related_check
    assert (check["status"], check["new_failures"]) == ("skipped", [])
    assert s.st.to_dict()["coverage"]["related_checks"]["with_new_failures"] == 1


async def test_no_reminder_after_a_clean_check(tmp_path):
    s = Related(tmp_path)
    await s.validate()
    assert "related_tests" not in await s.validate()
    assert s.last().related_check["skip_reason"] == "already_checked"


async def test_slow_files_are_left_out(tmp_path):
    s = Related(tmp_path, mode="falcon_validation", limits=FalconLimits(related_max_files=1),
                patch={TEST_A: ("", 124), TEST_B: ("", 124)})
    s.limit_ms = {TEST_B: 3000}
    seen = []
    for i in range(4):
        s.current = tree(pkg__a=f"x = {i + 2}\n")
        await s.validate()
        rec = s.last().related_check
        seen.append(([(f["path"], f["patch_limit"]) for f in rec["files"]], rec["slow_files"], rec["matched_count"],
                     rec["skip_reason"]))
    assert seen == [
        ([(TEST_A, 10.0)], [], 2, None),        # the full limit: left out from now on
        ([(TEST_B, 3.0)], [TEST_A], 2, None),   # cut short: one more try
        ([(TEST_B, 3.0)], [TEST_A], 2, None),
        ([], [TEST_A, TEST_B], 2, "only_slow_tests"),
    ]


@pytest.mark.parametrize("after,slow", [(None, [TEST_A]), (tree(pkg__a="x = 9\n"), [])])
async def test_timeout_on_the_original_counts_when_its_clone_is_trusted(tmp_path, after, slow):
    s = Related(tmp_path, patch={TEST_A: fails(ONE)}, original={TEST_A: ("", 124)})
    s.after = after
    await s.validate()
    s.current = tree(pkg__a="x = 3\n")
    await s.validate()
    assert s.last().related_check["slow_files"] == slow


async def test_failed_check_counts_no_timeouts(tmp_path):
    s = Related(tmp_path, patch={TEST_A: ("", 124)})
    s.status = {"related_tests": "timeout"}
    await s.validate()
    s.status = {}
    await s.validate()
    assert s.last().related_check["slow_files"] == [] and s.last().related_check["status"] == "completed"


async def test_flaky_test_declines_and_never_opens_another_round(tmp_path):
    s = Related(tmp_path, patch={TEST_A: fails(ONE)}, repro={})
    await s.validate()
    [rnd] = s.st.rounds
    assert (rnd.state, rnd.terminal_reason, rnd.reproduced_ids) == ("declined", "nonreproducible", [])
    assert rnd.failing_ids == [ONE] and s.probes() == []
    s.current = tree(pkg__a="x = 3\n")
    await s.validate()
    assert len(s.st.rounds) == 1 and s.last().trigger["reason"] == "no_new_failing_test"


async def test_reproduction_keeps_only_tests_that_fail_again(tmp_path):
    s = Related(tmp_path, patch={TEST_A: fails(ONE), TEST_B: fails(TWO)}, repro={TEST_B: fails(TWO)})
    await s.validate()
    assert s.st.rounds[0].reproduced_ids == [TWO] and s.st.rounds[0].state == "completed"


async def test_error_is_recorded_retried_and_changes_nothing_else(tmp_path):
    s = Related(tmp_path, patch={TEST_A: fails(ONE)})
    s.status = {"related_tests": "descendants"}
    text = await s.validate()
    ev = s.last()
    assert ev.related_check["status"] == "error" and "descendants" in ev.related_check["error"]
    assert ev.status == "completed" and "result: passed" in text and "related_tests:" not in text
    assert s.st.to_dict()["coverage"]["related_checks"]["errors"] == 1
    s.status = {}
    await s.validate()
    assert s.last().related_check["status"] == "completed"


async def test_skip_reasons(tmp_path, monkeypatch):
    async def reason(validate=None, **attrs):
        s = Related(tmp_path, **attrs.pop("kw", {}))
        for k, v in attrs.items():
            setattr(s, k, v)
        if "deadline" in attrs:
            s.st.deadline = time.monotonic() + attrs["deadline"]
        await (validate(s) if validate else s.validate())
        assert "related_tests" not in s.purposes()
        return s.last().related_check["skip_reason"]

    async def rejected(s):
        await s.runner._validate_patch("c", "x", "tox", "", None)

    assert await reason(rejected) == "validation_not_passed"
    assert await reason(verdict=("BUG\n", 1)) == "validation_not_passed"
    assert await reason(clone_after=tree(pkg__a="x = 7\n")) == "clone_source_changed"
    assert await reason(current=tree()) == "unchanged_source"
    assert await reason(current=tree(debug="x = 1\n")) == "unchanged_source"  # only a script at the root
    config = {k: v.encode() for k, v in BASE.items()}
    assert await reason(current=tar_of({**config, "setup.cfg": b"x"}),
                        kw={"initial": tar_of({**config, "setup.cfg": b"y"})}) == "no_python_change"
    assert await reason(current=tree(top="x = 1\n"), kw={"initial": tree(top="x = 0\n")}) == "no_related_tests"
    assert await reason(deadline=355) == "insufficient_time"
    assert await reason(rejected, kw={"limits": FalconLimits(related_check_seconds=0)}) == "disabled"


async def test_blocked_and_timed_out_validations_record_a_reason(tmp_path):
    from eval_pipeline.agents.execution.falcon_sandbox import FalconCaptureBlocked
    s = Related(tmp_path)

    async def blocked(*, timeout):
        raise FalconCaptureBlocked("busy")
    capture, s.st.sandbox.capture = s.st.sandbox.capture, blocked
    await s.validate()
    s.st.sandbox.capture = capture

    async def slow(_snap, **kw):
        e = s.st.sandbox.ledger.reserve("container", kw["purpose"])
        return done(e.op_id, "", None, "timeout")
    s.st.sandbox.run_isolated = slow
    await s.validate()
    assert [v.status for v in s.st.validations] == ["capture_blocked", "timeout"]
    assert [v.related_check["skip_reason"] for v in s.st.validations] == ["validation_not_passed"] * 2


async def test_hundreds_of_failures_stay_within_the_context(tmp_path):
    s = Related(tmp_path, patch={TEST_A: fails(*[f"{TEST_A}::test_{i}_{'x' * 80}" for i in range(400)])})
    await s.validate()
    assert "<failed_related_tests>" in s.context and s.st.rounds[0].context_omissions == []


# ── Recorded patches in real containers (AC-48) ──────────────────────────
CONAN_IMAGE = "starryzhang/sweb.eval.x86_64.conan-io_1776_conan-17092:latest"
SYMPY_IMAGE = "swebench/sweb.eval.x86_64.sympy_1776_sympy-24213:latest"


@pytest.fixture
def task_container(request):
    image = request.param
    if _docker("image", "inspect", image, check=False).returncode != 0:
        pytest.skip(f"{image} unavailable")
    name = f"falcon-test-related-{uuid.uuid4().hex[:8]}"
    _docker("run", "-d", "--name", name, "--network", "none", "-w", "/testbed", "--cpus", "4",
            "--memory", "16g", image, "sleep", "infinity")
    yield name
    _docker("rm", "-f", name, check=False)


GRAPH_REAL = {**GRAPH, "probes": [{**GRAPH["probes"][0], "command": f"echo '{obs('no').strip()}'"}]}


async def replay(container, tmp_path, patch, graph=None, extra="true"):
    runner = await _prepared(container, tmp_path, mode="falcon_graph" if graph else "falcon_validation")

    async def generate(rnd, _context, _timeout):
        rnd.generation = {"agent_id": "scripted", "seconds": 0.0, "error": None}
        return json.dumps(graph), None
    runner._generate = generate
    subprocess.run(["docker", "exec", "-i", container, "git", "-c", "safe.directory=*", "apply"],
                   input=(FIXTURES / patch).read_bytes(), check=True)
    _docker("exec", "-w", "/testbed", container, "sh", "-c", extra)
    out = await runner._validate_patch("c1", "true", "reproduction", "", "BUG")
    check = runner._falcon.validations[-1].related_check
    assert check["status"] == "completed" and check["original_error"] is None, check["error"]
    assert 0 < len(check["files"]) <= 10 and check["test_seconds"] <= 31 and check["total_seconds"] <= 120
    assert len(check["matched_files"]) == check["matched_count"]  # AC-55
    assert [f["path"] for f in check["files"]] == [
        f["path"] for f in check["matched_files"] if f["path"] not in check["slow_files"]][:10]
    _assert_clean(runner, container)
    print(json.dumps({k: v for k, v in check.items() if k not in ("output", "message")}, indent=1))
    return check, out, runner


@pytest.mark.parametrize("task_container", [CONAN_IMAGE], indirect=True)
@pytest.mark.parametrize("patch", ["conan_latest", "conan_earlier"])
async def test_real_wrong_conan_patches_are_caught(task_container, tmp_path, patch):
    check, out, _ = await replay(task_container, tmp_path, f"{patch}.patch")
    known = json.loads((FIXTURES / "known_failures.json").read_text())[patch]
    assert set(check["new_failures"]) & set(known)
    assert "related_tests: " in out and "result: passed" in out


@pytest.mark.parametrize("task_container", [CONAN_IMAGE], indirect=True)
async def test_real_round_opened_by_the_check(task_container, tmp_path):
    check, out, _ = await replay(task_container, tmp_path, "conan_earlier.patch", GRAPH_REAL)
    [rnd] = json.loads((tmp_path / "falcon" / "falcon.json").read_text())["rounds"]
    assert rnd["trigger_source"] == "related_tests" and rnd["reproduced_ids"] == check["new_failures"]
    assert rnd["state"] == "completed" and "<falcon_evidence" in out


@pytest.mark.parametrize("task_container", [SYMPY_IMAGE], indirect=True)
async def test_real_correct_sympy_patch_finds_nothing(task_container, tmp_path):
    check, out, _ = await replay(task_container, tmp_path, "sympy_latest.patch")
    assert check["new_failures"] == [] and "related_tests:" not in out


@pytest.mark.parametrize("task_container", [SYMPY_IMAGE], indirect=True)
async def test_real_sympy_scratch_files_cause_one_check(task_container, tmp_path):
    """The validated states of the first live sympy episode (AC-54)."""
    units = "sympy/physics/units/unitsystem.py"
    check, _, runner = await replay(
        task_container, tmp_path, "sympy_latest.patch",
        extra=f"cp {units} {units}.bak; echo 'print(1)' > debug_dims.py")
    assert check["ignored_files"] == ["debug_dims.py"] and check["changed_files"] == [units]

    async def validate(change):
        _docker("exec", "-w", "/testbed", task_container, "sh", "-c", change)
        await runner._validate_patch("c", "true", "reproduction", "", "BUG")
        return runner._falcon.validations[-1].related_check
    for change in ("rm debug_dims.py", f"rm {units}.bak", "echo 'print(2)' > debug_dims.py"):
        rec = await validate(change)
        assert (rec["skip_reason"], rec["matched_validation_id"]) == (
            "already_checked", runner._falcon.validations[0].validation_id)
    second = await validate(f"echo '# edited' >> {units}")
    assert second["status"] == "completed", second["error"]
    slow = [f["path"] for f in check["files"] if f["patch_result"] == "timeout" and f["patch_limit"] == 10.0]
    assert second["slow_files"] == slow and not set(slow) & {f["path"] for f in second["files"]}
    assert len(second["files"]) == min(10, second["matched_count"] - len(slow))
    print("slow:", slow, [(f["path"], f["patch_result"], f["patch_seconds"]) for f in second["files"]],
          check["total_seconds"], second["total_seconds"])
    _assert_clean(runner, task_container)


# ── Calibration report (AC-50) ───────────────────────────────────────────
P2P = {"success": ["t::a", "t::old"], "failure": []}


def _result(folder, task, passed, checks, *, schema=8, joules=None, mode="fixed", status=None, tests=None):
    folder.mkdir(exist_ok=True, parents=True)
    falcon = {"schema_version": schema, "mode": mode, "validations": [{"related_check": c} for c in checks],
              "initial": {"artifact": "initial_workspace.tar" if tests else None}}
    (folder / f"{task}_{mode}.json").write_text(json.dumps({
        "task_id": task, "passed": passed, "seed": 0,
        "eval_metadata": {"tests_status": status or {"PASS_TO_PASS": P2P, "FAIL_TO_PASS": {}}},
        "agent_raw_output": {"episode_energy_window": {"joules": joules}, "falcon": falcon}}))
    if tests:
        (folder / "falcon").mkdir(exist_ok=True)
        (folder / "falcon" / "initial_workspace.tar").write_bytes(tar_of({k: v.encode() for k, v in tests.items()}))


def _check(new=(), seconds=10.0, runner="pytest", files=(), matched=None):
    rec = {"status": "completed", "new_failures": list(new), "total_seconds": seconds, "runner": runner,
           "files": [{"path": f} for f in files]}
    if matched is not None:
        rec["matched_files"] = [{"path": f, "rank": 3} for f in matched]
    return rec


def test_report_counts(tmp_path, capsys):
    from analysis.falcon_related_report import load_episodes, main, summarize
    skipped = {"status": "skipped", "skip_reason": "unchanged_source", "new_failures": [], "total_seconds": 0.0}
    d = tmp_path / "logs"
    _result(d, "caught", False, [_check(["t::a"], 20.0)], joules=5000)
    _result(d, "missed", False, [skipped, _check()])
    _result(d, "alarm", True, [_check(), _check(["t::old"])])
    _result(d, "fixed", True, [_check(["t::a"]), _check()])
    _result(d, "silent", True, [])
    _result(d, "unscored", None, [_check(["t::a"])])
    _result(d, "old", True, [], schema=6)
    _result(d, "unlabelled", False, [_check(["t::a"])], status="not a dict")
    _result(d, "other_arm", True, [], mode="validation")
    (d / "falcon").mkdir()
    (d / "falcon" / "ep-r1_submission.json").write_text("{not json")  # the model's raw graph
    episodes, left_out = load_episodes([d])
    assert len(left_out) == 1 and "schema 6" in left_out[0]
    r = summarize([e for e in episodes if e["arm"] == "falcon_graph"])

    def pair(key):
        return r[key]["count"], r[key]["of"]
    assert pair("coverage") == (6, 7) and r["never_validated"] == ["silent"]
    assert pair("trigger_rate") == (5, 6) and pair("wrong_patches_caught") == (1, 2)
    assert r["unlabelled"] == ["unlabelled"]
    assert pair("false_alarms") == (1, 3) and r["false_alarms"]["tests"] == {"alarm": ["t::old (real)"]}
    assert pair("caught_then_fixed") == (1, 3) and r["not_scored"] == ["unscored"]
    assert r["skip_reasons"] == {"unchanged_source": 1}
    assert (r["cost"]["median_seconds"], r["cost"]["max_seconds"]) == (10.0, 20.0)
    assert r["cost"]["idle_joules_total"] == 90 * 121 and r["cost"]["episodes_with_measured_energy"] == 1
    assert main([str(d), "--json", str(tmp_path / "r.json")]) == 0
    text = capsys.readouterr().out
    assert "## falcon_validation (1 episodes)" in text and "False alarms, of resolved episodes: 1 of 3 (33%)" in text
    assert "t::old (real)" in text
    _result(tmp_path / "again", "caught", True, [])
    with pytest.raises(SystemExit, match="two results"):
        load_episodes([d, tmp_path / "again"])


def _arm(tmp_path, *results):
    from analysis.falcon_related_report import load_episodes, summarize
    d = tmp_path / "logs"
    for i, (checks, status, kw) in enumerate(results):
        _result(d / str(i), f"task{i}", False, checks, status=status, **kw)
    episodes, _ = load_episodes([d])
    return summarize(episodes)


def test_report_labels_and_catches(tmp_path):
    """Only a real new failure makes a catch (AC-50)."""
    status = {"PASS_TO_PASS": {"success": ["a.py::T::real[0x1f]"], "failure": []},
              "FAIL_TO_PASS": {"success": ["a.py::old"], "failure": []}}
    r = _arm(tmp_path,
             ([_check(["a.py::T::real[0x2a]"])], status, {}),     # address in params, after _stable_id
             ([_check(["a.py::old"])], status, {}),
             ([_check(["b.py::new"])], status, {}),
             ([_check(["a.py::old", "b.py::new"])], status, {}),
             ([_check(["a.py::import"])], status, {}))             # a file with a P2P test
    assert r["wrong_patches_caught"]["tasks"] == ["task0", "task4"]
    assert r["found_only_outdated"]["tasks"] == ["task1"] and r["found_only_unscored"]["tasks"] == ["task2"]
    assert r["found_outdated_and_unscored"]["tasks"] == ["task3"]


def test_report_matches_django_and_sympy_ids(tmp_path):
    from analysis.falcon_related_report import Scoring
    tests = {"tests/queries/tests.py": "", "tests/queries/sub/tests.py": "",
             "pkg/tests/test_a.py": "def test_x():\n    pass\n", "pkg/tests/test_b.py": "def test_dup(): 1\n",
             "pkg/other/tests/test_c.py": "def test_dup(): 2\n"}
    django = Scoring({"PASS_TO_PASS": {"success": ["test_q (queries.tests.QTests)\nThe docstring line.",
                                                   "test_r (queries.sub.tests.R.test_r)"]}},
                     "django", tests)
    assert django.label("queries.tests.QTests.test_q") == "real" == django.label("queries.sub.tests.R.test_r")
    assert django.file_of("test_r (queries.sub.tests.R.test_r)") == "tests/queries/sub/tests.py"
    assert django.file_of("test_q (queries.tests.QTests)") == "tests/queries/tests.py"
    sympy = Scoring({"PASS_TO_PASS": {"success": ["test_x", "test_dup"]}}, "sympy", tests)
    assert sympy.label("pkg/tests/test_a.py:test_x") == "real"
    assert sympy.label("pkg/tests/test_b.py:test_dup") == "unscored"  # in two files, so no file
    assert sympy.file_of("test_dup") is None
    assert Scoring({"PASS_TO_PASS": {"success": ["test_x"]}}, "sympy", None).file_of("test_x") is None


def test_report_places_each_miss(tmp_path):
    """Real failures missed by selection, by file (AC-50, AC-55)."""
    missed = ["bench.py::t", "chosen.py::t", "matched.py::t", "far.py::t", "caught.py::t", "nofile"]
    status = {"PASS_TO_PASS": {"success": [], "failure": missed}, "FAIL_TO_PASS": {"failure": ["bench.py::f"]}}
    r = _arm(tmp_path, ([_check(["caught.py::t"], files=["chosen.py"], matched=["chosen.py", "matched.py"])],
                        status, {}))
    places = {m["test"]: m["place"] for m in r["missed_by_selection"]["tests"]["task0"]}
    assert places == {"bench.py::t": "changed by benchmark tests", "chosen.py::t": "chosen, not caught",
                      "matched.py::t": "matched, not chosen", "far.py::t": "not matched", "nofile": "file unknown"}
    old = _arm(tmp_path / "v7", ([_check(files=["chosen.py"])], status, {"schema": 7}))
    assert old["missed_by_selection"]["by_place"]["matched unknown"] == 3  # no matched_files at schema 7


def test_report_sympy_misses_come_from_the_workspace(tmp_path):
    tests = {"sympy/core/tests/test_a.py": "def test_a(): pass\n"}
    status = {"PASS_TO_PASS": {"failure": ["test_a", "test_gone"]}}
    r = _arm(tmp_path, ([_check(runner="sympy", files=[], matched=[])], status, {"tests": tests}))
    places = {m["test"]: (m["file"], m["place"]) for m in r["missed_by_selection"]["tests"]["task0"]}
    assert places == {"test_a": ("sympy/core/tests/test_a.py", "not matched"), "test_gone": (None, "file unknown")}


LIVE = Path(__file__).parents[1] / "logs"


@pytest.mark.skipif(not (LIVE / "falcon_0008_v7_conan").is_dir(), reason="live episode logs absent")
def test_report_on_the_live_schema_7_episodes():
    """Conan's only new failure is an outdated test, and its five FAIL_TO_PASS
    failures are not misses (spec 0008, build step 8)."""
    from analysis.falcon_related_report import load_episodes, summarize
    episodes, left_out = load_episodes([LIVE / "falcon_0008_v7_conan", LIVE / "falcon_0008_v7_sympy"])
    assert left_out == [] and len(episodes) == 2
    r = summarize(episodes)
    assert r["new_failure_labels"] == {"conan-io__conan-17092": {"outdated": 1}}
    assert r["wrong_patches_caught"]["count"] == 0 and r["found_only_outdated"]["tasks"] == ["conan-io__conan-17092"]
    missed = r["missed_by_selection"]["tests"]["conan-io__conan-17092"]
    assert all("cpp_std_flags" not in m["test"] and "gnu" not in m["test"] for m in missed)
    assert {m["place"] for m in missed} == {"matched unknown"}
