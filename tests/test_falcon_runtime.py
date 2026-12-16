"""FALCON pure logic (spec 0004): identities, diff, adapters, eligibility."""

from __future__ import annotations

import io
import tarfile

import pytest

from eval_pipeline.agents.runtime.falcon import (
    FalconLimits,
    RoundAllowance,
    RoundTrigger,
    ValidationEvent,
    classify,
    is_source_path,
    parse_workspace_tar,
    render_diff,
)


def make_tar(files: dict[str, bytes | tuple[str, str]], modes: dict[str, int] | None = None) -> bytes:
    """``files`` values are bytes, or ("symlink", target)."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for path, value in files.items():
            info = tarfile.TarInfo(path)
            info.mode = (modes or {}).get(path, 0o644)
            if isinstance(value, tuple):
                info.type, info.linkname = tarfile.SYMTYPE, value[1]
                tar.addfile(info)
            else:
                info.size = len(value)
                tar.addfile(info, io.BytesIO(value))
    return buf.getvalue()


# ── classifier ───────────────────────────────────────────────────────────
@pytest.mark.parametrize("path,expected", [
    ("pkg/core.py", True),
    ("setup.cfg", True),
    ("docs/index.rst", True),
    ("reproduce.py", True),
    ("pkg/tests/test_core.py", False),
    ("tests/helpers.py", False),
    ("pkg/testing/util.py", False),
    ("test/x.c", False),
    ("pkg/test_core.py", False),
    ("pkg/core_test.py", False),
    ("conftest.py", False),
    (".falcon/run.sh", False),
    (".git/HEAD", False),
    ("pkg/testsuite.py", True),
])
def test_source_classifier(path, expected):
    assert is_source_path(path) is expected


# ── identities ───────────────────────────────────────────────────────────
def test_test_and_scratch_changes_do_not_change_repair_fingerprint():
    base = {"pkg/a.py": b"x = 1\n", "tests/test_a.py": b"def test(): pass\n"}
    w0 = parse_workspace_tar(make_tar(base))
    w1 = parse_workspace_tar(make_tar({**base, "tests/test_a.py": b"def test(): assert 0\n",
                                       "pkg/test_new.py": b"", ".falcon/x": b"scratch"}))
    assert w0.repair_fingerprint == w1.repair_fingerprint
    assert w0.freshness_digest != w1.freshness_digest
    w2 = parse_workspace_tar(make_tar({**base, "pkg/a.py": b"x = 2\n"}))
    assert w2.repair_fingerprint != w0.repair_fingerprint


def test_mode_and_symlink_target_are_part_of_identity():
    w0 = parse_workspace_tar(make_tar({"bin/run": b"#!/bin/sh\n", "link": ("symlink", "bin/run")}))
    w1 = parse_workspace_tar(make_tar({"bin/run": b"#!/bin/sh\n", "link": ("symlink", "bin/run")},
                                      {"bin/run": 0o755}))
    w2 = parse_workspace_tar(make_tar({"bin/run": b"#!/bin/sh\n", "link": ("symlink", "other")}))
    assert len({w0.repair_fingerprint, w1.repair_fingerprint, w2.repair_fingerprint}) == 3
    assert w0.entries["link"].kind == "symlink" and w0.entries["link"].target == "bin/run"


def test_identity_is_independent_of_archive_order():
    a = make_tar({"a.py": b"1", "b.py": b"2"})
    b = make_tar({"b.py": b"2", "a.py": b"1"})
    assert parse_workspace_tar(a).freshness_digest == parse_workspace_tar(b).freshness_digest


# ── nonmutating diff ─────────────────────────────────────────────────────
def test_diff_covers_modified_added_deleted_and_binary():
    w0 = parse_workspace_tar(make_tar({"m.py": b"a\nb\nc\n", "gone.py": b"bye\n", "img.bin": b"\0\1"}))
    w1 = parse_workspace_tar(make_tar({"m.py": b"a\nB\nc\n", "new.py": b"hi\n", "img.bin": b"\0\2"}))
    d = render_diff(w0, w1, cap_bytes=10_000)
    assert d.changed_paths == ["gone.py", "img.bin", "m.py", "new.py"]
    assert "-b\n+B\n" in d.text
    assert "--- a/gone.py\n+++ /dev/null" in d.text
    assert "--- /dev/null\n+++ b/new.py" in d.text
    assert "img.bin (binary or non-text)" in d.text
    assert not d.truncated


def test_diff_cap_records_omitted_paths_and_full_digest():
    w0 = parse_workspace_tar(make_tar({"a.py": b"1\n", "b.py": b"1\n"}))
    w1 = parse_workspace_tar(make_tar({"a.py": b"2\n", "b.py": b"2\n" * 500}))
    full = render_diff(w0, w1, cap_bytes=1_000_000)
    capped = render_diff(w0, w1, cap_bytes=200)
    assert capped.truncated and capped.omitted_paths == ["b.py"]
    assert capped.digest == full.digest
    assert "omitted: b.py" in capped.text


# ── adapters ─────────────────────────────────────────────────────────────
PYTEST_FAIL = """\
============================= test session starts ==============================
collected 3 items

tests/test_a.py .F.                                                       [100%]

=================================== FAILURES ===================================
__________________________________ test_two ___________________________________
>       assert obj == 1   # <Foo at 0x7f3a2b1c>
E       AssertionError
=========================== short test summary info ============================
FAILED tests/test_a.py::test_two - AssertionError: <Foo object at 0x7f3a2b1c>
========================= 1 failed, 2 passed in 0.12s ==========================
"""


def test_pytest_failed_with_stable_signature():
    c = classify("pytest", 1, PYTEST_FAIL)
    assert c.status == "failed"
    assert c.signature == [["FAILED", "tests/test_a.py::test_two"]]
    other = PYTEST_FAIL.replace("0.12s", "9.87s").replace("0x7f3a2b1c", "0xdeadbeef")
    assert classify("pytest", 1, other).signature == c.signature


def test_pytest_quiet_summary_and_old_pytest_headers():
    assert classify("pytest", 0, "...\n3 passed in 0.01s\n").status == "passed"
    old = ("=== FAILURES ===\n____ test_x ____\nE assert 0\n"
           "=== 1 failed in 0.1 seconds ===\n")
    c = classify("pytest", 1, old)
    assert c.status == "failed" and c.signature == [["FAILED", "test_x"]]


@pytest.mark.parametrize("exit_status,output,status", [
    (2, "ERROR collecting tests/test_a.py\n=== 1 error in 0.1s ===\n", "unknown"),
    (1, "ERROR collecting x\n=== 1 error in 0.1s ===\n", "unknown"),
    (5, "=== no tests ran in 0.01s ===\n", "unknown"),
    (4, "ERROR: usage\n", "unknown"),
    (1, "Traceback: ImportError\n", "unknown"),  # absent summary
    (137, PYTEST_FAIL, "blocked"),               # signal
    (127, "bash: pytest: command not found\n", "blocked"),
])
def test_pytest_non_failures(exit_status, output, status):
    assert classify("pytest", exit_status, output).status == status


UNITTEST_FAIL = """\
.F.E
======================================================================
FAIL: test_b (app.tests.T)
----------------------------------------------------------------------
AssertionError
======================================================================
ERROR: test_d (app.tests.T.test_d)
----------------------------------------------------------------------
Ran 4 tests in 0.010s

FAILED (failures=1, errors=1)
"""


def test_unittest_failed_signature_and_pass():
    c = classify("unittest", 1, UNITTEST_FAIL)
    assert c.status == "failed"
    assert c.signature == [["ERROR", "app.tests.T.test_d"], ["FAIL", "app.tests.T.test_b"]]
    assert classify("unittest", 0, "..\nRan 2 tests in 0.001s\n\nOK\n").status == "passed"


@pytest.mark.parametrize("output", [
    "E\nERROR: test_mod (unittest.loader._FailedTest)\nRan 1 test in 0.0s\n\nFAILED (errors=1)\n",
    "ImportError: no module\n",
    "Ran 0 tests in 0.000s\n\nOK\n",
])
def test_unittest_unknowns(output):
    assert classify("unittest", 1, output).status == "unknown"


@pytest.mark.parametrize("exit_status,output,marker,status", [
    (1, "BUG PRESENT\n", "BUG PRESENT", "failed"),
    (0, "all good\n", "BUG PRESENT", "passed"),
    (0, "BUG PRESENT\n", "BUG PRESENT", "unknown"),
    (1, "crash\n", "BUG PRESENT", "unknown"),
    (127, "BUG PRESENT\n", "BUG PRESENT", "blocked"),
    (130, "BUG PRESENT\n", "BUG PRESENT", "blocked"),
    (1, "BUG PRESENT\n", "", "unknown"),
])
def test_reproduction_adapter(exit_status, output, marker, status):
    assert classify("reproduction", exit_status, output, marker).status == status


def test_unrecognized_kind_rejected():
    with pytest.raises(ValueError):
        classify("tox", 1, "")


# ── eligibility (AC-2) ───────────────────────────────────────────────────
def _event(fp: str, *, status="completed", verdict="failed", stable=True, clone=True) -> ValidationEvent:
    ev = ValidationEvent("v", "e", None, "pytest", "", "pytest", None)
    ev.status, ev.repair_fingerprint = status, fp
    ev.classification = {"status": verdict}
    ev.candidate_stable, ev.clone_source_stable = stable, clone
    return ev


def _decide(allow: RoundAllowance, ev: ValidationEvent):
    return allow.decide(ev, RoundTrigger.from_validation(ev))


def test_round_allowance_sequence():
    allow = RoundAllowance("initial", max_rounds=2)
    # Initial reproduction against unchanged source: no round.
    assert _decide(allow, _event("initial")).reason == "unchanged_from_initial_source"
    first = _decide(allow, _event("patch1"))
    assert first.eligible and first.round_number == 1
    # Same patch fails again: no new round.
    assert _decide(allow, _event("patch1")).reason == "repeat_source_fingerprint"
    second = _decide(allow, _event("patch2"))
    assert second.eligible and second.round_number == 2
    assert _decide(allow, _event("patch3")).reason == "round_limit"
    assert allow.reserved == ["patch1", "patch2"]


@pytest.mark.parametrize("kwargs,reason", [
    ({"status": "timeout"}, "operation_timeout"),
    ({"status": "setup_failed"}, "operation_setup_failed"),
    ({"verdict": "unknown"}, "not_failed_unknown"),
    ({"verdict": "passed"}, "not_failed_passed"),
    ({"stable": False}, "candidate_changed"),
    ({"clone": False}, "clone_source_changed"),
])
def test_ineligible_events_consume_nothing(kwargs, reason):
    allow = RoundAllowance("initial")
    decision = _decide(allow, _event("patch1", **kwargs))
    assert not decision.eligible and decision.reason == reason
    assert allow.reserved == []
    assert _decide(allow, _event("patch1")).eligible


def test_limits_overrides_validated():
    assert FalconLimits.from_overrides({"probe_seconds": 30}).probe_seconds == 30
    with pytest.raises(ValueError):
        FalconLimits.from_overrides({"bogus": 1})


# ── submit gate table (AC-13) ────────────────────────────────────────────
from eval_pipeline.agents.runtime.falcon import (  # noqa: E402
    SUBMIT_REMINDER,
    decide_gate,
    gate_threshold_seconds,
)


def _gate(**kw):
    args = dict(already_withheld=False, current_fingerprint="patch1", read_failed=False,
                initial_fingerprint="initial", validations=[], remaining_seconds=1000.0,
                limits=FalconLimits())
    args.update(kw)
    return decide_gate(**args)


def test_gate_threshold_default_is_120_seconds():
    assert gate_threshold_seconds(FalconLimits()) == 120.0


def test_gate_rows_in_order():
    done = _event("patch1")
    done.validation_id = "v7"
    # Row 1 beats everything, including a failed read.
    assert _gate(already_withheld=True, read_failed=True) == ("allowed", "already_reminded", None)
    assert _gate(read_failed=True, current_fingerprint=None) == ("skipped", "read_failed", None)
    # A reverted source matches the initial fingerprint.
    assert _gate(current_fingerprint="initial") == ("allowed", "unchanged_from_initial", None)
    # A completed validation counts whatever its verdict or kind.
    assert _gate(validations=[done]) == ("allowed", "validated", "v7")
    # Validated beats insufficient time.
    assert _gate(validations=[done], remaining_seconds=1) == ("allowed", "validated", "v7")
    assert _gate(remaining_seconds=119.9) == ("skipped", "insufficient_time", None)
    assert _gate(remaining_seconds=120.0) == ("withheld", "unvalidated_change", None)


@pytest.mark.parametrize("status", ["invalidated", "capture_blocked", "timeout", "rejected", "setup_failed"])
def test_gate_ignores_validations_that_did_not_complete(status):
    ev = _event("patch1", status=status)
    assert _gate(validations=[ev])[0] == "withheld"


def test_gate_ignores_validation_of_other_fingerprint():
    assert _gate(validations=[_event("patch0")])[0] == "withheld"


def test_submit_reminder_is_frozen():
    assert "validate_patch" in SUBMIT_REMINDER and "next submit will be accepted" in SUBMIT_REMINDER
