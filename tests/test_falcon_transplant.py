"""FALCON capture by transplant (spec 0007, AC-28 to AC-33, AC-35 to AC-37).

The first half scripts the Docker CLI. The second half runs on the real
task image, with the same container fixture as ``test_falcon_sandbox``.
"""

from __future__ import annotations

import asyncio
import json
import os
import time

import pytest

from eval_pipeline.agents.execution import falcon_sandbox as fs
from eval_pipeline.agents.execution.falcon_sandbox import (
    CliResult,
    FalconCaptureBlocked,
    FalconSandbox,
    capture_ignored,
    check_scan,
    parse_archive_manifest,
    parse_scan,
)
from test_falcon_sandbox import (
    ACTIVATE,
    _assert_clean,
    _docker,
    _failing_validation,
    _graph,
    _graph_runner,
    _image_available,
    _last,
    _prepared,
    capture_tmp,  # noqa: F401 - autouse fixture
    container,  # noqa: F401 - fixture
)

real = pytest.mark.skipif(not _image_available(), reason="task image unavailable")


# ── Parsing ──────────────────────────────────────────────────────────────
def test_parse_scan_sorts_and_drops_ignored_and_runtime_paths():
    out = (b"/\0/testbed\0/testbed/b\0/testbed/a\nb\0/tmp\0/tmp/x\0/testbed/p/__pycache__\0"
           b"/root/.cache/pip\0/root\0/etc\0/etc/hosts\0/dev\0/proc\0/.dockerenv\0/etc/hosts.allow\0")
    assert parse_scan(out) == ["/etc", "/etc/hosts.allow", "/root", "/testbed", "/testbed/a\nb", "/testbed/b"]
    assert parse_scan(b"") == []
    for bad in (b"relative\0", b"/whole\0/cut", b"/a\0\0"):
        with pytest.raises(ValueError):
            parse_scan(bad)


def test_ignore_list_matches_whole_components():
    assert capture_ignored("/var/log/x") and capture_ignored("/a/__pycache__/b")
    assert not capture_ignored("/var/logs") and not capture_ignored("/tmpfile")
    assert not capture_ignored("/a/__pycache__x")


def test_archive_manifest_requires_every_path():
    types, children = parse_archive_manifest(
        b"0d/\x001d/a\x001d/srv\x000d/a\x001f/a/z\x001f/a/b\x000f/a/b\x00", ["/a", "/a/b"])
    assert types == {"/a": "d", "/a/b": "f"} and children == {"/": ["a", "srv"], "/a": ["b", "z"]}
    files = dict(fs._prune_files({"types": types, "children": children}))
    assert files["prune_types"] == b"d/\0d/a\0f/a/b\0"
    assert files["prune_children"] == b"/a\0/srv\0/a/b\0/a/z\0"
    for data, paths in ((b"0d/\x000d/a\x00", ["/a", "/gone"]), (b"0d/a\x00", ["/a"])):
        with pytest.raises(ValueError):
            parse_archive_manifest(data, paths)


# ── Scripted CLI ─────────────────────────────────────────────────────────
INSPECT = {"Image": "sha256:base", "Created": "2026-12-14T05:47:15.090749114Z",
           "Config": {"Env": ["A=1"], "WorkingDir": "/testbed", "User": ""}}
OK = CliResult(0, b"", b"")


class FakeCLI:
    """Answers the scan, the archive exec, commit, and cleanup checks."""

    def __init__(self):
        self.scan = CliResult(0, b"/\0/testbed/a.py\0", b"")
        self.manifest = b"0d/\x001d/testbed\x000f/testbed/a.py\x00"
        self.archive, self.archive_rc = b"tar-bytes", 0
        self.commit = OK
        self.delay: dict[str, float] = {}
        self.calls: list[tuple[str, float]] = []

    async def run(self, *args, timeout, **_kw):
        self.calls.append((args[0] if args[0] != "image" else f"image {args[1]}", timeout))
        await asyncio.sleep(self.delay.get(args[0], 0))
        if args[0] == "exec" and "find" in args:
            self.scan_args = args
            return self.scan
        if args[0] == "commit":
            return self.commit
        if args[:2] == ("image", "inspect"):
            if "--format" in args:  # absence check during release
                return CliResult(1, b"", b"no such image")
            return CliResult(0, json.dumps([{"Id": "sha256:img"}]).encode(), b"")
        return OK

    async def save(self, *_args, stdin, path, limit, timeout):
        self.calls.append(("archive", timeout))
        self.archive_path = path
        with open(path, "wb") as f:
            f.write(self.archive[: limit + 1])
        await asyncio.sleep(self.delay.get("archive", 0))
        return CliResult(self.archive_rc, b"", self.manifest), len(self.archive), "d1"


@pytest.fixture
def sandbox():
    sb = FalconSandbox("cand", "/testbed", episode_id="ep", cleanup_reserve=3)
    sb.cli = FakeCLI()

    async def check():
        return INSPECT

    async def unpaused():
        return None

    sb.check_capturable, sb._ensure_unpaused = check, unpaused
    return sb


async def test_transplant_snapshot_fields_and_no_image(sandbox):
    a = await sandbox.capture(timeout=60)
    b = await sandbox.capture(timeout=60)
    assert a.method == "transplant" and a.snapshot_id == a.digest == b.digest
    assert a.archive_bytes == len(sandbox.cli.archive) and a.base_image_id == "sha256:base"
    assert a.prune_manifest["children"] == {"/": ["testbed"]} and a.fallback_reason is None
    assert INSPECT["Created"] in sandbox.cli.scan_args and a.scan_seconds is not None
    assert not {"commit", "diff"} & {c[0] for c in sandbox.cli.calls}
    assert {e.kind for e in sandbox.ledger.entries} == {"archive"}
    sandbox.cli.manifest += b"1d/srv\x00"
    assert (await sandbox.capture(timeout=60)).digest != a.digest  # the manifest counts
    folder = os.path.dirname(a.archive_path)
    assert os.stat(folder).st_mode & 0o777 == 0o700
    for e in list(sandbox.ledger.entries):
        await sandbox.release(e)
    assert os.listdir(folder) == []
    assert await sandbox.reconcile_episode() == [] and not os.path.exists(folder)


def _break(cli: FakeCLI, reason: str, monkeypatch) -> None:
    if reason == "scan_failed":  # find lists what it can, then exits 1
        cli.scan = CliResult(1, b"/testbed/a.py\0", b"Permission denied")
    elif reason == "scan_unparsable":
        cli.scan = CliResult(0, b"what is this\0", b"")
    elif reason == "scan_timeout":
        cli.scan = CliResult(None, b"", b"", timed_out=True)
    elif reason == "records_over_cap":
        monkeypatch.setattr(fs, "CAPTURE_MANIFEST_BYTES", 4)
    elif reason == "unsupported_file_type":
        cli.manifest = b"0d/\x000p/testbed/a.py\x00"
    elif reason == "archive_failed":
        cli.archive_rc = 2
    elif reason == "archive_vanished":
        cli.manifest, cli.archive_rc = b"", 81
    elif reason == "archive_over_cap":
        monkeypatch.setattr(fs, "CAPTURE_ARCHIVE_BYTES", 4)


@pytest.mark.parametrize("case,reason", [
    ("scan_failed", "scan_failed"), ("scan_unparsable", "scan_failed"), ("scan_timeout", "scan_timeout"),
    ("unsupported_file_type", "unsupported_file_type"), ("archive_failed", "archive_failed"),
    ("archive_vanished", "archive_failed"), ("archive_over_cap", "archive_over_cap"),
    ("records_over_cap", "archive_over_cap"),
])
async def test_each_fallback_reason_commits_and_drops_the_archive(sandbox, monkeypatch, case, reason):
    _break(sandbox.cli, case, monkeypatch)
    snap = await sandbox.capture(timeout=60)
    assert (snap.method, snap.fallback_reason) == ("commit", reason) and reason in fs.FALLBACK_REASONS
    assert snap.snapshot_id == "sha256:img" and snap.archive_bytes is None
    assert snap.scan_seconds is not None
    archives = [e for e in sandbox.ledger.entries if e.kind == "archive"]
    assert all(e.state == "removed" and not os.path.exists(e.name) for e in archives)
    await sandbox.reconcile_episode()


@pytest.mark.parametrize("case", ["clock_back", "no_created", "zero_created"])
async def test_untrusted_change_times_commit_without_a_scan(sandbox, monkeypatch, case):
    if case == "clock_back":
        sandbox._clock_offset += 5
    else:
        monkeypatch.setitem(INSPECT, "Created", "" if case == "no_created" else "0001-01-01T00:00:00Z")
    snap = await sandbox.capture(timeout=60)
    assert (snap.method, snap.fallback_reason, snap.scan_seconds) == ("commit", "scan_failed", None)
    assert not hasattr(sandbox.cli, "scan_args")


async def test_fallback_commit_gets_only_the_time_left(sandbox):
    sandbox.cli.scan, sandbox.cli.delay = CliResult(1, b"", b"slow"), {"exec": 1.0}
    await sandbox.capture(timeout=5)
    [commit] = [t for name, t in sandbox.cli.calls if name == "commit"]
    assert 3.0 < commit <= 4.0


@pytest.mark.parametrize("timeout", [1.2, 5])
async def test_blocked_commit_keeps_the_fallback_reason(sandbox, timeout):
    sandbox.cli.scan, sandbox.cli.delay = CliResult(1, b"", b"slow"), {"exec": 0.5}
    sandbox.cli.commit = CliResult(None, b"", b"", timed_out=True)
    with pytest.raises(FalconCaptureBlocked) as e:
        await sandbox.capture(timeout=timeout)
    assert e.value.fallback_reason == "scan_failed" and e.value.capture_seconds >= 0.5
    assert ("commit" in [c[0] for c in sandbox.cli.calls]) is (timeout == 5)


async def test_cancellation_during_archive_removes_it(sandbox):
    sandbox.cli.delay = {"archive": 30}
    task = asyncio.create_task(sandbox.capture(timeout=60))
    while not getattr(sandbox.cli, "archive_path", None):
        await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not os.path.exists(sandbox.cli.archive_path)
    assert [e.state for e in sandbox.ledger.entries] == ["removed"]
    await sandbox.reconcile_episode()


# ── Real containers ──────────────────────────────────────────────────────
def _sh(container, script):
    return _docker("exec", container, "bash", "-c", script).stdout


TREE = (r"cd /testbed && find . -name __pycache__ -prune -o -printf '%y|%m|%U|%G|%l|%p\n' | LC_ALL=C sort; "
        r"find . -name __pycache__ -prune -o -path ./.git -prune -o -type f -print0 | LC_ALL=C sort -z "
        r"| xargs -0 sha256sum; git status --short; git rev-parse HEAD")


async def _clone_output(runner, command, purpose="validation"):
    sb = runner._falcon.sandbox
    snap = await sb.capture(timeout=60)
    res = await sb.run_isolated(snap, setup="", command=command, deadline=time.monotonic() + 90,
                                setup_seconds=30, purpose=purpose)
    await sb.release(next(e for e in sb.ledger.entries if e.op_id == snap.op_id))
    return snap, res


@real
async def test_real_clone_matches_candidate_after_every_kind_of_change(container, tmp_path):  # noqa: F811
    _sh(container, """set -e; cd /testbed
echo '# edit' >> sympy/__init__.py; git rm -q setup.cfg; echo new > 'un tracked.txt'; chmod 751 'un tracked.txt'
git -c user.name=a -c user.email=a@b commit -qam change
rm -r examples; mkdir examples; echo new > examples/only.txt
rm -r doc; ln -s /testbed/bin doc
rm LICENSE; mkdir LICENSE; echo x > LICENSE/inner
echo junk > /tmp/junk; mkdir -p /root/.cache/z sympy/__pycache__; echo z > sympy/__pycache__/z""")
    runner = await _prepared(container, tmp_path)
    snap, res = await _clone_output(
        runner, TREE + "; echo; ls /tmp/junk /root/.cache/z sympy/__pycache__/z 2>&1 | grep -c 'No such file' >&2")
    assert snap.method == "transplant", snap.fallback_reason
    assert res.status == "completed", res.error
    assert res.stdout.head.decode().strip() == _sh(container, TREE).strip()
    assert res.stderr.head.decode().strip() == "3"
    assert res.clone_prepare_seconds > 0 and not any("/tmp/" in p for p in snap.prune_manifest["types"])
    _assert_clean(runner, container)


@real
async def test_real_scan_covers_hidden_changes_and_top_level_deletions(container, tmp_path):  # noqa: F811
    _sh(container, r"""set -e; cd /testbed
mv bin moved_bin; mv setup.py renamed.py; touch -d 2001-01-01 AUTHORS; ln README.md hard_link
echo x > $'new\nline'; chmod 600 LICENSE; rmdir /srv; echo top > /toplevel
mkdir -p /opt/a/b; echo deep > /opt/a/b/c; touch -d 2001-01-01 /opt/a/b/c
rm -r /usr/share/doc; mkdir /usr/share/doc""")
    outside = ("; ls -d /srv 2>&1; cat /toplevel /opt/a/b/c; stat -c %Y /opt/a/b/c; "
               "find /usr/share/doc | wc -l; ls / | grep -vx falcon_exec")
    runner = await _prepared(container, tmp_path)
    snap, res = await _clone_output(runner, TREE + outside + "; test -s /falcon_exec/run.sh && test -e /etc/hosts")
    assert snap.method == "transplant", snap.fallback_reason
    assert (res.status, res.exit_status) == ("completed", 0), res.error
    assert res.stdout.head.decode().strip() == _sh(container, TREE + outside).strip()
    _assert_clean(runner, container)


@real
async def test_real_untouched_container_archives_only_etc(container, tmp_path):  # noqa: F811
    _sh(container, "rm /testbed/test_falcon_probe.py")
    runner = await _prepared(container, tmp_path)
    snap, _ = await _clone_output(runner, "true")
    assert set(snap.prune_manifest["types"]) <= {"/etc", "/testbed", "/testbed/.git", "/testbed/.git/index"}
    _assert_clean(runner, container)


@real
async def test_real_installs_outside_the_repo_transplant(container, tmp_path):  # noqa: F811
    _docker("exec", container, "bash", "-c", "apt-get update -qq >/dev/null && apt-get install -qq -y tmux >/dev/null 2>&1")
    _sh(container, f"{ACTIVATE} && pip install -q iniconfig==2.0.0 2>/dev/null")
    runner = await _prepared(container, tmp_path)
    out = await runner._validate_patch(
        "c1", "python -c 'import iniconfig; print(iniconfig.__file__)'; tmux -V; echo BUG; exit 1",
        "reproduction", ACTIVATE, "BUG")
    ev = _last(runner)
    assert (ev.status, ev.capture_method, ev.fallback_reason) == ("completed", "transplant", None), out
    assert "site-packages/iniconfig" in out and "tmux 3" in out
    assert ev.snapshot_id == ev.snapshot_digest and ev.capture_archive_bytes > 0
    saved = json.loads((tmp_path / "falcon" / "falcon.json").read_text())["coverage"]
    assert saved["validations_by_capture_method"] == {"transplant": 1}
    assert saved["validations_by_fallback_reason"] == {}
    assert saved["capture_seconds_total"] > 0 and saved["clone_prepare_seconds_total"] > 0
    _assert_clean(runner, container)


@real
async def test_real_same_state_gives_the_same_digest(container, tmp_path):  # noqa: F811
    runner = await _prepared(container, tmp_path)
    a, _ = await _clone_output(runner, "true")
    b, _ = await _clone_output(runner, "true")
    assert a.digest == b.digest and a.archive_digest == b.archive_digest


@real
async def test_real_fifo_falls_back_to_commit(container, tmp_path):  # noqa: F811
    _sh(container, "mkfifo /testbed/pipe")
    runner = await _prepared(container, tmp_path)
    await runner._validate_patch("c1", "test -p pipe && echo BUG; exit 1", "reproduction", "", "BUG")
    ev = _last(runner)
    assert (ev.capture_method, ev.fallback_reason) == ("commit", "unsupported_file_type")
    assert ev.status == "completed" and ev.classification["status"] == "failed"
    _assert_clean(runner, container)


@real
async def test_real_over_cap_leaves_no_reader_in_the_candidate(container, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(fs, "CAPTURE_ARCHIVE_BYTES", 1024 * 1024)
    _sh(container, "head -c 50000000 /dev/zero > /testbed/big.bin")
    runner = await _prepared(container, tmp_path)
    await runner._validate_patch("c1", "echo BUG; exit 1", "reproduction", "", "BUG")
    assert _last(runner).fallback_reason == "archive_over_cap"
    await runner._falcon.sandbox.check_capturable()  # raises if tar is still running
    _assert_clean(runner, container)


@real
async def test_real_prepare_failure_falls_back_once(container, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(fs, "_PRUNE_SH", "exit 9\n")
    runner = await _prepared(container, tmp_path)
    await runner._validate_patch("c1", "echo BUG; exit 1", "reproduction", "", "BUG")
    ev = _last(runner)
    assert (ev.status, ev.capture_method, ev.fallback_reason) == ("completed", "commit", "clone_prepare_failed")
    assert [e.kind for e in runner._falcon.sandbox.ledger.entries] == ["archive", "container", "image", "container"]
    _assert_clean(runner, container)


@real
async def test_real_round_shares_one_archive_and_records_its_removal(container, tmp_path):  # noqa: F811
    runner, _calls = await _graph_runner(
        container, tmp_path, _graph("echo FALCON_OBSERVATION=yes"))
    await _failing_validation(runner)
    [rnd] = runner._falcon.rounds
    assert rnd.cleanup_outcome == "archive_removed"
    assert rnd.reproduction["same_signature"] is True and rnd.reproduction["clone_prepare_seconds"] > 0
    assert rnd.probe_results[0]["clone_prepare_seconds"] > 0
    assert [e.kind for e in runner._falcon.sandbox.ledger.entries].count("archive") == 1
    _assert_clean(runner, container)


# ── Parity mode (AC-35, AC-37) ───────────────────────────────────────────
MANIFEST = {"types": {"/a": "d", "/a/b": "f", "/etc": "d", "/link": "l"},
            "children": {"/": ["a", "etc", "link", "srv"], "/a": ["b", "keep"], "/etc": []}}


def test_check_scan_finds_missed_changes_and_kept_deletions():
    ok = check_scan(b"C /a\nA /a/b\nD /a/gone\nD /opt\nD /opt/deep/x\nD /link/inner\nA /tmp/x\nC /etc/hosts\n", MANIFEST)
    assert ok == {"scan_check": "pass", "scan_missed": [], "deletions_kept": [], "scan_extra_count": 2}
    bad = check_scan(b"C /a\nA /hidden\nD /a/keep\nD /srv/x\n", MANIFEST)
    assert bad["scan_check"] == "fail" and bad["scan_missed"] == ["/hidden"]
    assert bad["deletions_kept"] == ["/a/keep", "/srv/x"]
    with pytest.raises(ValueError):
        check_scan(b"A /a/new\nline\n", MANIFEST)


@pytest.mark.parametrize("diff,reason", [
    (CliResult(None, b"", b"", timed_out=True), "diff timed out"),
    (CliResult(1, b"", b"boom"), "diff failed: boom"), (CliResult(0, b"noise\n", b""), "unparsable"),
])
async def test_unusable_diff_voids_the_scan_check(sandbox, diff, reason):
    snap = await sandbox.capture(timeout=60)

    async def run(*_args, **_kw):
        return diff

    sandbox.cli.run = run
    out = await sandbox.compare_with_diff(snap)
    assert "scan_check" not in out and reason in out["scan_void_reason"]


def test_matrix_dispatch_refuses_parity(monkeypatch):
    import subprocess
    import sys
    from pathlib import Path
    script = Path(__file__).parents[1] / "scripts" / "run_matrix.py"
    r = subprocess.run([sys.executable, str(script), "--spec", "missing.yaml"], capture_output=True, text=True,
                       env={**os.environ, "FALCON_CAPTURE_PARITY": "1"})
    assert r.returncode != 0 and "FALCON_CAPTURE_PARITY=1 is refused" in r.stderr


def _parity_script(tmp_path, monkeypatch, commit_runs, **kw):
    """The scripted episode of ``test_falcon_round`` with a transplant
    capture. ``commit_runs`` are the parity clones' (output, exit) results."""
    from test_falcon_round import Script, done
    monkeypatch.setenv("FALCON_CAPTURE_PARITY", "1")
    s = Script(tmp_path, mode="falcon_validation", **kw)
    sb, inner, runs = s.st.sandbox, s.st.sandbox.run_isolated, list(commit_runs)

    async def capture(*, timeout):
        e = sb.ledger.reserve("archive", "prevalidation")
        return fs.Snapshot("", "", "sha256:t", e.op_id, 0.1, method="transplant")

    async def reference():
        e = sb.ledger.reserve("image", "prevalidation")
        return fs.Snapshot(e.name, "sha256:img", "sha256:c", e.op_id, 12.0)

    async def compare(_snap):
        return {"diff_seconds": 2.0, "scan_check": "pass"}

    async def run_isolated(snapshot, **k):
        if k["purpose"] != "parity":
            return await inner(snapshot, **k)
        assert snapshot.method == "commit"
        e = sb.ledger.reserve("container", "parity")
        e.state = "removed"
        return done(e.op_id, *runs.pop(0))

    sb.capture, sb.capture_reference, sb.compare_with_diff, sb.run_isolated = capture, reference, compare, run_isolated
    return s, runs


@pytest.mark.parametrize("runs,comparison,reran", [
    ([("BUG\n", 1)], "pass", False),
    ([("fine\n", 0), ("fine\n", 0)], "fail", True),
    ([("fine\n", 0), ("BUG\n", 1)], "flaky", True),
])
async def test_parity_compares_with_the_commit(tmp_path, monkeypatch, runs, comparison, reran):
    s, left = _parity_script(tmp_path, monkeypatch, runs)
    out = await s.validate()
    [ev] = s.st.validations
    assert ev.parity["comparison"] == comparison and left == []
    assert (ev.parity["commit_rerun"] is not None) is reran
    assert ev.classification["status"] == "failed" and "parity" not in out.lower()  # the agent sees the transplant
    assert ev.parity["transplant"]["classification"]["signature"] == [["MARKER", "BUG"], ["EXIT", "1"]]
    assert all(e.state == "removed" for e in s.st.sandbox.ledger.entries)
    saved = json.loads((tmp_path / "falcon.json").read_text())
    assert saved["capture_parity"] is True
    assert saved["coverage"]["parity_comparisons"] == {comparison: 1}
    assert saved["coverage"]["parity_scan_checks"] == {"pass": 1}


async def test_parity_is_void_when_the_candidate_changes(tmp_path, monkeypatch):
    from test_falcon_round import CHANGED, INITIAL
    s, _ = _parity_script(tmp_path, monkeypatch, [], workspaces=[CHANGED, INITIAL])
    await s.validate()
    [ev] = s.st.validations
    assert ev.status == "invalidated"
    assert (ev.parity["comparison"], ev.parity["scan_check"]) == ("void", "void")
    assert all(e.state == "removed" for e in s.st.sandbox.ledger.entries)


async def test_parity_is_off_by_default_and_invalidates_the_energy_window(tmp_path, monkeypatch):
    from test_falcon_round import Script
    monkeypatch.delenv("FALCON_CAPTURE_PARITY", raising=False)
    s = Script(tmp_path, mode="falcon_validation")
    await s.validate()
    assert s.st.validations[0].parity is None
    saved = json.loads((tmp_path / "falcon.json").read_text())
    assert saved["capture_parity"] is False and "parity_comparisons" not in saved["coverage"]

    async def settled():
        return []

    s.st.sandbox.reconcile_episode = settled
    await s.runner._finish_episode()
    assert not getattr(s.runner, "_episode_window_invalid", None)
    s.st.capture_parity = True
    await s.runner._finish_episode()
    assert s.runner._episode_window_invalid == ["falcon_capture_parity"]


@real
async def test_real_parity_matches_after_installs_and_deletions(container, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("FALCON_CAPTURE_PARITY", "1")
    _sh(container, f"{ACTIVATE} && pip install -q iniconfig==2.0.0 2>/dev/null; "
                   "rm -r /testbed/doc; mv /testbed/bin /testbed/moved; rmdir /srv")
    runner = await _prepared(container, tmp_path)
    await runner._validate_patch(
        "c1", "python -c 'import iniconfig'; ls -d /srv doc bin; ls moved | wc -l; echo BUG; exit 1",
        "reproduction", ACTIVATE, "BUG")
    ev = _last(runner)
    assert (ev.parity["comparison"], ev.parity["scan_check"]) == ("pass", "pass"), ev.parity
    assert ev.capture_method == "transplant" and ev.parity["commit_seconds"] > 0
    assert ev.parity["scan_extra_count"] >= 1
    _assert_clean(runner, container)


@real
async def test_real_parity_catches_a_path_hidden_from_the_scan(container, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("FALCON_CAPTURE_PARITY", "1")
    _sh(container, "echo x > /testbed/hidden.txt")
    parse = fs.parse_scan
    monkeypatch.setattr(fs, "parse_scan", lambda d: [p for p in parse(d) if p != "/testbed/hidden.txt"])
    runner = await _prepared(container, tmp_path)
    await runner._validate_patch("c1", "test -e hidden.txt && echo BUG && exit 1; true", "reproduction", "", "BUG")
    ev = _last(runner)
    assert ev.parity["scan_check"] == "fail" and ev.parity["scan_missed"] == ["/testbed/hidden.txt"]
    assert ev.parity["comparison"] == "fail" and ev.parity["commit_rerun"] == ev.parity["commit"]
    _assert_clean(runner, container)


@real
async def test_real_parity_is_void_for_a_fallback(container, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("FALCON_CAPTURE_PARITY", "1")
    _sh(container, "mkfifo /testbed/pipe")
    runner = await _prepared(container, tmp_path)
    await runner._validate_patch("c1", "test -p pipe && echo BUG; exit 1", "reproduction", "", "BUG")
    ev = _last(runner)
    assert ev.status == "completed" and ev.parity["comparison"] == ev.parity["scan_check"] == "void"
    assert "unsupported_file_type" in ev.parity["void_reason"]
    _assert_clean(runner, container)
