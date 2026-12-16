"""FALCON related test check (spec 0008): selection, commands, results, message.

After the agent's own check passes, FALCON runs a few existing test files
that relate to the change and compares them with the original code. This
module is pure logic; ``eval_pipeline.agents.mas.falcon`` runs the clones.
"""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any, Iterable

from eval_pipeline.agents.runtime.falcon import (
    _PYTEST_SHORT,
    _UNITTEST_CASE,
    Classification,
    FalconLimits,
    Workspace,
    _signal_or_shell,
    _stable_id,
    classify_pytest,
    classify_unittest,
    is_source_path,
    manifest_digest,
)

RUNNERS = ("django", "sympy", "pytest")
FILE_OUTPUT_BYTES = 64 * 1024
EXCERPT_BYTES = 800
MESSAGE_NAMES = 10

# Frozen model text (spec 0008, "What the agent sees"). The digest of each
# template is recorded in episode metadata; do not edit in place.
OUTDATED_NOTE = (
    "These tests may describe old behavior that your change is meant to replace. "
    "Decide whether the change or the test is wrong. You can still submit."
)
RELATED_TESTS_TEMPLATE = (
    "related_tests: {n} existing test(s) fail with your change but did not fail on the original code.\n"
    "{names}\n"
    "command: {command}\n"
    "{excerpt}\n"
    + OUTDATED_NOTE
)
RELATED_TESTS_REMINDER = (
    "related_tests: {validation_id} reported {n} new failure(s) for this same source. "
    "The check was not run again."
)


# ── Choosing the files ───────────────────────────────────────────────────
_TEST_FILE = re.compile(r"(?:test_.*|.*_tests?|tests?)\.py")
_WORDS = re.compile(r"[/_.]")
_IMPORT = re.compile(
    r"^[ \t]*(?:from[ \t]+(?P<mod>[\w.]+)[ \t]+import[ \t]*(?P<names>\([^)]*\)|[^\n]*)"
    r"|import[ \t]+(?P<mods>[^\n]+))", re.M)


def is_test_file(path: str) -> bool:
    return _TEST_FILE.fullmatch(PurePosixPath(path).name) is not None


def detect_runner(initial: Workspace) -> str:
    if "tests/runtests.py" in initial.entries:
        return "django"
    return "sympy" if "bin/test" in initial.entries else "pytest"


class CountedFiles:
    """The files that can change the check's result (AC-51): source files that
    existed at the start, and new ``.py`` source files under a folder that
    already held Python files, the repository root excluded. Scratch files
    neither cause a new check nor affect which tests are chosen."""

    def __init__(self, initial: Workspace):
        self.initial = initial
        self._code_folders = {PurePosixPath(p).parent for p in initial.entries if p.endswith(".py")}
        self._code_folders.discard(PurePosixPath("."))
        self.initial_fingerprint = self.fingerprint(initial)

    def counts(self, path: str) -> bool:
        return is_source_path(path) and (
            path in self.initial.entries
            or (path.endswith(".py") and not self._code_folders.isdisjoint(PurePosixPath(path).parents)))

    def fingerprint(self, current: Workspace) -> str:
        return manifest_digest(e for p, e in current.entries.items() if self.counts(p))

    def changed(self, current: Workspace) -> list[str]:
        """``.py`` files whose bytes differ, deleted ones included, that count
        or are test files from the start."""
        old, new = self.initial.contents, current.contents
        return sorted(p for p in old.keys() | new.keys()
                      if p.endswith(".py") and old.get(p) != new.get(p)
                      and (self.counts(p) or (p in old and is_test_file(p))))

    def ignored(self, current: Workspace) -> list[str]:
        """New ``.py`` files that don't count and aren't test files."""
        return sorted(p for p in current.contents if p.endswith(".py") and p not in self.initial.entries
                      and not self.counts(p) and not is_test_file(p))


class SlowFiles:
    """Test files that timed out in this episode's completed checks (AC-52)."""

    def __init__(self) -> None:
        self._timeouts: dict[str, list[bool]] = {}  # per timeout: did it have the full file limit

    def add(self, runs: Iterable[FileRun], file_ms: int) -> None:
        for run in runs:
            if run.result == "timeout":
                self._timeouts.setdefault(run.path, []).append(run.limit_ms == file_ms)

    def __contains__(self, path: str) -> bool:
        seen = self._timeouts.get(path, [])
        return any(seen) or len(seen) >= 2


def _module_name(path: str) -> str:
    return re.sub(r"^(?:src|lib)/|/__init__$", "", path[:-3]).replace("/", ".")


def _imports(text: str) -> list[tuple[str, frozenset[str] | None]]:
    """Absolute imports as ``(module, names)``; names is None for a plain
    ``import module``."""
    out: list[tuple[str, frozenset[str] | None]] = []
    for m in _IMPORT.finditer(text.replace("\\\n", " ")):
        if m["mod"]:
            out.append((m["mod"], frozenset(re.findall(r"\w+", re.sub(r"#.*", "", m["names"])))))
        else:
            out += [(part.split()[0], None) for part in m["mods"].split("#")[0].split(",") if part.strip()]
    return out


def _import_rank(imports: list[tuple[str, frozenset[str] | None]], module: str) -> int | None:
    package, _, base = module.rpartition(".")
    rank = None
    for name, names in imports:
        if name == module or (names is None and name.startswith(module + ".")):
            return 2
        if names is not None and package and name == package:
            if base in names:
                return 2
            if "." in package:
                rank = 3
    return rank


def _near(path: str, candidates: Iterable[str]) -> list[str]:
    """Candidates in the nearest ``test`` or ``tests`` folder above ``path``.
    The repository's own top level test folder is not near anything."""
    folder = PurePosixPath(path).parent
    while folder.parts:
        found = [c for c in candidates if c.startswith((f"{folder}/tests/", f"{folder}/test/"))]
        if found:
            return found
        folder = folder.parent
    return []


def select_files(initial: Workspace, current: Workspace, changed: list[str],
                 runner: str) -> list[tuple[str, int]]:
    """Every related test file as ``(path, rank)``, best first."""
    candidates = [p for p in initial.contents if p in current.contents and is_test_file(p)
                  and (runner != "django" or p.startswith("tests/"))]
    ranks: dict[str, int] = {p: 0 for p in changed if p in candidates}
    modules = {p: _module_name(p) for p in changed if is_source_path(p) and not is_test_file(p)}
    stems = {name for m in modules.values() for b in [m.rpartition(".")[2]]
             for name in (f"test_{b}", f"{b}_test", f"{b}_tests")}

    def offer(path: str, rank: int | None) -> None:
        if rank is not None:
            ranks[path] = min(ranks.get(path, rank), rank)

    for path in candidates if modules else ():
        if PurePosixPath(path).stem in stems:
            offer(path, 1)
        else:
            imports = _imports(current.contents[path].decode(errors="replace"))
            for module in modules.values():
                offer(path, _import_rank(imports, module))
    for source in modules:
        for path in _near(source, candidates):
            offer(path, 4)

    words = [set(_WORDS.split(p)) for p in changed]

    def order(path: str) -> tuple:
        own = set(_WORDS.split(path))
        return ranks[path], -max(len(own & w) for w in words), len(current.contents[path]), path

    return [(p, ranks[p]) for p in sorted(ranks, key=order)]


# ── Running the files ────────────────────────────────────────────────────
def file_command(runner: str, path: str) -> str:
    if runner == "django":
        label = path.removeprefix("tests/")[:-3].replace("/", ".")
        return f"python tests/runtests.py --parallel 1 {shlex.quote(label)}"
    if runner == "sympy":
        return f"python bin/test -C --seed 0 {shlex.quote(path)}"
    return f"python -m pytest -q -rfE --tb=short -p no:cacheprovider {shlex.quote(path)}"


# One clock in whole milliseconds. With ``hold`` (the patch side) a failing
# file's time is set aside for its run on the original code, a file may use
# at most half of what is left, and files that would get less than a second
# are skipped.
_BATCH_SH = """\
export PYTHONHASHSEED=0
__fr_start=$(date +%s%3N); __fr_held=0
__fr_run() {{
  local i=$1 t left limit rc ms size
  shift
  t=$(date +%s%3N)
  left=$(( {clock} - (t - __fr_start) - __fr_held ))
  limit=$(( left / {share} ))
  [ "$limit" -le {file_ms} ] || limit={file_ms}
  if [ "$limit" -lt {floor} ]; then return; fi
  printf '\\n{token} begin %s\\n' "$i"
  timeout -k 1 "$(printf '%d.%03d' $((limit / 1000)) $((limit % 1000)))" "$@" > {out} 2>&1 < /dev/null
  rc=$?
  ms=$(( $(date +%s%3N) - t ))
  case "$rc" in 0|124|137) ;; *) __fr_held=$(( __fr_held + {hold} * ms ));; esac
  size=$(stat -c %s {out})
  tail -c {keep} {out}
  printf '\\n{token} end %s %s %s %s %s\\n' "$i" "$rc" "$ms" "$limit" "$(( size > {keep} ))"
}}
{runs}
printf '\\n{token} left %s\\n' "$(( {clock} - ($(date +%s%3N) - __fr_start) ))"
"""


def batch_script(runner: str, paths: list[str], *, token: str, clock_ms: int, file_ms: int,
                 hold: bool, out: str = "/falcon_exec/related.out") -> str:
    return _BATCH_SH.format(
        clock=int(clock_ms), file_ms=int(file_ms), token=token, out=out, keep=FILE_OUTPUT_BYTES,
        hold=int(hold), share=2 if hold else 1, floor=1000 if hold else 1,
        runs="\n".join(f"__fr_run {i} {file_command(runner, p)}" for i, p in enumerate(paths)),
    )


# ── File results ─────────────────────────────────────────────────────────
@dataclass
class FileRun:
    """One test file on one side."""

    path: str
    result: str = "not_run"  # passed | failed | import_failed | timeout | not_run | unknown
    seconds: float | None = None
    exit_status: int | None = None
    failing_ids: list[str] = field(default_factory=list)
    output: str = ""
    cut: bool = False
    limit_ms: int | None = None

    @property
    def limit(self) -> float | None:
        return None if self.limit_ms is None else self.limit_ms / 1000

    @property
    def failed(self) -> bool:
        return self.result in ("failed", "import_failed")

    @property
    def recognized(self) -> bool:
        return self.failed or self.result == "passed"


_SYMPY_SUMMARY = re.compile(r"tests finished: (.+?), in [0-9.]+ seconds")
# ``bin/test`` prints a full line of underscores, then the centered title. A
# title wider than the line has no underscores of its own.
_SYMPY_HEADER = re.compile(r"^_{20,}\n_* ?([^\s:]+)(?::(\S+))? ?_*[ \t]*$", re.M)
_DJANGO_SKIPPED = re.compile(r"^OK \(.*?skipped=(\d+).*\)\s*$", re.M)
_DJANGO_RAN = re.compile(r"^Ran (\d+) tests?", re.M)


def classify_sympy(exit_status: int, output: str) -> Classification:
    """``bin/test`` results. Internal: not a ``validate_patch`` kind."""
    blocked = _signal_or_shell(exit_status, "sympy")
    if blocked:
        return blocked
    summaries = _SYMPY_SUMMARY.findall(output)
    if not summaries:
        return Classification("unknown", "sympy", "no sympy summary")
    counts = {k: int(n) for n, k in re.findall(r"(\d+) (passed|failed|exceptions)", summaries[-1])}
    bad = counts.get("failed", 0) + counts.get("exceptions", 0)
    if bad and exit_status == 1:
        ids = sorted({_stable_id(f"{path}:{test}") for path, test in _SYMPY_HEADER.findall(output) if test})
        return Classification("failed", "sympy", summaries[-1], [["FAILED", i] for i in ids] or None)
    if not bad and exit_status == 0 and counts.get("passed"):
        return Classification("passed", "sympy", summaries[-1])
    return Classification("unknown", "sympy", f"{summaries[-1]} with exit {exit_status}")


def _import_failed(runner: str, path: str, output: str) -> bool:
    if runner == "pytest":
        return _pytest_collecting(path).search(output) is not None
    if runner == "django":
        return any("unittest.loader" in where or "_FailedTest" in where
                   for _, _, where in _UNITTEST_CASE.findall(output))
    return any(not test for _, test in _SYMPY_HEADER.findall(output))


def _pytest_collecting(path: str) -> re.Pattern:
    # A header of its own, so a test whose output quotes one does not count.
    return re.compile(rf"^_+ ERROR collecting .*{re.escape(PurePosixPath(path).name)} _+\s*$", re.M)


def interpret(runner: str, path: str, *, exit_status: int, ms: int, limit_ms: int,
              output: str, cut: bool) -> FileRun:
    run = FileRun(path, "unknown", ms / 1000, exit_status, [], output, cut, limit_ms)
    if exit_status == 124 or (exit_status == 137 and ms >= limit_ms):
        run.result = "timeout"
        return run
    if exit_status != 0 and _import_failed(runner, path, output):
        run.result, run.failing_ids = "import_failed", [f"{path}::import"]
        return run
    adapter = {"pytest": classify_pytest, "django": classify_unittest, "sympy": classify_sympy}[runner]
    cls = adapter(exit_status, output)
    if cls.status == "passed":
        skipped, ran = _DJANGO_SKIPPED.findall(output), _DJANGO_RAN.findall(output)
        if not (runner == "django" and skipped and skipped[-1] == ran[-1]):
            run.result = "passed"
    elif cls.status == "failed" and cls.signature:
        run.result, run.failing_ids = "failed", sorted({i for _, i in cls.signature})
    return run


def parse_batch(text: str, *, token: str, runner: str, paths: list[str]) -> tuple[list[FileRun], int | None]:
    """Results in the order of ``paths`` plus the milliseconds left. A file
    that started without a readable end is ``unknown``."""
    runs = [FileRun(p) for p in paths]
    mark = re.escape(token)
    for i, path in enumerate(paths):
        m = re.search(rf"^{mark} begin {i}\n(.*?)\n{mark} end {i} (\d+) (\d+) (\d+) ([01])$", text, re.M | re.S)
        if m:
            runs[i] = interpret(runner, path, exit_status=int(m[2]), ms=int(m[3]), limit_ms=int(m[4]),
                                output=m[1], cut=m[5] == "1")
        elif re.search(rf"^{mark} begin {i}$", text, re.M):
            runs[i].result = "unknown"
    left = re.search(rf"^{mark} left (-?\d+)$", text, re.M)
    return runs, int(left[1]) if left else None


# ── New failures ─────────────────────────────────────────────────────────
def _test_and_class(test_id: str, runner: str) -> tuple[str, str | None]:
    bare = test_id.split("[", 1)[0]
    if runner == "sympy":
        return bare.rpartition(":")[2], None
    if "::" in bare:
        parts = bare.split("::")[1:]
    else:
        parts = bare.split(".")[-2:]
    return parts[-1], parts[-2] if len(parts) > 1 else None


def _exists_in(test_id: str, runner: str, source: str) -> bool:
    test, cls = _test_and_class(test_id, runner)
    return (re.search(rf"^\s*(?:async\s+)?def {re.escape(test)}\b", source, re.M) is not None
            and (cls is None or re.search(rf"^\s*class {re.escape(cls)}\b", source, re.M) is not None))


def new_failures(patch: FileRun, original: FileRun | None, *, runner: str,
                 original_source: str | None) -> list[str]:
    """Failing IDs of ``patch`` that count (AC-42). ``original_source`` is the
    initial text of a test file the agent changed, else None."""
    if not patch.failed or original is None or original.result not in ("passed", "failed") or original.cut:
        return []
    return [i for i in patch.failing_ids if i not in original.failing_ids
            and (original_source is None or i == f"{patch.path}::import"
                 or _exists_in(i, runner, original_source))]


# ── The message ──────────────────────────────────────────────────────────
_PYTEST_TITLE = re.compile(r"^_+ (?![_ ]+$)(.+?) _+\s*$", re.M)
_PYTEST_RULE = re.compile(r"^=+ .+ =+\s*$", re.M)
_DJANGO_END = re.compile(r"^-{20,}\nRan \d+ test", re.M)


def failure_block(runner: str, run: FileRun, test_id: str) -> str:
    """The output from the test's header line to the next header or the
    summary, or the whole output when no header matches."""
    out = run.output
    start, stops = None, []
    if runner == "pytest":
        titles = list(_PYTEST_TITLE.finditer(out))
        if run.result == "import_failed":
            start = _pytest_collecting(run.path).search(out)
        else:
            head, bracket, params = test_id.partition("[")
            want = ".".join(head.split("::")[1:] or [head]) + bracket + params
            names = [(m, re.sub(r"^ERROR at (?:setup|teardown) of ", "", _stable_id(m[1]))) for m in titles]
            # A test ID ends at its first space, so a title may go on.
            start = next((m for m, n in names if n == want),
                         next((m for m, n in names if bracket and n.startswith(want)), None))
        stops = titles + list(_PYTEST_RULE.finditer(out))
    elif runner == "django":
        cases = list(_UNITTEST_CASE.finditer(out))
        for m in cases:
            name, where = m[2], m[3]
            full = _stable_id(where if where.endswith("." + name) else f"{where}.{name}")
            if run.result == "import_failed" or full == test_id:
                start = m
                break
        stops = cases + list(_DJANGO_END.finditer(out))
    else:
        headers = list(_SYMPY_HEADER.finditer(out))
        start = next((m for m in headers if (not m[2] if run.result == "import_failed"
                                             else _stable_id(f"{m[1]}:{m[2]}") == test_id)), None)
        stops = headers + list(re.finditer(r"^=* ?tests finished:", out, re.M))
    if start is None:
        return out
    end = min((m.start() for m in stops if m.start() > start.start()), default=len(out))
    return re.sub(r"\n[=_]{20,}\s*$", "", out[start.start():end].rstrip())


def _tail(text: str, limit: int) -> str:
    return text.encode()[-limit:].decode(errors="ignore").strip() if limit > 0 else ""


def render_message(ids: list[str], *, command: str, block: str, cap_bytes: int) -> str:
    """The frozen section, within ``cap_bytes``: the excerpt shrinks first,
    then the list of names."""
    def build(shown: int, excerpt: str) -> str:
        names = ids[:shown] + ([f"and {len(ids) - shown} more"] if len(ids) > shown else [])
        text = RELATED_TESTS_TEMPLATE.format(n=len(ids), names="\n".join(names), command=command,
                                             excerpt=excerpt)
        return text if excerpt else text.replace("\n\n" + OUTDATED_NOTE, "\n" + OUTDATED_NOTE)

    for shown in range(min(len(ids), MESSAGE_NAMES), -1, -1):
        room = cap_bytes - len(build(shown, "x").encode()) + 1
        if room >= 0:
            return build(shown, _tail(block, min(EXCERPT_BYTES, room)))
    return _tail(build(0, ""), cap_bytes)


def render_reminder(validation_id: str, n: int) -> str:
    """The line for a source whose earlier check found new failures (AC-53)."""
    return RELATED_TESTS_REMINDER.format(validation_id=validation_id, n=n)


# ── Records ──────────────────────────────────────────────────────────────
def check_record(check_fingerprint: str | None) -> dict[str, Any]:
    """An empty ``related_check`` record for one validation event. The
    fingerprint is None when the validation read no workspace."""
    return {
        "status": "error", "skip_reason": None, "error": None, "matched_validation_id": None,
        "check_fingerprint": check_fingerprint,
        # Why the original code's results were not used, or null.
        "original_error": None,
        "runner": None, "changed_files": [], "ignored_files": [], "matched_count": None,
        # Spec 0008, AC-55: every matched file before slow files and the cap.
        "matched_files": [], "slow_files": [],
        "files": [], "new_failures": [],
        "select_seconds": None, "test_seconds": None, "clone_prepare_seconds": None,
        "total_seconds": None, "operation_ids": [], "output": {"patch": None, "original": None},
        "message": None,
    }


def check_seconds(limits: FalconLimits) -> float:
    """The check's own deadline: tests, two startups, two cleanups."""
    return limits.related_check_seconds + 2 * limits.setup_seconds + 2 * limits.cleanup_reserve_seconds
