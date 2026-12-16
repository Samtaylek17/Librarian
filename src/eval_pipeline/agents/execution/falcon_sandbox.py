"""Disposable sibling-container execution for FALCON (spec 0004, AC-5).

Every Docker resource is reserved in a host ledger (name, operation ID,
labels) before the daemon is asked to create it. Finalization removes the
resource and then verifies, by name and label, that nothing remains. A
failure to settle raises :class:`FalconQuarantine`, which ends the episode
and must keep the worker out of rotation until an operator reconciles it.

The candidate's main container is only ever read. Its state is captured as
a transplant (spec 0007): a change time scan plus one archive of the changed
paths, replayed into clones of the original task image. State a transplant
cannot represent falls back to a commit with pausing enabled. All
setup, validation, and probe commands run in clones started with
``--network none``, no capabilities, ``no-new-privileges``, and the main
container's own CPU, memory, pid, shm, and ulimit settings.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
import math
import os
import shutil
import tarfile
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Awaitable, Callable

logger = logging.getLogger(__name__)

LABEL_EPISODE = "eval_pipeline.falcon.episode"
LABEL_OP = "eval_pipeline.falcon.op"
LABEL_PURPOSE = "eval_pipeline.falcon.purpose"
EXEC_DIR = "/falcon_exec"

# Read-only enumeration of tracked + untracked, non-ignored files. Deleted
# tracked paths are filtered; symlinks are archived as links, not followed.
_ENUMERATE = r"""
set -o pipefail
cd "$1" || exit 90
git -c safe.directory='*' rev-parse --is-inside-work-tree >/dev/null 2>&1 || exit 91
git -c safe.directory='*' -c core.quotepath=off ls-files -z --cached --others --exclude-standard \
  | while IFS= read -r -d '' f; do
      case "$f" in .falcon|.falcon/*|.git|.git/*) continue;; esac
      if [ -L "$f" ] || [ -e "$f" ]; then printf '%s\0' "$f"; fi
    done \
  | LC_ALL=C sort -zu \
  | tar --null --no-recursion -T - -cf -
"""

# Startup file replay (spec 0005). The clone shell sources the same files an
# interactive non login bash reads, in the same order, so ``python`` is the
# image's default environment rather than the base install. The whole
# preamble is one brace group: bash parses it before any startup file runs
# (so aliases an rc file defines cannot rewrite it), it runs at top level
# (so ``declare`` in an rc file stays global), and its redirection keeps
# every byte it prints out of the classified streams. Builtins are called
# through ``builtin`` so an rc file function cannot shadow them. Shell
# options and cwd are restored afterwards, so setup and command behave as
# before; only variables and functions from the startup files differ.
# The exec starts in the repository root (``-w work_dir``); the script takes
# no arguments, so startup files, setup, and command see no positional ones.
STARTUP_FILES = ("/etc/bash.bashrc", "$HOME/.bashrc")
PREAMBLE_SH = f"""\
{{
__falcon_root=$PWD
__falcon_t0=$(LC_ALL=C command date +%s.%N 2>/dev/null || true)
: > {EXEC_DIR}/preamble_started
__falcon_opts=$(builtin set +o)
__falcon_shopt=$(builtin shopt -p)
PS1='$ '
__falcon_failed=
for __falcon_f in /etc/bash.bashrc "${{HOME:+$HOME/.bashrc}}"; do
  if [[ -z "$__falcon_f" ]]; then
    builtin printf '%s\\t\\t%s\\n' '$HOME/.bashrc' no_home >> {EXEC_DIR}/preamble_files
    continue
  fi
  if [[ ! -f "$__falcon_f" || ! -r "$__falcon_f" ]]; then
    builtin printf '%s\\t\\t%s\\n' "$__falcon_f" unreadable >> {EXEC_DIR}/preamble_files
    continue
  fi
  __falcon_sum=$(command sha256sum < "$__falcon_f" 2>/dev/null || true)
  __falcon_sum=${{__falcon_sum%% *}}
  builtin printf '%s\\t%s\\t%s\\n' "$__falcon_f" "$__falcon_sum" started >> {EXEC_DIR}/preamble_files
  builtin source "$__falcon_f" && __falcon_rc=0 || __falcon_rc=$?
  builtin set +eu
  builtin printf '%s\\t%s\\t%s\\n' "$__falcon_f" "$__falcon_sum" "$__falcon_rc" >> {EXEC_DIR}/preamble_files
  if [[ "$__falcon_rc" != 0 ]]; then
    __falcon_failed="$__falcon_f	$__falcon_rc"
    break
  fi
done
builtin set +eu
builtin eval "$__falcon_opts"
builtin eval "$__falcon_shopt"
builtin cd -- "$__falcon_root"
if [[ -n "$__falcon_failed" ]]; then
  builtin printf 'failed\\t%s\\n' "$__falcon_failed" > {EXEC_DIR}/preamble_status
  builtin exit 0
fi
builtin printf 'ok\\n' > {EXEC_DIR}/preamble_status
__falcon_js() {{
  if [[ -z "$1" ]]; then builtin printf 'null'; return; fi
  local s=${{1//\\\\/\\\\\\\\}}
  s=${{s//\\"/\\\\\\"}}
  builtin printf '"%s"' "$s"
}}
__falcon_uid=$(command id -u 2>/dev/null || true)
[[ "$__falcon_uid" =~ ^[0-9]+$ ]] || __falcon_uid=null
__falcon_t1=$(LC_ALL=C command date +%s.%N 2>/dev/null || true)
__falcon_secs=null
if [[ "$__falcon_t0" =~ ^[0-9]+\\.[0-9]+$ && "$__falcon_t1" =~ ^[0-9]+\\.[0-9]+$ ]]; then
  __falcon_secs=$(command awk -v a="$__falcon_t0" -v b="$__falcon_t1" 'BEGIN {{ printf "%.3f", b - a }}' 2>/dev/null || true)
  [[ -n "$__falcon_secs" ]] || __falcon_secs=null
fi
builtin printf '{{"home": %s, "uid": %s, "python_path": %s, "python3_path": %s, "conda_default_env": %s, "virtual_env": %s, "path": %s, "preamble_seconds": %s}}\\n' \\
  "$(__falcon_js "${{HOME:-}}")" "$__falcon_uid" \\
  "$(__falcon_js "$(builtin command -v python 2>/dev/null || true)")" \\
  "$(__falcon_js "$(builtin command -v python3 2>/dev/null || true)")" \\
  "$(__falcon_js "${{CONDA_DEFAULT_ENV:-}}")" "$(__falcon_js "${{VIRTUAL_ENV:-}}")" \\
  "$(__falcon_js "${{PATH:-}}")" "$__falcon_secs" > {EXEC_DIR}/env_fingerprint
builtin unset -f __falcon_js
builtin unset -v __falcon_root __falcon_t0 __falcon_t1 __falcon_opts __falcon_shopt __falcon_failed \\
  __falcon_f __falcon_sum __falcon_rc __falcon_uid __falcon_secs
}} >> {EXEC_DIR}/preamble.log 2>&1
"""
PREAMBLE_DIGEST = "sha256:" + hashlib.sha256(PREAMBLE_SH.encode()).hexdigest()

# One nonlogin, noninteractive shell: preamble, setup, and command share
# exports, cwd, and activation. The setup status goes to a file, never into
# the output stream the adapters classify.
# Probes only (spec 0004): when ``deps`` is present, a separate checker
# process verifies the host computed dependency manifest before setup and
# again after setup, then installs the host prepared instrumented files and
# verifies their hashes. It runs as a child process so it adds nothing to the
# shell that setup and command share.
_RUN_SH = PREAMBLE_SH + f"""\
if [ -f {EXEC_DIR}/deps ]; then command bash --noprofile --norc {EXEC_DIR}/check.sh before >> {EXEC_DIR}/deps.log 2>&1 || exit 0; fi
source {EXEC_DIR}/setup.sh
__falcon_setup_rc=$?
printf '%s' "$__falcon_setup_rc" > {EXEC_DIR}/setup_status
if [ "$__falcon_setup_rc" -ne 0 ]; then exit 0; fi
if [ -f {EXEC_DIR}/deps ]; then command bash --noprofile --norc {EXEC_DIR}/check.sh after >> {EXEC_DIR}/deps.log 2>&1 || exit 0; fi
source {EXEC_DIR}/command.sh
"""

# ``deps`` lines: kind, mode (octal) or -, expected digest or symlink
# target or -, absolute path. ``instr`` lines: source file, expected digest,
# absolute path. The checker writes ``deps_status``: ``ok<TAB>phase``,
# ``mismatch<TAB>phase<TAB>path``, or ``instrumentation_failed<TAB>after<TAB>path``.
_CHECK_SH = f"""\
phase=$1
fail() {{ printf '%s\\t%s\\t%s\\n' "$1" "$phase" "$2" > {EXEC_DIR}/deps_status; exit 1; }}
while IFS=$'\\t' read -r kind mode expect path; do
  case "$kind" in
    file)
      [ -f "$path" ] && [ ! -L "$path" ] || fail mismatch "$path"
      [ "$(stat -c %a "$path")" = "$mode" ] || fail mismatch "$path"
      d=$(sha256sum < "$path") || fail mismatch "$path"
      [ "sha256:${{d%% *}}" = "$expect" ] || fail mismatch "$path" ;;
    symlink)
      [ -L "$path" ] && [ "$(readlink "$path")" = "$expect" ] || fail mismatch "$path" ;;
    absent)
      [ ! -e "$path" ] && [ ! -L "$path" ] || fail mismatch "$path" ;;
    *) fail mismatch "$path" ;;
  esac
done < {EXEC_DIR}/deps
if [ "$phase" = after ] && [ -f {EXEC_DIR}/instr ]; then
  while IFS=$'\\t' read -r src expect path; do
    mkdir -p -- "$(dirname -- "$path")" && cp -- "$src" "$path" || fail instrumentation_failed "$path"
    d=$(sha256sum < "$path") || fail instrumentation_failed "$path"
    [ "sha256:${{d%% *}}" = "$expect" ] || fail instrumentation_failed "$path"
  done < {EXEC_DIR}/instr
fi
printf 'ok\\t%s\\n' "$phase" > {EXEC_DIR}/deps_status
"""

_PROCS = 'echo $$; cat /proc/[0-9]*/stat 2>/dev/null; true'

# Every clone marker in one exec, as a tar stream (spec 0005, "Status flow").
# ``preamble.tail`` is the last 8 KiB of the preamble log.
_MARKER_FILES = ("preamble_started", "preamble_status", "preamble_files", "env_fingerprint",
                 "setup_status", "deps_status")
_MARKERS = f"""\
cd {EXEC_DIR} || exit 3
tail -c 8192 preamble.log > preamble.tail 2>/dev/null
set -- preamble.tail
for f in {' '.join(_MARKER_FILES)}; do [ -f "$f" ] && set -- "$@" "$f"; done
tar -cf - -- "$@"
"""
PREAMBLE_LOG_BYTES = 8 * 1024
PATH_BYTES = 4 * 1024


# ── Transplant capture (spec 0007) ───────────────────────────────────────
# Constants frozen with the study configuration.
CAPTURE_SCAN_SECONDS = 20.0
CAPTURE_ARCHIVE_SECONDS = 20.0
CAPTURE_ARCHIVE_BYTES = 256 * 1024 * 1024
CAPTURE_MANIFEST_BYTES = 64 * 1024 * 1024
CAPTURE_CLOCK_STEP_SECONDS = 1.0
# Parity mode only (never in scored runs): its steps have their own limits.
PARITY_DIFF_SECONDS = 60.0
PARITY_COMMIT_SECONDS = 300.0
# Paths a clone may lack: any ``__pycache__`` component, and these trees.
CAPTURE_IGNORE_NAME = "__pycache__"
CAPTURE_IGNORE = ("/tmp", "/root/.cache", "/var/lib/apt/lists", "/var/cache/apt", "/var/log")
# Docker creates these in every container, so a clone has its own.
CAPTURE_RUNTIME = ("/proc", "/sys", "/dev", "/.dockerenv", "/etc/hostname", "/etc/hosts",
                   "/etc/resolv.conf", "/etc/mtab")
FALLBACK_REASONS = ("scan_failed", "scan_timeout", "unsupported_file_type", "archive_failed",
                    "archive_over_cap", "clone_prepare_failed")


def capture_ignored(path: str) -> bool:
    return (CAPTURE_IGNORE_NAME in path.split("/")
            or any(path == d or path.startswith(d + "/") for d in CAPTURE_IGNORE))


def capture_runtime(path: str) -> bool:
    return any(path == d or path.startswith(d + "/") for d in CAPTURE_RUNTIME)


# Reads only. stdin: NUL separated absolute paths. stderr: NUL separated
# ``<depth><type><path>`` records, depth 0 for each path and 1 for each
# child of a directory. ``/`` is recorded too, but never archived. stdout:
# the archive. ``head`` enforces the cap inside the container, so an
# oversized read ends without leaving tar running there.
_ARCHIVE_SH = r"""
set -o pipefail
export LC_ALL=C
mapfile -d '' -t paths
printf '%s\0' / "${paths[@]}" \
  | xargs -0 -r sh -c 'exec find "$@" -maxdepth 1 -printf "%d%y%p\0"' sh >&2 2>/dev/null || exit 81
printf '%s\0' "${paths[@]#/}" \
  | tar -C / --null --no-recursion --numeric-owner --format=gnu -T - -cf - 2>/dev/null \
  | head -c "$1"
"""

# Runs as root in the clone before the archive is copied in, because
# ``docker cp`` cannot replace a directory with another type. Removes, never
# following symlinks: archived paths whose type differs, and children of ``/``
# and of archived directories the candidate does not have (its deletions).
# Ignored paths, runtime paths, and the clone's own scripts always stay.
# A path that cannot be read or removed fails the preparation.
_PRUNE_SH = f"""\
set -o pipefail
export LC_ALL=C
cd {EXEC_DIR} || exit 2
kept() {{ case "$1" in {'|'.join([f'*/{CAPTURE_IGNORE_NAME}', f'*/{CAPTURE_IGNORE_NAME}/*']
                                  + [x for d in (*CAPTURE_IGNORE, *CAPTURE_RUNTIME, EXEC_DIR) for x in (d, d + '/*')])}) return 0;; esac; return 1; }}
absent_only() {{ ! grep -qvE '(No such file or directory|Not a directory)$' prune_err; }}
declare -A want keep
while IFS= read -r -d '' e; do want["${{e:1}}"]=${{e:0:1}}; done < prune_types
while IFS= read -r -d '' e; do keep["$e"]=1; done < prune_children
for p in "${{!want[@]}}"; do printf '%s\\0' "$p"; done \
  | xargs -0 -r sh -c 'find "$@" -maxdepth 0 -printf "%y%p\\0"; true' sh > prune_have 2> prune_err
absent_only || exit 3
while IFS= read -r -d '' e; do
  [ "${{want["${{e:1}}"]}}" = "${{e:0:1}}" ] || printf '%s\\0' "${{e:1}}"
done < prune_have | xargs -0 -r rm -rf -- || exit 4
for p in "${{!want[@]}}"; do [ "${{want["$p"]}}" = d ] && printf '%s\\0' "$p"; done \
  | xargs -0 -r sh -c 'find "$@" -mindepth 1 -maxdepth 1 -print0; true' sh > prune_have 2> prune_err
absent_only || exit 5
while IFS= read -r -d '' e; do
  [ -n "${{keep["$e"]}}" ] || kept "$e" || printf '%s\\0' "$e"
done < prune_have | xargs -0 -r rm -rf -- || exit 6
exit 0
"""


class FalconQuarantine(Exception):
    """Execution or cleanup could not be settled. End the episode; keep
    the worker out of rotation until the late resources are reconciled."""


class FalconCaptureBlocked(Exception):
    """State capture is unsupported or not quiescent. Recoverable: the
    validation is reported as blocked and consumes no diagnostic round.

    When a transplant fell back before the commit was blocked, the fallback
    is recorded here so the validation event can still show it."""

    fallback_reason: str | None = None
    scan_seconds: float | None = None
    capture_seconds: float | None = None


class _Fallback(Exception):
    """A transplant cannot represent this state: commit instead."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


# ── Resource ledger ──────────────────────────────────────────────────────
@dataclass
class LedgerEntry:
    op_id: str
    kind: str  # "image" | "container" | "archive"
    name: str  # for an archive, its host path
    purpose: str
    labels: dict[str, str]
    state: str = "reserved"  # reserved → issued → acknowledged → removed | failed
    acknowledged_id: str | None = None
    cleanup: str | None = None
    error: str | None = None
    reserved_at: float = field(default_factory=time.time)


class ResourceLedger:
    def __init__(self, episode_id: str):
        self.episode_id = episode_id
        self.entries: list[LedgerEntry] = []
        self._n = 0

    def reserve(self, kind: str, purpose: str, *, directory: str | None = None) -> LedgerEntry:
        self._n += 1
        op_id = f"{self.episode_id}-{self._n:04d}"
        # Image repositories must be lowercase.
        name = f"falcon-{op_id}".lower()
        if kind == "image":
            name = f"{name}:{purpose}"
        elif kind == "archive":
            name = os.path.join(directory or "", f"{name}.tar")
        entry = LedgerEntry(
            op_id=op_id, kind=kind, name=name, purpose=purpose,
            labels={LABEL_EPISODE: self.episode_id, LABEL_OP: op_id, LABEL_PURPOSE: purpose},
        )
        self.entries.append(entry)
        return entry

    def unsettled(self) -> list[LedgerEntry]:
        return [e for e in self.entries if e.state not in ("removed",)]

    def to_list(self) -> list[dict[str, Any]]:
        return [asdict(e) for e in self.entries]


# ── Docker CLI ───────────────────────────────────────────────────────────
@dataclass
class CliResult:
    returncode: int | None
    stdout: bytes
    stderr: bytes
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out

    def err(self) -> str:
        return self.stderr.decode(errors="replace").strip()[:500]


async def settle(coro: Awaitable[Any]) -> Any:
    """Run ``coro`` to completion even if the caller is cancelled, then
    re-raise the cancellation. Used for every finalizer."""
    task = asyncio.ensure_future(coro)
    cancelled = False
    while True:
        try:
            result = await asyncio.shield(task)
            break
        except asyncio.CancelledError:
            if task.done():
                result = task.result()
                break
            cancelled = True
    if cancelled:
        raise asyncio.CancelledError()
    return result


class StreamCapture:
    """Store up to ``limit`` bytes, keep a tail for classification, and
    digest the full stream."""

    TAIL = 64 * 1024

    def __init__(self, limit: int):
        self.limit = limit
        self.head = bytearray()
        self.tail = bytearray()
        self.total = 0
        self.hasher = hashlib.sha256()

    def feed(self, chunk: bytes) -> None:
        self.total += len(chunk)
        self.hasher.update(chunk)
        room = self.limit - len(self.head)
        if room > 0:
            self.head += chunk[:room]
        self.tail += chunk
        if len(self.tail) > self.TAIL:
            del self.tail[: len(self.tail) - self.TAIL]

    @property
    def truncated(self) -> bool:
        return self.total > self.limit

    def classification_text(self) -> str:
        """Stored head plus the tail when the stream overflowed."""
        if not self.truncated:
            return self.head.decode(errors="replace")
        return (self.head.decode(errors="replace") + "\n[... falcon: stream truncated ...]\n"
                + self.tail.decode(errors="replace"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "stored": self.head.decode(errors="replace"),
            "digest": "sha256:" + self.hasher.hexdigest(),
            "total_bytes": self.total,
            "truncated": self.truncated,
        }


class DockerCLI:
    def __init__(self, docker_host: str | None = None):
        self.docker_host = docker_host

    def _env(self) -> dict[str, str] | None:
        if not self.docker_host:
            return None
        env = os.environ.copy()
        env["DOCKER_HOST"] = self.docker_host
        return env

    async def run(self, *args: str, timeout: float, stdin: bytes | None = None,
                  stdin_path: str | None = None) -> CliResult:
        source = open(stdin_path, "rb") if stdin_path else None
        try:
            proc = await asyncio.create_subprocess_exec(
                "docker", *args,
                stdin=source or (asyncio.subprocess.PIPE if stdin is not None
                                 else asyncio.subprocess.DEVNULL),
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                env=self._env(),
            )
        finally:
            if source:
                source.close()
        try:
            out, err = await asyncio.wait_for(proc.communicate(stdin), timeout=max(timeout, 0.1))
            return CliResult(proc.returncode, out, err)
        except asyncio.TimeoutError:
            await settle(self._reap(proc))
            return CliResult(None, b"", b"client timed out", timed_out=True)
        except asyncio.CancelledError:
            # Killing the CLI does not cancel the daemon operation; callers
            # reconcile by reserved name afterwards.
            await settle(self._reap(proc))
            raise

    @staticmethod
    async def _reap(proc: asyncio.subprocess.Process) -> None:
        if proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
        try:
            await asyncio.wait_for(proc.wait(), timeout=10)
        except asyncio.TimeoutError:
            logger.warning("docker CLI pid %s did not exit after kill", proc.pid)

    async def stream(self, *args: str, timeout: float, limit: int) -> tuple[CliResult, StreamCapture, StreamCapture]:
        proc = await asyncio.create_subprocess_exec(
            "docker", *args, stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, env=self._env(),
        )
        out, err = StreamCapture(limit), StreamCapture(limit)

        async def pump(reader: asyncio.StreamReader, cap: StreamCapture) -> None:
            while chunk := await reader.read(65536):
                cap.feed(chunk)

        async def body() -> int:
            await asyncio.gather(pump(proc.stdout, out), pump(proc.stderr, err))
            return await proc.wait()

        try:
            rc = await asyncio.wait_for(body(), timeout=max(timeout, 0.1))
            return CliResult(rc, b"", b""), out, err
        except asyncio.TimeoutError:
            await settle(self._reap(proc))
            return CliResult(None, b"", b"", timed_out=True), out, err
        except asyncio.CancelledError:
            await settle(self._reap(proc))
            raise

    async def save(self, *args: str, stdin: bytes, path: str, limit: int,
                   timeout: float) -> tuple[CliResult, int, str]:
        """Stream stdout to ``path``, stopping once it passes ``limit``.
        Returns the result (stderr kept, also bounded), the bytes received,
        and their sha256."""
        hasher, total, err = hashlib.sha256(), 0, bytearray()
        with open(path, "wb", opener=lambda f, flags: os.open(f, flags, 0o600)) as sink:
            proc = await asyncio.create_subprocess_exec(
                "docker", *args, stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, env=self._env(),
            )

            async def feed() -> None:
                try:
                    proc.stdin.write(stdin)
                    await proc.stdin.drain()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    proc.stdin.close()

            async def pump_out() -> None:
                nonlocal total
                while total <= limit and (chunk := await proc.stdout.read(1024 * 1024)):
                    total += len(chunk)
                    hasher.update(chunk)
                    sink.write(chunk)

            async def pump_err() -> None:
                while chunk := await proc.stderr.read(1024 * 1024):
                    if len(err) <= CAPTURE_MANIFEST_BYTES:
                        err.extend(chunk)

            async def body() -> int | None:
                side = asyncio.gather(feed(), pump_err())
                try:
                    await pump_out()
                    if total > limit:
                        return None
                    await side
                    return await proc.wait()
                finally:
                    side.cancel()
                    await asyncio.gather(side, return_exceptions=True)

            timed_out = False
            try:
                rc = await asyncio.wait_for(body(), timeout=max(timeout, 0.1))
            except asyncio.TimeoutError:
                rc, timed_out = None, True
            finally:
                await settle(self._reap(proc))
        return CliResult(rc, b"", bytes(err), timed_out), total, hasher.hexdigest()


# ── Process inspection ───────────────────────────────────────────────────
@dataclass
class Proc:
    pid: int
    ppid: int
    comm: str
    state: str


def parse_proc_stats(text: str) -> tuple[int | None, list[Proc]]:
    """Parse ``echo $$; cat /proc/[0-9]*/stat`` output."""
    lines = text.splitlines()
    self_pid = int(lines[0]) if lines and lines[0].strip().isdigit() else None
    procs = []
    for line in lines[1:]:
        lp, rp = line.find("("), line.rfind(")")
        if lp < 0 or rp < 0:
            continue
        try:
            pid = int(line[:lp].strip())
            rest = line[rp + 1:].split()
            procs.append(Proc(pid, int(rest[1]), line[lp + 1:rp], rest[0]))
        except (ValueError, IndexError):
            continue
    return self_pid, procs


def _subtree(procs: list[Proc], root: int) -> set[int]:
    keep, frontier = {root}, [root]
    while frontier:
        parent = frontier.pop()
        for p in procs:
            if p.ppid == parent and p.pid not in keep:
                keep.add(p.pid)
                frontier.append(p.pid)
    return keep


def unexpected_processes(text: str, *, allow_idle_tmux: bool) -> list[Proc]:
    """Return live processes other than PID 1, the inspecting shell, and
    (optionally) runtime-managed tmux servers with idle child shells."""
    self_pid, procs = parse_proc_stats(text)
    ignore = {1}
    if self_pid is not None:
        ignore |= _subtree(procs, self_pid)
    live = [p for p in procs if p.state != "Z" and p.pid not in ignore]
    if allow_idle_tmux:
        servers = {p.pid for p in live if p.comm.startswith("tmux")}
        idle_shells = {
            p.pid for p in live
            if p.ppid in servers and not any(c.ppid == p.pid and c.state != "Z" for c in live)
        }
        live = [p for p in live if p.pid not in servers and p.pid not in idle_shells]
    return live


# ── Results ──────────────────────────────────────────────────────────────
@dataclass
class Snapshot:
    image_name: str
    image_id: str
    digest: str  # over image ID + canonical inspect metadata
    op_id: str
    capture_seconds: float
    # Spec 0007. ``method`` is ``transplant`` or ``commit``; the image fields
    # above are empty for a transplant, the archive fields below for a commit.
    method: str = "commit"
    scan_seconds: float | None = None
    fallback_reason: str | None = None
    base_image_id: str | None = None
    archive_path: str | None = None
    archive_digest: str | None = None
    archive_bytes: int | None = None
    prune_manifest: dict[str, Any] | None = None  # types, children
    clone_config: dict[str, Any] | None = None  # env, working_dir, user
    clock: float = 0.0  # monotonic end of the one capture clock

    @property
    def snapshot_id(self) -> str:
        return self.digest if self.method == "transplant" else self.image_id


def parse_scan(data: bytes) -> list[str]:
    """The scan's NUL separated paths, sorted, without ``/``, runtime paths,
    and ignored paths. Deletions show as missing children of a listed
    directory. Raises ValueError on a record it cannot parse."""
    records = data.decode("utf-8", "surrogateescape").split("\0")
    if records.pop():
        raise ValueError("scan output is cut off")
    for path in records:
        if not path.startswith("/"):
            raise ValueError(f"unparsable scan record {path[:200]!r}")
    return sorted({p for p in records
                   if p != "/" and not capture_runtime(p) and not capture_ignored(p)})


def parse_diff(data: bytes) -> tuple[list[str], list[str]]:
    """``docker diff`` output as sorted (changed, deleted) lists without
    runtime and ignored paths. Raises ValueError on a line it cannot parse,
    which includes the rest of a file name that holds a newline."""
    changed, deleted = set(), set()
    for line in data.decode("utf-8", "surrogateescape").split("\n"):
        if not line:
            continue
        kind, _, path = line.partition(" ")
        if kind not in ("A", "C", "D") or not path.startswith("/"):
            raise ValueError(f"unparsable diff line {line[:200]!r}")
        if path != "/" and not capture_runtime(path) and not capture_ignored(path):
            (deleted if kind == "D" else changed).add(path)
    return sorted(changed), sorted(deleted)


def _deletion_covered(path: str, manifest: dict[str, Any]) -> bool:
    """Whether a clone pruned by ``manifest`` lacks ``path``: the path or a
    folder above it is missing from its parent's child names, or a folder
    above it is no longer a folder."""
    parent, parts = "/", path.strip("/").split("/")
    for name in parts:
        if parent != "/" and manifest["types"].get(parent, "d") != "d":
            return True
        names = manifest["children"].get(parent)
        if names is not None and name not in names:
            return True
        parent = f"{parent.rstrip('/')}/{name}"
    return False


def check_scan(diff: bytes, manifest: dict[str, Any]) -> dict[str, Any]:
    """Compare a transplant's manifest with ``docker diff`` (AC-37)."""
    changed, deleted = parse_diff(diff)
    missed = [p for p in changed if p not in manifest["types"]]
    kept = [p for p in deleted if not _deletion_covered(p, manifest)]
    return {"scan_check": "fail" if missed or kept else "pass", "scan_missed": missed,
            "deletions_kept": kept, "scan_extra_count": len(manifest["types"].keys() - set(changed))}


def parse_archive_manifest(data: bytes, paths: list[str]) -> tuple[dict[str, str], dict[str, list[str]]]:
    """The archive script's records as path types and directory child names.
    ``/`` has child names but no type, because it is never archived.
    Raises ValueError when a listed path has no type record."""
    types: dict[str, str] = {}
    children: dict[str, list[str]] = {}
    for rec in data.decode("utf-8", "surrogateescape").split("\0"):
        if not rec:
            continue
        depth, kind, path = rec[:1], rec[1:2], rec[2:]
        if depth == "0" and path == "/":
            children.setdefault("/", [])
        elif depth == "0":
            types[path] = kind
            if kind == "d":
                children.setdefault(path, [])
        elif depth == "1":
            parent, _, name = path.rpartition("/")
            children.setdefault(parent or "/", []).append(name)
        else:
            raise ValueError(f"unparsable archive record {rec[:200]!r}")
    if set(types) != set(paths) or "/" not in children:
        raise ValueError("archive manifest does not match the copy list")
    return dict(sorted(types.items())), {k: sorted(v) for k, v in sorted(children.items())}


def _prune_files(manifest: dict[str, Any]) -> list[tuple[str, bytes]]:
    def joined(items: Any) -> bytes:
        return b"".join(i.encode("utf-8", "surrogateescape") + b"\0" for i in items)

    return [
        ("prune.sh", _PRUNE_SH.encode()),
        ("prune_types", joined(["d/", *(kind + path for path, kind in manifest["types"].items())])),
        ("prune_children", joined(f"{d.rstrip('/')}/{n}" for d, names in manifest["children"].items() for n in names)),
    ]


@dataclass
class IsolatedResult:
    # completed | environment_failed | setup_failed | setup_timeout | timeout |
    # descendants | resource_error, and for probes stale_dependency |
    # instrumentation_failed
    status: str
    exit_status: int | None
    setup_status: int | None
    stdout: StreamCapture
    stderr: StreamCapture
    elapsed_seconds: float
    op_id: str
    workspace_tar: bytes | None = None
    error: str | None = None
    leftover: list[str] = field(default_factory=list)
    # Spec 0005: the clone's startup environment, and for
    # ``environment_failed`` its reason (startup_file_failed |
    # startup_file_exited | timeout).
    environment: dict[str, Any] | None = None
    reason: str | None = None
    # Spec 0007: time from clone creation until its run script starts.
    # ``prepare_failed`` means nothing ran because that stage failed.
    clone_prepare_seconds: float | None = None
    prepare_failed: bool = False

    def classification_text(self) -> str:
        return self.stdout.classification_text() + "\n" + self.stderr.classification_text()


# ── Clone markers (spec 0005) ────────────────────────────────────────────
def parse_marker_tar(data: bytes) -> dict[str, bytes] | None:
    """Marker name to content, or None when the stream is not a tar."""
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tar:
            out: dict[str, bytes] = {}
            for member in tar.getmembers():
                f = tar.extractfile(member) if member.isfile() else None
                if f is not None:
                    out[member.name.rsplit("/", 1)[-1]] = f.read()
            return out
    except tarfile.TarError:
        return None


def preamble_outcome(markers: dict[str, bytes]) -> tuple[str | None, str | None]:
    """Apply the ordered rules for a clone whose process ended.

    Returns ``(preamble_status, detail)``: ``("ok", None)``,
    ``("startup_file_failed", "<path>\\t<rc>")``, ``("startup_file_exited",
    "<path>")``, or ``(None, None)`` when the run script never started.
    """
    status = markers.get("preamble_status")
    if status is not None:
        line = status.decode(errors="replace").strip()
        if line.startswith("failed"):
            return "startup_file_failed", line.partition("\t")[2]
        if line == "ok":
            return "ok", None
    if "preamble_started" in markers:
        files = startup_files(markers)
        last = next((f["path"] for f in reversed(files) if f["status"] == "started"), None)
        return "startup_file_exited", last
    return None, None


def startup_files(markers: dict[str, bytes]) -> list[dict[str, Any]]:
    """Both startup file slots, each ``{path, sha256, status}``. The last
    line written for a path wins; ``started`` means its ``source`` never
    returned, ``not_reached`` means the preamble stopped before it."""
    seen: dict[str, dict[str, Any]] = {}
    for raw in markers.get("preamble_files", b"").decode(errors="replace").splitlines():
        parts = raw.split("\t")
        if len(parts) != 3 or not parts[0]:
            continue
        path, digest, status = parts
        seen[path] = {
            "path": path,
            "sha256": f"sha256:{digest}" if digest else None,
            "status": int(status) if status.lstrip("-").isdigit() else status,
        }
    files = list(seen.values())[:len(STARTUP_FILES)]
    for default in STARTUP_FILES[len(files):]:
        files.append({"path": default, "sha256": None, "status": "not_reached"})
    return files


def environment_record(markers: dict[str, bytes], preamble_status: str) -> dict[str, Any]:
    """The ``environment`` object of one clone execution (spec 0005 data
    model). Fingerprint fields are null unless the preamble reached them."""
    fp: dict[str, Any] = {}
    raw = markers.get("env_fingerprint")
    if raw:
        try:
            loaded = json.loads(raw.decode(errors="replace"), strict=False)
            fp = loaded if isinstance(loaded, dict) else {}
        except ValueError:
            fp = {}

    def text(key: str) -> str | None:
        v = fp.get(key)
        return v if isinstance(v, str) and v else None

    uid, secs = fp.get("uid"), fp.get("preamble_seconds")
    path = text("path")
    log = markers.get("preamble.tail", b"")[-PREAMBLE_LOG_BYTES:]
    return {
        "preamble_status": preamble_status,
        "startup_files": startup_files(markers),
        "home": text("home"),
        "uid": uid if isinstance(uid, int) and not isinstance(uid, bool) else None,
        "python_path": text("python_path"),
        "python3_path": text("python3_path"),
        "preamble_seconds": secs if isinstance(secs, (int, float)) and not isinstance(secs, bool) else None,
        "conda_default_env": text("conda_default_env"),
        "virtual_env": text("virtual_env"),
        "path": path.encode()[:PATH_BYTES].decode(errors="ignore") if path else None,
        "preamble_log": log.decode(errors="replace"),
    }


def _limit_args(host_config: dict[str, Any]) -> list[str]:
    args: list[str] = []
    if host_config.get("NanoCpus"):
        args += ["--cpus", str(host_config["NanoCpus"] / 1e9)]
    if host_config.get("Memory"):
        args += ["--memory", str(host_config["Memory"])]
        if host_config.get("MemorySwap"):
            args += ["--memory-swap", str(host_config["MemorySwap"])]
    if host_config.get("PidsLimit"):
        args += ["--pids-limit", str(host_config["PidsLimit"])]
    if host_config.get("ShmSize"):
        args += ["--shm-size", str(host_config["ShmSize"])]
    for u in host_config.get("Ulimits") or []:
        args += ["--ulimit", f"{u['Name']}={u['Soft']}:{u['Hard']}"]
    return args


def _clone_config(info: dict[str, Any]) -> dict[str, Any]:
    config = info.get("Config") or {}
    return {"env": config.get("Env") or [], "working_dir": config.get("WorkingDir") or "",
            "user": config.get("User") or ""}


@dataclass(frozen=True)
class ProbeFiles:
    """Host computed probe inputs (spec 0004): expected dependency state as
    ``(kind, path, mode, digest, target)`` and instrumented files as
    ``(path, expected_digest, bytes)``, paths relative to ``work_dir``."""

    dependencies: tuple[tuple[str, str, int | None, str | None, str | None], ...]
    instrumented: tuple[tuple[str, str, bytes], ...] = ()


def _probe_files(work_dir: str, files: ProbeFiles) -> list[tuple[str, bytes]]:
    """Files added to the exec dir for a probe: checker, manifests, blobs."""
    root = work_dir.rstrip("/")
    deps = []
    for kind, rel, mode, digest, target in files.dependencies:
        expect = target if kind == "symlink" else (digest or "-")
        deps.append(f"{kind}\t{'%o' % mode if mode is not None else '-'}\t{expect}\t{root}/{rel}\n")
    instr, blobs = [], []
    for i, (rel, digest, data) in enumerate(files.instrumented):
        src = f"{EXEC_DIR}/instr_files/{i}"
        instr.append(f"{src}\t{digest}\t{root}/{rel}\n")
        blobs.append((f"instr_files/{i}", data))
    out = [("check.sh", _CHECK_SH.encode()), ("deps", "".join(deps).encode())]
    if instr:
        out += [("instr_files/", b""), ("instr", "".join(instr).encode()), *blobs]
    return out


def _scripts_tar(setup: str, command: str, extra: list[tuple[str, bytes]] | None = None) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        def add(name: str, data: bytes, mode: int) -> None:
            info = tarfile.TarInfo(name)
            info.mode, info.size, info.mtime = mode, len(data), int(time.time())
            if name.endswith("/"):
                info.type, info.size = tarfile.DIRTYPE, 0
                tar.addfile(info)
            else:
                tar.addfile(info, io.BytesIO(data))
        base = EXEC_DIR.strip("/")
        add(base + "/", b"", 0o777)
        add(f"{base}/setup.sh", (setup or ":").encode() + b"\n", 0o644)
        add(f"{base}/command.sh", command.encode() + b"\n", 0o644)
        add(f"{base}/run.sh", _RUN_SH.encode(), 0o644)
        for name, data in extra or []:
            add(f"{base}/{name}", data, 0o777 if name.endswith("/") else 0o644)
    return buf.getvalue()


# ── Sandbox ──────────────────────────────────────────────────────────────
class FalconSandbox:
    def __init__(self, container: str, work_dir: str, *, episode_id: str,
                 docker_host: str | None = None, stream_limit: int = 1024 * 1024,
                 cleanup_reserve: float = 15.0):
        self.container = container
        self.work_dir = work_dir
        self.cli = DockerCLI(docker_host)
        self.ledger = ResourceLedger(episode_id)
        self.stream_limit = stream_limit
        self.cleanup_reserve = cleanup_reserve
        self._host_config: dict[str, Any] | None = None
        self._capture_dir: str | None = None
        self._clock_offset = time.time() - time.monotonic()

    # -- reads of the main container ------------------------------------
    async def read_workspace(self, container: str | None = None, *, timeout: float = 60.0) -> bytes:
        r = await self.cli.run(
            "exec", "-w", self.work_dir, container or self.container,
            "bash", "-c", _ENUMERATE, "falcon-enumerate", self.work_dir, timeout=timeout,
        )
        if not r.ok:
            raise FalconCaptureBlocked(
                f"workspace enumeration failed (rc={r.returncode}): {r.err()}"
            )
        return r.stdout

    async def file_digest(self, path: str, *, timeout: float = 30.0) -> str | None:
        r = await self.cli.run("exec", "-w", self.work_dir, self.container,
                               "sha256sum", "--", path, timeout=timeout)
        if not r.ok:
            return None
        parts = r.stdout.decode(errors="replace").split()
        return f"sha256:{parts[0]}" if parts else None

    async def inspect(self, ref: str, *, kind: str = "container", timeout: float = 20.0) -> dict[str, Any] | None:
        r = await self.cli.run(kind, "inspect", ref, timeout=timeout)
        if not r.ok:
            return None
        data = json.loads(r.stdout or b"[]")
        return data[0] if data else None

    async def check_capturable(self) -> dict[str, Any]:
        """Refuse state capture that a filesystem image cannot represent.
        Returns the candidate's inspect metadata."""
        info = await self.inspect(self.container)
        if info is None:
            raise FalconCaptureBlocked("cannot inspect candidate container")
        if not info.get("State", {}).get("Running") or info["State"].get("Paused"):
            raise FalconCaptureBlocked("candidate container not running or paused")
        mounts = info.get("Mounts") or []
        if mounts:
            raise FalconCaptureBlocked(
                "state-bearing mounts are unsupported: "
                + ", ".join(m.get("Destination", "?") for m in mounts)
            )
        self._host_config = info.get("HostConfig") or {}
        r = await self.cli.run("exec", self.container, "sh", "-c", _PROCS, timeout=20)
        if not r.ok:
            raise FalconCaptureBlocked(f"process inspection failed: {r.err()}")
        extra = unexpected_processes(r.stdout.decode(errors="replace"), allow_idle_tmux=True)
        if extra:
            raise FalconCaptureBlocked(
                "background processes present: "
                + ", ".join(f"{p.comm}[{p.pid}]" for p in extra[:8])
            )
        return info

    # -- capture ----------------------------------------------------------
    async def capture(self, *, timeout: float) -> Snapshot:
        """Capture by transplant, or by commit when that cannot work. One
        clock of ``timeout`` seconds covers every step, fallback included."""
        t0 = time.monotonic()
        clock = t0 + timeout
        info = await self.check_capturable()
        timing: dict[str, float | None] = {"scan": None}
        try:
            return await self._capture_transplant(info, t0, clock, timing)
        except _Fallback as e:
            logger.info("FALCON transplant capture fell back to commit: %s", e)
            return await self.capture_commit(reason=e.reason, started=t0, clock=clock,
                                             scan_seconds=timing["scan"])

    async def _capture_transplant(self, info: dict[str, Any], t0: float, clock: float,
                                  timing: dict[str, float | None]) -> Snapshot:
        def left(limit: float) -> float:
            return min(limit, clock - time.monotonic())

        created = info.get("Created") or ""
        if not created or created.startswith("0001-"):
            raise _Fallback("scan_failed", "no container created time")
        if self._clock_offset - (time.time() - time.monotonic()) > CAPTURE_CLOCK_STEP_SECONDS:
            raise _Fallback("scan_failed", "the host clock stepped back")
        t_scan = time.monotonic()
        budget = left(CAPTURE_SCAN_SECONDS)
        # Change times, unlike modification times, cannot be backdated by a
        # program. Any error means the list may be incomplete.
        r = await self.cli.run(
            "exec", "-u", "0", self.container,
            "timeout", "-s", "KILL", str(max(math.ceil(budget), 1)),
            "find", "/", "-xdev", "-newerct", created, "-print0", timeout=budget,
        )
        timing["scan"] = time.monotonic() - t_scan
        if r.timed_out:
            raise _Fallback("scan_timeout")
        if not r.ok:
            raise _Fallback("scan_failed", r.err())
        try:
            paths = parse_scan(r.stdout)
        except ValueError as e:
            raise _Fallback("scan_failed", str(e)) from e

        if self._capture_dir is None:
            self._capture_dir = tempfile.mkdtemp(prefix="falcon_capture_")
        entry = self.ledger.reserve("archive", "prevalidation", directory=self._capture_dir)
        entry.state = "issued"
        try:
            budget = left(CAPTURE_ARCHIVE_SECONDS)
            try:
                # The inner limit ends the read inside the candidate even if
                # only the client is killed here.
                res, size, digest = await self.cli.save(
                    "exec", "-i", "-u", "0", self.container,
                    "timeout", "-s", "KILL", str(max(math.ceil(budget), 1)),
                    "bash", "--noprofile", "--norc", "-c", _ARCHIVE_SH, "falcon-archive",
                    str(CAPTURE_ARCHIVE_BYTES + 1),
                    stdin=b"".join(p.encode("utf-8", "surrogateescape") + b"\0" for p in paths),
                    path=entry.name, limit=CAPTURE_ARCHIVE_BYTES, timeout=budget,
                )
            except OSError as e:
                raise _Fallback("archive_failed", str(e)) from e
            if size > CAPTURE_ARCHIVE_BYTES:
                raise _Fallback("archive_over_cap")
            if len(res.stderr) > CAPTURE_MANIFEST_BYTES:
                # Cut off: pruning by it would delete files the candidate has.
                raise _Fallback("archive_over_cap", "path records over the cap")
            try:
                types, children = parse_archive_manifest(res.stderr, paths)
            except ValueError as e:
                raise _Fallback("archive_failed", str(e)) from e
            odd = [p for p, kind in types.items() if kind not in ("f", "l", "d")]
            if odd:
                raise _Fallback("unsupported_file_type", odd[0])
            if not res.ok:
                raise _Fallback("archive_failed", "timed out" if res.timed_out else f"exit {res.returncode}")
            entry.state, entry.acknowledged_id = "acknowledged", f"sha256:{digest}"
            manifest = {"types": types, "children": children}
            clone_config = _clone_config(info)
            canonical = json.dumps({
                "base_image_id": info["Image"], "archive_digest": entry.acknowledged_id,
                "prune_manifest": manifest, "clone_config": clone_config,
            }, sort_keys=True, separators=(",", ":"))
            return Snapshot(
                "", "", "sha256:" + hashlib.sha256(canonical.encode()).hexdigest(), entry.op_id,
                time.monotonic() - t0, method="transplant", scan_seconds=timing["scan"],
                base_image_id=info["Image"], archive_path=entry.name,
                archive_digest=entry.acknowledged_id, archive_bytes=size,
                prune_manifest=manifest, clone_config=clone_config, clock=clock,
            )
        except BaseException:
            # Includes cancellation: no caller holds this snapshot yet.
            await settle(self.release(entry))
            raise

    async def capture_commit(self, *, reason: str, started: float, clock: float,
                             scan_seconds: float | None) -> Snapshot:
        """The spec 0004 commit, run with the time left on the clock."""
        try:
            left = clock - time.monotonic()
            if left < 1:
                raise FalconCaptureBlocked(f"no capture time left for a commit after {reason}")
            snapshot = await self._commit(left)
        except FalconCaptureBlocked as e:
            e.fallback_reason, e.scan_seconds = reason, scan_seconds
            e.capture_seconds = time.monotonic() - started
            raise
        snapshot.capture_seconds = time.monotonic() - started
        snapshot.fallback_reason, snapshot.scan_seconds, snapshot.clock = reason, scan_seconds, clock
        return snapshot

    async def _commit(self, timeout: float) -> Snapshot:
        entry = self.ledger.reserve("image", "prevalidation")
        changes: list[str] = []
        for k, v in entry.labels.items():
            changes += ["--change", f"LABEL {k}={v}"]
        t0 = time.monotonic()
        entry.state = "issued"
        try:
            r = await self.cli.run("commit", "--pause=true", *changes,
                                   self.container, entry.name, timeout=timeout)
        finally:
            await settle(self._ensure_unpaused())
        if not r.ok:
            await settle(self.release(entry))
            raise FalconCaptureBlocked(
                "capture timed out" if r.timed_out else f"capture failed: {r.err()}"
            )
        info = await self.inspect(entry.name, kind="image")
        if info is None:
            await settle(self.release(entry))
            raise FalconCaptureBlocked("captured image not found")
        entry.state, entry.acknowledged_id = "acknowledged", info["Id"]
        canonical = json.dumps({
            "Id": info["Id"], "Config": info.get("Config"), "RootFS": info.get("RootFS"),
        }, sort_keys=True, separators=(",", ":"))
        return Snapshot(
            entry.name, info["Id"], "sha256:" + hashlib.sha256(canonical.encode()).hexdigest(),
            entry.op_id, time.monotonic() - t0,
        )

    # -- parity mode (spec 0007) ---------------------------------------------
    async def compare_with_diff(self, snapshot: Snapshot) -> dict[str, Any]:
        """The AC-37 fields for one transplant snapshot. ``void`` when
        ``docker diff`` gives no usable answer."""
        t0 = time.monotonic()
        r = await self.cli.run("diff", self.container, timeout=PARITY_DIFF_SECONDS)
        out: dict[str, Any] = {"diff_seconds": time.monotonic() - t0}
        if not r.ok:
            return {**out, "scan_void_reason": "diff timed out" if r.timed_out else f"diff failed: {r.err()}"}
        try:
            return {**out, **check_scan(r.stdout, snapshot.prune_manifest)}
        except ValueError as e:
            return {**out, "scan_void_reason": str(e)}

    async def capture_reference(self) -> Snapshot:
        """A commit of the same state, to compare a transplant against."""
        return await self._commit(PARITY_COMMIT_SECONDS)

    async def original_snapshot(self) -> Snapshot:
        """The image the candidate was started from, with nothing replayed
        onto it: the original code (spec 0008). Owns no resource."""
        info = await self.inspect(self.container)
        if info is None:
            raise FalconCaptureBlocked("cannot inspect candidate container")
        return Snapshot("", "", info["Image"], "", 0.0, method="transplant",
                        base_image_id=info["Image"], clone_config=_clone_config(info))

    async def _ensure_unpaused(self) -> None:
        info = await self.inspect(self.container)
        if info is not None and info.get("State", {}).get("Paused"):
            r = await self.cli.run("unpause", self.container, timeout=self.cleanup_reserve)
            if not r.ok:
                raise FalconQuarantine(f"candidate container left paused: {r.err()}")

    # -- isolated execution -------------------------------------------------
    async def run_isolated(self, snapshot: Snapshot, *, setup: str, command: str,
                           deadline: float, setup_seconds: float, purpose: str,
                           read_workspace_after: bool = False,
                           probe_files: ProbeFiles | None = None) -> IsolatedResult:
        """Run setup + command in a fresh clone of ``snapshot``.

        ``deadline`` is a monotonic time that already excludes the cleanup
        reserve. The clone is always removed and verified before return.
        """
        entry = self.ledger.reserve("container", purpose)
        t0 = time.monotonic()
        empty = StreamCapture(self.stream_limit)
        result = IsolatedResult("resource_error", None, None, empty, StreamCapture(self.stream_limit),
                                0.0, entry.op_id)
        try:
            result = await self._run_in_clone(entry, snapshot, setup, command, deadline,
                                              setup_seconds, read_workspace_after, probe_files)
        finally:
            result.elapsed_seconds = time.monotonic() - t0
            await settle(self.release(entry))
        return result

    async def _run_in_clone(self, entry: LedgerEntry, snapshot: Snapshot, setup: str,
                            command: str, deadline: float, setup_seconds: float,
                            read_after: bool, probe_files: ProbeFiles | None = None) -> IsolatedResult:
        def remaining() -> float:
            return deadline - time.monotonic()

        t_prepare = time.monotonic()

        def fail(error: str) -> IsolatedResult:
            return IsolatedResult("resource_error", None, None, StreamCapture(self.stream_limit),
                                  StreamCapture(self.stream_limit), 0.0, entry.op_id, error=error,
                                  clone_prepare_seconds=time.monotonic() - t_prepare,
                                  prepare_failed=True)

        transplant = snapshot.method == "transplant"
        files = _probe_files(self.work_dir, probe_files) if probe_files else []
        identity: list[str] = []
        if transplant:
            if snapshot.archive_path:
                files += _prune_files(snapshot.prune_manifest)
            identity = [a for e in snapshot.clone_config["env"] for a in ("-e", e)]
            if snapshot.clone_config["user"]:
                identity += ["-u", snapshot.clone_config["user"]]
        labels = [a for k, v in entry.labels.items() for a in ("--label", f"{k}={v}")]
        entry.state = "issued"
        r = await self.cli.run(
            "create", "--name", entry.name, *labels,
            "--network", "none", "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            *_limit_args(self._host_config or {}), *identity,
            "-w", self.work_dir, "--entrypoint", "sleep",
            snapshot.base_image_id if transplant else snapshot.image_name, "infinity",
            timeout=min(remaining(), 60),
        )
        if not r.ok:
            return fail(f"clone create failed: {r.err()}")
        entry.state, entry.acknowledged_id = "acknowledged", r.stdout.decode().strip()
        r = await self.cli.run("cp", "-", f"{entry.name}:/", stdin=_scripts_tar(setup, command, files),
                               timeout=min(remaining(), 30))
        if not r.ok:
            return fail(f"script transport failed: {r.err()}")
        r = await self.cli.run("start", entry.name, timeout=min(remaining(), 30))
        if not r.ok:
            return fail(f"clone start failed: {r.err()}")
        if transplant and snapshot.archive_path:
            r = await self.cli.run("exec", "-u", "0", entry.name, "bash", "--noprofile", "--norc",
                                   f"{EXEC_DIR}/prune.sh", timeout=min(remaining(), 30))
            if not r.ok:
                return fail(f"clone prune failed (rc={r.returncode}): {r.err()}")
            r = await self.cli.run("cp", "-", f"{entry.name}:/", stdin_path=snapshot.archive_path,
                                   timeout=min(remaining(), 30))
            if not r.ok:
                return fail(f"archive copy failed: {r.err()}")
        prepared = time.monotonic() - t_prepare

        run_task = asyncio.ensure_future(self.cli.stream(
            "exec", "-w", self.work_dir, entry.name,
            "bash", "--noprofile", "--norc", f"{EXEC_DIR}/run.sh",
            timeout=remaining(), limit=self.stream_limit,
        ))
        # One setup clock from the exec: the preamble spends setup time.
        expired: str | None = None  # "environment" | "setup"
        done, _ = await asyncio.wait({run_task}, timeout=max(min(setup_seconds, remaining()), 0))
        if not done:
            probe = await self.read_markers(entry.name)
            if probe is not None and not run_task.done():
                # A file still being sourced reads ``started`` here; the
                # process is alive, so it has not exited: it is slow.
                pre, _ = preamble_outcome(probe)
                if "preamble_status" not in probe:
                    expired = "environment"
                elif pre == "ok" and "setup_status" not in probe:
                    expired = "setup"
                if expired:
                    run_task.cancel()
        try:
            cli, out, err = await run_task
        except asyncio.CancelledError:
            if not expired:
                raise
            cli, out, err = CliResult(None, b"", b"", timed_out=True), StreamCapture(1), StreamCapture(1)

        # The single readback after the run, before the clone is removed.
        markers = await self.read_markers(entry.name)
        if expired == "environment":
            env = environment_record(markers, "timeout") if markers is not None else None
            return self._environment_failed(entry, "timeout", env, prepared)
        pre, _ = preamble_outcome(markers) if markers is not None else (None, None)
        env = environment_record(markers, pre) if markers is not None and pre else None

        def result(status: str, exit_status: int | None, setup_rc: int | None, **kw: Any) -> IsolatedResult:
            return IsolatedResult(status, exit_status, setup_rc, out, err, 0.0, entry.op_id,
                                  environment=env, clone_prepare_seconds=prepared, **kw)

        if expired == "setup":
            return result("setup_timeout", None, None)
        if cli.timed_out:
            return result("timeout", None, None)
        if pre in ("startup_file_failed", "startup_file_exited"):
            return self._environment_failed(entry, pre, env, prepared)
        if markers is not None and pre is None:
            return result("resource_error", None, None, error="clone run script did not start")

        deps = (markers or {}).get("deps_status", b"").decode(errors="replace").strip().split("\t")
        if probe_files is not None and markers is not None:
            # Probe order: dependency check, setup, check again, instrument.
            if deps[0] == "mismatch" and deps[1:2] == ["before"]:
                return result("stale_dependency", None, None, error=f"before setup: {deps[-1]}")
            if deps[0] == "":
                return result("resource_error", None, None, error="dependency check did not run")

        raw = (markers or {}).get("setup_status", b"").strip()
        setup_rc = int(raw) if raw.isdigit() else None
        if setup_rc != 0:
            return result("setup_failed", None, setup_rc,
                          error="setup exited the shell" if setup_rc is None else None)

        if probe_files is not None:
            if deps[0] == "mismatch":
                return result("stale_dependency", None, 0, error=f"after setup: {deps[-1]}")
            if deps[0] == "instrumentation_failed":
                return result("instrumentation_failed", None, 0, error=deps[-1])
            if deps[:2] != ["ok", "after"]:
                return result("resource_error", None, 0, error="dependency check did not finish")

        procs = await self.cli.run("exec", entry.name, "sh", "-c", _PROCS, timeout=10)
        if not procs.ok:
            return result("resource_error", cli.returncode, 0, error="clone process inspection failed")
        left = unexpected_processes(procs.stdout.decode(errors="replace"), allow_idle_tmux=False)
        if left:
            return result("descendants", cli.returncode, 0, leftover=[f"{p.comm}[{p.pid}]" for p in left])

        tar_bytes = None
        if read_after:
            try:
                tar_bytes = await self.read_workspace(entry.name, timeout=max(min(remaining(), 60), 1))
            except FalconCaptureBlocked as e:
                return result("resource_error", cli.returncode, 0, error=str(e))
        return result("completed", cli.returncode, 0, workspace_tar=tar_bytes)

    def _environment_failed(self, entry: LedgerEntry, reason: str,
                            env: dict[str, Any] | None, prepared: float) -> IsolatedResult:
        """Startup failed: stdout and stderr are discarded, setup and command
        never ran, and the workspace read and stability check are skipped."""
        return IsolatedResult("environment_failed", None, None, StreamCapture(self.stream_limit),
                              StreamCapture(self.stream_limit), 0.0, entry.op_id,
                              environment=env, reason=reason, clone_prepare_seconds=prepared)

    async def read_markers(self, container: str, *, timeout: float = 10.0) -> dict[str, bytes] | None:
        """Every marker file of one clone in a single exec, or None when the
        read fails."""
        r = await self.cli.run("exec", container, "sh", "-c", _MARKERS, timeout=timeout)
        return parse_marker_tar(r.stdout) if r.ok else None

    # -- finalization -------------------------------------------------------
    async def release(self, entry: LedgerEntry) -> None:
        """Remove one reserved resource and verify it is gone. Raises
        :class:`FalconQuarantine` when that cannot be established."""
        if entry.state == "removed":
            return
        if entry.kind == "archive":
            try:
                os.unlink(entry.name)
            except FileNotFoundError:
                pass
            except OSError as e:
                entry.error = str(e)
            if os.path.lexists(entry.name):
                entry.state, entry.cleanup = "failed", "unverified"
                raise FalconQuarantine(f"could not remove archive {entry.name}: {entry.error}")
            entry.state, entry.cleanup = "removed", "verified_absent"
            return
        deadline = time.monotonic() + self.cleanup_reserve
        if entry.kind == "container":
            rm = ("rm", "-f", entry.name)
        else:
            rm = ("image", "rm", entry.name)
        last_err = ""
        # A cancelled create/commit may still complete in the daemon: poll
        # until the resource is absent on two consecutive checks.
        clean_checks = 0
        while time.monotonic() < deadline:
            r = await self.cli.run(*rm, timeout=max(deadline - time.monotonic(), 1))
            if not r.ok:
                last_err = r.err()
            if await self._absent(entry, timeout=max(deadline - time.monotonic(), 1)):
                clean_checks += 1
                if clean_checks >= 2:
                    entry.state, entry.cleanup = "removed", "verified_absent"
                    return
            else:
                clean_checks = 0
            await asyncio.sleep(0.25)
        entry.state, entry.cleanup, entry.error = "failed", "unverified", last_err
        raise FalconQuarantine(f"could not remove {entry.kind} {entry.name}: {last_err}")

    async def _absent(self, entry: LedgerEntry, *, timeout: float) -> bool:
        """True only when the daemon positively reports the resource gone.

        Containers are checked by operation label (fast). Images are checked
        by reserved name and acknowledged ID: a label-filtered image listing
        scans every image and takes seconds under the containerd store.
        """
        if entry.kind == "container":
            r = await self.cli.run("ps", "-aq", "--filter", f"label={LABEL_OP}={entry.op_id}",
                                   timeout=timeout)
            return r.ok and not r.stdout.strip()
        for ref in filter(None, (entry.name, entry.acknowledged_id)):
            r = await self.cli.run("image", "inspect", "--format", "{{.Id}}", ref, timeout=timeout)
            if r.ok:
                return False
            err = r.err().lower()
            if r.timed_out or not ("no such image" in err or "not found" in err):
                return False
        return True

    async def reconcile_episode(self) -> list[str]:
        """Release every unsettled ledger entry and sweep labeled leftovers.
        Returns the problems found; raises nothing."""
        problems: list[str] = []
        for entry in sorted(self.ledger.unsettled(), key=lambda e: e.kind != "container"):
            try:
                await self.release(entry)
            except FalconQuarantine as e:
                problems.append(str(e))
        if self._capture_dir is not None:
            shutil.rmtree(self._capture_dir, ignore_errors=True)
            if os.path.exists(self._capture_dir):
                problems.append(f"capture directory remains: {self._capture_dir}")
            self._capture_dir = None
        label = f"label={LABEL_EPISODE}={self.ledger.episode_id}"
        for args in (("ps", "-aq", "--filter", label), ("images", "-q", "--filter", label)):
            r = await self.cli.run(*args, timeout=self.cleanup_reserve)
            if not r.ok:
                problems.append(f"sweep {args[0]} failed: {r.err()}")
            elif r.stdout.strip():
                problems.append(f"labeled {args[0]} remain: {r.stdout.decode().split()}")
        try:
            await self._ensure_unpaused()
        except FalconQuarantine as e:
            problems.append(str(e))
        return problems


def new_episode_id() -> str:
    return uuid.uuid4().hex[:12]


CleanupHook = Callable[[], Awaitable[None]]
