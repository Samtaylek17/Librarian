"""FALCON development task selection (spec 0004, child spec 0009, AC-61 to AC-66).

Draws 10 calibration and 30 scored tasks from SWE-bench tasks outside
Verified, in proportion to Verified's repository mix, in a seeded hash order,
keeping only tasks whose gold patch resolves in the episode image.

The draw is pure: it takes the pool and a ``check`` callback, so tests can
script every outcome. :func:`gold_check` is the real callback (Docker and the
installed harness); :class:`CheckLog` makes an interrupted preparation resume
without checking a task again. ``scripts/prepare_falcon_dev_tasks.py`` wires
the dataset revisions and the snapshot file around it.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Iterable
from urllib.parse import urlparse

SEED = 20261202
SET_SIZES = (("calibration", 10), ("scored", 30))
QUOTA_METHOD = "largest_remainder_verified_share"

PASSED = "passed"
GOLD_FAILED = "gold_failed"
HARNESS_ERROR = "harness_error"
IMAGE_UNAVAILABLE = "image_unavailable"
OUTCOMES = (PASSED, GOLD_FAILED, HARNESS_ERROR, IMAGE_UNAVAILABLE)
MAX_ATTEMPTS = 2  # a harness error is retried once, then the task is skipped

# AC-64: the gold check's harness limits.
GOLD_TEST_TIMEOUT = 900
GOLD_CHECK_LIMIT = 1800


def normalize(text: str) -> str:
    """AC-61: collapse whitespace; no case or Unicode folding."""
    return " ".join((text or "").split())


def hash_key(instance_id: str) -> str:
    """AC-63: the seeded order, ascending by hex digest."""
    return hashlib.sha256(f"{SEED}:{instance_id}".encode()).hexdigest()


def image_name(instance_id: str) -> str:
    return f"swebench/sweb.eval.x86_64.{instance_id.replace('__', '_1776_')}:latest"


# ── Exclusions (AC-61) ───────────────────────────────────────────────────
@dataclass
class Exclusions:
    verified_ids_excluded: int = 0
    duplicate_problem_text: list[dict[str, str]] = field(default_factory=list)
    repeated_in_pool: list[dict[str, str]] = field(default_factory=list)


def exclude(pool: Iterable[dict[str, Any]], verified: Iterable[dict[str, Any]]
            ) -> tuple[list[dict[str, Any]], Exclusions]:
    """Drop Verified IDs, tasks whose normalized problem text equals a
    Verified task's, and, among the rest, every repeat of a problem text but
    the first in hash order. Returns the remaining tasks in hash order."""
    verified = list(verified)
    v_ids = {v["instance_id"] for v in verified}
    v_text: dict[str, str] = {}
    for v in sorted(verified, key=lambda v: v["instance_id"]):
        v_text.setdefault(normalize(v["problem_statement"]), v["instance_id"])
    ex = Exclusions()
    kept: list[dict[str, Any]] = []
    for item in sorted(pool, key=lambda t: hash_key(t["instance_id"])):
        iid = item["instance_id"]
        if iid in v_ids:
            ex.verified_ids_excluded += 1
            continue
        vid = v_text.get(normalize(item["problem_statement"]))
        if vid is not None:
            ex.duplicate_problem_text.append({"id": iid, "verified_id": vid})
            continue
        kept.append(item)
    first: dict[str, str] = {}
    remaining: list[dict[str, Any]] = []
    for item in kept:
        text = normalize(item["problem_statement"])
        if text in first:
            ex.repeated_in_pool.append({"id": item["instance_id"], "kept_id": first[text]})
            continue
        first[text] = item["instance_id"]
        remaining.append(item)
    return remaining, ex


def repo_counts(tasks: Iterable[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for t in tasks:
        counts[t["repo"]] = counts.get(t["repo"], 0) + 1
    return dict(sorted(counts.items()))


def orders(remaining: Iterable[dict[str, Any]]) -> dict[str, list[str]]:
    """AC-63: each repository's whole remaining pool, in hash order."""
    by_repo: dict[str, list[str]] = {}
    for t in remaining:
        by_repo.setdefault(t["repo"], []).append(t["instance_id"])
    return {r: sorted(ids, key=hash_key) for r, ids in sorted(by_repo.items())}


# ── Quotas (AC-62) ───────────────────────────────────────────────────────
def _share(counts: dict[str, int], repo: str, size: int) -> Fraction:
    return Fraction(counts.get(repo, 0) * size, sum(counts.values()))


def quotas(counts: dict[str, int], size: int) -> dict[str, int]:
    """Largest remainder over the Verified repository shares. Ties in
    remainder go to more Verified tasks, then name. Repos with zero omitted."""
    exact = {r: _share(counts, r, size) for r in counts}
    q = {r: int(e) for r, e in exact.items()}  # floor: shares are non negative
    left = size - sum(q.values())
    for r in sorted(counts, key=lambda r: (-(exact[r] - q[r]), -counts[r], r))[:left]:
        q[r] += 1
    order = sorted((r for r in q if q[r]), key=lambda r: (-q[r], r))
    return {r: q[r] for r in order}


# ── Checks and the check log (AC-64, AC-66) ──────────────────────────────
@dataclass
class Attempt:
    """One gold check attempt, one line of the check log."""
    id: str
    attempt: int
    outcome: str
    image_digest: str | None = None
    reason: str | None = None
    seconds: float = 0.0
    at: float = 0.0


AttemptFn = Callable[[str, int], Attempt]


class CheckLog:
    """Append only ``<out>.checks.jsonl``. A rerun reuses its outcomes
    instead of checking again, so an interrupted preparation resumes."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.attempts: dict[str, list[Attempt]] = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    a = Attempt(**json.loads(line))
                    self.attempts.setdefault(a.id, []).append(a)

    def append(self, a: Attempt) -> None:
        self.attempts.setdefault(a.id, []).append(a)
        with open(self.path, "a") as f:
            f.write(json.dumps(asdict(a), sort_keys=True) + "\n")


def _settled(attempts: list[Attempt]) -> bool:
    return bool(attempts) and (attempts[-1].outcome != HARNESS_ERROR or len(attempts) >= MAX_ATTEMPTS)


def checker(log: CheckLog, attempt: AttemptFn) -> Callable[[str], dict[str, Any]]:
    """The ``check`` callback for :func:`draw`: the logged outcome when the
    task is settled, else new attempts (one retry of a harness error)."""

    def check(iid: str) -> dict[str, Any]:
        while not _settled(log.attempts.get(iid, [])):
            n = len(log.attempts.get(iid, [])) + 1
            a = attempt(iid, n)
            a.id, a.attempt = iid, n
            log.append(a)
        runs = log.attempts[iid]
        last = runs[-1]
        return {"id": iid, "outcome": last.outcome, "image": image_name(iid),
                "image_digest": last.image_digest, "reason": last.reason, "attempts": len(runs)}

    return check


# ── The draw (AC-63, AC-65) ──────────────────────────────────────────────
@dataclass
class Draw:
    quotas: dict[str, dict[str, int]] = field(default_factory=dict)
    candidates: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    moves: list[dict[str, Any]] = field(default_factory=list)
    calibration: list[dict[str, str]] = field(default_factory=list)
    scored: list[dict[str, str]] = field(default_factory=list)
    blocked: str | None = None


def draw(order: dict[str, list[str]], verified_counts: dict[str, int],
         check: Callable[[str], dict[str, Any]]) -> Draw:
    """Fill calibration completely, then scored, each repository from where
    it stopped. Unfilled slots move one at a time to the repository with
    untried candidates and the largest remaining share for that set."""
    out = Draw(candidates={r: [] for r in order})
    cursor = {r: 0 for r in order}

    def take(repo: str) -> str | None:
        """Check the repo's next candidates until one passes."""
        ids = order.get(repo, [])
        while cursor[repo] < len(ids):
            iid = ids[cursor[repo]]
            cursor[repo] += 1
            rec = check(iid)
            out.candidates[repo].append(rec)
            if rec["outcome"] == PASSED:
                return iid
        return None

    for set_name, size in SET_SIZES:
        q = quotas(verified_counts, size)
        out.quotas[set_name] = q
        members: list[dict[str, str]] = getattr(out, set_name)
        held: dict[str, int] = {}
        unfilled: list[str] = []
        for repo in q:
            for _ in range(q[repo]):
                iid = take(repo) if repo in cursor else None
                if iid is None:
                    unfilled.append(repo)
                    continue
                members.append({"id": iid, "repo": repo})
                held[repo] = held.get(repo, 0) + 1
        for from_repo in unfilled:
            while True:
                open_repos = [r for r in order if cursor[r] < len(order[r])]
                if not open_repos:
                    out.blocked = f"pool exhausted filling {set_name}"
                    return out
                to = min(open_repos, key=lambda r: (
                    -(_share(verified_counts, r, size) - held.get(r, 0)), -verified_counts.get(r, 0), r))
                _record_move(out.moves, set_name, from_repo, to)
                iid = take(to)
                if iid is not None:
                    members.append({"id": iid, "repo": to})
                    held[to] = held.get(to, 0) + 1
                    break
                # ``to`` ran out too: the same slot moves again.
    return out


def _record_move(moves: list[dict[str, Any]], set_name: str, from_repo: str, to_repo: str) -> None:
    last = moves[-1] if moves else None
    if last and (last["set"], last["from_repo"], last["to_repo"]) == (set_name, from_repo, to_repo):
        last["slots"] += 1
    else:
        moves.append({"set": set_name, "from_repo": from_repo, "to_repo": to_repo, "slots": 1})


# ── Manifest (AC-66) ─────────────────────────────────────────────────────
def manifest_digest(manifest: dict[str, Any]) -> str:
    body = {k: v for k, v in manifest.items() if k not in ("created_at", "digest")}
    data = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    return "sha256:" + hashlib.sha256(data).hexdigest()


def build_manifest(*, sources: dict[str, Any], verified_counts: dict[str, int], exclusions: Exclusions,
                   result: Draw, created_at: str) -> dict[str, Any]:
    m: dict[str, Any] = {
        "schema_version": 1,
        "record": "falcon_dev_tasks",
        "created_at": created_at,
        **sources,
        "seed": SEED,
        "quota_method": QUOTA_METHOD,
        "verified_repo_counts": verified_counts,
        "quotas": result.quotas,
        **asdict(exclusions),
        "candidates": {r: c for r, c in result.candidates.items() if c},
        "moves": result.moves,
        "calibration": result.calibration,
        "scored": result.scored,
    }
    if result.blocked:
        m["blocked"] = result.blocked
    m["digest"] = manifest_digest(m)
    return m


def write_manifest(out: Path, manifest: dict[str, Any]) -> Path:
    """The manifest is written once; a blocked draw writes ``<out>.blocked.json``
    (which may be overwritten) and no manifest."""
    out = Path(out)
    if manifest.get("blocked"):
        path = blocked_path(out)
        path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        return path
    with open(out, "x") as f:  # refuses an existing file
        f.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return out


def blocked_path(out: Path) -> Path:
    return Path(out).with_suffix(".blocked.json")


def check_log_path(out: Path) -> Path:
    return Path(out).with_suffix(".checks.jsonl")


# ── Gold check (AC-64) ───────────────────────────────────────────────────
# Registry answers meaning the image does not exist for this host, as
# `docker pull` prints them ("manifest for ... not found: manifest unknown",
# "pull access denied for ..., repository does not exist", "no matching
# manifest for linux/amd64").
IMAGE_MISSING_MARKERS = ("manifest unknown", "repository does not exist", "pull access denied",
                         "no matching manifest")
MIN_FREE_GB = 20
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


class HostTrouble(RuntimeError):
    """A failure before the harness runs that belongs to the host, not the
    task (AC-64): preparation stops, no check log line is written, and the
    next run checks the task again."""


def image_missing(stderr: str) -> bool:
    text = (stderr or "").lower()
    return any(m in text for m in IMAGE_MISSING_MARKERS)


def disk_check_enforced(docker_host: str | None) -> bool:
    """The free space check reads the local disk, so it runs only when the
    daemon is on this machine: no ``--docker-host``, a unix socket, or a
    loopback address."""
    if not docker_host:
        return True
    url = urlparse(docker_host)
    return url.scheme == "unix" or (url.hostname or "") in LOCAL_HOSTS


def check_disk(docker_env: dict[str, str] | None, docker: Callable, disk_usage: Callable) -> None:
    """Stop when Docker's root directory has under ``MIN_FREE_GB`` free."""
    try:
        info = docker(["info", "--format", "{{.DockerRootDir}}"], docker_env, 60)
    except subprocess.TimeoutExpired:
        raise HostTrouble("docker info timed out") from None
    root = (info.stdout or "").strip()
    if info.returncode != 0 or not root:
        raise HostTrouble(f"docker info failed: {(info.stderr or '').strip()[-300:]}")
    try:
        free = disk_usage(root).free
    except OSError as e:
        raise HostTrouble(f"cannot read free space of {root}: {e}") from None
    if free < MIN_FREE_GB * 10**9:
        raise HostTrouble(f"{free / 10**9:.1f} GB free under {root}, below {MIN_FREE_GB} GB")


def _docker(args: list[str], env: dict[str, str] | None, timeout: float) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *args], capture_output=True, text=True, env=env, timeout=timeout)


def gold_check(sample: dict[str, Any], *, snapshot_file: str, attempt: int,
               docker_env: dict[str, str] | None = None, run: Callable = subprocess.run,
               docker: Callable = _docker, enforce_disk: bool = True,
               disk_usage: Callable = shutil.disk_usage) -> Attempt:
    """Pull the episode image, then run the installed harness with the gold
    patch the way ``SWEBenchEvaluator.evaluate()`` does. Nothing is built
    locally. The gold patch lives only in a temporary predictions file.

    Raises :class:`HostTrouble` for a failure before the harness that is not
    a missing image, so the attempt is never logged."""
    from eval_pipeline.benchmarks.swe_bench import SWEBenchEvaluator, harness_command, write_predictions

    iid = sample["instance_id"]
    image = image_name(iid)
    t0 = time.monotonic()

    def result(outcome: str, digest: str | None = None, reason: str | None = None) -> Attempt:
        return Attempt(iid, attempt, outcome, digest, (reason or "")[-500:] or None,
                       round(time.monotonic() - t0, 3), time.time())

    if enforce_disk:
        check_disk(docker_env, docker, disk_usage)
    try:
        pulled = docker(["pull", image], docker_env, GOLD_CHECK_LIMIT)
    except subprocess.TimeoutExpired:
        raise HostTrouble(f"docker pull of {image} exceeded {GOLD_CHECK_LIMIT}s") from None
    if pulled.returncode != 0:
        err = (pulled.stderr or "").strip()
        if image_missing(err):
            return result(IMAGE_UNAVAILABLE, reason="docker pull: " + err)
        raise HostTrouble(f"docker pull of {image} failed: {err[-500:]}")
    try:
        inspected = docker(["inspect", "--format", "{{json .RepoDigests}}", image], docker_env, 60)
        digests = json.loads(inspected.stdout) if inspected.returncode == 0 else []
    except (subprocess.TimeoutExpired, json.JSONDecodeError):
        digests = []
    digest = next((d.split("@", 1)[1] for d in digests or [] if d.startswith("swebench/")), None)
    if digest is None:
        raise HostTrouble(f"no swebench/ RepoDigests for {image} after pull")

    ev = SWEBenchEvaluator(dataset=snapshot_file)
    if docker_env and docker_env.get("DOCKER_HOST"):
        ev.docker_host = docker_env["DOCKER_HOST"]
    run_id = f"falcon_dev_gold_{iid}_{attempt}"
    with tempfile.TemporaryDirectory(prefix="falcon_gold_") as tmp:
        tmp_path = Path(tmp)
        pred = tmp_path / "predictions.jsonl"
        write_predictions(pred, iid, sample["patch"])
        cmd = harness_command(
            pred_path=pred, run_id=run_id, dataset=snapshot_file, split="test", instance_id=iid,
            test_timeout=GOLD_TEST_TIMEOUT,
            extra=("--namespace", "swebench", "--force_rebuild", "False"),
        )
        try:
            proc = run(cmd, capture_output=True, text=True, cwd=tmp, env=ev.harness_env(),
                       timeout=GOLD_CHECK_LIMIT)
        except subprocess.TimeoutExpired:
            return result(HARNESS_ERROR, digest, f"harness exceeded {GOLD_CHECK_LIMIT}s")
        report = ev._find_per_instance_report(tmp_path, run_id, iid)
        if report is None or iid not in report:
            tail = (getattr(proc, "stderr", "") or "")[-400:]
            return result(HARNESS_ERROR, digest, f"no report (rc={proc.returncode}) {tail}")
    resolved = bool(report[iid].get("resolved"))
    return result(PASSED if resolved else GOLD_FAILED, digest)
