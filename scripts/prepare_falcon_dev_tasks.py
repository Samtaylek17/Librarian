#!/usr/bin/env python3
"""Prepare the FALCON development task lists (spec 0004, child spec 0009).

    python scripts/prepare_falcon_dev_tasks.py --out configs/experiments/falcon/dev_tasks.json

Resolves both dataset revisions, writes the development dataset snapshot,
excludes Verified tasks and repeated problem texts, draws 10 calibration and
30 scored tasks in proportion to Verified's repository mix, and keeps only
tasks whose gold patch resolves in the episode image. Every check is appended
to ``<out>.checks.jsonl`` as it happens, so a rerun resumes. Writes the
manifest once; a pool that cannot fill 40 writes ``<out>.blocked.json``
instead and exits 1. Runs only on x86_64 hosts. Nothing is built locally.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from eval_pipeline.benchmarks import falcon_dev_tasks as dev  # noqa: E402

DEV_DATASET = "princeton-nlp/SWE-bench"
VERIFIED_DATASET = "princeton-nlp/SWE-bench_Verified"
SPLIT = "test"
SNAPSHOT_DIR = REPO_ROOT / "configs" / "experiments" / "falcon"


def _revision(name: str) -> str:
    from huggingface_hub import HfApi

    try:
        return HfApi().dataset_info(name).sha
    except Exception as e:  # noqa: BLE001 — AC-66: stop when the hub is unreachable
        raise SystemExit(f"cannot resolve the revision of {name}: {type(e).__name__}: {e}")


def _load(name: str, revision: str) -> list[dict]:
    from datasets import load_dataset

    return [dict(r) for r in load_dataset(name, split=SPLIT, revision=revision)]


def _sha256(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path.resolve())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--docker-host", default=None)
    args = ap.parse_args(argv)

    if platform.machine() != "x86_64":
        raise SystemExit(f"preparation runs only on x86_64 hosts, not {platform.machine()}")
    out: Path = args.out
    if out.exists():
        raise SystemExit(f"{out} exists; the manifest is never rewritten. Pick a new name.")

    dev_rev, ver_rev = _revision(DEV_DATASET), _revision(VERIFIED_DATASET)
    records = _load(DEV_DATASET, dev_rev)
    verified = _load(VERIFIED_DATASET, ver_rev)

    snapshot = SNAPSHOT_DIR / f"swe_bench_test_{dev_rev}.json"
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    if not snapshot.exists():
        tmp = snapshot.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(records))
        tmp.replace(snapshot)
    snapshot_sha = _sha256(snapshot)
    records = json.loads(snapshot.read_text())  # every later step reads the file
    by_id = {r["instance_id"]: r for r in records}

    verified_counts = dev.repo_counts(verified)
    remaining, exclusions = dev.exclude(records, verified)
    order = dev.orders(remaining)

    docker_env = None
    if args.docker_host:
        docker_env = {**os.environ, "DOCKER_HOST": args.docker_host}
    enforce_disk = dev.disk_check_enforced(args.docker_host)
    if not enforce_disk:
        print(f"note: {args.docker_host} is another machine; the {dev.MIN_FREE_GB} GB disk check is skipped")
    log_path = dev.check_log_path(out)
    log = dev.CheckLog(log_path)

    def attempt(iid: str, n: int) -> dev.Attempt:
        print(f"  gold check {iid} (attempt {n})...", flush=True)
        a = dev.gold_check(by_id[iid], snapshot_file=str(snapshot.resolve()), attempt=n,
                           docker_env=docker_env, enforce_disk=enforce_disk)
        print(f"    {a.outcome} in {a.seconds:.0f}s" + (f": {a.reason}" if a.reason else ""), flush=True)
        return a

    try:
        result = dev.draw(order, verified_counts, dev.checker(log, attempt))
    except dev.HostTrouble as e:
        # AC-64: host trouble is not a task outcome. Nothing was logged for
        # this attempt; fix the host and run again to resume.
        print(f"stopped: host trouble before a harness run: {e}", file=sys.stderr)
        print("nothing was logged for this task; fix the host, then rerun the same command", file=sys.stderr)
        return 2

    sources = {
        "development_dataset": {"name": DEV_DATASET, "split": SPLIT, "revision": dev_rev,
                                "snapshot_file": _rel(snapshot), "snapshot_sha256": snapshot_sha},
        "verified_dataset": {"name": VERIFIED_DATASET, "split": SPLIT, "revision": ver_rev},
        "harness_version": importlib.metadata.version("swebench"),
        "python_version": sys.version,
        "arch": platform.machine(),
        "check_log": _rel(log_path),
        "disk_check": {"min_free_gb": dev.MIN_FREE_GB, "enforced": enforce_disk},
    }
    manifest = dev.build_manifest(
        sources=sources, verified_counts=verified_counts, exclusions=exclusions, result=result,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    written = dev.write_manifest(out, manifest)

    checked = [c for cands in result.candidates.values() for c in cands]
    failed = sum(c["outcome"] != dev.PASSED for c in checked)
    print(f"checked {len(checked)} tasks, {failed} skipped; "
          f"calibration {len(result.calibration)}, scored {len(result.scored)}")
    if checked and failed * 2 > len(checked):
        print("warning: more than half of the checked tasks failed the gold check; "
              "report this with the manifest before running calibration (spec 0009, Follow-up).")
    if result.blocked:
        print(f"blocked: {result.blocked}; wrote {written}, no manifest", file=sys.stderr)
        return 1
    print(f"wrote {written} ({manifest['digest']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
