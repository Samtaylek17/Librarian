#!/usr/bin/env python3
"""Pin the 500 SWE-bench Verified images and dataset for the FALCON pilot
(spec 0004, child spec 0010, AC-79).

    python scripts/pin_falcon_verified.py
    python scripts/pin_falcon_verified.py --check-dev    # compare the 40 development digests, write nothing

Writes ``configs/experiments/falcon/verified_pins.json`` and the Verified
snapshot ``swe_bench_verified_test_<revision>.json`` at the revision recorded
in ``dev_tasks.json``. Each digest comes from a registry ``HEAD`` request on
the ``:latest`` tag, without pulling. A missing manifest writes
``verified_pins.blocked.json`` and exits 1. Network trouble, HTTP 429 and 5xx
are retried 3 times (2, 4, 8 seconds), then the run stops and writes nothing.
Never overwrites the pins file.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import httpx
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from eval_pipeline.benchmarks import falcon_study as study  # noqa: E402

VERIFIED = "princeton-nlp/SWE-bench_Verified"
SPLIT = "test"
REGISTRY = "registry-1.docker.io"
AUTH_URL = "https://auth.docker.io/token"
NAMESPACE = "swebench"
ARCH = "x86_64"
ACCEPT = ", ".join((
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
    "application/vnd.docker.distribution.manifest.v2+json",
))
RETRY_WAITS = (2, 4, 8)
TIMEOUT = httpx.Timeout(connect=10.0, read=30.0, write=10.0, pool=10.0)

DEFAULT_MANIFEST = study.FALCON_CONFIG_DIR / "dev_tasks.json"
DEFAULT_OUT = study.FALCON_CONFIG_DIR / "verified_pins.json"
FULL_MATRIX = Path("configs/experiments/caveman_500.yaml")
PILOT_MATRIX = Path("configs/experiments/reprise_100.yaml")


class RegistryStopped(Exception):
    """Network trouble, 429 or 5xx after every retry: stop, write nothing."""


def repository(task_id: str) -> str:
    return f"{NAMESPACE}/sweb.eval.{ARCH}.{task_id.replace('__', '_1776_')}"


def _with_retry(send: Callable[[], httpx.Response], what: str,
                sleep: Callable[[float], None]) -> httpx.Response:
    last = ""
    for wait in (*RETRY_WAITS, None):
        try:
            resp = send()
        except httpx.TransportError as e:
            last = f"{type(e).__name__}: {e}"
        else:
            if resp.status_code != 429 and resp.status_code < 500:
                return resp
            last = f"HTTP {resp.status_code}"
        if wait is None:
            break
        sleep(wait)
    raise RegistryStopped(f"{what}: {last} after {len(RETRY_WAITS)} retries")


def lookup(client: httpx.Client, task_id: str, *,
           sleep: Callable[[float], None] = time.sleep) -> str | None:
    """The tag's manifest digest, or None when the registry has no manifest."""
    repo = repository(task_id)
    tok = _with_retry(lambda: client.get(AUTH_URL, params={
        "service": "registry.docker.io", "scope": f"repository:{repo}:pull"}),
        f"token for {repo}", sleep)
    if tok.status_code != 200:
        raise RegistryStopped(f"token for {repo}: HTTP {tok.status_code}")
    token = tok.json().get("token") or tok.json().get("access_token")
    resp = _with_retry(lambda: client.head(
        f"https://{REGISTRY}/v2/{repo}/manifests/latest",
        headers={"Authorization": f"Bearer {token}", "Accept": ACCEPT}),
        f"manifest of {repo}:latest", sleep)
    if resp.status_code == 404:
        return None
    if resp.status_code != 200:
        raise RegistryStopped(f"manifest of {repo}:latest: HTTP {resp.status_code}")
    digest = resp.headers.get("Docker-Content-Digest", "")
    if not study.DIGEST_RE.fullmatch(digest):
        raise RegistryStopped(f"manifest of {repo}:latest: no usable Docker-Content-Digest ({digest!r})")
    return digest


def task_lists(repo: Path, manifest: dict) -> tuple[list[str], list[str]]:
    full = yaml.safe_load((repo / FULL_MATRIX).read_text())["matrix"]["task_id"]
    pilot = yaml.safe_load((repo / PILOT_MATRIX).read_text())["matrix"]["task_id"]
    if len(full) != 500 or len(set(full)) != 500:
        raise study.StudyError(f"{FULL_MATRIX} must list 500 unique tasks, it lists "
                               f"{len(set(full))} unique of {len(full)}")
    if len(set(pilot)) != len(pilot) or not set(pilot) <= set(full):
        raise study.StudyError(f"{PILOT_MATRIX}'s tasks must be unique and a subset of the 500")
    dev = {e["id"] for s in ("calibration", "scored") for e in manifest[s]}
    overlap = sorted(dev & set(full))
    if overlap:
        raise study.StudyError(f"development tasks overlap the Verified 500: {overlap}")
    return sorted(full), sorted(pilot)


def write_snapshot(repo: Path, revision: str, task_ids: list[str]) -> tuple[Path, str]:
    path = repo / study.FALCON_CONFIG_DIR / f"swe_bench_verified_test_{revision}.json"
    if not path.exists():
        from datasets import load_dataset

        records = [dict(r) for r in load_dataset(VERIFIED, split=SPLIT, revision=revision)]
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(records))  # the spec 0009 snapshot format
        tmp.replace(path)
    ids = sorted(r["instance_id"] for r in json.loads(path.read_text()))
    if ids != task_ids:
        raise study.StudyError(f"the Verified snapshot at {revision} does not hold exactly the 500 "
                               f"tasks of {FULL_MATRIX}")
    return path, study.sha256_file(path)


def pin(repo: Path, manifest_path: Path, out: Path, client: httpx.Client,
        sleep: Callable[[float], None] = time.sleep, created_at: str | None = None) -> int:
    out = study.resolve(repo, out)
    if out.exists():
        raise study.StudyError(f"{out} exists; pins are never overwritten")
    manifest = study.load_record(study.resolve(repo, manifest_path), "falcon_dev_tasks")
    vd = manifest["verified_dataset"]
    if vd.get("name") != VERIFIED or vd.get("split") != SPLIT:
        raise study.StudyError(f"the manifest's Verified dataset is {vd}, expected {VERIFIED} {SPLIT}")
    task_ids, pilot = task_lists(repo, manifest)
    snapshot, snapshot_sha = write_snapshot(repo, vd["revision"], task_ids)

    images, missing = {}, []
    for i, task in enumerate(task_ids, 1):
        digest = lookup(client, task, sleep=sleep)
        if digest is None:
            missing.append(task)
        else:
            images[task] = digest
        if i % 50 == 0:
            print(f"  {i}/{len(task_ids)} looked up", flush=True)
    if missing:
        blocked = out.with_name(out.stem + ".blocked.json")
        blocked.write_text(json.dumps({"record": "falcon_verified_pins_blocked",
                                       "created_at": created_at or _now(), "missing": missing,
                                       "revision": vd["revision"]}, indent=2) + "\n")
        print(f"blocked: no registry manifest for {len(missing)} tasks; wrote "
              f"{study.rel(repo, blocked)}", file=sys.stderr)
        return 1
    record = {
        "schema_version": study.SCHEMA_VERSION,
        "record": study.PINS_RECORD,
        "dataset": {"name": VERIFIED, "split": SPLIT, "revision": vd["revision"],
                    "snapshot": {"path": study.rel(repo, snapshot), "sha256": snapshot_sha}},
        "task_ids": task_ids,
        "pilot_task_ids": pilot,
        "images": images,
        "method": "registry_head", "registry": REGISTRY, "namespace": NAMESPACE, "arch": ARCH,
        "created_at": created_at or _now(),
    }
    record["digest"] = study.record_digest(record)
    study.write_once(out, record)
    print(f"wrote {study.rel(repo, out)} ({record['digest']})")
    return 0


def check_dev(repo: Path, manifest_path: Path, client: httpx.Client) -> int:
    """One real lookup for the 40 development tasks; prints differences."""
    manifest = study.load_record(study.resolve(repo, manifest_path), "falcon_dev_tasks")
    by_id = {c["id"]: c for cands in manifest["candidates"].values() for c in cands}
    differ = 0
    tasks = sorted(e["id"] for s in ("calibration", "scored") for e in manifest[s])
    for task in tasks:
        got = lookup(client, task)
        want = by_id[task]["image_digest"]
        if got != want:
            differ += 1
            print(f"  {task}: manifest {want}, registry {got} (the tag moved after preparation)")
    print(f"{len(tasks) - differ} of {len(tasks)} development digests match the registry")
    return 0


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--check-dev", action="store_true",
                    help="look up the 40 development tasks and print differences; write nothing")
    args = ap.parse_args(argv)
    try:
        with httpx.Client(timeout=TIMEOUT, follow_redirects=True) as client:
            if args.check_dev:
                return check_dev(REPO_ROOT, args.manifest, client)
            return pin(REPO_ROOT, args.manifest, args.out, client)
    except (study.StudyError, RegistryStopped) as e:
        print(f"stopped: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
