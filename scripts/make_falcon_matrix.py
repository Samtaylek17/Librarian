#!/usr/bin/env python3
"""Write a FALCON development matrix from the task manifest (spec 0010, AC-72).

    python scripts/make_falcon_matrix.py --set calibration --seed 0
    python scripts/make_falcon_matrix.py --set scored --table configs/experiments/falcon/cost_table_v1.json

Calibration matrices hold the 10 calibration tasks on ``falcon_graph`` at one
model seed; the scored matrix holds the 30 scored tasks on the five arms at
seed 0, with the frozen cost table given only to ``falcon``. Every file
carries the frozen base (AC-69), an ``images`` map from the manifest's
checked digests, a ``source`` block, and grouped dispatch (AC-73). The scored
matrix is normally written by ``freeze_falcon_study.py study``. A file is
never overwritten.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from eval_pipeline.benchmarks import falcon_study as study  # noqa: E402

DEFAULT_MANIFEST = study.FALCON_CONFIG_DIR / "dev_tasks.json"


def default_out(set_name: str, seed: int | None) -> Path:
    name = study.calibration_matrix_name(seed) if set_name == "calibration" else study.SCORED_MATRIX
    return REPO_ROOT / study.FALCON_CONFIG_DIR / name


def generate(manifest_path: Path, set_name: str, seed: int | None, table: str | None,
             out: Path | None) -> Path:
    manifest_path = study.resolve(REPO_ROOT, manifest_path)
    manifest = json.loads(manifest_path.read_text())
    snap = manifest["development_dataset"]
    snap_path = study.resolve(REPO_ROOT, snap["snapshot_file"])
    if not snap_path.exists():
        raise study.StudyError(f"snapshot file {snap['snapshot_file']} is missing")
    if study.sha256_file(snap_path) != snap["snapshot_sha256"]:
        raise study.StudyError(f"snapshot file {snap['snapshot_file']} does not match the "
                               f"manifest's {snap['snapshot_sha256']}")
    if table is not None:
        table = study.rel(REPO_ROOT, study.resolve(REPO_ROOT, table))
        if not study.resolve(REPO_ROOT, table).exists():
            raise study.StudyError(f"cost table {table} is missing")
    matrix = study.make_matrix(manifest, manifest_path=study.rel(REPO_ROOT, manifest_path),
                               set_name=set_name, seed=seed, table_path=table)
    return study.write_matrix(out or default_out(set_name, seed), matrix)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--set", required=True, choices=study.SETS, dest="set_name")
    ap.add_argument("--seed", type=int, default=None, help="calibration: 0, 1, or 2")
    ap.add_argument("--table", default=None, help="scored: the frozen cost table")
    ap.add_argument("--out", type=Path, default=None,
                    help="default: configs/experiments/falcon/<canonical name>.yaml")
    args = ap.parse_args(argv)
    try:
        path = generate(args.manifest, args.set_name, args.seed, args.table, args.out)
    except study.StudyError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 1
    print(f"wrote {study.rel(REPO_ROOT, path)} ({study.sha256_file(path)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
