"""Apply the paired resolve and energy gate to a fresh Caveman comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

import yaml

from analysis.compare_reprise import check_historical_controls, compare, load_episode


ARMS = ("boad_librarian", "boad_librarian_caveman")


def build_report(spec_path: Path, logs: Path) -> dict:
    spec = yaml.safe_load(spec_path.read_text())
    matrix = spec["matrix"]
    tasks = matrix["task_id"]
    if not tasks or len(tasks) != len(set(tasks)) or matrix["seed"] != [0]:
        raise ValueError("expected nonempty unique task IDs and only seed 0")
    if len(matrix["agent"]) != 2 or set(matrix["agent"]) != set(ARMS):
        raise ValueError(f"expected exactly these arms: {ARMS}")
    # Also require provenance for a same-matrix comparison. This checks every
    # dispatch used prefix resets and the same serving fingerprint.
    check_historical_controls(logs, logs)
    manifest = json.loads((logs / "_manifest.json").read_text())
    if manifest["spec"] != spec:
        raise ValueError("log manifest does not match the requested matrix spec")
    rows = {
        arm: [load_episode(logs, task, arm, 0) for task in tasks]
        for arm in ARMS
    }
    return {
        "task_count": len(tasks),
        "control_source": "same_matrix",
        "serving_fingerprint": manifest["serving_fingerprint"],
        "gate": compare(rows[ARMS[0]], rows[ARMS[1]]),
        "arms": {
            arm: {
                "episodes": len(episodes),
                "resolved": sum(row["passed"] for row in episodes),
                "mean_clean_joules": mean(row["joules"] for row in episodes),
                "totals": {
                    key: sum(row[key] for row in episodes)
                    for key in ("output", "cached", "uncached", "calls")
                },
            }
            for arm, episodes in rows.items()
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("logs", type=Path)
    args = parser.parse_args()
    try:
        report = build_report(args.spec, args.logs)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))
    return 0 if report["gate"]["passes"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
