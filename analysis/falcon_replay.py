"""Replay FALCON diagnostic rounds from their records (spec 0004, AC-7).

For every round that reached probing, recompute each traversal decision
(candidate scores, selected probe, frontier, surviving explanations, and
reason) from the persisted graph, policy, estimates, and probe results, with
no model and no Docker, and report any step that differs from the record.

    python -m analysis.falcon_replay logs/<episode or matrix folder> [--json out.json]

Exits 1 when any replayed round differs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from eval_pipeline.agents.runtime.falcon_calibration import CostEstimates  # noqa: E402
from eval_pipeline.agents.runtime.falcon_graph import replay_round  # noqa: E402


def falcon_records(paths: list[Path]):
    """``(path, falcon dict)`` from result files and ``falcon/falcon.json`` files."""
    files = sorted({f for p in paths for f in ([p] if p.is_file() else p.rglob("*.json"))
                    if not f.name.endswith(".partial.json")})
    for path in files:
        try:
            data = json.loads(path.read_text())
        except ValueError:
            continue
        if not isinstance(data, dict):
            continue
        if path.name == "falcon.json" and "rounds" in data:
            yield path, data
            continue
        raw = data.get("agent_raw_output")
        if isinstance(raw, dict) and isinstance(raw.get("falcon"), dict):
            yield path, raw["falcon"]


def replay(record: dict) -> dict:
    est = record.get("estimates")
    estimate = CostEstimates.from_dict(est).estimate if est else None
    return replay_round(record, estimate)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--json", type=Path, default=None, help="also write every result here")
    args = ap.parse_args(argv)
    out, differ = [], 0
    seen: set[str] = set()
    for path, falcon in falcon_records(args.paths):
        for rnd in falcon.get("rounds", []):
            if rnd.get("round_id") in seen:
                continue  # the same episode as a result file and its falcon.json
            seen.add(rnd.get("round_id"))
            res = {"path": str(path), **replay(rnd)}
            out.append(res)
            if res["replayed"] and not res["matches"]:
                differ += 1
                print(f"DIFFERS {res['round_id']} ({path})")
                for line in res["problems"]:
                    print(f"  {line}")
    replayed = [r for r in out if r["replayed"]]
    print(f"{len(out)} rounds, {len(replayed)} replayed, {differ} differ, "
          f"{len(out) - len(replayed)} had no traversal")
    if args.json:
        args.json.write_text(json.dumps(out, indent=1) + "\n")
    return 1 if differ else 0


if __name__ == "__main__":
    raise SystemExit(main())
