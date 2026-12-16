"""Build the frozen FALCON probe cost table (spec 0004, "Fixed limits and policy").

Reads finished development episodes from any graph arm and writes, per cost
family, every probe execution's end to end seconds, the median, and the
estimate the ranked arm will use: the median once a family has five
executions, the 60 second cold start before that. Pass the result to the
ranked arm with ``--falcon-calibration-path``. Never rebuild it during a
pilot or formal run.

An execution counts when its command ran: ``observed``, ``unknown`` (no
marker, a wrong label, or a nonzero exit), or ``timeout`` at its bounded
duration. Executions that stopped before the command (stale dependency,
setup or environment failure, resource error) are counted in ``excluded``
and add no sample. Parity episodes are left out.

    python -m analysis.falcon_calibration logs/<calibration folder> --out falcon_calibration.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from eval_pipeline.agents.runtime.falcon_calibration import build_table  # noqa: E402

GRAPH_MODES = ("fixed", "ranked")
COUNTED = ("observed", "unknown", "timeout")


def collect(paths: list[Path]) -> tuple[list[dict], list[str], list[dict], list[str]]:
    """Counted executions, task IDs, episode list, and what was left out."""
    files = sorted({f for p in paths for f in ([p] if p.is_file() else p.rglob("*.json"))
                    if not f.name.endswith(".partial.json") and f.parent.name != "falcon"})
    executions, task_ids, episodes, excluded = [], [], [], []
    seen: dict[tuple, Path] = {}
    for path in files:
        try:
            data = json.loads(path.read_text())
        except ValueError:
            continue
        raw = data.get("agent_raw_output") if isinstance(data, dict) else None
        falcon = raw.get("falcon") if isinstance(raw, dict) else None
        if not falcon:
            continue
        task = data.get("task_id")
        if falcon.get("capture_parity"):
            excluded.append(f"{path}: parity episode")
            continue
        if falcon.get("mode") not in GRAPH_MODES:
            continue
        key = (falcon.get("mode"), task, data.get("seed"))
        if key in seen:
            raise SystemExit(f"two results for {key}:\n  {seen[key]}\n  {path}\nPass only the one that counts.")
        seen[key] = path
        counted = 0
        for rnd in falcon.get("rounds", []):
            for x in rnd.get("probe_results", []):
                if x.get("status") in COUNTED:
                    executions.append(x)
                    counted += 1
                else:
                    excluded.append(f"{path}: {x.get('execution_id')} {x.get('cost_family')} "
                                    f"status {x.get('status')}")
        task_ids.append(task)
        episodes.append({"path": str(path), "episode_id": falcon.get("episode_id"), "task_id": task,
                         "mode": falcon.get("mode"), "seed": data.get("seed"), "executions": counted})
    return executions, task_ids, episodes, excluded


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("paths", nargs="+", type=Path, help="episode result files or folders")
    ap.add_argument("--out", type=Path, required=True, help="where to write the table")
    args = ap.parse_args(argv)
    if args.out.exists():
        sys.exit(f"{args.out} exists: a frozen table is never overwritten. Pick a new name.")
    executions, task_ids, episodes, excluded = collect(args.paths)
    if not episodes:
        sys.exit("no graph arm episodes found")
    table = build_table(executions, task_ids=task_ids, episodes=episodes, excluded=excluded)
    args.out.write_text(json.dumps(table, indent=1) + "\n")
    print(f"wrote {args.out} ({table['digest']})")
    print(f"{len(episodes)} episodes, {len(set(task_ids))} tasks, {len(excluded)} left out")
    for fam, f in table["families"].items():
        print(f"  {fam}: {f['samples']} executions, median {f['median_seconds']}, "
              f"estimate {f['estimated_seconds']} s ({f['source']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
