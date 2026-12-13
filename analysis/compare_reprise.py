"""Check the predeclared Reprise gate against complete paired matrix results."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
from statistics import mean, quantiles

import yaml

from analysis.compare_thrift_100 import classify, mcnemar_exact
from scripts.episode_meta import _detect_eval_error


class EvaluationInfrastructureError(ValueError):
    pass


def check_historical_controls(candidate: Path, controls: Path) -> None:
    def identity(root: Path) -> tuple:
        manifest = json.loads((root / "_manifest.json").read_text())
        fingerprint = manifest.get("serving_fingerprint")
        runs = manifest.get("dispatch_runs") or []
        if not fingerprint or not runs or any(
            not run.get("reset_prefix_cache") or run.get("serving_fingerprint") != fingerprint
            for run in runs
        ):
            raise ValueError(f"{root}: expected fingerprinted runs with prefix cache resets")
        return fingerprint, manifest["spec"]["base"]

    if identity(candidate) != identity(controls):
        raise ValueError("candidate and historical controls use different serving or base settings")


def load_episode(root: Path, task: str, arm: str, seed: int) -> dict:
    folder = root / task / f"{arm}_seed{seed}"
    files = sorted(p for p in folder.glob("SWEBenchEvaluator_*.json") if ".partial." not in p.name)
    if len(files) != 1:
        raise ValueError(f"{folder}: expected one final result, found {len(files)}")
    data = json.loads(files[0].read_text())
    if data.get("task_id") != task or data.get("seed") != seed:
        raise ValueError(f"{files[0]}: task or seed does not match the matrix")
    eval_error = _detect_eval_error(data.get("eval_raw_output") or "")
    if eval_error:
        raise EvaluationInfrastructureError(f"{files[0]}: evaluation infrastructure failure ({eval_error})")
    joules = (data.get("energy") or {}).get("total_joules_clean")
    if not isinstance(joules, (int, float)) or not math.isfinite(joules) or joules <= 0:
        raise ValueError(f"{files[0]}: missing or invalid clean joules")
    if not isinstance(data.get("passed"), bool) and not data.get("agent_error"):
        raise ValueError(f"{files[0]}: missing evaluation outcome")
    usage = data.get("token_usage") or {}
    turns = data.get("llm_calls") or []
    counts = Counter()
    for turn in turns:
        for obs in turn.get("observations") or []:
            decision = obs.get("ledger_decision")
            if decision:
                counts[decision["action"]] += 1
                if decision["reason"] in {"potential_mutation", "test_execution"}:
                    counts["invalidation"] += 1
    return {
        "passed": bool(data.get("passed")) and not data.get("agent_error"),
        "joules": joules,
        "output": usage.get("output_tokens") or 0,
        "cached": usage.get("cached_tokens") or 0,
        "uncached": (usage.get("input_tokens") or 0) - (usage.get("cached_tokens") or 0),
        "calls": sum(turn.get("llm_stats") is not None for turn in turns),
        "failure": (
            "stuck" if (data.get("agent_error") or "").startswith("stuck_terminate")
            else classify(data.get("agent_error"))
        ),
        "ledger": counts,
    }


def compare(control: list[dict], candidate: list[dict], *, resamples: int = 10_000) -> dict:
    if not control or len(control) != len(candidate):
        raise ValueError("comparison requires complete matched task pairs")
    rng = random.Random(0)
    pairs = [(a["joules"], b["joules"]) for a, b in zip(control, candidate)]
    samples = []
    for _ in range(resamples):
        base, variant = map(sum, zip(*rng.choices(pairs, k=len(pairs))))
        samples.append(1 - variant / base)
    interval = quantiles(samples, n=100, method="inclusive")
    # Interpolate the 2.5th and 97.5th percentiles.
    low = (interval[1] + interval[2]) / 2
    high = (interval[96] + interval[97]) / 2
    savings = 1 - mean(b for _, b in pairs) / mean(a for a, _ in pairs)
    only_control = sum(a["passed"] and not b["passed"] for a, b in zip(control, candidate))
    only_candidate = sum(b["passed"] and not a["passed"] for a, b in zip(control, candidate))
    return {
        "control_only": only_control,
        "candidate_only": only_candidate,
        "mcnemar_exact_p": mcnemar_exact(only_control, only_candidate),
        "mean_energy_savings": savings,
        "paired_energy_savings_95_ci": [low, high],
        "passes": only_candidate >= only_control and savings >= 0.10 and low > 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("logs", type=Path)
    parser.add_argument("--controls-dir", type=Path, help="Read matched historical controls here")
    args = parser.parse_args()
    matrix = yaml.safe_load(args.spec.read_text())["matrix"]
    tasks = matrix["task_id"]
    if len(tasks) != len(set(tasks)) or matrix["seed"] != [0]:
        parser.error("expected unique task IDs and only seed 0")
    controls = args.controls_dir or args.logs
    caveman_exclusions = []
    caveman_candidate = []
    caveman_control = []
    try:
        if args.controls_dir:
            check_historical_controls(args.logs, controls)
        rows = {
            "reprise": [load_episode(args.logs, task, "reprise", 0) for task in tasks],
            "boad_librarian": [load_episode(controls, task, "boad_librarian", 0) for task in tasks],
        }
        gate = compare(rows["boad_librarian"], rows["reprise"])
        if "boad_librarian_caveman" in matrix["agent"]:
            caveman = rows["boad_librarian_caveman"] = []
            for task, candidate, control in zip(tasks, rows["reprise"], rows["boad_librarian"]):
                try:
                    caveman.append(load_episode(controls, task, "boad_librarian_caveman", 0))
                except EvaluationInfrastructureError:
                    if not args.controls_dir:
                        raise
                    caveman_exclusions.append(task)
                else:
                    caveman_candidate.append(candidate)
                    caveman_control.append(control)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    report = {
        "task_count": len(tasks), "gate": gate, "arms": {},
        "control_source": "historical" if args.controls_dir else "same_matrix",
        "controls_dir": str(controls),
    }
    for arm, episodes in rows.items():
        ledger = Counter()
        for episode in episodes:
            ledger.update(episode["ledger"])
        report["arms"][arm] = {
            "episodes": len(episodes),
            "resolved": sum(row["passed"] for row in episodes),
            "mean_clean_joules": mean(row["joules"] for row in episodes) if episodes else None,
            "totals": {k: sum(row[k] for row in episodes) for k in ("output", "cached", "uncached", "calls")},
            "ledger": dict(ledger),
            "failure_modes": dict(Counter(row["failure"] for row in episodes if row["failure"])),
        }
    if "boad_librarian_caveman" in rows:
        caveman = rows["boad_librarian_caveman"]
        report["caveman_excluded_infrastructure_tasks"] = caveman_exclusions
        report["ledger_vs_caveman"] = (
            {"task_count": len(caveman_candidate),
             **compare(caveman, caveman_candidate)}
            if caveman_candidate else None
        )
        report["caveman_vs_boad_librarian"] = (
            {"task_count": len(caveman),
             "eligible_for_pilot_gate": len(caveman) == len(tasks),
             **compare(caveman_control, caveman)}
            if caveman else None
        )
    print(json.dumps(report, indent=2))
    return 0 if gate["passes"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
