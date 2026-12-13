"""Describe Reprise overhead using existing matched episode logs, without reruns."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import yaml

from analysis.compare_reprise import check_historical_controls, load_episode


MARKER = "Recent tool results in this workspace. Reuse when sufficient; rerun if you need fresh evidence."


def inspect_episode(path: Path) -> dict:
    data = json.loads(path.read_text())
    roles = defaultdict(Counter)
    decisions = Counter()
    bypass = Counter()
    cd_verbs = Counter()
    examples = {}
    previous_success = {}
    recurrence = Counter()
    summaries = Counter()
    replay_sources = []
    for turn in data.get("llm_calls") or []:
        role = turn["agent_type"]
        stats = turn.get("llm_stats")
        if stats:
            row = roles[role]
            row["calls"] += 1
            for key in ("input_tokens", "cached_tokens", "output_tokens", "duration_seconds"):
                row[key] += stats.get(key) or 0
            row["uncached_tokens"] += (stats.get("input_tokens") or 0) - (stats.get("cached_tokens") or 0)
            row["joules"] += stats.get("joules") or 0
            row["measured_calls"] += stats.get("joules") is not None
            prompt = turn.get("raw_prompt") or ""
            if MARKER in prompt:
                summaries["calls_with_summary_marker"] += 1
                suffix = prompt.rsplit(MARKER, 1)[1].split("<|im_end|>", 1)[0]
                summaries["summary_characters"] += len(MARKER) + len(suffix)
                summaries["summary_entries"] += suffix.count(" | successful | ")
        for obs in turn.get("observations") or []:
            decision = obs.get("ledger_decision")
            if not decision:
                continue
            action, reason = decision["action"], decision["reason"]
            decisions[f"{action}:{reason}"] += 1
            fp = decision.get("fingerprint")
            generation = decision["generation"]
            key = (role, fp)
            args = obs.get("args") or {}
            if action == "bypass":
                command = str(args.get("command") or "")
                verb = command.split()[0] if command.split() else "<empty>"
                label = f'{obs["tool_name"]}:{verb}'
                bypass[label] += 1
                examples.setdefault(label, {"command": command[:400], "path": args.get("path")})
                if obs["tool_name"] == "bash" and verb == "cd":
                    # Text grouping only, not shell parsing or a safety verdict.
                    tail = command.split("&&", 1)[1].strip() if "&&" in command else "<no &&>"
                    cd_verbs[tail.split()[0] if tail.split() else "<empty>"] += 1
            if action == "execute" and fp and key in previous_success:
                if previous_success[key] < generation:
                    recurrence["same_role_success_reexecuted_after_invalidation"] += 1
            if action == "execute" and fp:
                success = (
                    (obs.get("exec_stats") or {}).get("exit_code") == 0
                    if obs["tool_name"] == "bash" else args.get("command") == "view"
                )
                if success:
                    previous_success[key] = generation
                    recurrence["successful_eligible_executions"] += 1
            if action == "replay":
                replay_sources.append({
                    "role": role, "tool": obs["tool_name"], "args": args,
                    "source_agent": decision.get("source_agent"),
                    "source_turn": decision.get("source_turn"),
                })
    return {
        "roles": dict(roles), "decisions": decisions, "bypass_verbs": bypass,
        "bypass_cd_following_verbs": cd_verbs,
        "bypass_examples": examples, "recurrence": recurrence,
        "summaries": summaries, "replays": replay_sources,
    }


def diagnose(spec_path: Path, candidate: Path, controls: Path) -> dict:
    check_historical_controls(candidate, controls)
    matrix = yaml.safe_load(spec_path.read_text())["matrix"]
    tasks = matrix["task_id"]
    if not tasks or len(tasks) != len(set(tasks)) or matrix["seed"] != [0]:
        raise ValueError("expected unique tasks and seed 0")
    totals = {}
    paired = []
    ledger = {key: Counter() for key in (
        "decisions", "bypass_verbs", "bypass_cd_following_verbs", "recurrence", "summaries",
    )}
    examples = {}
    replays = []
    roles = {}
    for arm, root in (("reprise", candidate), ("boad_librarian_caveman", controls)):
        total = Counter()
        by_role = defaultdict(Counter)
        rows = {}
        for task in tasks:
            row = load_episode(root, task, arm, 0)
            rows[task] = row
            for key in ("joules", "output", "cached", "uncached", "calls"):
                total[key] += row[key]
            total["resolved"] += row["passed"]
            files = [p for p in (root / task / f"{arm}_seed0").glob("SWEBenchEvaluator_*.json") if ".partial." not in p.name]
            detail = inspect_episode(files[0])
            for role, stats in detail["roles"].items():
                by_role[role].update(stats)
            if arm == "reprise":
                for key in ledger:
                    ledger[key].update(detail[key])
                for key, example in detail["bypass_examples"].items():
                    examples.setdefault(key, {"task": task, **example})
                replays.extend({"task": task, **replay} for replay in detail["replays"])
            if arm == "boad_librarian_caveman":
                base = candidate_rows[task]
                paired.append({
                    "task": task, "reprise_passed": base["passed"], "caveman_passed": row["passed"],
                    "reprise_joules": base["joules"], "caveman_joules": row["joules"],
                    "extra_joules": base["joules"] - row["joules"],
                    "extra_output_tokens": base["output"] - row["output"],
                    "extra_uncached_tokens": base["uncached"] - row["uncached"],
                    "extra_calls": base["calls"] - row["calls"],
                })
        totals[arm] = total
        roles[arm] = dict(by_role)
        if arm == "reprise":
            candidate_rows = rows
    strata = defaultdict(Counter)
    for row in paired:
        group = f'reprise_{"pass" if row["reprise_passed"] else "fail"}_caveman_{"pass" if row["caveman_passed"] else "fail"}'
        strata[group]["tasks"] += 1
        for key in ("reprise_joules", "caveman_joules", "extra_joules", "extra_output_tokens", "extra_uncached_tokens", "extra_calls"):
            strata[group][key] += row[key]
    return {
        "task_count": len(tasks), "totals": totals, "roles": roles,
        "ledger": ledger, "bypass_examples": examples, "replays": replays,
        "paired_outcome_groups": dict(strata),
        "paired_tasks": sorted(paired, key=lambda row: row["extra_joules"], reverse=True),
        "limitations": [
            "Role and token differences describe observed trajectories, not causal component effects.",
            "Summary character counts are not tokenizer counts or measured energy attribution.",
            "Repeated successful commands after invalidation are diagnostic candidates, not safe replay opportunities.",
            "Successful editor views are inferred from logged view observations; insertion into the ledger is not separately logged.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("controls", type=Path)
    args = parser.parse_args()
    print(json.dumps(diagnose(args.spec, args.candidate, args.controls), indent=2))


if __name__ == "__main__":
    main()
