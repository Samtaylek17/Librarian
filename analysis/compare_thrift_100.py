"""Compare the thrift_100 run with the published boad_librarian run on the same ids.

Usage (from the repo root):

    .venv/bin/python analysis/compare_thrift_100.py [thrift_log_dir]

The default thrift log dir is logs/thrift_100 (the old skip rule). Pass
logs/thrift_100_v2 for the rerun with the new skip rule.

Reads final episode JSON only. ``.partial.`` snapshots are ignored.
Prints pass, output tokens, GPU energy, LLM calls, skip/shorten counts,
aborts, and the paired exact McNemar test.
"""
from __future__ import annotations

import collections
import glob
import json
import math
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THRIFT_DIR = os.path.join(ROOT, "logs", "thrift_100")
THRIFT_AGENT = "thrift_seed0"
BASE_DIR = os.path.join(ROOT, "logs", "h200", "qwen36_35b_a3b_500")
BASE_AGENT = "boad_librarian_seed0"


def final_json(d: str) -> str:
    cands = [
        p for p in glob.glob(os.path.join(d, "SWEBenchEvaluator_*.json"))
        if ".partial." not in os.path.basename(p)
    ]
    if len(cands) != 1:
        raise SystemExit(f"expected one final episode json in {d}, found {cands}")
    return cands[0]


def classify(err: str | None) -> str | None:
    """Same buckets as scripts/episode_meta.py::_classify_failure_mode."""
    if not err:
        return None
    core = err.split(" | reeval", 1)[0].strip()
    if not core:
        return None
    if core.startswith(("run_timeout", "TimeoutError")):
        return "timeout"
    if core.startswith("context_window_exceeded"):
        return "context_limit"
    if core.startswith("StuckTerminate"):
        return "stuck"
    return "other_error"


def episode(path: str) -> dict:
    j = json.load(open(path))
    tu = j.get("token_usage") or {}
    en = j.get("energy") or {}
    turns = j.get("llm_calls") or []
    actions = collections.Counter()
    model_calls = 0
    for t in turns:
        act = (t.get("progress_choice") or {}).get("action")
        if act:
            actions[act] += 1
        if act != "skip":  # a skip wake makes no model request
            model_calls += 1
    err = j.get("agent_error")
    return {
        "task": j["task_id"],
        "passed": bool(j.get("passed")),
        "output_tokens": tu.get("output_tokens") or 0,
        "joules": en.get("total_joules_clean") or 0.0,
        "model_calls": model_calls,
        "n_skip": actions.get("skip", 0),
        "n_shorten": actions.get("shorten", 0),
        "abort": classify(err),
        "score": j.get("score"),
    }


def load(root: str, agent: str, ids: list[str] | None = None) -> dict[str, dict]:
    out = {}
    for task in sorted(os.listdir(root)):
        if ids is not None and task not in ids:
            continue
        d = os.path.join(root, task, agent)
        if os.path.isdir(d):
            out[task] = episode(final_json(d))
    return out


def mcnemar_exact(only_a: int, only_b: int) -> float:
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2**n * 2
    return min(1.0, p)


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    mean = lambda key: sum(r[key] for r in rows) / n
    return {
        "n": n,
        "pass": sum(r["passed"] for r in rows),
        "pass_pct": 100 * sum(r["passed"] for r in rows) / n,
        "out_tok_total_M": sum(r["output_tokens"] for r in rows) / 1e6,
        "out_tok_mean_K": mean("output_tokens") / 1e3,
        "energy_total_MJ": sum(r["joules"] for r in rows) / 1e6,
        "energy_mean_kJ": mean("joules") / 1e3,
        "energy_median_kJ": statistics.median(r["joules"] for r in rows) / 1e3,
        "calls_total": sum(r["model_calls"] for r in rows),
        "calls_mean": mean("model_calls"),
        "skips": sum(r["n_skip"] for r in rows),
        "shortens": sum(r["n_shorten"] for r in rows),
        "aborts": sum(1 for r in rows if r["abort"]),
        "abort_modes": dict(collections.Counter(r["abort"] for r in rows if r["abort"])),
    }


def main() -> None:
    thrift_dir = sys.argv[1] if len(sys.argv) > 1 else THRIFT_DIR
    thrift = load(thrift_dir, THRIFT_AGENT)
    print(f"thrift logs: {thrift_dir}")
    ids = sorted(thrift)
    base = load(BASE_DIR, BASE_AGENT, ids=ids)
    if sorted(base) != ids:
        raise SystemExit("baseline is missing some task ids")

    st, sb = summarize(list(thrift.values())), summarize(list(base.values()))
    print(f"{'metric':24s}{'thrift_100':>16s}{'boad_librarian':>18s}")
    for key in st:
        if key == "abort_modes":
            continue
        print(f"{key:24s}{st[key]!s:>16.8}{sb[key]!s:>18.8}")
    print("abort modes  thrift:", st["abort_modes"], " baseline:", sb["abort_modes"])

    only_t = sum(1 for k in ids if thrift[k]["passed"] and not base[k]["passed"])
    only_b = sum(1 for k in ids if base[k]["passed"] and not thrift[k]["passed"])
    both = sum(1 for k in ids if thrift[k]["passed"] and base[k]["passed"])
    neither = len(ids) - both - only_t - only_b
    print()
    print(f"paired: both={both} thrift_only={only_t} baseline_only={only_b} neither={neither}")
    print(f"exact McNemar two-sided p = {mcnemar_exact(only_t, only_b):.3f}")

    e_ratio = statistics.median(thrift[k]["joules"] / base[k]["joules"] for k in ids)
    t_ratio = statistics.median(
        thrift[k]["output_tokens"] / base[k]["output_tokens"] for k in ids
    )
    print(f"paired median ratio thrift/baseline: energy={e_ratio:.3f} output_tokens={t_ratio:.3f}")


if __name__ == "__main__":
    main()
