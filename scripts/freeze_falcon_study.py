#!/usr/bin/env python3
"""Freeze the FALCON development study (spec 0004, child spec 0010).

Two records, each written once:

    # freeze 1: code, settings, tasks, and the three calibration matrices
    python scripts/freeze_falcon_study.py code --url http://localhost:8000/v1

    # freeze 2: the calibration episodes, the cost table, and the scored matrix
    python scripts/freeze_falcon_study.py study \\
        --code configs/experiments/falcon/freeze_code_v1.json \\
        --episodes logs/falcon_dev_calibration_s0 [logs/falcon_dev_calibration_s1 ...] \\
        --table configs/experiments/falcon/cost_table_v1.json

``run_matrix.py --freeze <record>`` refuses to dispatch when anything has
drifted from the record. There is no override: a change makes a new version.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from eval_pipeline.benchmarks import falcon_study as study  # noqa: E402

LOCK_PATH = Path("scripts/serving/reproduction_lock.json")
DEFAULT_MANIFEST = study.FALCON_CONFIG_DIR / "dev_tasks.json"
PINS_PATH = study.FALCON_CONFIG_DIR / "verified_pins.json"

# Spec 0004, "Measurement and experimental protocol" and the advancement rule.
PRIMARY_MEASURE = "raw_full_window_gpu_joules"
RESOLVE_LOSS_ALLOWED = 0
MIN_SAVING = 0.10
ANALYSIS_SEED = 20261202
BOOTSTRAP_RESAMPLES = 20000

# Spec 0004 follow up, AC-77: the invalid JSON gate.
JSON_GATE_MIN_ROUNDS = 8
JSON_GATE_MAX_RATE = 0.25
NOT_VALID_JSON = "not valid JSON"

INSTRUCTION_ROLES = ("orchestrator", "issue_analyzer", "issue_analyzer_diagnostic",
                     "related_tests_message", "related_tests_reminder")
UPTAKE_ROLES = ("orchestrator", "issue_analyzer")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _get_json(url: str, timeout: float = 10.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        body = json.load(r)
    if not isinstance(body, dict):
        raise study.StudyError(f"{url} returned a non object")
    return body


def experiment_info(url: str) -> dict:
    root = url.rstrip("/").removesuffix("/v1")
    try:
        return _get_json(f"{root}/experiment-info")
    except study.StudyError:
        raise
    except Exception as e:  # noqa: BLE001 — any probe failure stops the freeze
        raise study.StudyError(f"cannot read {root}/experiment-info: {type(e).__name__}: {e}") from e


def worker_problems(info: dict, lock: dict) -> list[str]:
    problems = study.lock_mismatches(info, lock)
    if info.get("gpu_count") != 1:
        problems.append(f"gpu_count: worker has {info.get('gpu_count')!r}, expected 1")
    return problems


# --- code freeze (AC-74) ------------------------------------------------------

def _load_yaml(path: Path) -> dict:
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict):
        raise study.StudyError(f"{path} is not a matrix mapping")
    return data


def check_calibration_matrices(repo: Path, paths: list[Path], manifest: dict) -> tuple[dict, list[dict]]:
    """The three calibration matrices: one per seed, one shared base."""
    want_base = {**study.BASE, "benchmark_dataset": manifest["development_dataset"]["snapshot_file"]}
    entries, problems = [], []
    for path in paths:
        full = study.resolve(repo, path)
        if not full.exists():
            raise study.StudyError(f"calibration matrix {path} is missing; generate it with "
                                   "scripts/make_falcon_matrix.py --set calibration --seed N")
        m = _load_yaml(full)
        seeds = (m.get("matrix") or {}).get("seed")
        src = m.get("source") or {}
        if src.get("set") != "calibration":
            problems.append(f"{path}: source.set is {src.get('set')!r}")
        if src.get("manifest_digest") != manifest["digest"]:
            problems.append(f"{path}: made from manifest {src.get('manifest_digest')}, "
                            f"current {manifest['digest']}")
        if (m.get("matrix") or {}).get("agent") != [study.CALIBRATION_AGENT]:
            problems.append(f"{path}: agents {(m.get('matrix') or {}).get('agent')}")
        if not (isinstance(seeds, list) and len(seeds) == 1):
            problems.append(f"{path}: needs exactly one seed, has {seeds!r}")
            continue
        if m.get("base") != want_base:
            problems.append(f"{path}: base differs from the AC-69 base")
        if m.get("dispatch") != study.DISPATCH:
            problems.append(f"{path}: dispatch {m.get('dispatch')!r}")
        entries.append({"path": study.rel(repo, full), "sha256": study.sha256_file(full),
                        "seed": seeds[0]})
    if sorted(e["seed"] for e in entries) != list(study.CALIBRATION_SEEDS):
        problems.append(f"calibration seeds are {sorted(e['seed'] for e in entries)}, "
                        f"expected {list(study.CALIBRATION_SEEDS)}")
    if problems:
        raise study.StudyError("calibration matrices:\n  " + "\n  ".join(problems))
    return want_base, sorted(entries, key=lambda e: e["seed"])


def build_code_freeze(repo: Path, *, info: dict, lock: dict, manifest_path: Path,
                      matrix_paths: list[Path], dirty: list[str] | None = None,
                      identity: dict | None = None, commit: str | None = None,
                      harness: str | None = None) -> dict:
    dirty = study.dirty_frozen_paths(repo) if dirty is None else dirty
    if dirty:
        raise study.StudyError("uncommitted or untracked changes under the frozen paths; "
                               "commit them first:\n  " + "\n  ".join(dirty))
    problems = worker_problems(info, lock)
    if problems:
        raise study.StudyError("the worker's serving contract does not match the lock:\n  "
                               + "\n  ".join(problems))
    manifest_full = study.resolve(repo, manifest_path)
    manifest = study.load_record(manifest_full, "falcon_dev_tasks")
    snap = manifest["development_dataset"]
    snap_full = study.resolve(repo, snap["snapshot_file"])
    if not snap_full.exists() or study.sha256_file(snap_full) != snap["snapshot_sha256"]:
        raise study.StudyError(f"snapshot file {snap['snapshot_file']} is missing or does not "
                               f"match the manifest's {snap['snapshot_sha256']}")
    base, matrices = check_calibration_matrices(repo, matrix_paths, manifest)
    ident = identity or study.code_identity(repo)
    fields = study.serving_contract(info)
    record = {
        "schema_version": study.SCHEMA_VERSION,
        "record": study.CODE_RECORD,
        "commit": commit or study.git(repo, "rev-parse", "HEAD"),
        "trees": ident["trees"],
        "pyproject_blob": ident["pyproject_blob"],
        "model": {"name": study.MODEL, "lock_entry": lock["models"][study.MODEL],
                  "lock_base_image": lock.get("base_image")},
        "serving_contract": {
            "fields": fields,
            "hash": study.contract_hash(fields),
            "serving_scripts_tree": study.scripts_tree_at(repo, info.get("repository_commit")),
        },
        "base": base,
        "reset_prefix_cache": True,
        "dev_tasks": {"path": study.rel(repo, manifest_full), "digest": manifest["digest"]},
        "snapshot": {"path": snap["snapshot_file"], "sha256": snap["snapshot_sha256"]},
        "harness_version": harness or study.harness_version(),
        "python_version": sys.version,
        "matrices": matrices,
        "rule": {"min_executions": study.MIN_EXECUTIONS, "max_passes": study.MAX_PASSES,
                 "families": list(study.families())},
        "seeds": {"calibration": list(study.CALIBRATION_SEEDS), "scored": study.SCORED_SEED,
                  "order": study.ORDER_SEED},
    }
    return record


def cmd_code(args) -> int:
    repo = REPO_ROOT
    lock = json.loads((repo / LOCK_PATH).read_text())
    info = experiment_info(args.url)
    paths = args.matrices or [study.FALCON_CONFIG_DIR / study.calibration_matrix_name(s)
                              for s in study.CALIBRATION_SEEDS]
    record = build_code_freeze(repo, info=info, lock=lock, manifest_path=args.manifest,
                               matrix_paths=paths)
    n, out = study.next_version(repo / study.FALCON_CONFIG_DIR, "freeze_code_v")
    record["version"] = n
    record["created_at"] = _now()
    record["digest"] = study.record_digest(record)
    study.write_once(out, record)
    print(f"wrote {study.rel(repo, out)} ({record['digest']})")
    if record["serving_contract"]["serving_scripts_tree"] != record["trees"]["scripts"]:
        print("note: the worker runs a commit with another scripts tree; restart it from this "
              "commit (or a later one with the same scripts tree) before dispatch, or "
              "run_matrix.py --freeze will refuse it.")
    return 0


# --- study freeze (AC-75, AC-76, AC-77) ---------------------------------------

def episode_files(dirs: list[Path]) -> list[Path]:
    files: set[Path] = set()
    for d in dirs:
        if d.is_file():
            files.add(d.resolve())
            continue
        if not d.is_dir():
            raise study.StudyError(f"episode folder {d} does not exist")
        files.update(p.resolve() for p in d.rglob("*Evaluator_*.json")
                     if not p.name.endswith(".partial.json") and p.parent.name != "falcon")
    return sorted(files)


def family_counts(files: list[Path], collect, build_table) -> dict[str, int]:
    """AC-76: counted executions per family, through the same functions the
    cost table is built with."""
    if not files:
        return {f: 0 for f in study.families()}
    executions, task_ids, episodes, excluded = collect(files)
    table = build_table(executions, task_ids=task_ids, episodes=episodes, excluded=excluded)
    return {f: table["families"][f]["samples"] for f in study.families()}


def check_passes(passes: list[int], counts_after: dict[int, dict[str, int]]) -> tuple[list[str], list[str]]:
    """AC-76: the passes run must be exactly what the rule asks for. Returns
    (problems, families still under the minimum after the last pass)."""
    problems = []
    if not passes:
        return ["no calibration pass episodes were found"], []
    if passes != list(study.CALIBRATION_SEEDS[:len(passes)]):
        problems.append(f"passes run {['s%d' % p for p in passes]}; passes must start at s0 "
                        "and follow in order")
        return problems, []
    for i, seed in enumerate(passes):
        short = [f for f, n in counts_after[seed].items() if n < study.MIN_EXECUTIONS]
        last = i == len(passes) - 1
        if not short and not last:
            problems.append(f"after s{seed} every family had {study.MIN_EXECUTIONS} executions "
                            f"({counts_after[seed]}), so s{passes[i + 1]} should not have run")
            break
        if short and last and seed != study.CALIBRATION_SEEDS[-1]:
            problems.append(f"after s{seed} {short} are under {study.MIN_EXECUTIONS} executions "
                            f"({counts_after[seed]}); run s{seed + 1} before the study freeze")
    final = counts_after[passes[-1]]
    return problems, [f for f, n in final.items() if n < study.MIN_EXECUTIONS]


def json_gate(episodes: list[dict]) -> dict:
    gen = bad = 0
    for ep in episodes:
        for rnd in (ep["falcon"].get("rounds") or []):
            if rnd.get("generation"):
                gen += 1
                if str(rnd.get("graph_rejection") or "").startswith(NOT_VALID_JSON):
                    bad += 1
    judged = gen >= JSON_GATE_MIN_ROUNDS
    rate = bad / gen if gen else None
    return {"generation_rounds": gen, "not_valid_json": bad, "judged": judged,
            "rate": rate, "passed": (not judged) or rate <= JSON_GATE_MAX_RATE,
            "note": None if judged else "too few"}


def instruction_digests(episodes: list[dict]) -> tuple[dict[str, str], list[str]]:
    seen: dict[str, set[str]] = {}
    for ep in episodes:
        for role in INSTRUCTION_ROLES:
            v = (ep["falcon"].get("instruction_digests") or {}).get(role)
            if v is not None:
                seen.setdefault(role, set()).add(v)
    problems = [f"instruction digest {role} differs between episodes: {sorted(v)}"
                for role, v in seen.items() if len(v) > 1]
    return {r: next(iter(v)) for r, v in sorted(seen.items()) if len(v) == 1}, problems


def recheck_code(repo: Path, code: dict, *, identity: dict | None = None,
                 dirty: list[str] | None = None, harness: str | None = None) -> list[str]:
    problems = []
    ident = identity or study.code_identity(repo)
    if ident["trees"] != code["trees"] or ident["pyproject_blob"] != code["pyproject_blob"]:
        problems.append("the code under the frozen paths changed since the code freeze; "
                        "write a new code freeze and run calibration again from s0")
    dirty = study.dirty_frozen_paths(repo) if dirty is None else dirty
    problems += [f"uncommitted change under a frozen path: {ln}" for ln in dirty]
    snap = code["snapshot"]
    full = study.resolve(repo, snap["path"])
    if not full.exists() or study.sha256_file(full) != snap["sha256"]:
        problems.append(f"snapshot {snap['path']} changed or is missing")
    for m in code["matrices"]:
        full = study.resolve(repo, m["path"])
        if not full.exists() or study.sha256_file(full) != m["sha256"]:
            problems.append(f"calibration matrix {m['path']} changed or is missing")
    if (harness or study.harness_version()) != code["harness_version"]:
        problems.append(f"swebench version changed from {code['harness_version']}")
    return problems


def pinned_grade_problems(data: dict) -> list[str]:
    """Spec 0011, AC-88: an episode with a patch must prove it was graded on its pin."""
    if not data.get("patch"):
        return []
    image = (data.get("eval_metadata") or {}).get("image")
    if not image:
        return ["graded without a pinned image record (eval_metadata.image)"]
    if image.get("image_id") is None or image.get("expected") is None:
        return [f"pinned image record has a null image_id or expected: {image}"]
    problems = []
    if image["image_id"] != image["expected"]:
        problems.append(f"graded on image {image['image_id']}, expected {image['expected']}")
    agent_digest = ((data.get("agent_raw_output") or {}).get("image") or {}).get("digest")
    if image.get("digest") != agent_digest:
        problems.append(f"graded on digest {image.get('digest')}, the agent ran on {agent_digest}")
    return problems


def build_study_freeze(repo: Path, *, code_path: Path, episode_dirs: list[Path], table_path: Path,
                       pins_path: Path, collect, build_table, table_digest,
                       info: dict | None = None, lock: dict | None = None,
                       identity: dict | None = None, dirty: list[str] | None = None,
                       harness: str | None = None) -> tuple[dict, dict]:
    """Every AC-75 check; returns (record without version/digest, scored matrix)."""
    code_full = study.resolve(repo, code_path)
    code = study.load_record(code_full, study.CODE_RECORD)
    problems = recheck_code(repo, code, identity=identity, dirty=dirty, harness=harness)
    if info is not None:
        problems += worker_problems(info, lock or {})
    by_sha = {m["sha256"]: m for m in code["matrices"]}

    # Episodes, by pass.
    episodes: list[dict] = []
    for path in episode_files([study.resolve(repo, d) for d in episode_dirs]):
        try:
            data = json.loads(path.read_text())
        except ValueError:
            problems.append(f"{path}: not valid JSON")
            continue
        raw = data.get("agent_raw_output") or {}
        falcon, sf = raw.get("falcon"), raw.get("study_freeze")
        if not sf:
            problems.append(f"{path}: no study_freeze record (a debug run); pass only frozen "
                            "calibration pass folders")
            continue
        if sf.get("digest") != code["digest"]:
            problems.append(f"{path}: from code freeze {sf.get('digest')}, not {code['digest']}")
            continue
        matrix = by_sha.get(sf.get("matrix_sha256"))
        if matrix is None:
            problems.append(f"{path}: matrix {sf.get('matrix_sha256')} is not a calibration "
                            "matrix of this code freeze")
            continue
        if not falcon:
            continue  # not finished; reported as missing below
        problems += [f"{path}: {p}" for p in pinned_grade_problems(data)]
        episodes.append({"path": path, "task_id": data.get("task_id"), "seed": data.get("seed"),
                         "pass": matrix["seed"], "falcon": falcon})

    planned: dict[int, set[tuple[str, int]]] = {}
    for m in code["matrices"]:
        spec = _load_yaml(study.resolve(repo, m["path"]))
        planned[m["seed"]] = {(t, s) for t in spec["matrix"]["task_id"] for s in spec["matrix"]["seed"]}
    found: dict[int, Counter] = {}
    for ep in episodes:
        found.setdefault(ep["pass"], Counter())[(ep["task_id"], ep["seed"])] += 1
    passes = sorted(found)
    for p in passes:
        extra = set(found[p]) - planned[p]
        dup = [k for k, n in found[p].items() if n > 1]
        missing = sorted(planned[p] - set(found[p]))
        if extra:
            problems.append(f"pass s{p} has episodes not in its matrix: {sorted(extra)}")
        if dup:
            problems.append(f"pass s{p} has two finished episodes for {sorted(dup)}; keep only one")
        if missing:
            problems.append(
                f"pass s{p} is unfinished, no finished episode for {[t for t, _ in missing]}. "
                "Finish it; if a run can never finish (an infra skip, or out of attempts), "
                "write a new code freeze and run calibration again from s0. Never drop a task.")
    if problems:
        raise study.StudyError("\n  ".join(["study freeze refused:"] + problems))

    counts_after = {}
    for i, p in enumerate(passes):
        files = [ep["path"] for ep in episodes if ep["pass"] in passes[:i + 1]]
        counts_after[p] = family_counts(files, collect, build_table)
    rule_problems, cold = check_passes(passes, counts_after)
    if rule_problems:
        raise study.StudyError("\n  ".join(["study freeze refused (AC-76 stopping rule):"] + rule_problems))

    # The table must be built from exactly these episodes.
    table_full = study.resolve(repo, table_path)
    table = json.loads(table_full.read_text())
    if table.get("digest") != table_digest(table):
        raise study.StudyError(f"{table_path}: the table's digest does not match its content")

    def norm(p: str) -> str:
        return str(study.resolve(repo, p).resolve())

    ours = {(str(ep["path"]), ep["task_id"], ep["seed"], ep["falcon"].get("episode_id"))
            for ep in episodes}
    theirs = {(norm(e["path"]), e["task_id"], e["seed"], e["episode_id"])
              for e in table.get("episodes") or []}
    if ours != theirs:
        raise study.StudyError(
            "the cost table was not built from exactly the frozen calibration episodes:\n"
            f"  only in the passes: {sorted(x[1:] for x in ours - theirs)}\n"
            f"  only in the table:  {sorted(x[1:] for x in theirs - ours)}\n"
            "  rebuild it from all pass folders in one call to analysis/falcon_calibration.py")

    digests, digest_problems = instruction_digests(episodes)
    if digest_problems:
        raise study.StudyError("\n  ".join(["study freeze refused:"] + digest_problems))
    gate = json_gate(episodes)
    if not gate["passed"]:
        raise study.StudyError(
            f"invalid JSON gate (AC-77): {gate['not_valid_json']} of {gate['generation_rounds']} "
            f"graph requests were rejected as not valid JSON, more than 1 in 4. Return to "
            "/architect to weigh a parser or graph format change; no study freeze was written.")

    pins_full = study.resolve(repo, pins_path)
    if not pins_full.exists():
        raise study.StudyError(f"{pins_path} is missing; run scripts/pin_falcon_verified.py first")
    pins = study.load_record(pins_full, study.PINS_RECORD)

    manifest = study.load_record(study.resolve(repo, code["dev_tasks"]["path"]), "falcon_dev_tasks")
    if manifest["digest"] != code["dev_tasks"]["digest"]:
        raise study.StudyError("the task manifest changed since the code freeze")
    table_rel = study.rel(repo, table_full)
    scored = study.make_matrix(manifest, manifest_path=code["dev_tasks"]["path"],
                               set_name="scored", table_path=table_rel)

    uptake = Counter()
    for ep in episodes:
        by_role = ((ep["falcon"].get("coverage") or {}).get("validations_by_role") or {})
        for role in UPTAKE_ROLES:
            uptake[role] += int(by_role.get(role, 0))

    record = {
        "schema_version": study.SCHEMA_VERSION,
        "record": study.STUDY_RECORD,
        "code_freeze": {"path": study.rel(repo, code_full), "digest": code["digest"]},
        "calibration": {
            "episodes": [{"path": study.rel(repo, ep["path"]), "sha256": study.sha256_file(ep["path"]),
                          "task_id": ep["task_id"], "seed": ep["seed"]}
                         for ep in sorted(episodes, key=lambda e: (e["seed"], e["task_id"]))],
            "passes_run": passes,
            "counts": counts_after[passes[-1]],
            "cold_start_families": cold,
            "instruction_digests": digests,
            "uptake": {r: uptake[r] for r in UPTAKE_ROLES},
            "json_gate": gate,
        },
        "table": {"path": table_rel, "sha256": study.sha256_file(table_full),
                  "digest": table["digest"]},
        "scored": {"matrix": {"path": str(study.FALCON_CONFIG_DIR / study.SCORED_MATRIX),
                              "sha256": None},
                   "task_ids_digest": study.task_ids_digest(scored["matrix"]["task_id"])},
        "analysis": {"primary_measure": PRIMARY_MEASURE,
                     "advancement": {"resolve_loss_allowed": RESOLVE_LOSS_ALLOWED,
                                     "min_saving": MIN_SAVING},
                     "analysis_seed": ANALYSIS_SEED, "bootstrap_resamples": BOOTSTRAP_RESAMPLES},
        "verified": {"pins": {"path": study.rel(repo, pins_full), "digest": pins["digest"]}},
    }
    return record, scored


def cmd_study(args) -> int:
    from analysis.falcon_calibration import collect
    from eval_pipeline.agents.runtime.falcon_calibration import build_table, table_digest

    repo = REPO_ROOT
    info = lock = None
    if args.url:
        info = experiment_info(args.url)
        lock = json.loads((repo / LOCK_PATH).read_text())
    record, scored = build_study_freeze(
        repo, code_path=args.code, episode_dirs=args.episodes, table_path=args.table,
        pins_path=args.pins, collect=collect, build_table=build_table, table_digest=table_digest,
        info=info, lock=lock)
    matrix_path = repo / record["scored"]["matrix"]["path"]
    study.write_matrix(matrix_path, scored, allow_identical=True)
    record["scored"]["matrix"]["sha256"] = study.sha256_file(matrix_path)
    n, out = study.next_version(repo / study.FALCON_CONFIG_DIR, "freeze_study_v")
    record["version"] = n
    record["created_at"] = _now()
    record["digest"] = study.record_digest(record)
    study.write_once(out, record)
    cal = record["calibration"]
    print(f"wrote {record['scored']['matrix']['path']} ({record['scored']['matrix']['sha256']})")
    print(f"wrote {study.rel(repo, out)} ({record['digest']})")
    print(f"passes run: {['s%d' % p for p in cal['passes_run']]}; executions per family: {cal['counts']}")
    if cal["cold_start_families"]:
        print(f"cold start kept for {cal['cold_start_families']} (under {study.MIN_EXECUTIONS} "
              "executions after s2); report it with the study freeze")
    gate = cal["json_gate"]
    print(f"invalid JSON gate: {gate['not_valid_json']} of {gate['generation_rounds']} "
          f"({'judged' if gate['judged'] else 'too few to judge'})")
    print(f"validation uptake: {cal['uptake']}")
    if not args.url:
        print("note: no --url given, so the worker's serving contract was not checked here; "
              "run_matrix.py --freeze checks it before dispatch")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="stage", required=True)
    c = sub.add_parser("code", help="freeze 1: code, settings, tasks, calibration matrices")
    c.add_argument("--url", required=True, help="a worker, e.g. http://localhost:8000/v1")
    c.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    c.add_argument("--matrices", type=Path, nargs="*", default=None,
                   help="default: the three falcon_dev_calibration_s<seed>.yaml files")
    s = sub.add_parser("study", help="freeze 2: calibration episodes, cost table, scored matrix")
    s.add_argument("--code", type=Path, required=True)
    s.add_argument("--episodes", type=Path, nargs="+", required=True)
    s.add_argument("--table", type=Path, required=True)
    s.add_argument("--pins", type=Path, default=PINS_PATH)
    s.add_argument("--url", default=None, help="optional: also check a worker against the lock")
    args = ap.parse_args(argv)
    try:
        return cmd_code(args) if args.stage == "code" else cmd_study(args)
    except study.StudyError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
