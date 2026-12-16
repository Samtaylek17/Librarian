"""Report on the FALCON related test check (spec 0008, AC-50).

Reads finished, scored episode results and describes, for each FALCON arm, how
often the check ran, what it found, and what it cost. Each new failure is
labelled against scoring as ``real``, ``outdated``, or ``unscored``, and real
failures the check missed are placed by why selection missed them. It sets no
pass mark, and nothing it reads goes back to an agent.

    python -m analysis.falcon_related_report logs/<matrix or episode folder> [--json out.json]
"""

from __future__ import annotations

import argparse
from collections import Counter
import io
import json
from pathlib import Path, PurePosixPath
import re
from statistics import median
import sys
import tarfile

IDLE_WATTS = 121.0  # measured on the idle serving GPU (spec 0008, "Value sourcing")
MIN_SCHEMA = 7  # 6 repeated checks for scratch files and retried slow ones
ARMS = {"validation": "falcon_validation", "prose": "falcon_prose", "fixed": "falcon_graph", "ranked": "falcon"}
LABELS = ("real", "outdated", "unscored")
PLACES = ("changed by benchmark tests", "chosen, not caught", "matched, not chosen", "matched unknown",
          "not matched", "file unknown")
_ADDR = re.compile(r"0x[0-9a-fA-F]+")  # as ``_stable_id`` in the runtime
_DJANGO_ID = re.compile(r"^(\w+) \(([\w.]+)\)")
_TEST_DIRS = {"test", "tests"}


def _stable(test_id: str) -> str:
    return _ADDR.sub("0x?", test_id)


def _base(test_id: str) -> str:
    return test_id.split("[", 1)[0]


class Scoring:
    """One episode's ``tests_status``, matched to check IDs per runner
    (spec 0008, *Calibration report*, "Labels")."""

    def __init__(self, status: dict, runner: str, tests: dict[str, str] | None):
        self.runner, self.tests = runner, tests  # tests: test file path → text, or None
        self.lists = {key: [*(status.get(key) or {}).get("success", []), *(status.get(key) or {}).get("failure", [])]
                      for key in ("PASS_TO_PASS", "FAIL_TO_PASS")}
        self.p2p_failures = list((status.get("PASS_TO_PASS") or {}).get("failure", []))
        self._keys = {key: {self.key(i) for i in ids} - {None} for key, ids in self.lists.items()}
        self._bases = {key: {_base(k) for k in keys} for key, keys in self._keys.items()}
        self._files = {key: {self.file_of(i) for i in ids} - {None} for key, ids in self.lists.items()}

    def key(self, scoring_id: str) -> str | None:
        """A scoring ID in the check's ID form."""
        first = scoring_id.splitlines()[0].strip() if scoring_id.strip() else ""
        if self.runner == "pytest":
            return _stable(first)
        if self.runner == "django":
            m = _DJANGO_ID.match(first)
            if not m:
                return None
            name, where = m[1], m[2]
            return where if where.endswith("." + name) else f"{where}.{name}"
        path = self._sympy_file(first)
        return f"{path}:{first}" if path else None

    def _sympy_file(self, name: str) -> str | None:
        if self.tests is None:
            return None
        pattern = re.compile(rf"^\s*def {re.escape(name)}\b", re.M)
        found = [p for p, text in self.tests.items() if pattern.search(text)]
        return found[0] if len(found) == 1 else None

    def file_of(self, scoring_id: str) -> str | None:
        if self.runner == "pytest":
            return scoring_id.split("::", 1)[0] if "::" in scoring_id else None
        key = self.key(scoring_id)
        if key is None:
            return None
        if self.runner == "sympy":
            return key.rpartition(":")[0]
        if self.tests is None:
            return None
        labels = {p.removeprefix("tests/")[:-3].replace("/", "."): p for p in self.tests if p.startswith("tests/")}
        module = key.rpartition(".")[0]
        best = max((lab for lab in labels if module == lab or module.startswith(lab + ".")), key=len, default=None)
        return labels[best] if best else None

    def _in(self, key: str, check_id: str) -> bool:
        check_id = _stable(check_id)
        if check_id in self._keys[key]:
            return True
        return self.runner == "pytest" and _base(check_id) in self._bases[key]

    def label(self, check_id: str) -> str:
        if check_id.endswith("::import"):
            return "real" if check_id[: -len("::import")] in self._files["PASS_TO_PASS"] else "unscored"
        if self._in("PASS_TO_PASS", check_id):
            return "real"
        return "outdated" if self._in("FAIL_TO_PASS", check_id) else "unscored"

    def caught(self, scoring_id: str, found: set[str]) -> bool:
        key = self.key(scoring_id)
        if key is None:
            return False
        stable = {_stable(i) for i in found}
        return key in stable or (self.runner == "pytest" and _base(key) in {_base(i) for i in stable})


def _test_files(result: Path, falcon: dict) -> dict[str, str] | None:
    """Test files of the initial workspace, from the tar beside the result."""
    name = (falcon.get("initial") or {}).get("artifact")
    tar = result.parent / "falcon" / name if name else None
    if tar is None or not tar.is_file():
        return None
    out = {}
    with tarfile.open(fileobj=io.BytesIO(tar.read_bytes()), mode="r:") as t:
        for m in t:
            path = m.name.lstrip("./")
            if m.isfile() and path.endswith(".py") and _TEST_DIRS & set(PurePosixPath(path).parts[:-1]):
                out[path] = t.extractfile(m).read().decode(errors="replace")
    return out


def load_episodes(paths: list[Path]) -> tuple[list[dict], list[str]]:
    """FALCON episodes under ``paths``, and why other result files were left out."""
    files = sorted({f for p in paths for f in ([p] if p.is_file() else p.rglob("*.json"))
                    if not f.name.endswith(".partial.json") and f.parent.name != "falcon"})
    episodes, left_out, seen = [], [], {}
    for path in files:
        try:
            data = json.loads(path.read_text())
        except ValueError:
            left_out.append(f"{path}: not readable as JSON")
            continue
        raw = data.get("agent_raw_output") if isinstance(data, dict) else None
        falcon = raw.get("falcon") if isinstance(raw, dict) else None
        if not falcon:
            continue
        if falcon.get("schema_version", 0) < MIN_SCHEMA:
            left_out.append(f"{path}: schema {falcon.get('schema_version')}, the report needs {MIN_SCHEMA} or later")
            continue
        arm = ARMS.get(falcon["mode"], falcon["mode"])
        key = (arm, data["task_id"], data.get("seed"))
        if key in seen:
            raise SystemExit(f"two results for {key}:\n  {seen[key]}\n  {path}\nPass only the one that counts.")
        seen[key] = path
        checks = [v.get("related_check") or {} for v in falcon["validations"]]
        runner = next((c["runner"] for c in checks if c.get("runner")), None)
        status = (data.get("eval_metadata") or {}).get("tests_status")
        scoring = None
        if isinstance(status, dict) and runner:
            scoring = Scoring(status, runner, _test_files(path, falcon) if runner != "pytest" else None)
        episodes.append({
            "arm": arm, "task": data["task_id"], "resolved": data.get("passed"),
            "joules": (raw.get("episode_energy_window") or {}).get("joules"),
            "checks": checks, "scoring": scoring,
        })
    return episodes, left_out


def _rate(part: list, whole: list) -> dict:
    return {"count": len(part), "of": len(whole), "tasks": sorted(e["task"] for e in part)}


def _labels(e: dict) -> Counter:
    """Labels of the episode's new failures, pooled over completed checks."""
    found = {i for c in e["completed"] for i in c["new_failures"]}
    return Counter(e["scoring"].label(i) for i in found)


def _misses(e: dict) -> list[dict]:
    """``PASS_TO_PASS`` failures no completed check caught, placed by file."""
    s = e["scoring"]
    found = {i for c in e["completed"] for i in c["new_failures"]}
    chosen = {f["path"] for c in e["completed"] for f in c.get("files", [])}
    matched = {f["path"] for c in e["completed"] for f in c.get("matched_files") or []}
    unrecorded = any("matched_files" not in c for c in e["completed"])
    out = []
    for test in s.p2p_failures:
        if s.caught(test, found):
            continue
        path = s.file_of(test)
        if path is None:
            place = "file unknown"
        elif path in s._files["FAIL_TO_PASS"]:
            place = "changed by benchmark tests"
        elif path in chosen:
            place = "chosen, not caught"
        elif path in matched:
            place = "matched, not chosen"
        elif unrecorded:
            place = "matched unknown"
        else:
            place = "not matched"
        out.append({"test": test, "file": path, "place": place})
    return out


def summarize(episodes: list[dict]) -> dict:
    """The report of one arm."""
    rows = [{**e, "completed": [c for c in e["checks"] if c.get("status") == "completed"]} for e in episodes]

    def found(e: dict) -> bool:
        return any(c["new_failures"] for c in e["completed"])

    def last_found(e: dict) -> bool:
        return bool(e["completed"] and e["completed"][-1]["new_failures"])

    checked = [e for e in rows if e["completed"]]
    resolved = [e for e in rows if e["resolved"] is True]
    unresolved = [e for e in rows if e["resolved"] is False]
    labelled = [e for e in unresolved if e["scoring"] is not None]
    labels = {e["task"]: _labels(e) for e in labelled}
    caught = [e for e in labelled if labels[e["task"]]["real"]]
    no_real = [e for e in labelled if found(e) and not labels[e["task"]]["real"]]
    alarms = [e for e in resolved if last_found(e)]
    misses = {e["task"]: _misses(e) for e in labelled if e["completed"]}
    seconds = [c["total_seconds"] for e in rows for c in e["completed"]]
    all_seconds = sum(c.get("total_seconds") or 0.0 for e in rows for c in e["checks"])
    joules = [e["joules"] for e in rows if e["joules"] is not None]

    def labelled_ids(e: dict, ids: list[str]) -> list[str]:
        return [f"{i} ({e['scoring'].label(i)})" if e["scoring"] else i for i in ids]
    return {
        "episodes": len(rows),
        "not_scored": sorted(e["task"] for e in rows if e["resolved"] is None),
        "unlabelled": sorted(e["task"] for e in unresolved if e["scoring"] is None),
        "never_validated": sorted(e["task"] for e in rows if not e["checks"]),
        "coverage": _rate(checked, rows),
        "skip_reasons": dict(Counter(c["skip_reason"] for e in rows for c in e["checks"]
                                     if c.get("status") == "skipped").most_common()),
        "check_errors": sum(c.get("status") == "error" for e in rows for c in e["checks"]),
        "trigger_rate": _rate([e for e in checked if found(e)], checked),
        "wrong_patches_caught": _rate(caught, labelled),
        "found_only_outdated": _rate([e for e in no_real if set(labels[e["task"]]) == {"outdated"}], labelled),
        "found_only_unscored": _rate([e for e in no_real if set(labels[e["task"]]) == {"unscored"}], labelled),
        "found_outdated_and_unscored": _rate(
            [e for e in no_real if set(labels[e["task"]]) == {"outdated", "unscored"}], labelled),
        "new_failure_labels": {task: dict(c) for task, c in labels.items() if c},
        "false_alarms": {**_rate(alarms, resolved),
                         "tests": {e["task"]: labelled_ids(e, e["completed"][-1]["new_failures"]) for e in alarms}},
        "caught_then_fixed": _rate([e for e in resolved if found(e) and not last_found(e)], resolved),
        "missed_by_selection": {
            "by_place": {p: n for p in PLACES
                         if (n := sum(m["place"] == p for ms in misses.values() for m in ms))},
            "never_checked": sorted(e["task"] for e in labelled if not e["completed"]),
            "tests": {task: ms for task, ms in misses.items() if ms},
        },
        "cost": {
            "median_seconds": median(seconds) if seconds else None,
            "max_seconds": max(seconds, default=None),
            "idle_joules_total": all_seconds * IDLE_WATTS,
            "episode_joules_mean": sum(joules) / len(joules) if joules else None,
            "episodes_with_measured_energy": len(joules),
        },
    }


def render(report: dict, left_out: list[str]) -> str:
    def rate(r: dict) -> str:
        share = f" ({100 * r['count'] / r['of']:.0f}%)" if r["of"] else ""
        return f"{r['count']} of {r['of']}{share}" + (f": {', '.join(r['tasks'])}" if r["tasks"] else "")

    lines = []
    for arm, r in report.items():
        cost, missed = r["cost"], r["missed_by_selection"]
        lines += [
            f"## {arm} ({r['episodes']} episodes)",
            f"Coverage, episodes with a completed check: {rate(r['coverage'])}",
            f"  never validated: {', '.join(r['never_validated']) or 'none'}",
            f"  skip reasons: {r['skip_reasons'] or 'none'}, check errors: {r['check_errors']}",
            f"Trigger rate, of checked episodes: {rate(r['trigger_rate'])}",
            f"Wrong patches caught (a real new failure), of unresolved episodes: {rate(r['wrong_patches_caught'])}",
            f"  found only outdated tests: {rate(r['found_only_outdated'])}",
            f"  found only unscored tests: {rate(r['found_only_unscored'])}",
            *([f"  found outdated and unscored, no real: {rate(r['found_outdated_and_unscored'])}"]
              if r["found_outdated_and_unscored"]["count"] else []),
            *(f"  {task}: {labels}" for task, labels in r["new_failure_labels"].items()),
            f"False alarms, of resolved episodes: {rate(r['false_alarms'])}",
            *(f"  {task}: {test}" for task, tests in r["false_alarms"]["tests"].items() for test in tests),
            f"Caught, then fixed, of resolved episodes: {rate(r['caught_then_fixed'])}",
            "Real failures missed by selection: " + (
                ", ".join(f"{p} {n}" for p, n in missed["by_place"].items()) or "none"),
            *(f"  {task}: {m['test']} ({m['place']})" for task, ms in missed["tests"].items() for m in ms),
            *([f"  unresolved with no completed check, not placed: {', '.join(missed['never_checked'])}"]
              if missed["never_checked"] else []),
            "Seconds per completed check: " + (
                f"median {cost['median_seconds']:.1f}, max {cost['max_seconds']:.1f}"
                if cost["median_seconds"] is not None else "none completed"),
            f"Estimated idle energy of all checks: {cost['idle_joules_total'] / 1000:.1f} kJ",
            "Measured GPU energy per episode: " + (
                f"mean {cost['episode_joules_mean'] / 1000:.1f} kJ"
                if cost["episode_joules_mean"] is not None else "none")
            + f" ({cost['episodes_with_measured_energy']} of {r['episodes']} episodes have a valid energy window)",
            *([f"Not scored, so in no resolved or unresolved count: {', '.join(r['not_scored'])}"]
              if r["not_scored"] else []),
            *([f"Unlabelled (no tests_status), left out of caught and missed: {', '.join(r['unlabelled'])}"]
              if r["unlabelled"] else []),
            "",
        ]
    return "\n".join([*lines, *(f"left out: {x}" for x in left_out)])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path, help="result files, or folders to search")
    ap.add_argument("--json", type=Path, help="also write the report here")
    args = ap.parse_args(argv)
    episodes, left_out = load_episodes(args.paths)
    report = {arm: summarize([e for e in episodes if e["arm"] == arm]) for arm in sorted({e["arm"] for e in episodes})}
    print(render(report, left_out) or "no FALCON results found")
    if args.json:
        args.json.write_text(json.dumps(report, indent=1))
    return 0 if report else 1


if __name__ == "__main__":
    sys.exit(main())
