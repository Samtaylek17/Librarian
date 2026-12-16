"""FALCON probe cost calibration table (spec 0004, "Fixed limits and policy").

The ranked policy divides a probe's separation by its estimated seconds. The
estimate comes from a frozen development table: per cost family, the median
end to end probe execution seconds (ledger reservation, clone creation,
setup, instrumentation, command, and removal; a timed out execution counts at
its actual bounded duration). A family with fewer than five executions uses
the conservative cold start estimate of 60 seconds. With no table at all,
every family uses the cold start, and the episode records that explicitly.

The table is a versioned study input, never updated during an evaluation
episode. Its digest covers every other field, and loading refuses a table
whose digest does not match.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any, Iterable

from eval_pipeline.agents.runtime.falcon_graph import COST_FAMILIES

TABLE_SCHEMA_VERSION = 1
TABLE_RECORD = "falcon_calibration"
COLD_START_SECONDS = 60.0
MIN_SAMPLES = 5
MEASUREMENT_BOUNDARY = (
    "probe_results[].duration_seconds: ledger reservation, clone creation, setup, "
    "instrumentation, command, and clone removal; timed out executions at their "
    "actual bounded duration"
)
SOURCE_MEDIAN = "calibration_median"
SOURCE_COLD = "cold_start"


class CalibrationError(ValueError):
    """The table cannot be used: wrong record, schema, or digest."""


def table_digest(table: dict[str, Any]) -> str:
    body = {k: v for k, v in table.items() if k != "digest"}
    data = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    return "sha256:" + hashlib.sha256(data).hexdigest()


def family_estimate(samples: list[float]) -> tuple[float, str]:
    """The rule from the spec: the median once a family has five executions,
    the cold start estimate before that."""
    if len(samples) >= MIN_SAMPLES:
        return float(median(samples)), SOURCE_MEDIAN
    return COLD_START_SECONDS, SOURCE_COLD


@dataclass(frozen=True)
class CostEstimates:
    """Estimated seconds and their source, per cost family."""

    seconds: dict[str, float]
    sources: dict[str, str]
    digest: str | None  # None: no table, cold start for every family
    path: str | None = None

    @classmethod
    def cold_start(cls) -> "CostEstimates":
        return cls({f: COLD_START_SECONDS for f in COST_FAMILIES},
                   {f: SOURCE_COLD for f in COST_FAMILIES}, None)

    @classmethod
    def from_table(cls, table: dict[str, Any], path: str | None = None) -> "CostEstimates":
        if table.get("record") != TABLE_RECORD:
            raise CalibrationError(f"not a {TABLE_RECORD} record")
        if table.get("schema_version") != TABLE_SCHEMA_VERSION:
            raise CalibrationError(
                f"calibration schema {table.get('schema_version')}, expected {TABLE_SCHEMA_VERSION}")
        if table.get("digest") != table_digest(table):
            raise CalibrationError("calibration digest does not match its contents")
        families = table.get("families") or {}
        seconds, sources = {}, {}
        for fam in COST_FAMILIES:
            samples = [float(s) for s in (families.get(fam) or {}).get("samples_seconds", [])]
            seconds[fam], sources[fam] = family_estimate(samples)
        return cls(seconds, sources, table["digest"], path)

    @classmethod
    def load(cls, path: str | None) -> "CostEstimates":
        if not path:
            return cls.cold_start()
        try:
            table = json.loads(Path(path).read_text())
        except (OSError, ValueError) as e:
            raise CalibrationError(f"cannot read calibration table {path}: {e}") from None
        return cls.from_table(table, str(path))

    def estimate(self, family: str) -> tuple[float, str]:
        return self.seconds.get(family, COLD_START_SECONDS), self.sources.get(family, SOURCE_COLD)

    def to_dict(self) -> dict[str, Any]:
        return {"digest": self.digest, "path": self.path, "cold_start": self.digest is None,
                "seconds": dict(self.seconds), "sources": dict(self.sources)}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CostEstimates":
        """Rebuild the estimates a round recorded, for replay."""
        return cls(dict(d["seconds"]), dict(d["sources"]), d.get("digest"), d.get("path"))


def build_table(executions: Iterable[dict[str, Any]], *, task_ids: list[str],
                episodes: list[dict[str, Any]], excluded: list[str]) -> dict[str, Any]:
    """A frozen table from development probe executions. Each execution
    carries ``cost_family`` and ``duration_seconds``."""
    samples: dict[str, list[float]] = {f: [] for f in COST_FAMILIES}
    statuses: dict[str, dict[str, int]] = {f: {} for f in COST_FAMILIES}
    for x in executions:
        fam, secs = x.get("cost_family"), x.get("duration_seconds")
        if fam not in samples or not isinstance(secs, (int, float)):
            continue
        samples[fam].append(round(float(secs), 3))
        st = str(x.get("status"))
        statuses[fam][st] = statuses[fam].get(st, 0) + 1
    families = {}
    for fam in COST_FAMILIES:
        est, src = family_estimate(samples[fam])
        families[fam] = {
            "samples": len(samples[fam]), "samples_seconds": samples[fam],
            "statuses": dict(sorted(statuses[fam].items())),
            "median_seconds": float(median(samples[fam])) if samples[fam] else None,
            "estimated_seconds": est, "source": src,
        }
    table = {
        "schema_version": TABLE_SCHEMA_VERSION, "record": TABLE_RECORD,
        "measurement_boundary": MEASUREMENT_BOUNDARY,
        "cold_start_seconds": COLD_START_SECONDS, "min_samples": MIN_SAMPLES,
        "families": families, "task_ids": sorted(set(task_ids)),
        "episodes": episodes, "excluded": excluded,
    }
    table["digest"] = table_digest(table)
    return table
