"""Full-episode GPU energy window (spec 0004, AC-9).

Passive boundary instrumentation shared by candidate and control. The start
snapshot is taken after common model bootstrap and idle sampling, before
any method-specific work; the end snapshot after agent execution, patch
collection, and tracked resource cleanup. The window is valid only when
both snapshots carry identical, nonempty serving and GPU identities, one
finite, nondecreasing counter per GPU, and quiescent serving metrics.
Invalid windows keep their raw snapshots and reasons but report no joules:
missing energy stays missing.
"""

from __future__ import annotations

import asyncio
import math
import re
import time
from typing import Any

SCHEMA_VERSION = 1
_METRIC = re.compile(
    r"^vllm:num_requests_(running|waiting)(?:\{[^}]*\})?\s+([0-9.eE+-]+)\s*$", re.M,
)


def metrics_url_for(energy_url: str) -> str:
    return energy_url.removesuffix("/energy") + "/metrics"


def parse_request_counts(text: str) -> dict[str, float]:
    counts: dict[str, float] = {}
    for name, value in _METRIC.findall(text):
        counts[name] = counts.get(name, 0.0) + float(value)
    return counts


async def take_snapshot(energy_url: str | None, *, timeout: float = 5.0) -> dict[str, Any]:
    snap: dict[str, Any] = {"url": energy_url, "t_wall": time.time(), "t_mono": time.monotonic()}
    if not energy_url:
        snap["error"] = "no_energy_url"
        return snap
    try:
        import httpx

        async with httpx.AsyncClient(timeout=httpx.Timeout(timeout)) as hc:
            r = await hc.get(energy_url)
            if r.status_code != 200:
                snap["error"] = f"energy_http_{r.status_code}"
                return snap
            snap["energy"] = r.json()
            m = await hc.get(metrics_url_for(energy_url))
            if m.status_code == 200:
                snap["requests"] = parse_request_counts(m.text)
            else:
                snap["metrics_error"] = f"metrics_http_{m.status_code}"
    except Exception as e:  # noqa: BLE001 — telemetry must not break the run
        snap["error"] = f"{type(e).__name__}: {e}"
    return snap


def _quiescent(snap: dict[str, Any]) -> bool:
    req = snap.get("requests")
    return bool(req) and req.get("running", 1) == 0 and req.get("waiting", 1) == 0


async def take_quiescent_snapshot(energy_url: str | None, *, budget: float = 15.0,
                                  interval: float = 0.5) -> dict[str, Any]:
    """Poll until serving reports zero running and waiting requests, or the
    budget runs out. The returned snapshot records which happened."""
    deadline = time.monotonic() + budget
    snap = await take_snapshot(energy_url)
    while (not _quiescent(snap) and "error" not in snap and "metrics_error" not in snap
           and time.monotonic() < deadline):
        await asyncio.sleep(interval)
        snap = await take_snapshot(energy_url)
    snap["quiescent"] = _quiescent(snap)
    return snap


def _identity(snap: dict[str, Any]) -> tuple | None:
    e = snap.get("energy") or {}
    boot, host, gpus = e.get("serving_boot_id"), e.get("host_boot_id"), e.get("gpu_uuids")
    if not boot or not host or not gpus or not all(gpus):
        return None
    return boot, host, tuple(gpus)


def evaluate_window(start: dict[str, Any], end: dict[str, Any], *,
                    extra_invalid: list[str] | None = None) -> dict[str, Any]:
    """Return the persisted window record with ``valid`` and ``joules``."""
    reasons: list[str] = list(extra_invalid or [])
    for label, snap in (("start", start), ("end", end)):
        if "error" in snap:
            reasons.append(f"{label}_snapshot_error: {snap['error']}")
        if not snap.get("quiescent"):
            reasons.append(f"{label}_not_quiescent")
    id_start, id_end = _identity(start), _identity(end)
    if id_start is None or id_end is None:
        reasons.append("missing_continuity_identity")
    elif id_start != id_end:
        reasons.append("continuity_identity_changed")
    joules = None
    c0 = (start.get("energy") or {}).get("gpus_mJ")
    c1 = (end.get("energy") or {}).get("gpus_mJ")
    n = len(id_start[2]) if id_start else None
    if not isinstance(c0, list) or not isinstance(c1, list) or len(c0) != len(c1) or (
        n is not None and len(c0) != n
    ):
        reasons.append("counter_shape_mismatch")
    else:
        try:
            vals = [(float(a), float(b)) for a, b in zip(c0, c1)]
        except (TypeError, ValueError):
            vals = []
            reasons.append("counter_missing")
        if vals and not all(math.isfinite(a) and math.isfinite(b) for a, b in vals):
            reasons.append("counter_not_finite")
        elif vals and any(b < a for a, b in vals):
            reasons.append("counter_decreased")
        elif vals and not reasons:
            joules = sum(b - a for a, b in vals) / 1000.0
    valid = not reasons and joules is not None
    return {
        "schema_version": SCHEMA_VERSION,
        "valid": valid,
        "joules": joules if valid else None,
        "seconds": end.get("t_mono", 0) - start.get("t_mono", 0),
        "invalid_reasons": reasons,
        "start": start,
        "end": end,
    }
