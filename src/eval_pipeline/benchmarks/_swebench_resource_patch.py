"""Monkeypatch the docker SDK inside the swebench harness process.

The patch-evaluation harness runs as a *subprocess* — ``python -m
swebench.harness.run_evaluation`` — which imports the installed ``swebench``
(``docker_build.build_container``). That code calls
``client.containers.create(...)`` with no resource limits, so we cannot reach
it from the parent process. Instead the eval subprocess is bootstrapped to
``install()`` this patch first (see ``SWEBenchEvaluator.evaluate``), which
wraps ``ContainerCollection.create``/``run`` for two jobs:

* Resource limits: merge in limits read from the ``EVAL_RLIMIT_*`` env vars
  (set by ``ResourceLimits.to_env``). ``setdefault`` semantics: we only inject
  a limit the harness didn't already set, so any per-spec value (e.g. pylint
  ``nano_cpus=2e9``) wins over our default.
* Pinned image check (spec 0011, AC-84): when ``EVAL_PINNED_IMAGE_ID`` is set,
  resolve the container's image to an image ID, write
  ``pinned_image_check.json`` to the working directory, and refuse to create
  the container when the ID differs from the expected one.

This is import-safe and version-agnostic — it patches the docker SDK,
not swebench internals.
"""
from __future__ import annotations

import json
import os

PIN_ENV = "EVAL_PINNED_IMAGE_ID"
PIN_CHECK_FILE = "pinned_image_check.json"

_INSTALLED = False


def _image_arg(args: tuple, kw: dict):
    """The image: first positional argument, else the ``image`` keyword."""
    return args[0] if args else kw.get("image")


def check_pinned_image(collection, args: tuple, kw: dict, expected: str) -> None:
    """Write the check file, and raise before creation on any other image."""
    reference = _image_arg(args, kw)
    reference_str = reference if isinstance(reference, str) else getattr(reference, "id", None)
    try:
        seen = collection.client.images.get(reference).id
    except Exception as e:  # noqa: BLE001 - a failed lookup is recorded, then refused
        seen, why = None, f"{type(e).__name__}: {e}"
    else:
        why = None
    with open(PIN_CHECK_FILE, "w") as f:
        json.dump({"reference": reference_str, "expected": expected, "seen": seen}, f)
    if seen is None:
        raise RuntimeError(f"pinned image lookup failed for {reference_str!r}: {why}")
    if seen != expected:
        raise RuntimeError(
            f"pinned image mismatch: {reference_str!r} is {seen}, expected {expected}")


def make_wrappers(orig_create, orig_run, kwargs: dict, expected: str | None):
    """Wrapped ``create`` and ``run``. A wrapped ``run`` reaches the wrapped
    ``create`` through ``self.create``, so a pinned run checks twice."""

    def _merge(call_kwargs: dict) -> dict:
        for k, v in kwargs.items():
            call_kwargs.setdefault(k, v)
        return call_kwargs

    def create(self, *args, **kw):  # noqa: ANN001
        if expected is not None:
            check_pinned_image(self, args, kw, expected)
        return orig_create(self, *args, **_merge(kw))

    def run(self, *args, **kw):  # noqa: ANN001
        if expected is not None:
            check_pinned_image(self, args, kw, expected)
        return orig_run(self, *args, **_merge(kw))

    return create, run


def install() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True

    from eval_pipeline.benchmarks.resources import ResourceLimits

    limits = ResourceLimits.from_env()
    kwargs = limits.create_kwargs()
    expected = os.environ.get(PIN_ENV) or None
    if not kwargs and expected is None:
        return  # nothing to limit and no pin to check

    import docker.models.containers as _c

    create, run = make_wrappers(
        _c.ContainerCollection.create, _c.ContainerCollection.run, kwargs, expected,
    )
    _c.ContainerCollection.create = create
    _c.ContainerCollection.run = run
    if kwargs:
        print(f"[resource-patch] eval containers limited: {limits.describe()}", flush=True)
    if expected is not None:
        print(f"[resource-patch] eval containers must use image {expected}", flush=True)
