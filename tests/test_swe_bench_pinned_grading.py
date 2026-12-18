"""Spec 0011: grading on the pinned task image."""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from eval_pipeline.benchmarks import _swebench_resource_patch as patch_mod
from eval_pipeline.benchmarks import swe_bench
from eval_pipeline.benchmarks.base import InfraFailure, Sample
from eval_pipeline.benchmarks.swe_bench import (
    HARNESS_BOOTSTRAP, SWEBenchEvaluator, harness_command, pin_reference,
)

HEX = "ab" * 32
D = "sha256:" + HEX
TASK = "sphinx-doc__sphinx-7350"
REPO = f"swebench/sweb.eval.{swe_bench._get_arch()}.sphinx-doc_1776_sphinx-7350"
PIN = f"{REPO}:pin-{HEX}"
IMAGE_ID = "sha256:" + "11" * 32
OTHER_ID = "sha256:" + "22" * 32


# --- a scripted docker CLI ----------------------------------------------------------

class FakeDocker:
    """``_docker_out`` against an in memory tag table."""

    def __init__(self, images: dict[str, str] | None = None, *, fail: str | None = None,
                 pullable: dict[str, str] | None = None):
        self.images = dict(images or {})
        self.pullable = dict(pullable or {})
        self.fail = fail
        self.calls: list[tuple[str, ...]] = []

    async def __call__(self, *args, env=None):
        self.calls.append(args)
        if args[0] == self.fail:
            return 1, "", f"scripted {args[0]} failure"
        if args[:2] == ("image", "inspect"):
            ref = args[-1]
            if ref in self.images:
                return 0, self.images[ref] + "\n", ""
            return 1, "", f"Error: No such image: {ref}"
        if args[0] == "pull":
            if args[1] in self.pullable:
                self.images[args[1]] = self.pullable[args[1]]
                return 0, "", ""
            return 1, "", "manifest unknown"
        if args[0] == "tag":
            src, dst = args[1], args[2]
            if src not in self.images.values():
                return 1, "", "No such image"
            self.images[dst] = src
            return 0, "", ""
        raise AssertionError(f"unexpected docker call {args}")

    def count(self, *prefix):
        return sum(1 for c in self.calls if c[:len(prefix)] == prefix)


@pytest.fixture
def docker(monkeypatch):
    fake = FakeDocker({f"{REPO}@{D}": IMAGE_ID})
    monkeypatch.setattr(swe_bench, "_docker_out", fake)
    return fake


def _sample(task=TASK):
    return Sample(id=task, instruction="fix", metadata={})


def _evaluator(digest=D):
    ev = SWEBenchEvaluator(image_digest=digest)
    ev.docker_host = None
    return ev


# --- AC-90 and the repository rule -------------------------------------------------

def test_pin_reference_matches_the_harness_key():
    from swebench.harness.test_spec.test_spec import make_test_spec

    repo, tag = pin_reference(TASK, D)
    assert (repo, tag) == (REPO, f"pin-{HEX}")
    instance = {"instance_id": TASK, "repo": "sphinx-doc/sphinx", "version": "3.0",
                "base_commit": "x", "patch": "", "test_patch": "", "problem_statement": "",
                "hints_text": "", "created_at": "", "environment_setup_commit": "x",
                "FAIL_TO_PASS": "[]", "PASS_TO_PASS": "[]"}
    assert make_test_spec(instance, namespace="swebench", instance_image_tag=tag).instance_image_key == f"{repo}:{tag}"


@pytest.mark.parametrize("task", ["Foo__bar-1", "django__Django-1"])
def test_pin_reference_refuses_a_task_id_that_is_not_lowercase(task):
    with pytest.raises(ValueError, match="lowercase"):
        pin_reference(task, D)


def test_pin_reference_refuses_a_malformed_digest():
    with pytest.raises(ValueError, match="sha256"):
        pin_reference(TASK, "sha256:abc")


# --- AC-82: setup -------------------------------------------------------------------

class FakeProc:
    def __init__(self, rc=0, out=b"", err=b"", on_start=None, hang=False):
        self.returncode = rc
        self._out, self._err, self._hang = out, err, hang

    async def communicate(self):
        if self._hang:
            await asyncio.sleep(3600)
        return self._out, self._err

    def kill(self):
        self.returncode = -9

    async def wait(self):
        return self.returncode


def _patch_docker_run(monkeypatch, calls):
    async def fake_exec(*cmd, **kw):
        calls.append(cmd)
        return FakeProc()

    async def fake_docker(*args, env=None):
        calls.append(("docker",) + args)

    monkeypatch.setattr(swe_bench.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(swe_bench, "_docker", fake_docker)


async def test_setup_tags_the_pin_and_a_second_call_changes_nothing(monkeypatch, docker):
    _patch_docker_run(monkeypatch, [])
    ev = _evaluator()
    await ev.setup_container(_sample())
    assert docker.images[PIN] == IMAGE_ID
    assert docker.count("pull") == 0
    before = dict(docker.images)
    assert await ev._ensure_pin_tag(_sample(), pull_if_missing=False) == IMAGE_ID
    assert docker.images == before
    assert not any("latest" in a for c in docker.calls for a in c)


async def test_setup_raises_infra_failure_when_tag_fails(monkeypatch, docker):
    _patch_docker_run(monkeypatch, [])
    docker.fail = "tag"
    ev = _evaluator()
    with pytest.raises(InfraFailure, match="docker tag"):
        await ev.setup_container(_sample())
    # The container is registered, so the episode's teardown removes it.
    assert TASK in ev._containers


async def test_setup_never_pulls(monkeypatch):
    fake = FakeDocker({}, pullable={f"{REPO}@{D}": IMAGE_ID})
    monkeypatch.setattr(swe_bench, "_docker_out", fake)
    _patch_docker_run(monkeypatch, [])
    with pytest.raises(InfraFailure, match="inspect"):
        await _evaluator().setup_container(_sample())
    assert fake.count("pull") == 0


async def test_unpinned_setup_touches_no_tag(monkeypatch, docker):
    calls = []
    _patch_docker_run(monkeypatch, calls)
    await _evaluator(None).setup_container(_sample())
    assert docker.calls == []
    assert any(f"{REPO}:latest" in c for c in calls)


# --- AC-83, AC-85, AC-86: evaluate ---------------------------------------------------

class Harness:
    """A scripted harness subprocess: records the command and environment,
    writes the check file and the reports it is told to."""

    def __init__(self, *, check="match", rc=0, report=None, hang=False):
        self.check, self.rc, self.report, self.hang = check, rc, report, hang
        self.cmd = self.env = None

    async def __call__(self, *cmd, cwd=None, env=None, **kw):
        self.cmd, self.env = list(cmd), env
        cwd = Path(cwd)
        if self.check is not None:
            seen = {"match": IMAGE_ID, "mismatch": OTHER_ID, "null": None}[self.check]
            (cwd / patch_mod.PIN_CHECK_FILE).write_text(json.dumps(
                {"reference": PIN, "expected": env.get("EVAL_PINNED_IMAGE_ID"), "seen": seen}))
        run_id = cmd[cmd.index("--run_id") + 1]
        if self.report == "summary":
            (cwd / f"agent.{run_id}.json").write_text(json.dumps({"resolved_ids": [TASK]}))
        return FakeProc(rc=self.rc, err=b"boom", hang=self.hang)


PATHS = {
    "timeout": dict(hang=True),
    "nonzero_rc": dict(rc=1),
    "no_report": dict(),
    "summary_only": dict(report="summary"),
}


def _run_eval(monkeypatch, ev, harness, patch="diff --git a/x b/x"):
    monkeypatch.setattr(swe_bench.asyncio, "create_subprocess_exec", harness)
    ev.eval_config.timeout = 0.2
    return ev.evaluate(_sample(), patch)


@pytest.mark.parametrize("path", PATHS)
async def test_pinned_evaluate_records_the_image_on_every_path(monkeypatch, docker, path):
    harness = Harness(**PATHS[path])
    result = await _run_eval(monkeypatch, _evaluator(), harness)
    assert result.metadata["image"] == {"reference": PIN, "digest": D,
                                        "expected": IMAGE_ID, "image_id": IMAGE_ID}
    assert result.passed == (path == "summary_only")


@pytest.mark.parametrize("check", ["mismatch", "null", None])
@pytest.mark.parametrize("path", PATHS)
async def test_pinned_evaluate_refuses_an_unproven_grade(monkeypatch, docker, path, check):
    harness = Harness(check=check, **PATHS[path])
    with pytest.raises(InfraFailure):
        await _run_eval(monkeypatch, _evaluator(), harness)


async def test_pinned_evaluate_passes_the_pin_flags_and_env(monkeypatch, docker):
    harness = Harness(report="summary")
    await _run_eval(monkeypatch, _evaluator(), harness)
    cmd = harness.cmd
    i = cmd.index("--namespace")
    assert cmd[i:i + 6] == ["--namespace", "swebench", "--instance_image_tag", f"pin-{HEX}",
                            "--cache_level", "instance"]
    assert harness.env["EVAL_PINNED_IMAGE_ID"] == IMAGE_ID
    assert not any("latest" in a for a in cmd)
    assert docker.images[PIN] == IMAGE_ID and docker.count("pull") == 0


async def test_evaluate_pulls_a_missing_pin_by_digest(monkeypatch):
    fake = FakeDocker({}, pullable={f"{REPO}@{D}": IMAGE_ID})
    monkeypatch.setattr(swe_bench, "_docker_out", fake)
    await _run_eval(monkeypatch, _evaluator(), Harness(report="summary"))
    assert fake.calls.count(("pull", f"{REPO}@{D}")) == 1
    assert fake.images[PIN] == IMAGE_ID


async def test_evaluate_raises_when_the_pull_fails(monkeypatch):
    fake = FakeDocker({})
    monkeypatch.setattr(swe_bench, "_docker_out", fake)
    harness = Harness()
    with pytest.raises(InfraFailure, match="pull"):
        await _run_eval(monkeypatch, _evaluator(), harness)
    assert harness.cmd is None  # the harness never started


async def test_evaluate_computes_the_expected_id_itself(monkeypatch, docker):
    _patch_docker_run(monkeypatch, [])
    ev = _evaluator()
    await ev.setup_container(_sample())
    inspects = docker.count("image", "inspect")
    # The host now holds different bytes under the digest's ID lookup: evaluate
    # must see that, never reuse the setup value.
    docker.images[f"{REPO}@{D}"] = OTHER_ID
    harness = Harness(report="summary")
    with pytest.raises(InfraFailure):
        await _run_eval(monkeypatch, ev, harness)
    assert docker.count("image", "inspect") > inspects
    assert harness.env["EVAL_PINNED_IMAGE_ID"] == OTHER_ID


async def test_empty_patch_never_prepares_a_pin(monkeypatch, docker):
    result = await _evaluator().evaluate(_sample(), "")
    assert docker.calls == [] and not result.passed and result.metadata == {}


def test_unpinned_command_and_env_are_unchanged(monkeypatch):
    # Recorded fixture: the command and environment before spec 0011.
    monkeypatch.setenv("PYTHONPATH", "/x")
    ev = _evaluator(None)
    cmd = harness_command(pred_path=Path("/t/p.jsonl"), run_id="eval_1", dataset=ev.dataset,
                          split="test", instance_id=TASK, test_timeout=5400)
    assert cmd == [sys.executable, "-c", HARNESS_BOOTSTRAP,
                   "--predictions_path", "/t/p.jsonl", "--run_id", "eval_1",
                   "--dataset_name", "princeton-nlp/SWE-bench_Verified", "--split", "test",
                   "--instance_ids", TASK, "--max_workers", "1", "--timeout", "5400"]
    expected = dict(os.environ)
    expected.update(ev.resource_limits.to_env())
    expected["PYTHONPATH"] = str(Path(swe_bench.__file__).resolve().parents[2]) + os.pathsep + "/x"
    assert ev.harness_env() == expected
    assert "EVAL_PINNED_IMAGE_ID" not in ev.harness_env()


async def test_unpinned_evaluate_is_unchanged(monkeypatch, docker):
    harness = Harness(check=None, report="summary")
    result = await _run_eval(monkeypatch, _evaluator(None), harness)
    assert docker.calls == []
    assert not {"--namespace", "--instance_image_tag", "--cache_level"} & set(harness.cmd)
    assert "EVAL_PINNED_IMAGE_ID" not in harness.env
    assert "image" not in result.metadata and result.passed
    for path, kw in PATHS.items():
        if path == "summary_only":
            continue
        result = await _run_eval(monkeypatch, _evaluator(None), Harness(check=None, **kw))
        assert result.metadata == {}, path


# --- AC-84: the check inside the harness --------------------------------------------

class FakeImages:
    def __init__(self, ids: dict[str, str] | None = None, raises=False):
        self.ids, self.raises = ids or {}, raises

    def get(self, ref):
        if self.raises:
            raise RuntimeError("daemon gone")
        return type("Img", (), {"id": self.ids[ref]})()


class FakeCollection:
    def __init__(self, images):
        self.client = type("Client", (), {"images": images})()


def _wrapped(created, kwargs=None, expected=IMAGE_ID):
    def orig_create(self, *a, **kw):
        created.append((a, kw))
        return "container"

    def orig_run(self, *a, **kw):
        return self.create(*a, **kw)

    return patch_mod.make_wrappers(orig_create, orig_run, kwargs or {}, expected)


def _check(tmp_path):
    return json.loads((tmp_path / patch_mod.PIN_CHECK_FILE).read_text())


@pytest.mark.parametrize("by", ["keyword", "positional"])
def test_wrapper_creates_on_the_pinned_image(tmp_path, monkeypatch, by):
    monkeypatch.chdir(tmp_path)
    created = []
    create, _ = _wrapped(created, kwargs={"pids_limit": 1})
    coll = FakeCollection(FakeImages({PIN: IMAGE_ID}))
    args, kw = ((PIN,), {}) if by == "positional" else ((), {"image": PIN})
    assert create(coll, *args, **kw) == "container"
    assert created and created[0][1]["pids_limit"] == 1
    assert _check(tmp_path) == {"reference": PIN, "expected": IMAGE_ID, "seen": IMAGE_ID}


def test_wrapper_refuses_another_image_before_create(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    created = []
    create, _ = _wrapped(created)
    with pytest.raises(RuntimeError, match="mismatch"):
        create(FakeCollection(FakeImages({PIN: OTHER_ID})), image=PIN)
    assert created == []
    assert _check(tmp_path)["seen"] == OTHER_ID


def test_wrapper_refuses_when_lookup_fails(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    created = []
    create, _ = _wrapped(created)
    with pytest.raises(RuntimeError, match="lookup failed"):
        create(FakeCollection(FakeImages(raises=True)), image=PIN)
    assert created == [] and _check(tmp_path)["seen"] is None


def test_wrapped_run_checks_through_wrapped_create(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    created = []
    create, run = _wrapped(created)
    coll = FakeCollection(FakeImages({PIN: IMAGE_ID}))
    coll.create = lambda *a, **kw: create(coll, *a, **kw)
    assert run(coll, PIN) == "container"
    assert _check(tmp_path)["seen"] == IMAGE_ID


def test_install_checks_even_without_limits(tmp_path, monkeypatch):
    import docker.models.containers as c

    monkeypatch.chdir(tmp_path)
    for k in list(os.environ):
        if k.startswith("EVAL_RLIMIT_"):
            monkeypatch.delenv(k)
    monkeypatch.setenv(patch_mod.PIN_ENV, IMAGE_ID)
    monkeypatch.setattr(patch_mod, "_INSTALLED", False)
    orig = c.ContainerCollection.create
    monkeypatch.setattr(c.ContainerCollection, "create", orig)
    monkeypatch.setattr(c.ContainerCollection, "run", c.ContainerCollection.run)
    patch_mod.install()
    assert c.ContainerCollection.create is not orig
    with pytest.raises(RuntimeError, match="mismatch"):
        c.ContainerCollection.create(FakeCollection(FakeImages({PIN: OTHER_ID})), image=PIN)


def test_install_is_a_no_op_without_limits_or_pin(monkeypatch):
    import docker.models.containers as c

    for k in list(os.environ):
        if k.startswith("EVAL_RLIMIT_"):
            monkeypatch.delenv(k)
    monkeypatch.delenv(patch_mod.PIN_ENV, raising=False)
    monkeypatch.setattr(patch_mod, "_INSTALLED", False)
    orig = c.ContainerCollection.create
    monkeypatch.setattr(c.ContainerCollection, "create", orig)
    patch_mod.install()
    assert c.ContainerCollection.create is orig


# --- AC-87 -------------------------------------------------------------------------

def test_no_code_tags_or_removes_latest():
    src = Path(swe_bench.__file__).resolve().parents[1]
    for path in src.rglob("*.py"):
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if ('"tag"' in line or '"rmi"' in line) and "latest" in line:
                pytest.fail(f"{path}:{n} names :latest in a tag or rmi call")
            if '"rmi"' in line and "pin-" in line:
                pytest.fail(f"{path}:{n} removes a pin tag")


def test_harness_cleanup_keeps_pin_tags_at_instance_level():
    from swebench.harness.docker_utils import should_remove

    assert should_remove(f"swebench/sweb.eval.x86_64.foo:pin-{HEX}", "instance", False, set()) is False


# --- AC-89: two workers on one real daemon -----------------------------------------

def _local_pinned_image():
    if not shutil.which("docker"):
        return None
    try:
        out = subprocess.run(
            ["docker", "images", "--digests", "--format", "{{.Repository}} {{.Digest}}"],
            capture_output=True, text=True, timeout=20, check=True).stdout
    except (subprocess.SubprocessError, OSError):
        return None
    prefix = f"swebench/sweb.eval.{swe_bench._get_arch()}."
    for line in out.splitlines():
        repo, _, digest = line.partition(" ")
        if repo.startswith(prefix) and digest.startswith("sha256:"):
            task = repo[len(prefix):].replace("_1776_", "__")
            if task == task.lower():
                return task, digest
    return None


def test_two_workers_prepare_one_pin_on_the_real_daemon():
    found = _local_pinned_image()
    if found is None:
        pytest.skip("no local swebench eval image with a repository digest")
    task, digest = found
    results, errors = [], []

    def worker():
        try:
            ev = _evaluator(digest)
            results.append(asyncio.run(ev._ensure_pin_tag(_sample(task), pull_if_missing=False)))
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert len(results) == 2 and results[0] == results[1]
    repo, tag = pin_reference(task, digest)
    tagged = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", f"{repo}:{tag}"],
                            capture_output=True, text=True, check=True).stdout.strip()
    assert tagged == results[0]
