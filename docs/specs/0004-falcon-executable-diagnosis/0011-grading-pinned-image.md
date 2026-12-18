# 0011. Grading on the pinned task image

**Date**: 2026-12-17
**Parent**: [0004 FALCON executable diagnosis](index.md)

## Summary

When a run names a pinned image digest, the agent's container starts from that exact image, but grading does not. The swebench harness still asks Docker for `:latest`, which can be different bytes on another host, or after the tag moves upstream. From now on, setup gives the pinned image a local tag whose name contains its digest (`pin-<64 hex>`), and the harness is told to use that tag. A small check inside the harness process refuses to grade on any other image and records the image it used. Runs without a digest (all 11 published keys) behave exactly as before.

## Context

Spec [0009](0009-dev-tasks-prose-contract.md) (AC-67) and spec [0010](0010-study-setup-freeze.md) (AC-70) start every study run's agent container by digest: [swe_bench.py:28](../../../src/eval_pipeline/benchmarks/swe_bench.py#L28) returns `swebench/sweb.eval.<arch>.<id>@sha256:…`. Grading is a separate step. [`SWEBenchEvaluator.evaluate`](../../../src/eval_pipeline/benchmarks/swe_bench.py#L172) runs the installed swebench 4.1.0 harness as a subprocess ([`harness_command`](../../../src/eval_pipeline/benchmarks/swe_bench.py#L55)) with neither `--namespace` nor `--instance_image_tag`. The harness defaults are `namespace="swebench"` and `instance_image_tag="latest"`, so its `TestSpec.instance_image_key` is `swebench/sweb.eval.<arch>.<id>:latest`. `docker_build.build_container` calls `client.images.get(key)` and, when no local image carries that tag, `client.images.pull(key)`. Grading therefore runs on whatever `:latest` means on that Docker host at that moment. That was visible in the 2026-12-17 debug run of `sphinx-doc__sphinx-7350` (`logs/falcon_dev_debug_s0b`).

On the development host today, the pinned sphinx 7350 image (`sha256:60fc6c85…`, from `dev_tasks.json`) also carries the local `:latest` tag. So that debug grade most likely ran on the right files, but only by luck. A worker that pulled `:latest` later, or a tag that upstream has moved, grades the agent's patch against different files from the ones the agent worked in. In a paired study, that is noise in the resolve rate (the half of the bar that must not fall), and nothing in the episode record would show it happened.

The harness cannot take a digest directly. It builds the reference as `...:{instance_image_tag}`, so passing `sha256:…` gives an invalid name. `third_party/` and the installed swebench must stay unchanged. The only hooks are the harness command line, the environment, and the docker SDK bootstrap that [`_swebench_resource_patch`](../../../src/eval_pipeline/benchmarks/_swebench_resource_patch.py) already installs before the harness runs. Image cleanup in the harness works across the whole daemon. When it starts, `run_evaluation.main` takes a snapshot of every tag on the daemon (`list_images`). When it exits, `clean_images` walks every tag again and, at the default `cache_level` `env`, force removes each `sweb.eval*` tag missing from that snapshot. The matrix eval pool runs several harnesses at once (`run_matrix.py`, the eval thread pool), so one harness can delete a tag another run created after the first harness started. The eval phase also reserves its own router server, so grading may run on a different Docker daemon from the agent phase. In the eval pool, an rc 3 run counts as `eval_failed` and its partial stays an orphan until the next matrix launch picks it up (`find_orphan_partials`).

Spec 0009's gold check ([falcon_dev_tasks.py:387](../../../src/eval_pipeline/benchmarks/falcon_dev_tasks.py#L387)) is not affected. It pulled `:latest`, recorded the digest of that very pull, and graded in the same call, so the digest it recorded is the image it graded on.

## Requirements

**User stories**:
- As the person running the FALCON study, I want each patch graded on the exact image the agent worked in, so that a resolve rate difference between arms can't come from image drift.
- As a reader of an episode log, I want the log to name the image grading used, so that I can confirm it without trusting the host.

**Acceptance criteria**:
- **AC-82**: When `SWEBenchEvaluator` has an `image_digest`, `setup_container`, right after the agent container starts, resolves `<repository>@<digest>` to its local image ID on the agent's Docker host and makes sure the local tag `<repository>:pin-<64 hex>` points at that ID. `<repository>` is the lowercased harness name from `pin_reference`. If inspection or tagging fails, it raises `InfraFailure` before the agent runs. This step only catches image trouble early on the agent's host; grading relies on AC-83 alone.
- **AC-83**: When `image_digest` is set, `evaluate` repeats the preparation on its own Docker host before it starts the harness. It always computes the expected image ID again, never carrying one over from setup. It pulls `<repository>@<digest>` first only if that image isn't local, and adds `--namespace swebench --instance_image_tag pin-<64 hex> --cache_level instance` to the harness command. The harness never names `:latest` for such a run, never pulls, and (at `cache_level` `instance`) never removes any `sweb.eval*` tag.
- **AC-84**: When `EVAL_PINNED_IMAGE_ID` is set in the harness environment, the bootstrap's wrapped `ContainerCollection.create` and `run` take the image from the first positional argument or the `image` keyword, and resolve it to an image ID. Each writes `pinned_image_check.json` (`reference`, `expected`, `seen`) to the harness working directory, and raises before creating the container when `seen` differs from `expected`. If the lookup itself fails, it writes `seen: null` and raises. A wrapped `run` calls the wrapped `create`, so two identical writes are expected. This check is installed even when no resource limits are set.
- **AC-85**: For a pinned run with a nonempty patch, `evaluate` reads `pinned_image_check.json` right after the harness process ends or is killed, before any return path (timeout, nonzero rc, no report, or scored). It raises `InfraFailure` (`run.py` exits 3 and writes no log) when the file is missing, or when `seen` is null or differs from `expected`, whatever reports exist. Otherwise the result's `metadata` gains `image` = `{reference, digest, expected, image_id}` (`image_id` being `seen`) on every return path.
- **AC-86**: When `image_digest` is not set, the harness command, the harness environment, setup, and the evaluation result are exactly what they are today: no pin tag, no `--instance_image_tag`, no `--cache_level`, no `EVAL_PINNED_IMAGE_ID`, no check file.
- **AC-87**: This code never creates, moves, or removes a `:latest` tag. No code here and no pinned harness run removes a `pin-` tag. (An unpinned harness on the same daemon still can. AC-85 turns that into rc 3, never a silent score.)
- **AC-88**: `freeze_falcon_study.py study` refuses any calibration episode with a nonempty `patch` whose `eval_metadata.image` is missing, has a null `image_id` or `expected`, has `image_id` different from `expected`, or has a `digest` different from `agent_raw_output.image.digest`.
- **AC-89**: Two workers on one Docker daemon preparing the same pin at the same time both succeed and leave one tag pointing at the pinned image ID.
- **AC-90**: `pin_reference` raises `ValueError` for a task ID that isn't all lowercase, so the agent's image name (`_get_image_name`, not lowercased) and the harness name (lowercased) can never refer to different repositories.

## Options considered

**Digest named local tag (chosen).** Tag the local pinned image `pin-<hex>` and pass that tag to the harness through its own `--instance_image_tag` flag. *Pros*: uses a supported harness flag. The harness finds the image locally and never pulls. A missing tag fails instead of falling back, since no `pin-` tag exists on Docker Hub. The tag name contains the digest, so every writer writes the same value. *Cons*: adds a tag per pinned task to the Docker host, and depends on the harness's tag argument and lookup order staying as they are in 4.1.0.

**Retag `:latest` to the pin.** *Pros*: one `docker tag` call, no harness flags. *Cons*: changes a shared tag. Controls and published keys on the same host would quietly pick it up, and the record could no longer tell a pinned grade from a lucky one.

**Rewrite image references in the bootstrap.** Extend the docker SDK patch so `images.get`, `pull`, and `containers.create` use `repo@digest`. *Pros*: no tags at all. *Cons*: it intercepts three SDK calls instead of checking one, and the harness's own key, logs, and cleanup would still name `:latest`. That's harder to reason about on the day it breaks.

**Detect only.** Record the image grading used and mark a mismatch afterwards. *Pros*: smallest change. *Cons*: doesn't stop a wrong grade. Every mismatch costs a full episode's joules to rerun.

## Decision

**Chosen option**: Digest named local tag, with a checked and recorded container image.

Pinned runs are graded on a local `pin-<64 hex>` tag that setup creates before the agent starts. The harness reaches it through `--instance_image_tag`, a check inside the harness process refuses any other image, and the image ID used is written into the episode.

## Rationale

The tag gives the harness exactly the image the agent used, through a flag the harness already supports. Nothing has to change in `third_party/` or the installed swebench. Because the tag name is derived from the digest, it can't drift: writers on one daemon agree by construction, and if the tag is missing, the harness fails on a pull of a tag that doesn't exist instead of falling back to `:latest`. Preparing it at setup moves image trouble on the agent's host ahead of the agent run, so a problem there costs a container start, not an episode's joules. Grading may run on another daemon, though, so `evaluate` prepares the tag again on its own host and computes the expected ID from scratch. The harness's daemon wide cleanup would otherwise delete a pin tag created after a parallel harness started, so pinned runs also pass `--cache_level instance`. At that level `should_remove` never removes a `sweb.eval*` tag, and no grader in a pinned study can remove another's tag.

The container check covers what the tag can't prove by itself: that the container the harness actually created came from that image. The wrapper around `ContainerCollection.create` is already the one place where every harness container passes through, so the check costs one image lookup. The check file it writes is also the source of the episode's record, so the spec 0010 study freeze can require the record from calibration episodes. The record carries both `expected` and `seen`: the two digests in an episode both come from the same `--image-digest` flag, so comparing them proves nothing, while `seen == expected` proves the check ran and passed. Calibration runs under the same code tree hashes as the scored runs, so a freeze that holds this record proves the scored runs grade on their pins too. A mismatch is an `InfraFailure` because a grade we can't trust has no place in a paired comparison. No log is written. In the eval pool, the run's partial stays an orphan until the next matrix launch grades it again, and the spec 0010 AC-76 rules on unfinished passes still apply until it does.

Decisions made at write time:
- **A missing pinned image at grading time** is pulled by digest before tagging. Runner up: fail at once. A pull by digest can only return the pinned bytes, and with the two phase split the eval pool may grade well after the agent phase. Failing at once would throw away an episode for a recoverable cache miss. A failed pull is an `InfraFailure`.
- **Repository name** follows the harness's own rule: `swebench/sweb.eval.<arch>.<id lowercased>` with `__` replaced by `_1776_`. A unit test asserts it equals `make_test_spec(instance, "swebench", "pin-<hex>").instance_image_key`. Runner up: reuse `_get_image_name`, which skips the lowercasing.
- **The check file** goes in the harness working directory, the evaluator's temporary directory. That needs no new channel back from the subprocess. Runner up: parse harness stdout, which is fragile.
- **Image IDs are compared**, never repository digests. On the containerd image store the ID equals the manifest digest. On the classic store it is the config digest. Comparing IDs is correct on both.

## Feature design

**Data model sketch**:

| Record | Fields | Notes |
|---|---|---|
| Local tag | `<repository>:pin-<64 hex>` → image ID of `<repository>@sha256:<64 hex>`, per Docker host | Created by setup (agent host) and by evaluate (grading host). Never removed by this code or by a pinned harness (`--cache_level instance`). |
| `pinned_image_check.json` (harness working directory, temporary) | `reference` (the image argument the harness passed), `expected` (image ID), `seen` (image ID, or null when the lookup failed) | Written by the bootstrap wrapper on each create or run call. The last write wins, which is safe: one instance per harness (`--max_workers 1`), a wrapped `run` writes the same values twice, and a mismatch raises before any later write. |
| Episode `eval_metadata.image` | `reference` (pin tag reference), `digest` (`sha256:<64 hex>`), `expected`, `image_id` (`seen`) | Present on every pinned run with a nonempty patch that isn't an `InfraFailure`. |

**API surface** (internal functions and flags):

| Surface | Inputs | Outputs | Errors |
|---|---|---|---|
| `pin_reference(task_id, digest)` in `swe_bench.py` | task ID, digest | `(repository, "pin-<hex>")` | `ValueError` on a malformed digest (already checked in `__init__`) or a task ID that isn't lowercase (AC-90) |
| `SWEBenchEvaluator._ensure_pin_tag(sample, *, pull_if_missing)` | the sample; `False` from setup, `True` from evaluate | the expected image ID on this evaluator's Docker host, returned to the caller (evaluate never reuses a value from setup; the two phases are often separate processes) | `InfraFailure` when inspect, pull, tag, or the recheck fails |
| `harness_command(..., extra=...)` | `("--namespace", "swebench", "--instance_image_tag", "pin-<hex>", "--cache_level", "instance")` when pinned | the command | none |
| `harness_env(pinned_image_id=None)` | the expected image ID from evaluate when pinned | env with `EVAL_PINNED_IMAGE_ID` | none |
| `_swebench_resource_patch.install()` | `EVAL_RLIMIT_*`, `EVAL_PINNED_IMAGE_ID` | wrapped `create` and `run` | raises `RuntimeError("pinned image mismatch …")` inside the harness, which `run_instance` swallows; `evaluate` acts on the check file instead |
| `freeze_falcon_study.py study` | calibration episode folders | the study freeze | refusal naming each failing episode |

**Value sourcing**:

| Action | Value | Source |
|---|---|---|
| setup, evaluate | digest | `SWEBenchEvaluator.image_digest`, from `--image-digest`, from the matrix `images` map (spec 0010, AC-70) |
| setup, evaluate | architecture | `_get_arch()`, the same machine check the harness uses |
| setup, evaluate | repository | `pin_reference`, by the harness rule above |
| setup, evaluate | expected image ID | `docker image inspect --format '{{.Id}}' <repository>@<digest>` on that phase's own Docker host (`DOCKER_HOST` from `_docker_env()`), computed separately in each phase |
| setup, evaluate | tag correct | `docker image inspect --format '{{.Id}}' <repository>:pin-<hex>` after `docker tag`, equal to the expected ID |
| harness wrapper | expected | `EVAL_PINNED_IMAGE_ID` |
| harness wrapper | image argument | first positional argument, else the `image` keyword (`build_container` passes `image=`) |
| harness wrapper | seen | `self.client.images.get(<image argument>).id`, or null if that raises |
| harness wrapper | check file location | the process working directory, set by `evaluate` to its temporary directory |
| evaluate | `eval_metadata.image` | the check file's `reference`, `expected`, and `seen`, plus `image_digest` |
| study freeze | patch emptiness, record, agent digest | episode `patch`, `eval_metadata.image` (`expected`, `image_id`, `digest`), `agent_raw_output.image.digest` (spec 0010, AC-81) |

**Key invariants**:
- A pinned run is graded only in a container whose image ID equals the ID of `<repository>@<digest>` on that Docker host. Any other outcome is an `InfraFailure`, never a score.
- Unpinned runs are byte for byte unchanged (AC-86). The 11 published keys keep their behavior.
- `:latest` is read by no pinned code path and written by none at all.
- A pinned harness runs at `cache_level` `instance` and removes no `sweb.eval*` tag.
- The expected image ID belongs to one Docker host and one phase. It is never passed from setup to evaluate.
- Grading stays outside the measured episode window. The only new work inside a run is one `docker tag` and two inspects at setup, which use no GPU.

**Security model**: no new users, roles, or secrets. Pulls by digest use the same anonymous Docker Hub access as today.

**Configuration required**:
- `EVAL_PINNED_IMAGE_ID`: set only by `harness_env()` for pinned runs, read only by the bootstrap wrapper. It isn't something you set by hand.

**Critical test scenarios**:
- A pinned evaluator's setup tags the image, and a second call is a no operation; a scripted `docker` that fails `tag` raises `InfraFailure`, verifies **AC-82**
- A pinned evaluate builds a harness command with `--namespace swebench --instance_image_tag pin-<hex> --cache_level instance`, and the repository equals `make_test_spec(...).instance_image_key` for an ID with `__`; an absent image is pulled by digest first, and a failed pull raises `InfraFailure`; evaluate computes the expected ID itself even when setup ran in the same process, verifies **AC-83**
- The wrapper, given a fake client whose `images.get` returns a different ID, raises before `create` and writes the check file; with a matching ID it calls the original `create`; the image works as a positional or keyword argument; an `images.get` that raises writes `seen: null` and raises; with no limits set, the check is still installed, verifies **AC-84**
- With a pinned nonempty patch: a check file with differing IDs, a null `seen`, or no check file at all raises `InfraFailure` on each of the four paths (timeout, nonzero rc, no report, summary report only); a matching file puts `image` (with `expected`) in metadata on all four paths, verifies **AC-85**
- An unpinned evaluator's command and environment equal today's, compared against a recorded fixture, verifies **AC-86**
- A grep style test: no code path under `src/` passes `:latest` to `docker tag` or `rmi`; and swebench's own `should_remove("swebench/sweb.eval.x86_64.foo:pin-<hex>", "instance", False, set())` returns False, verifies **AC-87**
- The study freeze refuses an episode with a patch and no `eval_metadata.image`, one with `image_id` different from `expected`, one with a null `image_id`, and one with a differing digest, and accepts an episode with an empty patch and no record, verifies **AC-88**
- `pin_reference` raises `ValueError` for `Foo__bar-1`, verifies **AC-90**
- Two threads run `_ensure_pin_tag` for the same pin against the real daemon, and both return the same ID, verifies **AC-89**
- Live: one development episode (outside the 500 Verified tasks, for example `sphinx-doc__sphinx-7350` with its `dev_tasks.json` digest) shows `eval_metadata.image.image_id` equal to `docker image inspect` of the digest, and the harness log names `:pin-`, not `:latest`, verifies **AC-82**, **AC-83**, **AC-85**

## Build plan

Skateboard: the first step alone gives a pinned grade from start to finish, and the rest add proof and enforcement.

1. Add `pin_reference` and `_ensure_pin_tag` to `swe_bench.py`. Call it from `evaluate` with `pull_if_missing=True` when pinned, and pass the extra harness flags (including `--cache_level instance`) and `EVAL_PINNED_IMAGE_ID`. Leave the unpinned path untouched. Satisfies **AC-83**, **AC-86**, **AC-87**, **AC-90**.
2. Call `_ensure_pin_tag(pull_if_missing=False)` in `setup_container` after `docker run` succeeds, raising `InfraFailure` on failure. Satisfies **AC-82**, **AC-89**.
3. In `_swebench_resource_patch.install()`, install the wrappers whenever limits or `EVAL_PINNED_IMAGE_ID` are present (today it returns early when no limits are set), and add the image check and the check file. Satisfies **AC-84**.
4. In `evaluate`, read the check file right after the harness process ends or is killed, before the first early return. Raise `InfraFailure` on a missing file, a null `seen`, or a mismatch, and attach `metadata["image"]` on every return path. Satisfies **AC-85**.
5. Add the AC-88 refusal to `build_study_freeze` in `scripts/freeze_falcon_study.py`, next to the existing `study_freeze` checks. Satisfies **AC-88**.
6. Write the tests in `tests/test_swe_bench_pinned_grading.py` and extend `tests/test_falcon_study.py`. Then run the live development episode. Satisfies **AC-82** through **AC-90**.

## Consequences

**Positive**:
- Pinned runs grade on the agent's exact image on any host, and the episode says so.
- The study freeze now proves the grading path, not only the agent container, before any scored episode runs.

**Negative / tradeoffs**:
- One extra local tag per pinned task on each host that runs it. The tag itself takes no extra disk.
- With `--cache_level instance`, pinned graders never clean up instance images, so pinned images that `evaluate` pulled stay on the grading host until you remove them. For the 40 development tasks and later the 500 Verified tasks, keep an eye on disk (spec 0009's disk check covers only preparation).
- The design relies on swebench 4.1.0 internals: the `--instance_image_tag` and `--cache_level` flags, the local lookup before a pull, the daemon wide cleanup rule, and `containers.create` as the only container path. A swebench upgrade has to recheck these, and the AC-83, AC-84, and AC-87 tests are what catch a change.
- An image mismatch now loses the grade (rc 3) instead of giving a quietly wrong one. In the eval pool, the partial waits for the next matrix launch, and a host that mismatches every time fails every time until someone looks at it.
- An unpinned harness (default cleanup) on the same daemon as pinned runs can still remove a pin tag. AC-85 turns that into rc 3. Keep pinned studies and unpinned runs on separate daemons.

**Neutral**:
- Episodes graded before this change, including `logs/falcon_dev_debug_s0b`, are debug runs and are left as they are. Spec 0004 already keeps debug runs out of every freeze. No grade made before this change counts toward the study.
- The spec 0010 code freeze must be taken after this lands. Its tree hash over `src/` and `scripts/` includes the fix by construction.

## Follow-up

- [ ] If swebench is ever upgraded, rerun the AC-83, AC-84, and AC-87 tests before any new freeze.
- [ ] Before relaunching a matrix with orphan partials from an eval rc 3, check on the grading host that `docker image inspect` of each pin tag matches its digest, so a broken host doesn't fail again.
