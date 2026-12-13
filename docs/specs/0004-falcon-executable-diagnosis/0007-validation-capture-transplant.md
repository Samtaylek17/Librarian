# 0007. Validation capture by workspace transplant

**Date**: 2026-12-12
**Updated**: 2026-12-13, cross check fixes applied
**Parent**: [0004 FALCON executable diagnosis](index.md)

## Summary

Every `validate_patch` call first saves the candidate's state with `docker commit`, which takes 16 to 18 seconds on sympy and timed out (60 seconds) on four of five validations in a SWE-bench Live episode. While it runs the GPU sits idle, and idle time still counts in the measured episode energy. This change replaces the commit with a transplant: FALCON lists what changed in the container with `docker diff`, packs those changes into one small archive, and copies it into each fresh clone of the original task image. The old commit path stays as a fallback for the rare cases a transplant cannot represent.

## Context

Spec 0004 captures candidate state before every validation so validation, reproduction, and probes run in disposable clones (AC-5). The capture is `docker commit --pause` of the candidate container ([falcon_sandbox.py:707](../../../src/eval_pipeline/agents/execution/falcon_sandbox.py#L707)). The umbrella estimated about 11 seconds per commit. Measured cost on the development host (containerd image store, overlayfs snapshotter) is higher and grows:

| Episode | Validations | Capture | Share of validation time |
|---|---|---|---|
| `logs/falcon_smoke3` (sympy 24213) | 4 | 17.7 s each, 71 s total | 69% |
| `logs/falcon_smoke5_marker` (sympy 24213) | 3 | 16 to 18 s each, 50 s total | 72% |
| `logs/falcon_live_marker1` (conan 17092) | 5 | 30 s once, then 4 timeouts at 60 s | 4 of 5 blocked, about 274 s lost |

On smoke5 capture was about 20% of agent time. A commit reads the whole writable layer (the container's own changes on top of the image) and, on the containerd store, packs it into a new image, so its cost tracks the layer size and rises as an episode installs or builds things. The primary gate is raw full window GPU joules against a 10% target, so a fixed idle tax on every validation works directly against the hypothesis, and blocked validations remove the very evidence FALCON exists to use. Every new arm pays it, `falcon_validation` included.

Timings measured on the same host (sympy image, 2026-12-12): `docker diff` 2.1 to 2.2 s; tarring the whole 38 MB worktree 0.27 s; a commit of a fresh container with a one line change 11.8 s. Ordinary agent activity (imports, a pytest run, `git commit`) changed nothing outside `/testbed` apart from git ignored caches. These are separate component timings: no full transplant has been run yet, clone preparation has not been timed, and `docker diff` has not been timed on conan. The runtime itself, though, installs tmux when the image lacks it ([docker.py:156](../../../src/eval_pipeline/utils/docker.py#L156)), which changes 85 paths outside `/testbed` (about 81 MB, mostly apt package lists) in every such episode.

## Requirements

**User stories**:
- As a researcher, you can measure FALCON's energy without a 16 to 60 second idle commit inside every validation.
- As a repairing agent, your validations are not blocked by capture timeouts on large task images.
- As a reviewer, you can see which capture path each validation used, why, and what it cost.

**Acceptance criteria**:
- **AC-28**: Each `validate_patch` capture first runs `docker diff` on the candidate and, when eligible, builds a **transplant snapshot**: one archive holding every path the diff reports as added (`A`) or changed (`C`) outside the ignore list, plus a **prune manifest** (the paths reported deleted (`D`), the type of each archived path, and the child names of each archived directory). Regular files, symlinks, and directories (as single entries, no recursion) keep numeric owners, modes, and modification times. No Docker image is created on this path.
- **AC-29**: Every clone of a transplant snapshot (validation, reproduction, each probe) is created from the candidate's own image ID with the candidate's `Env`, `WorkingDir`, and `User`. After start it is pruned of stale paths, then receives the archive, before the environment preamble (spec 0005) runs. Its filesystem then matches the candidate everywhere except ignore list paths, including where a path changed type or a directory was deleted and recreated.
- **AC-30**: The capture falls back to today's commit path (pause, image ledger) and records the reason: `diff_failed` (nonzero exit or a line it cannot parse), `diff_timeout` (over 20 s), `unsupported_file_type` (not a regular file, symlink, or directory), `archive_failed` (any archive error, a vanished path, or over 20 s), `archive_over_cap` (over 256 MiB), or `clone_prepare_failed` (preparing the validation clone failed). One 60 s capture limit covers the diff, the archive, and any fallback commit, which gets only the time left. If that is too little, the result is `capture_blocked`.
- **AC-31**: The snapshot carries the fields in *Data model*. `falcon.json` goes from `schema_version` 3 to 4. Validation events gain `capture_method`, `fallback_reason`, `capture_diff_seconds`, and `capture_archive_bytes`; for a transplant `snapshot_id` holds the snapshot digest. Every isolated result gains `clone_prepare_seconds`. The `coverage` block of `falcon.json` counts validations by capture method and by fallback reason, and reports total capture seconds and total clone preparation seconds separately.
- **AC-32**: A transplant snapshot's digest covers the base image ID, archive digest, prune manifest, and clone config; the same candidate state always gives the same digest. Freshness checks, reproduction equivalence, and round retention behave as spec 0004 defines for a commit snapshot. Each archive has its own ledger entry (kind `archive`), reserved before any byte is written, so it is removed and verified gone after success, failure, timeout, cancellation during capture, and round completion.
- **AC-33**: Every new arm (`falcon_validation`, `falcon_prose`, `falcon_graph`, and the others in spec 0004) uses this capture path. The control arm's tools, prompts, and decisions are unchanged.
- **AC-34**: On `falcon_graph` episodes of `sympy__sympy-24213` and `conan-io__conan-17092` (SWE-bench Live), both served by `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic`, at least one validation runs, every validation has `capture_method` `transplant`, and none ends `capture_blocked`. On the sympy episode the median `capture_seconds` over its validations is 3 s or less.
- **AC-35**: On the 10 calibration tasks frozen by spec 0004, the parity mode (see *Parity mode*) shows the same status, exit status, classification, and failure signature for both capture paths, with the commit result as the reference. A validation after a `pip install` transplants and matches its commit result. A FIFO (named pipe) under `/testbed` falls back with `unsupported_file_type` and completes through the commit path.

## Options considered

### Option 1: Keep commit, make it cheaper in place
Reuse the last commit image when fingerprints are unchanged, or move the host off the containerd image store so commits skip content store packing.
- Pros: no new capture mechanism; the clone path stays byte identical.
- Cons: reuse helps only repeated validations of identical state and the first commit can still time out; changing the image store affects the whole host, hides every pulled SWE-bench image, and commits still scale with layer size.

### Option 2: Transplant with commit fallback (chosen)
Replay `docker diff` into clones of the original image; fall back to commit for what a transplant cannot represent.
- Pros: capture cost is a diff plus a small archive (estimated at about 2.5 s on sympy from separate timings); no image to create or reconcile late; falls back safely.
- Cons: a second capture path to maintain and to prove equivalent; clone preparation gains a prune and a copy step; relies on `docker diff` output being complete.

### Option 3: Lazy capture
Validate in a transplant clone, but commit only when a failure opens a diagnostic round.
- Pros: successful validations never commit.
- Cons: rounds still pay the full commit, and conan style timeouts still block every round; two snapshot kinds in one validation complicate reproduction equivalence.

## Decision

**Chosen option**: Option 2, transplant with commit fallback.

Capture state as a `docker diff` replay into clones of the candidate's own image, with today's commit as the recorded fallback.

## Rationale

The cost is in packing the writable layer into an image, not in reading what changed: on sympy the diff and archive should take about 2.5 s together (an estimate from separate timings) where a commit takes 12 to 18 s. Whether that holds on conan, where commits time out, is unmeasured, so the first build task is a prototype that settles it before anything else is built. Replaying the whole diff, rather than only `/testbed`, keeps the runtime's tmux install and an agent's `pip install` on the fast path; a repo only rule would have fallen back on every episode. Keeping the commit as a fallback means anything the transplant cannot represent is still captured exactly, and the reason is visible in the records. No pause is needed: the episode lock and quiescence check already hold, and the existing before and after freshness digests invalidate a validation whose candidate changed during the read. Option 1 leaves the timeout failure in place, and Option 3 keeps paying the commit exactly where diagnosis happens. The parity check (AC-35) gates the switch before the study freezes, because the calibration table and every scored number depend on clones behaving as they did.

## Feature design

### Capture flow

Under the episode scheduling lock. One 60 s clock, additionally bounded by the validation budget as today, starts here and covers every step, including a fallback commit.

1. `check_capturable` as today. Keep its `docker inspect` result for `Image` (base image ID) and `Config.Env`, `Config.WorkingDir`, `Config.User` (clone config). An inspect failure is `capture_blocked`, as today.
2. `docker diff` the candidate, bounded at 20 s. Parse each line as `<A|C|D> <absolute path>`.
3. Drop entries matching the ignore list. Split the rest into the copy list (`A`, `C`) and the deletion list (`D`). Sort both.
4. Reserve the archive's ledger entry. Then one `docker exec -u 0` in the candidate, bounded at 20 s, checks the type of each copy list path, records the child names of each listed directory, and streams a GNU format tar of the sorted list (`--no-recursion`, numeric owners) to the reserved host path. Stop reading as soon as the stream passes 256 MiB.
5. Compute the archive digest and the snapshot digest. Return a transplant snapshot.

Any failure in steps 2 to 4 releases the archive entry, records the matching reason from AC-30, and runs the existing commit path with the time left on the clock.

Archives live in a per episode directory made with `tempfile.mkdtemp` (mode 0700, under `TMPDIR`). `reconcile_episode` removes the directory at episode end.

### Clone preparation (transplant snapshots)

In `_run_in_clone`, in place of creating from a captured image:

1. `docker create` from `base_image_id` with `-e` for each `Env` entry, `-w` for the repository root as today, and `-u` only when the candidate's `User` is not empty, plus every flag the clone gets today (network none, dropped capabilities, no new privileges, resource limits, `sleep infinity`, ledger labels).
2. `docker cp -` the scripts tar (unchanged), now also carrying the prune manifest as NUL separated files. Then `docker start`.
3. Prune with one `docker exec -u 0`, parents before children and never following symlinks. Remove each path in the deletion list, each archived path whose type in the clone differs from the manifest, and each child of an archived directory that the candidate did not have. Never remove an ignore list path.
4. `docker cp -` the archive to `/`. Ownership comes from the tar (confirmed on this host). Then `run.sh` as today.

Pruning must come before the copy: `docker cp` refuses to replace a directory with a symlink or file (confirmed on this host).

Steps 1 to 4 are timed as `clone_prepare_seconds`. If they fail for the validation clone, release the transplant, recheck freshness, and fall back once to a commit with reason `clone_prepare_failed`; the time spent counts against the 60 s clock. If they fail for a reproduction or probe clone, the result is `resource_error`, as clone failures are today. Commit snapshots keep today's clone path.

### Parity mode

Setting `FALCON_CAPTURE_PARITY=1` (off by default) makes each validation run through both paths. Under one hold of the episode lock: read freshness, capture by transplant, capture by commit, read freshness again, then run the command once in a clone of each. Any freshness change voids the comparison. The agent receives the transplant result, and the event records both. On a mismatch, run the commit clone once more: if the two commit runs disagree, the command is flaky and is reported separately; otherwise it is a parity failure.

Parity episodes are marked in `falcon.json` and never used for energy, cost calibration, or scored results.

### Ignore list

`CAPTURE_IGNORE` in `falcon_sandbox.py`, matched against each diff path:

- any path with a `__pycache__` component
- under `/tmp`, `/root/.cache`, `/var/lib/apt/lists`, `/var/cache/apt`, `/var/log`

Directory entries such as `/root` or `/var` that appear as `C` only because an ignored child changed are copied as plain directory entries; that is harmless metadata. Deletions of ignored paths are dropped too, so a clone may still hold the image's copy of them.

### Data model

**Snapshot** (in memory, one per validation):

| Field | Type | Set when | Notes |
|---|---|---|---|
| `method` | `"transplant"` or `"commit"` | always | |
| `digest` | sha256 | always | transplant: over canonical JSON of base image ID, archive digest, prune manifest, clone config; commit: today's image digest |
| `op_id` | str | always | ledger entry: kind `archive` for a transplant, `image` for a commit |
| `capture_seconds` | float | always | total, diff included |
| `diff_seconds` | float or null | always | null when the diff never started |
| `base_image_id` | str | transplant | candidate's `Image` |
| `archive_path` | str | transplant | in the episode capture directory |
| `archive_digest` | sha256 | transplant | |
| `archive_bytes` | int | transplant | |
| `prune_manifest` | object: `deletions`, `types`, `children` | transplant | sorted absolute paths; type of each archived path; child names of each archived directory |
| `clone_config` | object: `env`, `working_dir`, `user` | transplant | from candidate inspect |
| `image_name`, `image_id` | str | commit | as today |
| `fallback_reason` | enum or null | commit | the six reasons in AC-30 |

**Validation event** (`falcon.json`, `schema_version` 4): adds `capture_method`, `fallback_reason`, `capture_diff_seconds`, `capture_archive_bytes` (null for commit). `snapshot_id` is the image ID for a commit, the snapshot digest for a transplant. `snapshot_digest` is unchanged in meaning.

**Isolated result**: adds `clone_prepare_seconds` (float).

**Ledger entry**: `kind` gains `archive`, named by its host path; `release` deletes the file and checks that it is gone. **Round**: `cleanup_outcome` gains `archive_removed`.

Relationships: one validation event has exactly one snapshot; one snapshot has one or more isolated results (validation, reproduction, probes), all sharing its digest.

### Value sourcing

| Action | Value | Source |
|---|---|---|
| capture | base image ID, clone config | `docker inspect` of the candidate: `Image`, `Config.Env`, `Config.WorkingDir`, `Config.User` |
| capture | copy and deletion lists | `docker diff` output, minus `CAPTURE_IGNORE` |
| capture | file types, child names | the archive exec inside the candidate |
| capture | archive bytes, digest | the host archive file |
| capture | `fallback_reason` | the step that failed, mapped as in AC-30 |
| clone | filesystem | base image, pruned by the manifest, plus the archive |
| clone | environment, user | `clone_config` |
| clone | cwd | the fixed repository root, as today |
| report | counts by method and reason | validation events |
| report | capture vs clone overhead | `capture_seconds`, `clone_prepare_seconds` |

### Key invariants

- A transplant snapshot never creates a Docker image. The ledger tracks its archive and its clones.
- Every clone of one snapshot gets the identical archive and prune manifest (same digest).
- The candidate container is only read: inspect, diff, and one read only exec.
- The commit fallback is the exact spec 0004 path, including pause and quarantine on a stuck pause, run with the time left on the 60 s clock.
- The round eligibility reserve (snapshot 60 s, setup 30 s, two cleanup reserves of 15 s) is unchanged, because the whole capture stays inside 60 s.
- The archive lives no longer than the snapshot it belongs to.

### Security model

Clones keep every isolation flag they have today. The archive holds the same repository and environment bytes the candidate already holds, in a host directory readable only by the episode's user, and is deleted with its snapshot. No credentials, network access, or new service is added.

### Configuration required

- `FALCON_CAPTURE_PARITY`: turns on parity mode; off by default and refused for pilot and formal runs.

The time limits, the 256 MiB cap, and the ignore list are constants frozen with the study configuration.

### Critical test scenarios

- Happy path: edit a tracked file, add an untracked file, delete a tracked file, `git commit`; the clone's `/testbed` bytes, modes, and git state match the candidate, verifies **AC-28**, **AC-29**
- Runtime and agent installs: tmux installed by the runtime plus a `pip install`; no fallback, and the clone imports the package, verifies **AC-28**, **AC-35**
- Ignore list: changes under `/tmp`, `/root/.cache`, `/var/lib/apt/lists`, and `__pycache__` are absent from the archive, verifies **AC-28**
- Replaced paths: a directory becomes a symlink, a file becomes a directory, and a directory is deleted and recreated with fewer files; the clone matches with no stale files, verifies **AC-29**
- Prune rights: a file owned by another user in a 0755 directory is removed, or the validation falls back with `clone_prepare_failed`, verifies **AC-29**, **AC-30**
- Fallbacks: each of the six reasons is recorded and runs through commit, verifies **AC-30**
- Shared clock: a slow diff leaves the commit only the remaining time, verifies **AC-30**
- Commit timeout after fallback returns `capture_blocked`, verifies **AC-30**
- Records: schema 4 fields, `snapshot_id` per method, `clone_prepare_seconds` on validation, reproduction, and probe results, verifies **AC-31**
- Digest: two captures of an unchanged candidate give the same digest, verifies **AC-32**
- Freshness: the candidate changes between before and after reads; the validation is invalidated as today, verifies **AC-32**
- Cleanup: the archive is gone after success, failure, rejection, timeout, cancellation during the archive exec, and round completion, verifies **AC-32**
- All arms: `falcon_validation` and `falcon_graph` both record `capture_method`; control unchanged, verifies **AC-33**
- Live targets and parity, verifies **AC-34**, **AC-35**

## Build plan

Skateboard: prove the idea cheaply, then ship the whole usable path (capture, clone, fallback, records) for every arm, then widen the proof.

1. Prototype before touching the runtime: a throwaway script that runs the full transplant on the sympy and conan images. Time the diff, archive, and clone preparation, and test a deleted and recreated directory and pruning with dropped capabilities. If sympy capture is over 3 s, conan hits a limit, or pruning cannot work, stop and return to `/architect`. Informs **AC-28**, **AC-29**, **AC-34**
2. Add the transplant capture to `FalconSandbox`: bounded diff and parser, ignore list, archive exec, size cap, digests, `archive` ledger entries and cleanup, the shared 60 s clock, and the commit fallback. Unit test each fallback reason against a fake CLI. Satisfies **AC-28**, **AC-30**, **AC-32**
3. Teach `_run_in_clone` to prepare clones from a transplant snapshot (create, prune, copy), time `clone_prepare_seconds`, and fall back once when the validation clone fails. Satisfies **AC-29**, **AC-30**
4. Update the callers in `mas/falcon.py`, record the new fields, move `falcon.json` to schema 4, and add the coverage counts. Satisfies **AC-31**, **AC-33**
5. Run the live sympy and conan episodes. Satisfies **AC-34**
6. Add parity mode and run it on the 10 calibration tasks (needs the task list frozen by spec 0004) plus the `pip install` and FIFO cases. Then collect fresh calibration cost samples in separate episodes. Satisfies **AC-35**

## Consequences

**Positive**:
- On sympy, capture should drop from 16 to 18 s to about 2.5 s (estimate, checked by build task 1). Conan should stop timing out if its diff stays within 20 s.
- No capture image to create or reconcile late on the normal path.
- Overhead is visible per clone, not hidden in one capture number.

**Negative / tradeoffs**:
- Two capture paths to maintain; the fallback is rarely exercised, so its tests matter.
- Every clone now pays a prune and an archive copy (not yet timed, and counted in probe cost), so the calibration table must be collected after this change.
- Fidelity rests on `docker diff` being complete and on the ignore list being truly irrelevant; the parity check is the main proof, and new task families could break it.
- Extended attributes are not carried. File capabilities would have no effect anyway, because clones drop capabilities and set no new privileges.
- Development measurements and any calibration samples taken with commit clones are not comparable and must be retaken.

**Neutral**:
- Spec 0004's *Disposable container boundary* paragraph on committing through a temporary image now describes the fallback path, and its tradeoff note of about 11 seconds per commit is superseded by the measurements above.

## Follow-up

- [ ] Snapshot reuse across validations with identical fingerprints, only if measured validation counts show the capture still matters.
- [ ] If `docker diff` itself grows past a few seconds on large images, measure a host side diff of the container's upper directory as a replacement.

## References

**Project sources**:
- Spec [0004](index.md) (AC-5, *Disposable container boundary*, *Fixed limits and policy*) and spec [0005](0005-validation-environment-parity.md) (environment preamble)
- [falcon_sandbox.py](../../../src/eval_pipeline/agents/execution/falcon_sandbox.py) (capture and clone code), [docker.py](../../../src/eval_pipeline/utils/docker.py) (runtime tmux install)
- Smoke records `logs/falcon_smoke3`, `logs/falcon_smoke5_marker`, `logs/falcon_live_marker1` (local, not versioned). The capture timings were read from them on 2026-12-12; the folders were no longer on the development host on 2026-12-13, so the table in *Context* can't be rechecked unless they are restored
- Component timings measured on the development host on 2026-12-12

**Practices & standards**:
- Measure before optimising: the design follows the measured capture share, not an estimate
- Keep the old path as a recorded fallback while a new path is proven (strangler pattern)

**Links** (web verified 2026-12-12):
- Docker docs, `docker container commit` (pauses by default; excludes mounted volume data): https://docs.docker.com/reference/cli/docker/container/commit/
- Docker docs, `docker container diff` (A added, C changed, D deleted): https://docs.docker.com/reference/cli/docker/container/diff/
- Docker docs, `docker container cp` (tar from STDIN with `-`; works on stopped containers): https://docs.docker.com/reference/cli/docker/container/cp/
- Docker docs, containerd image store (snapshotters instead of classic storage drivers): https://docs.docker.com/engine/storage/containerd/
