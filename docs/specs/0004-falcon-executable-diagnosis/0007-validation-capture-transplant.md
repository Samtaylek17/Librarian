# 0007. Validation capture by workspace transplant

**Date**: 2026-12-12
**Updated**: 2026-12-13, cross check fixes applied; 2026-12-14, live results recorded, `docker diff` replaced by a change time scan (AC-36, AC-37), AC-34 accepts either backbone, cross check fixes applied
**Parent**: [0004 FALCON executable diagnosis](index.md)

## Summary

Every `validate_patch` call first saves the candidate's state with `docker commit`, which takes 16 to 18 seconds on sympy and timed out (60 seconds) on four of five validations in a SWE-bench Live episode. While it runs the GPU sits idle, and idle time still counts in the measured episode energy. This change replaces the commit with a transplant: FALCON lists what changed in the container, packs those changes into one small archive, and copies it into each fresh clone of the original task image. The old commit path stays as a fallback for the rare cases a transplant cannot represent.

The transplant is built and works on live episodes: capture fell to about 2.8 seconds on sympy and 8 seconds on conan, with no timeouts. Nearly all of what remains is `docker diff`. The 2026-12-14 update replaces it with a scan for files changed since the container was created, which is about four times faster, and checks the scan against `docker diff` before the study freezes.

## Context

Spec 0004 captures candidate state before every validation so validation, reproduction, and probes run in disposable clones (AC-5). The capture is `docker commit --pause` of the candidate container ([falcon_sandbox.py:707](../../../src/eval_pipeline/agents/execution/falcon_sandbox.py#L707)). The umbrella estimated about 11 seconds per commit. Measured cost on the development host (containerd image store, overlayfs snapshotter) is higher and grows:

| Episode | Validations | Capture | Share of validation time |
|---|---|---|---|
| `logs/falcon_smoke3` (sympy 24213) | 4 | 17.7 s each, 71 s total | 69% |
| `logs/falcon_smoke5_marker` (sympy 24213) | 3 | 16 to 18 s each, 50 s total | 72% |
| `logs/falcon_live_marker1` (conan 17092) | 5 | 30 s once, then 4 timeouts at 60 s | 4 of 5 blocked, about 274 s lost |

On smoke5 capture was about 20% of agent time. A commit reads the whole writable layer (the container's own changes on top of the image) and, on the containerd store, packs it into a new image, so its cost tracks the layer size and rises as an episode installs or builds things. The primary gate is raw full window GPU joules against a 10% target, so a fixed idle tax on every validation works directly against the hypothesis, and blocked validations remove the very evidence FALCON exists to use. Every new arm pays it, `falcon_validation` included.

Timings measured on the same host (sympy image, 2026-12-12): `docker diff` 2.1 to 2.2 s; tarring the whole 38 MB worktree 0.27 s; a commit of a fresh container with a one line change 11.8 s. Ordinary agent activity (imports, a pytest run, `git commit`) changed nothing outside `/testbed` apart from git ignored caches. These are separate component timings: no full transplant has been run yet, clone preparation has not been timed, and `docker diff` has not been timed on conan. The runtime itself, though, installs tmux when the image lacks it ([docker.py:156](../../../src/eval_pipeline/utils/docker.py#L156)), which changes 85 paths outside `/testbed` (about 81 MB, mostly apt package lists) in every such episode.

### Measured after the first build (2026-12-13 and 2026-12-14)

Live `falcon_graph` episodes with the transplant built (commit `aa3995c`), served by Devstral:

| Episode | Validations | Capture | Of which `docker diff` | Clone preparation | Capture share of raw episode GPU joules |
|---|---|---|---|---|---|
| `logs/falcon_0007_sympy_devstral` | 2 | 2.7 and 2.9 s | 2.2 and 2.1 s | 1.2 and 1.4 s | about 1.8% |
| `logs/falcon_0007_conan_devstral` | 3 | 8.6, 8.1, and 7.9 s | 8.1, 7.6, and 7.4 s | 1.2 s each | about 0.6% |

All five used `transplant`, with no fallback and nothing blocked. The joule share is an estimate: capture seconds times the 121 W idle baseline, over `energy.details.total_joules_raw`. The Gemma episodes of the same tasks (`logs/falcon_0007_sympy`, `logs/falcon_0007_conan`) made no validation, so they say nothing about capture.

A change time scan (`find / -xdev -newerct <container created time>`, run as root inside the container) was compared with `docker diff` in throwaway containers on the same host:

| Image | Files | `docker diff` | Scan |
|---|---|---|---|
| sympy 24213 | 70,753 | 1.9 to 2.4 s | 0.49 to 0.50 s (0.65 s on first use) |
| conan 17092 | 236,708 | 7.4 to 7.9 s | 1.98 to 2.00 s (2.45 s on first use) |

The scan listed every path `docker diff` reported as added or changed. That included a moved image directory, a renamed file, a file with a backdated modification time, a hard link, a deleted and recreated directory, a locked directory, and a FIFO. Its only extra paths were `/`, `/etc`, and entries Docker itself creates. The parent of every deleted path was also in the scan. These runs were on a warm file cache; a cold one has not been timed.

## Requirements

**User stories**:
- As a researcher, you can measure FALCON's energy without a 16 to 60 second idle commit inside every validation.
- As a repairing agent, your validations are not blocked by capture timeouts on large task images.
- As a reviewer, you can see which capture path each validation used, why, and what it cost.

**Acceptance criteria**:
- **AC-28**: Each `validate_patch` capture first lists the candidate's changed paths (AC-36) and, when eligible, builds a **transplant snapshot**: one archive holding every changed path outside the ignore list, plus a **prune manifest** (the type of each archived path, and the child names of each archived directory and of `/`). Regular files, symlinks, and directories (as single entries, no recursion) keep numeric owners, modes, and modification times. No Docker image is created on this path.
- **AC-29**: Every clone of a transplant snapshot (validation, reproduction, each probe) is created from the candidate's own image ID with the candidate's `Env`, `WorkingDir`, and `User`. After start it is pruned of stale paths, then receives the archive, before the environment preamble (spec 0005) runs. Its filesystem then matches the candidate everywhere except ignore list paths, including where a path changed type or a directory was deleted and recreated.
- **AC-30**: The capture falls back to today's commit path (pause, image ledger) and records the reason: `scan_failed` (any nonzero exit, a record it cannot parse, no usable created time, or a host clock that stepped back), `scan_timeout` (over 20 s), `unsupported_file_type` (not a regular file, symlink, or directory), `archive_failed` (any archive error, a vanished path, or over 20 s), `archive_over_cap` (archive over 256 MiB, or its type and child name records over 64 MiB), or `clone_prepare_failed` (preparing the validation clone failed). One 60 s capture limit covers the scan, the archive, and any fallback commit, which gets only the time left. If that is too little, the result is `capture_blocked`.
- **AC-31**: The snapshot carries the fields in *Data model*. `falcon.json` moves to `schema_version` 5 (the first build used 4, with `capture_diff_seconds`). Validation events carry `capture_method`, `fallback_reason`, `capture_scan_seconds`, and `capture_archive_bytes`; for a transplant `snapshot_id` holds the snapshot digest. Every isolated result gains `clone_prepare_seconds`. The `coverage` block of `falcon.json` counts validations by capture method and by fallback reason, and reports total capture seconds and total clone preparation seconds separately.
- **AC-32**: A transplant snapshot's digest covers the base image ID, archive digest, prune manifest, and clone config; the same candidate state always gives the same digest. State includes file metadata and child names, so a test run that only adds `__pycache__` folders may change the digest. That is safe: digests label evidence, and no check requires two captures to match. Freshness checks, reproduction equivalence, and round retention behave as spec 0004 defines for a commit snapshot. Each archive has its own ledger entry (kind `archive`), reserved before any byte is written, so it is removed and verified gone after success, failure, timeout, cancellation during capture, and round completion.
- **AC-33**: Every new arm (`falcon_validation`, `falcon_prose`, `falcon_graph`, and the others in spec 0004) uses this capture path. The control arm's tools, prompts, and decisions are unchanged.
- **AC-34**: On `falcon_graph` episodes of `sympy__sympy-24213` and `conan-io__conan-17092` (SWE-bench Live), run with the scan in place and served by either study backbone (`RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` or `mistralai/Devstral-Small-2-24B-Instruct-2512`), at least one validation runs, every validation has `capture_method` `transplant`, and none ends `capture_blocked`. The median `capture_seconds` is 2 s or less on sympy and 4 s or less on conan.
- **AC-35**: On the 10 calibration tasks frozen by spec 0004, the parity mode (see *Parity mode*) shows the same status, exit status, classification, and failure signature for both capture paths, with the commit result as the reference. A validation after a `pip install` transplants and matches its commit result. A FIFO (named pipe) under `/testbed` falls back with `unsupported_file_type` and completes through the commit path.
- **AC-36**: The capture finds changed paths with one read only scan inside the candidate, run as root: every path on the container's root filesystem whose change time (ctime, which programs can't set directly) is later than the container's `Created` time. `docker diff` is not called outside parity mode. Paths Docker itself creates (see *Runtime paths*) are never archived or pruned. A deleted path is absent from every clone, including a top level one such as `/srv`, unless it is on the ignore list.
- **AC-37**: In parity mode, each validation also runs `docker diff` and compares it with the scan, after the ignore list and runtime paths are removed. The comparison fails if the scan missed an added or changed path, or if the prune manifest would leave a deleted path in the clone. Extra paths found by the scan are counted, not failed. A `docker diff` that fails or times out voids the comparison, and a void comparison doesn't count as a pass.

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

### Options for the remaining cost (2026-12-14)

**Change time scan (chosen).**
- Pros: about four times faster than `docker diff` on both images; saves an estimated 0.4 to 1.1% of raw episode joules; leaves more room under the 20 s limit on larger images; works without host root.
- Cons: relies on change times, so it needs its own proof; deletions must be worked out from directory contents.

**Stop here and keep `docker diff`.**
- Pros: no new code; capture is already about 0.6 to 1.8% of episode joules.
- Cons: every validation pays 2 to 8 s of idle GPU time, and larger images move toward `diff_timeout` and the slow commit.

**Reuse the last snapshot when nothing changed.**
- Pros: a repeated validation skips capture entirely.
- Cons: only 1 of the 5 measured validations repeated a state; the freshness digest doesn't cover the whole container, so safe reuse needs a full change check first.

## Decision

**Chosen option**: Option 2, transplant with commit fallback.

Capture state by replaying the candidate's changed paths into clones of its own image, with the commit as the recorded fallback. Find those paths with a change time scan inside the container, and prove the scan against `docker diff` in parity mode.

## Rationale

The cost is in packing the writable layer into an image, not in reading what changed: on sympy the diff and archive should take about 2.5 s together (an estimate from separate timings) where a commit takes 12 to 18 s. Whether that holds on conan, where commits time out, is unmeasured, so the first build task is a prototype that settles it before anything else is built. Replaying the whole diff, rather than only `/testbed`, keeps the runtime's tmux install and an agent's `pip install` on the fast path; a repo only rule would have fallen back on every episode. Keeping the commit as a fallback means anything the transplant cannot represent is still captured exactly, and the reason is visible in the records. No pause is needed: the episode lock and quiescence check already hold, and the existing before and after freshness digests invalidate a validation whose candidate changed during the read. Option 1 leaves the timeout failure in place, and Option 3 keeps paying the commit exactly where diagnosis happens. The parity check (AC-35) gates the switch before the study freezes, because the calibration table and every scored number depend on clones behaving as they did.

**Why the scan, and why now.** With the commit gone, `docker diff` is 72 to 94% of capture time. It compares the whole container with its image, while the scan only checks each file's change time. Image files get their change times when the image is unpacked, before the container exists, so anything later was touched by the episode. Installers and `touch` can backdate a modification time but not a change time, which is why the scan uses the latter. The saving is small next to the 10% target, so it is worth taking only while it is cheap: parity and calibration have not run yet, and changing capture after them would mean redoing both. `docker diff` stays in parity mode as an independent reference.

## Feature design

### Capture flow

Under the episode scheduling lock. One 60 s clock, additionally bounded by the validation budget as today, starts here and covers every step, including a fallback commit.

1. `check_capturable` as today. Keep its `docker inspect` result for `Image` (base image ID), `Created` (the scan's reference time), and `Config.Env`, `Config.WorkingDir`, `Config.User` (clone config). An inspect failure is `capture_blocked`, as today.
2. Scan the candidate with one `docker exec -u 0`, bounded at 20 s both inside the container and on the host: `find / -xdev -newerct <Created>`, printing NUL separated paths. `-xdev` stays off `/proc`, `/sys`, and other mounts. Pass `Created` exactly as Docker reports it (UTC, with nanoseconds). Both limits use `CAPTURE_SCAN_SECONDS`, which replaces `CAPTURE_DIFF_SECONDS`; the inner one is rounded up to a whole second, as the archive step does. Any nonzero exit is `scan_failed`, because `find` reports an unreadable folder or a vanished file that way and the list may be incomplete. This should be rare: the scan runs as root, could read a locked folder in testing, and background processes were already refused in step 1.

   Before the scan, compare the host's wall clock with its monotonic clock. `FalconSandbox` stores the difference between them when it is created. If that difference has since dropped by more than 1 s, the clock stepped back and change times can't be trusted, so the reason is `scan_failed`.
3. Drop `/`, runtime paths, and entries matching the ignore list. Sort the rest into the copy list. There is no deletion list: a deletion changes its parent directory, so the parent is in the copy list and its child names show what is gone. `/` is never archived, but its child names are always recorded.
4. Reserve the archive's ledger entry. Then one `docker exec -u 0` in the candidate, bounded at 20 s, checks the type of each copy list path, records the child names of each listed directory and of `/`, and streams a GNU format tar of the sorted list (`--no-recursion`, numeric owners) to the reserved host path. Stop reading as soon as the stream passes 256 MiB. If the type and child name records pass 64 MiB (`CAPTURE_MANIFEST_BYTES`), the reason is `archive_over_cap`. Never use a cut off list, because the prune step would then delete files the candidate still has.
5. Compute the archive digest and the snapshot digest. Return a transplant snapshot.

Any failure in steps 2 to 4 releases the archive entry, records the matching reason from AC-30, and runs the existing commit path with the time left on the clock.

Archives live in a per episode directory made with `tempfile.mkdtemp` (mode 0700, under `TMPDIR`). `reconcile_episode` removes the directory at episode end.

### Clone preparation (transplant snapshots)

In `_run_in_clone`, in place of creating from a captured image:

1. `docker create` from `base_image_id` with `-e` for each `Env` entry, `-w` for the repository root as today, and `-u` only when the candidate's `User` is not empty, plus every flag the clone gets today (network none, dropped capabilities, no new privileges, resource limits, `sleep infinity`, ledger labels).
2. `docker cp -` the scripts tar (unchanged), now also carrying the prune manifest as NUL separated files. Then `docker start`.
3. Prune with one `docker exec -u 0`, parents before children and never following symlinks. Remove each archived path whose type in the clone differs from the manifest, and each child of an archived directory or of `/` that the candidate did not have. Never remove an ignore list path, a runtime path, or `/falcon_exec` (the clone's own scripts folder). These are fixed names in the prune script, skipped whether or not the candidate has them. If any other removal fails, clone preparation fails.
4. `docker cp -` the archive to `/`. Ownership comes from the tar (confirmed on this host). Then `run.sh` as today.

Pruning must come before the copy: `docker cp` refuses to replace a directory with a symlink or file (confirmed on this host).

Steps 1 to 4 are timed as `clone_prepare_seconds`. If they fail for the validation clone, release the transplant, recheck freshness, and fall back once to a commit with reason `clone_prepare_failed`; the time spent counts against the 60 s clock. If they fail for a reproduction or probe clone, the result is `resource_error`, as clone failures are today. Commit snapshots keep today's clone path.

### Parity mode

Setting `FALCON_CAPTURE_PARITY=1` (off by default) makes each validation run through both paths. Under one hold of the episode lock: read freshness, capture by transplant, run `docker diff` (bounded at 60 s), capture by commit, read freshness again, then run the command once in a clone of each. Any freshness change voids the comparison. The agent receives the transplant result, and the event records both. On a mismatch, run the commit clone once more: if the two commit runs disagree, the command is flaky and is reported separately; otherwise it is a parity failure.

The event also records the AC-37 comparison: `scan_missed` (added or changed paths the scan didn't list), `deletions_kept` (deleted paths the clone would still hold), `scan_extra_count`, and `scan_check` (`pass`, `fail`, or `void`). A path `docker diff` reports as deleted counts as gone if it, or any folder above it, is missing from its parent's child names, or if a folder above it is now a file or symlink. Otherwise it goes in `deletions_kept`. `scan_extra_count` counts copy list paths that `docker diff` didn't report, so it always includes `/etc`. Parity mode has its own clock, so these extra steps don't use up the 60 s capture limit.

Parity episodes are marked in `falcon.json` and never used for energy, cost calibration, or scored results.

### Ignore list

`CAPTURE_IGNORE` in `falcon_sandbox.py`, matched against each scanned path:

- any path with a `__pycache__` component
- under `/tmp`, `/root/.cache`, `/var/lib/apt/lists`, `/var/cache/apt`, `/var/log`

Directory entries such as `/root` or `/var` that appear only because an ignored child changed are copied as plain directory entries; that is harmless metadata. Deletions of ignored paths are dropped too, so a clone may still hold the image's copy of them.

### Runtime paths

`CAPTURE_RUNTIME` in `falcon_sandbox.py`: `/proc`, `/sys`, `/dev`, `/.dockerenv`, `/etc/hostname`, `/etc/hosts`, `/etc/resolv.conf`, `/etc/mtab`. Docker creates these in every container, so the clone has its own. `docker diff` left them out in the comparison above, so dropping them changes nothing from the first build. Creating them also updates `/etc` itself, so `/etc` is always in the copy list as a plain directory entry, which is harmless.

### Data model

**Snapshot** (in memory, one per validation):

| Field | Type | Set when | Notes |
|---|---|---|---|
| `method` | `"transplant"` or `"commit"` | always | |
| `digest` | sha256 | always | transplant: over canonical JSON of base image ID, archive digest, prune manifest, clone config; commit: today's image digest |
| `op_id` | str | always | ledger entry: kind `archive` for a transplant, `image` for a commit |
| `capture_seconds` | float | always | total, scan included |
| `scan_seconds` | float or null | always | null when the scan never started |
| `base_image_id` | str | transplant | candidate's `Image` |
| `archive_path` | str | transplant | in the episode capture directory |
| `archive_digest` | sha256 | transplant | |
| `archive_bytes` | int | transplant | |
| `prune_manifest` | object: `types`, `children` | transplant | type of each archived path; child names of each archived directory and of `/`. `/` is keyed as `"/"` in `children` and has no entry in `types`, so the check that types match the copy list leaves it out |
| `clone_config` | object: `env`, `working_dir`, `user` | transplant | from candidate inspect |
| `image_name`, `image_id` | str | commit | as today |
| `fallback_reason` | enum or null | commit | the six reasons in AC-30 |

**Validation event** (`falcon.json`, `schema_version` 5): adds `capture_method`, `fallback_reason`, `capture_scan_seconds`, `capture_archive_bytes` (null for commit), and in parity mode `parity` (both results and the AC-37 fields). `snapshot_id` is the image ID for a commit, the snapshot digest for a transplant. `snapshot_digest` is unchanged in meaning.

**Isolated result**: adds `clone_prepare_seconds` (float).

**Ledger entry**: `kind` gains `archive`, named by its host path; `release` deletes the file and checks that it is gone. **Round**: `cleanup_outcome` gains `archive_removed`.

Relationships: one validation event has exactly one snapshot; one snapshot has one or more isolated results (validation, reproduction, probes), all sharing its digest.

### Value sourcing

| Action | Value | Source |
|---|---|---|
| capture | base image ID, clone config | `docker inspect` of the candidate: `Image`, `Config.Env`, `Config.WorkingDir`, `Config.User` |
| capture | scan reference time | `docker inspect` of the candidate: `Created` |
| capture | copy list | scan output, minus `/`, `CAPTURE_RUNTIME`, and `CAPTURE_IGNORE` |
| capture | deletions | not listed: the clone's directory children minus the manifest's child names |
| capture | file types, child names | the archive exec inside the candidate |
| capture | archive bytes, digest | the host archive file |
| capture | `fallback_reason` | the step that failed, mapped as in AC-30 |
| clone | filesystem | base image, pruned by the manifest, plus the archive |
| clone | environment, user | `clone_config` |
| clone | cwd | the fixed repository root, as today |
| parity | `scan_missed`, `deletions_kept` | `docker diff` output against the copy list and prune manifest |
| report | counts by method and reason | validation events |
| report | capture vs clone overhead | `capture_seconds`, `clone_prepare_seconds` |

### Key invariants

- A transplant snapshot never creates a Docker image. The ledger tracks its archive and its clones.
- Every clone of one snapshot gets the identical archive and prune manifest (same digest).
- Candidates with mounts never reach the scan: `check_capturable` already refuses them, so `-xdev` can't hide workspace changes.
- The candidate container is only read: inspect, the scan, and the archive read. Parity mode adds `docker diff` and a commit.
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
- Scan coverage: a moved image directory, a renamed file, a backdated file, a hard link, and a file name with a newline all reach the clone, verifies **AC-36**
- Deletions without a list: a nested file, a whole directory, and a top level directory (`/srv`) are gone from the clone, while `/falcon_exec` and runtime paths survive, verifies **AC-29**, **AC-36**
- Unsafe scans: a nonzero `find` exit, a clock stepped back, and child name records over 64 MiB each fall back to commit, verifies **AC-30**
- Runtime paths: an untouched container archives nothing but the `/etc` directory entry, verifies **AC-36**
- Scan check: a path hidden from the scan makes `scan_check` `fail`; a `docker diff` timeout makes it `void`, verifies **AC-37**
- Shared clock: a slow scan leaves the commit only the remaining time, verifies **AC-30**
- Commit timeout after fallback returns `capture_blocked`, verifies **AC-30**
- Records: schema 5 fields, `snapshot_id` per method, `clone_prepare_seconds` on validation, reproduction, and probe results, verifies **AC-31**
- Digest: two captures of an unchanged candidate give the same digest, verifies **AC-32**
- Freshness: the candidate changes between before and after reads; the validation is invalidated as today, verifies **AC-32**
- Cleanup: the archive is gone after success, failure, rejection, timeout, cancellation during the archive exec, and round completion, verifies **AC-32**
- All arms: `falcon_validation` and `falcon_graph` both record `capture_method`; control unchanged, verifies **AC-33**
- Live targets and parity, verifies **AC-34**, **AC-35**

## Build plan

Skateboard: prove the idea cheaply, then ship the whole usable path (capture, clone, fallback, records) for every arm, then widen the proof.

**Built** (commit `aa3995c`; live results in *Measured after the first build*):

1. Prototype on the sympy and conan images. Informs **AC-28**, **AC-29**, **AC-34**
2. Transplant capture in `FalconSandbox`, with the ledger entries, shared clock, and commit fallback. Satisfies **AC-28**, **AC-30**, **AC-32**
3. Clone preparation in `_run_in_clone` (create, prune, copy) and its one time fallback. Satisfies **AC-29**, **AC-30**
4. Callers, records, and coverage counts. Satisfies **AC-31**, **AC-33**
5. Replace `docker diff` with the scan in `_capture_transplant`: runtime paths, the new fallback reasons, root child names, and a prune step without a deletion list. Rename the diff fields to scan fields and move to schema 5. Update the fallback, record, and prune tests, and add the scan coverage and deletion scenarios on the real sympy image. Satisfies **AC-28**, **AC-29**, **AC-30**, **AC-31**, **AC-36** Built 2026-12-14 (commit `fa7ff02`): capture took 1.0 to 1.1 s on sympy and 2.4 to 3.1 s on conan in test containers.
6. Run one live sympy and one live conan episode with the scan, on either backbone. If a median is over its AC-34 limit, stop and return to `/architect`. Satisfies **AC-34** Done 2026-12-14 on Devstral (`logs/falcon_scan_sympy`, `logs/falcon_scan_conan`): 3 and 2 validations, all `transplant`, none blocked, median capture 1.15 s on sympy and 2.70 s on conan.

**Remaining**, in this order:

7. Add parity mode with the scan check, and test it on the sympy image. Run it on the 10 calibration tasks (needs the task list frozen by spec 0004) plus the `pip install` and FIFO cases. Any missed path blocks the study freeze until it is fixed. Satisfies **AC-35**, **AC-37**
   - [x] Parity mode, the scan check, and their tests on the sympy image, with the `pip install` and FIFO cases. Built 2026-12-14, not yet committed.
   - [ ] The run on the 10 calibration tasks, which waits for the frozen task list.
8. Collect fresh calibration cost samples in separate episodes, after step 7 passes. Supports spec 0004's calibration table.

To undo step 5, revert its commit; no stored data needs converting.

## Consequences

**Positive**:
- Capture dropped from 16 to 18 s to about 2.8 s on sympy, and conan went from timeouts to about 8 s. The scan should bring these to about 1 to 1.3 s and 2.5 s (estimates, checked by build task 6).
- No capture image to create or reconcile late on the normal path.
- Overhead is visible per clone, not hidden in one capture number.

**Negative / tradeoffs**:
- Two capture paths to maintain; the fallback is rarely exercised, so its tests matter.
- Every clone now pays a prune and an archive copy (1.2 to 1.4 s for the whole clone preparation, counted in probe cost), so the calibration table must be collected after this change.
- Fidelity rests on the change time scan being complete and on the ignore list being truly irrelevant; the parity check is the main proof, and new task families could break it.
- The scan needs GNU `find` in the task image, which the archive step already needs. It also trusts the host clock, so a clock that steps back by more than 1 s during an episode sends captures to the slower commit path.
- `__pycache__` isn't copied, so a clone uses the image's compiled files. Python rechecks them against each source file's size and modification time, so stale code could run only if an edit kept both the same.
- Records from the first build (schema 4) use the old field names, so scripts that read both must handle each.
- Extended attributes are not carried. File capabilities would have no effect anyway, because clones drop capabilities and set no new privileges.
- Development measurements and any calibration samples taken with commit clones are not comparable and must be retaken.

**Neutral**:
- Spec 0004's *Disposable container boundary* paragraph on committing through a temporary image now describes the fallback path, and its tradeoff note of about 11 seconds per commit is superseded by the measurements above.

## Follow-up

- [ ] Snapshot reuse across validations with identical state, only if measured validation counts show capture still matters. The scan could supply the whole container change check it needs.
- [ ] Find out why both Gemma episodes ended without calling `validate_patch`. This is about validation uptake (spec 0004, AC-13), not capture, but FALCON can't help on a backbone that never validates.
- [x] Measure a replacement for `docker diff` if it grows past a few seconds: done on 2026-12-14, replaced by the scan. A host side diff isn't needed.

## References

**Project sources**:
- Spec [0004](index.md) (AC-5, *Disposable container boundary*, *Fixed limits and policy*) and spec [0005](0005-validation-environment-parity.md) (environment preamble)
- [falcon_sandbox.py](../../../src/eval_pipeline/agents/execution/falcon_sandbox.py) (capture and clone code), [docker.py](../../../src/eval_pipeline/utils/docker.py) (runtime tmux install)
- Smoke records `logs/falcon_smoke3`, `logs/falcon_smoke5_marker`, `logs/falcon_live_marker1` (local, not versioned). The capture timings were read from them on 2026-12-12; the folders were no longer on the development host on 2026-12-13, so the table in *Context* can't be rechecked unless they are restored
- Component timings measured on the development host on 2026-12-12; scan and `docker diff` comparison on 2026-12-14
- Live records `logs/falcon_0007_sympy_devstral`, `logs/falcon_0007_conan_devstral`, `logs/falcon_0007_sympy`, `logs/falcon_0007_conan` (local, not versioned)

**Practices & standards**:
- Measure before optimising: the design follows the measured capture share, not an estimate
- Keep the old path as a recorded fallback while a new path is proven (strangler pattern)

**Links** (web verified 2026-12-12):
- Docker docs, `docker container commit` (pauses by default; excludes mounted volume data): https://docs.docker.com/reference/cli/docker/container/commit/
- Docker docs, `docker container diff` (A added, C changed, D deleted): https://docs.docker.com/reference/cli/docker/container/diff/
- Docker docs, `docker container cp` (tar from STDIN with `-`; works on stopped containers): https://docs.docker.com/reference/cli/docker/container/cp/
- Docker docs, containerd image store (snapshotters instead of classic storage drivers): https://docs.docker.com/engine/storage/containerd/
