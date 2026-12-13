# 0005. Validation clone environment parity

**Date**: 2026-12-09
**Parent**: [0004 FALCON executable diagnosis](index.md)

## Summary

Every FALCON clone (the disposable copy where validation, reproduction, and probes run) will start its shell the way the agent's own bash tool does, by reading the same shell startup files. Today the clone skips them, so `python` is the base conda install instead of the task's `testbed` environment, and validations fail for reasons unrelated to the patch. The fix is a small, fixed preamble (a few shell lines the host runs before setup), a distinct `environment_failed` status when that preamble breaks, a recorded environment fingerprint, and one corrected sentence in the validation instructions.

## Context

Spec 0004 runs each validation in a sibling container made from a snapshot of the candidate, and runs setup plus command in one `bash --noprofile --norc` process ([falcon_sandbox.py:542](../../../src/eval_pipeline/agents/execution/falcon_sandbox.py#L542)). That shell reads no startup file. The agent's bash tool instead opens an interactive `/bin/bash` inside tmux ([utils/docker.py](../../../src/eval_pipeline/utils/docker.py), `new-session ... /bin/bash`), which reads `~/.bashrc`. On SWE-bench images that file is one line: `source /opt/miniconda3/etc/profile.d/conda.sh && conda activate testbed`.

Measured on `swebench/sweb.eval.x86_64.sympy_1776_sympy-24213`: the clone style shell resolves `python` to `/opt/miniconda3/bin/python` (prefix `/opt/miniconda3`, no repository dependencies), while an interactive shell resolves it to `/opt/miniconda3/envs/testbed/bin/python`. So a command that works in the agent's bash can fail in validation with an import error. That error isn't a failure of the patch.

The smoke 3 episode shows the cost. The orchestrator made four validations: one `setup_failed` after it tried `pip install mpmath` (clones have no network), and one more that only worked after it pointed `PYTHONPATH` at the testbed site packages by hand. Coverage recorded zero recognized failures and zero eligible failures. FALCON's whole effect runs through eligible failed validations, so with this gap the diagnostic arms mostly measure environment noise, and the validation only arm pays capture cost for nothing.

The current instruction block tells the model that its shell state is not inherited and to put activation in `setup_command`. The model did not follow that reliably, and it has no way to know which activation the image expects. Spec 0004 also forbids guessing setup or inherited shell state, so any fix must come from the image itself, not from benchmark knowledge in the host.

## Requirements

Acceptance criteria continue the parent's numbering, so verify steps stay unambiguous.

**User stories**:

- As a repairing agent, you can validate with the same command that worked in your bash session and get the same interpreter and packages.
- As a researcher, you can tell an environment problem apart from a model's bad setup command, and see which environment each clone actually ran in.

**Acceptance criteria**:

- **AC-14**: Every clone execution (validation, reproduction replay, and each probe) runs a host fixed preamble in the same shell, before setup and command. The preamble sources `/etc/bash.bashrc` and then `$HOME/.bashrc` of the exec user, each only when readable, with `PS1` set. On the sympy 24213 image, `command -v python` in the clone resolves to `/opt/miniconda3/envs/testbed/bin/python` and `CONDA_DEFAULT_ENV` is `testbed`.
- **AC-15**: Preamble stdout and stderr never enter the streams the adapters classify. They go to a separate preamble log, retained up to 8 KiB.
- **AC-16**: When sourcing a readable startup file returns nonzero, a startup file ends the shell (`exit` or `exec`), or the preamble does not finish inside the setup allowance, the execution ends with status `environment_failed`. Setup and command do not run. It counts as blocked: it consumes no diagnostic round, is never a recognized or eligible failure, does not count as `validated` at the submit gate, and has its own coverage count, separate from `setup_failed`. The model facing result says it is an infrastructure problem, not the model's `setup_command`.
- **AC-17**: Each clone execution record carries an `environment` object (fields in the data model below) captured after the preamble and before setup. Every validation result shown to the model in the new arms ends with one line, `environment: python=<python_path>`. Episode metadata and study manifests record the preamble digest next to the instruction digests.
- **AC-18**: In the validation instruction block, the sentence about shell state not being inherited is replaced with the frozen text in *Instruction change* below. Both role digests change and are recorded. The control arm's prompts and tools stay unchanged.
- **AC-19**: A Docker test on the real sympy 24213 image passes: the smoke 3 reproduction command, with empty setup, imports sympy and reaches its own logic, with no `ModuleNotFoundError`. A rerun of the sympy 24213 `falcon_validation` episode then shows the testbed fingerprint on every clone execution, and no validation output contains `ModuleNotFoundError` for a package installed in testbed.

## Options considered

- **Replay startup files (chosen).** The host sources the same files an interactive bash reads. It mirrors the agent's shell by construction, uses only what the image ships, and works on SWE-bench Live images too. Con: an rc file guarded with `case $- in *i*)` (a check that returns early unless the shell is interactive) still returns early, because a script shell cannot claim to be interactive.
- **Snapshot the live shell state.** Dump the tmux shell's exports and cwd at capture time and replay them. Closest parity, and it also carries in session `export` and `conda activate`. Con: it types into the agent's visible session, makes replay depend on hidden state, and conflicts with spec 0004's rule against inheriting shell state.
- **Run the clone shell as `bash -i`.** Reads the same files natively and passes the interactive guard. Con: without a terminal, bash prints job control warnings to stderr, which is the stream the adapters classify, and job control behavior differs inside scripts.
- **Hardcode `conda activate testbed`.** Simplest. Con: it ties FALCON to one benchmark's layout and fails on images without that environment.

## Decision

**Chosen option**: replay the shell startup files through a host fixed preamble in every clone execution, covering startup state only.

The clone's shell reads the same startup files as a freshly opened agent shell. Anything the agent changes later only in its live shell (an `export`, a `cd`, a `conda activate`) stays the model's job to pass through `setup_command`. Files the agent installed or edited are already in the captured image.

## Rationale

The bug is a mismatch between two shells started differently. The smallest correct fix is to start the clone shell the same way, from the same files, and make that visible. Replaying startup files does exactly that without adding benchmark knowledge to the host, and it stays within spec 0004's rule that the host never guesses setup or inherits live shell state: the files belong to the image, so nothing is guessed. Keeping parity to startup state keeps replay deterministic, which the reproduction check depends on (the same snapshot plus the same scripts must give the same signature).

The new status and fingerprint matter as much as the preamble. Folding a broken startup file into `setup_failed` would blame the model's setup command for a host problem and distort uptake analysis, which is the metric the parent's Follow-up says to watch. The fingerprint turns a silent wrong interpreter into a visible, reviewable field, which also covers the interactive guard limitation: a guarded rc file shows up as a fingerprint without `testbed`, not as a mystery failure.

Small calls made here, each with its runner up:
- **File set and order**: `/etc/bash.bashrc` then `$HOME/.bashrc`, the order an interactive non login bash uses on Debian and Ubuntu images. Runner up: `~/.bashrc` only, which misses system wide setup.
- **Set `PS1` before sourcing**: many default rc files return early when `PS1` is empty, and the agent's shell always has one. Runner up: leave it unset, which drops setup that sits behind that guard.
- **Failure signal**: a missing or unreadable file is skipped silently, the same as bash does. A readable file whose `source` returns nonzero fails the preamble. Runner up: ignore the status, which brings back the silent wrong interpreter.
- **Preamble timeout reported as `environment_failed` with reason `timeout`**, not `setup_timeout`, so the attribution stays correct. Runner up: reuse `setup_timeout`.
- **Fingerprint captured after the preamble and before setup**, so it describes the startup environment, not the model's setup. Runner up: after setup, which mixes the two.
- **Restore shell options and cwd after the preamble**: rc files run in the model's shell, so a stray `set -e`, `set -u`, or `cd` would change how setup and command behave. Restoring keeps the command semantics of today while keeping the activated environment. Runner up: leave them, which is closer to the agent's shell but makes failures depend on rc file style.
- **Show the model its interpreter**: one `environment: python=<path>` line on each validation result costs a few tokens and is the only way the model learns that a guarded image did not activate. Runner up: reviewers only.
- **Leave `PS1` set** after the preamble and record nothing extra for it; the agent's shell has one too. Runner up: unset it, which diverges from the agent's shell.

## Feature design

### Preamble

`_RUN_SH` in [falcon_sandbox.py](../../../src/eval_pipeline/agents/execution/falcon_sandbox.py) gains a preamble ahead of `source setup.sh`, in the same `bash --noprofile --norc` process (keep those flags, so bash itself adds nothing implicit). Behavior, not exact text:

1. Write `/falcon_exec/preamble_started` and record a start timestamp.
2. Save the shell's option state: `__falcon_opts=$(set +o)` and `__falcon_shopt=$(shopt -p)`.
3. Set `PS1='$ '`.
4. For each of `/etc/bash.bashrc` and `$HOME/.bashrc`, in that order, append one line `<path>\t<status>` to `/falcon_exec/preamble_files`, where status is:
   - `no_home` when `$HOME` is unset or empty (second file only), skipped;
   - `unreadable` when the file is absent or not readable, skipped;
   - otherwise the file's sha256 is recorded on the same line, then `source "$f" >>/falcon_exec/preamble.log 2>&1; rc=$?`, and status is `rc`.
   Stop at the first nonzero `rc`.
5. Restore options: `set +eu`, then `eval "$__falcon_opts"` and `eval "$__falcon_shopt"`, then `cd` to the fixed repository root (passed in from `work_dir`).
6. Write `/falcon_exec/preamble_status` as one line: `ok`, or `failed\t<path>\t<rc>`.
7. On `failed`, exit without running setup or command.
8. On `ok`, write `/falcon_exec/env_fingerprint` as one JSON object built with `printf`, every lookup guarded with `|| true` so nothing can abort the shell: `home`, `uid` (`id -u`), `python_path` (`command -v python`), `python3_path` (`command -v python3`), `conda_default_env`, `virtual_env`, `path`, `preamble_seconds`. Empty lookups become JSON null. Then continue to setup exactly as today.

The preamble text is a module constant. Its sha256 is the **preamble digest**. `$HOME` is whatever `docker exec` gives the image's default user, which is the same user the agent's tmux shell runs as; the recorded `home` and `uid` make that checkable.

What the preamble does not defend against, by decision: an rc file's own `exec` redirections can still reach the real streams, and a background process an rc file starts is caught by the existing `descendants` rule (the clone ends `descendants`, as spec 0004 defines). Both are visible in records, and neither occurs on the SWE-bench images measured.

### Status flow

`IsolatedResult` gains `environment: dict | None` and `reason: str | None`, and its status set gains `environment_failed`, as does the operation outcome list in [runtime/falcon.py:426](../../../src/eval_pipeline/agents/runtime/falcon.py#L426). The single setup clock starts at the exec, so the preamble spends setup time.

The host reads all marker files in one `docker exec sh -c` (the existing `setup_status` probe widens to this), both when the process ends and when the setup allowance expires. Rules apply in this order:

| Observed | Status | Reason |
|---|---|---|
| `preamble_status` is `failed` | `environment_failed` | `startup_file_failed` (path and rc kept) |
| Process ended, `preamble_started` present, no `preamble_status` | `environment_failed` | `startup_file_exited` (last line of `preamble_files` names the file) |
| Setup allowance expired, no `preamble_status` | `environment_failed` | `timeout` |
| Setup allowance expired, `preamble_status` is `ok`, no `setup_status` | `setup_timeout` | unchanged |
| `preamble_status` is `ok`, then current setup and command logic | unchanged | unchanged |

After the run ends (including the timeout path, before the clone is removed), the same single exec returns `preamble_files`, `env_fingerprint`, and the last 8 KiB of `preamble.log`. If that read fails, `environment` is null and the status is not changed. On `environment_failed` the workspace read and the clone stability check are skipped; nothing ran that could change source.

Downstream, `environment_failed` follows the path spec 0004 defines for a setup failure at each call site (built today for validation, and in 0004 build plan steps 2 and 3 for reproduction and probes), with its own label: validation returns blocked and reserves no round. Reproduction declines the round as nonreproducible. A probe takes its `unknown` branch, ending the round inconclusive. This needs no new predicate: the round allowance (`decide`, [runtime/falcon.py:503](../../../src/eval_pipeline/agents/runtime/falcon.py#L503)) and the submit gate ([runtime/falcon.py:560](../../../src/eval_pipeline/agents/runtime/falcon.py#L560)) already require `status == "completed"`, so `environment_failed` is never eligible and never validated; tests assert both. Coverage gains `validations_by_role_status` entries like `orchestrator:environment_failed`.

`_render` in [mas/falcon.py](../../../src/eval_pipeline/agents/mas/falcon.py) gets a dedicated `environment_failed` branch. The event's stdout and stderr are not shown and not stored as output. The model facing text is a fixed template: `environment_failed: the validation copy's shell startup failed (<file>, <reason>); this is an infrastructure problem, not your setup_command.`, followed by the last 2048 bytes of `preamble.log`, decoded as UTF-8 with bad bytes replaced. Every other status keeps its current text and adds the final line `environment: python=<python_path or none>`.

The `environment` object is never part of the reproduction signature; rc files may compute volatile values, and only the command's adapter output defines repeatability.

### Instruction change

In `VALIDATION_BLOCK` ([mas/falcon.py](../../../src/eval_pipeline/agents/mas/falcon.py)), replace the line beginning `- setup_command runs first` with exactly:

```
- setup_command runs first, in the same shell as the command. That shell starts like a fresh bash session of yours: your shell startup files run, so the default environment is already active. It has no network. Files you installed or edited carry over; exports, cd, or environment activations you typed later in bash do not, so put those in setup_command.
```

Everything else in the block, and `ORCHESTRATOR_EXTRA`, stays as it is.

### Data model

Additive fields only; `falcon.json` `schema_version` goes up by one.

| Record | Field | Type | Notes |
|---|---|---|---|
| Clone execution (validation, reproduction, probe) | `environment.preamble_status` | `ok` \| `startup_file_failed` \| `startup_file_exited` \| `timeout` | Required |
| | `environment.startup_files` | list of `{path, sha256 or null, status}` | Both paths always listed; status is an rc, `unreadable`, or `no_home` |
| | `environment.home` | string or null | |
| | `environment.uid` | integer or null | |
| | `environment.python_path` | string or null | `command -v python` |
| | `environment.python3_path` | string or null | `command -v python3` |
| | `environment.preamble_seconds` | number or null | Preamble start to fingerprint |
| | `environment.conda_default_env` | string or null | |
| | `environment.virtual_env` | string or null | |
| | `environment.path` | string, capped at 4 KiB | Raw `PATH` |
| | `environment.preamble_log` | string, capped at 8 KiB tail | Never classified |
| Episode metadata | `environment_preamble_digest` | sha256 hex | Next to `instruction_digests` |
| Study manifest | `environment_preamble_digest` | sha256 hex | Frozen with the other digests |

Fingerprint fields are null when the preamble did not reach step 8, or when the readback failed.

### Value sourcing

| Action | Value | Source |
|---|---|---|
| Preamble | Startup file list and order | Module constant (this spec) |
| Preamble | `$HOME` | Image default user's environment through `docker exec` |
| Preamble | File digest and status | Computed in the clone by `sha256sum` and the `source` return code |
| Status mapping | `environment_failed` and its reason | `preamble_started`, `preamble_status`, and `setup_status` files, read in one exec, by the ordered rules in *Status flow* |
| Preamble timeout | Allowance | The existing one setup script limit (30 seconds, `FalconLimits.setup_seconds`) for every purpose, bounded by the owning execution budget (spec 0004 limits table); preamble and setup share it |
| Fingerprint | `home`, `uid`, `python_path`, `python3_path`, `CONDA_DEFAULT_ENV`, `VIRTUAL_ENV`, `PATH`, `preamble_seconds` | Read in the clone after the preamble, by the step 8 `printf` |
| Preamble | Repository root to `cd` back to | The sandbox's existing `work_dir` |
| Model text | `environment: python=` line | `environment.python_path`, or `none` |
| Metadata | Preamble digest | sha256 of the module constant |
| Model text | Message and log tail | Fixed template in this spec plus the last 2048 bytes of `preamble.log` |

### Key invariants

- The preamble is identical for every new arm and every clone purpose. It never reads model input.
- Preamble output never reaches classification.
- Setup and command see the same shell options and cwd as before this change; only variables and functions set by startup files differ.
- `environment_failed` never consumes a round and never counts as validated.
- The live candidate container and the agent's tmux session are not touched by this change.

### Security model

No change to the clone boundary from spec 0004: `--network none`, all capabilities dropped, no host variables or credentials. Startup files come from the captured image, which the agent can edit through bash. That edit lands in a sandboxed clone only, and the recorded file digests make it visible.

### Configuration required

None. No new runner fields, environment variables, or limits.

### Critical test scenarios

- Real sympy 24213 image, empty setup: `python` resolves to testbed and the smoke 3 reproduction imports sympy. Verifies **AC-14**, **AC-19**.
- An rc file that prints to both streams: classified output is unchanged and the text appears only in `preamble_log`. Verifies **AC-15**.
- An rc file ending in `return 3`: status `environment_failed`, setup not run, no round reserved, gate still withholds an unvalidated submit, separate coverage count. Verifies **AC-16**.
- An rc file that sleeps past the setup allowance: `environment_failed` with reason `timeout`, the clone is removed, and the ledger is clean. A fast preamble followed by a setup that sleeps past it still gives `setup_timeout`. Verifies **AC-16**.
- An rc file that calls `exit 0`, and one that runs `exec sh`: `environment_failed` with reason `startup_file_exited`, never `setup_failed`. Verifies **AC-16**.
- An rc file that runs `set -eu` and `cd /`: setup sees `set +e`, `set +u`, and the repository root as cwd. Verifies **AC-14**.
- No `HOME`: `startup_files` lists `$HOME/.bashrc` as `no_home` and the preamble is ok. Verifies **AC-17**.
- No `~/.bashrc` and no `/etc/bash.bashrc`: preamble ok, both files listed as `unreadable`, behavior equals today's. Verifies **AC-14**.
- Every validation result shown to the model ends with the `environment: python=` line; an `environment_failed` result shows no stdout or stderr. Verifies **AC-16**, **AC-17**.
- A reproduction replay and a probe both record the same fingerprint as the validation they follow. Verifies **AC-14**, **AC-17**.
- Prompt digests for both roles change, the control's prompts stay byte identical, and the preamble digest appears in episode metadata. Verifies **AC-17**, **AC-18**.

## Build plan

Skateboard: the fix is small and complete on its own, so it ships as one usable slice ahead of 0004 build plan step 2, then gets proven on a real episode. No migration is needed: nothing is frozen yet, and smoke logs stay as they are (treat them as pre fix evidence).

1. Add the preamble (markers, per file status, option and cwd restore, fingerprint) to `_RUN_SH`, the single exec status probe and readback to `_run_in_clone`, and the `environment_failed` status with its ordered rules. Satisfies **AC-14**, **AC-15**, **AC-16**.
2. Carry `environment_failed` through validation, reproduction, probe, gate, and coverage call sites with the fixed model message. Add the `environment` record fields, the `schema_version` bump, and the preamble digest in episode metadata and manifests. Satisfies **AC-16**, **AC-17**.
3. Replace the instruction sentence and refresh the digest tests. Satisfies **AC-18**.
4. Add the real image Docker test to `tests/test_falcon_sandbox.py`, then rerun the sympy 24213 `falcon_validation` episode and check its records. Satisfies **AC-19**.

## Consequences

**Positive**:
- Validation, reproduction, and probes measure the patch in the environment the agent actually worked in, so eligible failures can occur at all.
- Environment problems are labelled as such, so uptake numbers stop mixing model error with host error.

**Negative / tradeoffs**:
- Every clone execution pays for the rc files (for conda activation, a fraction of a second), inside the setup allowance. A slow conda hook on a cold disk could push a valid setup into `setup_timeout`; the hard gate in Follow-up guards this. Probe calibration must be measured after this change.
- An rc file's own `exec` redirections can still reach the classified streams; this is accepted and visible, not defended.
- An rc file with an interactive only `case $-` guard still returns early. The fingerprint makes it visible, but it does not fix it.
- A last command in an rc file that returns nonzero for a harmless reason will block validation on that image. The image availability check should catch it before formal runs.
- In session `export`, `cd`, and `activate` remain the model's job, so some parity misses remain possible by design.

**Neutral**:
- Instruction digests change before freeze, so earlier smoke episodes are not comparable for uptake.

## Follow-up

- [ ] Hard gate before freeze: during 0004 build plan step 4's image and environment availability check, run the preamble on all 40 development images and report `environment_failed`, non testbed fingerprints, and `preamble_seconds` per image. If the 95th percentile of `preamble_seconds` exceeds 10 seconds, return to `/architect` (a separate preamble allowance) instead of freezing.
- [ ] If any pinned image has an interactive only guard that hides its activation, return to `/architect` rather than adding image specific handling.
