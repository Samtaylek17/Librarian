# 0008. Related test check after a passed validation

**Date**: 2026-12-14
**Updated**: 2026-12-14, after the first live episodes: which files count as a new version for this check, slow files, and a reminder line (AC-51 to AC-54); 2026-12-15, after the second live conan episode: the report labels each new failure against scoring and measures what file selection misses (AC-50, AC-55)
**Parent**: [0004 FALCON executable diagnosis](index.md)

## Summary

When the agent's own check passes, FALCON now also runs the repo's existing tests that relate to the changed files. If a test that passed on the original code fails with the agent's change, that starts a diagnosis, just as a failed check does today. This is needed because in our live episodes the agent only ran tests that passed, even on wrong patches, so diagnosis never started. The check takes at most 30 seconds of test time, makes no model calls, and never blocks a submit. It runs again only when a file that can change its result has changed, so scratch scripts don't cause repeats, and it stops retrying test files that are too slow for it.

## Context

FALCON diagnoses only after a failed `validate_patch` call. In the four live Devstral episodes so far, 10 of 10 validations passed, including those on two wrong conan patches. No diagnosis ever started, so the study would measure FALCON's overhead and none of its benefit.

The failures were there to find. Replaying tests that the agent could already see on its final patches gave this:

| Patch | What the agent ran | What related existing tests showed |
| --- | --- | --- |
| conan, latest (wrong) | one file, 74 passed, twice | 15 new failures: 14 real, 1 outdated test |
| conan, earlier (wrong) | 61, 6, and 67 passed | 5 new failures: 4 real, 1 outdated test |
| sympy, latest (right) | 3 passing validations | no new failures |

These results come from a throwaway prototype using the limits below: 10.8 to 11.1 seconds on conan, with file selection taking 0.1 to 0.4 seconds. The evidence is two tasks, so how often the check helps or raises a false alarm is still unknown. Step 6 of the build plan measures it.

The first live sympy episode with the check on (`logs/falcon_0008_sympy`) showed waste. The agent edited `unitsystem.py` once, then validated four times. The check ran three times, for 90 seconds, about 10.9 kJ at the 121 W idle draw, next to 39.5 kJ measured for the model calls. Between those runs only `debug_dims.py` at the repo root and a `unitsystem.py.bak` copy in the package had come or gone. Two slow files, `test_waves.py` and `test_beam.py`, timed out in all three runs and used 13 of each run's 27 test seconds. Run alone with 4 CPUs, neither finishes within 80 seconds. Both fixes are below.

The second live conan episode (`logs/falcon_0008_v7_conan`, episode `7e1fee6ab0b4`) shows two gaps in how the check is judged. Its one new failure, `settings_test.py::test_possible_values`, was an outdated test: scoring lists it under `FAIL_TO_PASS`, so the reference fix changes it too. The report still counted the unresolved episode as a wrong patch caught. The five failures that made the patch wrong all come from the benchmark's own changed tests; the existing versions of those files pass on the patch (41 of 41), so no choice of files could have found them. On the earlier wrong conan patch, by contrast, the existing `cpp_std_flags_test.py` does fail, with two real `NameError` failures, but it ranked 15th of 54 matched files. Ranking a test that imports a name the changed module defines above the rest of rank 3 lifts it only to 11th. Two patches are too few to change the selection, so the report measures the misses first.

An outdated test is one that describes behavior the fix is meant to replace. A correct patch breaks it too, so a new failure is evidence, not proof.

## Requirements

**User stories**:
- As the researcher, I want diagnosis to start when a patch breaks existing tests the agent did not run, so that the study can measure what diagnosis is worth.
- As the repairing agent, I want to hear which existing tests my change newly breaks, so that I can fix the change or judge the test outdated.

**Acceptance criteria** (numbering continues from spec 0007):
- **AC-38**: The check runs only after a `validate_patch` call that is `completed` and classified `passed`, with a stable candidate and clone, and with source that differs from the initial source. It runs to completion at most once per check fingerprint (the hash of the files that count, AC-51). Every time it does not run, the record says why.
- **AC-39**: Test files are chosen on the host from the workspace already captured, with no model call and no extra capture. The same workspaces and the same earlier timeouts always give the same ordered list of at most 10 files. Only test files present in the initial workspace can be chosen. Benchmark test lists, gold patches, and evaluator results are never read.
- **AC-40**: The runner is detected from the initial workspace: `tests/runtests.py` (Django), then `bin/test` (sympy), then pytest. Passing, failing, and import failure output is recognized for all three.
- **AC-41**: Test running time for one check, on the patch and the original code together, is at most 30 seconds, and at most 10 seconds for one file, plus at most one second to stop a file that overruns. Every chosen file ends with a recorded result. A timeout, a file not reached, or output that can't be recognized never counts as a failure.
- **AC-42**: A new failure is a test that fails on the patch and did not fail on the original code, where the file's run on the original code was recognized. The original code runs only for files that failed on the patch. If that run can't be trusted, the file produces no new failures.
- **AC-43**: New failures open a diagnostic round under the existing limit of two rounds and one round per repair fingerprint. A later round opened by this check also needs at least one failing test that no earlier round had. `falcon_validation` records the round as declined, as it does today. The submit gate's decisions do not change.
- **AC-44**: A round opened by the check uses the new failures as its failure: diagnostic context, reproduction, and probes all use the related test command. Tests that don't fail again in reproduction are dropped, and the round is declined if none remain. The context says the test may be outdated.
- **AC-45**: With new failures, the tool result gains one section of at most 2 KB with the failing test names, a short error excerpt, and the outdated test note. The `result:` line still reports the agent's own command. Without new failures, the tool result is unchanged, except for the line in AC-53.
- **AC-46**: `falcon.json` moves to schema 7 (6 before the update of AC-51 to AC-53) and records each check, its files, results, times, and skip reason, plus episode totals and what opened each round.
- **AC-47**: Setting `related_check_seconds` to 0 turns the check off. An error inside the check is recorded and never changes the validation's status, classification, or gate result. `boad_librarian_caveman` is untouched.
- **AC-48**: Replaying the two recorded wrong conan patches in real containers finds new failures on both, including at least one on each from a saved list of known real failures (the 14 and 4 found by the prototype, without the outdated test). Replaying the recorded correct sympy patch finds none. Each check stays within AC-41's limits, and all clones are removed.
- **AC-49**: One live conan and one live sympy episode finish with the check on, with every check recorded and no check error. A diagnosis is not required to pass, because the agent may get the patch right.
- **AC-50**: A report on the 10 calibration tasks gives the trigger rate, wrong patches caught, false alarms, real failures missed by selection, and energy, as defined in *Calibration report*. Each new failure is labelled `real`, `outdated`, or `unscored` from the scoring results, and only a `real` one makes a wrong patch count as caught. It sets no pass mark. The researcher decides from it whether to freeze, adjust, or turn off the check before the scored tasks.

- **AC-51**: For this check, a file counts when it is a source file that existed in the initial workspace, whatever its type, or a new `.py` source file under a folder that already held Python files at the start, the repo root excluded. Adding, editing, or deleting any other file never causes a new check and never affects which tests are chosen. The submit gate and the round rules keep the repair fingerprint.
- **AC-52**: A test file that timed out at the full per file limit, or that timed out twice, is left out of later checks in the episode, and the next related file takes its place. The record lists the files left out.
- **AC-53**: When a passed validation is `already_checked` and the matched check found new failures, the tool result gains one line that names that validation, gives the number of new failures it reported, and says the check was not run again. It makes no claim about whether they still fail. It opens no round.
- **AC-54**: A replay of the sympy episode's validated states, with `debug_dims.py` and the `.bak` file coming and going and `unitsystem.py` unchanged, completes one check and records the rest as `already_checked`. In the same container, a real edit to `unitsystem.py` then completes a second check that leaves out every file whose recorded timeout had the full 10 second limit. Which files those are depends on machine speed, so the replay reads them from the first check's record; `test_waves.py` was one in all three live runs.
- **AC-55**: Each completed check records every matched file with its rank, in order, before slow files are left out and before the cap of 10, so the report can tell a file that was matched but not chosen from one that was never matched. This adds a field, moves `falcon.json` to schema 8, and changes no behavior.

## Options considered

### Option 1: FALCON runs related existing tests itself

After a passed validation, the host picks nearby tests, runs them, and compares with the original code.

**Pros**:
- Found the failures on both wrong conan patches with no model tokens.
- Works the same way in every episode, so the study can account for it.

**Cons**:
- Adds up to 30 seconds of test time per source version, about 3.6 kJ at the 121 W idle draw.
- Outdated tests can start a diagnosis that isn't needed.

### Option 2: Tell the agent to run broader tests

Change the frozen validation instructions and leave the runtime alone.

**Pros**:
- Almost no code.

**Cons**:
- Relies on the same judgment that chose the narrow tests.
- Costs model turns, and uptake varies between models.

### Option 3: Run the full test suite

**Pros**:
- Misses nothing the repo's tests cover.

**Cons**:
- Takes about 14 minutes on conan, which is far too slow inside an episode.

### When to run again, and slow files (added by the update)

**What counts as a new version**:
- **Files that were there at the start, plus new Python files in existing code folders** (chosen). Catches every case in the live episode. Misses a later edit to a new file at the repo root or a new data file, when nothing that counts changed too.
- **Any new file in a package folder.** Simpler to say, but the `.bak` copy would still have caused a repeat.
- **Keep the repair fingerprint.** Never stale, but pays about 30 seconds each time the agent tidies up.
- **A list of scratch names.** Agents invent names freely, so the list would always lag.

**Slow files**:
- **Leave out after one timeout at the full limit, or two at any limit** (chosen). A file cut short only because the clock was nearly spent gets one more try.
- **Leave out after any timeout.** Loses files that only ran late in the order.
- **Always retry.** Pays up to 10 seconds per file again for no information.

## Decision

**Chosen option**: Option 1: FALCON runs related existing tests itself.

After each passed validation of a new version of the files that count, every FALCON arm runs up to 10 related existing test files, and tests that newly fail start a diagnosis.

**Implementation skills**: none. This extends the project's own FALCON runtime and adds no dependency.

## Rationale

The failure signal was already in the repo, and the agent did not look at it. Having the host look is the cheapest fix that doesn't depend on the agent's judgment. Comparing with the original code keeps failures that were already there from starting a diagnosis. An outdated test still gets through, so the check informs and never blocks.

`falcon_validation` gets the check too. The study can then separate what the extra tests give from what diagnosis gives. The arms keep their current keys because no calibration or formal run has used them yet. Results from the earlier smoke episodes must not be pooled with later ones.

## Feature design

### Flow

```
validate_patch passes (completed, passed, stable, source changed)
  → choose files on the host
  → run them on the patch          (clone of this validation's snapshot)
  → run the failing files again    (clone of the original image)
  → new failures? no  → result unchanged
                  yes → message section + round decision → round or recorded decline
```

The check runs inside the same tool call, after the validation is classified and the candidate is confirmed unchanged, and before the snapshot is released. Put the pure parts (selection, commands, parsing, comparison) in a new `src/eval_pipeline/agents/runtime/falcon_related.py`, and the calls in `src/eval_pipeline/agents/mas/falcon.py`.

### Which files count

Both the decision to run again and the choice of tests use one set of files. A path counts when `is_source_path` accepts it and one of these holds:

1. It existed in the initial workspace. Any file type counts, and so does deleting it or changing its mode.
2. It is a new `.py` file, and at least one folder above it, other than the repo root, directly held a `.py` file in the initial workspace.

The **check fingerprint** is `manifest_digest` over the counted entries of the captured workspace. Compute it as soon as a validation has read its workspace and keep it on the event; it is null when no workspace was read. The initial one is the same function over the initial workspace, computed once at the start of the episode. Existing test files stay outside it, as they are outside the repair fingerprint, so editing only a test does not cause a new check.

The check fingerprint is used only here. The submit gate, the round allowance, and the original code comparison keep the repair fingerprint, so a scratch file still counts as a change for them.

### When it is skipped

Every validation event carries a `related_check` record, including rejected, blocked, and timed out ones. Evaluate in this order and record the first match as `skip_reason`:

| Reason | Condition |
| --- | --- |
| `disabled` | `related_check_seconds` is 0 |
| `validation_not_passed` | Status is not `completed` (this covers every early return and a candidate that changed), or classification is not `passed` |
| `clone_source_changed` | The validation changed source inside its own clone |
| `parity_mode` | `FALCON_CAPTURE_PARITY=1`, which is only for checking capture |
| `unchanged_source` | Check fingerprint equals the initial one |
| `already_checked` | A check with status `completed` exists for this check fingerprint; record its validation ID |
| `no_python_change` | `changed_files` is empty, for example when only `setup.cfg` changed |
| `no_related_tests` | Selection found nothing |
| `only_slow_tests` | Every selected file is left out as slow |
| `insufficient_time` | Less than 360 seconds left in the episode: 120 for the check (30 for tests, two startups of 30, two cleanup reserves of 15) and 240 for a round |

A change to a counted file that is not Python, made after a Python change, does run the check again, because `changed_files` is measured from the initial workspace and is then not empty.

Skips other than `already_checked` are not remembered. Another validation of the same source repeats the file selection, which takes under half a second and runs no tests. That is accepted.

The time guard is the same in every arm, so `falcon_validation` skips in the same cases. It reads the episode deadline, not the validation's own budget. The check sets its own deadline of 120 seconds from its start.

A check that ends in `error`, which includes being cancelled, does not count as `already_checked`, so the next passed validation tries again.

### Choosing the files

Changed files are the `.py` files whose bytes differ between the initial workspace and the captured one, and that either count (*Which files count*) or are test files that existed at the start. Deleted files are included. New scratch files are not, so they can't change the choice or the order. A changed file that the source classifier excludes, or that matches a test name pattern below, counts only for rank 0. The other changed files are the changed modules used by ranks 1 to 4. A candidate test file exists in both workspaces and has a basename matching `test_*.py`, `*_test.py`, `*_tests.py`, `test.py`, or `tests.py`. For Django it must also sit under `tests/`, since the runner takes labels from there.

Each candidate gets the lowest matching rank:

| Rank | Rule |
| --- | --- |
| 0 | The agent changed this existing test file |
| 1 | Its name matches a changed file: `test_<name>`, `<name>_test`, or `<name>_tests` |
| 2 | It imports the changed module |
| 3 | It imports names from the changed module's package, when that package is not top level |
| 4 | It sits in the nearest `test` or `tests` folder, walking up from the changed file |

The module name is the file path with a leading `src/` or `lib/` and a trailing `/__init__` removed. Imports are found by matching absolute `import` and `from` lines in the text. Relative imports are not resolved; rank 4 usually covers those repos. In Django, tests live in a top level `tests/` folder, so rank 4 rarely applies and ranks 1 to 3 do the work. The prototype found 10 files for a change to `query.py`, but no wrong Django patch has been replayed yet.

Within a rank, order by the number of path words shared with a changed file (more first), then file size (smaller first), then path. Drop the files left out as slow, then take the first 10.

**Slow files.** Keep, for the episode, how often each test file ended as `timeout` in a check, on the patch or on the original code, and whether any of those runs had the full `related_file_seconds` limit. A file is left out once it timed out at the full limit, or twice. The details:

- The script already prints each run's limit in milliseconds. A limit is full when it equals `related_file_seconds` times 1000, rounded.
- A timeout on the original code counts the same as one on the patch, when that run ended `completed` with a matching fingerprint. Such a file could not have produced a new failure anyway.
- Counts are added once, when the check ends as `completed`. A check that ends in `error` adds nothing, and neither do reproduction runs.
- A patch clone that hits its hard stop still ends the check in `error`, as built. `timeout -k` already ends a hanging test file well before that, so the hard stop means the clone itself was slow, and trying again later is right.
- `matched_count` counts files before any are left out. `only_slow_tests` means files matched and none remain after leaving out the slow ones.

A timeout caused by the patch itself, such as an endless loop, also leaves the file out later. That is accepted, because a timeout is never evidence either way.

### Running the files

| Runner | Command for one file |
| --- | --- |
| Django | `python tests/runtests.py --parallel 1 <dotted label>`, with the label relative to `tests/` |
| sympy | `python bin/test -C --seed 0 <file>` |
| pytest | `python -m pytest -q -rfE --tb=short -p no:cacheprovider <file>` |

- Files run one at a time, in order, in a single clone, through the existing `run_isolated` with purpose `related_tests` or `related_baseline`. The clone's startup files already put the repo's Python on the path (spec 0005). The agent's `setup_command` is not used, so both sides run the same way.
- Set `PYTHONHASHSEED=0` for both sides. sympy otherwise picks a random seed on every run.
- A script written by the host wraps each file in `timeout -k 1`. It prints a line with a random token before and after each file, with the file's position, exit status, milliseconds, and whether output was cut. It measures time itself with `date +%s%3N` and uses whole milliseconds. It keeps the last 64 KB of each file's output and notes when it cut any. Paths are shell quoted.
- **One 30 second clock.** Let `left` be 30 minus the seconds used, minus the seconds spent on files that have failed so far (held back for the original code run). A file's limit is the smaller of 10 seconds and half of `left`. Below 1 second, the remaining files are `not_run`. Half is used because a failing file has to run twice. The one second that `timeout` allows before a forced stop counts on the clock, so a check can pass 30 seconds by at most that one second.
- The script on the patch side prints the milliseconds left. The original code run starts from that number and gives each failing file the smaller of 10 seconds and the time remaining. A file that times out there produces no new failures.
- Clone preparation is outside the 30 seconds and is recorded separately. Each clone has a hard stop at the startup limit plus its share of the clock, within the check's own deadline.
- Files in one clone can affect each other through leftover files. The patch side runs more files than the original side, so a leftover could look like a new failure. Reproduction guards against this: it runs only the files that failed on the patch, in the same order the original side used, in a fresh clone.

**Original code.** Use a clone of the image the episode's container was started from (`Image` in `docker inspect` of the candidate, which is there for both capture methods). Build a `Snapshot` with method `transplant`, that image, the candidate's environment and user, and no archive. `_run_in_clone` must skip the prune and archive copy when there is no archive. Read the clone's workspace after the run, and accept the results only if its repair fingerprint equals the initial one; otherwise record `baseline_mismatch`. If the run doesn't end as `completed`, its results are not used either. Keep recognized results per file for the rest of the episode, since the original code never changes. Changes the agent made outside the repo, such as installed packages, are missing from this clone. That is an accepted limit, because scoring also starts from a fresh environment. It is the same for both capture methods, since both carry those changes into the patch clone.

### File results and new failures

Each file gets one result on each side: `passed`, `failed`, `import_failed`, `timeout`, `not_run`, or `unknown`. Check for an import failure first, then use the adapter. These formats were confirmed on real output from the conan, Django 17087, and sympy 24213 images:

| Runner | Adapter | Import failure | Test ID |
| --- | --- | --- | --- |
| pytest | `classify_pytest` | `ERROR collecting` in the output | `path::Class::test`, up to the first space |
| Django | `classify_unittest` | A case whose location contains `unittest.loader` or `_FailedTest` | `module.Class.test`; subtests share one ID |
| sympy | new, `classify_sympy` | A `___ <path> ___` header with no test name | `path:test`, from the `___ <path>:<test> ___` header |

sympy ends with `tests finished: N passed, M failed, K exceptions, in …` and exits with 1 on failure. Its adapter needs both. It is internal, so `validate_patch` keeps its three kinds.

An `import_failed` file has one failing test ID, `<file>::import`. A failed file with no readable test IDs is `unknown`. So is a file where every test was skipped. IDs are stored without the `FAILED` or `ERROR` category.

A failing test ID on the patch is a **new failure** when all of these hold:

1. The original code's result for the file is `passed` or `failed`, and its output was not cut.
2. The ID is not among the original code's failing IDs.
3. If the agent changed the test file, the original file already has a `def` with the test's name and, when the ID has a class, a `class` with that name. The test name is the last part of the ID without any `[...]` parameters. A test the agent added is not an existing test. This rule does not apply to `<file>::import`.

The agent's edited version of a test file is the one that runs on the patch. Updating an outdated test therefore clears its failure in the next check, which runs once the source changes again.

### Starting a round

Rounds read a small `RoundTrigger` record instead of reading the validation directly:

| Field | From a failed validation | From the related check |
| --- | --- | --- |
| `source` | `validation` | `related_tests` |
| `kind` | The validation's kind | `pytest`, `django`, or `sympy` |
| `command`, `setup_command` | The validation's own | Commands for the files with new failures, one per line, and an empty setup |
| `output`, `exit_status` | The validation's own | Kept output of those files, and the first one's exit status |
| `classification` | The validation's own | `failed`, with the count of new failures as the reason and their IDs as the signature |
| `failing_ids` | IDs from the signature without categories; empty for `reproduction` | All new failures |

- **Deciding.** `RoundAllowance.decide` takes the event and the trigger. It keeps its rules and order, but reads the failed or passed status from the trigger. The event still supplies the operation status, the stability flags, and the fingerprint. For `related_tests` it adds one last rule before reserving: if an earlier round exists and every new failure is in some earlier round's `failing_ids`, decline with `no_new_failing_test`. The message still shows the failures.
- **Recording.** When the check finds new failures, its decision replaces `ev.trigger`. Otherwise `ev.trigger` stays as it is today.
- **When IDs are stored.** `failing_ids` is saved when the round opens, before reproduction, in every arm. A flaky test dropped by reproduction therefore can't open a second round, and all arms follow the same rule.
- **Context.** `_diagnostic_context` fills its facts from the trigger. For the related check the section is labelled `<failed_related_tests>` in place of `<failed_validation>`, and ends with the outdated test note.
- **Reproduction.** A failed validation is reproduced as it is today, with the same signature required. For the related check, run the files that failed on the patch once more through the same script, in a fresh clone of the same snapshot, within the existing 60 second limit. Don't call `classify`, which rejects other kinds. Keep the new failures that fail again and record them as `reproduced_ids`. If none do, decline with the existing `nonreproducible` reason.
- **Probes.** They take their setup command from the trigger.

### What the agent sees

Append this after the output and before any evidence card, as a frozen template. Its digest goes in `instruction_digests` in `falcon.json` under `related_tests_message`:

```
related_tests: <n> existing test(s) fail with your change but did not fail on the original code.
<up to 10 test names, then "and <k> more">
command: <command for the first failing file>
<excerpt>
These tests may describe old behavior that your change is meant to replace. Decide whether the change or the test is wrong. You can still submit.
```

When the check is skipped as `already_checked` and the matched check had new failures, append this line in the same place instead. Otherwise a cleanup followed by a validation would look as if the failures were gone. The line only says what happened, because the agent may have edited the test since, and a test edit does not rerun the check. The count is the matched check's `new_failures` in every arm, before any reproduction, so all arms see the same line. The digest of the template, with its placeholders unfilled, goes in `instruction_digests` under `related_tests_reminder`:

```
related_tests: <matched validation id> reported <n> new failure(s) for this same source. The check was not run again.
```

The section lists the new failures before reproduction, so every arm sees the same text.

The excerpt is the failure block of the first listed test, cut to its last 800 bytes. A block runs from the test's header line to the next header or the summary. pytest headers show the ID's class and test name joined by a dot, Django uses `FAIL:` or `ERROR:` lines, and sympy uses the `___` headers. For an import failure, use that file's import error block. If no block is found, use the last 800 bytes of the file's output. If the section would pass 2 KB, shorten the excerpt first, then the names. The same last paragraph goes into the diagnostic context beside the failure. The frozen validation instructions do not change.

### Records

Add `related_check` to the validation event:

- `status` (`completed`, `skipped`, `error`), `skip_reason`, `error`, `matched_validation_id`
- `check_fingerprint`, set on every record whose validation read a workspace, whatever the skip reason
- `runner`, `changed_files`, `matched_count`
- `matched_files`: every matched file as path and rank, in rank order, before slow files are left out and before the cap (AC-55); empty when selection did not run, absent in schema 7 records
- `ignored_files`: new `.py` files that don't count and aren't test files
- `slow_files`: every matched file left out as slow, in rank order
- `files`: path, rank, patch result, patch seconds, patch limit, original result, original seconds, original limit, whether the original result was reused, and new failures
- `new_failures`, `select_seconds`, `test_seconds`, `clone_prepare_seconds`, `total_seconds`, and the operation IDs of its clones
- `output`: the stored streams of both runs

`total_seconds` is the wall time of the whole check, including clone preparation and removal. Add `trigger_source`, `failing_ids`, and `reproduced_ids` to the round. Add episode totals to `coverage`: checks completed, skipped by reason, errors, checks with new failures, total check seconds, and rounds by trigger source. Set `SCHEMA_VERSION` to 7; older records are not converted. Adding `matched_files` (AC-55) sets it to 8. The calibration report accepts schema 7 and later, so the two smoke episodes at schema 6 are left out of it. A schema 7 record has no `matched_files`, so the report places its misses as `matched unknown` instead of `not matched`.

### Configuration

New `FalconLimits` fields, set through the existing `falcon_limits` overrides: `related_check_seconds` 30, `related_file_seconds` 10, `related_max_files` 10, `related_message_bytes` 2048. They are frozen with the other limits before the scored tasks.

### Value sourcing

| Value | Source |
| --- | --- |
| Changed files | Initial workspace compared with the validation's captured workspace |
| Files that count | Paths in the initial workspace, the source classifier, and the two rules in *Which files count* |
| Slow files | Results and limits of this episode's earlier completed checks |
| Failure count in the reminder line | `new_failures` of the matched check's record |
| Matched files and ranks | `select_files` on the captured workspace, before slow files and the cap |
| Related files and ranks | Text of test files in the captured workspace |
| Runner | File paths in the initial workspace |
| Seconds per file and time left | The host's script, measured inside the clone |
| Base image for the original code | `docker inspect` of the candidate container |
| Patch results | Clone of the validation's own snapshot |
| Original results | Clone of the candidate's base image, or this episode's kept results |
| New failures | The three rules above |
| Earlier rounds' failing tests | `failing_ids` on this episode's rounds |
| Error excerpt | Stored output of the first file with new failures |
| Episode score, for the report only | Benchmark evaluation, read after the episode ends |
| Labels `real`, `outdated`, `unscored`, for the report only | `eval_metadata.tests_status` of the scored episode, matched per runner as in *Calibration report* |
| Real failures missed, for the report only | `PASS_TO_PASS` failures in `tests_status`, placed against `files` and `matched_files` of the episode's completed checks |
| Idle power, for the report only | The 121 W already measured on the idle serving GPU |

### Calibration report

A script reads finished `falcon.json` files and evaluation results. It runs after scoring, and nothing it reads goes back to an agent. For each FALCON arm it reports:

- **Coverage**: episodes with at least one completed check, out of all episodes, with skip reasons. This shows episodes where the agent never validated.
- **Trigger rate**: episodes with at least one new failure, out of episodes with at least one completed check.
- **Wrong patches caught**: unresolved episodes where any completed check found a `real` new failure, out of all unresolved episodes. Beside it, show unresolved episodes whose checks found only `outdated` failures, and those that found only `unscored` ones, so an alarm from an outdated test is never counted as a catch.
- **False alarms**: resolved episodes whose last completed check still showed new failures, out of all resolved episodes. List the test names with their labels so each can be read by hand.
- **Real failures missed by selection**: for unresolved episodes, each test that scoring lists as a `PASS_TO_PASS` failure, placed by its file, in this order: `changed by benchmark tests` (the file holds any `FAIL_TO_PASS` test, so the benchmark's own test changes may be what fails, and no check on the old file could find it), `chosen, not caught` (a completed check ran the file), `matched, not chosen` (in some check's `matched_files` but never run), `matched unknown` (no `matched_files` on a schema 7 record and not chosen), `not matched`, or `file unknown`. This shows whether a larger file limit or another ranking rule would have helped, before the limits are frozen.
- **Caught, then fixed**: resolved episodes where an earlier check found new failures and the last one found none. This suggests the check helped but doesn't prove it.
- **Cost**: median and maximum `total_seconds`, estimated idle energy (`total_seconds` times 121 W), and measured GPU energy for the whole episode.

Show counts beside every rate, since 10 tasks is a small sample.

**Episodes and checks.** An episode is unresolved when its result's top level `passed` is false, resolved when it is true, and not scored when it is null, as the report does today. Labels, catches, and the placement of misses pool every completed check of the episode: a test or file counts as found, chosen, or matched if any completed check found, chose, or matched it. The last completed check, for false alarms, is the last in record order.

**Labels.** Read `eval_metadata.tests_status` from the episode result, a dict of `FAIL_TO_PASS` and `PASS_TO_PASS`, each with `success` and `failure` lists. A new failure is `real` when its test is in `PASS_TO_PASS` (success or failure list), because scoring expects it to keep passing; `outdated` when it is in `FAIL_TO_PASS`, because the reference fix changes it; and `unscored` otherwise. An `import` failure is labelled `real` when any test of its file is in `PASS_TO_PASS`, else `unscored`. An episode with no `tests_status` is listed as unlabelled and left out of the caught and missed counts. Test IDs are matched per runner:

| Runner | Check ID | Scoring ID | Match on | File of a scoring ID |
| --- | --- | --- | --- | --- |
| pytest | `path::Class::test[params]` | the same | the whole ID after `_stable_id` on both sides; if none matches, the ID without its `[...]` part | the part before the first `::` |
| Django | `module.Class.test` | first line only: `test (module.Class)` or `test (module.Class.test)` | `module.Class.test`: the part in parentheses, with `.test` added unless it already ends that way | the file whose label is the longest prefix of `module.Class`, where a file `tests/foo/bar.py` has label `foo.bar`, as in the runner command; else unknown |
| sympy | `path:test` | `test` | the test name, within the file found for it | the one file under a `tests` folder of `initial_workspace.tar` with a `def <test>` line, reading the tar named by `falcon.initial.artifact` in the `falcon` folder beside the result file; `file unknown` when there are none, several, or no tar |

These labels use scoring data, so they exist only in the report, never in the agent's view or the round. A `real` label means scoring expects the test to keep passing, not that it is a correct failure: a flaky test also comes out `real`, so read each catch by hand, as for false alarms.

### Security model

No change in access. Checks run in the same disposable clones as validations, with no network and no added privileges. They use only files the agent can already see.

### Critical test scenarios

- A pytest repo where the agent's narrow check passes and a related test newly fails opens a round and shows the section. Verifies **AC-38**, **AC-42**, **AC-43**, **AC-45**
- A test failing on both sides, a timeout, cut original output, and a mismatched original clone give no new failures. Verifies **AC-41**, **AC-42**
- A failing test the agent added to an existing file is ignored, while an existing test in that file counts. Verifies **AC-42**
- The same fingerprint validated twice runs one check; an errored check is tried again. Verifies **AC-38**, **AC-47**
- The same failing test after a second source change opens no second round; a different one does. Verifies **AC-43**
- After a check, each of these alone gives `already_checked`: a new script at the repo root, a `.bak` copy in a package, and deleting either. Each of these gives a new check: an edit to an existing source file, a deleted one, a new module in an existing package, and one in a new folder under that package. Verifies **AC-38**, **AC-51**
- An episode that only added a reproduction script at the root gives `unchanged_source`. Verifies **AC-51**
- A scratch file present or absent gives the same chosen files in the same order. Verifies **AC-39**, **AC-51**
- A file that timed out at 10 seconds is left out next time and the 11th file runs; one that timed out at 3 seconds runs once more, then is left out. Verifies **AC-52**
- A cleanup after a check with new failures shows the reminder line and opens no round; after a clean check the result is unchanged. Verifies **AC-45**, **AC-53**
- A related test that passes in reproduction declines the round, and doesn't open another one later. Verifies **AC-43**, **AC-44**
- A commit fallback snapshot still gets an original code run. Verifies **AC-42**
- A rejected, a blocked, and a timed out validation each record a skip reason. Verifies **AC-38**
- Real pass, fail, and import failure output from Django, sympy, and pytest is recognized. Verifies **AC-40**
- Slow files use the clock without passing 30 seconds across both sides. Verifies **AC-41**
- With the limit at 0, or with no new failures, the tool result matches today's byte for byte. Verifies **AC-45**, **AC-47**
- In the report, an unresolved episode whose only new failure is in `FAIL_TO_PASS` is not a catch and shows under outdated only; one with a `PASS_TO_PASS` new failure is a catch; a `PASS_TO_PASS` failure in a file ranked 11th shows as `matched, not chosen`; pytest, Django, and sympy IDs each match their scoring form. Verifies **AC-50**, **AC-55**

## Build plan

Skateboard: first the smallest whole check that can start a real diagnosis on a pytest repo, then the other runners, then proof and measurement.

1. [x] Selection, the pytest command, the two clone runs on one clock, and the new failure rules, with the limits and off switch. Satisfies **AC-38**, **AC-39**, **AC-41**, **AC-42**, **AC-47**
2. [x] `RoundTrigger`, the extra round rule, reproduction and context on the related command, the message section, and schema 6 records. The check now works end to end on pytest repos. Satisfies **AC-43**, **AC-44**, **AC-45**, **AC-46**
3. [x] Django and sympy detection, commands, and the sympy adapter, tested on output captured from real images. Satisfies **AC-40**
4. [x] Save the three recorded patches and the list of known real failures as test fixtures and replay them in real containers. Satisfies **AC-48**
5. [x] Run one live conan and one live sympy episode on `falcon_graph` (run by the researcher). Satisfies **AC-49**
6. [ ] Write the report script and run it on the 10 calibration tasks, once spec 0004 freezes the task list. Satisfies **AC-50**. The script exists; step 8 extends it before the run.

7. [x] Files that count and the check fingerprint, slow files, the reminder line, and schema 7, with the replay of the sympy states. Build this before running step 6, so the calibration tasks use it. Satisfies **AC-38**, **AC-39**, **AC-46**, **AC-51**, **AC-52**, **AC-53**, **AC-54**

8. [x] Record `matched_files` at schema 8, then teach the report the labels, the new caught counts, and the misses by selection, tested on the two schema 7 episodes in `logs/falcon_0008_v7_conan` and `logs/falcon_0008_v7_sympy` (conan's one new failure must come out `outdated`, and its five `FAIL_TO_PASS` failures must not appear as misses). Build this before running step 6. Satisfies **AC-50**, **AC-55**

## Migration plan

**Strategy**: no migration needed. The check is added to the existing FALCON arms and can be turned off by one limit.

**Rollback**: set `related_check_seconds` to 0, or revert the commit. No stored data needs converting.

**Risks**: false alarms could spend a round on an outdated test, and slow suites may finish few files. On sympy `test_waves.py` and scikit-learn `test_common.py` and `test_glm.py` the prototype hit the file limit. Step 6 measures both.

## Consequences

**Positive**:
- Diagnosis can start on wrong patches the agent believes are right.
- `falcon_validation` shows what extra tests alone are worth.

**Negative / tradeoffs**:
- Each new source version that passes costs up to 30 seconds of tests plus clone preparation.
- Validations in the last 6 minutes of an episode get no check.
- A later edit to a new file at the repo root, in a new top level folder, or of another type than `.py` does not rerun the check on its own. Existing tests reach such a file only through code that already changed, so the gap is small, but a late fix there goes unchecked.
- A file left out as slow stays out even if a later edit would make it fast.
- An edit to a test, a `conftest.py`, or a helper in a test folder does not rerun the check, because the source classifier leaves those out. A break caused only by such an edit goes unseen until a counted file changes.
- The message can name a flaky test, because it is written from one run on each side.
- A correct patch can trigger an unneeded diagnosis and use one of the two rounds.
- The check misses anything outside the chosen 10 files. On the latest conan patch, scoring found a broken test in `cpp_std_flags_test.py`, which ranked 15th of 54. The report now measures such misses; the file limit stays at 10 until the calibration report shows whether a larger one would help.
- The check can't see failures that only the benchmark's changed tests reveal, as in the second live conan episode. No selection rule fixes that; the report shows them as `changed by benchmark tests`.
- `real` comes from list membership in scoring, so a flaky test there counts as a real catch. Each catch is read by hand.

**Neutral**:
- FALCON still does nothing for an agent that never calls `validate_patch`.

## Follow-up

- [ ] Resolve relative imports if the calibration report shows missed files in repos that use them.
- [ ] Revisit the file count and time limits after the calibration report, before they are frozen. Read the `matched, not chosen` misses first: if they would have been caught within the 30 second clock by a limit of 20, raise it; if they cluster in rank 3, weigh ranking a test that imports a name the changed module defines ahead of the rest of rank 3.
- [ ] Both Gemma episodes ended without calling `validate_patch` (tracked in spec 0007). This check can't help until that is understood.
