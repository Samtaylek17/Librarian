# 0002. Standalone call, skip, or shorten

The follow up energy experiment is [Reprise](../0003-reprise.md). The historical Thrift result and raw archive provenance are in the [research record](../../research/thrift-500.md).

**Date**: 2026-11-26
**Status**: Superseded by [0003](../0003-reprise.md) for future energy experiments

**Revision 2026-11-27**: A skip needs no successful `submit`. `submit` ends the episode, so no wake ever followed it and `done_skip` could never fire. A `done` regime now skips while the skip count is under 2. The `patch_submitted` flag and the `done_before_submit` rule are removed.

**Revision 2026-11-27, shorten cap**: `logs/thrift_100_v2` shortened 3,776 calls, and 1,109 of them stopped at 256 tokens. The cap and the note are now 512. A shortened call counts as truncated when `output_tokens` is at least 512. The rule order and the skip cap of 2 stay the same. Of the uncapped calls on that run, 88 percent finished under 512 tokens.

**Revision 2026-11-29, 500 tasks**: `logs/thrift_500` finished on the 500 ids paired with published `boad_librarian`. Thrift resolved 318 and the published run resolved 345 (63.6% against 69.0%). Exact McNemar two-sided p = 0.004, from 27 thrift-only fixes and 54 baseline-only fixes. Mean episode energy fell from 18.6 kJ to 15.1 kJ. The resolve-rate bar was missed. The rule order, the skip cap, and the 512 token cap stay as they are. The per-call energy cap and the combination keys stay unstarted.

## Summary

`thrift` is the new method. Before each wake it chooses a full model call, a skip, or a shorter decode. It follows the BOAD Librarian loop and leaves the 11 published agents alone. The aim is fewer GPU joules on the same 100 tasks, while the resolve rate holds. The choice is a pure function, so the same inputs always return the same action.

## Requirements

**User stories**:
- As a reviewer, I want one new agent I can compare with published BOAD Librarian runs, so the 11 published names still mean what they mean today.
- As a later reader of a log, I want the regime, the score, and the rule on every wake, so a replay explains a skip or a shorter call.

**Acceptance criteria**:
- **AC-1**: `choose_wake` is pure. The same inputs always return the same action, rule, token cap, and note. The first matching rule in the order under Feature design wins. The token cap is 512 and the note is the fixed line only when the action is `shorten`. Otherwise both are empty (`None`).
- **AC-2**: If the progress reading is missing, or `collect_signals` or `score_progress` raises, the action is `full`, the rule is `score_unavailable`, and the skip count does not change.
- **AC-3**: When no earlier rule has fired, and no bash command whose text contains a test token from spec 0001 has been observed, the action is `full` and the rule is `first_test_unseen`.
- **AC-4**: If the previous wake's action was `skip`, the action is `full` and the rule is `retry_after_skip`. If the previous wake's action was `shorten` and that call's `output_tokens` is at least 512, the action is `full` and the rule is `truncated_shorten`.
- **AC-5**: When no earlier rule has fired, and a non zero exit or an error observation happened since the last `full` action, the action is `full` and the rule is `new_failure`. An error observation is whatever `collect_signals` in spec 0001 already treats as an error.
- **AC-6**: With no earlier rule firing, regime `broken` or `recoverable` is action `full` and rule `regime_full`.
- **AC-7**: With no earlier rule firing, regime `partial` is action `shorten` and rule `partial_shorten`. It is never a skip. `max_tokens` is 512 and the note is the fixed line.
- **AC-8** (revised 2026-11-27): With no earlier rule firing, regime `done` and skip count 0 or 1 is action `skip`, rule `done_skip`. No submit is required. The `done_before_submit` rule is removed.
- **AC-9**: A skip increases the skip count by 1, and a skip does not call the model.
- **AC-10**: When the skip count is already 2 and a skip would otherwise be legal, the action is `shorten`, the rule is `skip_cap_spent`, and the count stays 2.
- **AC-11**: A shorter call uses the same tools, the same prompt body, and the same temperature as a full call. The note is appended at the end of the prompt. Only a shorter call sets `max_tokens` to 512. A full call does not append the note and does not set that cap.
- **AC-12**: Every wake of this agent writes `progress_choice` onto a `Turn` in the existing call log. The struct fields are `action`, `regime`, `score`, and `rule`. Empty regime, score, token cap, and note are `None`. A skip turn has no model request and no assistant text, and `llm_stats` is empty. The in memory skip count equals the number of logged choices whose action is `skip`.
- **AC-13**: The new registry key is `thrift`. The 11 published names still build the same agents. The switch is the kwarg `thrift`, default `False`. Only `_make_thrift` passes `True`. `boad_librarian` does not.
- **AC-14**: The matrix file is `configs/experiments/thrift_100.yaml`. It copies the `base` block from `configs/experiments/librarian_ablation_100.yaml`, reuses that file's `task_id` list, and sets `matrix.agent` to only `thrift`. Its description names published `boad_librarian` on those ids as the paired baseline and does not re run that agent. It does not add a 500 task file.

## Decision

**Chosen option**: Option 1: A new key and a switch that defaults to off

`thrift` runs the BOAD Librarian loop with the switch on. The switch defaults to off, so the 11 published keys, including `boad_librarian`, keep today's behavior. `choose_wake` picks `full`, `skip`, or `shorten` before the model call.

## Rationale

Reasoning and options: see [rationale.md](rationale.md).

## Feature design

**Data model sketch**:

No new database. One task (the episode) has one in memory skip count and many wake choices. One wake has one choice. Old turns leave the choice empty.

`WakeChoice` (all required on this agent's turns):

| Field | Type | Meaning |
|---|---|---|
| action | `full`, `skip`, or `shorten` | What this wake does |
| regime | `broken`, `recoverable`, `partial`, `done`, or empty when the score is missing | Copied from the progress reading |
| score | number from 0 to 1, or empty when the score is missing | Copied from the progress reading |
| rule | one of the rule names below | Which rule fired |

The five progress bits stay on the progress reading. They are not copied onto the choice.

Skip count: an integer on the task, in memory, starting at 0. It increases by 1 only when the action is `skip`. It never goes above 2. After a crash, rebuild it by counting logged `skip` actions.

`Turn.progress_choice`: the choice, or empty on turns this agent did not write. This is the only new field on the existing log.

**State transitions**:

`choose_wake` does not store a prior regime. Each call uses the inputs alone. First match wins:

1. Reading missing, or the score functions raise: `full`, `score_unavailable`. Skip count unchanged.
2. Previous action was `skip`: `full`, `retry_after_skip`.
3. Previous action was `shorten` and that turn's `output_tokens` is at least 512: `full`, `truncated_shorten`.
4. A non zero exit or an error observation since the last `full` action: `full`, `new_failure`.
5. No observed test token command yet: `full`, `first_test_unseen`.
6. Regime `broken` or `recoverable`: `full`, `regime_full`.
7. Regime `partial`: `shorten`, `partial_shorten`.
8. Regime `done` and skip count is already 2: `shorten`, `skip_cap_spent`.
9. Regime `done` (skip count is 0 or 1): `skip`, `done_skip`. Skip count increases by 1.

A negative skip count is a `ValueError`. A skip count above 2 is treated as 2.

There is no cap on shorter calls.

**API surface**:

| Function | Inputs | Outputs | Auth | Errors |
|---|---|---|---|---|
| `choose_wake(...)` in `src/eval_pipeline/agents/runtime/progress_wake.py` | `reading` (`ProgressReading` or `None`), `skip_count` (int, already clamped to 0 through 2), `first_test_seen` (bool), `new_failure` (bool), `previous_was_skip` (bool), `previous_shorten_truncated` (bool) | `WakeChoice`, plus `max_tokens` (`512` or `None`) and `note` (the fixed line or `None`) | none, in process | `ValueError` if `skip_count` is negative |
| Runner hook, immediately before the model call on the BOAD Librarian wake path | the flags below, the live skip count, and one progress reading. The hook runs only when `thrift` is true | obeys the choice: full call, skip, or shorter call | none, in process | score failure becomes `score_unavailable`, not a crash of the episode |
| `create_agent("thrift")` | the same kwargs as `boad_librarian`, plus `thrift=True` from `_make_thrift` only | a runner with the switch on | none, in process | unknown name still raises `ValueError` |

The runner computes the flags. `choose_wake` does not read turns.

| Flag | True when |
|---|---|
| `first_test_seen` | A bash command whose text contains `pytest`, `py.test`, `tox`, `unittest`, `nose`, or `nox` has an observation. Same list as spec 0001. |
| `new_failure` | Since the last `full` action: an `ExecStats.exit_code` other than 0, or an error observation. |
| `previous_was_skip` | The previous wake's `progress_choice.action` is `skip`. |
| `previous_shorten_truncated` | The previous wake's action is `shorten` and that turn's `llm_stats.output_tokens` is at least 512. |

On the first wake there is no previous turn. `previous_was_skip` and `previous_shorten_truncated` are false.

Compute the flags from logged turns first. Then call `collect_signals` and `score_progress`. If that raises, or the reading is missing, still call `choose_wake` with `reading=None`.

The runner clamps `skip_count` to 0 through 2 before the call, both after an increment and when rebuilding from the log. On attach, set the count to the number of logged `skip` actions. Increase it in memory only when this run logs a new skip.

A full call and a skip omit `max_tokens` on the model request, so the current default stays. A shorter call inherits tools, prompt body, and temperature from `boad_librarian`. It appends a newline and then the fixed note as the last bytes of the prompt.

Fixed note, same bytes on every shorter call: `This wake may use at most 512 output tokens. Take one next action.`

Constants live in code, not in environment variables: token cap `512`, skip cap `2`, the note, and the rule order. A replay of the same inputs must not depend on the machine's environment.

**Value sourcing**:

| Action | Value produced | Source |
|---|---|---|
| `choose_wake` | action and rule | The first matching rule above, applied to the inputs |
| `choose_wake` | regime and score on the choice | The `ProgressReading` from spec 0001. Empty when the reading is missing |
| `choose_wake` | `max_tokens` and `note` | `512` and the fixed note when the action is `shorten`. Empty otherwise. Both are code constants |
| Runner | `first_test_seen` | Bash text matched against the six tokens in spec 0001, plus an observation on that command |
| Runner | `new_failure` | `ExecStats.exit_code` other than 0, or an error observation, since the last logged `full` action |
| Runner | `previous_was_skip` | Previous turn's `progress_choice.action` |
| Runner | `previous_shorten_truncated` | Previous turn's action is `shorten` and `llm_stats.output_tokens` is at least 512 |
| Runner | progress reading | `collect_signals` then `score_progress` from spec 0001, once per wake, before the choice |
| Runner | skip count | In memory integer. Increases only on `skip`. Rebuild from logged `skip` actions if memory was lost |
| Registry | key `thrift` | This spec. The 11 names are the published set in the scope |
| Matrix file | path, `base`, and `task_id` | `configs/experiments/thrift_100.yaml`. Copy `base` from `configs/experiments/librarian_ablation_100.yaml`. Copy `matrix.task_id` from that same file |
| Matrix file | `matrix.agent` | Only `thrift` |
| Matrix file | paired baseline | The new file's `description` names published `boad_librarian` on those ids. This file does not re run that key |
| Tests | module under test | `tests/test_progress_wake.py` covers `src/eval_pipeline/agents/runtime/progress_wake.py` |

**Key invariants**:
- The same `choose_wake` inputs always yield the same choice.
- Skip count is an integer from 0 to 2.
- A `partial` regime never skips.
- A skip happens only in the `done` regime, and at most twice per episode.
- A skip never happens on two wakes in a row.
- A shorter call does not change the prompt prefix. The note is appended at the end.
- This agent adds one registry key. It does not change the 11 published builders.
- `progress_choice` on a logged turn is the choice that wake obeyed.
- Empty regime, score, token cap, and note are `None`, not a sentinel string.
- The runner never passes a skip count outside 0 through 2.

**Security model**:

The functions run inside the eval process. There is no login, no tenant, and no network call of their own. They read turns the runner already holds. They do not change the 11 published agents. No regulated data is added.

**Configuration required**:

None. The token cap, the skip cap, the note, and the rule order are code constants.

**Critical test scenarios**:
- Happy path: recoverable, then partial, then done (skip), then done again (skip), then done at the cap (shorten), verifies **AC-6**, **AC-7**, **AC-8**, **AC-9**, **AC-10**
- Failure case: missing reading, verifies **AC-2**
- Failure case: a new failure while the regime is still `done`, verifies **AC-5**
- Failure case: a shorter call with `output_tokens` of 512, then the next choice, verifies **AC-4**
- Failure case: skip count already 2 on a legal done skip, verifies **AC-10**
- Replay: the same inputs twice, verifies **AC-1**
- Boundary: a skip writes a turn and does not call the model, and the note sits at the end of a shorter prompt, verifies **AC-11**, **AC-12**
- Boundary: `thrift` builds, and the 11 published names still build with the switch off, verifies **AC-13**, **AC-14**
- Auth/permission: not applicable. The boundary check is **AC-13**

## Build plan

Skateboard: the thinnest usable whole is the pure choice, then the wake hook that obeys it, then the key and the 100 task file. No second model, no energy cap, no combination keys.

1. [x] Add `WakeChoice` and `choose_wake` in `src/eval_pipeline/agents/runtime/progress_wake.py`, including the rule order, the caps, the note, empty values as `None`, and the negative skip count error, satisfies **AC-1**, **AC-2**, **AC-3**, **AC-4**, **AC-5**, **AC-6**, **AC-7**, **AC-8**, **AC-9**, **AC-10**
2. [x] Add `tests/test_progress_wake.py` for those rules, including rule id `partial_shorten`, satisfies **AC-1**, **AC-2**, **AC-3**, **AC-4**, **AC-5**, **AC-6**, **AC-7**, **AC-8**, **AC-9**, **AC-10**
3. [x] Add `Turn.progress_choice`. On the BOAD Librarian wake path, immediately before the model call, and only when `thrift` is true: compute flags from the log, read the progress score, clamp the skip count, call `choose_wake`, and obey it. A skip logs a turn with empty `llm_stats` and does not call the model. A shorter call appends a newline plus the note and sets `max_tokens` to 512. A full call omits `max_tokens`, satisfies **AC-11**, **AC-12**
4. [x] Add registry key `thrift` via `_make_thrift`, which passes `thrift=True`. Leave the 11 published builders unchanged, satisfies **AC-13**
5. [x] Add `configs/experiments/thrift_100.yaml` as specified in **AC-14**, satisfies **AC-14**

## Consequences

**Positive**:
- You can run a paired comparison against published `boad_librarian` without changing those runs.
- A logged choice replays to the same action.
- The cached prompt prefix stays byte stable, because the note is appended and the prefix is not rewritten.

**Negative / tradeoffs**:
- A shorter call can cut a tool call off at 512 tokens. The next wake is then a full call, which can spend the joules the skip was meant to save.
- Done is an in run test pass, not the hidden benchmark score. A skip on a done reading can miss a later fix.
- The switch touches the shared wake path. A default of off is the whole protection for the 11. A mistake there changes published runs.
- The skip count in memory dies with the process. Recovery depends on the log.

**Neutral**:
- Spec 0001 already returns the reading. This spec is the first caller.
- The per call energy cap and the combination keys stay in later specs.
- Caps and the note are code constants. Changing them is a spec change.

## Follow-up

- [ ] Per call energy cap stays a separate spec. This arm does not refuse a call for lack of remaining joules.
- [ ] Combination keys stay a separate spec. No published key turns this switch on.
- [x] The 500 task run is recorded in `logs/thrift_500`. Resolve rate fell, 318 against 345, exact McNemar two-sided p = 0.004. Mean episode joules fell, 15.1 kJ against 18.6 kJ. That run missed the resolve-rate bar, so it is not a reason to start the energy cap or the combination keys.
- [x] The shorten cap was raised from 256 to 512 on 2026-11-27. In `logs/thrift_100_v2`, 1,109 of 3,776 shortened calls stopped at 256. The joules from that run are not the result for the 512 cap.
