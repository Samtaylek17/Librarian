# 0001. Episode progress score

**Date**: 2026-11-26
**Status**: Accepted

## Summary

A wake needs a number for how close the episode is to a solved patch, before the benchmark score exists. This spec adds a pure function that turns a few bits already in the run into a regime and a score from 0 to 1. The same bits always give the same answer. This feature does not add an agent. The next feature is what calls it.

## Requirements

**User stories**:
- As a later wake, I want a regime and a score from the episode so far, so I can see how close a patch is without a second model.
- As a reviewer, I want the bits that produced the score, so a replay gives the same answer.

**Acceptance criteria**:
- **AC-1**: The same signal bits always return the same regime and the same score.
- **AC-2**: If the stuck cap was hit, or the test command cannot run, the regime is broken and the base score is 0, even when a test also passed.
- **AC-3**: If no file has been edited and the wake is not broken, the regime is recoverable and the base score is 0.25. A first wake with no signals is this case.
- **AC-4**: If a file was edited, no test has passed since that edit, and the wake is not broken, the regime is partial and the base score is 0.6. An edit after a passing test makes the next reading partial.
- **AC-5**: If a test command exited 0 after the last edit, and the wake is not broken, the regime is done and the score is 1.
- **AC-6**: Each new librarian span adds 0.02, capped at 0.1. The result stays below the next regime base. A repeated span adds nothing. Done stays 1.
- **AC-7**: An editor tool call that returns without an error, or a non empty git diff, counts as an edit. Prose does not. A bash command whose text contains a token from the fixed test list counts as a test. Only the latest such command after the last edit can set a pass, and only when it exited 0. A command that did not start is "tests cannot run". Any other non zero exit is a failed test, not "cannot run".
- **AC-8**: This feature adds no registry key. The 11 published method names still build the same agents.

## Decision

**Chosen option**: Option 1: Pure function, bits on the reading

`score_progress` maps bits to a regime and a score from 0 to 1. `collect_signals` is the only reader of turns, tool results, `view_commands`, and the work tree diff. This feature does not register an agent.

**Test command tokens** (decided here so the build does not invent the list): `pytest`, `py.test`, `tox`, `unittest`, `nose`, `nox`. A command counts as a test when its text contains one of these tokens. Runner up was "any command under a tests directory", which misses a pytest call from the repo root.

**Stuck bit** (decided here): `collect_signals` sets stuck cap hit when any role's current consecutive stuck count is at least `EVAL_STUCK_BUDGET` (default 3, already in `src/eval_pipeline/agents/mas/_delegation.py`). A clean return resets that role's count, so a later wake can leave broken once every role is under the budget. The scorer does not latch the bit itself.

**Constants** (decided here): the bases 0, 0.25, 0.6, and 1, and the bump 0.02 capped at 0.1, live in the function. They are not environment variables. Runner up was reading them from the environment, which would let two replays of the same bits disagree.

## Feature design

**Data model sketch**:

One episode has many wakes. One wake has one reading. This feature does not write the reading onto a turn. It returns it. The next feature copies it.

`ProgressSignals` (all required):

| Field | Type | Meaning |
|---|---|---|
| stuck_cap_hit | bool | Any role's consecutive stuck count is at the budget |
| tests_blocked | bool | The latest test command did not start |
| has_edit | bool | An editor call returned without an error, or the git diff is non empty |
| test_passed_after_edit | bool | The latest test command after the last edit exited 0 |
| new_span_count | int, 0 or more | New `(path, start, end)` triples |

`ProgressReading` (all required):

| Field | Type | Meaning |
|---|---|---|
| regime | broken, recoverable, partial, or done | Coarse state |
| score | number from 0 to 1 | Base plus bump |
| signals | the same five bits | What produced the score |

No database. No uniqueness constraint beyond one reading per call.

**State transitions**:

The scorer does not store a prior regime. Each call is from the bits alone.

- No edit, not broken: recoverable.
- Edit, no later pass, not broken: partial.
- Pass after the last edit, not broken: done.
- Edit after a pass: partial (the pass bit is false).
- Stuck cap or tests cannot run: broken, from any other shape.

**API surface**:

| Function | Inputs | Outputs | Auth | Errors |
|---|---|---|---|---|
| `score_progress(signals)` | the five bits, all required | regime, score, and the same bits | none, in process | `ValueError` if `new_span_count` is negative |
| `collect_signals(turns, diff_text, stuck_counts)` | logged turns, the current git diff text, the current stuck count per role | the five bits | none, in process | missing `view_commands` yields a span count of 0, not an error |

**Value sourcing**:

| Action | Value | Source |
|---|---|---|
| `score_progress` | regime | The rules in AC-2 through AC-5, applied to the five input bits |
| `score_progress` | score | Regime base (0, 0.25, 0.6, or 1) plus the AC-6 bump |
| `score_progress` | bump | `min(0.1, 0.02 * new_span_count)`, then clamped so a non done score stays below the next base (0.25, 0.6, or 1) |
| `collect_signals` | stuck_cap_hit | Any role in `stuck_counts` whose count is at least `EVAL_STUCK_BUDGET` in `src/eval_pipeline/agents/mas/_delegation.py` |
| `collect_signals` | has_edit | An editor tool call on a logged turn whose result is not an error, or a non empty `diff_text` |
| `collect_signals` | test_passed_after_edit | The latest logged bash command after the last edit whose text contains a token from the fixed list, and whose exit code is 0 |
| `collect_signals` | tests_blocked | That same latest command failed to start: exit 127, or an error observation whose text says the program is missing, the file is missing, or permission was denied. Any other non zero exit is a failed test, not this bit |
| `collect_signals` | new_span_count | `(path, start, end)` triples parsed from `view_commands` on librarian `submit_result` calls (`src/eval_pipeline/agents/mas/_librarian_role.py`). A triple already seen in earlier turns is not new. Unparseable or absent `view_commands` adds 0 |

**Key invariants**:

- The same `ProgressSignals` always yield the same `ProgressReading`.
- Broken outranks done, partial, and recoverable.
- Score is in the closed range from 0 to 1.
- A non done score is strictly below the next regime base.
- Done is exactly 1.
- `new_span_count` is never negative.
- This module does not add a key to `AGENT_REGISTRY`.

**Security model**:

The functions run inside the eval process. There is no login, no tenant, and no network call. They read turns the runner already holds. They do not change the 11 published agents. No regulated data is added.

**Critical test scenarios**:
- Happy path: no signals, then an edit, then a passing pytest after that edit, verifies **AC-3**, **AC-4**, **AC-5**
- Failure case: stuck cap hit while a test also passed, verifies **AC-2**
- Failure case: a pass, then a later edit, verifies **AC-4**
- Failure case: the same `(path, start, end)` twice, and a negative span count, verifies **AC-6** and the `ValueError`
- Replay: the same bits twice, verifies **AC-1**
- Boundary: the 11 registry names still build, and no new name appears, verifies **AC-8**
- Auth/permission: not applicable. There is no caller outside the process. The boundary check is **AC-8**

## Build plan

Skateboard: the thinnest usable whole is the function, the collector, and tests. No agent, no matrix, no new store.

1. [x] Add `ProgressSignals`, `ProgressReading`, and `score_progress`, including the regime rules, the bases, the bump, and the negative count error, satisfies **AC-1**, **AC-2**, **AC-3**, **AC-4**, **AC-5**, **AC-6**
2. [x] Add `collect_signals` for edits, the test token list, start failures versus failed tests, and `view_commands` triples, satisfies **AC-7**
3. [x] Add tests for the scenarios above, and a check that `AGENT_REGISTRY` still has the 11 published names and no new key, satisfies **AC-1**, **AC-2**, **AC-3**, **AC-4**, **AC-5**, **AC-6**, **AC-7**, **AC-8**

## Consequences

**Positive**:
- The next feature can read a gap without inventing progress, and without a second model.
- A logged copy of the bits replays to the same score.

**Negative / tradeoffs**:
- Done is an in run test pass, not the benchmark result. Some episodes will look finished and still fail the hidden tests.
- Commands that do not use the six tokens are not tests. A custom script will not move the score until the list changes in a later spec.
- A git diff that the agent did not intend still counts as an edit.

**Neutral**:
- The bases and the bump are code constants. Changing them is a spec change, not an environment change.
- The next feature owns the moment the reading is copied onto a turn.

## Follow-up

- [ ] The standalone call, skip, or shorten spec should call `collect_signals` at the start of each wake and copy the reading onto that turn. This spec does not do that call.
