# Review, experiment-rerun, 2026-11-26

**Reviewed by**: composer (author on grok)
**Scope**: 2 files, feature slice vs main (merge base 3997f72d)
**Verdict**: Approve with nits

## Summary

This slice adds a pure progress scorer and signal collector for wake level regime and score. The logic matches spec 0001 on regime ordering, bases, span bumps, test tokens, diff only edits, and stuck budget wiring. Tests are broad and trace acceptance criteria closely. I did not run pytest here because the sandbox has no pytest module. Remaining notes are small API and maintenance items, not contract breaks.

## Minor

### 🟡 Inconsistent signal bits can yield done without an edit, `src/eval_pipeline/agents/runtime/progress_score.py:85`
**Problem**: `score_progress` sets regime to done when `test_passed_after_edit` is true, even if `has_edit` is false. A hand built `ProgressSignals` can get score 1.0 with no edit bit.
**Why it matters**: The next feature might log readings built outside `collect_signals`. A bad merge of bits would look fully solved.
**Suggested fix**: Either document that the five bits must come from `collect_signals`, or add a guard that done requires `has_edit` or aligns with your invariants.

### 🟡 Span validation is stricter than the spec table, `src/eval_pipeline/agents/runtime/progress_score.py:80`
**Problem**: `score_progress` raises `ValueError` when `new_span_count` is not a plain `int`, including bool and float. The spec API table only lists negative counts.
**Why it matters**: Callers reading only the spec might pass a float count and get a different error shape than documented.
**Suggested fix**: Align the spec sentence with the code, or narrow the check to negative values only if you want the table to be exact.

## Nits

- ⚪ `tests/test_progress_score.py:35`, The frozen `_REGISTRY_KEYS` set duplicates `AGENT_REGISTRY`. It will need a manual update whenever the registry changes, even if this feature still adds no key.

- ⚪ `src/eval_pipeline/agents/runtime/progress_score.py:307`, Test detection uses substring match on the whole command string. That matches the spec but can misfire on unusual shell text (for example a path or word that contains `nox` or `nose`).

## Strengths

- Tests cover acceptance criteria end to end, including diff only edits, blocked versus failed tests, span dedup, dict shaped turns, and registry smoke checks for the eleven published names.

- Regime priority and `math.nextafter` clamping make the score math deterministic and keep non done scores below the next base.

## Test coverage

`tests/test_progress_score.py` exercises `score_progress`, `collect_signals`, edge phrases for cannot start, editor error shapes, stuck cap against `_CONSECUTIVE_STUCK_BUDGET`, and AC-8 registry checks. Gaps are small: inconsistent hand built signals, and odd turn shapes with invalid observation types (TypeError only on invalid turn type today). I could not execute the file in this environment.