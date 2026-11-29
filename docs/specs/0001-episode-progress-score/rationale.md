# 0001 · Episode progress score rationale

## Context

> ⚠️ Premise note: "Done" here is not a SWE-bench pass. Hidden tests are graded after the episode. Treating an in run test pass as done will sometimes mark a patch finished when the benchmark later fails it. That is the tradeoff of scoring from what the run can see. The benchmark score stays the number you publish.

The later energy controller has to choose a full call, a skip, or a shorter decode while the episode is still running. It needs a gap: how far the episode still is from a solved patch. The official score is not available yet. A second model is out. A freshness note (a warning that a file changed since it was shown) is not progress.

If this stays undecided, the next feature will invent its own notion of progress, and two wakes with the same history can disagree.

This is one decision: how a wake reads progress. Who calls it on a live agent is the next feature. The 11 published methods stay as they are.

## Options considered

### Option 1: Pure function, bits on the reading

`score_progress` takes the bits and returns the regime and the score. A second function, `collect_signals`, reads the turns already logged and fills those bits. Nothing is stored except what the next feature later copies onto a turn. (basis: `docs/scope/scope.md` feature 5, and the turn record in `src/eval_pipeline/agents/observability/call_log.py`)

**Pros**:
- The same bits replay to the same score, with no model and no new store.
- The 11 methods stay untouched because nothing calls this until the next feature.

**Cons**:
- "Done" can disagree with the later benchmark score.
- The collector has to recognize a test command by a fixed token list, so an unusual runner is invisible until the list grows.

### Option 2: Regime name only

Keep the four regimes and do not compute a number.

**Pros**:
- Fewer constants to defend.

**Cons**:
- The next feature's gap (how far from done) has no number to multiply. It would invent one.

### Option 3: Parse the agent's own summary

Treat the submit text as the source of pass, fail, and edits.

**Pros**:
- No token list and no git diff.

**Cons**:
- Two wordings of the same event can score differently. A replay is not stable.

## Rationale

The controller that comes next needs a gap, and it needs the gap to be stable. A regime without a number pushes that invention into the next spec. A summary parser looks simpler and then drifts whenever the prompt changes. The bits you confirmed are already in the run: editor results, the work tree diff, bash exit codes, `view_commands` triples, and the stuck count. Computing the score from those bits keeps the 11 methods unchanged and keeps a replay honest.

Broken wins because a stuck episode or a test command that never started is not progress, even if an older test passed. A later edit clears a pass because that pass no longer covers the tree. New spans can nudge the score inside a regime and cannot pretend the regime changed. Done does not take a nudge. It is already 1.

## References

**Project sources**:
- `docs/scope/scope.md`, feature 5 (regime, score from 0 to 1, the four signals, a reading at each wake, no second model)
- `src/eval_pipeline/agents/observability/call_log.py` (the turn is the later home of a reading)
- `src/eval_pipeline/agents/mas/_delegation.py` (`EVAL_STUCK_BUDGET`, default 3)
- `src/eval_pipeline/agents/mas/_librarian_role.py` (`view_commands` as path, start, end)
- `src/eval_pipeline/agents/__init__.py` (the 11 published names)

**Practices & standards**:
- Compute a derived value when it is read, instead of storing a second copy that can go stale
- One decision per spec

**Links**:
- Songyuan Li, Ahmed M. Abdelmoniem, and Shiqiang Wang. ProgRouter: Online Progress-Guided Orchestration for Multi-Agent LLM Workflows under Quality-Cost Tradeoffs. https://aclanthology.org/2026.findings-emnlp.156/
