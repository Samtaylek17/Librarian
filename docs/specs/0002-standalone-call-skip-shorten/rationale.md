# 0002. Standalone call, skip, or shorten. Rationale

## Context

> Premise note: A token cap can cut a tool call in half. The next wake is then a full call, and that full call can spend the joules this arm hoped to save. Judge the arm on episode joules and resolve rate, not on how many wakes were skipped. The cap is 512.

A published BOAD Librarian episode spends most of its GPU energy on output tokens. A later wake often calls the model again when the patch is already in good shape, or when the progress gap is small. The episode progress score (spec 0001) can already say whether the wake is broken, recoverable, partial, or done. Nothing calls that score yet.

The comparison that matters is the 100 task slice in `configs/experiments/librarian_ablation_100.yaml`. Resolve rate against published `boad_librarian` must not fall. Mean episode joules must fall, and the joule split should show fewer calls or fewer output tokens. The 11 published method names must keep today's behavior. One model serves the episode. The cached prefix of the prompt must stay byte stable, because rewriting it has raised energy on this stack. There is no second model and no login boundary.

ProgRouter's naive progress over cost ablation fell to a 17.7 percent pass rate. An aggressive skip policy is the failure this arm has to avoid. Not deciding leaves every wake as a full call, which is today's BOAD Librarian cost.

## Options considered

### Option 1: A new key and a switch that defaults to off

Add `thrift`. It runs the BOAD Librarian loop with a switch on. The switch defaults to off on the shared path, so `boad_librarian` and the other published keys do not enter `choose_wake`. The choice is a pure function of the progress reading and a few flags the runner passes in. (basis: nested agents context, Caveman and LastN add a key and a switch and leave the base key alone. basis: spec 0001, the reading this function consumes. basis: ProgRouter, the warning against a raw progress over cost policy)

**Pros**:
- The published runners stay on the same code path they use today, with the switch off.
- One loop cannot drift away from a forked copy.
- The choice can be tested without a GPU.

**Cons**:
- A bug in the shared path can change a published key even when the switch defaults to off.
- Later combination keys must remember to pass the switch. They are out of this spec.

### Option 2: A forked copy of the BOAD Librarian runner

Copy the runner into a new class and edit only the copy. The original file is not touched.

**Pros**:
- The original file cannot change by accident.
- The new behavior is obvious in a diff of the copy.

**Cons**:
- Every later fix to the BOAD Librarian loop has to be applied twice.
- The copy will drift, and the comparison stops being "the same loop, plus a choice".

### Option 3: Skip and shorten inside `boad_librarian`

Turn the policy on for the published key itself.

**Pros**:
- No new key, no new matrix file, no switch to forget.

**Cons**:
- Published `boad_librarian` runs would no longer mean what they mean today.
- You could not pair the new arm against the old one.

## Rationale

Option 1. The force that rules out Option 3 is the published comparison: the 11 names have to keep today's meaning, and the new arm has to be pairable against `boad_librarian`. The force that rules out Option 2 is drift. The nested agents context already adds a method by a new key and a switch, and leaves the base key alone. A default of off is what keeps the original runner the same.

The policy is deliberately stingy with skips. ProgRouter's naive progress over cost row passed only 17.7 percent of HumanEval+ tasks. So this arm allows a skip only when the regime is done, only when the skip count is under 2, and never on the wake after a skip. The first design also required a successful base `submit`. That rule could never fire, because `submit` ends the episode, so it was removed on 2026-11-27. Partial work shortens instead of skipping. Broken and recoverable stay full calls. The note goes at the end of the prompt so the cached prefix stays the same bytes. That placement is the lesson from The Physical Cost of Context: cutting the prefix raised the energy proxy even while token counts fell.

Constants live in the function, not in the environment. The runner up was environment variables, which would let two replays of the same inputs disagree. Spec 0001 already made that call for the score bases.

The 256 token cap was the first recommendation, chosen so one tool call still fits and output joules drop. The runner up was 512. If the cap cuts too many calls, that is a spec change, not a silent bump. On 2026-11-27 the cap was raised to 512. In `logs/thrift_100_v2`, 1,109 of 3,776 shortened calls stopped at 256 tokens, and 88 percent of the uncapped calls on that run finished under 512.

## References

**Project sources**:
- `AGENTS.md` and `src/eval_pipeline/agents/AGENTS.md`: a new method is a new key. Caveman and LastN set a switch and leave the base key alone.
- Spec 0001, `docs/specs/0001-episode-progress-score/index.md`: the reading, the regimes, and the test token list.
- `docs/scope/scope.md`, feature 6: the 100 task bar, the 11 names, and the deferred 500 task run.
- `configs/experiments/librarian_ablation_100.yaml`: the task ids.
- `src/eval_pipeline/agents/runtime/turn.py`: `Turn` and `llm_stats.output_tokens`, where the choice is stored.
- `src/eval_pipeline/agents/tools/oh/submit.py`: the base tool named `submit`.
- `docs/agent-efficiency-review.md`: the A100 fit and the prefix warning.

**Practices & standards**:
- Keep a cached prompt prefix byte stable. Append a note. Do not rewrite the prefix.
- Do not route on raw progress over cost. That policy collapsed pass rate in ProgRouter.

**Links**:
- ProgRouter: Online Progress-Guided Orchestration for Multi-Agent LLM Workflows under Quality-Cost Tradeoffs. https://aclanthology.org/2026.findings-emnlp.156/ and preprint https://arxiv.org/abs/2608.25992. The naive progress over cost ablation passed 17.7 percent of HumanEval+.
- The Physical Cost of Context: Quality-Constrained Resource Accounting for Coding Agents. https://arxiv.org/abs/2610.34763. Masking the prefix raised the GPU energy proxy.
