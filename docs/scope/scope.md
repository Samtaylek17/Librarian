# Scope: further cut Librarian energy

Librarian is a persistent search agent for multi agent software engineering, scored on resolve rate and measured GPU energy. This scope plans a new method that spends fewer joules on the same tasks, stands on its own, and can later combine with the methods you already run.

**Build approach:** Skateboard (ship the smallest usable comparison first, then grow the same arm).
**Workflow:** GA (after develop: check verify, then test, then a fresh model review, then document). The project default level of rigor. `/architect` is the recommended first stop for a feature with a real decision, but skippable when you already know the build. Any feature can carry its own tag (e.g. `· GA`) to do more or less.

_These are recommendations to keep your build orderly, not requirements. Skip anything that does not fit: if you already know how to build a feature, use `/develop` and skip `/architect`. You decide when a feature is `done`._

One model per run. Resolve rate does not fall, and mean episode joules fall, shown on the 100 task slice before any 500 task matrix.

The main matrix is 11 methods: `vanilla`, and for each of HyperAgent and BOAD the base, `+Librarian`, `+LastNObservation`, `+Caveman`, and `+Caveman+Librarian`. The new arm starts as its own method, with its own registry key, builder, and matrix file. The 11 keep their keys, builders, and matrix files. After that arm clears the 100 task bar, the same behavior becomes a switch you can turn on for the existing families. Those combinations are new keys. The original 11 keys stay off.

## At a glance

| # | Feature | Phase | Status |
|---|---------|-------|--------|
| 1 | The 11 methods | Already built | existing |
| 2 | Persistent Librarian | Already built | existing |
| 3 | Episode energy record | Already built | existing |
| 4 | Comparison harness | Already built | existing |
| 5 | Episode progress score | Release 1 | done |
| 6 | Standalone call, skip, or shorten | Release 1 | done |
| 7 | Per call energy cap | Release 2 | planned |
| 8 | Combination keys | Release 3 | planned |

## Already built

### 1. The 11 methods · existing
The published comparison: `vanilla`, plus HyperAgent and BOAD each as base, Librarian, LastN, Caveman, and Caveman plus Librarian. code in `src/eval_pipeline/agents/__init__.py`

### 2. Persistent Librarian · existing
One search session across wakes, branch drop, file pointers, and a freshness note, used by the Librarian combinations among those 11. code in `src/eval_pipeline/agents/history/shared_subagent.py`

### 3. Episode energy record · existing
Idle subtracted GPU joules per call, split into input, cached, and output tokens. On the A100 fit, output is about 967 mJ per token, uncached input about 30 mJ, and cached input about 1.36 mJ. code in `src/eval_pipeline/agents/observability/call_log.py`

### 4. Comparison harness · existing
The 100 task id list and the paired tests that judge a method against a published twin. code in `configs/experiments/librarian_ablation_100.yaml`

## Release 1

One new agent, dispatched like the other methods. Release 1 does not add energy keys for the 11. The behavior is built as a switch the new builder turns on, so later keys can turn it on too. The spec chooses which published loop the new builder copies from. The recommendation is the BOAD Librarian search loop, copied into the new builder so the original runner stays as it is. (basis: smallest usable whole first, and the Caveman and LastN keys in `src/eval_pipeline/agents/__init__.py`, which add a method by a new key and a switch)

### 5. Episode progress score · done
A rule based score of how close the episode is to a solved patch, plus a coarse regime (broken, recoverable, partial, done), so a later step can spend a full call only while progress is still far off. Signals already in the run: tests, edits, librarian returns, stuck streaks. Same inputs always give the same score. No second model.
**Done when:** every wake can read a score in a fixed range plus that coarse regime, and the same inputs always yield the same score.
spec [0001](../specs/0001-episode-progress-score/index.md) · code in `src/eval_pipeline/agents/runtime/progress_score.py`
- [x] Design it (spec): `/architect episode progress score`
- [x] Build it: `/develop episode progress score`
  - [x] Score function: regime, bases, and the span bump (AC-1, AC-2, AC-3, AC-4, AC-5, AC-6)
  - [x] Signal collector: edits, the test token list, and librarian spans (AC-7)
  - [x] Tests, including the 11 published names staying the same (AC-1, AC-2, AC-3, AC-4, AC-5, AC-6, AC-7, AC-8)
- [x] Verify it: `/check verify episode progress score`
- [x] Test it: `/test episode progress score`
- [x] Review it (fresh model): `/check review episode progress score`
- [x] Document it: `/document episode progress score`

(basis: ProgRouter multi view score. The learned predictor and the sentence encoder stay out, because you chose one model.)

### 6. Standalone call, skip, or shorten · done
The arm you can judge. Its registry key is `thrift`, with its own builder and its own matrix file. Before a wake, choose a full call, a skip, or a shorter decode. Append the note at the end of the prompt so the cached prefix stays byte stable. Prefer a full call while the progress gap is large. Refuse a skip for the first reproduction, after a new failure, and on the retry of a step you just skipped. Cap how many skips a task may take.
**Done when:** you can still run each of the 11 methods by name, and on the 100 task ids in `librarian_ablation_100.yaml` the new agent's paired resolve rate against the published loop it was copied from does not fall, mean episode joules fall, and the joule split shows the drop in calls or output tokens.
spec [0002](../specs/0002-standalone-call-skip-shorten/index.md) · code in `src/eval_pipeline/agents/runtime/progress_wake.py`
- [x] Design it (spec): `/architect standalone call, skip, or shorten`
- [x] Build it: `/develop standalone call, skip, or shorten`
  - [x] Choice function and its tests (AC-1, AC-2, AC-3, AC-4, AC-5, AC-6, AC-7, AC-8, AC-9, AC-10)
  - [x] Wake hook and the log field (AC-11, AC-12)
  - [x] Registry key `thrift` and the 100 task matrix file (AC-13, AC-14)
- [x] Verify it: `/check verify standalone call, skip, or shorten`
- [x] Test it: `/test standalone call, skip, or shorten`
- [x] Review it (fresh model): `/check review standalone call, skip, or shorten`
- [x] Document it: `/document standalone call, skip, or shorten`

(basis: ProgRouter progress gap and budget penalty, and its warning that raw progress per joule collapsed pass rate to 17.7 percent. Prefix rule from The Physical Cost of Context and the A100 fit in `docs/agent-efficiency-review.md`. The 11 stay runnable because `configs/experiments/README.md` already treats a method as its own name in the registry.)

## Release 2

### 7. Per call energy cap · needs a decision
Turn remaining episode joules into a cap on decoded tokens for the next call of the standalone agent. Refuse the call when the remainder cannot pay for a minimum step. Weights and tokens inside the forward pass stay as they are. The 11 methods do not gain this cap until a combination key turns the switch on.
**Not next.** The 500 task Thrift run fixed 318 of 500 against 345 for published `boad_librarian` (McNemar p = 0.004). This feature needs that fix rate to hold.
**Done when:** the same 100 task bar still holds against the published loop the standalone agent was copied from, and output token joules fall further than the release 1 arm, with cached tokens still hitting.
- [ ] Design it (spec): `/architect per call energy cap`

(basis: EOP-LLM stops a sequence when remaining energy is below the minimum step. Applied at the call boundary, because that paper's token and feed forward selectors are trained for LLaMA, and mixture of experts is future work there.)

## Release 3

### 8. Combination keys · needs a decision
New registry keys that turn the same switch on for the existing families, including HyperAgent, BOAD, Librarian, Caveman, and LastN. The spec names which crosses ship in this release. The original 11 keys stay off, so those runs still mean what they mean today. A HyperAgent Librarian energy key is in this set, and the spec decides whether the executor role needs its own progress signals.
**Not next.** The same 500 task result missed the fix-rate bar, and this feature needs that bar to hold on the standalone agent first.
**Done when:** each new key dispatches, each of the 11 still runs with the switch off, and one combination other than the standalone agent meets the same 100 task bar against its published twin.
- [ ] Design it (spec): `/architect combination keys`

(basis: `_make_boad_caveman` and `_make_boad_lastn` add a method by a new key and a switch, and leave the base key alone.)

## Deferred

Out of scope for the current build pass, kept so the plan stays honest.

- **500 task run**: measured, and it missed the fix-rate bar. Thrift on the 500 ids, logs in `logs/thrift_500`, fixed 318 against 345 for published `boad_librarian` (63.6% vs 69.0%, McNemar p = 0.004). Mean episode energy fell from 18.6 kJ to 15.1 kJ. The existing 11 method matrices stay the published comparison. The per-call energy cap and the combination keys are not next because this bar was missed.
- **Learned progress predictor**: a trained estimate of progress gain, and a zoo of model sizes.
- **In model pruning**: token and feed forward pruning inside the forward pass.
- **Other efficiency arms**: a command ledger, observation compression, and short return cards, already reviewed in `docs/agent-efficiency-review.md`.

## Legend

**The decision box.** Every feature carries exactly one, the sub-task whose label ends with `(spec)`. Its wording varies (`Design it (spec)` normally, `Decide the stack (spec)` on Stack & architecture), so skills locate it by that `(spec)` suffix, never by an exact label. Every other box is an execution box and `/architect` never ticks one.

**Feature lifecycle**: the scope updates as a feature moves; each row is what it shows and who sets it:

| State | Set by | The feature shows |
|---|---|---|
| `planned` · needs a decision | `/scope` | one box: `Design it (spec): /architect <feature>` |
| `in-progress` (designed) | **`/architect` at spec capture** | `Design it` ticked; spec linked; `Build it: /develop <feature>` + **2 to 5 milestones**; the tier's closing boxes (`Verify it` Alpha+, `Test it` Beta+, `Review it` + `Document it` GA); any surfaced follow-up enrolled |
| `in-progress` (building) | `/develop` | milestone sub-boxes tick one by one; code pointer filled |
| `in-progress` (verified) | `/check verify` | `Build it` + milestones ticked; `Verify it` ticked |
| `done` | **you, when you decide it is** (any skill sets it when you say so); `/sync` reconciles | boxes you ran ticked, skipped ones marked skipped; the tier's last stage (`Prototype` → after `/develop`; `Alpha` → after `/check verify`; `Beta`/`GA` → after `/test`) is the suggested point to call it done; `/sync` captures conventions |

- **Next step** = the first unticked box (always a command or a tracked milestone).
- **needs a decision** = run `/architect` first; otherwise straight to `/develop` (or `/audit` for standards & tooling). The tag drops once the spec is captured.
- **Atomic build tasks live in the spec's `## Build plan`, not here**: the scope carries only the milestone rollup.
- **Status** `planned` → `in-progress` → `done`, plus `existing` (pre-workflow) and `dropped` (de-scoped, kept for history).
- **Approach tag** beside a heading (e.g. `· Facade`) overrides the project default for that feature; no tag = inherits it.
- **Workflow tier tag** beside a heading (e.g. `· GA`, `· Prototype`) sets that one feature's rigor above or below the project default; no tag inherits the default. It decides the feature's check boxes and each skill's next suggestion.
- **Workflow** (header line) is the project default, what runs after `/develop`: **Prototype** = nothing (trust develop's own build time self check); **Alpha** = `/check verify`; **Beta** = `/check verify` then `/test`; **GA** = adds a fresh model `/check review` then `/document`. A feature built on an unratified decision (an `Assumed` spec) stays flagged, but that never blocks `done`.
- **Pointer line** (`spec <n> · code in <path>`): the spec link added by `/architect`, the code path by `/develop`.

## References

### Project sources

- `docs/agent-efficiency-review.md` (A100 joule fit, and the rule that a rewritten prefix can raise energy)
- `src/eval_pipeline/agents/observability/call_log.py` (per call joules, cached tokens, output tokens)
- `src/eval_pipeline/agents/mas/_delegation.py` (where a wake is dispatched)
- `src/eval_pipeline/agents/__init__.py` (the 11 methods, and the Caveman and LastN switches)
- `configs/experiments/librarian_ablation_100.yaml` (the 100 task id list)
- `configs/experiments/README.md` (the 11 method main matrix)

### Practices & standards

- Smallest usable whole first
- Ground a feature before the feature that depends on it
- One decision per spec

### Links

- Guan Huang and Tao Shu. *EOP-LLM: Energy Oriented Pruning for Large Language Models.* Findings of ACL 2026. https://aclanthology.org/2026.findings-acl.367/
- Songyuan Li, Ahmed M. Abdelmoniem, and Shiqiang Wang. *ProgRouter: Online Progress-Guided Orchestration for Multi-Agent LLM Workflows under Quality-Cost Tradeoffs.* Findings of EMNLP 2026, pages 3272 to 3287. https://aclanthology.org/2026.findings-emnlp.156/
- *Long Live the Librarian! A Persistent Search Sub-Agent for Energy-Efficient Multi-Agent Software Engineering Systems.* arXiv:2605.27787. https://arxiv.org/abs/2605.27787
- Zhongming Yu et al. *The Physical Cost of Context: Quality-Constrained Resource Accounting for Coding Agents.* arXiv:2610.34763. https://arxiv.org/abs/2610.34763
