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
| 9 | Reprise | Follow up experiment | in-progress |
| 10 | FALCON executable diagnosis | Next research direction | in-progress |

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

### 9. Reprise · in-progress

Reprise combines BOAD Librarian Caveman with an episode ledger. The controls include the published methods and the historical [Thrift result](../research/thrift-500.md).
**Done when:** Reprise matches or exceeds the fresh BOAD Librarian resolve count and clears the paired clean joule gate on the 100 and 500 task matrices.
spec [0003](../specs/0003-reprise.md) · code in `src/eval_pipeline/agents/runtime/reprise.py`
- [x] Design it (spec): `/architect Reprise`
- [x] Build it: `/develop Reprise`
  - [x] Registry, episode ledger, and log integration
  - [x] Paired matrix configs and gate report
- [ ] Verify it: paired 100 task pilot, then 500 tasks if it passes
- [ ] Document it: record Reprise results alongside Thrift

## Next research direction

### 10. FALCON executable diagnosis · in-progress

Turn competing repair hypotheses into executable diagnostic graphs. Choose inexpensive experiments that distinguish explanations, then use observed evidence to avoid incorrect repair paths and repeated agent deliberation.
**Done when:** the separate FALCON arm clears the frozen paired gate against Caveman plus Librarian with at least 10 percent lower mean full episode GPU joules, a paired 95 percent energy interval above zero, no lower observed resolve count, and a task level accuracy lower bound above minus 2 percentage points on the 500 task comparison; development ablations report whether executable diagnosis and ranking plus abstention add value.
spec [0004](../specs/0004-falcon-executable-diagnosis/index.md) · code in `src/eval_pipeline/agents/mas/falcon.py`
- [x] Design it (spec): `/architect FALCON executable diagnosis`
- [ ] Build it: `/develop FALCON executable diagnosis`
  - [ ] Isolated validation for orchestrator and issue analyzer, submit gate, repair identity, provenance, cleanup, and full episode telemetry (AC-1, AC-2, AC-5, AC-6, AC-7, AC-9, AC-12, AC-13)
  - [x] Clone environment parity: startup file preamble, `environment_failed` status, fingerprint, and the corrected instruction, proven on the sympy 24213 image and an episode rerun (spec [0005](../specs/0004-falcon-executable-diagnosis/0005-validation-environment-parity.md), AC-14 to AC-19)
  - [x] Complete diagnostic path through graph submission, reproduction, one probe, and evidence return (AC-3, AC-4, AC-5, AC-6, AC-12)
  - [ ] Probe observation marker check: drop probes that can't print the marker, prune the graph, `no_observable_probes`, card line, coverage counts, and the working prompt example, proven on one live `falcon_graph` episode (spec [0006](../specs/0004-falcon-executable-diagnosis/0006-probe-observation-marker-check.md), AC-20 to AC-27)
  - [ ] Validation capture by transplant: the transplant with commit fallback is built and ran on live Devstral episodes; still to do are the change time scan in place of `docker diff`, records at schema 5, two live `falcon_graph` episodes on either backbone, and parity mode with the scan check (spec [0007](../specs/0004-falcon-executable-diagnosis/0007-validation-capture-transplant.md), AC-28 to AC-37)
  - [ ] Related test check: after the agent's own check passes, run up to 10 related existing test files, and start a diagnosis when tests newly fail (spec [0008](../specs/0004-falcon-executable-diagnosis/0008-related-test-check.md), AC-38 to AC-55)
    - [x] Working check on pytest repos: file selection, runs on the patch and the original code, round start, agent message, and records at schema 6 (AC-38, AC-39, AC-41 to AC-47)
    - [x] Django and sympy runners (AC-40)
    - [x] Replay of the three recorded patches in real containers, then one live conan and one live sympy `falcon_graph` episode (AC-48, AC-49)
    - [x] No repeat checks for scratch files, slow test files left out, and the reminder line, before the calibration run (AC-38, AC-39, AC-46, AC-51 to AC-54)
    - [x] Report labels each new failure as real, outdated, or unscored, and counts real failures missed by selection, before the calibration run (AC-50, AC-55)
    - [ ] Calibration report on the 10 calibration tasks, once that list is frozen (AC-50)
  - [ ] Bounded branching, replay, prose and ranked arms, and calibration producer (AC-1, AC-2, AC-4, AC-6, AC-7, AC-8, AC-12)
    - [x] Ranked arm `falcon`: separation per estimated second, ties by declared order, the zero separation stop, scores and estimate sources on every step (AC-4, AC-8)
    - [x] Frozen cost table: loading with digest check, 60 s cold start below five executions, and the producer `analysis/falcon_calibration.py` (AC-8)
    - [x] Replay from records with `analysis/falcon_replay.py`, for both graph policies (AC-7)
    - [x] Prose arm `falcon_prose`: one request, text card, decline, no reproduction or probes; records at schema 9 (AC-1, AC-3). This free text version is replaced by spec 0009, below
    - [ ] One live `falcon` episode on a SWE-bench Live task, then replay of its rounds; the live `falcon_prose` episode waits for spec 0009's prose rework (AC-6, AC-7, AC-12)
  - [x] Development tasks and prose contract (spec [0009](../specs/0004-falcon-executable-diagnosis/0009-dev-tasks-prose-contract.md), AC-56 to AC-67)
    - [x] Prose arm on the graph prompt: same prompt and tool, graph shown as text and never run, ordered card (AC-56 to AC-60)
    - [x] Development task draw: exclusions, Verified proportional quotas, hash order, gold check on the episode image, moves, check log, manifest (AC-61 to AC-66)
    - [x] Running development tasks from the snapshot file and by image digest (AC-67)
  - [ ] Orchestrator turns without a tool call: streak nudges with empty responses counted and a cap of 10, the final end through the submit gate, the control key `boad_librarian_caveman_streak`, and the smoke and debug episode before freeze 3 (spec [0012](../specs/0004-falcon-executable-diagnosis/0012-orchestrator-text-turns.md), AC-91 to AC-104)
    - [x] Switch, `StreakNudgePolicy`, one turn budget counted on every model call, the new key, the `text_end` gate trigger, records at schema 10, the episode record, and `finish_reason` and `reasoning_chars` on every call; tests in `tests/test_orchestrator_text_turns.py` (AC-91 to AC-100, AC-104)
    - [ ] Smoke run and debug episode, then freeze 3 and a fresh `s0` (AC-101 to AC-103)
  - [ ] Model call limits: a 20,480 output token cap on every study arm call, at most two read timeout retries then a `model_call_timeout` end, a capped tool call rejected, and every call and attempt recorded in every key (spec [0013](../specs/0004-falcon-executable-diagnosis/0013-model-call-limits.md), AC-105 to AC-115)
    - [ ] Switch, cap, timeout limit, `ModelCallTimeout` end handling, the call list, and the `model_calls` record; tests in `tests/test_model_call_limits.py` (AC-105 to AC-112)
    - [ ] Serving check (orphans, long prompt 400) and the smoke rerun, then freeze 3 with spec 0012 (AC-113 to AC-115)
  - [ ] Run seeds are labels: episodes record the run's real seed, sampling stays unseeded and is stated so, `sampling_seeded` recorded and checked by the study freeze, a guard test (spec [0014](../specs/0004-falcon-executable-diagnosis/0014-run-seeds-labels.md), AC-116 to AC-122)
    - [ ] Real seed in results, `sampling_seeded`, the bounded seed removal, freeze checks, corrected text, and `tests/test_run_seeds.py`, then freeze 3 with specs 0012 and 0013 (AC-116 to AC-122)
  - [ ] Pinned inputs, separate calibration and scored development tasks, and component comparisons (AC-8, AC-9, AC-10, AC-12); setup and freeze follow spec [0010](../specs/0004-falcon-executable-diagnosis/0010-study-setup-freeze.md), AC-68 to AC-81
    - [x] Gemma 4 as the study model, and generated matrices with the explicit base, `images` map, and `agent_fields` (AC-68 to AC-72); debug run on sphinx 7350 started the agent container by digest
    - [x] Freeze records, the `run_matrix.py --freeze` preflight, episode freeze records, and grouped dispatch (AC-73, AC-74, AC-78, AC-80, AC-81)
    - [x] Study freeze with the calibration stopping rule and the invalid JSON gate, plus Verified pins by registry query (AC-75 to AC-77, AC-79)
    - [x] Grading on the pinned image: digest named `pin-` tag, harness check and record, study freeze refusal, before freeze 1 (spec [0011](../specs/0004-falcon-executable-diagnosis/0011-grading-pinned-image.md), AC-82 to AC-90)
    - [ ] Energy window quiet check: a request still running when short episodes start or end leaves their window invalid; fix before the scored run (from spec 0012, Follow-up)
    - [ ] Run it: freeze 1, calibration passes, cost table, freeze 2, then the 30 scored tasks on all five arms (AC-74 to AC-77)
  - [ ] Paired analyzer, frozen pilot, and conditional continuation to 500 tasks (AC-9, AC-10, AC-11, AC-12)
- [ ] Verify it: `/check verify FALCON executable diagnosis`
- [ ] Test it: `/test FALCON executable diagnosis`
- [ ] Review it (fresh model): `/check review FALCON executable diagnosis`
- [ ] Document it: `/document FALCON executable diagnosis`

FALCON means Falsification Aware Librarian for Compute Optimized Navigation. The research hypothesis is that a small diagnostic cost can prevent larger costs from incorrect edits, repeated tests, and renewed analysis. Novelty and energy savings remain hypotheses until related work and experiments support them.

This is the recommended next research feature. It inherits the Skateboard approach and GA workflow. It does not depend on Thrift or Reprise passing their gates. Existing experiment results remain part of the record.

The research sequence stays coarse here; the confirmed spec owns the implementation tasks and advancement rules:

| Stage | Deliverable | Decision before advancing |
| --- | --- | --- |
| 1. Define the contribution | Compare the mechanism with existing hypothesis driven repair, component skipping, and executable reasoning reuse. Record the control, evaluation splits, metrics, and proposed contribution. | Identify a substantive distinction and freeze the first experiment protocol. |
| 2. Smallest usable diagnostic arm | After a failed patch attempt, produce competing explanations, predicted observations, and a bounded executable graph. Return actual probe evidence to the repairing agent. | Demonstrate the complete path, including inconclusive results, invalid assumptions, and fallback to ordinary execution. |
| 3. Establish the mechanism | Compare the control, prose hypotheses, and executable graphs on development tasks. Measure diagnostic overhead and subsequent repair work. | Establish whether execution avoids enough repair work to justify further investment; retain a negative result if it does not. |
| 4. Add energy aware selection | Compare fixed graph order with a policy that favors hypothesis separation per estimated execution second and abstains on zero separation. | Freeze costs from 10 calibration tasks, score all five arms on 30 separate development tasks, and report ranking plus abstention separately from graph execution. |
| 5. Freeze and evaluate | Run the fixed 100 task paired screening pilot, then add the remaining 400 task pairs only if screening passes, reusing the original pilot pairs once. Publish all screening and final outcomes. | Apply the 500 task accuracy criterion and report overlap and statistical assumptions without claiming independent replication or conditional interval coverage. |

The first arm uses the same model as its control and has its own registry key and experiment definition. Diagnostic graphs include competing predictions, assumptions, dependency freshness, and an explicit inconclusive or other explanation outcome. Model predictions are hypotheses, not correctness certificates. Validation, reproduction, and probes use disposable containers from candidate state captured before validation. The issue analyzer authors graphs and Librarian remains a locator. At most two distinct failed source repairs trigger rounds. Ordinary repair resumes after insufficient evidence only when cleanup is verified; unresolved execution quarantines the worker.

Use development tasks disjoint from all 500 Verified IDs. Keep hidden tests available only to evaluation. Freeze the control, serving configuration, policy, task lists, dataset revisions, image digests, seeds, minimum energy saving, and accuracy criterion before formal runs. The spec defines the margin, uncertainty method, and sample size limits. Equal resolve counts or a nonsignificant difference alone do not establish equivalence. The initial probe selection heuristic does not predict downstream repair energy.

Measure complete episode GPU joules, including diagnostic inference, as well as probe time, model calls, output tokens, failed repair attempts, and paired successes and failures. Report CPU or host energy when measurable and state the measurement boundary when it is unavailable. Preserve the existing rules for dedicated serving workers, prefix cache resets, and complete matched outcomes. Do not infer energy savings from token or call reductions alone.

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
- **FALCON extensions (from spec 0004)**: learned downstream repair savings, cross task diagnostic memory, and model mixtures remain outside the first executable diagnosis experiment. An inconclusive accuracy result needs a separately designed follow up study.
- **FALCON capture follow ups (from spec 0007)**: reusing a snapshot across validations with identical fingerprints, only if measured counts show capture still matters.
- **FALCON related test follow ups (from spec 0008)**: resolving relative imports when choosing test files, only if the calibration report shows missed files.
- **`run_matrix.py --server-pool` help text (from spec 0012)**: it says unset means local docker only, but the default pool file is loaded; fix with the first scripts change after the study, since `scripts/` is frozen.
- **Empty turns in the HTTP log merge (from spec 0012)**: carry the chat completion id on `provider_data` so `_merge_live_http` keeps empty turn records instead of deleting them; logging only, with the first logging change after the study.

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
