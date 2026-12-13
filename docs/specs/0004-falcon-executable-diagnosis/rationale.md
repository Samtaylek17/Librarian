# FALCON decision record

## Context

> Premise note: fewer model calls do not guarantee lower energy, and diagnostic machinery can add cost without improving repair outcomes. FALCON needs a comparison that separates tooling and prompting from graph execution and accounts for setup and probing time. Its predicted outcomes are fallible model outputs, not causal or correctness certificates.

The user wants a substantive research contribution that reduces framework energy while maintaining or improving resolve rate. Scope feature 10 records executable diagnosis as the next independent research direction. Existing results motivate testing whether better evidence avoids expensive incorrect repair paths, rather than simply reducing invocation or output budgets.

The Thrift record reports 318 versus 345 resolves on 500 paired tasks, with 18.6 percent lower mean clean inference GPU energy. The Reprise diagnosis reports equal aggregate resolve counts on its 100 task pilot but 19.4 percent higher mean clean inference GPU energy, despite fewer calls. These historical measures are not substituted for fresh FALCON controls or compared directly with its proposed full window energy metric.

The current BOAD Librarian runner uses an issue analyzer for reasoning and a persistent Librarian whose instructions explicitly forbid diagnosis and test execution. Bash observations carry exit status, but an arbitrary shell failure does not identify a completed failed patch validation. `DockerExecutor` has stateless execution and a separate persistent tmux shell; filesystem capture alone cannot reproduce the latter's process state. Current clean joules principally sum measured model call windows, omitting probe waits.

## Recorded design choices

The user selected each of these during the architect conversation:

| Dimension | Selected choice |
| --- | --- |
| Primary control | Caveman plus Librarian |
| Accuracy requirement | No lower observed resolve count, plus a statistical margin of 2 percentage points |
| Evaluation budget | Development component ablations, then a frozen 100 task pilot and conditional 500 task comparison |
| Knowledge lifetime | Within the current episode; retain graphs and evidence in episode logs |
| Probe capability | Code execution and temporary instrumentation in an isolated copy |
| Intervention frequency | At most two rounds per episode, each after a distinct failed patch attempt |
| Data model | Round, hypothesis, probe, and result records with execution provenance |
| References | Sources with verified links |
| Graph author | Diagnostic mode of the existing issue analyzer; Librarian remains a locator |
| Isolation | Disposable sibling containers, explicit environment setup, reproduction check |
| Trigger interface | Explicit `validate_patch`, with timeouts and setup errors separate |
| Energy target | At least 10 percent mean episode GPU saving, paired 95 percent interval above zero |
| First selection policy | Transparent hypothesis separation versus estimated execution cost, compared with fixed order |
| Validation access (amendment) | Orchestrator and ordinary issue analyzer; never the diagnostic mode |
| Submit gate (amendment) | One withheld submit with a fixed reminder per episode, only for changed and never validated source |

Detailed limits, confidence computation, pilot screening semantics, and record fields were engineering recommendations in the draft rather than separately selected interview answers. On 2026-12-09 the user approved all seven independent review recommendations and then confirmed the revised spec. Scope feature 10 now links the five build milestones. The spec remains Proposed because implementation and empirical verification have not yet shipped.

## Options considered

### Option 1. Prose diagnosis through existing tools

Add explicit competing explanations and suggested tests to normal issue analysis. This is the smallest implementation and provides an essential prompting control. It leaves the orchestrator interpreting and executing each step through additional model calls, so it cannot isolate the proposed benefit of automatic traversal.

### Option 2. Bounded executable diagnosis

Declare a small graph before execution, run each probe from disposable captured state, and traverse its branches in ordinary Python. This directly tests the proposed mechanism and provides deterministic overhead and fallback behavior. Snapshot capture and reproduction are substantial costs, and incorrect predictions or unsupported state can make a round unhelpful.

### Option 3. Learned computation allocation

Collect alternative continuations and learn which probes or workflow interventions improve terminal outcomes per unit cost. This more directly addresses downstream utility, but adds expensive data collection, calibration, and a harder attribution problem before executable graphs have shown value. The user chose a transparent first policy.

### Option 4. Expand Librarian into a general diagnostic agent

Give the persistent search agent responsibility for hypotheses, instrumentation, and execution. This could exploit its accumulated code context, but changes the locator boundary and confounds search memory with diagnosis. The user chose existing issue analysis plus a host probe runtime instead.

## Rationale

Choose option 2 with option 1 as a development control. The useful research distinction is predeclared, bounded diagnostic control flow that can consume actual program observations without another model request at every step. The model remains responsible for proposing explanations and experiments, while the runtime handles branching, state capture, limits, freshness, and evidence provenance.

Keep initial hypothesis priors and downstream value learning out. Pair separation is transparent and testable, but it is a heuristic over model supplied predictions. Its denominator estimates execution time from development measurements, not total repair energy. The paper must describe this distinction consistently, and the fixed order ablation must determine whether ranking helps.

The independent implementation preserves the original control's prompts and tool meanings. A validation only arm is necessary because adding purpose tagged validation can itself change behavior. Prose versus graph and fixed order versus ranked graph comparisons address different mechanisms; comparing only the full candidate with the original method would not identify them.

Raw full episode GPU energy is the primary measure because model call windows can hide GPU idle consumption during snapshotting and CPU probes. It includes isolated validation overhead, initial source manifest capture, and final resource cleanup. Existing clean inference joules remain a secondary measure for continuity. Neither covers CPU energy unless separately measured. This decision may make the energy gate harder to pass, which is preferable to silently changing the accounting boundary to favor FALCON.

The fixed 100 task pilot cannot generally establish a narrow statistical margin. The proposal treats it as screening and reserves confirmatory accuracy language for the 500 task result. The conservative paired difference bound is simple to audit and valid at its stated fixed sample size under the task sampling model; it is not a generalization guarantee across all repositories. Dataset reuse, conditional advancement, and pilot overlap must be disclosed.

## Related work and contribution boundary

Primary sources were checked during the design conversation, including substantive method descriptions. These comparisons describe the identified sources; they are not an exhaustive novelty search or evidence that no equivalent graph method exists.

| Source | Existing mechanism | FALCON distinction to test |
| --- | --- | --- |
| Learning What to Skip | Counterfactual component omission, action specific safety models, calibration and cost saving selection | Chooses executable program probes, rather than learning whether to omit a workflow component |
| PracRepair | Dynamic evidence, question driven diagnosis, explicit repair hypotheses and validation guided refinement | Declares a bounded branching probe graph before execution and traverses it without a model call for each diagnostic step |
| CPU-ARC | Compiles reasoning into reusable executable semantic structures, sometimes with language model components | Disposable diagnosis within a single software repair episode, rather than generalized reusable reasoning across queries |
| DoVer | Failure hypotheses, targeted interventions in agent messages or plans, checkpoint replay and differential evaluation | Tests predicted program behavior through isolated code probes, rather than editing and replaying a multi agent conversation |

PracRepair is the closest repair method, and DoVer is the closest controlled intervention method. Diagnosis, validation feedback, hypothesis generation, cost aware selection, and compiling reasoning into executable forms are not independently new claims for FALCON. The candidate contribution is the graph contract and its role in measured repair orchestration. A different combination alone is insufficient evidence of novelty. The development study should retain examples that show where automatic branching replaces model mediated diagnostic steps and where it fails.

## Independent review, 2026-12-09

A separate model reviewed the draft and relevant local integration code without changing files or fetching reference links. It found seven substantive decisions to close before implementation. On 2026-12-09 the user selected applying all recommended fixes. All seven are now incorporated into the proposed build contract. The findings and recommendations are retained here as decision history; they are not unresolved choices.

1. **Validation starting state and shell semantics (AC-2, AC-5, AC-6).** The draft captures state after validation and then repeats setup and validation, which can replay a state changing command against its own effects. Recommendation: capture the candidate before validation, run `validate_patch` in a disposable sibling container, and use fresh clones of the same captured state for reproduction and probes. Run explicit setup and command in the same shell so environment activation and exports survive. Count validation capture and execution overhead in every affected arm. This extends isolation to validation itself and may increase its cost.

2. **Execution ownership and late cleanup (AC-5, AC-6, AC-9, AC-12).** The current stateless Docker executor times out a local wait without guaranteeing termination of container processes. Cancellation can also leave a Docker operation completing later. Recommendation: give setup, capture, validation, and reproduction explicit deadlines; use the episode lock for all new arm workspace mutations; terminate validation by removing its disposable container. Reserve names and labels before daemon operations and reconcile late resources before worker reuse. If cleanup or model work cannot be made quiescent, quarantine that worker and invalidate its measurement rather than continuing with uncertain state. Preserve and grade the candidate patch when possible.

3. **Repair identity, diff, and span provenance (AC-2, AC-3, AC-6, AC-7).** The draft mixes whole workspace freshness with the identity of a distinct source repair, and it does not define the producer of read span hashes. Recommendation: hash only files in the frozen source classifier for the two round allowance; keep a separate wider freshness manifest. Derive a nonmutating diff from the episode's initial source state, including committed, staged, unstaged, deleted, and untracked changes. Attach path, range, and file digest when an eligible read is produced; exclude observations without verified provenance and recheck against the captured snapshot. Test and artifact changes alone cannot purchase another diagnostic round.

4. **Graph frontier and usable evidence (AC-4, AC-6, AC-7, AC-8).** Multiple candidate lists can be interpreted as replacement or accumulated frontiers. Expected dependency hashes and the evidence card's explanation text also need explicit ownership. Recommendation: each observed branch replaces the candidate frontier; stale dependencies end the round inconclusively. The host computes dependency hashes from captured state, checks them before setup and instrumentation, and records the expected instrumentation changes. Persist frontier, scores, choice, and terminal reason for deterministic replay. Evidence cards include actual hypothesis explanations and observation excerpts, not just local IDs.

5. **Development protocol and frozen inputs (AC-8, AC-10, AC-12).** Calibration and scored development comparisons are not separated, and formal model, task, dataset, and image sources are underspecified. Recommendation: split the 40 disjoint development tasks into 10 calibration tasks and 30 scored ablation tasks. Freeze calibration before scoring; report selection as ranking plus abstention because fixed order lacks the ranked policy's zero separation stop. Advance the fixed `falcon` candidate only if the complete scored development comparison has no observed resolve loss and at least 10 percent point energy saving against the primary control; report intervals descriptively there. Use the task lists from `configs/experiments/reprise_100.yaml` and `configs/experiments/caveman_500.yaml`, and the 35B model and revision from `scripts/serving/reproduction_lock.json`. Pin dataset revisions through the loader and persist and verify resolved per task container image digests before dispatch. Freeze all other settings and record preparation failures.

6. **Pilot reuse and statistical interpretation (AC-10, AC-11).** The draft does not choose between reusing and rerunning the pilot, and post screening intervals need a precise claim. Recommendation: reuse the frozen 100 paired pilot episodes exactly once and add the other 400 task pairs for the 500 task analysis. Choose this rule before pilot dispatch and prohibit adaptive reruns, tuning, or favorable episode selection. State the fixed two stage decision rule and its task sampling assumptions. Report all screening outcomes; do not claim conditional 95 percent coverage among studies that advance or independent replication from overlapping results. The additional 400 task analysis remains separately labeled.

7. **Energy counter continuity and paired assignment (AC-9, AC-11).** Compatible serving fingerprints do not establish that the same server instance and physical GPU supplied both counter snapshots. Recommendation: record physical GPU identity and a serving boot identity with the energy telemetry; reject identity changes or counter resets. Wait for model work and cleanup to finish before the end snapshot and worker release, or quarantine the worker and invalidate the measurement. Assign each task pair to the same worker, and freeze a balanced, seeded candidate versus control order. Add any identity metadata before freezing the serving protocol; do not change it mid experiment.

The build spec maps setup exports, missing summaries, signal exits, surviving descendants, late Docker resources, dependency changes, and counter identity changes to critical test scenarios. Its revised build plan includes the required execution and study preparation work. On confirmation, scope's earlier expected downstream cost wording was replaced with the selected separation versus execution time heuristic.

The principal added tradeoff is explicit: even successful validation now incurs snapshot and sibling container overhead. Capturing pristine state and terminating whole disposable containers resolves the review's state replay and descendant ownership gaps without relying on a fragile live container rollback. Development's validation only arm measures that cost separately from diagnosis. The first graph experiment remains a hypothesis, and this more complete accounting may produce a negative energy result.

## Validation uptake amendment, 2026-12-09

### Context

Milestone 1 shipped `falcon_validation` and two smoke episodes ran on `sympy__sympy-24213` (`logs/falcon_smoke` and `logs/falcon_smoke2`). Both resolved the task, and both made zero `validate_patch` calls, the second after the orchestrator instructions were tightened to require it before submit. The instructions reached the prompt. In both episodes the orchestrator handed the whole repair to the issue analyzer in its first turn. The analyzer edited, tested through bash, and committed with git. The orchestrator then saw a clean working tree, concluded the fix already existed, checked it with bash, and submitted.

Two forces follow. First, the edit and test loop of this method lives inside the issue analyzer, so failed validations after a source change happen where the tool was not available. Even with perfect orchestrator uptake, eligible failures would be rare, because the final candidate usually passes by the time the orchestrator checks it, and diagnosis would almost never trigger. Second, the pytest adapter cannot classify anything in images without pytest; reproduction is the usable kind there. Prompt tuning on Verified tasks is excluded by AC-10, so the remedy has to be structural, then confirmed on tasks outside the Verified 500.

### Options considered

**Validation for the issue analyzer.** Give `validate_patch` and its instructions to the ordinary issue analyzer as well as the orchestrator. Failures become visible where repair actually iterates, and evidence returns to the agent that holds the edit. Con: more validations per episode, each paying a snapshot, and the new arm analyzer prompt departs from the control's.

**Runtime submit gate.** Withhold one unvalidated orchestrator submit and return a reminder. This guarantees a measured final validation when the source changed. Con: it adds a turn and a validation, and on its own it mostly measures passing final candidates, so diagnosis still rarely triggers.

**Both.** Analyzer access makes the research mechanism reachable; the gate is a bounded backstop for coverage. Con: the overheads of both, and two behavior changes for the validation only arm to absorb.

**Stronger prompt wording only.** Already tried once without effect, and further tuning on Verified tasks is excluded. Con: no evidence it changes behavior, and it does not move validation to where failures occur.

### Decision and rationale

The user selected both, with the gate limited to once per episode. Analyzer access addresses the root cause: diagnosis is triggered by failed validations after a change, and those happen inside the analyzer. The gate makes final candidate coverage independent of model compliance at a fixed worst case cost of one orchestrator turn and one validation. Limiting it to one reminder per episode keeps that cost bounded and comparable across arms, at the price of not covering source changed after the reminder. All new arms share the same access and gate, so component contrasts remain comparable; the validation only arm now measures the combined effect of the interface, analyzer access, and the gate against the unchanged control. Evidence goes to the calling role, matching the user story that the repairing agent receives measured evidence while keeping control of its patch. The diagnostic mode still has no execution tools, so a validation cannot recursively start another validation.

### Cross check, 2026-12-09

An independent read only pass on a different model found twelve decision gaps in the amendment. On the user's selection, ten were settled in `index.md` as recommended: lock scope, the definition of a validated fingerprint, the ordered gate reason table with one record per submit, the tool use behavior mechanism, the frozen `SUBMIT_REMINDER` constant, instruction placement and digests, the episode wide round allowance, caller identity from the agent registry, coverage telemetry, and the gate time threshold. Evidence reaching the orchestrator only through the analyzer's free text report is recorded as an accepted limitation, since injecting a host summary would be a new mechanism and the gate does not depend on the outcome. A shadow gate for the control was declined: without `validate_patch` the control would always report `withheld` for changed source, which carries no information and adds work to control episodes.

## References

### Project sources

- [Scope feature 10](../../scope/scope.md): research sequence, acceptance seeds, and workflow.
- [Thrift results](../../research/thrift-500.md) and [Reprise diagnosis](../../research/reprise-diagnosis.md): energy and accuracy tradeoffs.
- [Agent context](../../../src/eval_pipeline/agents/AGENTS.md): registry and cache conventions.
- [BOAD Librarian wiring](../../../src/eval_pipeline/agents/mas/boad_librarian.py) and [Librarian prompt](../../../src/eval_pipeline/agents/mas/prompts/_librarian.py): role ownership.
- [Docker executor](../../../src/eval_pipeline/utils/docker.py): stateless commands, tmux state, and patch extraction side effects.
- [Call hooks](../../../src/eval_pipeline/agents/observability/hooks.py) and [measurement record](../../energy_measurement_validity.md): existing accounting boundary.
- Smoke episodes `logs/falcon_smoke` and `logs/falcon_smoke2` (local, not versioned): zero validations, delegated repair, committed edits.
- [FALCON runner](../../../src/eval_pipeline/agents/mas/falcon.py): milestone 1 validation tool and instructions.
- [Benchmark adapter](../../../src/eval_pipeline/benchmarks/swe_bench.py): explicit dataset and split constructor, agent container setup, and evaluator metadata boundary.

### Practices

Paired task comparisons, frozen protocols, development separation, component ablations, explicit measurement boundaries, and a declared statistical margin underpin the design. Statistical uncertainty and negative results remain part of the research record.

### Verified links

- [Learning What to Skip](https://arxiv.org/html/2609.30734).
- [PracRepair](https://arxiv.org/html/2606.17612).
- [CPU-ARC](https://arxiv.org/html/2611.09891).
- [DoVer](https://arxiv.org/html/2512.06749).
- [Docker container commit](https://docs.docker.com/reference/cli/docker/container/commit/): filesystem capture excludes mounted volume content and is not process checkpointing; commit pauses by default.
- [Running containers](https://docs.docker.com/engine/containers/run/) and [networking](https://docs.docker.com/engine/network/): explicit isolation settings are necessary; disposable containers do not by themselves disable network access or shared mounts.
