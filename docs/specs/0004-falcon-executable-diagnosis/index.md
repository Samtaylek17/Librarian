# 0004. FALCON executable diagnosis

**Date**: 2026-12-02
**Updated**: 2026-12-09, independent review resolutions applied; validation uptake amendment (validation for both repairing roles, one submit reminder); child spec 0005 (clone environment parity) added; 2026-12-10, child spec 0006 (probe observation marker check) added; 2026-12-12, child spec 0007 (validation capture by workspace transplant) added; 2026-12-14, child spec 0007 updated (change time scan)
**Design confirmed**: 2026-12-09
**Status**: In Progress

## Structure

- [0005 Validation clone environment parity](0005-validation-environment-parity.md): clones source the same shell startup files as the agent's bash tool, with an `environment_failed` status and a recorded fingerprint; supports the *Disposable container boundary* and the validation interface.
- [0006 Probe observation marker check](0006-probe-observation-marker-check.md): probes that can't print `FALCON_OBSERVATION=` are dropped at graph submission, the rest of the graph runs, and the prompt example shows a working probe; supports the *Graph contract and execution*.
- [0007 Validation capture by workspace transplant](0007-validation-capture-transplant.md): captures candidate state by replaying the changed paths into clones of the task image, found by a change time scan and checked against `docker diff` in parity mode, with `docker commit` as a recorded fallback, so validation no longer pays a 16 to 60 second commit; supports the *Disposable container boundary* and AC-5.

## Summary

FALCON runs small diagnostic experiments after a failed repair. An issue analyzer declares competing explanations and a bounded graph of probes, then the runtime follows observed outcomes without further model calls between probes. The first selection policy favors hypothesis separation per estimated execution second. Both the orchestrator and the issue analyzer, which does most editing and testing, can request validation, and the runtime holds back one unvalidated submit per episode so the final candidate is measured. Paired experiments will determine whether this reduces GPU energy while preserving repair accuracy.

## Requirements

**User stories**:

- As a researcher, you can distinguish the effects of validation tooling, hypothesis prompting, executable graphs, and probe selection.
- As a repairing agent, you receive measured diagnostic evidence while retaining control of the candidate patch.
- As a reviewer, you can reconstruct each intervention and account for its overhead.

**Acceptance criteria**:

- **AC-1**: FALCON and its component arms have new registry keys. The primary control is the unchanged `boad_librarian_caveman` method, run fresh. All arms use the same model, sampling settings, serving fingerprint, task instruction, and episode limits. Thrift and Reprise are disabled in the new arms.
- **AC-2**: Only a completed, recognized failed validation after a change to candidate source can trigger diagnosis. At most two rounds are attempted per episode, each for a distinct source fingerprint. Initial reproduction, repeated validation of the same source, timeouts, setup errors, and unknown results do not trigger rounds.
- **AC-3**: The existing issue analyzer has a bounded diagnostic mode. Librarian remains a code locator. Graph production, hypothesis prompting, and probe execution are separately logged; all diagnostic model calls use the existing measured call path.
- **AC-4**: A graph explicitly contains hypotheses, predicted probe outcomes, dependencies, outcome branches, and an unknown outcome. It passes deterministic structural validation before execution. Its traversal makes no model calls between probes.
- **AC-5**: Capture candidate state before validation. Validation, reproduction, and each probe run in separate disposable sibling containers derived from that state. Their writes never enter the candidate patch. Setup and command share one shell. The runtime checks reproduction equivalence and refuses unsupported state capture. Cleanup terminates descendants and reconciles late Docker resources after success, rejection, timeout, cancellation, and partial setup.
- **AC-6**: Malformed graphs, stale dependencies, ambiguous observations, contradictory predictions, exhausted limits, and recoverable infrastructure errors produce evidence records and return to ordinary repair. Unresolved execution or cleanup instead ends the episode and quarantines its worker. Neither path establishes correctness, silently submits a patch, or resets existing episode deadlines.
- **AC-7**: Round, hypothesis, probe, and execution records are episode scoped and serialized with the episode. Results retain provenance, observed output, branch decisions, costs, and terminal reasons. No diagnostic knowledge learned during a run crosses into another task.
- **AC-8**: Fixed order and separation per estimated execution second are independently selectable policies over the same graph format and limits. The selected heuristic is deterministic and states where every cost estimate comes from. Its comparison is labeled ranking plus abstention, because only it stops on zero separation. It is never described as predicted downstream energy savings.
- **AC-9**: New telemetry records a full episode GPU window for candidate and control, with serving instance and physical GPU continuity and quiescent execution at its boundaries, plus existing call energy, diagnostic timings, model usage, failed validations, and coverage. Missing energy remains missing. CPU or host energy is reported only when measured.
- **AC-10**: Development ablations use tasks disjoint from all 500 Verified task IDs, split into 10 calibration tasks and 30 scored tasks. Formal protocols freeze code, configuration, calibration, dataset revisions, task and model sources, image digests, seeds, and serving metadata. Hidden benchmark tests, gold patches, and evaluator results are unavailable to diagnosis.
- **AC-11**: A 100 task paired screening pilot precedes a conditional 500 task comparison that reuses those exact 100 task pairs once and adds the other 400. The candidate must have no lower observed resolve count, save at least 10 percent in mean full episode GPU joules, and have a paired 95 percent energy interval above zero. A confirmatory accuracy claim additionally requires a predefined lower bound on the paired resolve difference strictly above minus 0.02. Screening and inference are interpreted under the fixed two stage protocol, without a conditional coverage claim.
- **AC-12**: Verification covers actual Docker isolation and cleanup as well as deterministic graph and policy behavior. Failed empirical gates remain failed or inconclusive results; implementation completion alone cannot mark the research feature successful.
- **AC-13**: In every new arm, the orchestrator and the ordinary issue analyzer can call `validate_patch`; the diagnostic mode of the issue analyzer cannot. Evidence returns to the calling role. When the orchestrator calls `submit` while the repair fingerprint differs from the initial source and no completed validation exists for the current fingerprint, the runtime withholds that submit at most once per episode and returns a fixed reminder; any later submit ends the run normally. Validation calls by role and every gate decision are logged.

## Decision

**Chosen option**: bounded executable diagnosis using the existing issue analyzer, with disposable container execution and a transparent probe policy.

Build an independent FALCON runner beside the BOAD Librarian runner. Reuse the current SDK 0.20.0 tool, delegation, and telemetry abstractions. Do not migrate SDKs, change model providers, add a separate inference model, or modify vendored code for this feature.

**Implementation skills**: `openai-agents-sdk` (`laguagu/claude-code-nextjs-skills`, `.agents/skills/openai-agents-sdk/`) and `openhands-sdk` (`OpenHands/extensions`, `.agents/skills/openhands-sdk/`). The latter supplies context for existing tool semantics; this design uses the repository adapters rather than introducing a new OpenHands conversation engine.

## Rationale

Reasoning, alternatives, source comparisons, and recorded user choices are in [rationale.md](rationale.md).

## Feature design

### Integration and method boundaries

Recommended new module boundaries are `mas/falcon.py` for wiring, `runtime/falcon.py` for graph validation and traversal, and `execution/falcon_sandbox.py` for disposable execution. Use the existing imports, call log, registry, and exception conventions. These names are implementation recommendations, not a requirement to refactor shared runners.

| Registry key | Behavior | Use |
| --- | --- | --- |
| `boad_librarian_caveman` | Existing method and prompts | Primary formal control |
| `falcon_validation` | Caveman Librarian plus the validation interface and its instructions, no diagnosis | Development control for interface effects |
| `falcon_prose` | Validation interface plus prose hypotheses from diagnostic issue analysis | Development prompting comparison |
| `falcon_graph` | Same diagnostic schema, fixed probe order | Development execution comparison |
| `falcon` | Same schema, separation versus cost selection | Frozen candidate |

All new keys force Caveman on and ledger and Thrift off. All new arms share validation instructions, the same trigger and round allowance, and the same submit gate. Every new arm gives `validate_patch` to the orchestrator and to the ordinary (non diagnostic) issue analyzer, with the same instruction block in both prompts. The prose arm uses the diagnostic context and call allowance but returns explanations and suggested probes as text for the calling role to use through ordinary tools. Differences in schema and generated content are recorded rather than claimed to be identical model outputs. A paired development analysis attributes the whole method to the original control, then attributes components through the successive new arms.

Run one invocation at a time per serving URL, including diagnostic analysis. All new arm ordinary workspace tools, read provenance capture, validation, snapshot capture, and diagnosis use one episode scheduling lock. No probe overlaps another model request or candidate workspace mutation. This lock is not held recursively when invoking the diagnostic model; its containing validation operation owns the serialized episode slot. When the issue analyzer is the caller, its own model invocation waits for the tool result while the diagnostic invocation runs, so one model request at a time still holds. The lock is held per tool call and released when that call returns; no wrapped tool runs inside another, the submit gate holds the lock only for its workspace read and decision, and the diagnostic invocation never acquires it. The round allowance, reserved fingerprints, and limits are shared by the whole episode regardless of the calling role, and a round runs synchronously inside the triggering tool call. Unsupported or unresolved background activity makes capture ineligible. No new service, public endpoint path, credentials, or database is required; existing energy endpoint responses gain additive identity metadata before the protocol is frozen.

### Confirmed data model and persistence

Use versioned JSON objects with `schema_version=1`. Validate types and referential constraints in Python. Existing episode artifacts are the persistence layer; there is no database migration. Runtime mutation is serialized under an episode lock, and logs are written in execution order.

| Record | Required fields | Nullable fields and relations |
| --- | --- | --- |
| Validation event | `validation_id`, episode and parent tool IDs, `caller_role` (`orchestrator` or `issue_analyzer`), `invocation_agent_id`, command, setup command, validation kind, repair fingerprint, wider freshness digests, prevalidation snapshot ID, resource operation IDs, status, output, exit status when available, elapsed seconds | Snapshot is null if capture failed; failure marker is required for generic reproduction, absent for recognized test runner adapters; error reason may be null |
| Diagnostic round | `round_id`, `validation_id`, source and filesystem fingerprints, state, policy ID and calibration digest, limits, ordered graph, context digest, timestamps | Graph may be null when generation fails; terminal reason is null until terminal; owns hypotheses and probes |
| Hypothesis | Round scoped unique ID, explanation, per probe predicted outcome label or `unknown`, evidence references | Evidence references may be empty; support status is derived from predictions and results |
| Probe | Round scoped unique ID, command, setup command inherited from validation, instrumentation list, dependency paths, host computed dependency manifest, outcome label declarations, branches, cost family | Manifest is attached after graph validation; a branch contains zero or more next probe IDs; instrumentation may be empty |
| Submit gate decision | `gate_id` (runtime assigned, episode scoped counter), episode and orchestrator tool IDs, repair fingerprint, decision (`withheld`, `allowed`, or `skipped`), reason from the gate table, `matched_validation_id`, remaining episode seconds, timestamp | Fingerprint is null when the workspace read failed; `matched_validation_id` is set only for reason `validated`; at most one `withheld` per episode |
| Probe result | Unique execution ID, round and probe IDs, snapshot and dependency digests, status, duration, output and digest, truncation flag, exit status when available, observation and matched branch when available | Observation and branch are null for rejected, blocked, or inconclusive execution; error reason may be null |

Persist these under an additive `falcon` episode metadata object, with tool observation references to the relevant validation or round. Its coverage block counts validations by `caller_role` and status, and gate decisions by decision and reason. Preserve existing fields and meanings. Full stdout and stderr are stored up to the frozen artifact byte limit; the digest and truncation flag cover the full streamed bytes. Persist each traversal step's incoming frontier, surviving hypotheses, candidate scores and estimate sources, selected node, outgoing frontier, and reason. The model sees only a bounded evidence card. A replay helper reads persisted graphs and results and recomputes decisions without contacting a model or Docker. Persist a resource ledger with reserved names, Docker operation IDs, labels, acknowledgments, cleanup outcomes, and quarantine reason when applicable.

Graph, hypothesis, probe, and result IDs are unique within their owning episode and round. The runtime assigns IDs for validations, rounds, and executions; the model supplies hypothesis and probe IDs, checked for uniqueness. A validation event belongs to one episode. A round references one validation. Each hypothesis and probe belongs to one round. Each result references exactly one round and probe. A retry has a new execution ID, never an overwritten result.

Keep the artifacts for the same retention period and destination as their episode logs. Fixed development calibration is a versioned study input, not memory accumulated across evaluation episodes. Retrying a failed whole episode creates a separate artifact and records the original failure.

### Candidate identity and validation interface

Do not use `DockerExecutor.get_patch()` to identify changes: it stages files and excludes some content. Retain a canonical manifest and initial file bytes in a host owned episode artifact at the start of the run, inside the measured window. Enumerate tracked and untracked repository files, excluding `.git`, ignored files, and the reserved `.falcon` scratch directory. Include symlink targets without following them. Hash relative paths, modes, targets, and bytes in canonical order. Reject escaping symlinks in declared dependencies.

Maintain two separate identities. The **repair fingerprint** hashes only the source classifier's files and determines whether a repair differs from the initial source or a previously reserved round. The **freshness manifest** covers the wider enumerated workspace, including tests, and supplies read and dependency checks. The initial source classifier excludes any path component named `test`, `tests`, or `testing`, basenames matching `test_*`, `*_test.py`, or `conftest.py`, and reserved scratch artifacts. It includes remaining repository files rather than only Python extensions. Freeze the classifier and reserved paths. Test or recognized scratch artifact changes alone cannot enable another round. This classification is an explicit approximation of repair identity, not an inference about an edit's intent.

Build the diagnostic diff from current file bytes versus the retained initial bytes, independent of HEAD or index state. Render text changes as unified diffs with three context lines, including additions and deletions; render binary or undecodable changes as path, mode, and before and after digest summaries. This covers committed, staged, unstaged, and untracked changes without staging or writing the repository. Apply the stated context byte cap after computing the complete change manifest and retain its digest and omitted paths.

The separate filesystem snapshot digest covers the captured image ID and canonical inspect metadata. Capture this state before validation. Repair identity and wider freshness must match both before and after capture and when evidence is returned; otherwise invalidate the operation. Validation's writable layer is never part of the snapshot used for reproduction or probes.

`validate_patch(command: str, kind: str, setup_command: str = "", failure_marker: str | None = None)` captures current candidate state, then executes purpose tagged validation in a disposable sibling container at the fixed repository root. It does not execute setup or validation in the live candidate container and does not inherit tmux state. Run setup and command in one nonlogin Bash process: source a separately transported setup script, capture its status, and only on success source the command script in that same process. This preserves exports, cwd, and environment activation without interpolating scripts into host shell code. The fixed repository root is the shell's initial cwd; setup may change it, and replay uses the same scripts. No setup command, credentials, or inherited shell environment is guessed.

The validation operation has its own bounded budget and resource ledger. A successful, blocked, unknown, or ineligible validation removes its container and temporary image before returning. For an eligible failed validation, remove the validation container, retain only its immutable prevalidation image during the diagnostic round, and remove that image on round completion. Every new arm pays for the same capture and validation mechanism, including `falcon_validation`. Capture failures return blocked validation and consume no diagnostic round; they still count in measured episode cost.

Use these initial adapters:

- `pytest`: require a recognized pytest failure summary and exit status 1. Collection errors, no tests, interruption, usage errors, and internal errors are blocked or unknown, not failed repairs.
- `unittest`: require a recognized completed test summary and failing result. Import failures or absent summaries are unknown unless they are explicitly reported as completed test errors by the adapter.
- `reproduction`: require a nonempty declared literal failure marker, its presence in observed output, and a nonzero completed exit status other than 126 or 127. This is a declared reproduction signal, not an independent correctness oracle.

An unrecognized `kind` is rejected. Missing commands, setup failure, timeout, cancellation, and resource failures have distinct statuses. Signals, including shell exits of 128 plus a signal number, are blocked rather than completed test failures. Unrecognized output is `unknown`. Output used for classification is streamed before model facing truncation; oversized evidence without a complete required summary is unknown. Changes to classified source by setup or validation inside the disposable container invalidate that event as a stable trigger. Changes to the live candidate's wider manifest invalidate the capture and evidence. Reproduction follows these same adapter rules, including absent summaries and timeout or signal handling.

All new arms instruct the orchestrator and the ordinary issue analyzer to use this tool for candidate validation, before reporting or submitting a change and again after further source changes. The instructions state that only `validate_patch` counts as validation, that committed changes are still candidate changes, and that `kind="reproduction"` applies when no test runner is installed. They are one frozen, role neutral block ("before reporting or submitting a change") appended to both system prompts before the Caveman overlay; the orchestrator's copy adds one sentence saying an unvalidated submit may be returned once with a reminder. Both block digests are recorded in study manifests. Each role gets its own `validate_patch` instance, so `caller_role` is fixed at construction; `invocation_agent_id` comes from the agent registry's current agent ID, and the parent tool ID is the tool call ID of that `validate_patch` call. When the issue analyzer validates, the orchestrator learns the outcome only through the analyzer's free text report; this is an accepted limitation, because the gate keys on the repair fingerprint rather than the outcome and no host written summary is injected. Ordinary bash remains available for setup and exploration, but an ordinary shell failure cannot silently trigger FALCON. Log validation coverage per role and eligible failures so low uptake is visible. Preserve the original control's tools and prompts; the control's issue analyzer prompt and tools stay unchanged. The control runs no gate and no shadow gate: without `validate_patch` it would always report `withheld` for changed source, which carries no information and would add workspace reads to control episodes.

### Submit gate

In every new arm, including `falcon_validation`, the orchestrator's `submit` goes through a host gate; the control keeps its plain stop on `submit`. The runner replaces only the new arm orchestrator's `stop_at_tool_names` behavior with an SDK tool use behavior function: the run ends on `submit` unless that call's result is exactly the frozen reminder, in which case the run continues. The withheld call counts as an ordinary orchestrator turn and logged tool call; two submits around one reminder cannot form a stuck loop. The issue analyzer's `submit_subagent` is never gated.

On every orchestrator `submit` call the gate writes one decision record, evaluating in this order and stopping at the first match:

| Order | Condition | Decision | Reason |
| --- | --- | --- | --- |
| 1 | A submit was already withheld in this episode | `allowed` | `already_reminded` |
| 2 | Workspace read under the episode lock fails | `skipped` | `read_failed` |
| 3 | Current repair fingerprint equals the initial fingerprint | `allowed` | `unchanged_from_initial` |
| 4 | A validation event with status `completed` (any kind, any verdict) has `repair_fingerprint` equal to the current fingerprint | `allowed` | `validated`, with `matched_validation_id` |
| 5 | Remaining episode time is less than snapshot capture plus one setup script plus two cleanup reserves (60 + 30 + 2 × 15 = 120 seconds by default) | `skipped` | `insufficient_time` |
| 6 | Otherwise | `withheld` | `unvalidated_change` |

Invalidated, blocked, timed out, unknown, and rejected validations never satisfy condition 4 because their status is not `completed`. A source reverted to the initial bytes matches condition 3. A validation started after the reminder and then cut short by the deadline is recorded with its own status, typically `timeout`. The gate never resets deadlines, never validates on the model's behalf, and adds at most one orchestrator turn per episode.

The reminder is a literal constant `SUBMIT_REMINDER` in `runtime/falcon.py`, and its digest is recorded in study manifests: "Submit withheld once: the current source has changed and has not been validated with `validate_patch`. Call `validate_patch` on it now, then submit again. Your next submit will be accepted."

### Round lifecycle and diagnostic context

Validation transitions are `capturing → validating → classified → resources_released` or a recorded failure state. Capture always precedes validation. For an eligible failed result, retain the immutable image and transition the diagnostic round through `eligible → generating → graph_validated → reproduction_checked → probing → completed`. Terminal alternatives are `declined`, `inconclusive`, `blocked`, `invalidated`, `budget_exhausted`, and `cancelled`. Terminal status includes a reason and cleanup outcome. The prose arm ends after `generating` with a recorded prose result, then releases its image. Image capture and original validation are costs of the validation operation, not work repeated within the round.

When validation becomes eligible, reserve a round number before invoking the analyzer. Generation failure, declined diagnosis, rejected graphs, and unsuccessful sandbox preparation still consume that round allowance. A repeated source fingerprint never reserves another round. Ineligible validations consume none. Reserve the second round only after a different source fingerprint has failed validation. Ordinary repair continues after every terminal diagnostic state unless the unchanged episode deadline or existing abort policy ends the run.

Provide the diagnostic issue analyzer with the issue statement, nonmutating baseline diff and repair fingerprint, exact validation setup and command, failure output, and known source locations with verbatim spans already present in the episode. Context is assembled from the caller's logged observations, not evaluator metadata. For new arm editor views, Librarian pointer views, and structured file reads, host tool wrappers attach path, line range, complete file digest, and observation ID at the time of the serialized read. Unstructured shell output without this provenance is not a verified code span. Recheck each span's digest against the retained prevalidation snapshot, select the latest matching observation per span, and omit stale or unverified spans. When the context cap is reached, retain issue and validation facts first, then the diff, then newest verified spans; record every omission. If necessary context is absent, the analyzer returns `decline` rather than inventing file contents.

Use one measured model request per round to produce either prose, a graph through `submit_diagnostic_graph(graph_json: str)`, or a decline. This mode has no live edit or execution tools, including `validate_patch`, and does not make a second model request to repair malformed JSON. It reuses the existing issue analyzer role under a diagnostic invocation ID. Normal issue analysis and persistent Librarian search continue unchanged in the new arms outside this diagnostic mode.

Do not enable provider specific JSON mode as a prerequisite. Reuse SDK 0.20.0 function tools and the current provider adapter, then validate the submitted JSON independently. SDK schema acceptance never substitutes for graph or path validation.

### Graph contract and execution

The graph has a root candidate list, two or three hypotheses, and up to six probe nodes. Each node declares a finite set of outcome labels and per outcome candidate lists. Every node also has an `unknown` terminal branch. References must exist, every reachable path must be acyclic, and no path may execute the same probe twice. Initially the frontier is the root candidate list. After an observed known label, its branch's candidate list replaces the frontier entirely; unselected siblings are not implicitly retained. Preserve declared node order for tie breaks. Reject references that would revisit an executed probe. An empty new frontier ends traversal. All transitions are local to the current graph and logged for replay.

A probe command must emit exactly one line beginning `FALCON_OBSERVATION=` followed by a JSON object with a string `value` from that probe's declared labels and an `evidence` string. Instrumentation is a bounded list of `create_file` or exact `replace_text` operations with repository relative paths. Runtime applies it only to a disposable clone and refuses nonexistent replacement targets, nonunique replacements, path traversal, and escaping symlinks. All other command output is evidence, not an instruction to the host controller.

The model declares dependency paths, not trusted file hashes. The host derives their expected modes, targets, and byte digests from the immutable prevalidation snapshot. Every instrumentation target is an implicit dependency; a created file requires expected absence. Recheck dependencies on a fresh clone before setup and again after setup, before applying instrumentation. A mismatch, missing dependency, or unsupported path ends the round inconclusively; it does not silently discard that candidate and favor a different probe. The host records before and expected after hashes for exact instrumentation operations and verifies those operations before executing the command. Probe execution may produce private filesystem side effects, which are discarded with the clone; these are not evidence of external candidate freshness. Model output cannot override the host's expected hashes.

Success requires completed process exit status 0, a valid marker, and matching dependency manifests. A missing marker, multiple markers, unexpected label, nonzero exit, timeout, or uncertain freshness follows the unknown branch and ends the round inconclusively. Unknown results never remove hypotheses. A declared label filters hypotheses only relative to their supplied predictions; preserve hypotheses whose prediction was `unknown`. If none remain, reopen the explanation set and return inconclusive. If one remains, return it as favored under the observed predictions, never proven correct. If several remain and there are reachable candidates, select the next probe. Otherwise return remaining explanations and evidence as inconclusive.

Each execution uses a fresh clone of the same round snapshot, including a fresh writable container layer and private temporary storage. Earlier probe instrumentation and filesystem side effects are never inherited. Later probes can depend on earlier observed labels through graph branches, but cannot depend on another probe's filesystem mutations or background processes. This restriction makes outcomes and costs independently inspectable.

Evidence cards contain the favored or remaining explanation IDs and their explanation text, actual observations and bounded output excerpts, validation and probe result references, repair and snapshot fingerprints, and terminal reason. Prioritize observed results and remaining explanations within the byte cap and include truncation notices and artifact references. IDs alone are insufficient. Cards never contain a success instruction or permission to skip ordinary patch validation. They are returned as part of the triggering validation tool result, so the calling role, orchestrator or issue analyzer, can continue its own repair loop. When the issue analyzer is the caller, the orchestrator sees the evidence only through the analyzer's own report.

### Disposable container boundary

Use the existing Docker daemon and transport configured for the episode. While holding the serialized episode slot, verify that all runtime owned ordinary tool operations have finished and inspect the main container for unsupported background state. Capture its writable filesystem before validation through a temporary image with default commit pausing enabled. A filesystem image is not a process checkpoint. Refuse any mounted task, dependency, or runtime state not included by image capture. The first version requires no state bearing mounts and no active background descendants of ordinary tool commands; the container's original entrypoint and runtime managed idle tmux shells are permitted. Record process ownership when new arm ordinary tools start. If ownership or quiescence cannot be established, decline capture. Do not silently omit a volume or copy arbitrary host mounts.

Run clones without host networking, writable bind mounts, shared volumes, Docker socket, privileges, host PID namespace, or GPU devices. Use `--network none`, `--cap-drop ALL`, `--security-opt no-new-privileges`, and the existing task memory and CPU limits. Inherit image filesystem and image environment; run explicit validation setup in a new shell, after the startup file preamble defined in [0005](0005-validation-environment-parity.md). Give each clone its own temporary directory. Do not copy host environment variables, API keys, or model client credentials into clones.

After a graph is validated and before probing, use a fresh clone of the prevalidation image to replay the exact validation command and explicit setup in the same shell, without instrumentation. Require the same recognized failure status and adapter supplied failure signature as the first isolated validation. For tests this signature is the sorted failing test identifiers and failure categories with volatile durations and addresses removed. For generic reproduction it is the declared literal marker and exit status. Missing summaries, signals, timeouts, or setup failures are blocked or unknown by the same adapters. If a stable signature cannot be extracted, or reproduction passes or changes failure class, decline the round as nonreproducible. This establishes limited observed repeatability, not identical process state or freedom from flakiness.

Destroy the validation and reproduction clones after their individual executions, then create a fresh clone for each selected probe. Reserve unique image names, container names, operation IDs, and episode labels in the host resource ledger before issuing Docker operations. Use an explicit image tag on commit, including when the client is cancelled before receiving an image ID. Track the Docker operation to completion, and reconcile its reserved name and labels before considering cleanup complete. Do not assume that killing a CLI cancels a daemon operation. The capture helper must unpause the main container in its finalizer if capture leaves it paused.

On timeout, cancellation, or a command returning with background descendants, stop and forcibly remove the entire disposable container. This is how validation, reproduction, and probes terminate their process trees. A command leaving descendants is blocked even if its foreground process exited zero. Stop and remove resources using bounded shielded finalization, then verify both that tracked operations have settled and that no labeled resource remains. An unresolved daemon operation, paused source container, live model request, or removal failure ends the episode as an infrastructure failure, records incomplete energy, and quarantines the serving worker and task execution slot. Quarantine prevents any subsequent episode assignment until an operator or verified recovery has reconciled late resources, source pause state, and serving quiescence. Preserve and grade the candidate patch when possible. Do not continue ordinary repair with uncertain execution state, and do not kill or rewrite the main container as an in episode recovery technique.

Recompute both repair and wider freshness manifests before returning evidence. Changed candidate state invalidates all favored explanations. Recoverable graph and sandbox errors with verified cleanup return to ordinary repair; parent cancellation and existing episode abort exceptions propagate after finalization.

### Fixed limits and policy

These are proposed initial engineering defaults, to be reviewed with the whole spec and frozen before measurement:

| Limit | Value |
| --- | --- |
| Diagnostic rounds per episode | 2, user selected |
| Diagnostic generation calls per round | 1, no JSON repair retry |
| Hypotheses per graph | 2 or 3 |
| Probe nodes per graph | 6 |
| Probe executions per round | 3 |
| Graph JSON size | 32 KiB |
| Instrumentation bytes per probe | 32 KiB |
| Model facing context and evidence card | 24 KiB and 8 KiB respectively |
| Stored stdout and stderr per execution | 1 MiB each, with full stream digests |
| Validation operation, including capture, setup, command, and its container cleanup | Existing `runtime.bash_timeout`, additionally bounded by remaining episode time |
| Snapshot capture | 60 seconds, additionally bounded by the validation budget |
| One setup script | 30 seconds, additionally bounded by its owning execution budget |
| Reproduction execution including clone setup and removal | 60 seconds |
| One probe timeout | 60 seconds |
| Diagnostic round after failed validation, including generation, reproduction, probes, and image cleanup | 240 seconds |
| Cleanup reserve within every validation operation and diagnostic round | 15 seconds |
| Submit reminders per episode | 1 |

Every timeout is additionally bounded by the original episode deadline. A validation operation's budget starts on tool entry; its prevalidation capture is not repeated or charged to the later diagnostic round budget. That round's budget starts when an eligible failure reserves a round number. Snapshot capture, setup, and reproduction use the explicit limits above. Model generation uses the remaining round budget minus cleanup reserve. A validation command's deadline is its operation deadline minus cleanup reserve, after capture and setup. A probe execution's 60 seconds include clone creation, setup, instrumentation, command, and removal; setup has its own 30 second sublimit. Do not begin an operation that cannot fit its configured allowance and cleanup reserve in the remaining parent deadline. A slow generation or reproduction may leave no time for a probe. Record all costs and outcomes. Timeouts never reset the parent deadline. If finalization cannot settle inside its reserve, mark cleanup incomplete and quarantine rather than extending reportable execution indefinitely. Generation uses the normal model output ceiling; no Thrift shortening policy or added global decode cap is introduced.

At a reachable candidate frontier, let `S` be the surviving hypotheses. For probe `p`, count pairs in `S` whose declared predictions are different known labels. Define `separation(p)` as this count divided by the number of all pairs in `S`. Unknown predictions contribute no separated pairs. The heuristic score is `separation(p) / max(estimated_seconds(p), 0.001)`. Select the greatest score; break ties by declared node order. If every score is zero, return inconclusive instead of spending a probe. Fixed order selects the first declared reachable node without computing this score, subject to the same limits and validity checks.

Estimate seconds from a frozen development calibration table for `inspection`, `python_reproduction`, and `targeted_test`. Use median end to end clone creation, instrumentation, command, and removal seconds from that family's development executions; count timed out executions at their actual bounded duration. Until a family has five executions, use its conservative cold start estimate of 60 seconds. Store sample counts, development task IDs, measurement boundary, and digest with the table. Never update it during pilot or formal runs. The reproduction check and image capture are mandatory round overhead and are reported separately, not hidden inside a favorable probe score.

The score uses model supplied predicted distinctions and a time cost estimate. It has no calibrated hypothesis probabilities, learned repair value, or prediction of joules saved. The empirical energy gate tests whether this heuristic helps. Fixed order does not perform the zero separation stop, so report this contrast as **ranking plus abstention**, not ranking alone. A flat graph can offer multiple candidates at its root; branching can expose additional frontiers. Do not execute unselected candidates to learn their cost during an evaluation episode.

### API surface and value sourcing

These are local functions and tool calls, not network endpoints. Tool access is restricted to the current episode's orchestrator or diagnostic issue analyzer as indicated.

| Action | Inputs | Output | Access | Important errors |
| --- | --- | --- | --- | --- |
| `validate_patch` | Command, kind, explicit setup, optional reproduction failure marker | Validation ID, prevalidation snapshot, repair fingerprint, observed result, optional diagnostic evidence | Current orchestrator or ordinary issue analyzer, never diagnostic mode | Unsupported state capture, unstable source, blocked validation, unresolved cleanup |
| `gate_submit` | Orchestrator `submit` call, current workspace, validation events, remaining episode time | Withheld with the fixed reminder, or allowed | Host runtime only | Workspace read failure allows the submit and is logged |
| `submit_diagnostic_graph` | Graph JSON or an explicit decline object | Validated graph or rejection reason | Diagnostic issue analyzer | Invalid references, cycles, paths, labels, or limits |
| `capture_validation` | Main container identity, repair and wider manifests, operation deadline | Prevalidation snapshot identity and resource ledger | Host runtime only | Unsupported mounts or processes, capture error, late completion |
| `reproduce_failure` | Retained snapshot, validation event, round deadline | Reproduction result and stable failure signature | Host runtime only | Setup error, changed signature, timeout, cleanup failure |
| `execute_probe` | Round, selected probe, deadline | Versioned probe result | Host runtime only | Timeout, stale source, unknown observation, cleanup failure |
| `analyze_falcon` | Frozen matrix, manifests, matched episode artifacts | Gate decisions, confidence bounds, component and overhead reports | Local researcher | Missing pairs, mismatched fingerprints, invalid telemetry |

| Produced value | Named source |
| --- | --- |
| Episode, role, parent tool and turn identities | Existing agent registry and call log; runtime counters add round, validation, and execution suffixes |
| Candidate source change and distinct failed attempt | Source classifier's repair fingerprint compared with initial source and prior reserved fingerprints; separate wider freshness manifest |
| Command and runtime environment | Explicit `validate_patch` inputs, fixed repository root, and captured image inspect metadata |
| Failure status and stable reproduction signature | Named validation adapter applied to actual exit status and streamed output |
| Diagnostic diff and known code spans | Host retained initial and current bytes; read time path, range, file digest, and observation IDs rechecked against the prevalidation snapshot; never evaluator metadata |
| Hypotheses, graph edges, predictions and instrumentation | Single measured diagnostic model request, checked against this graph contract |
| Snapshot and dependency freshness | Prevalidation image ID, inspect digest, wider manifest, and host computed snapshot dependency hashes before and after setup, then expected instrumentation hashes |
| Probe observation, frontier, evidence, and terminal reason | Isolated process marker and output excerpts, explanation text from validated graph, actual exit status, clock, replacement branch lists, recorded policy scores, and guard checks |
| Selection score and estimated seconds | Pair separation formula above, frozen calibration table and stated cold start estimate |
| Submit gate decision | Repair fingerprint from a host workspace read under the episode lock, compared with the initial fingerprint and completed validation events; the once per episode counter; remaining episode time against the snapshot allowance and cleanup reserves |
| Calling role for validation and evidence | The agent registry role of the invocation that issued the tool call |
| Round remaining time | Minimum of monotonic round deadline and original episode deadline, minus cleanup reserve |
| Full episode GPU energy | Serving `/energy` counters, GPU UUID, serving boot UUID, host boot ID, and monotonic clocks for the exclusive, quiescent episode window |
| Inference energy and output tokens | Existing `LLMCallLog` measured diagnostic and ordinary model calls |
| Official resolve outcome | Evaluator result consumed only by offline analysis after the episode |
| Accuracy and energy uncertainty | Frozen paired task outcomes and joules, with the statistical methods below |
| Worker quarantine and resource recovery | Host reserved operation ledger, labeled Docker resources, source pause state, owned model request tracking, and serving running and waiting request counts |

### Security model and configuration

The local researcher controls dispatch and owns episode artifacts. Only the current episode's orchestrator and ordinary issue analyzer can request candidate validation; only its diagnostic issue analyzer can submit a graph. Graph IDs and file paths cannot select another episode or container. The host runtime resolves container identities from its own episode context and never accepts Docker commands, image names, mounts, or host paths from a graph. Model authored commands run only inside the selected task or probe container under the stated resource boundary. Probe output and repository text remain untrusted evidence. Hidden grading artifacts are mounted nowhere in diagnostic clones.

Use new runner configuration fields `falcon_mode` (`validation`, `prose`, `fixed`, or `ranked`), `falcon_limits`, `falcon_calibration_path`, and `falcon_artifact_dir`. Registry builders force the mode; limits use the table above. A missing calibration path selects the documented cold start estimates and is recorded explicitly. The artifact directory is resolved under the current episode log directory, never a model supplied path. Runner and matrix configuration own these fields; no new secrets or environment variables are required. Study manifests additionally record dataset revision, development exclusions, task lists, source checksums, analysis seed, serving fingerprint, and all derived configuration digests.

### Measurement and experimental protocol

After common model bootstrap and idle sampling, start the full episode GPU counter window before any method specific work: before FALCON's initial manifest capture or the control's first orchestrator request, whichever applies. End it after agent execution, candidate patch collection, and tracked resource cleanup have completed, before official grading. This includes diagnostic inference, all validation image capture and execution, reproduction, tool waits, probes, and removal. Add passive boundary instrumentation to candidate and control without changing the control's tools, prompts, or decisions. Do not double count diagnostic requests by adding their call energy to the enclosing window.

Extend the existing `/energy` response additively with `serving_boot_id` (a UUID generated once when that serving process initializes), `host_boot_id` (the serving host's kernel boot identifier), and ordered `gpu_uuids` read from the same NVML handles as the counters. Keep compatibility fingerprints separate from these continuity identities. Freeze the identity extension, its source checksum, and serving launch artifacts before any scored development or pilot dispatch; do not modify a live formal worker's protocol. Start and end snapshots must have identical nonempty identities, one corresponding counter per GPU, finite readings, and no detected counter decrease or reset. Missing identity invalidates the window even when the compatibility fingerprint matches. Monitor and record counter continuity through intermediate endpoint reads; suspected reset or replacement is an infrastructure event.

Before start and after agent completion or abort, require no owned model request in flight, serving metrics showing zero running and waiting requests, no owned tool process still executing, no unsettled Docker operation, and no temporary FALCON resource remaining. Boundary verification uses the existing metrics endpoint plus the runtime's own request and resource ledger. Finalization may remove the task container after candidate patch collection at episode termination, but never as a technique for resuming repair. If verification cannot finish inside the cleanup reserve, do not release the worker: quarantine it and leave window energy invalid rather than sampling as if execution had ended. Recovery must establish quiescence and a fresh continuity identity baseline before the dispatcher reuses the slot.

The primary gate uses the raw full window counter difference, summed over the dedicated serving GPU. Also report idle subtracted full window energy, the existing sum of clean per call inference joules, raw per call joules, wall time, idle baseline, output and cached input tokens, diagnostic model energy, snapshot and reproduction time, probe counts, validations by calling role, submit reminders withheld, failed validations, eligible failures, triggered rounds, fallback reasons, and isolation cleanup failures. Missing or invalid snapshots invalidate a formal pair; never replace energy with a token estimate or zero. CPU and host work are outside NVML coverage; report measured host energy when available and otherwise state that a system wide energy claim is unsupported.

Use these explicit study sources:

| Study input | Frozen source and rule |
| --- | --- |
| Formal 100 task IDs | Only `matrix.task_id` from `configs/experiments/reprise_100.yaml`, sorted and checked unique |
| Formal 500 task IDs and base settings | `matrix.task_id` and `base` from `configs/experiments/caveman_500.yaml`; require exactly 500 unique IDs and the 100 task list as a subset |
| Model and revision | `Qwen/Qwen3.6-35B-A3B-FP8` and its entry in `scripts/serving/reproduction_lock.json`; model, tokenizer revision, and launch identity must agree with the worker probe |
| Development data | `princeton-nlp/SWE-bench`, split `test`, at a resolved immutable dataset revision |
| Formal data | `princeton-nlp/SWE-bench_Verified`, split `test`, at a resolved immutable dataset revision, matching the frozen full ID manifest |
| Task container image | Resolve each task image to its immutable repository digest and local image ID during preparation; dispatch by digest, verify inspect metadata, and never rely on `:latest` during a study |
| Seeds | Model seed 0; analysis and dispatch order seed 20261202 |

Resolve and record dataset revisions and fingerprints during preparation, then pass those exact revisions through loading and grading. Add an explicit dataset revision constructor argument and matrix plumbing to the benchmark adapter where absent; recording a revision without supplying it to the loader is insufficient. Persist the harness version, task instruction digest, baseline commit, task image digest, source checksums, settings, and serving fingerprint for every pair. Recovered historical task lists are only sources of IDs and base settings; never copy their method keys, completed episode results, or historical measurements into FALCON.

Prepare development tasks by excluding every Verified instance ID and duplicate issue identifier from the development dataset. Sort the remaining IDs, perform image and environment availability checks without policy runs, and freeze the first 40 eligible IDs with the exclusion and availability report. Use the first 10 as calibration and the remaining 30 as scored development comparisons. If 40 cannot be prepared, report a blocked preparation rather than substituting Verified tasks. All images and dataset revisions must be pinned before those tasks are run.

Use only the 10 calibration tasks to debug, fix graph behavior, and collect cost samples. Calibration samples come from fresh `falcon_graph` executions using fixed order and the declared limits. Freeze the final implementation, calibration table, configuration, scored development task list, analysis, and metrics before running the 30 scored tasks. Run all five arms on those 30 tasks with model seed 0. Do not update calibration from scored outcomes. Report no loss, full episode energy, uncertainty, coverage, and overhead for the original control versus the full candidate and for each successive component contrast. Label the last contrast ranking plus abstention. If code or parameters change after inspecting scored results, retain that study as development evidence and do not relabel a rerun as untouched scoring.

Advancement is a recorded rule: after complete valid scored development results and all implementation and isolation checks, the fixed `falcon` candidate must have no observed resolve loss and a point estimate of at least 10 percent mean full episode GPU energy saving against the original control. Development intervals and component contrasts are descriptive; they are not population claims or automatic proof that each component helps. A failed advancement rule stops before pilot and is retained as a negative result. Do not silently substitute the best component arm as the formal candidate. Any subsequent redesign requires a new recorded development protocol.

Before pilot dispatch, freeze final source checksums, all limits, graph schema, path classifier, calibration, full 500 task and 100 task manifests, dataset and image digests, analysis configuration, and paired worker assignments. Formal episodes use only the fresh original control and frozen candidate. Run every pair sequentially on the same physical worker and serving instance with an exclusive lease and a prefix reset before each episode. Shuffle task pairs using dispatch seed 20261202. Balance candidate first versus control first exactly 50 to 50 in the 100 task pilot and 200 to 200 among the additional 400; derive the seeded order and assignments once from the frozen worker roster. A worker replacement requires a recorded compatible reassignment and a fresh complete pair, not treatment specific migration. No policy tuning or favorable episode selection is allowed after pilot results are seen.

For each paired task let `d_i` be candidate resolved minus control resolved. Report both discordant counts. The observed no loss rule is `sum(d_i) >= 0`. Compute a conservative 95 percent lower bound for the population difference by subtracting a one sided 97.5 percent Clopper Pearson upper bound on the loss probability from a one sided 97.5 percent Clopper Pearson lower bound on the gain probability. Under the declared independent paired task sampling model, each count is marginally binomial and the union bound makes this a conservative joint bound without assuming independence between gains and losses. Define the lower bound as zero for zero gains and the upper bound as one if every task is a loss. Compute other bounds by binomial tail inversion with bisection to absolute tolerance `1e-10`. The confirmatory criterion is lower bound strictly greater than `-0.02`. The curated benchmark is not a random repository sample and tasks share repositories, so report this as a model based task level bound alongside exact finite benchmark counts, not a guaranteed claim across all software tasks. A failed bound is inconclusive or worse, never equivalence based on a nonsignificant McNemar test.

Energy saving is `1 - mean(candidate_joules) / mean(control_joules)`. Obtain its paired 95 percent percentile bootstrap interval by resampling task pairs 20,000 times using analysis seed 20261202. The point saving must be at least 0.10 and the lower interval endpoint must exceed zero. Reject nonpositive control means, invalid energy, mixed provenance, and incomplete matrices. Report all episodes, paired differences and medians; no cost outliers are excluded from the gate. Infrastructure recovery follows the existing manifest rules, while agent aborts remain unresolved outcomes with recorded energy.

The 100 task pilot is a screening stage, not a confirmatory accuracy claim. It requires the observed no loss and energy criteria above, all implementation and isolation checks, and reports the statistical accuracy bound. Passing screening can advance to 500 even if the accuracy bound is inconclusive. The 500 task comparison must pass both observed rules and the statistical accuracy criterion to support the scoped accuracy claim. Predeclare this distinction in the manifest. This is necessary because at 100 tasks even zero discordant outcomes gives a conservative lower bound of about minus 3.62 percentage points. At 500 identical outcomes the bound is about minus 0.74 points. More discordance widens uncertainty; 500 tasks are a fixed available evaluation, not a promise of adequate power.

Predeclare that the 500 task analysis reuses each authoritative pilot task pair exactly once and adds only the remaining 400 new task pairs. There is no rerun of the pilot for a preferred result. The pilot and continuation manifests reference one parent protocol digest and identify every authoritative episode by task, arm, seed, artifact checksum, source checksum, and dispatch ID. The analyzer rejects duplicate pairs, unexpected replacement records, altered settings, or mismatched provenance. Infrastructure recovery retains original attempts, logs expended energy separately, and uses a declared full pair replacement after verified recovery; agent failures remain scored outcomes rather than infrastructure reruns.

The fixed two stage success rule is pilot screening passes AND the fixed 500 task gate passes. Under the task model above, intersecting a prespecified fixed sample accuracy rejection with screening does not increase its unconditional false acceptance probability. It does not establish conditional 95 percent interval coverage among studies that advance. Energy bootstrap intervals remain nominal approximate task level intervals, not exact or selection conditional guarantees. Publish screening outcomes even when the study stops. Report the full 500 result and a separately labeled additional 400 task analysis without changing the primary gate after seeing either. Neither is an independent replication of the overlapping pilot. Disclose earlier project use of Verified. No extra seeds, adaptive sample expansions, or retuned reruns are launched to chase an interval.

### Critical test scenarios

| Scenario | Criteria |
| --- | --- |
| Original registry keys, prompts, and tools remain unchanged; study dispatch applies frozen paired order and passive measurement consistently | AC-1, AC-9, AC-10 |
| Initial reproduction fails, a patch fails, same patch fails again, then a distinct patch fails; only two distinct eligible events reserve rounds | AC-2, AC-7 |
| Test collection failure, absent reproduction marker, setup failure, timeout, or source mutation yields no trigger | AC-2, AC-6 |
| Scripted diagnostic model submits a branching graph; runtime follows observed labels with zero intervening model calls | AC-3, AC-4 |
| Cycles, invalid IDs, path traversal, unknown predictions, contradicting observations, and malformed markers produce defined rejection or inconclusive outcomes | AC-4, AC-6 |
| Validation and reproduction start from the same pristine snapshot; setup exports survive to the command; validation and probe writes never enter the candidate | AC-2, AC-5, AC-12 |
| Validation or a probe spawns descendants, capture completes after cancellation, or removal fails; resources are reconciled or the worker is quarantined without resuming repair | AC-5, AC-6, AC-9, AC-12 |
| Mounted or background state, missing setup, absent test summaries, signal exits, changed failure signature, and deadline exhaustion follow the isolation contract | AC-2, AC-5, AC-6, AC-12 |
| Test and scratch artifacts cannot buy a second round; committed and untracked source changes appear in the nonmutating baseline diff; stale code reads are omitted | AC-2, AC-3, AC-7 |
| A branch replaces a frontier with several siblings; host hashes detect dependency changes; evidence includes explanation text and observation excerpts | AC-4, AC-6, AC-7 |
| Same graph and frozen calibration give deterministic scores, choices, tie breaks, abstention, and replay; cold start costs cannot become zero | AC-7, AC-8 |
| Counter snapshots include work outside inference, GPU or boot identities change, or abort leaves work active; invalid energy is rejected and inference is not counted twice | AC-9, AC-11 |
| Calibration overlaps scored development, image or dataset revisions differ, task IDs overlap, or hidden grading data enters context; preparation or analysis fails | AC-10, AC-12 |
| Parent protocol differs, pilot pairs are duplicated or rerun for preference, worker order is altered, or a pair is missing; formal analysis rejects the study | AC-10, AC-11 |
| Known paired counts exercise all gain or loss boundaries and small sample bounds; equal counts with wide uncertainty do not pass confirmatory accuracy | AC-11 |
| A failed energy or accuracy gate produces a retained negative report and cannot complete the research acceptance criteria | AC-11, AC-12 |
| The issue analyzer validates its own edit; a failed validation of a distinct source by the analyzer reserves a round and returns evidence to the analyzer; diagnostic mode exposes no `validate_patch` | AC-2, AC-3, AC-13 |
| Orchestrator submits changed, never validated source: the first submit is withheld with the reminder and the next ends the run; unchanged source, already validated source, insufficient time, a failed workspace read, or `submit_subagent` never withhold | AC-6, AC-13 |
| A subagent commits its edit; the repair fingerprint, round eligibility, and the submit gate still treat it as a candidate change | AC-2, AC-13 |
| Every gate row fires in the stated order with its recorded reason; a reverted source is `unchanged_from_initial`; a completed failing validation counts as `validated`; the withheld result is exactly `SUBMIT_REMINDER` and the run continues, while any other submit result ends it | AC-13 |
| An analyzer validation that triggers diagnosis completes without lock deadlock, never has two model requests in flight, shares the episode round allowance with the orchestrator, and the analyzer has no path to call itself | AC-2, AC-3, AC-13 |

## Build plan

Follow Skateboard delivery: first a complete small diagnostic arm, then evidence and selection. No database or deployment migration is needed.

1. Deliver the validation only arm as a usable whole: source and freshness identities, retained baseline bytes and nonmutating diff, provenance, prevalidation capture, isolated setup and validation, stable adapters, process cleanup, quarantine, versioned records, and deterministic round eligibility. Give `validate_patch` and its instructions to the orchestrator and the ordinary issue analyzer, and add the once per episode submit gate. Add compatible passive full episode energy boundaries and serving continuity fields before study freeze. Verify ordinary repairs and validation run without diagnosis, and confirm validation uptake only on tasks outside the Verified 500; the dataset revision plumbing from step 4 may be pulled forward for this. Satisfies AC-1, AC-2, AC-5, AC-6, AC-7, AC-9, AC-12, AC-13.
2. Deliver one complete diagnostic path: issue analyzer graph submission, strict validation, fresh reproduction of the retained snapshot, one isolated probe, readable evidence return, resource reconciliation, and ordinary repair fallback only after verified cleanup. Register `falcon_graph` with fixed order. Exercise real Docker exports, descendants, and late capture cancellation before widening the graph. Satisfies AC-3, AC-4, AC-5, AC-6, AC-12.
3. Extend bounded branching, replacement frontiers, dependency provenance, and replay; add prose and ranked arms plus the frozen cost table producer. Verify two round limits, freshness, cancellations, ranking and abstention, and no model calls between probes. Satisfies AC-1, AC-2, AC-4, AC-6, AC-7, AC-8, AC-12.
4. Pin datasets and images, prepare the disjoint 10 task calibration and 30 task scored manifests, add dataset revision plumbing, and freeze the five arm development study. Apply the declared advancement rule and retain all negative component findings. Satisfies AC-8, AC-9, AC-10, AC-12.
5. Implement the paired analyzer, fixed confidence methods, immutable episode provenance, worker assignment and balanced order, and pilot reuse plus 400 task continuation. Run only on available dedicated workers under the frozen protocol. Report both screening and final outcomes with the stated inference limits. Satisfies AC-9, AC-10, AC-11, AC-12.

## Consequences

**Positive**: the graph is inspectable, model independent during traversal, and separable from prompt and validation effects. Existing published methods remain usable controls.

**Tradeoffs**: every explicit validation now pays for isolated capture and execution, including successful validations and the validation only comparison arm. Issue analyzer access can raise the number of validations per episode, each paying a snapshot (measured at 3 to 9 seconds with the transplant in spec 0007, which the change time scan should reduce). The submit gate can add one orchestrator turn plus one validation per episode. New arm issue analyzer prompts differ from the control's; the validation only arm measures that interface effect together with the gate. Snapshotting, reproduction, and extra analysis may consume more energy than the repairs they avoid. The first version declines tasks depending on process memory, mounted or unresolved background state, missing setup, or external services. Strict graph bounds may leave useful diagnoses unresolved. Cleanup uncertainty can quarantine a worker and stop an episode, rather than permitting a convenient but invalid fallback.

**Research limits**: graph execution and the selected heuristic may fail to improve either metric. Predicted outcomes can be wrong or fabricated by the model. Passing local probes is not proof of a correct patch. The 2 point margin permits that statistical tolerance and does not establish zero population regression. Measured GPU savings alone do not establish lower total system energy.

## Follow-up

- If validation uptake stays low on calibration tasks after this amendment, return to `/architect`; do not tune prompts on Verified tasks.
- A learned predictor of downstream repair savings is outside this first experiment. Consider it only after graph execution and measured overhead justify a new decision.
- Cross task diagnostic memory, model mixtures, and changes to existing Librarian responsibilities are outside this spec.
- If the fixed comparison cannot establish the accuracy margin, report it as inconclusive and design any additional study separately.
