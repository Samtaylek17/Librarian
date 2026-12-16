# 0009. Development task selection and the prose arm contract

**Date**: 2026-12-15
**Updated**: 2026-12-15, after an independent cross check: gold check mechanics, digest pinning, dataset snapshot file, hash ordering, the move loop, the card layout, and the check log; 2026-12-16, AC-64: only a missing image is `image_unavailable`, and host trouble before the harness stops preparation instead of being logged (after a cross check)
**Parent**: [0004 FALCON executable diagnosis](index.md)

## Summary

This spec settles two things that decide whether the development study measures what it claims. First, the 40 development tasks are drawn from SWE-bench tasks outside Verified in proportion to Verified's mix of repositories, in a fixed order set by a seeded hash, and each task must pass its own tests with the reference fix (the gold patch) in the same image the agents use. The old rule (sort the IDs, take the first 40) would have picked 40 astropy tasks. Second, the prose arm now asks the model for exactly the same graph as the graph arms and shows it to the agent as text without running anything, so the only difference between prose and graph is whether the host runs the experiments.

## Context

Spec 0004 sets a development study before any Verified run: 10 calibration tasks and 30 scored tasks, disjoint from the 500 Verified tasks, from `princeton-nlp/SWE-bench` split `test`. Its rule was to sort the remaining IDs and freeze the first 40 that pass availability checks. Checked on 2026-12-15, 1,794 tasks remain after removing Verified, and the first 40 in sorted order are all `astropy__astropy`. Verified itself is 231 django tasks of 500 (46%) and 22 astropy (4%). A study on one repository would calibrate probe costs on astropy test timings, decide the advancement rule on one codebase, and focus all debugging there, then run on a django heavy set. Paired arms stay fair to each other, but the development result would predict the Verified result poorly.

Tasks outside Verified also include ones that Verified's human review rejected or never reviewed: vague issues, tests that do not match the issue, and environments that fail. Such a task is unsolvable for every arm and wastes the episode. Eight tasks outside Verified have exactly the same problem text as a Verified task (after collapsing whitespace), so a check on IDs alone would let the same issue into both sets.

The prose arm exists to separate hypothesis prompting from executable probes in the paired attribution chain (control, validation, prose, graph, ranked). The step 3 build gave it a free text prompt with no length bound. Output tokens cost about 967 mJ each, around 30 times uncached input, so a prompt that invites a different amount of writing changes energy for reasons that have nothing to do with execution. The prose versus graph contrast is only interpretable if the model is asked for the same output in both.

This spec updates the 0004 *Measurement and experimental protocol* development task paragraph, the `falcon_prose` row in *Integration and method boundaries*, and the prose lines of *Round lifecycle and diagnostic context*. Everything else in 0004 stands.

## Requirements

**User stories**:
- As a researcher, you can trust that development results come from tasks shaped like Verified, so the advancement rule is a fair preview of the pilot.
- As a researcher, you can read the prose versus graph contrast as the effect of host execution alone.
- As a reviewer, you can rerun preparation and get the same task lists, with every exclusion and skip explained.

**Acceptance criteria**:

*Prose arm contract*
- **AC-56**: `falcon_prose` uses the graph arms' diagnostic system prompt (same text, same `issue_analyzer_diagnostic` digest), the same `submit_diagnostic_graph` tool, one measured request per round, and the same `parse_submission` checks, including the observation marker drop rule. A rejected graph ends the round `blocked (graph_rejected)`, a decline ends it `declined (model_declined)`, and a graph with no observable probes ends it `blocked (no_observable_probes)`, exactly as in the graph arms. A graph with a bad dependency path is rejected here too, on purpose, so both arms lose the same rounds. The agent is built with the same tool, stop rule, and one turn limit; no prose specific branch remains in generation.
- **AC-57**: An accepted prose graph is never run. The round makes no reproduction, no probe, and no clone. The round passes through `graph_validated` like the graph arms, then runs the freshness check, then ends `completed (prose_returned)`, or `invalidated (candidate_changed)` when the candidate changed. The round ends only after the check.
- **AC-58**: The prose card, built by a new `prose_card` function, has four parts in this order. (1) The graph arm card's header: round, validation, outcome, dropped probes line, repair fingerprint, snapshot. (2) Every hypothesis: `- <id>: <explanation>`. (3) One line per probe of the effective graph, in declared order: `- probe <id> [<cost_family>] labels=<a|b|...> command: <command>`, then `  expects: <hypothesis id>=<label>, ...` for every hypothesis. (4) Script text last: for each probe with instrumentation, `  <op> <path>:` followed by the full `content` (create_file) or `old` and `new` (replace_text), indented. It ends with `note: the host ran none of these probes; they do not show that any patch is correct.` and the artifact path to `<round>_submission.json`. Over the 8 KiB cap, part (4) is cut first, from its end, then (3), never the header or the note, and the existing notice `[evidence truncated; full records in the artifact]` is added; a cut never splits a UTF-8 character. It contains no success instruction. The `prose` parameter added to `evidence_card` in step 3 is removed.
- **AC-59**: A prose round record has `graph`, `dropped_probes`, `pruned_graph`, and `dependency_manifests` filled as in the graph arms, `reproduction` null, `probe_results` empty, and `prose` set to `{card_bytes, truncated}`: `card_bytes` is the size of the card returned, and `truncated` is true when the notice was added. Records stay at schema 9. Coverage counts truncated prose cards.
- **AC-60**: The step 3 free text prompt (`DIAGNOSTIC_PROSE_SYSTEM`, `DIAGNOSTIC_PROSE_INPUT`, the `DECLINE:` reply rule) is removed, with its tests.

*Development task selection*
- **AC-61**: Preparation excludes every Verified instance ID and every task whose normalized `problem_statement` (`" ".join(text.split())`, no case or Unicode folding) equals a Verified task's. When two remaining tasks share a normalized problem text, only the first in hash order (AC-63) stays. All three exclusion lists are in the manifest.
- **AC-62**: Quotas follow Verified's repository shares by largest remainder, computed separately for the 10 calibration and the 30 scored tasks. Ties in remainder go to the repository with more Verified tasks, then by name. At the Verified revision checked on 2026-12-15 this gives calibration: django 5, sympy 2, sphinx 1, matplotlib 1, scikit-learn 1; scored: django 14, sympy 5, sphinx 3, matplotlib 2, scikit-learn 2, xarray 1, astropy 1, pytest 1, pylint 1.
- **AC-63**: After exclusions, each repository's whole remaining pool is ordered by `sha256(f"20261202:{instance_id}")` hex digest, ascending. Calibration is filled completely first, from the start of each repository's order; scored then continues from where calibration stopped in that order. The two sets never share an ID.
- **AC-64**: A task is available only if the installed SWE-bench harness (`swebench` from pip, the version in the manifest), run with the gold patch on the same image the episodes use, reports it resolved. Before each check attempt, preparation reads the free space under Docker's root directory (`docker info` `DockerRootDir`); under 20 GB, it stops (below). It then runs `docker pull swebench/sweb.eval.x86_64.<id>:latest` with its own 1,800 second limit. A pull whose stderr contains `manifest unknown`, `repository does not exist`, `pull access denied`, or `no matching manifest` (case ignored substring) means the image does not exist for this host: the task is `image_unavailable`, final, with `image_digest` null, and nothing is ever built locally. After a successful pull, the digest is the `swebench/` entry of `docker inspect` `RepoDigests`. Any other failure before the harness runs (a pull that fails with no marker, a pull timeout, a failed inspect or no `swebench/` digest, or too little disk) is host trouble, not a property of the task: preparation stops and exits nonzero with the reason, writes no check log line for that attempt, and the next run checks the task again. Preparation then runs `swebench.harness.run_evaluation` the way `SWEBenchEvaluator.evaluate()` does, with a predictions file holding the gold patch, `--dataset_name` set to the pinned snapshot file (AC-66), `--namespace swebench`, `--force_rebuild False`, run ID `falcon_dev_gold_<id>_<attempt>`, a 900 second test timeout, and its own 1,800 second limit, and reads `resolved` through `_find_per_instance_report`. A report with `resolved` true is `passed`; a report with `resolved` false is `gold_failed`; a harness timeout, a missing report, or a Docker error while the harness runs is `harness_error`, retried once, then skipped. Every checked task's outcome, image, and digest are recorded; each logged reason keeps its last 500 characters. The gold patch text exists only in a temporary predictions file deleted after the check; it never enters the manifest, a prompt, or an agent container. Preparation runs only on x86_64 hosts and refuses others.
- **AC-65**: When a repository's order runs out before its quota in the current set is filled, each unfilled slot moves, one at a time, to the repository that still has untried candidates and the largest remaining share for that set (exact Verified share times set size, minus the tasks it already holds in that set, moves included); ties go to more Verified tasks, then name. A repository with a zero quota can receive a slot only when it has candidates. Every move is recorded. When the pool cannot fill 40, preparation writes `<out>.blocked.json` (same fields, incomplete lists, may be overwritten) and no manifest, and Verified tasks are never substituted.
- **AC-66**: Preparation resolves each dataset's current revision with `HfApi().dataset_info(name).sha` and stops if the hub cannot be reached. It loads both datasets at those revisions and writes the development dataset's records to `configs/experiments/falcon/swe_bench_test_<revision>.json`, the snapshot file every later load and harness run uses. The manifest `configs/experiments/falcon/dev_tasks.json` is written once, with a digest over every field except `created_at`, and preparation refuses to overwrite it. It records both revisions, the snapshot file and its sha256, the harness version (`importlib.metadata.version("swebench")`), `sys.version`, and the host architecture. Every check outcome is appended to `<out>.checks.jsonl` as it happens; a rerun reuses that log instead of checking again, so an interrupted preparation resumes. Log entries are reused exactly as recorded, whatever version of these rules wrote them. Given the same revisions and the same check log, preparation produces the same two lists.
- **AC-67**: `scripts/run.py run --benchmark-dataset <snapshot file> --image-digest <sha256:...> --task-id <id>` runs any manifest task: the adapter loads samples from the snapshot file, starts the container from `swebench/sweb.eval.x86_64.<id>@<digest>` instead of `:latest`, and passes the same snapshot file to the harness in `evaluate()`. The gold patch the adapter keeps in each sample's `metadata["patch"]` never reaches an agent (true today for every method; checked, not changed).

## Options considered

### Prose format

**Option 1: Same graph JSON, not run.** The prose arm sends the graph prompt and tool unchanged, and the host renders the accepted graph as text. Pros: model output is matched by construction, so prose versus graph isolates execution; no second prompt to freeze or tune. Cons: the caller reads a structured probe list rather than an explanation written for it, and validation versus prose now measures "hypotheses plus a written experiment plan", not hypotheses alone.

**Option 2: Free text with a matched cap.** Plain text explanations and probes, capped at the graph's 32 KiB. Pros: natural to read. Cons: a matched cap bounds the worst case but not the typical length or content, so the contrast still mixes writing differences with execution; the prompt needs its own freezing and wording decisions.

**Option 3: Free text, uncapped (the step 3 build).** Pros: already built. Cons: no bound at all on the arm's main energy driver.

### Task spread

**Option 1: Proportional for both sets.** Pros: cost medians and the advancement decision reflect the mix the formal run sees. Cons: calibration covers only 5 repositories, so debugging never sees xarray, astropy, pytest, or pylint before scoring.

**Option 2: Calibration one per repository, scored proportional.** Pros: debugging breadth. Cons: the calibration table, which the ranked arm uses in formal runs, would over weight small repositories.

**Option 3: Equal per repository.** Pros: broad coverage. Cons: django, 46% of Verified, gets about 8% of the weight.

### Availability

**Option 1: Gold patch must pass in the episode image.** Pros: removes tasks no arm can solve, which are common outside Verified. Cons: one harness run per checked task during preparation.

**Option 2: Image builds and the environment starts (the old rule).** Pros: cheap. Cons: unsolvable tasks stay in, adding noise to a 30 task comparison.

## Decision

**Chosen**: prose Option 1, task spread Option 1, availability Option 1, with duplicates found by matching problem text, a seeded hash order per repository, and slots moving to the largest remaining share when a repository runs out.

## Rationale

The development study exists to decide whether `falcon` advances to the pilot, and its ablation chain exists to say which component did the work. Both only mean something if the development tasks look like Verified and each contrast changes one thing. Proportional quotas by largest remainder are the standard way to turn shares into whole counts with the smallest rounding error (basis: largest remainder apportionment, stratified sampling). Computing them per set keeps the calibration table weighted like the formal run, which matters because the ranked arm reads that table during the pilot (basis: spec 0004, *Fixed limits and policy*). The cost is that calibration debugging sees only five repositories; scored tasks cover nine, and anything that breaks on the others shows up as a scored result, which the protocol already treats as development evidence rather than something to tune away.

The gold patch check uses the harness's own resolved verdict on the image episodes actually run, so "available" means "solvable here", not "starts" (basis: SWE-bench harness evaluation with gold predictions, the image name and harness call in `src/eval_pipeline/benchmarks/swe_bench.py`). It runs only during preparation and its patch text is never stored, which keeps AC-10's rule that gold patches stay out of diagnosis. Matching normalized problem text is deterministic and caught all eight shared issues found on 2026-12-15; matching issue links was set aside because it needs a parser and can drop unrelated tasks that cite the same old ticket.

Only outcomes that belong to the task are logged. On 2026-12-15 the host disk filled during preparation. Under "a failed pull is `image_unavailable`" every later task would have been skipped for good; and a Docker error retried at once fails twice within seconds on a full disk, so logging it as `harness_error` would skip the task for good too. Either way the log would carry the host's state into every rerun and break AC-66's promise that the lists follow from the dataset and the task outcomes. So a missing image, the harness verdict, and a harness error stay logged, while host trouble before the harness stops the run for the researcher to fix, and the 20 GB check catches a disk that would fill during the harness run. `docker pull` offers no signal other than its error text; the markers are Docker's wording for a missing manifest, repository, or platform. Asking the registry directly (`docker manifest inspect`) was set aside: on Docker Hub it returns the same denied answer for a missing repository and for an auth problem, so it adds a call without removing the ambiguity.

For prose, the energy accounting decides it: output tokens dominate joules (basis: your AGENTS.md, *Research goal*; scope feature 3 energy fit), so the arm must not change what the model writes. Reusing the graph prompt removes that difference entirely and also removes a second prompt that would need its own freezing. Prose skips reproduction as well as probes, so prose versus graph measures all host execution, which matches the 0004 lifecycle where the prose arm ends after generating.

## Feature design

### Prose arm flow

1. An eligible failure opens a round exactly as in the graph arms (same allowance, same context builder, same budget).
2. Generation: one request with `DIAGNOSTIC_SYSTEM`, `DIAGNOSTIC_INPUT`, and `submit_diagnostic_graph`, with `stop_at_tool_names` and `max_turns=1` as in the graph arms. The prose branches in `_bind_diagnostic_analyzer` and `_generate` are removed; prose binds the graph agent.
3. `parse_submission` with the snapshot workspace, as in the graph arms. Rejection, decline, and no observable probes end the round as listed in AC-56.
4. Accepted: store `graph`, `dropped_probes`, `pruned_graph`, `dependency_manifests`; state `graph_validated`; run the freshness check; end `completed (prose_returned)` or `invalidated`; render the card from the effective graph (AC-58).
5. The snapshot is released as for every validation.

Rendering lives in `falcon_graph.py` as `prose_card(...)` beside `evidence_card`, sharing its header. The four parts and the cut order are in AC-58.

### Development task preparation

`scripts/prepare_falcon_dev_tasks.py --out configs/experiments/falcon/dev_tasks.json [--docker-host ...]`

1. Refuse a host that is not x86_64. Resolve both dataset revisions, load at those revisions, and write the snapshot file (AC-66).
2. Exclude Verified IDs, Verified problem texts, and repeated problem texts within the pool (AC-61).
3. Compute quotas per set (AC-62).
4. Order each repository's pool by hash (AC-63).
5. Calibration: for each repository in quota order (largest quota first, then name), check tasks in its order, skipping ones already in the check log, until its quota holds `passed` tasks (AC-64). Move unfilled slots (AC-65).
6. Scored: the same, continuing each repository's order after calibration.
7. If 40 cannot be reached, write `<out>.blocked.json` and exit nonzero. Otherwise write the manifest with its digest (AC-66).

Preparation checks only as many tasks as it needs (40 plus the skipped ones), not the whole pool.

### Data model

`configs/experiments/falcon/dev_tasks.json`, a versioned study input written once.

| Part | Fields |
|---|---|
| Header | `schema_version` 1, `record` `falcon_dev_tasks`, `created_at`, `digest` (sha256 over every field except `created_at` and `digest`, keys sorted, compact separators) |
| Sources | `development_dataset` {`name` `princeton-nlp/SWE-bench`, `split` `test`, `revision`, `snapshot_file`, `snapshot_sha256`}, `verified_dataset` {`name` `princeton-nlp/SWE-bench_Verified`, `split` `test`, `revision`}, `harness_version`, `python_version`, `arch` `x86_64`, `check_log`, `disk_check` {`min_free_gb` 20, `enforced`} |
| Rule | `seed` 20261202, `quota_method` `largest_remainder_verified_share`, `verified_repo_counts` {repo: n}, `quotas` {`calibration`: {repo: n}, `scored`: {repo: n}} |
| Exclusions | `verified_ids_excluded` (count), `duplicate_problem_text` [{`id`, `verified_id`}], `repeated_in_pool` [{`id`, `kept_id`}] |
| Candidates | {repo: [{`id`, `outcome`, `image`, `image_digest`, `reason`, `attempts`}]} in hash order, only the tasks checked |
| Moves | [{`set`, `from_repo`, `to_repo`, `slots`}] |
| Result | `calibration` [{`id`, `repo`}] (10), `scored` [{`id`, `repo`}] (30) |

Relations: every result ID appears under its repository's candidates with outcome `passed`; no result ID is a Verified ID or a duplicate; `calibration` and `scored` are disjoint; the counts per repository equal the quotas after moves.

Check log `<out>.checks.jsonl`: one line per attempt, {`id`, `attempt`, `outcome`, `image_digest`, `reason`, `seconds`, `at`}, append only.

Verified repository counts at the revision checked on 2026-12-15, the input to AC-62: django 231, sympy 75, sphinx 44, matplotlib 34, scikit-learn 32, xarray 22, astropy 22, pytest 19, pylint 10, requests 8, seaborn 2, flask 1. Scored (30): exact shares 13.86, 4.50, 2.64, 2.04, 1.92, 1.32, 1.32, 1.14, 0.60, 0.48, 0.12, 0.06; floors give 25; the five largest remainders (scikit-learn 0.92, django 0.86, sphinx 0.64, pylint 0.60, sympy 0.50) take one each. Calibration (10): exact shares 4.62, 1.50, 0.88, 0.68, 0.64, ...; floors give 5 (django 4, sympy 1); the five largest remainders (sphinx 0.88, matplotlib 0.68, scikit-learn 0.64, django 0.62, sympy 0.50) take one each.

Prose round record (schema 9): `graph`, `dropped_probes`, `pruned_graph` as in the graph arms; `reproduction` null; `probe_results` []; `prose` {`card_bytes`, `truncated`}. The step 3 `prose.text` and `prose.artifact` fields go away; the submitted JSON is saved as `<round>_submission.json`, as in the graph arms.

### Interface

| Action | Inputs | Output | Errors |
|---|---|---|---|
| `scripts/prepare_falcon_dev_tasks.py` | `--out`, optional `--docker-host` | the manifest, or `dev_tasks.blocked.json` | refuses an existing `--out`; exits nonzero when blocked, and on host trouble before a harness run (AC-64) with no log line written |
| `SWEBenchEvaluator(dataset, split, image_digest)` | a dataset name or snapshot file path; an optional image digest (new) | samples from that source; the container started by digest; the same source passed to the harness | a missing file or unknown task ID fails loading; a digest that cannot be pulled fails the episode as an image error |
| `scripts/run.py run --benchmark-dataset PATH --image-digest SHA` | new flags passed to the adapter | one episode on a development task | the task ID must be in the file |

### Value sourcing

| Action | Value | Source |
|---|---|---|
| Prose generation | prompt, tool, digest | `DIAGNOSTIC_SYSTEM`, `DIAGNOSTIC_INPUT`, `submit_diagnostic_graph`, as in the graph arms |
| Prose acceptance | rejection, decline, dropped probes | `parse_submission` on the snapshot workspace |
| Prose card | hypotheses, probes, scripts, expected labels | the effective graph (`pruned_graph` when set, else `graph`) |
| Prose card | header fields | round ID, validation ID, terminal state, repair fingerprint, snapshot digest from the round, as in `evidence_card` |
| Prose record | `card_bytes`, `truncated` | the rendered card |
| Preparation | dataset revisions | `HfApi().dataset_info(name).sha` at preparation time, then passed to every load |
| Preparation | snapshot file | the development dataset loaded at its revision, written as JSON |
| Preparation | harness and Python versions, arch | `importlib.metadata.version("swebench")`, `sys.version`, `platform.machine()` |
| Preparation | Verified IDs, repo counts, problem texts | `princeton-nlp/SWE-bench_Verified` at its recorded revision |
| Preparation | candidate pool | the snapshot file, minus the AC-61 exclusions |
| Preparation | quotas | largest remainder over the Verified repo counts, per set size |
| Preparation | order | `sha256(f"20261202:{instance_id}")` hex digest, ascending, per repo |
| Preparation | free disk before a check | `shutil.disk_usage` of `docker info` `DockerRootDir`, against 20 GB; skipped, and recorded as not enforced, when `--docker-host` names another machine |
| Preparation | availability outcome | `docker pull` exit status and stderr (the AC-64 markers decide `image_unavailable`; no marker means host trouble, which stops preparation), then the harness report's `resolved` read by `_find_per_instance_report`, mapped as in AC-64; or the check log entry on a rerun |
| Preparation | image digest | `docker inspect` `RepoDigests` of `swebench/sweb.eval.x86_64.<id>:latest` after the pull |
| Preparation | moves | per set: exact Verified share times set size, minus tasks held in that set (moves included), among repos with untried candidates; ties by Verified count, then name |
| Episode on a dev task | sample, image, harness input | the snapshot file named in the manifest; the image digest recorded for that task; the same snapshot file |

### Key invariants

- No Verified ID and no duplicate problem text ever appears in a development list.
- Calibration and scored never share a task.
- The prose arm and the graph arms send byte identical diagnostic prompts and tools.
- A prose round never creates a container.
- The manifest is never rewritten; a new selection is a new file with a new name.
- The image a task was checked on is the image its episodes run, by digest.
- Nothing is built locally during preparation.

### Security model

Preparation runs on the researcher's host with the same Docker daemon as episodes. Gold patches are read from the snapshot only to build the harness predictions in a temporary directory, which is deleted after each check; they are never written to the manifest, the check log, or logs this repo keeps. The snapshot file itself contains gold patches as part of the public dataset; it lives under `configs/experiments/falcon/`, which no agent container mounts. Agents never read the manifest. The prose card is model authored text returned to the calling role, untrusted like every evidence card.

### Critical test scenarios

- Prose round with an accepted graph: one request, no sandbox call besides validation, card lists every hypothesis and probe with script text, record as AC-59, verifies **AC-56**, **AC-57**, **AC-58**, **AC-59**
- Prose round with invalid JSON, a decline, and only unobservable probes: same terminal states as the graph arm, verifies **AC-56**
- Prose card over the cap: truncated with the notice, under 8 KiB, verifies **AC-58**
- Prose prompt digest equals the graph arms' digest, verifies **AC-56**, **AC-60**
- Quotas from the 2026-12-15 Verified counts equal the AC-62 table, verifies **AC-62**
- Draw on a scripted pool with scripted check outcomes: hash order, calibration first, skips replaced, a repository running out moves its slot, a pool too small writes the blocked report, verifies **AC-63**, **AC-64**, **AC-65**
- Exclusions: a task with a Verified ID and a task with only whitespace differences in problem text are both excluded and listed, verifies **AC-61**
- Two runs with the same scripted outcomes give identical lists; a second write to the same path is refused; the digest detects an edit, verifies **AC-66**
- Outcome mapping with a scripted harness: resolved, unresolved, harness timeout, missing report, retry once, an image that does not exist (each marker, including `no matching manifest`), verifies **AC-64**
- Host trouble before the harness: a pull failing with no marker (full disk, stopped daemon), a pull timeout, a failed inspect, and under 20 GB free each stop preparation with a nonzero exit and no check log line; the next run checks the same task again, verifies **AC-64**, **AC-66**
- An interrupted preparation resumes from the check log without checking again, verifies **AC-66**
- One real gold check on a small development task in Docker passes and records the image digest, verifies **AC-64**
- `run.py run` loads a development task from the snapshot file and starts its container by digest; no agent prompt or tool output contains the sample's gold patch, verifies **AC-67**
- A prose card over the cap keeps the header, hypotheses, every probe line, and the note, and cuts script text first, verifies **AC-58**

## Build plan

Skateboard: first make the prose arm correct (it is already registered and could be run), then the smallest preparation that yields a usable manifest, then the loading path that runs its tasks.

1. Prose arm on the graph prompt: bind the graph agent for prose, remove the prose branches in `_generate` and the `prose` parameter of `evidence_card`, route accepted graphs through `graph_validated` and the freshness check to `prose_card`, update the record and coverage, and remove the free text prompt and its tests. Satisfies **AC-56**, **AC-57**, **AC-58**, **AC-59**, **AC-60**
2. Selection core in `src/eval_pipeline/benchmarks/falcon_dev_tasks.py`, beside the dataset adapters: exclusions, quotas, hash orders, the draw with skips and moves, the check log, the blocked report, manifest digest. Pure functions over a pool and a check callback, tested with scripted outcomes. Satisfies **AC-61**, **AC-62**, **AC-63**, **AC-65**, **AC-66**
3. Gold check: pull, then the installed harness through the same call path as `evaluate()`, with the AC-64 flags, limits, and outcome mapping. Satisfies **AC-64**
4. `SWEBenchEvaluator` snapshot file and image digest arguments (container start and harness input), and the two `run.py` flags. Satisfies **AC-67**
5. `scripts/prepare_falcon_dev_tasks.py` wiring revision lookup, the snapshot file, the core, and the check; run it once to write the manifest. Satisfies **AC-61** to **AC-66** end to end
6. Update `verify.md` with the 0009 steps, and change the step 3 live check to a SWE-bench Live task. Supports **AC-57**, **AC-67**
7. Host trouble stops preparation (2026-12-16): the 20 GB disk check, the four markers on stderr, a pull with no marker, a pull timeout, or a failed inspect exits nonzero with no log line, and `disk_check` in the manifest. Satisfies **AC-64**, **AC-66**

## Consequences

**Positive**: development results are drawn from the same repository mix as Verified; prose versus graph now has one difference; preparation is reproducible and every skip is on record.

**Tradeoffs**: calibration sees only five repositories, so problems specific to xarray, astropy, pytest, or pylint first appear in scored tasks. The prose arm's card is a structured probe list, which is harder for the agent to use than prose written for it, so validation versus prose measures "hypotheses plus an experiment plan", not reasoning style. The gold check costs one harness run per checked task, and on tasks outside Verified the skip rate may be high. Development tasks need their own dataset revision plumbing before step 4's full pinning.

**Limits to state in the write up**: matching exact problem text does not catch a reworded duplicate of a Verified issue. The gold check removes broken environments and bad tests, but not vague issues or weak tests, so some development tasks stay hard for every arm. A prose graph with a bad dependency path is rejected like a graph arm one, so the prose arm also measures "a plan that passes the graph checks", not free hypotheses. Truncated prose cards are counted so their effect can be read per arm.

**Pull outcome markers**: Docker Hub answers a missing public repository with `pull access denied ... repository does not exist or may require 'docker login'`, and broken stored credentials can produce the same text, so a bad login would wrongly skip tasks as `image_unavailable`. Log out of Docker Hub (or check `docker login` works) before preparation. If Docker words a missing image differently, the pull stops preparation as host trouble rather than skipping; the researcher sees the text and the run does not move on silently.

**Main risk**: the `swebench` Docker Hub namespace may lack images for many tasks outside Verified. Since nothing is built locally, `image_unavailable` is the most likely cause of a blocked preparation; if that happens, return to `/architect` rather than allowing local builds.

**Harness version**: preparation records the `swebench` version (4.1.0 today). Compare it with the version behind the published 5,500 Verified episodes before the pilot; a different version can change install specs and test parsing.

**Known protocol deviation**: `sympy__sympy-24213`, a Verified task, was used for smoke checks and influenced validation instructions and spec 0008's rules. It stays in the 500 by decision on 2026-12-15 and must be disclosed in the write up. New smoke checks use SWE-bench Live tasks, and once the calibration list exists, debugging uses only those 10.

## Follow-up

- If more than half of the checked tasks fail the gold check, report it with the manifest before running calibration; a very high skip rate may mean the candidates are unlike Verified in other ways.
- 0004 build plan step 4 still owns full pinning (image digests in matrix files, dataset revisions for Verified runs) and the five arm study freeze; this spec supplies its task lists.

## References

*Project sources*: spec 0004 (`index.md`, *Measurement and experimental protocol*, *Fixed limits and policy*, *Round lifecycle and diagnostic context*); your AGENTS.md, *Research goal*; scope feature 3, the per token energy fit; `src/eval_pipeline/benchmarks/swe_bench.py` (episode image name); `analysis/data/episodes.csv` (the 5,500 published episodes, all Verified); the dataset check of 2026-12-15 (1,794 tasks outside Verified, first 40 sorted all astropy, 8 shared problem texts).

*Practices and standards*: largest remainder apportionment; stratified sampling by a known population mix; SWE-bench harness evaluation with gold predictions as an environment check (the installed `swebench` package, not vendored); changing one factor per contrast in an ablation chain.
