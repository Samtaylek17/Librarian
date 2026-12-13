# 0006. Probe observation marker check

**Date**: 2026-12-10
**Parent**: [0004 FALCON executable diagnosis](index.md)

## Summary

In a live `falcon_graph` episode, the issue analyzer wrote probes as ordinary shell steps (grep, cat, plain print) that never print the `FALCON_OBSERVATION=` line. Each such probe takes the unknown branch, and the whole diagnostic round ends with nothing learned. This change adds a free text check when the graph is submitted: a probe whose command and instrumentation never contain that marker text is dropped before anything runs, and the rest of the graph goes on. The diagnostic prompt also gets a concrete example probe that prints the marker, in place of today's `"..."` placeholder.

## Context

Spec 0004 requires every probe to print exactly one `FALCON_OBSERVATION={"value": ..., "evidence": ...}` line and exit 0 ([falcon_graph.py:417](../../../src/eval_pipeline/agents/runtime/falcon_graph.py#L417)). Anything else follows the unknown branch, and the round ends inconclusive ([mas/falcon.py:877](../../../src/eval_pipeline/agents/mas/falcon.py#L877)). A round is expensive: one measured generation call, a reproduction replay in a fresh clone, then a clone per probe, inside a 240 second budget. An episode gets only 2 rounds.

In a live `falcon_graph` episode, probes came back `missing_marker`. The commands never tried to print the marker: they were plain inspection steps. So the round paid for generation, reproduction, and a probe clone, and learned nothing, though the failure could be seen in the graph text before anything ran. The record of that episode is not on the development host, so the exact graphs aren't quoted here.

The prompt has a likely cause. The graph example the model sees has `"command": "..."` ([mas/falcon.py:122](../../../src/eval_pipeline/agents/mas/falcon.py#L122)), and the marker rule appears only once, in prose. Printing the marker straight from a shell command also means escaping JSON inside a shell string inside graph JSON, which is easy to get wrong.

Spec 0004 fixes one generation call per round (AC-3, no JSON repair retry), so a fix cannot send the graph back for correction.

## Requirements

Acceptance criteria continue the parent's numbering after 0005.

**User stories**:

- As a researcher, you never lose a diagnostic round to a probe that could not report an observation by construction, and you can count how often the model writes one.
- As the repairing role, you can see why fewer probes ran than the graph listed.

**Acceptance criteria**:

- **AC-20**: During graph validation, a probe is **observable** when the literal text `FALCON_OBSERVATION=` appears in its `command`, in the `content` of one of its `create_file` operations whose `path` also appears in its `command`, or in the `new` text of any of its `replace_text` operations. Every probe that isn't observable is dropped with reason `no_observation_marker`. No clone, reproduction, or probe runs for a dropped probe.
- **AC-21**: Dropping removes the probe's ID from `probes`, from `root`, from every branch list, and from every hypothesis's `predictions`. Traversal, fixed order selection, and the ranked policy's separation scores use only this pruned graph. If a kept root candidate remains, the round goes on exactly as spec 0004 defines.
- **AC-22**: If the pruned `root` is empty, the round ends with state `blocked` and terminal reason `no_observable_probes` before reproduction. It is consumed like any rejected graph: no reproduction, no clone, no refund of the round number.
- **AC-23**: Structural rules (JSON shape, IDs, size and count limits, references, acyclicity) still apply to the graph as submitted, so a malformed graph is rejected as today, whatever it drops. Dropped probes still count toward the limits and still hold their IDs. Dependency and instrumentation checks (`dependency_manifest`, which includes the `replace_text` uniqueness check) apply only to kept probes.
- **AC-24**: The round record keeps `graph` as submitted, plus `dropped_probes` and `pruned_graph` (fields below). `falcon.json` `schema_version` goes up by one. Coverage gains `probes_dropped`, `rounds_by_terminal_reason`, and `probe_unknown_reasons`.
- **AC-25**: When at least one probe was dropped, the evidence card returned to the calling role carries one line, `dropped probes (no FALCON_OBSERVATION line): <ids in declared order>`, right after the `outcome:` line, inside the existing 8 KiB cap. This holds for every terminal state, including `no_observable_probes` and `nonreproducible`.
- **AC-26**: `DIAGNOSTIC_SYSTEM` uses the frozen example and rule line in *Prompt change* below. The recorded `issue_analyzer_diagnostic` digest changes. The control arm's prompts and tools stay byte identical, and so do the ordinary validation blocks.
- **AC-27**: A probe that passes the check but prints no marker at run time (a marker built at run time, or a script that crashes first) still follows the unknown branch with reason `missing_marker`, unchanged.

## Options considered

- **Check at submission and drop the probe (chosen).** Free, deterministic, and caught before any clone or reproduction is paid for. One careless probe no longer costs the good ones. Con: a marker built at run time (`"FALCON_" + "OBSERVATION="`) is wrongly dropped, a marker that is present but never printed (a comment, a `replace_text` into a file the command never runs) still gets through, and pruning changes the graph the model submitted.
- **Check at submission and reject the whole graph.** The same rule as other malformed graphs, the simplest. Con: one bad probe throws away a round that still had usable probes.
- **Host reads the outcome.** Probes declare how the host maps a result to a label (for example exit status or an output pattern), so the model prints nothing. It fixes the root cause. Con: a crash looks like a label, every prompt, test, and record of the observation contract changes, and the `evidence` string is lost.
- **One repair call.** Send the graph back once. Con: it breaks spec 0004's one generation call per round (AC-3) and adds a measured model request.
- **Prompt only.** Con: probe time is still spent and rounds still end on contract misses.

## Decision

**Chosen option**: a static marker check at graph submission that drops probes that cannot print the marker and keeps the rest, plus a concrete example in the diagnostic prompt.

## Rationale

The failure is visible in the graph text before anything runs, so the cheapest correct place to catch it is the validator that already reads that text. Dropping per probe matches your success bar: a contract miss never ends a round that still has usable probes. When nothing usable is left, ending before reproduction limits the loss to the one generation call that was already spent and measured. Counting the round as consumed keeps spec 0004's bound of one generation call per round and two rounds per episode, which the energy accounting relies on.

The observation contract stays as it is. Host read outcomes would change the meaning of every probe result and blur crashes with labels. That's a bigger decision, and it should rest on evidence that the check and the better example aren't enough (see Follow-up).

Small calls made here, each with its runner up:
- **Order of checks**: structural rules on the submitted graph, then the marker check, then path checks on kept probes. A broken graph stays broken, and a probe that never runs can't reject the graph through a bad path. Runner up: path checks on every probe, which is stricter but loses rounds for probes that never run.
- **Limits count the submitted graph** (6 probe nodes, 32 KiB), so dropping can't be used to slip past them. Runner up: count the pruned graph.
- **No root promotion**: kept probes that were reachable only through a dropped probe's branches stay unreachable. Promoting them would guess the model's intent. Runner up: promote them to root.
- **Hypotheses keep their count** even when pruning leaves one with no known prediction. The ranked policy's zero separation stop already handles a graph with nothing left to tell apart. Runner up: reject such a graph, which adds a new rule for a case the policy covers.
- **Example prints the marker from a created Python script** with single quoted Python strings, so the JSON needs no shell or double quote escaping. Runner up: an `echo` command, which shows the very quoting trap that probably caused the misses.
- **A created script counts only when the command names its path** (plain substring of the full repository relative path). A `grep` plus an unused marker script is the exact miss this spec exists for. `replace_text` stays loose, because the command may run any file that imports the edited one, and a static check can't follow that. Runner up: any `create_file` content, which lets that miss through.
- **The example keeps a branch and is self contained**: `p1`'s `no` branch leads to a second probe `p2`, which is now defined. Today's example points to an undefined `p2`, which the validator rejects if the model copies it, and a flat example could push the model toward flat graphs and skew the ranked versus fixed order comparison. Runner up: a single probe with empty branches, which is shorter.
- **The pruned graph is persisted as well as derived**, as you confirmed, so readers never have to run code to see what ran. The invariant below keeps it consistent with the pure function. Runner up: store only `dropped_probes` and derive it.

## Feature design

### Check and prune

In `parse_submission` ([falcon_graph.py:141](../../../src/eval_pipeline/agents/runtime/falcon_graph.py#L141)), after the acyclicity check on the full graph and before `dependency_manifest`:

1. For each probe in declared order, it is observable when `OBSERVATION_PREFIX` (the existing constant `"FALCON_OBSERVATION="`) is a substring of `command`; or of the `content` of a `create_file` whose `path` is a substring of `command`; or of any `replace_text` `new`. These are plain case sensitive substring tests, with no parsing of the command.
2. Build `dropped` as the list of `{probe_id, reason: "no_observation_marker"}` for the probes that fail, in declared order. Dropped probes were already counted against the limits and already hold their IDs, because parsing came first.
3. If `dropped` is empty, the pruned graph is the submitted graph.
4. Otherwise build the pruned graph with `dataclasses.replace` (the `ProbeNode` and `Hypothesis` dataclasses are frozen):
   - `probes`: kept probes in declared order. Each keeps **every label key** in `branches`, with its tuple filtered to kept IDs, because traversal looks up `branches[label]` for any observed label ([falcon_graph.py:497](../../../src/eval_pipeline/agents/runtime/falcon_graph.py#L497)).
   - `root`: filtered to kept IDs, order kept.
   - `hypotheses`: same IDs, explanations, and evidence. `predictions` keeps only kept IDs (parsing filled it for every probe, so the dropped keys must be removed).
5. If the pruned `root` is empty, return the outcome `no_observable_probes` with the submitted graph and `dropped`, and no pruned graph.
6. Run `dependency_manifest` for kept probes only (this also runs the instrumentation uniqueness check), raising `GraphRejected` as today.

`Submission` gains `dropped: tuple[dict, ...]` and `pruned: Graph | None`, and its `decision` gains `no_observable_probes`. The function stays pure. Replay inputs are the stored raw `<round>_submission.json` plus the round's retained prevalidation snapshot (step 6 reads it), with the frozen limits. Given those, replay rebuilds the same `dropped_probes` and `pruned_graph`.

In `_run_round` ([mas/falcon.py:706](../../../src/eval_pipeline/agents/mas/falcon.py#L706)), after `parse_submission`, store the round fields as this table says:

| Outcome | `graph` | `dropped_probes` | `pruned_graph` | `dependency_manifests` | `graph_rejection` | Next |
|---|---|---|---|---|---|---|
| Nothing dropped | Submitted | `[]` | null | Every probe | unset | Reproduction, as today |
| Some dropped, root left | Submitted | Dropped list | Pruned graph | Kept probes | unset | Reproduction, then traversal on the pruned graph |
| `no_observable_probes` | Submitted | Dropped list (all root probes, and any others) | null | null | unset | `_end_round(rnd, "blocked", "no_observable_probes")`, before the reproduction budget check |

`rnd.graph` and `rnd.pruned_graph` come from `Graph.to_dict()`. Every later use (`Traversal.start`, selection, `_execute_probe`, scores, and the card's explanations) takes the pruned graph when there is one, otherwise the submitted graph.

### Evidence card

`evidence_card` ([falcon_graph.py:612](../../../src/eval_pipeline/agents/runtime/falcon_graph.py#L612)) takes a new argument, `dropped: list[str]`. `_run_round` always passes `[d["probe_id"] for d in rnd.dropped_probes]`, whatever the terminal state. That matters because the card gets `graph=None` for every state other than `completed` and `inconclusive` ([mas/falcon.py:801](../../../src/eval_pipeline/agents/mas/falcon.py#L801)). When the list isn't empty, the head gets `dropped probes (no FALCON_OBSERVATION line): p2, p4` right after `outcome:`. So a `no_observable_probes` card has the outcome, the dropped line, and no hypotheses. No other card change.

### Prompt change

In `DIAGNOSTIC_SYSTEM` ([mas/falcon.py:109](../../../src/eval_pipeline/agents/mas/falcon.py#L109)), the `probes` line of the graph example becomes the text below. This is the text **as the model sees it**: each `\n` there is the two characters backslash and n, a JSON escape. `DIAGNOSTIC_SYSTEM` is a plain (not raw) string that goes through `str.format`, so in the source write every `\n` as `\\n` and double every brace. A single `\n` in source would put real newlines inside a JSON string, and the example would stop being valid JSON.

```
 "probes": [{"id": "p1", "command": "python falcon_probe_p1.py", "cost_family": "python_reproduction", "labels": ["yes", "no"], "branches": {"yes": [], "no": ["p2"]}, "dependencies": ["pkg/mod.py"], "instrumentation": [{"op": "create_file", "path": "falcon_probe_p1.py", "content": "import json\nfrom pkg.mod import parse\nout = parse('')\nprint('FALCON_OBSERVATION=' + json.dumps({'value': 'yes' if out is None else 'no', 'evidence': repr(out)[:200]}))\n"}]},
  {"id": "p2", "command": "python falcon_probe_p2.py", "cost_family": "inspection", "labels": ["present", "absent"], "branches": {"present": [], "absent": []}, "dependencies": ["pkg/mod.py"], "instrumentation": [{"op": "create_file", "path": "falcon_probe_p2.py", "content": "import json\nsrc = open('pkg/mod.py').read()\nv = 'present' if 'strict=True' in src else 'absent'\nprint('FALCON_OBSERVATION=' + json.dumps({'value': v, 'evidence': v}))\n"}]}]}
```

The hypothesis line above it (`"predictions": {"p1": "yes"}`) stays as it is. `p2` is then `unknown` for `h1`, which is valid.

Right after the rule line that begins `- A probe's command runs from the repository root`, add exactly:

```
- A probe is dropped before anything runs unless the text FALCON_OBSERVATION= appears in its command, in a file it creates with instrumentation and runs by name in its command, or in the new text of a replace_text. The safest way is a small Python script you create with instrumentation and run from the command, as in the example, so its JSON needs no shell quoting.
```

Nothing else in the prompt changes. The `issue_analyzer_diagnostic` digest is recorded as today.

### Data model

Additive fields only.

| Record | Field | Type | Notes |
|---|---|---|---|
| Diagnostic round | `graph` | object or null | Existing; now always the graph as submitted, every probe included |
| | `dropped_probes` | list of `{probe_id: str, reason: "no_observation_marker"}` | Empty list when nothing was dropped; declared order |
| | `pruned_graph` | object or null | The graph traversal ran on; null when nothing was dropped (traversal used `graph`) |
| | `terminal_reason` | string | Existing; gains `no_observable_probes` (state `blocked`) |
| | `dependency_manifests` | object or null | Existing; kept probes only; null on `no_observable_probes` |
| Episode coverage | `probes_dropped` | integer | Sum of `len(dropped_probes)` over rounds |
| | `rounds_by_terminal_reason` | object, `reason: count` | New. Keys are bare `terminal_reason` values over all rounds, validation only arm rounds included. Rounds with no terminal reason are skipped. Every reason starting with `infrastructure:` is counted under `infrastructure` |
| | `probe_unknown_reasons` | object, `reason: count` | New. Only executed probes with status `unknown` (not `timeout`, `environment_failed`, or other statuses). Key is `error_reason`, except every `exit N` is counted under `nonzero_exit` |
| `falcon.json` | `schema_version` | integer | `SCHEMA_VERSION` in [runtime/falcon.py:24](../../../src/eval_pipeline/agents/runtime/falcon.py#L24) goes from 2 to 3. It stamps every record type, not only rounds |

Each `dropped_probes[].probe_id` names a probe in `graph`, never one in `pruned_graph`. Readers of version 2 records treat a missing `dropped_probes` as `[]`, a missing `pruned_graph` as null, and missing coverage fields as absent counts, not zero.

### Value sourcing

| Action | Value | Source |
|---|---|---|
| Marker check | Marker text | `OBSERVATION_PREFIX` constant in `falcon_graph.py` |
| Marker check | Text searched | The submitted probe's `command`, the `content` of each `create_file` whose `path` appears in `command`, and each `replace_text` `new` |
| Replay | Same drop and prune | Stored `<round>_submission.json`, the retained prevalidation snapshot, frozen limits |
| Prune | Kept IDs, filtered root, branches, predictions | Derived from the submitted graph minus `dropped` |
| Round end | `no_observable_probes` | Empty pruned root (step 5) |
| Card | Dropped IDs line | `rnd.dropped_probes`, declared order |
| Coverage | `probes_dropped`, `rounds_by_terminal_reason`, `probe_unknown_reasons` | Counted from round records at persist time |
| Prompt | Example and rule text | Frozen text in this spec |

### Key invariants

- A dropped probe never starts a clone and never appears in `probe_results` or `traversal`.
- The check reads only the submitted graph. It never runs code and never adds or edits probe text.
- The same submission and snapshot always give the same `dropped` and `pruned_graph`, and the persisted `pruned_graph` equals what `parse_submission` rebuilds.
- A round still makes at most one generation call, and `no_observable_probes` consumes the round.
- Runtime marker parsing (`parse_observation`) is unchanged.

### Security model

No change. The check is a substring test on model output and can only remove probes, never add capability. All clone rules from spec 0004 and 0005 apply to kept probes.

### Configuration required

None. No new limits, flags, or environment variables.

### Critical test scenarios

- A graph with `p1` printing the marker in its command and `p2` running `grep foo pkg/mod.py`: `p2` is dropped, `p1` runs, the round goes on. Verifies **AC-20**, **AC-21**.
- The marker only inside a `create_file` content that the command runs (`python falcon_probe_p1.py`), and only inside a `replace_text` `new`: both kept. `grep foo pkg/mod.py` plus a `create_file` holding the marker that the command never names: dropped. Verifies **AC-20**.
- The root's only probe is dropped, and a kept probe was reachable only through its branch: the pruned root is empty, so the round ends `no_observable_probes` and the kept probe never runs. With a second kept root probe, it runs, and the unreachable kept probe stays in `pruned_graph.probes` but never runs. Verifies **AC-21**, **AC-22**.
- The pruned graph keeps every label key in each kept probe's `branches`, even when its list becomes empty, and observing that label ends traversal without a `KeyError`. Verifies **AC-21**.
- A marker built at run time (`"FALCON_" + "OBSERVATION="`): dropped (accepted false drop). A kept probe whose script raises before printing: unknown with `missing_marker`. Verifies **AC-20**, **AC-27**.
- A dropped probe that is the only target of a kept probe's branch: that branch becomes empty and traversal ends after the observation. A hypothesis whose only known prediction was for the dropped probe is kept, and the ranked policy scores the rest. Verifies **AC-21**.
- Every root probe dropped: `blocked`, `no_observable_probes`, no reproduction call to the sandbox, round number consumed, `dropped_probes` lists them all. Verifies **AC-22**.
- A cycle that runs through a dropped probe, and 7 probes where one would be dropped: both rejected as `graph_rejected`. A dropped probe with an escaping dependency path, or with a nonunique `replace_text`: the graph is accepted. Verifies **AC-23**.
- Replaying a stored submission against its snapshot gives the same `dropped_probes` and `pruned_graph` as persisted. `falcon.json` has `schema_version` 3 and the three coverage fields, with `infrastructure:` reasons grouped, `exit N` grouped as `nonzero_exit`, and `timeout` probes not counted. The three round storage cases match the table in *Check and prune*. Verifies **AC-24**.
- The card has the dropped line right after `outcome:` when there are drops, including on a `no_observable_probes` card (which then shows no hypotheses) and a `nonreproducible` card, and no such line otherwise. Verifies **AC-25**.
- The example block is pulled out of the **rendered** `DIAGNOSTIC_SYSTEM`, filled into a complete graph with the rendered hypothesis line, and passes `json.loads`, the marker check (no probe dropped), and `parse_submission` against a snapshot holding `pkg/mod.py`. The diagnostic digest changed, and the control and validation block digests are unchanged. Verifies **AC-26**.

## Build plan

Skateboard: one small slice that completes the existing diagnostic path, before 0004 build plan step 3 widens branching and adds the ranked arm.

1. Add the marker check, pruning, the check order, and the `no_observable_probes` outcome to `parse_submission`, with unit tests in `tests/test_falcon_graph.py`. Satisfies **AC-20**, **AC-21**, **AC-23**, **AC-27**.
2. Wire the outcome into `_run_round` by the storage table: end early on `no_observable_probes`, run traversal on the pruned graph, pass the dropped IDs to the card in every state, add the three coverage fields with their grouping rules, and bump `SCHEMA_VERSION` to 3. Update the hard coded `== 2` asserts in [test_falcon_sandbox.py:120](../../../tests/test_falcon_sandbox.py#L120) and [test_falcon_environment.py:277](../../../tests/test_falcon_environment.py#L277). New tests go in `tests/test_falcon_round.py`. Satisfies **AC-21**, **AC-22**, **AC-24**, **AC-25**.
3. Replace the example (with `\\n` and doubled braces in source) and add the rule line in `DIAGNOSTIC_SYSTEM`. Add the rendered example test, and refresh the digest tests. Satisfies **AC-26**.
4. Rerun one live `falcon_graph` episode on a task outside the Verified 500 and read `probes_dropped` and `probe_unknown_reasons`. Satisfies **AC-24** (live), and gives the first reading for the Follow-up gate.

## Consequences

**Positive**:
- A probe that cannot report is caught for free, before reproduction and clones, and it no longer takes the good probes with it.
- `probes_dropped` and `probe_unknown_reasons` show exactly how often the model misses the contract, which is what the Follow-up gate measures.

**Negative / tradeoffs**:
- A marker built at run time is wrongly dropped, and so is a created script run in a way that doesn't name its path (for example `python -m falcon_probe_p1`). That's accepted: the prompt never suggests either, and the drop is recorded.
- The check can't see whether text is actually printed. A marker in a comment, or a `replace_text` into a file the command never runs, still passes and ends as runtime `missing_marker`. `probe_unknown_reasons` makes that visible.
- The graph the probes run on can differ from the one the model submitted, so analysis must read `pruned_graph` and not assume every submitted probe could run.
- If every probe is dropped, the round's generation call is still spent and the round is gone.
- The diagnostic prompt digest changes, so earlier graph episodes aren't comparable for probe outcomes.

**Neutral**:
- The observation contract and runtime parsing are unchanged, and the control arm is untouched.

## Follow-up

- [ ] Gate during 0004 build plan step 4 calibration: if more than 1 in 4 submitted probes is dropped, or `missing_marker` is the most common `probe_unknown_reasons` entry, return to `/architect` to weigh host read outcomes. Don't tune the prompt on Verified tasks.
- [ ] When the record of the live episode that showed this is available, check its graphs against AC-20 and note in this spec whether every miss would have been dropped.
