# 0012. Orchestrator turns without a tool call

**Date**: 2026-12-18
**Updated**: 2026-12-21, after the build: the HTTP call log is on in every episode (Context, AC-102, Consequences corrected); the turn budget counts every model call (AC-104); the text only test reads the run's last model response (AC-93); 2026-12-30, seeds restated as run labels (spec 0014)
**Parent**: [0004 FALCON executable diagnosis](index.md)

## Summary

With Gemma 4, the orchestrator often ends a turn with prose and no tool call, and the shared loop allows only two nudges in a whole episode, so episodes stop partway through the work and `submit` is never called. In calibration pass `s0` (freeze 2) none of 10 episodes submitted, so FALCON's submit gate and validation never ran. From now on, a runner switch gives the orchestrator two nudges per streak of text only turns (an empty response counts as one), capped at 10 per episode, and treats the end of the last streak as an attempted submit, which in the FALCON arms goes through the submit gate. The switch is on for all five study arms through a new control key, `boad_librarian_caveman_streak`. The 11 published keys keep today's loop, and the issue analyzer stays analysis only.

## Context

All five study arms run the BOAD Librarian orchestrator ([boad_librarian.py](../../../src/eval_pipeline/agents/mas/boad_librarian.py)); `FalconMASRunner` subclasses `BOADLibrarianMASRunner`, and the study control `boad_librarian_caveman` is one of the 11 published keys. The orchestrator runs once per episode through `safe_runner_run` ([safe_run.py](../../../src/eval_pipeline/agents/runtime/safe_run.py)) with `NudgePolicy(max_retries=2)` ([text_only_policy.py](../../../src/eval_pipeline/agents/runtime/text_only_policy.py)). Its counter, `text_only_attempt`, is never reset during the run, so the third text only turn anywhere in an episode ends it. An empty response (no text and no tool call) gives no output items, and `_terminated_without_tool_call` returns False for that, so an empty turn ends the episode at once without any nudge. The orchestrator's run ends normally only on `submit` (`stop_at=["submit"]`); FALCON gates that call (spec 0004, AC-13).

Calibration pass `s0` under freeze 2 (`logs/falcon_dev_calibration_s0`, 2026-12-18, `falcon_graph`, Gemma 4 26B A4B FP8):

| Ending | Episodes |
|---|---|
| Called `submit` | 0 |
| Text only turn after the nudges ran out (narration such as "I will check `related.py` …") | 4 |
| Empty response (one used 2847 output tokens and returned nothing) | 3 |
| Stuck detector | 3 |

There was one validation request in 10 episodes. Nothing triggered a diagnostic round, ran a probe, or made a graph request, and no task was resolved. On the same orchestrator, Qwen3.6 control episodes called `submit` in 1522 of 1800 episodes and Devstral FALCON episodes in 4 of 4; Gemma in 0 of 14 (the 10 above plus four debug episodes). Whether the `gemma4` reasoning parser swallows calls on empty turns is unproven. The HTTP call log (`live_http_log_path` in [vllm.py](../../../src/eval_pipeline/agents/llm/vllm.py)) is on in every episode of every runner built on the MAS runtime or the vanilla runner (all five study arms among them), and has been since `fd11c67` (2026-08-28): the episode runner sets the log path, and after each model call the client sends `/tokenize` and then `/detokenize` to rebuild the rendered prompt. Those two requests run on the server's CPU (no GPU forward pass); per call joules don't include them (they come from the energy headers around the generation), and the quiet check doesn't count them (it reads `num_requests_running` and `num_requests_waiting`), but the full episode window holds their wall time. When the agent phase ends, before grading, [episode.py](../../../src/eval_pipeline/pipeline/episode.py) folds each record into its call by `response_id` and deletes the sidecar file whenever every call that has a `response_id` matched. An empty response has no output item, so it carries no `response_id`, never matches, and never stops the deletion, so its record is lost: in `s0`, the three empty orchestrator turns are exactly the calls that got no folded record.

The BOAD issue analyzer is analysis only by design: its tool description ends "Repository state unchanged", and its task prompt asks it to parse and structure the issue ([_boad.py](../../../src/eval_pipeline/agents/mas/prompts/_boad.py)). In `s0` it wrote a report and returned in every episode. Spec 0004's summary calls it the role "which does most editing and testing", which does not match the code; the orchestrator is the editor.

## Requirements

**User stories**:
- As the person running the FALCON study, I want Gemma episodes to keep working until the orchestrator finishes or its limits run out, so that resolve rates measure the method rather than an early stop.
- As the person running the study, I want the submit gate to see the end of every FALCON episode, so that validation and diagnosis can happen at all.
- As a reader of the comparison, I want the control to get the same loop as the FALCON arms, so that a difference between arms can't come from the loop.

**Acceptance criteria**:
- **AC-91**: `BOADLibrarianMASRunner` gains the switch `orchestrator_text_turns`, `"per_episode"` (default) or `"streak"`. With `"per_episode"` the orchestrator loop is unchanged: `NudgePolicy(max_retries=2)` counted over the episode, an empty response ends the run, no new record. The 11 published keys, `boad_librarian_caveman` included, run `"per_episode"`.
- **AC-92**: The new key `boad_librarian_caveman_streak` builds exactly what `boad_librarian_caveman` builds, plus `orchestrator_text_turns="streak"`. The four FALCON keys force `"streak"`; passing `"per_episode"` to them raises `ValueError`, the way `falcon_mode` is forced today.
- **AC-93**: Under `"streak"`, an orchestrator run that ends without a tool call counts as a text only turn whether it ended on text, on reasoning only, or with no output items at all. "Ends without a tool call" is read from the run's last model response, so an empty response after tool calls in the same run counts too.
- **AC-94**: Under `"streak"`, a text only turn gets a nudge, the message `STREAK_NUDGE_MESSAGE` (today's `NudgePolicy.DEFAULT_MESSAGE` followed by the sentence "If your change is complete, call `submit`."), while fewer than 2 nudges have been sent in the current streak and fewer than 10 in the episode. The policy sees one result per `Runner.run` call (the run loops through tool calls and returns only when it ends without one). If that result contains any tool call (ordinary tools, `validate_patch`, subagent calls, or a withheld `submit`), the streak restarts at 0 before the nudge, so that nudge makes the streak 1. A rerun that returns with no tool call adds 1, so the third text only result in a row is final.
- **AC-95**: When a text only turn can't be nudged (the streak has had 2 nudges, or the episode has had 10), the run's end is treated as an attempted submit. In `boad_librarian_caveman_streak` the run ends. In a FALCON arm the submit gate decides with trigger `"text_end"`: on `withheld` the runtime appends `SUBMIT_REMINDER` as a user message and the run continues, with a new streak and without counting toward the cap of 10; on `allowed` or `skipped` the run ends. The gate's existing rules decide every `"text_end"`, including the remaining time rule (`skipped` when time is short) and an unreadable workspace or initial manifest (the decision is still recorded). The gate's own withheld state is the only source for "already withheld": at most one submit is withheld per episode across both triggers, and a later final end records reason `already_reminded` and ends the run. Text only turns after the reminder are ordinary nudge streaks that count toward the cap.
- **AC-96**: Every gate decision records `trigger`, `"submit_call"` for an orchestrator `submit` call or `"text_end"` for AC-95; a `"text_end"` decision has `tool_call_id` null. FALCON records move to schema 10.
- **AC-97**: Every `"streak"` episode writes `agent_raw_output.orchestrator_text_turns` = `{policy, nudges, empty_turns, streak_ends, cap_reached, end}`: `policy` is `"streak"`; `nudges` counts nudge messages sent (never the reminder); `empty_turns` counts every result with no output item, final ones included; `streak_ends` counts final ends reached (2 when a withheld end was followed by another); `cap_reached` is true when a final end happened because the cap of 10 was used up; `end` is how the run last ended, `"submit_call"`, `"text_end"`, or `"error"` (an exception, the stuck detector, running out of turns, or a timeout). `"per_episode"` episodes write no such record.
- **AC-98**: Every model call's `llm_stats` gains `finish_reason` and `reasoning_chars`, taken from the chat completion response already received (`choices[0].finish_reason`, and the length of `message.reasoning`, else `message.reasoning_content`). `reasoning_chars` is 0 when the field is present but empty and null only when it is absent; `finish_reason` is null when absent. `VLLMModel` puts both on the model response's `provider_data`, and the hooks that build `LLMStats` copy them. No extra request is sent to the server.
- **AC-99**: The issue analyzer's prompt, tools, and nudge policy are unchanged in every arm, and so are the librarian's. The issue analyzer keeps its `validate_patch` in the FALCON arms (AC-13).
- **AC-100**: The study's control arm is `boad_librarian_caveman_streak`: `falcon_study.SCORED_ARMS` lists it in place of `boad_librarian_caveman`, so the generated scored matrix runs it.
- **AC-101**: Before freeze 3, a smoke run of `falcon_graph` and `boad_librarian_caveman_streak` on the calibration tasks `sphinx-doc__sphinx-7350`, `django__django-13162`, and `matplotlib__matplotlib-25667` (seed 0, single `run.py` debug runs, no study freeze) passes only if every `falcon_graph` episode has at least one gate decision and at least one of the three has a `withheld` decision or a validation. Its report gives, per episode, the gate decisions by trigger, validations, rounds, nudges, empty turns, `end`, and resolved. If any `falcon_graph` episode has no gate decision, freeze 3 waits and this decision returns to `/architect`.
- **AC-102**: Before freeze 3, one debug episode of `falcon_graph` on `django__django-13162` runs in a fresh log folder while a copy of its HTTP sidecar is kept, with no code change: `tail -n +1 -F <log-dir>/live_http.jsonl >> <log-dir>_ac102/live_http.copy.jsonl` starts before the episode and runs until it ends (the agent phase deletes the sidecar before grading). The copy passes when it has at least as many lines as the episode's saved `llm_calls` and holds every saved call's `response_id`. An empty turn's record is one with `ok` true whose `response.id` matches no saved call; their count equals the saved calls with no `response_id`, matched in order by `started_at`. For every empty orchestrator turn, this spec's Follow-up gets its `finish_reason` and `reasoning_chars` from that call's `llm_stats` (AC-98), the record's reasoning length with its first and last 500 characters, and whether a tool call sat inside the reasoning (call markup in `reasoning` or `raw_completion` while the message's `tool_calls` is empty). If the episode has no empty orchestrator turn, it runs again with seed 1, then seed 2 (each a fresh sample, since seeds are run labels, spec 0014), and the Follow-up records "not reproduced" if none appears. A finding that the reasoning parser drops tool calls opens a separate serving decision before freeze 3.
- **AC-103**: Calibration restarts from `s0` under a code freeze taken after this change. The `s0` folder made under freeze 2 is kept as a debug record and never enters a study freeze (the study freeze already refuses episodes from another code freeze).
- **AC-104**: Under `"streak"`, every rerun of the orchestrator gets the turns left in the episode's budget (`max_turns` minus turns already used), never a fresh budget. Turns used counts every orchestrator model call that returned a response, counted as each call ends (the run hook's `on_llm_end`), including calls in a run that a stuck rollback or a model error retry discarded; a call that raises is not counted. Running out of turns, a stuck termination, an exception, or the run timeout ends the run with `end="error"` and no gate decision. Policy counters live outside the conversation history, so a stuck rollback never resets them.

## Options considered

**Streak nudges, with the end treated as an attempted submit (chosen).** Reset the nudge count after any tool call, count empty responses, cap the episode, and route the final end through the gate in FALCON arms. *Pros*: fixes both the early stop and the silent gate; works whether or not Gemma ever calls `submit`; bounded. *Cons*: more turns per episode, so more joules in every arm; a new behavior that published numbers didn't have.

**Streak nudges only.** *Pros*: smaller; no gate change. *Cons*: the gate still never sees an episode that ends in prose, so uptake may stay near zero, which `s0` already shows.

**End treated as a submit only.** Keep two nudges per episode. *Pros*: the gate fires once per episode. *Cons*: narration endings partway through the work still cut episodes short, which hurts resolve rate in every arm.

**Change the shared loop for every key.** *Pros*: one loop everywhere. *Cons*: changes the 11 published keys, whose numbers would no longer match the code, against the project rule.

**Apply it to the FALCON keys only.** *Pros*: no new key. *Cons*: the control would stop early while FALCON keeps going, so the comparison would partly measure the loop.

**Make the issue analyzer an editor in the study arms.** *Pros*: would match the old summary sentence. *Cons*: a large departure from BOAD's published roles, needed in every arm, and not what `s0` shows is failing.

## Decision

**Chosen option**: streak nudges with the end treated as an attempted submit, behind the switch `orchestrator_text_turns="streak"`, on all five study arms through the new control key `boad_librarian_caveman_streak`. The issue analyzer stays analysis only; spec 0004's summary is corrected.

**Implementation skills**: `openai-agents-sdk` (`laguagu/claude-code-nextjs-skills`, `.agents/skills/openai-agents-sdk/`), for `Runner.run` results and their output items.

## Rationale

`s0` shows the failure sits in the orchestrator loop, not in diagnosis: Gemma narrates or returns nothing, the per episode budget runs out, and the episode ends without `submit`, so the gate (AC-13) never runs. Resetting per streak gives Gemma the same push each time it stalls, instead of three stalls per episode, and counting empty responses closes the path where an episode ended with no nudge at all (django 13162). The cap of 10 keeps a model that alternates prose and tools from running to the timeout. Treating the final end as an attempted submit is what makes FALCON measurable with a model that never calls `submit`: the gate keys on the repair fingerprint and validations, not on how the end happened, so the same one withheld submit applies. Withholding resets the streak and doesn't count toward the cap because it's the gate's single reminder, not a nudge. The added sentence in the nudge points at the exit Gemma never takes, and the gate still checks it. Two per streak with a cap of 10, rather than a flat 10 per episode, because three stalls in a row usually mean the model is done or stuck; ending there saves the remaining nudges, while a model that keeps working between stalls still gets pushed each time. Error ends (stuck detector, out of turns, timeout, exception) stay ungated: a reminder after a loop could push the model back into it, and they are reported per arm so ungated FALCON endings stay visible (3 of 10 `s0` episodes ended on the stuck detector). Reruns share one turn budget so the nudges cannot multiply `max_turns`. Putting the switch on a new control key keeps the published keys honest and the study fair: every arm gets the same loop, and the control is run fresh anyway. Subagents keep their policy because a text answer is often their real output (the analyzer's report), so nudging them would add turns and joules with no failure behind it. `finish_reason` and `reasoning_chars` come from the response already in hand, so they add no server request inside the measured window, and unlike the HTTP log they ride on the model response, so empty turns keep them.

Decisions made at write time:
- **Withheld reminder and the cap**: the reminder does not count toward the 10 nudges and starts a new streak. Runner up: count it, which could leave no nudges for the validation the reminder asks for.
- **Where the policy runs**: a `StreakNudgePolicy` in `text_only_policy.py`, keeping its own streak and episode counts and ignoring `attempt_n`. `safe_runner_run` awaits `handle` when it returns an awaitable, so the FALCON gate (async, it reads the workspace) can decide. Existing policies stay synchronous, so the published path is unchanged. Runner up: a second loop around `safe_runner_run`, which would duplicate the rollback and retry logic.
- **What counts as a tool call for the streak reset**: any tool call output item in the result's new items, ordinary tools and subagent calls alike.

Decisions made after the build (2026-12-21):
- **Turn budget source**: every orchestrator model call, counted as each call ends, rollbacks included, so nudges and rollbacks together can never stretch `max_turns`. Runner up: count only returned results, which leaves up to three rolled back runs uncounted.
- **The rendered prompt requests stay on**: every arm keeps the `/tokenize` and `/detokenize` pair on every call, the same pipeline the published keys ran on, so they apply equally per call across arms. Runner up: turn them off for the study, which would make the study pipeline differ from the published one and lose `raw_prompt` from study logs, for a cost that is CPU work plus a little idle GPU time per call.
- **Empty turn evidence without a code change**: the debug episode keeps a copy of the sidecar, and the new `llm_stats` fields cover every call in every episode. Runner up: carry the chat completion id on the model response so the merge can match empty turns, which adds a build step before freeze 3; it moves to Follow-up.

## Feature design

**Data model sketch**:

| Record | Fields | Notes |
|---|---|---|
| Runner switch | `orchestrator_text_turns`: `"per_episode"` \| `"streak"` | Default `"per_episode"`. Set by the registry; forced `"streak"` for the four FALCON keys and `boad_librarian_caveman_streak` |
| `StreakNudgePolicy` state (per orchestrator run, in memory) | `streak` (int), `nudges` (int), `empty_turns` (int), `streak_ends` (int), `cap_reached` (bool), `turns_used` (int), `end` (str) | Limits are constants: `STREAK_LIMIT = 2`, `EPISODE_NUDGE_CAP = 10`. "Already withheld" is read from the gate, never stored here |
| `GateDecision` (FALCON, schema 10) | adds `trigger`: `"submit_call"` \| `"text_end"` | `tool_call_id` null for `"text_end"` |
| `agent_raw_output.orchestrator_text_turns` | `policy`, `nudges`, `empty_turns`, `streak_ends`, `cap_reached`, `end` | `"streak"` episodes only |
| `llm_stats` (every call) | adds `finish_reason`, `reasoning_chars` | Null when absent; additive in every key's logs |

**State transitions** (one orchestrator run under `"streak"`):

| From | Event | To |
|---|---|---|
| working | result ends on a tool call (`submit`) | ended, `end="submit_call"` (FALCON: the gate decides first, as today) |
| working | text only turn, streak < 2 and nudges < 10 | working, nudge sent, streak + 1, nudges + 1 |
| working | result contains a tool call, then ends text only | streak reset to 0, then the row above |
| working | text only turn, streak = 2 or nudges = 10 | final end |
| final end | control | ended, `end="text_end"` |
| final end | FALCON gate `withheld` | working, `SUBMIT_REMINDER` sent, streak reset to 0 |
| final end | FALCON gate `allowed` or `skipped` (including `already_reminded`, short time, unreadable workspace) | ended, `end="text_end"` |
| working | `submit` call withheld by the gate | working, streak reset to 0 (as today, the run continues) |
| any | exception, stuck termination, out of turns, timeout | ended, `end="error"`, no gate decision |

**API surface** (internal):

| Surface | Inputs | Outputs | Errors |
|---|---|---|---|
| `StreakNudgePolicy(on_final=None)` in `text_only_policy.py` | `on_final`: async callable returning `"continue"` or `"end"`, None for the control | `handle(result, attempt_n)` → `("retry", new_input)` or `("terminate", None)`, possibly awaitable | none |
| `safe_runner_run(..., text_only_policy=...)` | a policy whose `handle` may return an awaitable | unchanged | unchanged |
| `_terminated_without_tool_call(result)` under `"streak"` | the result | True also when `new_items` holds no output item | none |
| `FalconMASRunner._gate_text_end()` | none | `"continue"` after `withheld` (reminder appended), else `"end"` | as `_gate_submit` |
| Registry key `boad_librarian_caveman_streak` | runner kwargs | runner with the switch on | none |
| FALCON builders | `orchestrator_text_turns` | forced `"streak"` | `ValueError` on `"per_episode"` |

**Value sourcing**:

| Action | Value | Source |
|---|---|---|
| nudge decision | text only turn | the run's last model response (`RunResult.raw_responses[-1]`): no function call in its output, which covers text, reasoning only, and no output item at all (AC-93) |
| nudge decision | streak reset | a tool call item anywhere in the result's `new_items` (one result per `Runner.run` call) |
| rerun | turn budget | `max_turns` minus every orchestrator model call so far in the episode, counted by a run hook on each call's end (never reset by a rollback) (AC-104) |
| text end gate | already withheld | the gate's withheld state (`st.withheld_call_ids` non empty), shared by both triggers |
| nudge decision | limits | constants `STREAK_LIMIT = 2`, `EPISODE_NUDGE_CAP = 10` (this spec) |
| nudge message | text | `NudgePolicy.DEFAULT_MESSAGE` + " If your change is complete, call `submit`." |
| text end gate | decision | `decide_gate` with the episode's validations, the current repair fingerprint, and the deadline, as for `submit` (spec 0004) |
| text end gate | reminder | `SUBMIT_REMINDER` in `runtime/falcon.py`, unchanged |
| record | `end` | the state machine above |
| `llm_stats` | `finish_reason` | `choices[0].finish_reason` of the chat completion response in `VLLMModel` |
| `llm_stats` | `reasoning_chars` | length of `_extract_reasoning(response)` (`message.reasoning`, else `message.reasoning_content`); 0 if present but empty, null if absent; carried on the model response's `provider_data` to the hooks |
| study matrix | control arm | `falcon_study.SCORED_ARMS` |

**Key invariants**:
- `"per_episode"` is byte for byte today's behavior; no published key changes.
- Every study arm runs the same orchestrator loop; only the FALCON arms add the gate.
- At most one submit is withheld per episode, whatever the trigger.
- An episode sends at most 10 nudges; the withheld reminder is the only message sent after that.
- No new request is sent to the serving URL by this change, apart from the extra model turns the nudges buy (each, like every call today, followed by the existing `/tokenize` and `/detokenize` pair).
- Subagent behavior is unchanged in every arm.

**Security model**: no change. No new users, secrets, or endpoints.

**Configuration required**: none. The switch is set by the registry, never by hand.

**Critical test scenarios**:
- `"per_episode"`: a recorded run of three text only turns ends on the third, an empty response ends at once, and no record is written; `boad_librarian_caveman` builds the same loop as before, verifies **AC-91**
- The new key builds `boad_librarian_caveman` plus the switch; each FALCON key with `"per_episode"` raises, verifies **AC-92**
- Under `"streak"`, results ending on text, on reasoning only, and with no items all count as text only, verifies **AC-93**
- Two text only turns get nudges, a third in a row is final, a result with a tool call followed by a text end restarts the streak at 1, the eleventh nudge is never sent, and the message ends with the submit sentence, verifies **AC-94**
- Reruns get the remaining turn budget; running out of turns and a stuck termination end with `end="error"` and no gate decision; a stuck rollback keeps the counters, verifies **AC-104**
- Control: the final end terminates. FALCON with changed unvalidated source: the final end is withheld once and the reminder is sent, and a later final end terminates; with a validation it is allowed; a `submit` call after a `text_end` withhold is allowed; a `text_end` after a `submit_call` withhold records `already_reminded`; a text only reminder turn is nudged and counted toward the cap; short remaining time gives `skipped`, verifies **AC-95**
- Gate records carry `trigger`, schema 10, verifies **AC-96**
- The episode record counts nudges, empty turns, streak ends, cap, and `end` for each ending, verifies **AC-97**
- A recorded response with `reasoning` and one with `reasoning_content` fill `reasoning_chars`, `finish_reason` is copied, and no request is sent, verifies **AC-98**
- The analyzer and librarian prompts, tools, and policies match the published builders, verifies **AC-99**
- The generated scored matrix lists `boad_librarian_caveman_streak`, verifies **AC-100**
- Live: the smoke run, the debug episode, and the fresh `s0` under freeze 3, verifies **AC-101**, **AC-102**, **AC-103**

## Build plan

Skateboard: the first step alone gives Gemma episodes that keep working in every study arm; the rest add the gate path, records, and the study wiring.

1. Add `StreakNudgePolicy`, the empty response rule under `"streak"`, the shared turn budget, awaitable `handle` support in `safe_runner_run`, the `orchestrator_text_turns` switch, and the key `boad_librarian_caveman_streak` (and in `scripts/run.py`'s agent list). Satisfies **AC-91**, **AC-92**, **AC-93**, **AC-94**, **AC-99**, **AC-104**.
2. Add `_gate_text_end` and the `trigger` field to the FALCON gate; force `"streak"` in the FALCON builders; move FALCON records to schema 10. Satisfies **AC-95**, **AC-96**.
3. Write `agent_raw_output.orchestrator_text_turns` and the two `llm_stats` fields. Satisfies **AC-97**, **AC-98**.
4. Point `falcon_study.SCORED_ARMS` at the new control. Satisfies **AC-100**.
5. Write the tests in `tests/test_orchestrator_text_turns.py` and extend the FALCON gate and study tests; run `pytest`.
6. Hand over the smoke commands and the debug episode command; read the results into this spec's Follow-up. Satisfies **AC-101**, **AC-102**.
7. Take freeze 3 and hand over the fresh `s0` command. Satisfies **AC-103**.

## Consequences

**Positive**:
- FALCON can be measured with Gemma: every FALCON episode's end passes the gate.
- Episodes stop for a reason (submit, the gate, limits, or an error), and the record says which.
- Published keys and their numbers are untouched.

**Negative / tradeoffs**:
- More turns per episode in every study arm, so mean joules rise for the control and FALCON alike. The bar compares arms run under the same loop, but study numbers are no longer comparable with published `boad_librarian_caveman` numbers, and the published control must never be pooled with the study control. The study report keeps nudge joules (shared by every arm) apart from reminder and validation joules (the method's cost).
- Error ends stay ungated, so some FALCON episodes end without the gate seeing them; the record counts them per arm.
- A text end that the gate withholds adds a reminder and at least one more turn; that cost belongs to the method and is counted in its joules.
- Gemma may still never validate after the reminder; the smoke run (AC-101) shows uptake before freeze 3, but low uptake remains possible and is reported as is.
- The empty turn cause stays unknown until the debug episode (AC-102); if the parser drops calls, every Gemma arm has lost actions, and the serving fix is a separate decision that could move freeze 3 again.
- Spec 0010's scored arm list changes (the control key), and freeze 2 is replaced by freeze 3.

- Every call in every arm is followed by the existing `/tokenize` and `/detokenize` pair, so the full episode window holds a little idle GPU time per call; arms with more calls (more nudges, the reminder) pay proportionally more. This is the published pipeline, unchanged, and the study report notes it.
- The debug episode's sidecar copy is a manual step in a second pane; the AC-102 line and id checks catch a copy that started late or stopped early.
- Per call joules exclude the `/tokenize` and `/detokenize` pair and the idle time between calls, so call joules never add up to window joules; the study report says so and compares arms on window joules.
- A rendered prompt request that fails or times out (10 s) leaves `raw_prompt` null without an error; the study report counts null `raw_prompt` per arm.
- On a busy server, `/tokenize` on a long prompt may delay other requests; with parallel episodes this can differ a little between arms with many calls. Noted in the study report, not changed.

**Neutral**:
- The issue analyzer remains BOAD's analysis role; its `validate_patch` keeps low uptake, which spec 0004 already accepts.
- The two `llm_stats` fields appear in every key's call logs from now on; they are logging only.

## Migration plan

**Strategy**: feature flagged (the `orchestrator_text_turns` switch; default off for every published key).
**Phases**:
1. Build and test the switch, the new key, and the gate trigger (build plan steps 1 to 5). Nothing under freeze 2 runs on this code.
2. Smoke run and debug episode as debug runs (AC-101, AC-102). If either fails, stop here and return to `/architect`.
3. Restart the worker from the new commit, take freeze 3, and run calibration from `s0` (AC-103).
**Rollback**: revert the commit; published keys never used the switch, and the study has no scored episodes yet.
**Risks**: the smoke shows the gate fires but Gemma still never validates (uptake reported as is); the debug episode shows the parser drops tool calls (separate serving decision, freeze 3 waits).

## Follow-up

- [ ] Empty turn finding from the AC-102 debug episode (reasoning length and content for each empty orchestrator turn, and whether a tool call sat inside the reasoning).
- [ ] Smoke results from AC-101.
- [ ] Before the scored run: fix the energy window quiet check failures seen in `s0` (a request still running when short episodes start or end; likely a background librarian request outliving its episode). The `/tokenize` and `/detokenize` pair is ruled out: the quiet check doesn't count those requests. Separate `/debug`.
- [ ] Later, logging only: carry the chat completion id on the model response's `provider_data` so `_merge_live_http` can match empty turns and keep their record, in every key's logs. Run it when the first logging change after the study lands.
- [ ] Later, after the study: `run_matrix.py --server-pool` help says unset means local only, but the default pool file is loaded; fix with the next scripts change after the study.
