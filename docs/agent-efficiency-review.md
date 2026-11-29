# Agent-level inference efficiency for Librarian

A ranked review of agent-level inference-efficiency papers whose first public version falls on or between 16 November 2024 and 16 November 2026, scored for adaptation to the persistent Librarian stack. This memo specifies experiments. It does not change runners, prompts, or the agent registry.

The comparison point is persistent Librarian, as implemented in this repository and described in *Long Live the Librarian* (arXiv:2605.27787, EMNLP 2026). Novelty means a mechanism this stack does not already have. A paper that rediscovers append-only ReAct waste, while only repeating persistent search, scores low on that axis.

## 1. Window and dating

A paper is in the strict shortlist when its first public version is dated from 16 November 2024 through 16 November 2026 inclusive, and the version is on arXiv, the ACL Anthology, PMLR, or an official conference or journal proceeding. Preprints are allowed and are labeled as preprints. A paper first posted before the window, and only later appearing in a venue inside the window, is adjacent prior work.

Two November 2026 preprints were checked against the arXiv Atom `published` timestamp:

| Paper | arXiv | First public | Disposition |
|---|---|---|---|
| Re-Reading Is Not Free | 2611.20873 | 2026-11-16 10:48 UTC | In window. Measurement study, not an intervention. Scored below the ranked 15 and kept in the appendix. |
| Context Has a Price | 2611.22238 | 2026-11-17 05:38 UTC | Out of window. Not used as evidence. |

*The Physical Cost of Context* (arXiv:2610.34763) was first public on 26 October 2026 and updated on 4 November 2026. Both dates are inside the window. It supplies the cache-versus-energy result that the excluded 17 November preprint would otherwise have been asked to support.

Serving-only methods are cited when they explain a measurement, and they are not implementation proposals. ObsDrop, the KV-eviction half of *Break Later or Never*, is in that category. Speculative decoding, quantization, and request batching are out of scope.

Where an arXiv announcement day was printed on the paper page, it is given below. Where only the `YYMM` identifier was available, the month is given and the missing day is stated. An arXiv API query for the remaining announcement days returned HTTP 429.

## 2. What this stack already does

Librarian is a persistent replacement for one lookup child. The host graph stays a star. Children do not call each other. One model endpoint and one Docker repository are shared.

| Mechanism | Where it lives | What it already removes |
|---|---|---|
| One session across wakes | `SharedSubAgent` in `src/eval_pipeline/agents/history/shared_subagent.py`, resumed with `CreateMode.UPSERT` | Repeated cold prefills of the lookup role |
| Branch drop | `BranchThresholdStrategy`, default 500 new characters, `src/eval_pipeline/agents/history/strategies/branching.py` | A wake that viewed little new text. The kept history is otherwise append-only |
| File pointers | `submit_result` in `src/eval_pipeline/agents/mas/_librarian_role.py` | File text from the librarian's own history. The harness renders the span for the parent |
| Freshness note | `build_freshness_report`, attached to the next wake | Silent use of a file that changed since it was shown |
| Last-N | `elide_old_observations` in `src/eval_pipeline/agents/history/last_n_observation.py` | Tool-output bodies older than the last N, replaced by one fixed marker |
| Caveman | Prompt overlay on the visible answer | Prose in the answer. The thinking trace stays |
| RAG | BM25 and SFR-dense variants | Lookup by retrieval instead of a persistent navigator |

`MemoryStrategy.render` returns the history unchanged in the default mixin. Compaction runs after the wake, on the session delta. Last-N is a separate model wrapper, not the librarian strategy. The fixed marker is there so two elided observations are byte-identical and the prefix cache can hit. Replacing an observation still changes every byte after the edit on the turn the edit first happens.

The published registry names stay the baselines: `hyperagent`, `boad`, `hyperagent_librarian`, `boad_librarian`, `librarian`, the `*_lastn`, `*_caveman`, and `*_rag` variants, the four leave-one-out ablations, and `hyperagent_exec_librarian`. Later implementations add new keys and new keyword arguments on those new builders only.

## 3. How a token saving becomes Joules

Episode energy in this repo is the idle-subtracted NVML integral over each LLM call (`joules` on the turn record in `src/eval_pipeline/agents/observability/call_log.py`). Input is split into `input_tokens` and `cached_tokens`. Uncached input is the difference. Output is `output_tokens`.

On the A100 fit reported for Qwen3.6-35B-A3B in the paper's Table 2, and repeated in `docs/mas-architecture.html`:

| Category | A100 mJ/token |
|---|---|
| Uncached input | 30.50 ± 1.95 |
| Cached input | 1.36 ± 0.11 |
| Output | 967 ± 20 |

One output token costs about as much as 32 uncached input tokens, and about as much as 700 cached input tokens. A method that shortens the prompt by rewriting a cached prefix can raise uncached input enough to erase the saving. A method that removes calls, or shortens decoded thinking and tool arguments, moves the term that dominates the bill.

Papers below are tagged by what they actually measured:

- **Tokens.** Prompt, completion, or total token counts.
- **Dollars.** Provider or list price, sometimes with a cached-token discount.
- **Latency.** Wall time of the episode or the call.
- **Energy.** A GPU integral or a GPU-energy proxy. None of the ranked intervention papers report NVML joules on this serving stack.

*Beyond Token Savings* (Satish et al., arXiv:2609.32961, 26 September 2026) is the design constraint. Across about 35,000 runs of 65 policies, a policy with roughly one-third the tokens took 20–80% longer on Terminal-Bench with Qwen. *The Physical Cost of Context* (Yu et al., arXiv:2610.34763, 26 October 2026) is the energy constraint. On 100 SWE-bench Verified instances, keeping the last five observations cut prompt volume 33.3%, discarded 135.9k reusable tokens per task, raised uncached prefill 608.5%, raised the GPU-energy proxy 125.6%, and missed a five-point quality gate.

## 4. Taxonomy

The EMNLP 2026 survey *Context Compression for LLM Agents* (Wang et al., Anthology 2026.emnlp-main.2396) splits compression by target, mechanism, and control policy. The shortlist below uses that split, restricted to interventions that can sit in this stack's history, delegation, or tool boundary.

| Family | Target | Mechanism | Control | Ranked papers |
|---|---|---|---|---|
| Trajectory pruning | Past steps in an agent transcript | Delete, mask, or rewrite a step | Every step, lagged step, or length budget | AgentDiet, CoACT, Complexity Trap, CliffCompaction, CAT, AutoCompact, batched masking in Break Later |
| Tool-output reduction | The observation before it is appended | Line or span selection | The current goal or query | SWE-Pruner, Squeez |
| Message pruning | Text crossing an agent edge | Full text, a short evidence card, or omission | Per message instance, or a learned graph | MessageSieve, AgentDropout |
| Redundant-action control | The command, before it runs | Return a stored observation, or refuse a repeat | Deterministic ledger, or a prompt skill | Ledger; Hu et al. as a diagnosis |
| Measurement | The policy axes, not a new agent | Factorial harness, or physical accounting | Fixed by the study | Beyond Token Savings, Physical Cost |

Adaptive invocation, in the sense of dropping a whole role, is a poor fit. The host is a star of three or four roles with fixed jobs. Message-level and action-level control match the graph. Role-level dropout does not.

## 5. Rubric and ranked matrix

Each paper is scored from 0 to 10. The weighted total is

`0.30·fit + 0.25·novelty + 0.20·evidence + 0.15·joule + 0.10·burden`.

- **Fit.** The change lands in a history strategy, a delegation return, a tool-output boundary, or a new registry variant.
- **Novelty.** The mechanism goes beyond persistent search, pointers, freshness, the 500-character branch drop, and Last-N.
- **Evidence.** A paired SWE-bench or SWE-bench-Live control outranks a QA or math debate graph. Dollars and tokens score below measured energy.
- **Joule.** Expected movement on this serving setup. A large token cut that rewrites the prefix scores lower than a cut in calls or output tokens.
- **Burden.** A high score means little training and no second model. Fine-tuning the agent, or serving a skimmer, scores low.

Scores are judgment calls against this repository, made so the totals follow the reading order below. They are not a meta-analysis.

| Rank | Paper | Status | Saving as reported | Fit | Nov. | Ev. | J | Bur. | Total | Recommendation |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | Ledger (Wang et al.) | Preprint, Aug 2026, arXiv:2608.00808 | Dollars −24% to −32%; calls −12% to −32%. Pass@1 up | 8 | 9 | 8 | 7 | 8 | 8.10 | Adopt, as the second experiment |
| 2 | CoACT (Chen et al.) | Preprint, Jul 2026, arXiv:2607.02911 | Tokens −33% mean. Cached and uncached input both fall. No joules | 9 | 7 | 8 | 6 | 4 | 7.35 | Combine, after a heuristic arm |
| 3 | MessageSieve (You et al.) | EMNLP 2026 main, 24–29 Oct 2026. No preprint found | Evaluation tokens −19% to −49%. Not SWE-bench | 7 | 8 | 6 | 6 | 8 | 7.00 | Combine, on parent-facing returns |
| 4 | AgentDiet (Xiao et al.) | Preprint Sep 2025, arXiv:2509.23586; PACMSE/FSE, DOI 10.1145/3797084, received 22 Dec 2025 | Input tokens −39.9% to −59.7%; dollars −21.1% to −35.9% after the reflector | 8 | 6 | 7 | 6 | 6 | 6.80 | Combine the lagged edit. Hold the reflector |
| 5 | SWE-Pruner (Wang et al.) | Preprint, first public 23 Jan 2026, v4 on 7 May 2026, arXiv:2601.16746 | Tokens −23% to −38% on SWE-bench Verified; −29% to −54% on SWE-QA | 8 | 7 | 7 | 5 | 4 | 6.70 | Combine as a selector ablation |
| 6 | Break Later or Never (Cim et al.) | Figshare preprint, 26 Oct 2026. Outside the primary-source list | Serving cost −18% at 95–98% prefix reuse. Not NVML | 9 | 4 | 4 | 8 | 8 | 6.50 | Adopt the batching schedule. Reject ObsDrop |
| 7 | The Complexity Trap (Lindenbauer et al.) | Preprint, Aug 2025, arXiv:2508.21433 | API-equivalent cost about halved vs a raw agent. Tokens, priced | 9 | 3 | 8 | 3 | 9 | 6.40 | Use as the existing Last-N baseline |
| 8 | CliffCompaction (Nguyen et al.) | Preprint, 22 Sep 2026, arXiv:2609.26779 | Cost −50% on Terminal-Bench. Dollars | 6 | 6 | 6 | 6 | 7 | 6.10 | Use the drop-not-rewrite rule as a constraint |
| 9 | Beyond Token Savings (Satish et al.) | Preprint, 26 Sep 2026, arXiv:2609.32961 | Latency can rise while tokens fall. No new agent | 7 | 2 | 9 | 5 | 9 | 6.05 | Use as the experiment design |
| 10 | The Physical Cost of Context (Yu et al.) | Preprint, 26 Oct 2026, arXiv:2610.34763 | Mask-5: prompt −33.3%, energy proxy +125.6% | 7 | 2 | 7 | 6 | 8 | 5.70 | Use as the measurement warning |
| 11 | Cost-inefficient behaviors (Hu et al.) | Preprint, Sep 2026, arXiv:2609.30725 | Three behaviors ≤22.75% of dollar cost; skills −41.73% | 6 | 4 | 7 | 4 | 6 | 5.40 | Use as a diagnostic baseline |
| 12 | Squeez (Kovács) | Preprint, 4 Apr 2026, arXiv:2604.04979 | 92% of tool-output tokens removed at 0.86 recall. No end-to-end run | 7 | 5 | 3 | 4 | 4 | 4.95 | Do not ship |
| 13 | CAT / SWE-Compressor (Liu et al.) | Preprint, Dec 2025, arXiv:2512.22087 | 57.6% solve rate, absolute, not a paired cost delta | 6 | 5 | 4 | 3 | 2 | 4.50 | Defer |
| 14 | AutoCompact (Zhang et al.) | Preprint, 1 Oct 2026, arXiv:2610.02163 | Pass +9.2 points on SWE-bench Verified, from a weak base. Dollars per task | 5 | 5 | 5 | 3 | 2 | 4.40 | Reject for training burden |
| 15 | AgentDropout (Wang et al.) | Preprint Mar 2025, arXiv:2503.18891; ACL 2025, 27 Jul–1 Aug 2025 | Prompt tokens −21.6%, completion tokens −18.4%. Not SWE-bench | 3 | 4 | 6 | 3 | 3 | 3.85 | Reject for this graph |

Announcement days for Ledger, CoACT, Complexity Trap, CAT, Hu et al., and AgentDropout are the `YYMM` month of the identifier. SWE-Pruner, CliffCompaction, Beyond Token Savings, Physical Cost, Squeez, and AutoCompact days are taken from the paper page or the Atom `published` field.

## 6. The top five

### 6.1 Ledger

**Mechanism.** Ledger (Zehao Wang, Yisen Xu, Chenglin Li, Chao Peng, Bram Adams, Ahmed E. Hassan, and Tse-Hsun Chen; arXiv:2608.00808) keeps a deterministic record of what was observed, what was modified, and what was attempted. Before the model acts, an inform path appends a compact state view. Before a command runs, a govern path returns a still-valid earlier result or flags a likely repeat. Environment setup, reproduction, and commands that follow a new error are allowed. Interventions are capped, and a repeated nudge has a cooldown. A second attempt after a refusal is allowed. The layer adds no language-model call.

**Reported saving.** On all 500 SWE-bench Verified instances with mini-swe-agent, Pass@1 moves from 56.2% to 64.2% on GPT-5 mini (cost −28.9%, calls −11.7%) and from 75.8% to 81.0% on MiniMax M2.5 (cost −31.8%, calls −31.9%). Input tokens on MiniMax fall 53.1%. On OpenAI Codex with MiniMax M2.5, Pass@1 moves from 74.8% to 78.2% and cost falls 24.4%. McNemar tests are reported. The unit is dollars and token counts. Govern accounts for most of the resolution gain. Inform accounts for most of the drop in calls and input tokens. No code URL appears in the paper.

**Evidence limits.** The backbones and the dollar prices are not this stack. Output tokens are not broken out, so the joule-dominant term is inferred from the call reduction. "Still valid" is defined for a bash agent, and a wrong freshness check hides a file the editor just changed.

**Overlap.** Persistent Librarian already remembers a lookup session, tracks viewed lines, and attaches a freshness note. Stuck detection in `src/eval_pipeline/agents/stuck_detection.py` fires on identical action/observation loops. Ledger's govern path is the missing piece: it answers a repeat from the stored observation instead of running it again, including on the executor, which does not share the librarian's view tracker.

**Integration.** A new gate beside `stuck_detection.py`, consulted before bash and editor execution, plus a new registry key. The inform block is appended at the end of the prompt so the cached prefix is left intact.

**Expected direction.** Fewer calls and fewer output tokens on the executor, which is the large decoded-token role after Librarian. A small added prompt at the suffix. Uncached input falls if repeated cold commands disappear, and rises if the state view is long. Cached input is nearly unchanged when the view is a suffix. Latency and joules follow the call and output cuts, provided the gate does not cause a longer recovery trajectory.

**Recommendation.** Adopt, as experiment E3, after E1. The ceiling is higher than E1 because output dominates millijoules. The failure mode is a stale "still valid" decision.

### 6.2 CoACT

**Mechanism.** CoACT (Haorui Chen, Yuancheng Zhu, Yitong Zhang, and Jia Li; arXiv:2607.02911) compresses an observation before it is appended. Training keeps a candidate only when the agent's next action matches the action under the raw observation (next-action preservation), and prefers the shorter candidate. The compressor is initialized from Qwen3.5-4B. Code: <https://github.com/TsinghuaISE/CoACT>.

**Reported saving.** On SWE-bench Verified with mini-swe-agent, mean total tokens fall 33.0% and mean pass@1 rises 2.0 points across three backbones. For Qwen3.5-35B-A3B the table is, in millions of tokens:

| | Pass@1 | Cached input | Uncached input | Output | Total |
|---|---:|---:|---:|---:|---:|
| Uncompressed | 57.0 | 3.45 | 0.32 | 0.024 | 3.795 |
| CoACT | 60.5 | 2.12 | 0.24 | 0.020 | 2.428 |

DeepSeek-V4-Pro pass@1 falls from 76.5% to 75.0%. Stacked on AgentDiet, reported cost falls from $45.65 to $25.88. The unit is tokens and dollars. Cached and uncached input both fall in this table, which is a better cache outcome than rolling observation masking.

**Evidence limits.** There is no NVML series. The compressor's own decode is not in the agent token table. Training data comes from SWE-smith trajectories of the same agent model, so the compressor is model-specific.

Rescaling the Qwen row by the A100 coefficients in Section 3, as an illustration and not as their measurement, puts uncompressed energy near 38 kJ and CoACT near 30 kJ, about a 22% cut. Most of the 33% token cut is cached input, the cheap term. Output, the expensive term, falls from 24k to 20k tokens. The compressor's joules are extra.

**Overlap.** Last-N already drops old tool bodies with a fixed marker, without a learned model. Pointers already keep file text out of the librarian session. CoACT adds a test that the next action is preserved, and it compresses at append time rather than by a fixed window.

**Integration.** The tool-output boundary, before the observation is stored on `SharedSubAgent`, behind a new registry key. v1 of the experiment does not train this compressor.

**Expected direction.** Lower cached and uncached input if the compressed observation stays a stable prefix. Output tokens move only a little, as in their table. Calls can fall if the agent stops re-reading. Joules move less than the token headline, and they move the wrong way if each compression rewrites the prefix or if the 4B compressor is called on the same GPU without its energy being counted.

**Recommendation.** Combine, as a later selector ablation on E1. Ship the heuristic first.

### 6.3 MessageSieve

**Mechanism.** MessageSieve (Nianhao You, Yubo Dong, Jun Wang, Hehe Fan, and Yi Yang; EMNLP 2026, pages 49544–49566, 24–29 October 2026; no preprint found) leaves the agent roster, the edges, the prompts, and the round count alone. Before a worker prompt is assembled, each incoming message gets a receiver-local state card. A relation check and an admission rule assign the original text (FULL), a compact evidence view (LITE), or omission (MUTE). There is no trained selector and no extra LLM call. Project page: <https://github.com/NianhaoYou/MessageSieve>.

**Reported saving.** On Qwen3-8B and Gemini 3.1 Flash-Lite, across GPQA, AQuA, MATH-500, LiveCodeBench, and MBPP+, the macro-average score rises 4.10 and 2.59 points over dense full communication, and evaluation tokens fall 19–49%. On Qwen3-8B MBPP+, pass@1 moves from 71.89 to 78.70 while evaluation tokens move from 3.55M to 2.88M. The unit is task score and evaluation tokens. The graph is a fixed multi-agent debate graph, not a coding star.

**Evidence limits.** No SWE-bench pair. "Evaluation tokens" is not split into cached, uncached, and output. Code-generation gains on MBPP+ do not say how a planner uses a navigator's file span.

**Overlap.** Delegation in `src/eval_pipeline/agents/mas/_delegation.py` already returns one child result to the parent. The librarian pointer path already withholds file text from the child and renders it for the parent once. MessageSieve adds a per-return decision about later copies of that result: keep the text, keep a card, or drop a return that a newer wake superseded. AgentDropout, which MessageSieve beats in their table, drops nodes and edges instead. That is the wrong granularity here.

**Integration.** The delegation return, in `delegate` and in `make_librarian_call`, before the string is inserted into the parent. The child's `SharedSubAgent.history` is not edited.

**Expected direction.** Parent input tokens fall, cached or uncached according to whether the card replacement is batched. Child tokens stay put. Output tokens fall only if the parent delegates less or writes a shorter plan. Calls fall only in that same case. Joules move with the parent's prefill, which is the smaller role after Librarian, so this is a smaller energy bet than E1 or E3.

**Recommendation.** Combine, as experiment E2. The first return that carries a harness-rendered file span stays FULL, because that span is the parent's only copy.

### 6.4 AgentDiet

**Mechanism.** AgentDiet (Yuan-An Xiao, Pengfei Gao, Chao Peng, and Yingfei Xiong; arXiv:2509.23586, September 2025; PACMSE/FSE, DOI 10.1145/3797084, received 22 December 2025) inserts a reflection call after each agent step. The reflector may rewrite only step `s−a`, and it sees only steps `s−a−b` through `s`. Steps at or under `θ` tokens are skipped. The chosen setting is `a=2`, `b=1`, `θ=500`, with GPT-5 mini as the reflector. Editing one lagged step leaves the KV cache of earlier steps valid, and it stops a bad reflection from erasing the latest step or the whole transcript. The agent itself, given an `erase` tool, mostly ignored the tool. Artifact: <https://figshare.com/s/5a8cce18f2eccb5db761>.

**Reported saving.** On Trae Agent with Claude 4 Sonnet and Gemini 2.5 Pro, over a 200-instance slice of SWE-bench Verified (100 instances were used for tuning and held out) and Multi-SWE-bench Flash, accumulated input tokens fall 39.9–59.7%. Agent cost falls 28.6–44.1% before the reflector and 21.1–35.9% after it. Pass rate stays within −1 to +2 points. The reflector keeps 22.6–30.8% of the tokens it processes (the paper's Keep% range of 69.2–77.4% removed). The unit is input tokens and API dollars. Output tokens stay close to the uncompressed agent in the hyperparameter study.

**Evidence limits.** The reflector is a frontier mini model, so its decode is a joule cost this stack would pay on the same GPU or would have to price in. The evaluation excludes the tuning slice. Cost is not energy. The fetched HTML still contains a template line dated September 2018; that line is not the issue date.

**Overlap.** The 500-character branch drop discards a whole low-information wake. Last-N masks old tool bodies every turn with a fixed string. AgentDiet rewrites one old step, two steps after it was produced, and it can shorten assistant text as well as tool output. The lag is the part worth copying. The reflector is the part to hold back: their own `erase` trial says the agent will not do this job reliably, and a second model spends output tokens to save input tokens.

**Integration.** `MemoryStrategy.render`, so the stored history can stay intact while the rendered prompt shows the lagged edit. A new strategy name, registered only on the experimental builders.

**Expected direction.** Uncached input spikes on the turn of the edit, then cached input falls on later turns if the edited step stays byte-stable. Output tokens of the agent stay about flat. Calls stay flat or rise if the agent re-fetches a deleted span, which their hyperparameter study saw as a step increase above 13% for the destructive Delete baseline. Joules fall only when the later cached-prefix savings and any avoided re-quoting exceed the one-time uncached rewrite plus any reflector.

**Recommendation.** Combine the lagged, single-step, thresholded edit in E1. Do not add the reflector until the heuristic arm's joule interval lies above zero.

### 6.5 SWE-Pruner

**Mechanism.** SWE-Pruner (Yuhang Wang, Yuling Shi, Mo Yang, Rongrui Zhang, Shilin He, Heng Lian, Yuting Chen, Siyu Ye, Kai Cai, and Xiaodong Gu; arXiv:2601.16746, first public 23 January 2026, revised 7 May 2026) sits on the tool boundary. File-reading commands return a raw span. The agent emits a goal hint ("focus on error handling"). A 0.6B skimmer, initialized from Qwen3-Reranker-0.6B and trained on about 61k synthetic line masks, keeps lines above a threshold and preserves line structure. Omitting the hint skips pruning. Code: <https://github.com/Ayanami1314/swe-pruner>.

**Reported saving.** On SWE-bench Verified with mini-swe-agent, tokens fall 23–38% across Claude Sonnet 4.5 and GLM-4.6, resolve rate rises 1.2–1.4 points, and rounds fall 18–26%. A figure caption cites a 39% token cut for Claude on that benchmark. On SWE-QA with OpenHands, tokens fall 29–54%. Read operations were 76.1% of tokens in their Claude trajectory sample. Single-turn LongCodeQA reaches up to 14.84× compression. The unit is tokens, rounds, and API dollars.

**Evidence limits.** The skimmer is a second model. Its cost is described as negligible relative to a frontier agent, which is a weaker claim on a 35B-class local model where the skimmer shares the GPU. Goal-hint generation is itself decoded text. Line scores can drop a line the next edit needs. There is no cached/uncached split and no joule series.

**Overlap.** Pointers already ask the librarian to name a path and a line range, and the harness renders that range. SWE-Pruner filters a coarse `cat` or `grep` before the agent sees it, using a learned goal. That is a different cut: it happens on the executor and the editor too, which still receive full tool bodies. RAG retrieves a static index. SWE-Pruner filters the live tool return.

**Integration.** The tool-output boundary, as an optional selector ablation of E1. The default arm uses the deterministic rules in Section 7. The skimmer is a separate arm, and its calls are logged in the same energy trace.

**Expected direction.** Uncached and cached input fall if the pruned body is what gets stored and the stored bytes then stay stable. Output can fall because rounds fall in their runs, which is the high-value path. Calls fall with rounds. Latency falls with rounds and rises by the skimmer's forward pass. Joules follow rounds only when the skimmer is metered.

**Recommendation.** Combine as an ablation, not as the default.

## 7. Three extensions

All three are new registry names. Existing names and their logs remain the baselines. Keyword arguments for the new behavior live on the new builders.

```mermaid
flowchart LR
  parent[Parent orchestrator]
  hist[SharedSubAgent history]
  tools[Tool boundary]
  parent -->|"delegation return"| cards[E2 evidence cards]
  hist -->|"render and compact"| prune[E1 stale observation prune]
  tools -->|"before exec"| gate[E3 execution ledger]
  cards --> parent
  prune --> hist
  gate --> tools
```

### 7.1 E1. Prefix-stable stale tool-output pruning

**Intent.** Persistent history keeps growing after the branch threshold, because a wake at or above 500 new characters is appended forever. E1 renders that history with stale tool observations replaced by the existing fixed marker `"[Observation elided — last-N policy]"` in `last_n_observation.py`. The stored transcript can keep the raw text for audit. The prompt sees the marker.

**v1 rules, no second model.**

- A file view is elided when a later observation covers the same path and line range, or when a post-edit view of that span already exists. A changed file with no newer view is kept.
- A test log is elided when it predates the latest edit.
- A duplicate command, matched on canonical arguments, keeps the latest observation.
- Observations at or under a character budget are left alone, matching AgentDiet's `θ`.
- The edit applies to observations at least `lag` steps behind the newest one, and only every `k` turns. Inside a batch the prefix before the first edited observation stays byte-stable.

**Registry.** `hyperagent_librarian_prune`, `boad_librarian_prune`, and `hyperagent_exec_librarian_prune`. The third arm puts the same strategy on the persistent executor so the lookup effect and the executor effect stay separable, as in `configs/experiments/exec_librarian_persist_100.yaml`.

**Hook.** `build_memory_strategy` in `src/eval_pipeline/agents/history/strategies/factory.py` gains a name that only the new builders request. `SharedSubAgent.invoke` already calls `strategy.render` before the run and `strategy.compact` after it.

**Ablations, after the v1 gate.**

| Factor | Arms |
|---|---|
| Target | Tool observations only; tool observations plus assistant tool arguments; delegation text left untouched in all arms |
| Trigger | Every turn; every `k` turns; only after a character budget |
| Budget | Marker threshold at 500 tokens of the target step, and a lower and a higher setting |
| Selector | Heuristic; AgentDiet reflector on one lagged step; SWE-Pruner goal hint plus the 0.6B skimmer |

The reflector and the skimmer are separate agents in the trace. Their tokens and joules count toward the episode.

### 7.2 E2. Evidence cards on delegation returns

**Intent.** Copy MessageSieve's FULL / LITE / MUTE decision onto the text a child returns to its parent. The child session is unchanged.

**Card.** Role, wake id, files touched, the child's one-line claim, and the wake id this return supersedes. LITE is that card and nothing else. MUTE omits the return. FULL is the current return string.

**Admission, no extra LLM call.**

- The first return that carries `pending_view_output` from `make_view_command_submit_tool` is FULL. That rendered span is the parent's only copy of the file text.
- A later return whose file set is covered by a FULL return still inside the parent's last N messages, with no freshness change on those files, is LITE.
- A return that repeats a LITE card already present, same files and same claim, is MUTE.
- Editor returns that include `git diff HEAD` stay FULL. The diff is the parent's patch evidence.

**Registry.** `hyperagent_librarian_cards` and `boad_librarian_cards`.

**Hook.** The return path in `src/eval_pipeline/agents/mas/_delegation.py` and `make_librarian_call` in `src/eval_pipeline/agents/mas/_librarian_role.py`.

### 7.3 E3. Execution-state gate

**Intent.** Copy Ledger's inform and govern paths, without a second model, onto bash and editor calls.

**State.** For each command: canonical arguments, target path, a generation counter bumped on edit, and the stored observation. The librarian's `ViewedLinesTracker` remains the lookup-side record. The gate is what the executor and the editor consult.

**Govern.** If the generation counter for the target is unchanged since the stored observation, return that observation and do not run the command. Always allow environment setup, the first reproduction of the issue, and a test or script after an edit. Cap refusals per task. After one refusal of a given command, the next attempt runs.

**Inform.** Append a short state block as the last item of the prompt. Do not rewrite earlier messages.

**Registry.** `hyperagent_librarian_ledger` and `boad_librarian_ledger`. A third key, `hyperagent_exec_librarian_ledger`, is the paired executor arm.

**Hook.** Beside `src/eval_pipeline/agents/stuck_detection.py`, called from the tool body before `docker.exec_shell`.

### 7.4 What each extension should do to the trace

Directions, not predicted magnitudes. "Down" means the paired mean versus the matched Librarian host.

| | Uncached input | Cached input | Output tokens | Calls | Latency | Joules |
|---|---|---|---|---|---|---|
| E1 heuristic, batched | Up on edit turns, down afterward if the prefix holds | Down after the prefix stabilizes | Down if the model stops quoting stale spans | Flat, or down if re-reads stop | Follows calls and output | Down only if the joule CI clears zero after the rewrite cost |
| E2 cards | Down on the parent if cards replace repeated returns | Down on the parent under the same condition | Down only if the parent delegates less | Flat | Small | Small, because the parent is the smaller role |
| E3 ledger | Down if repeated commands disappear | Flat, because the state block is a suffix | Down with fewer executor calls | Down | Down | Down if pass rate holds, because output dominates |

## 8. Recommended first experiment

Run E1 first, heuristic only, on `hyperagent_librarian_prune` and `boad_librarian_prune`.

E1 is the change that plugs into `MemoryStrategy` without a second model, and it is the change the measurement papers show can raise energy when the prefix is rewritten every turn. *The Physical Cost of Context* already reports that a last-five mask raised an energy proxy 125.6% while cutting prompt tokens. E1 exists to test whether a lagged, batched, fixed-marker edit avoids that inversion on this stack.

The gate for any learned selector, and for starting E3 as the next build, is a pass-rate non-inferiority call at the existing 2 percentage-point margin and a paired joule confidence interval that excludes zero in the saving direction. E3 has the higher ceiling, because it removes calls and output tokens rather than input tokens. It waits, because a wrong freshness decision hides a file the editor just changed, and because a joule-negative E1 would mean the history layer is the wrong place to spend the next GPU budget.

`hyperagent_exec_librarian_prune` is recorded in the same 100-task slice so an executor-only effect is visible. It is not required to pass the gate before the two librarian arms are interpreted.

## 9. Validation

The order matches the matrices already in `configs/experiments/`: a 100-task slice, then SWE-bench Verified, then SWE-bench-Live.

**Tasks and seeds.** The 100-task id list and the sampling note in `configs/experiments/librarian_ablation_100.yaml` (the `random.Random(42)` draw). Seeds 0 and 1 on that slice. Seed 0 only on the 500-task Verified run and on the Live run, using the Live id list from `configs/experiments/live_verified_100.yaml`. A second full-set seed is justified only when the 100-task joule interval crosses zero and the pass-rate gate holds.

**Model.** Qwen3.6-35B-A3B-FP8 first. That is the checkpoint whose A100 millijoules-per-token coefficients are in Section 3. The 27B checkpoint is a follow-up slice, not part of the gate.

**Arms on the 100-task slice.**

| Arm | Role |
|---|---|
| `hyperagent`, `boad` | Hosts without Librarian |
| `hyperagent_librarian`, `boad_librarian` | Persistent search, the primary control |
| `hyperagent_lastn`, `boad_lastn` | Fixed-window observation masking |
| `hyperagent_caveman`, `boad_caveman` | Answer-style compression |
| `hyperagent_librarian_rag`, `boad_librarian_rag` | Retrieval instead of persistent search |
| `hyperagent_librarian_prune`, `boad_librarian_prune` | E1 |
| `hyperagent_exec_librarian`, `hyperagent_exec_librarian_prune` | Persistence on the executor, with and without E1 |

E2 and E3 join this table only after E1's gate, each against `hyperagent_librarian` and `boad_librarian` on the same ids and seeds.

**Long-context slice.** From a finished `hyperagent_librarian` and `boad_librarian` log, take tasks in the top quartile of librarian-role input tokens. Freeze that id list before looking at the variant. This is the slice where persistent context growth is the known cost, reported as about a 21% librarian input increase in `docs/token-energy-followups.html`.

**Metrics, already on the turn record.** Pass or fail from the harness. `input_tokens`, `cached_tokens`, uncached as the difference, `output_tokens`, call count, `duration_seconds`, `cache_hit_ratio`, `joules`. Sum to the episode. A token drop whose uncached-input interval moves up, or whose joule interval includes zero, is a failed energy result.

**Statistics.** Reuse `analysis/significance/stats_table45.py`. Energy and output tokens already get `mean(base − variant)`, a paired bootstrap 95% interval, the paired median (`median_reduction`), and a Wilcoxon test. Pass rate already gets McNemar and a paired non-inferiority test at `NI_MARGIN = 0.02`. Add a 10% trimmed mean of the paired joule differences (drop the lowest and highest 5% of task-level differences) beside the mean and the median. The current script does not emit that trimmed mean. Compare only tasks valid in both arms (`eval_error is None` and at least one LLM call), which is the existing rule. One GPU, one episode at a time, with the prefix cache reset between episodes, as in `scripts/run_matrix.py`.

**E1 readout that clears the gate.** Pass rate non-inferior to the matched Librarian arm at 2 points on the 100-task slice, both seeds. Paired joule mean interval above zero on at least the librarian arms. Uncached input not increased on the post-edit turns taken together. The long-context quartile moves in the same direction as the full slice. The 500-task run and the Live run repeat the same tests. A pass on tokens with a joule interval that includes zero stops the selector ablations.

## 10. Bibliography

Intervention and measurement papers in the ranked matrix:

- Chen, Haorui, Yuancheng Zhu, Yitong Zhang, and Jia Li. *CoACT: Action-Preserving Observation Compression for Coding Agents.* arXiv:2607.02911, July 2026. <https://arxiv.org/abs/2607.02911>. Code: <https://github.com/TsinghuaISE/CoACT>.
- Cim, Musa, Burak Topçu, and Mahmut Kandemir. *Break Later or Never: Prefix-Preserving Context Compaction for Coding Agents.* Figshare preprint, 26 October 2026. DOI 10.6084/m9.figshare.34791231. ObsDrop code: <https://github.com/musacim/ObsDrop>.
- Hu, Yiran, Nan Jiang, Shanchao Liang, Anik Dey, Yi Wu, and Lin Tan. *Analyzing and Mitigating Cost-Inefficient Behaviors in Coding Agents.* arXiv:2609.30725, September 2026. <https://arxiv.org/abs/2609.30725>.
- Kovács, Ádám. *Squeez: Task-Conditioned Tool-Output Pruning for Coding Agents.* arXiv:2604.04979, 4 April 2026. <https://arxiv.org/abs/2604.04979>. Code: <https://github.com/KRLabsOrg/squeez>.
- Lindenbauer, Tobias, Igor Slinko, Ludwig Felder, Egor Bogomolov, and Yaroslav Zharov. *The Complexity Trap: Simple Observation Masking Is as Efficient as LLM Summarization for Agent Context Management.* arXiv:2508.21433, August 2025. <https://arxiv.org/abs/2508.21433>. Code: <https://github.com/JetBrains-Research/the-complexity-trap>.
- Liu, Shukai, Jian Yang, Bo Jiang, Yizhi Li, Jinyang Guo, Xianglong Liu, and Bryan Dai. *Context as a Tool: Context Management for Long-Horizon SWE-Agents.* arXiv:2512.22087, December 2025. <https://arxiv.org/abs/2512.22087>.
- Nguyen, Trang, Eulrang Cho, Bingqing Chen, and Tim Dettmers. *CliffCompaction: Cost-Efficient Compaction for Long-Horizon Coding Agents.* arXiv:2609.26779, 22 September 2026. <https://arxiv.org/abs/2609.26779>. Code: <https://github.com/nguyenvuthientrang/cliffcompaction>.
- Satish, Ritul, Prasoon Sinha, Akiho Kawada, and Neeraja J. Yadwadkar. *Beyond Token Savings: A Systematic Study of Context Compression in LLM Agents.* arXiv:2609.32961, 26 September 2026. <https://arxiv.org/abs/2609.32961>.
- Wang, Yuhang, Yuling Shi, Mo Yang, Rongrui Zhang, Shilin He, Heng Lian, Yuting Chen, Siyu Ye, Kai Cai, and Xiaodong Gu. *SWE-Pruner: Self-Adaptive Context Pruning for Coding Agents.* arXiv:2601.16746, 23 January 2026. <https://arxiv.org/abs/2601.16746>. Code: <https://github.com/Ayanami1314/swe-pruner>.
- Wang, Zehao, Yisen Xu, Chenglin Li, Chao Peng, Bram Adams, Ahmed E. Hassan, and Tse-Hsun Chen. *Turning Interaction History into Execution State: A Runtime Layer for Long-Horizon Coding Agents.* arXiv:2608.00808, August 2026. <https://arxiv.org/abs/2608.00808>.
- Wang, Zhexuan, Yutong Wang, Xuebo Liu, Liang Ding, Miao Zhang, Jie Liu, and Min Zhang. *AgentDropout: Dynamic Agent Elimination for Token-Efficient and High-Performance LLM-Based Multi-Agent Collaboration.* ACL 2025, pages 24013–24035. Preprint arXiv:2503.18891, March 2025. <https://aclanthology.org/2025.acl-long.1170/>. Code: <https://github.com/wangzx1219/AgentDropout>.
- Xiao, Yuan-An, Pengfei Gao, Chao Peng, and Yingfei Xiong. *Reducing Cost of LLM Agents with Trajectory Reduction* (AgentDiet). arXiv:2509.23586, September 2025. PACMSE/FSE, DOI 10.1145/3797084, received 22 December 2025. <https://arxiv.org/abs/2509.23586>. Artifact: <https://figshare.com/s/5a8cce18f2eccb5db761>.
- You, Nianhao, Yubo Dong, Jun Wang, Hehe Fan, and Yi Yang. *MessageSieve: Runtime Message Pruning for Accurate and Efficient LLM-Based Multi-Agent Communication.* EMNLP 2026, pages 49544–49566, 24–29 October 2026. <https://aclanthology.org/2026.emnlp-main.2179/>. Code: <https://github.com/NianhaoYou/MessageSieve>.
- Yu, Zhongming, Yitong Ma, Hengjia Yu, Boqin Yuan, Xiangye Lin, Hejia Zhang, and Jishen Zhao. *The Physical Cost of Context: Quality-Constrained Resource Accounting for Coding Agents.* arXiv:2610.34763, 26 October 2026. <https://arxiv.org/abs/2610.34763>. Artifact named in the paper: <https://github.com/sysevol-ai/CodeNib>.
- Zhang, Xuan, Longtao Zheng, Cunxiao Du, Bo An, and Xin Dong. *AutoCompact: Learning When to Compact Context in Long-Horizon Coding Agents.* arXiv:2610.02163, 1 October 2026. <https://arxiv.org/abs/2610.02163>.

Stack this memo is scored against:

- *Long Live the Librarian! A Persistent Search Sub-Agent for Energy-Efficient Multi-Agent Software Engineering Systems.* arXiv:2605.27787, EMNLP 2026. Implementation in this repository.

## Appendix A. Rejected, adjacent, and unscored in-window papers

These were read far enough to place them. They are not in the ranked 15.

| Paper | First public | Why it is here |
|---|---|---|
| SWE-Pruner Pro (arXiv:2607.18213, July 2026) | Preprint | A keep/prune head on the agent's hidden states. Up to 39% tokens and, on one backbone, +3.8 resolve points on SWE-bench Verified. Requires activations this vLLM path does not expose. Reject for the experimental-variant route. |
| FOCUS (arXiv:2609.37590, September 2026) | Preprint | Training-free compression by draft-model rollouts. Peak context −48% on tool, QA, web, and dialogue tasks. The extra rollouts spend the output tokens this stack is trying to save. Reject. |
| HALT (Tang et al., EMNLP 2026, 2026.emnlp-main.1012, 24–29 Oct 2026) | Proceedings. The anthology page still says the code URL is the placeholder "URL" | A difficulty router plus clause pruning and early halt. Prompt tokens −94.3% and completion tokens −98.9% on GSM8K, MMLU, and MMLU-Pro. The tasks and the debate loop do not transfer to a coding star. Reject as a method. The early-halt idea is already covered, at coding-agent granularity, by Ledger. |
| Adaptive Graph Pruning (arXiv:2506.02951, June 2025) | Preprint | Trains a hard prune of agent count and a soft prune of edges. Token cuts above 90% are reported on reasoning suites. Same granularity mismatch as AgentDropout. Reject. |
| DySCo (arXiv:2606.01828, June 2026) | Preprint | Trust-weighted sparse debate with early stop on consensus entropy. Math, logic, and factual QA. Reject for domain. |
| SID (arXiv:2510.06843, October 2025) | Preprint | Early exit of a confident debater, plus attention-based compression of the debate. Reject for domain, and the attention path needs internals. |
| ACON (Kang et al., arXiv:2510.00615, 1 October 2025) | Preprint | Failure-driven compression guidelines, distilled into a smaller compressor. Peak tokens −26% to −54% on AppWorld, OfficeBench, and multi-objective QA. Code: <https://github.com/microsoft/acon>. Not a SWE-bench pair, and the compressor is another model. Defer. |
| SEDM (arXiv:2509.09498, 11 September 2025) | Preprint | Selective write admission for long-term multi-agent memory. The store is cross-episode memory, which this harness does not keep. Reject for scope. |
| Context Compression for LLM Agents (Wang et al., EMNLP 2026, 2026.emnlp-main.2396, pages 54460–54488) | Proceedings, 24–29 Oct 2026 | Survey. Used for the target / mechanism / control split in Section 4. Not a method. |
| Rethinking the Evaluation of Efficiency Methods for Multi-Agent Systems (EMNLP 2026, 2026.emnlp-main.798) | Proceedings, 24–29 Oct 2026 | A random prune often matches published communication-pruning gains on easy graphs. Read as a warning on AgentDropout-style numbers, not as a Librarian method. |
| Re-Reading Is Not Free (Vartziotis et al., arXiv:2611.20873) | 16 November 2026 | In window. One engineer's Claude Code trace: 94.8% of API tokens are cached reads. The cache-aware estimator is unvalidated on long cached contexts, and the transcripts are withheld. It argues for counting cached reads. It does not propose a controllable policy. Weighted score, under the same rubric, is about 3.8 (fit 3, novelty 2, evidence 5, joule 4, burden 8), below AgentDropout, so it stays out of the matrix. |
| AgentPrune / Cut the Crap (Zhang et al., arXiv:2410.02506) | 3 October 2024 preprint; ICLR 2025 | Adjacent prior work. First public before 16 November 2024. One-shot spatial-temporal edge pruning. MessageSieve's critique of this class is the one used in Section 4. |

SafeSieve (AAAI 2026), cited by MessageSieve as a structural-pruning baseline, is the same class as AgentPrune and AgentDropout. It was not re-implemented or re-scored here.

## Appendix B. Date-gate log

Checked with the arXiv Atom feed on 19 November 2026:

- arXiv:2611.22238, *Context Has a Price*, `published` 2026-11-17T05:38:53Z. Excluded from the matrix, the bibliography of primary evidence, and the experiment design. Its finding, that last-N masking can raise cost once cached tokens are discounted, is already carried inside the window by Yu et al., arXiv:2610.34763.
- arXiv:2611.20873, *Re-Reading Is Not Free*, `published` 2026-11-16T10:48:02Z. Kept, as Appendix A.
- arXiv:2610.34763, *The Physical Cost of Context*, `published` 2026-10-26T03:07:29Z, `updated` 2026-11-04T19:29:40Z. Rank 10.
- arXiv:2610.02163, *AutoCompact*, `published` 2026-10-01T17:54:34Z. Rank 14.
