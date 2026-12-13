# Why Reprise missed the pilot energy gate

Reprise's ledger produced very little reuse, while its trajectories generated more output and processed more uncached input than Caveman + Librarian. The existing 100 matched H200 episodes are sufficient for this diagnosis. No new Caveman matrix is needed.

## Observed cost

| Measure, 100 episodes | Caveman + Librarian | Reprise | Change |
| --- | ---: | ---: | ---: |
| Resolved | 71 | 71 | 0 |
| Mean clean GPU energy | 16.44 kJ | 19.63 kJ | +19.4% |
| Model calls | 10,055 | 9,699 | −3.5% |
| Output tokens | 2,145,449 | 2,532,571 | +18.0% |
| Uncached input tokens | 10,768,260 | 15,483,734 | +43.8% |
| Cached input tokens | 250,821,120 | 226,949,184 | −9.5% |
| Cached fraction of input | 95.88% | 93.61% | −2.27 percentage points |
| Output tokens per model call | 213.4 | 261.1 | +22.4% |

The paired 95 percent interval puts Reprise's energy increase at 2.7 to 39.3 percent. There were seven unique successes per method. Equal resolve counts do not mean they solved identical tasks.

The issue analyzer accounts for 179.2 kJ of the 318.5 kJ aggregate extra energy (56.2 percent), the orchestrator for 92.2 kJ, and the Librarian for 47.2 kJ. Each role made fewer calls but generated more output. In particular, issue analyzer output rose from 1.113 million to 1.371 million tokens. This is not primarily an increase in the number of calls.

The 64 tasks both methods solved account for 257.0 kJ, or 80.7 percent of the net excess. The 22 tasks both failed account for 64.0 kJ. The two groups of unique successes largely offset each other in energy. Extra spending therefore did not primarily buy extra resolves.

Reprise used more energy on 64 of 100 tasks. Its five largest excesses sum to 235.7 kJ, 74.0 percent of the net excess after savings on other tasks:

| Task | Extra Reprise energy | Extra output tokens | Outcome |
| --- | ---: | ---: | --- |
| `django__django-16032` | 70.7 kJ | 78,043 | Both pass |
| `mwaskom__seaborn-3069` | 53.5 kJ | 53,580 | Both pass |
| `django__django-15503` | 46.4 kJ | 60,285 | Caveman only passes |
| `pylint-dev__pylint-7080` | 32.7 kJ | 42,694 | Both fail |
| `sphinx-doc__sphinx-9229` | 32.3 kJ | 38,185 | Both fail |

These are useful trace inspection cases, not grounds for excluding expensive tasks.

## Why reuse was rare

There were 9,144 wrapped tool decisions. Of these, 7,357 (80.5 percent) bypassed the ledger and invalidated its entries. There were 1,663 cache misses, 114 executions after the single replay allowance was spent, and only ten replays (0.11 percent of decisions), across six tasks.

The implementation only recognizes a narrow set of simple reads and test commands. The actual trajectories commonly use commands outside that grammar:

1. 5,054 bypasses began with `cd`. For example, `cd /testbed && sed -n '144,165p' tests/queries/models.py` invalidates the ledger even though its visible purpose is a file view. Among these compound commands, the first word after the first `&&` was `python` 2,274 times, `git` 1,092 times, `grep` 583 times, and `python3` 549 times. These text counts are not a determination that the commands are safe to cache.
2. Another 1,162 bypasses began directly with `grep`, and 280 with `find`. Ordinary search traffic therefore clears previous entries too.
3. Eligible reuse requires an exact tool, argument, working directory, and role match within the current generation. Different view ranges and semantically similar commands do not match. A write or an unknown command in any role clears the entries for all roles.
4. No decision received the `test_execution` reason. The pilot did not exercise the recognized test reuse path. Common commands such as `cd /testbed && python tests/runtests.py ...` fall outside its test grammar.
5. There were 51 reexecutions of an exact same-role fingerprint after an earlier successful-looking eligible execution in an older generation. These are diagnostic candidates, not 51 proven safe replay opportunities: intervening commands may have changed the workspace.

Only two of the ten replays were shell reads. Eight were editor views. Returning an existing tool result still requires the model call that requested the tool; it returns the original result rather than shortening it. Tool reuse can save execution time, but it does not directly remove a model request or reduce the next observation's token count. GPU savings require a beneficial change in the subsequent trajectory.

## What remains uncertain

Summary text appeared in 1,728 model prompts (17.8 percent of calls), totaling 430,846 characters and 2,692 listed entries. The mean summary was about 249 characters. Character counts do not give exact token costs.

The logs establish that Reprise generated more output and had lower input cache reuse. They do not isolate whether the summaries caused either change. Longer responses, different tool sequences, task difficulty, and the timing of generation changes are entangled. The current comparison enables both replay and summaries at once. It cannot assign an energy cost to either component independently. Separate reasoning token counts are not available in these logs.

## Next experiment

Keep the current pilot as a failed energy result and retain the H200 controls. Do not advance Reprise to 500 tasks or launch a replacement Caveman matrix.

The smallest useful diagnostic change is a separately named arm with the same ledger and summaries disabled. It would isolate the effect of adding summaries relative to the current Reprise arm, subject to trajectory variability. A summary-only arm with replay disabled would complete the component ablation. Use the largest overhead cases above for an initial diagnostic check, then use the complete fixed 100 task slice before making an energy or resolve claim. Selected cases cannot pass the formal gate.

Treat broader replay eligibility as a separate design decision. Preserving entries across commands whose side effects are unknown would weaken the present correctness contract. Any extension needs explicit handling of working directory changes, pipelines, redirection, writes, and test freshness. It should not be combined with the summary ablation, because that would obscure which change helped.

No agent behavior was changed during this diagnosis.

## Reproduction and validation

The [machine readable diagnosis](reprise-diagnosis.json) includes per-role measurements, every paired task difference, decision counts, example bypasses, and all ten replay references. It was generated with:

```bash
.venv/bin/python -m analysis.diagnose_reprise \
  configs/experiments/reprise_100.yaml logs/reprise_100 \
  /data/temi/librarian-research/reprise-caveman-reeval.IuTngm \
  > docs/research/reprise-diagnosis.json
```

The analyzer checks historical serving/base compatibility and requires all matched episodes with valid energy and evaluation outcomes. Episode totals agree with the [complete pilot report](reprise-100-gate.json). Summed per-role joules agree with episode totals within 0.005 J per arm, from rounding. Two focused tests cover role-specific recurrence, failed commands, and summary character counting.
