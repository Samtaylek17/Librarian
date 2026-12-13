# Reprise on the 100 task pilot

Reprise resolved 71 of 100 tasks against 68 of 100 for historical H200 BOAD Librarian. Mean clean GPU energy fell by 5.8 percent, with a paired 95 percent interval for savings of −11.7 to 22.5 percent. The result missed the prespecified energy gate. Eight tasks were resolved only by Reprise and five only by BOAD Librarian (exact McNemar p = 0.581).

| Method | Pass | Mean output tokens | Mean clean GPU energy | Mean LLM calls | Agent aborts |
| --- | ---: | ---: | ---: | ---: | ---: |
| BOAD + Librarian | 68.0% (68/100) | 26.8K | 20.8 kJ | 116 | 2 |
| Reprise | 71.0% (71/100) | 25.3K | 19.6 kJ | 97 | 2 |
| BOAD + Caveman + Librarian | 71.0% (71/100) | 21.5K | 16.4 kJ | 101 | 1 |

All eight saved Caveman patches now have valid evaluations, five passes and three failures. The complete paired results replace the earlier 92 task subset. Reassessment retained the original inference measurements. No tasks remain excluded for evaluation infrastructure errors.

On all 100 tasks, Caveman + Librarian resolved 71 versus 68 for historical BOAD Librarian. Eight tasks were resolved only by Caveman and five only by BOAD Librarian (exact McNemar p = 0.581). Mean clean GPU energy fell by 21.1 percent, with a paired 95 percent interval for savings of 6.4 to 35.0 percent. Caveman clears the pilot gate: resolve count does not fall, mean energy savings reach 10 percent, and the interval is above zero. This does not establish a statistically significant resolve rate improvement.

Reprise used 19.4 percent more energy than Caveman on these 100 tasks. Both resolved 71 tasks, with seven unique successes each. Reprise recorded ten replays across the pilot and still misses its energy gate. The comparison does not isolate the cost or benefit of the prompt summary. See also the separate [Thrift result](thrift-500.md).

The [machine readable report](reprise-100-gate.json) records the complete analysis. Controls are historical, with matching base settings and serving fingerprints checked by the analyzer. The [paired diagnosis](reprise-diagnosis.md) examines Reprise overhead using these existing H200 controls. No new Caveman matrix is needed for this work. Reprise does not advance to 500 tasks on this result.

## Reproduce the recovered evaluations and analysis

Each of the eight infrastructure failures has a saved patch. The staging directory below contains writable copies of those eight episode files and links to the other historical controls. The reevaluator writes the new outcomes into the copies and retains the original inference measurements.

Recovery is complete. The following command records how the saved patches were reevaluated, and need not be run again. From the repository root:

```bash
controls=/data/temi/librarian-research/reprise-caveman-reeval.IuTngm
find "$controls" -type f -name 'SWEBenchEvaluator_*.json' -print0 |
  xargs -0 -r .venv/bin/python scripts/reevaluate.py --apply --parallel 2 --path
```

Then run the paired analysis:

```bash
.venv/bin/python -m analysis.compare_reprise \
  configs/experiments/reprise_100.yaml logs/reprise_100 \
  --controls-dir /data/temi/librarian-research/reprise-caveman-reeval.IuTngm
```

Read `caveman_vs_boad_librarian` for the Caveman comparison. The recovered report has `eligible_for_pilot_gate: true` and `passes: true`. The process exit code continues to reflect the Reprise gate.
