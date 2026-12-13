# Fresh Caveman comparison on 500 tasks

Status: prepared but not queued. **Backbone change (2026-12-12):** this protocol was frozen on Qwen3.6-35B-A3B, which the project no longer uses. The matrix now names Gemma 4 26B A4B, so the [source checksum file](caveman-500.sha256) no longer matches and the pilot figures below are Qwen results. Freeze it again on the new backbone before any dispatch. The current work reuses the existing H200 controls for the [Reprise diagnosis](reprise-diagnosis.md). No additional Caveman matrix is required. The commands below are retained as an optional future protocol.

The recovered [100 task pilot](reprise-100.md) gives Caveman + Librarian 71 resolves against 68 for historical BOAD Librarian, with 21.1 percent mean clean GPU energy savings (paired 95 percent interval 6.4 to 35.0 percent). This clears the pilot gate. Reprise still misses its energy gate and remains at the pilot stage.

## Frozen comparison

Use [caveman_500.yaml](../../configs/experiments/caveman_500.yaml). It contains the same 500 task IDs and base settings as `reprise_500.yaml`, seed 0, with exactly two existing methods:

| Control | Candidate | Episodes |
| --- | --- | ---: |
| `boad_librarian` | `boad_librarian_caveman` | 500 per method |

Both arms run fresh into `logs/caveman_500`. Historical pilot episodes are not copied into this directory. Keep the existing methods unchanged throughout the run. The [source checksum file](caveman-500.sha256) records the prepared Python adapters, runner, serving scripts, reproduction lock, package manifest, and matrix. From the repository root, verify it before dispatch and after completion:

```bash
sha256sum --check docs/research/caveman-500.sha256
```

Keep the same locked serving image, model revision, GPU type, and serving flags across all workers and both arms. The runner records serving fingerprints and refuses mixed fingerprints. Preserve the dispatch log and `logs/caveman_500/_manifest.json` with the results. The checksum file records local source content, including existing uncommitted changes, rather than treating the current Git commit as a complete snapshot.

## Dispatch

Use an available dedicated worker pool, with exactly one URL for each vLLM worker and no other agents using those workers. The command below uses one worker sequentially; substitute its URL if needed. The server must expose `/energy`, `/experiment-info`, and prefix cache reset. Start workers using the existing [serving instructions](../../scripts/serving/AGENTS.md).

Check the 1,000 episode plan without contacting a server:

```bash
.venv/bin/python scripts/run_matrix.py \
  --spec configs/experiments/caveman_500.yaml \
  --urls http://localhost:8000/v1 \
  --log-dir logs/caveman_500 \
  --reset-prefix-cache --no-distributed --dry-run --no-probe
```

Dispatch from a persistent terminal once the dedicated worker is ready:

```bash
mkdir -p /data/temi/librarian-research/caveman-500
sha256sum --check docs/research/caveman-500.sha256 && \
.venv/bin/python -u scripts/run_matrix.py \
  --spec configs/experiments/caveman_500.yaml \
  --urls http://localhost:8000/v1 \
  --log-dir logs/caveman_500 \
  --reset-prefix-cache --no-distributed --eval-pool-size 2 \
  > /data/temi/librarian-research/caveman-500/dispatch.log 2>&1
```

The formal command probes the server. Rerunning it resumes completed episodes. Do not run a second dispatcher against the same worker. Evaluation uses a separate pool of two Docker jobs; inference remains one episode per worker.

## Analysis and decision

After both arms finish:

```bash
.venv/bin/python -m analysis.compare_caveman \
  configs/experiments/caveman_500.yaml logs/caveman_500 \
  > /data/temi/librarian-research/caveman-500/gate.json
```

Exit status 0 means the gate passes, 1 means it misses, and 2 means the inputs are invalid or incomplete. The analyzer requires all 500 matched pairs, valid clean joules and outcomes, and a matching matrix manifest whose dispatches all used prefix resets and the same serving fingerprint. Evaluation infrastructure failures must be recovered before analysis; they are not silently dropped. Agent aborts count as unresolved episodes.

Apply the same gate used in the pilot: candidate resolve count at least equals control, mean clean GPU energy falls by at least 10 percent, and the paired bootstrap 95 percent interval for energy savings is above zero. Report exact McNemar results alongside resolve counts without interpreting a nonsignificant result as proof of equivalence. If the gate misses, inspect paired failures and energy outliers before changing the method. Do not tune during this comparison.
