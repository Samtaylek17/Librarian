# 0003. Reprise

**Status**: In Progress

## Summary

Reprise combines BOAD Librarian's full Caveman prompt with a short record of recent tool results. It is a separate experiment from Thrift, which saved energy but missed the resolve rate target.

## Requirements

- **AC-1**: The `reprise` key selects full Caveman and the episode ledger, with the normal model output budget. Historical methods stay available as controls.
- **AC-2**: Each successful eligible result can replay once per role and workspace generation. A write, unknown command, or real test invalidates existing entries across roles. A failed command never becomes a reusable result.
- **AC-3**: Prompt summaries preserve the preceding input and contain at most eight entries and 1,500 characters. Observation metadata identifies the decision, its reason, and the source of any replay.
- **AC-4**: On the same task IDs and seed, Reprise must resolve at least as many tasks as fresh BOAD Librarian, save at least 10 percent in mean clean joules, and have a paired 95 percent interval above zero for energy savings.

## Decision

Supersede [spec 0002](0002-standalone-call-skip-shorten/index.md) as the design for the next energy experiment. Keep Thrift as a measured historical arm. The ledger uses one episode scoped generation and derives the cache key from the active role, tool arguments, and working directory. It uses the original tool output and exit status, and traces the source using the logged tool call ID. Ordinary tool execution is the fallback if the cache cannot decide.

Reprise uses current role evidence in the prompt and logs reuse separately from model inference. Replaying a shell result saves a tool invocation. Any GPU savings from the ledger must appear in the paired measurements, for example through fewer model calls. Cached test success is historical evidence and can conceal test flakiness for one retry.

## Build and verify

1. Preserve the Thrift experiment and its provenance in the [research results](../research/thrift-500.md).
2. Wire the registry, tool adapters, prompt suffix, and observation log. Verify controlled reuse, invalidation, fallback, and compatibility with the historical arms.
3. Run the 100 task matrix with the BOAD Librarian and Caveman controls. Apply the gate in `analysis.compare_reprise`. If it passes, freeze the implementation and run the 500 task matrix against BOAD Librarian. If a gate misses, diagnose the paired outcomes before changing the method.

The initial dispatch uses one worker and resets prefix caching before each episode. Its [dispatch log](/data/temi/librarian-research/reprise/dispatch.log) records the source hash and serving fingerprint. The task logs and gate reports are under `/data/temi/librarian-research/reprise`.

## References

- [Turning Interaction History into Execution State](https://arxiv.org/abs/2608.00808)
- [Caveman](https://github.com/JuliusBrussee/caveman)
- [Long Live the Librarian](https://arxiv.org/abs/2605.27787)
- [The Physical Cost of Context](https://arxiv.org/abs/2610.34763)
