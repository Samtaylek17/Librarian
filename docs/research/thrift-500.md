# Thrift on SWE-bench Verified

Thrift reduced mean clean GPU energy by 18.6 percent and reduced the resolve rate by 5.4 percentage points in a paired comparison on 500 tasks, seed 0, using Qwen3.6 35B A3B FP8.

| Arm | Resolved | Resolve rate | Mean clean GPU energy |
| --- | ---: | ---: | ---: |
| BOAD Librarian, matched logs | 345 / 500 | 69.0% | 18.57 kJ |
| Thrift | 318 / 500 | 63.6% | 15.11 kJ |

The arms both resolved 291 tasks. Thrift alone resolved 27, BOAD Librarian alone resolved 54, and neither resolved 128. The two sided exact McNemar test gave p = 0.004. The historical published results table separately reports 71.0 percent and 27.78 kJ for BOAD Librarian. The numbers above use the matched episode files.

## Reproducibility

The [matrix](../../configs/experiments/thrift_500.yaml) specifies the tasks. The comparison can be reproduced from the project root with `python analysis/compare_thrift_100.py logs/thrift_500`.

The local research volume at `/data/temi/librarian-research/thrift-500` holds the comparison output, checksums, and two Zstandard archives. Each archive contains 500 final episode JSON files and its source manifest, using repository relative paths. Both archives were verified byte for byte against the originals. This is a second local volume copy.

| Archive | SHA-256 |
| --- | --- |
| `thrift.tar.zst` | `6f815377fd4c5dea379b8318142aefda9b1aef100f13f486845f084f5390fdfa` |
| `boad_librarian.tar.zst` | `d40bf056f58c5984e9d893f49f583ff24400e189a9390e994c330818ce25ef63` |
