"""episode_meta must not read a mid-run .partial.json over the final episode file."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from episode_meta import _collect_episode_paths  # noqa: E402


def test_partial_snapshot_loses_to_final_even_when_name_sorts_later(tmp_path):
    d = tmp_path / "matrix" / "task" / "thrift_seed0"
    d.mkdir(parents=True)
    final = d / "SWEBenchEvaluator_task_BOADLibrarianMASRunner_20261127_082556.json"
    partial = d / "SWEBenchEvaluator_task_BOADLibrarianMASRunner_20261127_082900.partial.json"
    final.write_text("{}")
    partial.write_text("{}")

    assert _collect_episode_paths((tmp_path,)) == [final]


def test_directory_with_only_partial_is_skipped(tmp_path):
    d = tmp_path / "matrix" / "task" / "thrift_seed0"
    d.mkdir(parents=True)
    (d / "SWEBenchEvaluator_task_X_20261127_082900.partial.json").write_text("{}")

    assert _collect_episode_paths((tmp_path,)) == []
