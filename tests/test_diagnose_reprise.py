import json

from analysis.diagnose_reprise import MARKER, inspect_episode


def test_counts_observed_recurrence_without_cross_role_inference(tmp_path):
    def turn(role, action, reason, generation, exit_code=0):
        return {
            "agent_type": role,
            "llm_stats": {"input_tokens": 100, "cached_tokens": 60, "output_tokens": 10, "joules": 2},
            "observations": [{
                "tool_name": "bash", "args": {"command": "cat file.py"},
                "exec_stats": {"exit_code": exit_code},
                "ledger_decision": {
                    "action": action, "reason": reason, "generation": generation,
                    "fingerprint": "read-fingerprint",
                },
            }],
        }

    turns = [
        turn("reader", "execute", "cache_miss", 0),
        turn("other", "execute", "cache_miss", 1),
        turn("reader", "execute", "cache_miss", 1),
        turn("reader", "replay", "cached_success", 1),
        turn("failed", "execute", "cache_miss", 0, exit_code=1),
        turn("failed", "execute", "cache_miss", 1),
    ]
    path = tmp_path / "episode.json"
    path.write_text(json.dumps({"llm_calls": turns}))
    report = inspect_episode(path)
    assert report["recurrence"]["same_role_success_reexecuted_after_invalidation"] == 1
    assert report["recurrence"]["successful_eligible_executions"] == 4
    assert len(report["replays"]) == 1
    assert report["roles"]["reader"]["uncached_tokens"] == 120
    assert report["roles"]["reader"]["joules"] == 6


def test_summary_counts_exclude_following_prompt_text(tmp_path):
    summary = MARKER + "\ncat x | successful | reader:0 | available to replay"
    path = tmp_path / "episode.json"
    path.write_text(json.dumps({"llm_calls": [{
        "agent_type": "reader", "llm_stats": {},
        "raw_prompt": summary + "<|im_end|>\n<|im_start|>assistant\n",
    }]}))
    # Empty stats do not represent a measured model call.
    assert not inspect_episode(path)["summaries"]
    data = json.loads(path.read_text())
    data["llm_calls"][0]["llm_stats"] = {"input_tokens": 100}
    path.write_text(json.dumps(data))
    summaries = inspect_episode(path)["summaries"]
    assert summaries["calls_with_summary_marker"] == 1
    assert summaries["summary_characters"] == len(summary)
    assert summaries["summary_entries"] == 1
