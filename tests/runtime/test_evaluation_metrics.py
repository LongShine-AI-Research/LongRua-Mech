from dataclasses import replace

import pytest

from longmech.evaluation import EpisodeMetrics, compare_runs, summarize


def test_retry_deduplication_preserves_the_first_logged_outcome():
    first = EpisodeMetrics("left", "sim", "case", environment_success=False, env_steps=80)
    retry = replace(first, attempt=1, environment_success=True, env_steps=5)
    second = replace(first, repeat_index=1, environment_success=None, env_steps=None)
    assert summarize((retry, second, first, first)) == {
        "episodes": 2,
        "known": 1,
        "unknown": 1,
        "successes": 0,
        "success_rate": 0,
        "mean_env_steps": 80,
        "mean_turns": None,
        "mean_wall_time_s": None,
        "mean_score": None,
    }
    with pytest.raises(ValueError, match="conflicting metrics"):
        summarize((first, replace(first, environment_success=True)))


def test_paired_comparison_matches_repeats_and_keeps_unknowns_out_of_bootstrap():
    a = EpisodeMetrics("left", "sim", "case", seed=10, layout=1, environment_success=False)
    b = replace(a, system="right", environment_success=True)
    left = [a, replace(a, repeat_index=1, environment_success=None), replace(a, layout=2)]
    right = [b, replace(b, repeat_index=1), replace(b, layout=3)]
    result = compare_runs(left, right, samples=30)
    assert result["pairs"] == 2
    assert result["known_pairs"] == 1
    assert result["left_only"] == result["right_only"] == 1
    assert result["success_delta"] == 1
    assert result["success_delta_interval"] == (1.0, 1.0)
    assert compare_runs(reversed(left), reversed(right), samples=30) == result
