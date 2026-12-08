"""Paired bootstrap: the difference between two variants on the same questions, with an interval."""

import pytest

from evals.bootstrap import paired_bootstrap, paired_scores


def test_only_questions_scored_in_both_reports_are_paired() -> None:
    baseline = {"Q1": 1.0, "Q2": 0.0, "Q3": None, "Q4": 1.0}
    candidate = {"Q1": 1.0, "Q2": 1.0, "Q3": 1.0, "Q5": 0.0}

    assert paired_scores(baseline, candidate) == [("Q1", 1.0, 1.0), ("Q2", 0.0, 1.0)]


def test_identical_scores_give_a_zero_difference_and_a_zero_interval() -> None:
    pairs = [("Q1", 1.0, 1.0), ("Q2", 0.0, 0.0), ("Q3", 1.0, 1.0)]

    result = paired_bootstrap(pairs, seed=1, resamples=200)

    assert result.difference == 0.0
    assert (result.low, result.high) == (0.0, 0.0)


def test_the_difference_is_candidate_minus_baseline_over_the_pairs() -> None:
    # Candidate fixes 3 of 4 questions and breaks none: +0.75.
    pairs = [("Q1", 0.0, 1.0), ("Q2", 0.0, 1.0), ("Q3", 0.0, 1.0), ("Q4", 1.0, 1.0)]

    result = paired_bootstrap(pairs, seed=1, resamples=500)

    assert result.pairs == 4
    assert result.baseline_mean == 0.25
    assert result.candidate_mean == 1.0
    assert result.difference == 0.75
    assert 0.0 <= result.low <= 0.75 <= result.high <= 1.0


def test_a_candidate_that_only_improves_has_an_interval_above_zero() -> None:
    pairs = [(f"Q{i}", 0.0, 1.0) for i in range(10)] + [(f"R{i}", 1.0, 1.0) for i in range(30)]

    result = paired_bootstrap(pairs, seed=7)

    assert result.low > 0


def test_mixed_changes_that_cancel_out_give_an_interval_across_zero() -> None:
    better = [(f"B{i}", 0.0, 1.0) for i in range(5)]
    worse = [(f"W{i}", 1.0, 0.0) for i in range(5)]
    same = [(f"S{i}", 1.0, 1.0) for i in range(20)]

    result = paired_bootstrap(better + worse + same, seed=7)

    assert result.low < 0 < result.high


def test_the_same_seed_gives_the_same_interval() -> None:
    pairs = [("Q1", 0.0, 1.0), ("Q2", 1.0, 0.0), ("Q3", 0.0, 1.0), ("Q4", 1.0, 1.0)]

    assert paired_bootstrap(pairs, seed=3) == paired_bootstrap(pairs, seed=3)


def test_no_pairs_is_an_error() -> None:
    with pytest.raises(ValueError, match="no questions"):
        paired_bootstrap([], seed=1)
