"""Cohen's kappa and its bootstrap interval, checked on examples worked out by hand."""

import pytest

from evals.agreement import Confusion, bootstrap_kappa_interval, cohens_kappa, confusion_of

P, F = True, False  # pass, fail


def test_perfect_agreement_is_one() -> None:
    assert cohens_kappa([P, F, P, F], [P, F, P, F]) == 1.0


def test_worked_example() -> None:
    # Agree on 3 of 4: observed 0.75. Judge passes 2 of 4, human 1 of 4, so chance agreement
    # is 0.5 * 0.25 + 0.5 * 0.75 = 0.5, and kappa = (0.75 - 0.5) / (1 - 0.5) = 0.5.
    assert cohens_kappa([P, P, F, F], [P, F, F, F]) == pytest.approx(0.5)


def test_agreement_no_better_than_chance_is_zero() -> None:
    # Observed 0.5, both pass half: chance is 0.5 too.
    assert cohens_kappa([P, P, F, F], [P, F, P, F]) == pytest.approx(0.0)


def test_systematic_disagreement_is_negative() -> None:
    assert cohens_kappa([P, F, P, F], [F, P, F, P]) == pytest.approx(-1.0)


def test_high_agreement_on_a_rare_class_can_still_have_a_low_kappa() -> None:
    # 9 of 10 agree, but almost everything passes: most of that agreement is expected by chance.
    judge = [P] * 9 + [F]
    human = [P] * 8 + [F, P]
    assert confusion_of(judge, human).agreement == pytest.approx(0.8)
    assert cohens_kappa(judge, human) == pytest.approx(-0.111, abs=0.001)


def test_kappa_is_undefined_when_both_give_one_verdict_only() -> None:
    assert cohens_kappa([P, P, P], [P, P, P]) is None


def test_lists_must_have_the_same_length() -> None:
    with pytest.raises(ValueError, match="same number"):
        cohens_kappa([P, F], [P])


def test_confusion_counts_each_combination() -> None:
    confusion = confusion_of([P, P, F, F, P], [P, F, F, P, P])

    assert confusion == Confusion(
        both_pass=2, both_fail=1, judge_pass_human_fail=1, judge_fail_human_pass=1
    )
    assert confusion.total == 5
    assert confusion.agreement == pytest.approx(0.6)


def test_bootstrap_interval_is_repeatable_and_contains_the_kappa() -> None:
    judge = [P] * 30 + [F] * 20
    human = [P] * 27 + [F] * 3 + [F] * 16 + [P] * 4
    kappa = cohens_kappa(judge, human)

    low, high = bootstrap_kappa_interval(judge, human, seed=7)

    assert kappa is not None and low < kappa < high
    assert bootstrap_kappa_interval(judge, human, seed=7) == (low, high)
    assert low >= -1.0 and high <= 1.0
