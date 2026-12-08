"""Paired bootstrap: is one variant better than another on the same questions, beyond noise?

Both variants answer the same golden questions, so the comparison is paired: for each question
we take the candidate's score minus the baseline's, and the result is the mean of those
differences. To see how much that mean depends on which questions happen to be in the golden
set, we draw the questions again with replacement many times and take the middle 95% of the
means (the percentile method). An interval entirely above zero says the candidate is better on
questions like these; one that crosses zero says the set cannot tell.

The interval covers the choice of questions only. Answers also vary between runs of the same
code, which one report per variant cannot show.
"""

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

BOOTSTRAP_RESAMPLES = 10_000

# (question id, baseline score, candidate score)
Pair = tuple[str, float, float]


@dataclass(frozen=True)
class PairedComparison:
    pairs: int
    baseline_mean: float
    candidate_mean: float
    difference: float  # candidate minus baseline
    low: float
    high: float


def paired_scores(
    baseline: Mapping[str, float | None], candidate: Mapping[str, float | None]
) -> list[Pair]:
    """The questions scored in both, sorted by id. None means the metric does not apply."""
    pairs = []
    for question_id in sorted(baseline.keys() & candidate.keys()):
        before = baseline[question_id]
        after = candidate[question_id]
        if before is not None and after is not None:
            pairs.append((question_id, before, after))
    return pairs


def paired_bootstrap(
    pairs: Sequence[Pair],
    *,
    seed: int,
    resamples: int = BOOTSTRAP_RESAMPLES,
    level: float = 0.95,
) -> PairedComparison:
    """Mean difference over the pairs, with a percentile interval. A fixed seed repeats it."""
    if not pairs:
        raise ValueError("no questions are scored in both reports")
    differences = [after - before for _, before, after in pairs]
    count = len(differences)
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(differences, k=count)) / count for _ in range(resamples))
    tail = (1 - level) / 2
    return PairedComparison(
        pairs=count,
        baseline_mean=sum(before for _, before, _ in pairs) / count,
        candidate_mean=sum(after for _, _, after in pairs) / count,
        difference=sum(differences) / count,
        low=means[int(tail * (resamples - 1))],
        high=means[int((1 - tail) * (resamples - 1))],
    )
