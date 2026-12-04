"""Agreement between the judge and the human labels: Cohen's kappa with a bootstrap interval.

Plain agreement (the share of answers both graded the same) looks good too easily: when 90% of
answers pass, a judge that always says "pass" agrees 90% of the time. Cohen's kappa subtracts
the agreement expected by chance from the two pass rates:

    kappa = (observed - chance) / (1 - chance)
    chance = judge_pass_rate * human_pass_rate + judge_fail_rate * human_fail_rate

1 is perfect agreement, 0 is no better than chance, below 0 is worse than chance. A common
reading: above 0.6 substantial, above 0.8 almost perfect.

With 50 answers one disagreement more or less moves kappa noticeably, so the report also gives a
95% bootstrap interval: kappa computed again on many resamples (drawn with replacement) of the
answers, and the middle 95% of those values kept.
"""

import random
from collections.abc import Sequence
from dataclasses import dataclass

BOOTSTRAP_RESAMPLES = 2000


@dataclass(frozen=True)
class Confusion:
    """How often each pair of verdicts occurs."""

    both_pass: int
    both_fail: int
    judge_pass_human_fail: int  # the judge let a bad answer through
    judge_fail_human_pass: int  # the judge failed a good answer

    @property
    def total(self) -> int:
        return (
            self.both_pass
            + self.both_fail
            + self.judge_pass_human_fail
            + self.judge_fail_human_pass
        )

    @property
    def agreement(self) -> float:
        return (self.both_pass + self.both_fail) / self.total


def confusion_of(judge: Sequence[bool], human: Sequence[bool]) -> Confusion:
    check_lengths(judge, human)
    pairs = list(zip(judge, human, strict=True))
    return Confusion(
        both_pass=pairs.count((True, True)),
        both_fail=pairs.count((False, False)),
        judge_pass_human_fail=pairs.count((True, False)),
        judge_fail_human_pass=pairs.count((False, True)),
    )


def cohens_kappa(judge: Sequence[bool], human: Sequence[bool]) -> float | None:
    """Kappa for two lists of pass (True) and fail (False). None when it is undefined: both
    raters gave one and the same verdict to everything, so chance agreement is already 1."""
    confusion = confusion_of(judge, human)
    total = confusion.total
    judge_pass = (confusion.both_pass + confusion.judge_pass_human_fail) / total
    human_pass = (confusion.both_pass + confusion.judge_fail_human_pass) / total
    chance = judge_pass * human_pass + (1 - judge_pass) * (1 - human_pass)
    if chance == 1.0:
        return None
    return (confusion.agreement - chance) / (1 - chance)


def bootstrap_kappa_interval(
    judge: Sequence[bool],
    human: Sequence[bool],
    *,
    seed: int,
    resamples: int = BOOTSTRAP_RESAMPLES,
    level: float = 0.95,
) -> tuple[float, float]:
    """The middle `level` share of kappas over resamples of the answers (percentile method).

    A fixed seed makes the interval the same on every run. Resamples where kappa is undefined
    (every drawn answer got the same verdict from both) are skipped.
    """
    check_lengths(judge, human)
    rng = random.Random(seed)
    indices = range(len(judge))
    kappas = []
    for _ in range(resamples):
        drawn = rng.choices(indices, k=len(judge))
        kappa = cohens_kappa([judge[i] for i in drawn], [human[i] for i in drawn])
        if kappa is not None:
            kappas.append(kappa)
    if not kappas:
        raise ValueError("kappa is undefined in every resample")
    kappas.sort()
    tail = (1 - level) / 2
    low = kappas[int(tail * (len(kappas) - 1))]
    high = kappas[int((1 - tail) * (len(kappas) - 1))]
    return low, high


def check_lengths(judge: Sequence[bool], human: Sequence[bool]) -> None:
    if len(judge) != len(human):
        raise ValueError(f"need the same number of verdicts, got {len(judge)} and {len(human)}")
    if not judge:
        raise ValueError("no verdicts to compare")
