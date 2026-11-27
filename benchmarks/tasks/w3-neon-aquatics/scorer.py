"""Score daily ensembles with the published empirical CRPS formula."""

from math import isfinite
from statistics import fmean

from rawbench_scorer import main


HORIZONS = 30
MISSING_SCORE = 100.0


def crps(observation, ensemble):
    # Jordan et al. (2019), equation 3, which equals equation 2.
    size = len(ensemble)
    return fmean((value - observation) * 2 * ((observation < value) - (i - 0.5) / size)
                 for i, value in enumerate(sorted(ensemble), 1))


def score_unit(unit):
    ensembles = unit['answer']
    if not isinstance(ensembles, list) or len(ensembles) != HORIZONS:
        return MISSING_SCORE
    try:
        for ensemble in ensembles:
            if (not isinstance(ensemble, list) or len(ensemble) < 2
                    or any(type(x) not in (int, float) or not isfinite(x) for x in ensemble)):
                return MISSING_SCORE
        key = [ensemble[0] for ensemble in unit['key']]
        score = fmean(crps(observation, ensemble)
                      for observation, ensemble in zip(key, ensembles, strict=True))
    except (OverflowError, ValueError):
        return MISSING_SCORE
    return score if isfinite(score) else MISSING_SCORE


if __name__ == '__main__':
    main(score_unit=score_unit)
