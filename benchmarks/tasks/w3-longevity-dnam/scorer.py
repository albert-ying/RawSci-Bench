"""Score parseable age-bin predictions using scikit-learn balanced accuracy."""

import warnings

from rawbench_scorer import main
from sklearn.metrics import balanced_accuracy_score


def score_units(units):
    parsed = [unit for unit in units if unit["answer"] is not None]
    if not parsed:
        return 0.0
    # Scikit-learn excludes classes without reference support from the mean.
    # This can occur in stratified subsamples and bootstrap draws.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
        return float(balanced_accuracy_score(
            [unit["key"] for unit in parsed],
            [unit["answer"] for unit in parsed],
        ))


if __name__ == "__main__":
    main(score_units=score_units)
