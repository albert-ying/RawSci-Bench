"""Use the accuracy function called by the released scGPT annotation evaluator."""

from rawbench_scorer import main
from sklearn.metrics import accuracy_score


def score_unit(unit):
    answer = unit["answer"] if unit["answer"] is not None else ""
    return float(accuracy_score([unit["key"]], [answer]))


if __name__ == "__main__":
    main(score_unit=score_unit)
