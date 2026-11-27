"""Use the sklearn MCC function called by the GUE evaluator."""
from sklearn.metrics import matthews_corrcoef
from rawbench_scorer import main


def score_units(units):
    truth = [int(row["key"]) for row in units]
    predictions = [int(row["answer"]) if row["answer"] is not None else 2 for row in units]
    return float(matthews_corrcoef(truth, predictions))


if __name__ == "__main__":
    main(score_units=score_units)
