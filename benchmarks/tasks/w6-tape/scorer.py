"""Wrap TAPE's pooled per-residue accuracy for variable-length Q3 answers."""

import ast
from pathlib import Path
from typing import Sequence, Union

import numpy as np

from rawbench_scorer import main


LABELS = "HEC"
LOGITS = np.eye(4, dtype=np.int8)


def load_metric():
    source = Path(__file__).with_name("source") / "official-metric.py"
    definition = next(node for node in ast.parse(source.read_text()).body
                      if isinstance(node, ast.FunctionDef) and node.name == "accuracy")
    definition.decorator_list = []
    namespace = {"np": np, "Sequence": Sequence, "Union": Union}
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(source), "exec"), namespace)
    return namespace["accuracy"]


accuracy = load_metric()


def answer_codes(answer, length):
    if isinstance(answer, str) and len(answer) == length and set(answer) <= set(LABELS):
        return [LABELS.index(label) for label in answer]
    return [3] * length


def score_units(units):
    targets = [[LABELS.index(label) for label in unit["key"]] for unit in units]
    predictions = [LOGITS[answer_codes(unit["answer"], len(unit["key"]))] for unit in units]
    return float(accuracy(targets, predictions))


if __name__ == "__main__":
    main(score_units=score_units)
