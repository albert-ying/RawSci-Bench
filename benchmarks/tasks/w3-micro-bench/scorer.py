"""Use the author's coarse perception correctness aggregation."""

import ast
import json
from pathlib import Path

import numpy as np
from scipy import stats

from rawbench_scorer import main

FOLDER = Path(__file__).resolve().parent


def official_summary():
    notebook = json.loads((FOLDER / "source/evaluation.ipynb").read_text())
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        if "def calculate_confidence_interval(" not in source:
            continue
        tree = ast.parse(source)
        function = next(node for node in tree.body
                        if isinstance(node, ast.FunctionDef) and node.name == "calculate_confidence_interval")
        module = ast.Module(body=[function], type_ignores=[])
        scope = {"np": np, "stats": stats}
        exec(compile(module, "source/evaluation.ipynb", "exec"), scope)
        return scope[function.name]
    raise ValueError("published correctness aggregation is missing")


calculate_summary = official_summary()


def score_units(units):
    correctness = []
    for unit in units:
        answer = unit["answer"]
        if not isinstance(answer, dict):
            answer = {}
        correctness.extend(answer.get(slot) == key for slot, key in unit["key"].items())
    result = calculate_summary(np.asarray(correctness, dtype=int), percentage=False,
                               round_to=None, method="t")
    return float(result["mean"])


if __name__ == "__main__":
    main(score_units=score_units)
