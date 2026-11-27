"""Apply the official ISIC balanced multiclass accuracy to lesion labels."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pandas as pd
from rawbench_scorer import main

official_path = Path(__file__).with_name("source") / "isic_challenge_scoring" / "metrics.py"
spec = spec_from_file_location("isic_official_metrics", official_path)
official_metrics = module_from_spec(spec)
spec.loader.exec_module(official_metrics)

CATEGORIES = ("MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC")


def score(units):
    """Encode absent or invalid answers as ties in the official scorer."""
    key = pd.DataFrame(
        [{label: int(unit["key"] == label) for label in CATEGORIES} for unit in units]
    )
    pred = pd.DataFrame(
        [{label: int(unit["answer"] == label) for label in CATEGORIES} for unit in units]
    )
    if not key.any().all():
        raise ValueError("all seven challenge classes must be represented")
    return float(official_metrics.balanced_multiclass_accuracy(key, pred, pd.Series(1.0, index=key.index)))


if __name__ == "__main__":
    main(score_units=score)
