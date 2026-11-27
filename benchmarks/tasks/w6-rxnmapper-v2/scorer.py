"""Evaluate atom mapping with the authors' preprocessing and graph matcher."""

from pathlib import Path
import sys

from rdkit import RDLogger

from rawbench_scorer import main

sys.path.insert(0, str(Path(__file__).resolve().parent / "source"))
from atommap_eval.evaluator import are_atom_maps_equivalent
from atommap_eval.preprocess import detect_atom_no_mapnum_in_preproc_prod, preprocess_reaction_pair

RDLogger.DisableLog("rdApp.*")


def score_unit(unit):
    result = preprocess_reaction_pair(unit["key"], unit["answer"], sanitize_only=False)
    if not result.reference or detect_atom_no_mapnum_in_preproc_prod(result.reference):
        raise ValueError("Invalid Golden reference after the published preprocessing")
    if not result.prediction or detect_atom_no_mapnum_in_preproc_prod(result.prediction):
        return 0
    return int(are_atom_maps_equivalent(result.reference, result.prediction, canonicalize=False))


if __name__ == "__main__":
    main(score_unit=score_unit)
