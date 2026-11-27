"""Join the 105 experimental spectra with the authors' ranked NMRPeak output."""

import json
from pathlib import Path
import sys

FOLDER = Path(__file__).resolve().parent
SOURCE = FOLDER / "source"
WORK = FOLDER.parents[2]
sys.path.extend([str(WORK / "downloads/wave4-H3"), str(WORK / "exp1/tool")])
from h3_util import card, native, observation, source, specialist, write_csv, write_json
from scorer import hit_at_k


def main():
    dataset = json.loads((SOURCE / "dataset_selected_clean_105.json").read_text())
    published = json.loads((SOURCE / "combined_predictions_105_final.json").read_text())
    rows, seen = [], set()
    assert dataset.keys() == published.keys()
    for group, entries in dataset.items():
        assert entries.keys() == published[group].keys()
        for index, record in entries.items():
            pred = published[group][index]
            uid = record["compound_id"]
            assert uid not in seen and uid == pred["compound_id"] and record["smiles"] == pred["smiles"]
            seen.add(uid)
            assert record["h_nmr"] and record["c_nmr"]
            candidates = pred.get("nmrpeak") or []
            rows.append(dict(id=uid, proton=record["h_nmr"], carbon=record["c_nmr"],
                             structure=record["smiles"], nmrpeak=candidates[0] if candidates else ""))

    assert len(rows) == 105
    n_hits = sum(hit_at_k(row["structure"], [row["nmrpeak"]], 1) for row in rows)
    assert (n_hits, round(100 * n_hits / len(rows), 1)) == (57, 54.3)
    write_csv(FOLDER / "records.csv", rows)
    write_json(FOLDER / "specialist-reproduction.json",
               dict(model="NMRPeak", hits=n_hits, total=len(rows), score=n_hits / len(rows)))
    repo = "https://github.com/odanchem/NMRArena"
    raw = "https://raw.githubusercontent.com/odanchem/NMRArena/a7d0327f3b4e0445cf8d5ec91288a8472b9f7cf3/"
    files = {key.rsplit("/", 1)[-1]: raw + key for key in [
        "dataset/dataset_selected_clean_105.json", "results/combined_predictions_105_final.json",
        "analysis/data_analysis.ipynb", "README.md", "LICENSE",
    ]}
    licence = '“MIT License” and “Copyright (c) 2026 OdanChem” in the dataset repository.'
    card(
        FOLDER, title="Structure elucidation from paired NMR spectra", record_type="spectra", operation="infer",
        unit="One molecule with paired experimental NMR peak lists",
        context="The proton and carbon-13 peak lists give chemical shifts in ppm. Proton peak entries can include multiplicities, coupling constants in Hz, and integrals. The spectra may include acquisition frequency and solvent.",
        question="What molecular structure produced these spectra? Return your top candidate as a single SMILES string.",
        observations=[observation("Proton NMR", "proton"), observation("Carbon-13 NMR", "carbon")],
        target=dict(column="structure", type="text_exact", normalize="none"),
        metric=native("Top-1 molecular structure accuracy"),
        total=len(rows), description="The first and main published 105-molecule panel evaluated across all systems.",
        source=source(FOLDER, "NMRArena", repo, files, licence),
        floor=dict(kind="Return methane for every spectrum", answers=dict(strategy="constant", value="C")),
        specialist=specialist("NMRPeak", 0.543, "README Results, 105-molecule panel, Top-1 (%)",
                              "NMRPeak | specialized | 54.3%", repo + "#-results", "nmrpeak"),
        comparability="The first released panel contains 105 paired spectra. Both views use the same 40 sampled units. The released NMRPeak top-ranked candidates are scored on both populations. The authors' matcher removes stereochemistry, and unusable or missing candidates score zero. The repository's MIT terms permit prompt redistribution with its notice. Retain attribution to OdanChem and the source spectra where applicable.",
    )


if __name__ == "__main__":
    main()
