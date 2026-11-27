"""Verify and convert the author-released Cloud Lab Round 1 vectors."""
import csv
from hashlib import file_digest
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np
from scipy.stats import pearsonr

FOLDER = Path(__file__).resolve().parent
DOWNLOADS = FOLDER.parents[2] / "downloads" / "wave4-H1" / "eterna"
SOURCE = FOLDER / "source"
GITHUB = "https://raw.githubusercontent.com/eternagame/EternaBench/master/"
PAPER = "https://www.nature.com/articles/s41592-022-01605-0"
RMDB = "https://rmdb.stanford.edu/detail/ETERNA_R69_0000/"
DATA = "data/EternaBench_ChemMapping_Example_PunpVectors_Round1.json.zip"
SCORES = "data/EternaBench_ChemMapping_Example_Correlations_Round1.csv"
PUBLISHED = 0.7359480554271001
URLS = {
    "round1-pred.json.zip": GITHUB + DATA,
    "round1-scores.csv": GITHUB + SCORES,
    "stats.py": GITHUB + "eternabench/stats.py",
    "ScoreChemMapping.py": GITHUB + "scripts/ScoreChemMapping.py",
    "chemmapping_utils.py": GITHUB + "eternabench/chemmapping_utils.py",
    "figure-analysis.ipynb": GITHUB + "analysis/1_ChemMapping_Heatmaps_Ranking.ipynb",
    "paper-main.html": PAPER,
    "rmdb.html": RMDB,
    "LICENSE": GITHUB + "LICENSE"
}


def prepare():
    files = []
    for name, url in URLS.items():
        target = SOURCE / name
        shutil.copyfile(DOWNLOADS / name, target)
        with target.open("rb") as handle:
            files.append({"path": "source/" + name, "url": url,
                          "sha256": file_digest(handle, "sha256").hexdigest(),
                          "size": target.stat().st_size})
    with zipfile.ZipFile(SOURCE / "round1-pred.json.zip") as archive:
        with archive.open(archive.infolist()[0]) as handle:
            data = json.load(handle)
    ids = list(data["ID"])
    assert len(ids) == 1088 and len(set(data["ID"].values())) == 1088
    assert all(data["filename"][i] == "ETERNA_R69_0000.rdat" for i in ids)
    assert all(data["seqpos"][i] == list(range(79)) for i in ids)
    assert all(len(data["sequence"][i]) == 107 and data["modifier"][i] == ["1M7"] for i in ids)
    assert all(data["passed_CDHIT_filter"][i] for i in ids)
    reactivity = np.array([data["reactivity"][i] for i in ids])
    specialist = np.array([data["p_eternafold_B"][i] for i in ids])
    assert reactivity.shape == specialist.shape == (1088, 79)
    assert np.isfinite(reactivity).all() and np.isfinite(specialist).all()
    assert specialist.min() >= 0 and specialist.max() <= 1
    cutoff = np.percentile(reactivity[reactivity > 0], 95)
    not_poly_a = np.array([[data["sequence"][i][max(0, j-5):j+1] != "AAAAAA"
                            for j in range(79)] for i in ids])
    keep = (reactivity > 0) & (reactivity < cutoff) & not_poly_a
    score = float(pearsonr(reactivity[keep], specialist[keep]).statistic)
    assert abs(score - PUBLISHED) < 0.0001
    with (SOURCE / "round1-scores.csv").open() as handle:
        ranks = list(csv.DictReader(handle))
    best = max(ranks, key=lambda i: float(i["mean"]))
    assert best["package"] == "eternafold_B" and float(best["mean"]) == PUBLISHED
    normalized = (reactivity - reactivity.min()) / np.ptp(reactivity)

    def compact(value):
        return json.dumps(value, separators=(",", ":"), allow_nan=False)

    rows = []
    for index, source_id in enumerate(ids):
        sequence = data["sequence"][source_id]
        assert set(sequence) <= set("ACGU")
        floor = [0.75 if base in "AU" else 0.25 for base in sequence[:79]]
        rows.append({"id": f"eterna-r69-{data['ID'][source_id]}", "sequence": sequence,
                     "reactivity_key": compact(normalized[index].tolist()),
                     "score_mask": compact(keep[index].tolist()),
                     "floor_profile": compact(floor),
                     "published_predictions": compact(specialist[index].tolist())})
    with (FOLDER / "records.csv").open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    manifest = {"source_files": files, "constructs": len(rows), "measured_nucleotides": reactivity.size,
                "scored_nucleotides": int(keep.sum()), "reactivity_p95": float(cutoff),
                "reactivity_affine_transform": {"minimum": float(reactivity.min()), "range": float(np.ptp(reactivity))},
                "published_specialist_bootstrap_mean": PUBLISHED, "reproduced_full_split_pearson": score,
                "absolute_difference": abs(score - PUBLISHED), "absolute_tolerance": 0.0001}
    (FOLDER / "source_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    licence = "RMDB: “Database content licensed CC0”. EternaBench repository source code is MIT."
    card = {
        "id": FOLDER.name, "version": "1", "title": "RNA chemical mapping from sequence",
        "domain": "Sequences", "record_type": "rna", "question": "infer", "track": "direct",
        "source": {"name": "EternaBench Cloud Lab chemical mapping Round 1", "url": PAPER,
                   "data_url": GITHUB + DATA, "licence": licence, "retrieved": "2026-11-25", "access": "public",
                   "files": [{k:f[k] for k in ("path","sha256")} for f in files]},
        "unit": "One 107-nucleotide RNA construct",
        "context": "The RNA is listed from 5′ to 3′ and was studied at 24 °C. Number its first nucleotide 1.",
        "question_text": "For each of the first 79 nucleotides, what is the probability that it is unpaired?",
        "observations": [{"name": "RNA sequence", "kind": "text", "column": "sequence"}],
        "target": {"column": "reactivity_key", "type": "structured", "format": "json",
                   "instructions": "Return a JSON array of exactly 79 probabilities in 5′ to 3′ order. Each probability must be between 0 and 1."},
        "metric": {"id": "native", "name": "Pooled nucleotide Pearson correlation", "direction": "higher",
                   "best":1.0, "missing":0.0,
                   "scorer":{"argv":[".venv/bin/python","-B","scorer.py"],
                             "aggregation":"pooled","columns":["score_mask","floor_profile"]}},
        "split": {"kind":"official", "description":"Author Cloud Lab Round 1 chemical mapping holdout.",
                  "test_units_total":len(rows),"sample":40,"seed":20261123},
        "bars":{"specialist":{"name":"EternaFold B","score":PUBLISHED,"url":GITHUB+SCORES,
                              "locator":"Cloud Lab Round 1 correlation source table, eternafold_B row, mean",
                              "snippet":"eternafold_B,0.7359480554271001,0.0017958795015442781",
                              "predictions_column":"published_predictions"},
                "floor":{"kind":"AU high and GC low sequence-only profile",
                         "answers":{"strategy":"column","column":"floor_profile"}},"human":None},
        "comparability":("The chemical mapping results lead with the Round 1 pooled Pearson comparison. "
                         "The fixed mask excludes nonpositive reactivity, values at or above the positive-data "
                         "95th percentile and the terminal bases of poly-A runs of six or longer. The key is "
                         "globally affinely scaled for the probability parser and gives identical Pearson R. "
                         "The published full-split bootstrap mean and scored full-split predictions agree within "
                         "0.0001. Rawbench also scores the downloaded specialist predictions on the 40 sampled "
                         "constructs. The paper's multi-experiment ranking uses experiment-standardized z-scores. "
                         "Prompts may be redistributed under the upstream RMDB CC0 terms.")
    }
    (FOLDER / "card.json").write_text(json.dumps(card,indent=2,ensure_ascii=False)+"\n")


if __name__ == "__main__":
    prepare()
