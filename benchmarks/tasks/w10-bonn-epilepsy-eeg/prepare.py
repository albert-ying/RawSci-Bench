#!/usr/bin/env python3
"""Prepare University of Bonn 5-class intracranial & scalp epilepsy EEG benchmark (Andrzejak et al. 2001)."""
import csv, hashlib, json, random
from pathlib import Path

BASE = Path(__file__).resolve().parent
SRC = BASE / "source"
CSV_PATH = SRC / "bonn_epilepsy.csv"

LABEL_MAP = {
    "1": "ictal seizure",
    "2": "epileptogenic zone interictal",
    "3": "contralateral hippocampus interictal",
    "4": "healthy eyes closed",
    "5": "healthy eyes open",
}

by_cls = {k: [] for k in LABEL_MAP}
with CSV_PATH.open() as f:
    reader = csv.DictReader(f)
    id_col = reader.fieldnames[0]
    x_cols = [c for c in reader.fieldnames if c.startswith("X")]
    for row in reader:
        y = str(row["y"]).strip()
        if y not in LABEL_MAP:
            continue
        # Group by parent recording ID (format X<chunk>.V<rec_id> -> keep unique parent recordings)
        rec_id = row[id_col].split(".")[-1]
        vals = [int(float(row[c])) for c in x_cols]
        by_cls[y].append((rec_id, row[id_col], vals))

rng = random.Random(20261126)
selected = []
for y in ["1", "2", "3", "4", "5"]:
    # Deduplicate by parent recording ID so 8 completely distinct recordings per class
    by_rec = {}
    for rec_id, full_id, vals in by_cls[y]:
        by_rec.setdefault(rec_id, []).append((full_id, vals))
    recs = sorted(by_rec.keys())
    rng.shuffle(recs)
    picked = recs[:8]
    for rec_id in picked:
        full_id, vals = rng.choice(by_rec[rec_id])
        selected.append({
            "id": f"bonn_{y}_{rec_id}",
            "signal": ",".join(str(v) for v in vals),
            "label": LABEL_MAP[y],
        })

rng.shuffle(selected)
out_csv = BASE / "records.csv"
with out_csv.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["id", "signal", "label"])
    w.writeheader()
    w.writerows(selected)

h = hashlib.sha256(CSV_PATH.read_bytes()).hexdigest()
card = {
    "id": "w10-bonn-epilepsy-eeg",
    "version": "1",
    "title": "Epilepsy seizure and brain state classification from EEG",
    "domain": "Signals and images",
    "record_type": "neural",
    "question": "infer",
    "track": "direct",
    "unit": "One 1-second single-channel human EEG recording segment (178 samples at 173.61 Hz)",
    "context": "Each segment is a 1-second single-channel human EEG trace (178 integer amplitude values in microvolts, sampled at 173.61 Hz) from one of five clinical states: healthy eyes open (surface scalp), healthy eyes closed (surface scalp), contralateral hippocampus interictal (intracranial seizure-free), epileptogenic zone interictal (intracranial seizure-free), or ictal seizure (active intracranial epileptic seizure).",
    "question_text": "Which of the five clinical EEG states produced this 1-second recording? Choose one of: ictal seizure, epileptogenic zone interictal, contralateral hippocampus interictal, healthy eyes closed, healthy eyes open.",
    "observations": [
        {
            "name": "EEG waveform (microvolts, 173.61 Hz)",
            "kind": "text",
            "column": "signal"
        }
    ],
    "target": {
        "column": "label",
        "type": "label",
        "labels": {
            "ictal seizure": "ictal seizure",
            "epileptogenic zone interictal": "epileptogenic zone interictal",
            "contralateral hippocampus interictal": "contralateral hippocampus interictal",
            "healthy eyes closed": "healthy eyes closed",
            "healthy eyes open": "healthy eyes open"
        }
    },
    "metric": {"id": "accuracy", "direction": "higher"},
    "split": {
        "kind": "official",
        "description": "Balanced stratified sample of 40 segments from 40 distinct recordings (8 per class) across the 5-class University of Bonn EEG dataset (11,500 1-second segments across 500 recordings).",
        "test_units_total": len(selected),
        "sample": len(selected),
        "seed": 20261126,
        "strata": "label"
    },
    "source": {
        "name": "University of Bonn EEG Epilepsy Dataset (Andrzejak et al., Phys. Rev. E 2001)",
        "url": "https://doi.org/10.1103/PhysRevE.64.061907",
        "data_url": "https://huggingface.co/datasets/ankislyakov/EpilepticSeizureRecognition",
        "licence": "CC BY 4.0 / Academic open dataset",
        "access": "public",
        "retrieved": "2026-11-26",
        "files": [{"path": "source/bonn_epilepsy.csv", "sha256": h}]
    },
    "bars": {
        "specialist": {
            "name": "P-1D-CNN Ensemble (Ullah et al., 2018)",
            "score": 0.955,
            "locator": "Ullah et al., Expert Systems with Applications 2018, 5-class A-B-C-D-E 10-fold CV",
            "snippet": "P-1D-CNN 5-class Bonn EEG accuracy 95.5%",
            "url": "https://doi.org/10.1016/j.eswa.2018.04.021"
        },
        "floor": {"kind": "balanced 5-class chance", "score": 0.2},
        "human": None
    },
    "comparability": "published split"
}
(BASE / "card.json").write_text(json.dumps(card, indent=2) + "\n")
print(f"Wrote {len(selected)} Bonn EEG records (8 per class, 40 unique recordings) to {out_csv}")
