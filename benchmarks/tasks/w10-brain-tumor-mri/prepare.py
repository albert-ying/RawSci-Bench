#!/usr/bin/env python3
"""Prepare Cheng et al. (2015) T1-CE Brain Tumor MRI benchmark (official patient-disjoint Fold 1)."""
import csv, hashlib, io, json, random, zipfile
from pathlib import Path
import h5py, numpy as np
from PIL import Image

BASE = Path(__file__).resolve().parent
SRC = BASE / "source"
IMG_DIR = BASE / "attachments" / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)

with h5py.File(SRC / "cvind.mat", "r") as f:
    cvind = np.array(f["cvind"]).ravel().astype(int)

LABEL_MAP = {1: "meningioma", 2: "glioma", 3: "pituitary tumor"}

fold1_items = []
for zpath in sorted(SRC.glob("chunk*.zip")):
    with zipfile.ZipFile(zpath, "r") as zf:
        for name in zf.namelist():
            if not name.endswith(".mat"):
                continue
            stem = Path(name).stem
            if not stem.isdigit():
                continue
            idx = int(stem)
            if 1 <= idx <= len(cvind) and cvind[idx - 1] == 1:
                raw = zf.read(name)
                with h5py.File(io.BytesIO(raw), "r") as mf:
                    grp = mf["cjdata"]
                    lbl_i = int(np.array(grp["label"]).ravel()[0])
                    pid = "".join(chr(int(c)) for c in np.array(grp["PID"]).ravel() if int(c) > 0)
                    img = np.array(grp["image"]).T
                fold1_items.append({"idx": idx, "pid": pid, "label": LABEL_MAP[lbl_i], "img": img})

print(f"Loaded {len(fold1_items)} Fold-1 slices across {len({x['pid'] for x in fold1_items})} unique patients")
by_cls = {}
for it in fold1_items:
    by_cls.setdefault(it["label"], []).append(it)

rng = random.Random(20261126)
total_f1 = len(fold1_items)
quotas = {}
rem = 40
cls_order = ["glioma", "pituitary tumor", "meningioma"]
for k in cls_order[:-1]:
    q = round(40 * len(by_cls[k]) / total_f1)
    quotas[k] = q
    rem -= q
quotas[cls_order[-1]] = rem

selected = []
for k in cls_order:
    by_pid = {}
    for it in sorted(by_cls[k], key=lambda x: x["idx"]):
        by_pid.setdefault(it["pid"], []).append(it)
    pids = sorted(by_pid.keys())
    rng.shuffle(pids)
    picked = []
    for pid in pids:
        if len(picked) >= quotas[k]:
            break
        picked.append(rng.choice(by_pid[pid]))
    if len(picked) < quotas[k]:
        used = {x["idx"] for x in picked}
        rest = [x for x in by_cls[k] if x["idx"] not in used]
        rng.shuffle(rest)
        picked.extend(rest[: quotas[k] - len(picked)])
    selected.extend(picked)

rng.shuffle(selected)
rows = []
for i, it in enumerate(selected, 1):
    arr = it["img"].astype(np.float64)
    lo, hi = float(arr.min()), float(arr.max())
    norm = np.uint8(np.clip(255.0 * (arr - lo) / max(hi - lo, 1e-9), 0, 255))
    rel = f"images/mri_{i:03d}.png"
    Image.fromarray(norm, mode="L").save(BASE / "attachments" / rel)
    rows.append({"id": f"mri_{i:03d}", "image_path": rel, "label": it["label"]})

out_csv = BASE / "records.csv"
with out_csv.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["id", "image_path", "label"])
    w.writeheader()
    w.writerows(rows)

def sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

card = {
    "id": "w10-brain-tumor-mri",
    "version": "1",
    "title": "Brain tumor diagnosis from T1-CE MRI",
    "domain": "Signals and images",
    "record_type": "med_image",
    "question": "infer",
    "track": "direct",
    "unit": "One 512 by 512 T1-weighted contrast-enhanced human brain MRI slice",
    "context": "Each image is a T1-weighted contrast-enhanced (Gd-DTPA) clinical brain MRI slice (512 by 512 pixels, 0.49 by 0.49 mm in-plane resolution) from a patient with one of three brain tumor types: meningioma, glioma, or pituitary tumor.",
    "question_text": "Which brain tumor type is present in this T1-weighted contrast-enhanced MRI slice? Choose one of: meningioma, glioma, pituitary tumor.",
    "observations": [
        {
            "name": "Brain MRI slice",
            "kind": "image",
            "column": "image_path",
            "describe": "512 by 512 grayscale T1-weighted contrast-enhanced clinical brain MRI slice."
        }
    ],
    "target": {
        "column": "label",
        "type": "label",
        "labels": {"meningioma": "meningioma", "glioma": "glioma", "pituitary tumor": "pituitary tumor"}
    },
    "metric": {"id": "accuracy", "direction": "higher"},
    "split": {
        "kind": "official",
        "description": "Official patient-disjoint Fold 1 of the Cheng et al. (2015) Figshare CE-MRI 5-fold cross-validation split (cvind.mat, 542 slices across held-out patients).",
        "test_units_total": len(rows),
        "sample": len(rows),
        "seed": 20261126,
        "strata": "label"
    },
    "source": {
        "name": "Cheng et al. (2015) Figshare Brain Tumor CE-MRI",
        "url": "https://doi.org/10.6084/m9.figshare.1512427",
        "data_url": "https://figshare.com/articles/dataset/brain_tumor_dataset/1512427",
        "licence": "CC BY 4.0",
        "access": "public",
        "retrieved": "2026-11-26",
        "files": [
            {"path": "source/cvind.mat", "sha256": sha256(SRC / "cvind.mat")}
        ]
    },
    "bars": {
        "specialist": {
            "name": "GoogLeNet transfer learning (Deepak & Ameer, 2019)",
            "score": 0.971,
            "locator": "Deepak & Ameer, Computers in Biology and Medicine 2019, 5-fold patient-level CV on Cheng 3,064 CE-MRI",
            "snippet": "GoogLeNet 5-fold patient-level CV accuracy 97.1%",
            "url": "https://doi.org/10.1016/j.compbiomed.2019.103345"
        },
        "floor": {"kind": "majority class on official dataset", "score": 0.4654},
        "human": None
    },
    "comparability": "published split"
}
(BASE / "card.json").write_text(json.dumps(card, indent=2) + "\n")
print(f"Wrote {len(rows)} brain tumor MRI PNGs to {out_csv}")
