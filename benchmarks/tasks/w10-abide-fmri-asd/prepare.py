#!/usr/bin/env python3
"""Prepare ABIDE I resting-state brain fMRI ASD diagnosis benchmark (AAL-116 functional connectome)."""
import csv, hashlib, json, random, urllib.request
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent
SRC = BASE / "source"
SRC.mkdir(parents=True, exist_ok=True)
ROIS_DIR = SRC / "rois_aal"
ROIS_DIR.mkdir(parents=True, exist_ok=True)

PHENO_URL = "https://s3.amazonaws.com/fcp-indi/data/Projects/ABIDE_Initiative/Phenotypic_V1_0b_preprocessed1.csv"
AAL_URL = "https://s3.amazonaws.com/fcp-indi/data/Projects/ABIDE_Initiative/Resources/aal_labels.csv"
ROI_BASE = "https://s3.amazonaws.com/fcp-indi/data/Projects/ABIDE_Initiative/Outputs/cpac/filt_noglobal/rois_aal"

def download(url, dest):
    if not dest.is_file() or dest.stat().st_size == 0:
        urllib.request.urlretrieve(url, dest)
    return dest

download(PHENO_URL, SRC / "phenotypic.csv")
download(AAL_URL, SRC / "aal_labels.csv")

aal_map = {}
for line in (SRC / "aal_labels.csv").read_text().splitlines():
    line = line.strip()
    if not line or line.startswith("#") or "," not in line:
        continue
    code, name = line.split(",", 1)
    aal_map[code.strip()] = name.strip()

def net_of(name):
    n = name.lower()
    if any(k in n for k in ("cerebel", "vermis")):
        return "Cerebellum"
    if any(k in n for k in ("hippocamp", "amygdala", "parahippocamp", "olfactory", "rectus", "temporal_pole", "fusiform")):
        return "Limbic_SocioEmotional"
    if any(k in n for k in ("cingulum_post", "precuneus", "angular", "frontal_sup_medial", "frontal_med_orb")):
        return "DefaultMode"
    if any(k in n for k in ("insula", "cingulum_ant", "cingulum_mid", "rolandic")):
        return "Salience_CinguloOperc"
    if any(k in n for k in ("precentral", "postcentral", "supp_motor", "paracentral", "heschl")):
        return "Sensorimotor"
    if any(k in n for k in ("calcarine", "cuneus", "lingual", "occipital")):
        return "Visual"
    if any(k in n for k in ("caudate", "putamen", "pallidum", "thalamus")):
        return "Subcortical"
    return "Frontoparietal_Temporal"

NETS = [
    "DefaultMode", "Salience_CinguloOperc", "Limbic_SocioEmotional",
    "Frontoparietal_Temporal", "Sensorimotor", "Visual", "Subcortical", "Cerebellum"
]

rows = []
for r in csv.DictReader((SRC / "phenotypic.csv").open()):
    fid = (r.get("FILE_ID") or "").strip()
    dx = (r.get("DX_GROUP") or "").strip()
    if not fid or fid == "no_filename" or dx not in ("1", "2"):
        continue
    if (r.get("qc_rater_1") or "").strip().lower() == "fail":
        continue
    rows.append({"file_id": fid, "label": 1 if dx == "1" else 0})

rows.sort(key=lambda x: x["file_id"])
rng = random.Random(20261126)
asd = [r for r in rows if r["label"] == 1]
tc = [r for r in rows if r["label"] == 0]
rng.shuffle(asd)
rng.shuffle(tc)

selected = []
for group, target_n in ((asd, 20), (tc, 20)):
    got = 0
    for item in group:
        if got >= target_n:
            break
        fid = item["file_id"]
        dest = ROIS_DIR / f"{fid}_rois_aal.1D"
        try:
            download(f"{ROI_BASE}/{fid}_rois_aal.1D", dest)
            lines = [ln.strip() for ln in dest.read_text().splitlines() if ln.strip()]
            cols = [c.lstrip("#") for c in lines[0].split()]
            mat = np.loadtxt(lines[1:], dtype=float)
            if mat.ndim != 2 or mat.shape[1] != 116 or mat.shape[0] < 60:
                continue
            std = mat.std(axis=0)
            if (std < 1e-8).sum() > 8:
                continue
            safe = np.where(std > 1e-8, (mat - mat.mean(axis=0)) / np.where(std > 1e-8, std, 1.0), 0.0)
            corr = np.clip((safe.T @ safe) / mat.shape[0], -1.0, 1.0)
            np.fill_diagonal(corr, 0.0)
            names = [aal_map.get(c, f"AAL_{c}") for c in cols]
            nets = [net_of(nm) for nm in names]
            net_idx = {k: [i for i, nk in enumerate(nets) if nk == k] for k in NETS}
            net_lines = []
            for i_n, n1 in enumerate(NETS):
                vals = []
                for j_n, n2 in enumerate(NETS):
                    if j_n < i_n:
                        continue
                    idx1, idx2 = net_idx[n1], net_idx[n2]
                    sub = corr[np.ix_(idx1, idx2)]
                    if i_n == j_n:
                        mask = ~np.eye(len(idx1), dtype=bool)
                        v = float(sub[mask].mean()) if mask.any() else 0.0
                    else:
                        v = float(sub.mean())
                    vals.append(f"{n2[:8]}={v:+.3f}")
                net_lines.append(f"{n1}: " + ", ".join(vals))
            hom_vals = []
            name_to_i = {nm: idx for idx, nm in enumerate(names)}
            for nm, idx in name_to_i.items():
                if nm.endswith("_L"):
                    rn = nm[:-2] + "_R"
                    if rn in name_to_i:
                        hom_vals.append((corr[idx, name_to_i[rn]], nm[:-2]))
            hom_mean = float(np.mean([v for v, _ in hom_vals])) if hom_vals else 0.0
            hom_vals.sort()
            low_hom = ", ".join(f"{nm}:{v:+.2f}" for v, nm in hom_vals[:8])
            pairs = []
            for i in range(116):
                for j in range(i + 1, 116):
                    if std[i] > 1e-8 and std[j] > 1e-8:
                        pairs.append((float(corr[i, j]), names[i], names[j]))
            pairs.sort(key=lambda x: x[0])
            neg15 = "; ".join(f"{a}<->{b}:{v:+.2f}" for v, a, b in pairs[:15])
            pos15 = "; ".join(f"{a}<->{b}:{v:+.2f}" for v, a, b in pairs[-15:][::-1])
            tri = corr[np.triu_indices(116, 1)]
            obs = (
                f"Resting-state fMRI (TR count={mat.shape[0]}, 116 AAL cortical/subcortical/cerebellar ROIs)\n"
                f"Global FC: mean={tri.mean():+.3f}, sd={tri.std():.3f}, frac(r>0.4)={(tri>0.4).mean():.3f}, frac(r<-0.2)={(tri<-0.2).mean():.3f}, mean_homotopic_LR={hom_mean:+.3f}\n"
                f"Lowest L-R homotopic pairs: {low_hom}\n"
                f"8-Network mean connectivity (upper triangle):\n" + "\n".join(net_lines) + "\n"
                f"Strongest 15 ROI pairs: {pos15}\n"
                f"Weakest/anti-correlated 15 ROI pairs: {neg15}"
            )
            selected.append({"id": f"abide_{got + (0 if item['label']==1 else 20):03d}", "record_text": obs, "label": item["label"]})
            got += 1
        except Exception as exc:
            print("Skip", fid, exc)

rng.shuffle(selected)
out_csv = BASE / "records.csv"
with out_csv.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["id", "record_text", "label"])
    w.writeheader()
    w.writerows(selected)

def sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

card = {
    "id": "w10-abide-fmri-asd",
    "version": "1",
    "title": "Autism diagnosis from resting-state brain fMRI",
    "domain": "Signals and images",
    "record_type": "neural",
    "question": "infer",
    "track": "direct",
    "unit": "One resting-state human brain fMRI functional connectivity profile (116 AAL anatomical regions)",
    "context": "Resting-state fMRI BOLD time series were parcellated into 116 Automated Anatomical Labeling (AAL) cortical, subcortical, and cerebellar regions (C-PAC bandpass-filtered, no global signal regression). Functional connectivity values are Pearson correlations between regional BOLD series. Positive (1) indicates Autism Spectrum Disorder (ASD); negative (0) indicates Typical Control.",
    "question_text": "What probability do you assign to this brain fMRI profile belonging to a participant with Autism Spectrum Disorder (ASD)?",
    "observations": [
        {
            "name": "Brain fMRI functional connectome",
            "kind": "text",
            "column": "record_text"
        }
    ],
    "target": {"column": "label", "type": "probability"},
    "metric": {"id": "auroc", "direction": "higher"},
    "split": {
        "kind": "official",
        "description": "Balanced stratified sample of 40 QC-passing subjects from the ABIDE I C-PAC preprocessed cohort (1,035 total subjects).",
        "test_units_total": len(selected),
        "sample": len(selected),
        "seed": 20261126,
        "strata": "label"
    },
    "source": {
        "name": "ABIDE I (Preprocessed Connectomes Project) / Kan et al. NeurIPS 2022",
        "url": "https://arxiv.org/abs/2210.06681",
        "data_url": "https://s3.amazonaws.com/fcp-indi/data/Projects/ABIDE_Initiative/",
        "licence": "CC BY-NC-SA 3.0 (INDI/ABIDE)",
        "access": "public",
        "retrieved": "2026-11-26",
        "files": [
            {"path": "source/phenotypic.csv", "sha256": sha256(SRC / "phenotypic.csv")},
            {"path": "source/aal_labels.csv", "sha256": sha256(SRC / "aal_labels.csv")}
        ]
    },
    "bars": {
        "specialist": {
            "name": "BrainNetTF (Kan et al., NeurIPS 2022)",
            "score": 0.802,
            "locator": "Kan et al., NeurIPS 2022 (arXiv:2210.06681), Table 1, ABIDE AUROC",
            "snippet": "BrainNetTF ABIDE AUROC 0.802 (80.2% +/- 1.0%)",
            "url": "https://arxiv.org/abs/2210.06681"
        },
        "floor": {"kind": "chance by definition", "score": 0.5},
        "human": None
    },
    "comparability": "published split"
}
(BASE / "card.json").write_text(json.dumps(card, indent=2) + "\n")
print(f"Wrote {len(selected)} ABIDE fMRI records to {out_csv}")
