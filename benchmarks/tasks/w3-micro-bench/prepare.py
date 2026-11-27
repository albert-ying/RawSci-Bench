"""Build the first published microscopy task with the official caption choices."""

import csv
import hashlib
import json
from pathlib import Path
import random
import shutil
from string import ascii_uppercase

FOLDER = Path(__file__).resolve().parent
SAMPLE = FOLDER.parents[1] / "downloads/w3-g2/micro-sample-seeded"
PAPER = "https://arxiv.org/html/2407.01791"
RELEASE = "https://huggingface.co/datasets/jnirschl/uBench"
SCORER = "https://drive.google.com/uc?export=download&id=1EqXJYYenj_3s6a4KMBhPT0mvurrYFqDW"
SLOTS = (
    "modality_0", "modality_1", "submodality_0", "submodality_1",
    "domain_0", "domain_1", "stain_0", "stain_1",
)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare_records(sample):
    if sorted(row["index"] for row in sample["rows"]) != sorted(
            random.Random(20261123).sample(range(sample["population"]), 40)):
        raise ValueError("the file sample differs from the announced seed")
    records = []
    for row in sample["rows"]:
        options, keys = [], {}
        for slot in SLOTS:
            entry = row["captions"].get(slot)
            if not entry or not entry.get("options"):
                continue
            choices = entry["options"]
            answer_idx = int(entry["answer_idx"])
            if not 0 <= answer_idx < len(choices) <= len(ascii_uppercase):
                raise ValueError(f"invalid published answer index for source row {row['index']}")
            key = ascii_uppercase[answer_idx]
            keys[slot] = key
            options.append("\n".join([slot, *(f"{ascii_uppercase[i]}. {choice}"
                                               for i, choice in enumerate(choices))]))
        if not options:
            raise ValueError(f"no official coarse-grained questions at source row {row['index']}")
        path = FOLDER / "attachments" / row["asset"]
        if sha256(SAMPLE / row["asset"]) != row["source_sha256"]:
            raise ValueError(f"image digest mismatch at source row {row['index']}")
        with path.open("xb") as output, (SAMPLE / row["asset"]).open("rb") as source:
            shutil.copyfileobj(source, output)
        records.append({
            "id": row["image_id"],
            "image": row["asset"],
            "options": "\n\n".join(options),
            "choice_vector": json.dumps(keys),
        })
    with (FOLDER / "records.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    return records


def main():
    with (SAMPLE / "sample.json").open(encoding="utf-8") as stream:
        data = json.load(stream)
    records = prepare_records(data)
    sources = {
        "evaluation.ipynb": (SCORER, "Public evaluation notebook. No licence statement in the notebook."),
        "benchmark-paper.html": (PAPER, "arXiv distribution terms"),
        "dataset-info.json": (RELEASE + "/resolve/main/perception/0.1.0/dataset_info.json", "Public release metadata"),
        "parquet-listing.json": ("https://huggingface.co/api/datasets/jnirschl/uBench/parquet", "Public release metadata"),
    }
    evidence = []
    for local, (url, licence) in sources.items():
        file = FOLDER / "source" / local
        evidence.append({"path": f"source/{local}", "url": url, "licence": licence,
                         "sha256": sha256(file), "bytes": file.stat().st_size})
    for row in data["rows"]:
        evidence.append({"path": "attachments/" + row["asset"], "url": RELEASE,
                         "licence": row["license"] or "No licence supplied for this image",
                         "source_row": row["index"], "source_dataset": row["dataset"],
                         "author_marked_synthetic": row["synthetic"],
                         "sha256": row["source_sha256"], "bytes": row["bytes"]})
    card = {
        "id": "w3-micro-bench",
        "title": "Coarse microscopy perception",
        "version": "1",
        "domain": "Signals and images",
        "record_type": "cell_image",
        "question": "infer",
        "track": "direct",
        "source": {
            "name": "Micro-Bench Coarse-Grained Perception",
            "url": PAPER,
            "data_url": RELEASE,
            "licence": "Image-specific terms are listed in the source manifest and paper Appendix C.",
            "access": "public",
            "retrieved": "2026-11-23",
            "files": [{"path": f["path"], "sha256": f["sha256"]} for f in evidence],
        },
        "unit": "One microscopy image",
        "context": "The candidate descriptions cover microscopy modality, submodality, field of study, and stain.",
        "question_text": "Which candidate description in each set best matches the micrograph?",
        "observations": [
            {"name": "Micrograph", "kind": "image", "column": "image",
             "describe": "One image from the microscopy collection."},
            {"name": "Candidate descriptions", "kind": "text", "column": "options"},
        ],
        "target": {
            "column": "choice_vector", "type": "structured", "format": "json", "max_chars": 500,
            "instructions": "Return a JSON object mapping each displayed set name to the uppercase letter of its best description.",
        },
        "metric": {"id": "native", "name": "Coarse perception accuracy",
                   "direction": "higher", "best": 1, "missing": 0,
                   "scorer": {"argv": [".venv/bin/python", "scorer.py"], "aggregation": "pooled"}},
        "split": {
            "description": "The authors' released microscopy perception images.",
            "kind": "official", "test_units_total": data["population"], "sample": 40,
            "seed": data["seed"],
        },
        "bars": {
            "human": None,
            "specialist": {
                "name": "BiomedCLIP",
                "score": 0.4757,
                "locator": "Paper Table 1 Coarse-Grained Perception BiomedCLIP row",
                "snippet": "BiomedCLIP 47.57%",
                "url": PAPER + "#S5.T1",
            },
            "floor": {"kind": "First listed candidate in every set",
                      "answers": {"strategy": "constant", "value": dict.fromkeys(SLOTS, "A")}},
        },
        "comparability": (
            "Same split, sampled by image. The adapter uses the two published caption styles "
            "for modality, submodality, domain and stain in the authors' PCG Total code. "
            "The model submits the choices for one image together. The metadata view withholds "
            "the per-image candidate sets and the image. The source marks "
            f"{sum(bool(row['synthetic']) for row in data['rows'])} sampled images as synthetic. "
            "The specialist's full-split score is published in Table 1. No per-image predictions were located."
        ),
    }
    with (FOLDER / "card.json").open("x", encoding="utf-8") as stream:
        json.dump(card, stream, indent=2)
        stream.write("\n")
    provenance = {
        "population": data["population"], "sampled_images": len(records), "seed": data["seed"],
        "total_caption_trials": sum(len(json.loads(row["choice_vector"])) for row in records),
        "author_marked_synthetic_images": sum(bool(row["synthetic"]) for row in data["rows"]),
        "source_files": evidence, "parquet_bytes_fetched": data["bytes_fetched"],
        "parquet_ranges": data["ranges"],
    }
    with (FOLDER / "source_manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(provenance, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
