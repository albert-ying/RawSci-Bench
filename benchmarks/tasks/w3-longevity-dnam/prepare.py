"""Build the adapter from the publisher's frozen LB-0002 Parquet records."""

import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

FOLDER = Path(__file__).resolve().parent
DATA_URL = (
    "https://huggingface.co/datasets/insilicomedicine/longebench/resolve/"
    "9e912d47838861ef2ab10d92c009b498c688f4f7/benchmark/eval-00000-of-00001.parquet"
)
SUPP_URL = "https://ars.els-cdn.com/content/image/1-s2.0-S0092867426009992-mmc1.pdf"
PAPER_URL = "https://doi.org/10.1016/j.cell.2026.08.026"
SOURCES = {
    "benchmark-eval.parquet": DATA_URL,
    "dataset-card.md": "https://huggingface.co/datasets/insilicomedicine/longebench/raw/main/README.md",
    "supplemental-information.pdf": SUPP_URL,
    "table-s3.xlsx": "https://ars.els-cdn.com/content/image/1-s2.0-S0092867426009992-mmc3.xlsx",
    "sklearn-classification.py": (
        "https://raw.githubusercontent.com/scikit-learn/scikit-learn/1.8.0/sklearn/metrics/_classification.py"
    ),
    "sklearn-license.txt": "https://raw.githubusercontent.com/scikit-learn/scikit-learn/1.8.0/COPYING",
}
OPTIONS = [f"{age}-{age + 9}" for age in range(0, 100, 10)] + ["100+"]
OPTION_PATTERN = re.compile(r"\b([A-K])\. (\d+-\d+|100\+)")
GEO_TARGET = re.compile(r"age group (\d+-\d+|100\+) \(([^,]+), (GSE\d+)\)")


def source_rows():
    table = pq.ParquetFile(FOLDER / "source/benchmark-eval.parquet")
    for batch in table.iter_batches(batch_size=128, columns=["lb_id", "messages", "metadata"]):
        yield from (row for row in batch.to_pylist() if row["lb_id"] == "LB-0002")


def prepare_records():
    records = []
    for index, source in enumerate(source_rows(), 1):
        messages = {message["role"]: message["content"] for message in source["messages"]}
        _, panel_and_options = messages["user"].split("\n\n", 1)
        panel, options = panel_and_options.rsplit("\n\nOptions:", 1)
        choices = dict(OPTION_PATTERN.findall(options))
        answer = choices[messages["assistant"]]
        metadata = json.loads(source["metadata"])["follow_up"]
        match = GEO_TARGET.search(metadata)
        if (set(choices.values()) != set(OPTIONS) or len(choices) != 11
                or match is None or match.group(1) != answer or panel.count("Beta:") != 200):
            raise ValueError(f"unexpected released record at LB-0002 row {index}")
        records.append({
            "id": f"measurement-{index:04d}",
            "source_id": match.group(2),
            "profile": panel,
            "age_bin": answer,
        })
    if len(records) != 500:
        raise ValueError(f"expected 500 LB-0002 records, got {len(records)}")
    with (FOLDER / "records.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    return Counter(row["age_bin"] for row in records)


def file_manifest():
    files = []
    evidence = []
    for name, url in SOURCES.items():
        file = FOLDER / "source" / name
        with file.open("rb") as stream:
            sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        entry = {"path": f"source/{name}", "sha256": sha256}
        files.append(entry)
        licence = (
            "BSD-3-Clause" if name.startswith("sklearn")
            else "CC BY-NC 4.0" if name in ("benchmark-eval.parquet", "dataset-card.md")
            else "CC BY 4.0 (Cell article and supplements)"
        )
        evidence.append({**entry, "url": url, "licence": licence, "bytes": file.stat().st_size})
    return files, evidence


def main():
    counts = prepare_records()
    majority = counts.most_common(1)[0][0]
    labels = {value: f"ages {value}" for value in OPTIONS}
    sources, evidence = file_manifest()
    card = {
        "id": "w3-longevity-dnam",
        "title": "Age decade from blood DNA methylation",
        "version": "1",
        "domain": "Cells and omics",
        "record_type": "epigenome",
        "question": "infer",
        "track": "direct",
        "source": {
            "name": "LongevityBench GEO DNAm Age / Multiclass (LB-0002)",
            "url": PAPER_URL,
            "data_url": DATA_URL,
            "licence": "CC BY-NC 4.0. Original GEO source terms also apply.",
            "access": "public",
            "retrieved": "2026-11-23",
            "files": sources,
        },
        "unit": "One blood DNA methylation profile",
        "context": "The record contains the 100 highest and 100 lowest measured methylation beta values and their CpG annotations.",
        "question_text": "Based on the following DNA methylation profile from a blood sample, which age group does this individual most likely belong to?",
        "observations": [{"name": "Blood methylation profile", "kind": "text", "column": "profile"}],
        "target": {"column": "age_bin", "type": "label", "labels": labels},
        "metric": {
            "id": "native",
            "name": "Balanced accuracy",
            "direction": "higher",
            "best": 1.0,
            "missing": 0.0,
            "scorer": {"argv": [".venv/bin/python", "scorer.py"], "aggregation": "pooled"},
        },
        "split": {
            "description": "Frozen author evaluation set for GEO DNA methylation age classification.",
            "kind": "official",
            "test_units_total": sum(counts.values()),
            "sample": 40,
            "seed": 20261123,
            "strata": "age_bin",
        },
        "bars": {
            "specialist": {
                "name": "Gaussian naïve Bayes",
                "score": 0.13,
                "locator": "Cell Supplemental Information Table S6 GEO DNAm age multiclass row and Table S12 LB-0002 row",
                "snippet": "balanced_acc ML:naivebayes      0.13",
                "url": SUPP_URL,
            },
            "floor": {
                "kind": "Most frequent age decade in the full evaluation split",
                "answers": {"strategy": "constant", "value": labels[majority]},
            },
            "human": None,
        },
        "comparability": (
            "Same split, sampled. The published Gaussian naive Bayes score uses all 500 records. "
            "The released donor descriptions and methylation profiles are preserved verbatim. "
            "The response names the decade directly, with the same 11 options across every prompt. "
            "Scikit-learn balanced accuracy averages recall over classes present in the parseable "
            "records. The source publication drops unparseable answers. An all-unparseable draw scores zero."
        ),
    }
    with (FOLDER / "card.json").open("x", encoding="utf-8") as stream:
        json.dump(card, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    with (FOLDER / "source_manifest.json").open("x", encoding="utf-8") as stream:
        json.dump({
            "files": evidence,
            "released_label_counts": counts,
            "published_specialist": card["bars"]["specialist"],
            "published_fine_tuned_llm": {
                "name": "L-Qwen3.5-9B",
                "balanced_accuracy": 0.1796,
                "locator": "Table S3 cell J635",
                "url": SOURCES["table-s3.xlsx"],
            },
            "reproduction": "No per-unit predictions were listed in the public dataset or paper supplements.",
        }, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
