import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from statistics import median

import pyarrow.parquet as pq


FOLDER = Path(__file__).resolve().parent
SOURCE = FOLDER / "eval-00000-of-00001.parquet"
EXPECTED_HASH = "51905d88db242bbb49d15f0635d160f58c11231f8d37e43240eb84f5e3af535f"
DATA_URL = "https://huggingface.co/datasets/insilicomedicine/longebench/resolve/9e912d47838861ef2ab10d92c009b498c688f4f7/benchmark/eval-00000-of-00001.parquet"
PAPER = "https://doi.org/10.1016/j.cell.2026.08.026"
HEADINGS = {
    "Demographics": "demographics",
    "Demographic information": "demographics",
    "Body measurements": "body",
    "Biometrics": "body",
    "Blood test results": "blood",
    "Blood panel": "blood",
    "Current medications": "medications",
    "Medications": "medications",
    "Questionnaire": "questionnaire",
    "Self-reported data": "questionnaire",
}
OBSERVATIONS = {
    "demographics": "Demographics",
    "body": "Body measurements",
    "blood": "Blood measurements",
    "medications": "Medications",
    "questionnaire": "Questionnaire responses",
}
LABELS = {"Yes": "survived ten years", "No": "died within ten years"}


def main():
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    assert digest == EXPECTED_HASH, f"Unexpected source file SHA-256: {digest}"
    source_rows = pq.read_table(SOURCE, filters=[("lb_id", "=", "LB-0042")]).to_pylist()
    records = []
    for source_row in source_rows:
        _, user, gold = source_row["messages"]
        assert user["role"] == "user" and gold["role"] == "assistant"
        question, choices, profile = user["content"].split("\n\n", 2)
        assert question == "Did this participant survive 10 years post-examination?"
        a, b = re.fullmatch(r"Options: A\. (Yes|No)  B\. (Yes|No)", choices).groups()
        assert {a, b} == LABELS.keys()
        heading, *lines = profile.splitlines()
        assert heading in {"Patient data:", "Clinical profile:"}
        follow_up = json.loads(source_row["metadata"])["follow_up"]
        source_id = re.match(r"SEQN (\d+):", follow_up).group(1)
        record = {"id": f"participant-{source_id}", "survival": {"A": a, "B": b}[gold["content"]]}
        for line in lines:
            name, value = line.split(": ", 1)
            column = HEADINGS[name]
            assert column not in record
            record[column] = value
        records.append(record)

    assert len(records) == len({row["id"] for row in records}) == 4206
    with (FOLDER / "records.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, ["id", *OBSERVATIONS, "survival"])
        writer.writeheader()
        writer.writerows(records)
    card = {
        "id": FOLDER.name,
        "title": "Ten-year mortality from clinical measurements",
        "version": "1",
        "domain": "Health records and society",
        "record_type": "cohort",
        "question": "forecast",
        "source": {
            "name": "LongevityBench",
            "url": PAPER,
            "data_url": DATA_URL,
            "licence": "CC BY-NC 4.0",
            "access": "public",
            "retrieved": "2026-11-23",
            "files": [{"path": SOURCE.name, "sha256": digest}],
        },
        "unit": "One participant",
        "context": "The clinical profile contains information available at or before examination. Empty fields have no information in the released profile.",
        "question_text": "Did this participant survive ten years after their examination?",
        "observations": [
            {"name": name, "kind": "text", "column": column}
            for column, name in OBSERVATIONS.items()
        ],
        "target": {"column": "survival", "type": "label", "labels": LABELS},
        "metric": {"id": "balanced_accuracy", "direction": "higher"},
        "split": {
            "description": 'All LB-0042 rows from the official benchmark configuration split "eval", with options mapped to survival outcomes.',
            "test_units_total": len(records),
            "sample": 40,
            "seed": 20261123,
            "strata": "survival",
        },
        "bars": {
            "specialist": {
                "name": "L-Qwen3-0.6B",
                "score": 0.890,
                "locator": "Official benchmark homepage, Selected results, NHANES mortality (binary). Task dashboard declares 4,206 prompts.",
                "snippet": "NHANES 10-year mortality (binary): L-Qwen3-0.6B reaches 0.890 balanced accuracy.",
                "url": "https://longevitybenchmarks.org/",
            },
            "floor": {"kind": "published chance baseline (Cell Figure 3 and Table S6)", "score": 0.50},
            "human": None,
        },
        "comparability": "Same released evaluation split and balanced accuracy in Cell STAR Methods. The specialist score is for the full split; the prompts use a stratified sample with unchanged observation values.",
    }
    (FOLDER / "card.json").write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    print(Counter(row["survival"] for row in records))
    print("Median observation characters:", median(sum(len(row.get(key, "")) for key in OBSERVATIONS) for row in records))


if __name__ == "__main__":
    main()
