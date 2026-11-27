import csv
import hashlib
import json
import math
import random
from pathlib import Path


FOLDER = Path(__file__).resolve().parent
SOURCE = FOLDER / "test.csv"
SOURCE_SHA256 = "b5f93e84e0d86ab4bf1532bacc43e68c9c0b2df37e0ab775a61599af0f486ea3"
TEST_ROWS = 10_318
SEED = 20261123
TARGET = "formation_energy_per_atom"
FIELDS = ("id", "description", TARGET)


def prepare():
    if not SOURCE.is_file():
        raise ValueError(f"Cannot proceed - required data file not found: {SOURCE}")
    with SOURCE.open("rb") as file:
        source_hash = hashlib.file_digest(file, "sha256").hexdigest()
    if source_hash != SOURCE_SHA256:
        raise ValueError(f"SHA-256 mismatch: {SOURCE}")

    csv.field_size_limit(1_000_000)
    with SOURCE.open(encoding="utf-8", newline="") as file:
        records = [
            {"id": f"mpf-{index:05d}", "description": row["description"], TARGET: row[TARGET]}
            for index, row in enumerate(csv.DictReader(file), start=1)
        ]
    if len(records) != TEST_ROWS:
        raise ValueError(f"Expected {TEST_ROWS} test rows, read {len(records)}")
    if any(not record["description"].strip() or not math.isfinite(float(record[TARGET])) for record in records):
        raise ValueError("The official split contains an empty description or a nonfinite formation energy")

    pool = sorted(random.Random(SEED).sample(records, 5_000), key=lambda row: row["id"])
    output = FOLDER / "records.csv"
    with output.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(pool)
    print(json.dumps({"test_rows": len(records), "candidate_rows": len(pool), "seed": SEED,
                      "source_sha256": source_hash, "records": str(output)}))


if __name__ == "__main__":
    try:
        prepare()
    except (OSError, ValueError, csv.Error, KeyError) as error:
        raise SystemExit(str(error)) from error
