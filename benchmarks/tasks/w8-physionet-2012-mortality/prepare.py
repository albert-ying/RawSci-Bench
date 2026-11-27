"""Join the original set C observations and outcomes without changing data rows."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import tarfile


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source"
PHYSIONET = "https://physionet.org/files/challenge-2012/1.0.0/"
CHALLENGE = "https://physionet.org/content/challenge-2012/1.0.0/"
SCORES = "https://archive.physionet.org/challenge/2012/top-scores.shtml"
LICENCE = "https://opendatacommons.org/licenses/by/1-0/"


def read_outcomes(path):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, strict=True))
    outcomes = {row["RecordID"]: row["In-hospital_death"] for row in rows}
    if len(outcomes) != 4000 or len(rows) != len(outcomes) or set(outcomes.values()) != {"0", "1"}:
        raise ValueError(f"{path}: expected unique records and both mortality outcomes")
    return outcomes


def read_test_archive(path):
    records = {}
    with tarfile.open(path) as archive:
        for member in archive:
            if not member.isfile():
                continue
            raw = archive.extractfile(member).read().decode("ascii").splitlines()
            record_id = Path(member.name).stem
            if record_id in records or raw[:2] != ["Time,Parameter,Value", f"00:00,RecordID,{record_id}"]:
                raise ValueError(f"{path}: invalid header or duplicate member {member.name}")
            for time, parameter, _ in csv.reader(raw[2:], strict=True):
                hours, minutes = map(int, time.split(":"))
                if not (0 <= hours * 60 + minutes <= 48 * 60 and 0 <= minutes < 60) or parameter == "RecordID":
                    raise ValueError(f"{path}: invalid observation at {time} in {member.name}")
            records[record_id] = "\n".join([raw[0], *raw[2:]])
    return records


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def source_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    train = read_outcomes(SOURCE / "Outcomes-a.txt")
    outcomes = read_outcomes(SOURCE / "Outcomes-c.txt")
    records = read_test_archive(SOURCE / "set-c.tar.gz")
    if records.keys() != outcomes.keys() or train.keys() & outcomes.keys():
        raise ValueError("set C records and outcomes must join exactly, with no overlap with set A")

    majority = Counter(train.values()).most_common(1)[0][0]
    if majority != "0":
        raise ValueError("expected survival to be the majority outcome in official training set A")
    with (ROOT / "records.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "icu_observations", "in_hospital_death"])
        for record_id in sorted(outcomes):
            writer.writerow([record_id, records[record_id], outcomes[record_id]])

    urls = {
        **{name: PHYSIONET + name for name in ("set-c.tar.gz", "Outcomes-c.txt", "Outcomes-a.txt", "score.c")},
        "challenge.html": CHALLENGE,
        "top-scores.html": SCORES,
        "odc-by.html": LICENCE,
    }
    source_files = [{"path": f"source/{name}", "sha256": source_hash(SOURCE / name)} for name in urls]
    save_json(SOURCE / "manifest.json", [{**entry, "url": urls[Path(entry["path"]).name], "retrieved": "2026-11-25"}
                                         for entry in source_files])
    card = {
        "id": ROOT.name,
        "version": "1",
        "title": "In-hospital mortality from the first 48 hours of ICU observations",
        "domain": "Health records and society",
        "record_type": "ehr",
        "track": "direct",
        "question": "forecast",
        "source": {
            "name": "PhysioNet/CinC Challenge 2012 Event 1",
            "url": CHALLENGE,
            "data_url": PHYSIONET + "set-c.tar.gz",
            "licence": "Open Data Commons Attribution License v1.0",
            "access": "public",
            "retrieved": "2026-11-25",
            "files": source_files,
        },
        "unit": "One adult intensive care stay",
        "context": (
            "The table gives measurements and admission descriptors from the first 48 hours in intensive care. "
            "Times are hours and minutes after ICU admission. For Gender, 0 means female and 1 means male. "
            "ICUType codes 1–4 mean coronary, cardiac surgery recovery, medical, and surgical intensive care. "
            "A value of -1 indicates missing or unknown data. Some rows in the source have blank parameter names."
        ),
        "question_text": "Did the patient die during this hospitalization or survive to hospital discharge?",
        "observations": [{"name": "Time-stamped ICU observations", "kind": "text", "column": "icu_observations"}],
        "target": {"column": "in_hospital_death", "type": "label", "labels": {"0": "survived", "1": "died"}},
        "metric": {
            "id": "native",
            "name": "Event 1 minimum of sensitivity and positive predictive value",
            "direction": "higher",
            "best": 1.0,
            "missing": 0.0,
            "scorer": {"argv": ["python3", "-B", "scorer.py"], "aggregation": "pooled"},
        },
        "split": {
            "kind": "official",
            "description": "The original challenge's final ranking on set C, released as set-c.tar.gz and Outcomes-c.txt.",
            "test_units_total": len(outcomes),
            "sample": 40,
            "seed": 20261123,
            "strata": "in_hospital_death",
        },
        "bars": {
            "specialist": {
                "name": "Johnson et al. Bayesian ensemble",
                "score": 0.5353,
                "locator": "Official top scores, Event 1, first participant row, held-out set C",
                "snippet": "Alistair Johnson, Nic Dunkley, Louis Mayaud, Athanasios Tsanas, Andrew Kramer, Gari Clifford | 0.5353",
                "url": SCORES,
            },
            "floor": {"kind": "Training set A majority: survival", "score": 0.0,
                      "answers": {"strategy": "constant", "value": majority}},
            "human": None,
        },
        "comparability": (
            "Same official split, sampled. Event 1 is the first challenge task. The specialist score is for all "
            "4,000 set C stays and no public per-stay predictions from the winning entry were located. "
            "The published pooled Event 1 formula is implemented for arbitrary sample sizes because the reference "
            "C program requires exactly 4,000 rows. With no positive denominator, the score is zero. "
            "Unparseable or missing answers count as errors on the same eligible units. "
            "Redistribution of the observations requires attribution under ODC-BY 1.0."
        ),
    }
    save_json(ROOT / "card.json", card)
    print(f"set A: {Counter(train.values())}; set C: {Counter(outcomes.values())}; exact ID join")


if __name__ == "__main__":
    main()
