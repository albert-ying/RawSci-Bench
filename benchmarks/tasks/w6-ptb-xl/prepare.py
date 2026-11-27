"""Select the official PTB-XL fold and read the selected WFDB format-16 files."""

import ast
import csv
import importlib.util
from functools import lru_cache
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

FOLDER = Path(__file__).resolve().parent
SOURCE = FOLDER / "source"
WORK = FOLDER.parents[2]
BASE_URL = "https://physionet.org/files/ptb-xl/1.0.3/"
CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
SPLIT = {"sample": 40, "seed": 20261123, "strata": "label_pattern"}


@lru_cache(maxsize=1)
def load_tool():
    path = WORK / "exp1/tool/rawbench.py"
    spec = importlib.util.spec_from_file_location("rawbench", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def select_records():
    data = pd.read_csv(SOURCE / "ptbxl_database.csv", usecols=[
        "ecg_id", "patient_id", "strat_fold", "scp_codes", "filename_lr", "filename_hr",
    ]).set_index("ecg_id")
    assert data.groupby("patient_id").strat_fold.nunique().max() == 1
    data["scp_codes"] = data.scp_codes.map(ast.literal_eval)
    upstream = SOURCE / "benchmarking-utils.py"
    definition = next(node for node in ast.parse(upstream.read_text()).body
                      if isinstance(node, ast.FunctionDef)
                      and node.name == "compute_label_aggregations")
    scope = {"pd": pd}
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(upstream), "exec"), scope)
    data = scope[definition.name](data, str(SOURCE) + "/", "superdiagnostic")
    expected = {9: {"NORM"}, 17: set(), 63: {"MI"}, 65: {"CD"},
                162: {"MI", "CD", "HYP", "STTC"}, 318: {"STTC"}}
    for ecg_id, labels in expected.items():
        assert set(data.loc[ecg_id, "superdiagnostic"]) == labels, ecg_id
    eligible = data[data.superdiagnostic_len.gt(0)]
    train = eligible[eligible.strat_fold.le(8)]
    test = eligible[eligible.strat_fold.eq(10)]
    assert {label for labels in test.superdiagnostic for label in labels} == set(CLASSES)
    candidate = [
        {"id": f"ecg-{int(idx):05d}", "label_pattern": label_pattern(row.superdiagnostic),
         "patient_id": int(row.patient_id), "filename_lr": row.filename_lr,
         "filename_hr": row.filename_hr} for idx, row in test.iterrows()
    ]
    selected = load_tool().sample_records(candidate, SPLIT)
    sample_counts = {
        name: sum(int(row["label_pattern"][index]) for row in selected)
        for index, name in enumerate(CLASSES)
    }
    assert all(0 < value < SPLIT["sample"] for value in sample_counts.values()), sample_counts
    counts = {
        "total_fold10": int(data.strat_fold.eq(10).sum()),
        "eligible_fold10": len(test),
        "eligible_training": len(train),
        "fold10_positive_counts": {label: int(test.superdiagnostic.map(lambda x: label in x).sum())
                                   for label in CLASSES},
        "train_positive_counts": {label: int(train.superdiagnostic.map(lambda x: label in x).sum())
                                  for label in CLASSES},
        "sample_positive_counts": sample_counts,
        "sample_patients": len({row["patient_id"] for row in selected}),
    }
    return candidate, selected, counts


def label_pattern(labels):
    return "".join(str(int(label in labels)) for label in CLASSES)


def expected_hashes():
    return {name: digest for digest, name in (
        line.split(maxsplit=1) for line in (SOURCE / "SHA256SUMS.txt").read_text().splitlines()
    )}


def fetch(relative, hashes):
    path = SOURCE / relative
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + ".part")
        try:
            subprocess.run([
                "/usr/bin/curl", "-q", "-fLsS", "--retry", "2", "--max-time", "30",
                "--max-filesize", "130000", BASE_URL + relative, "-o", str(temp),
            ], check=True)
            path.write_bytes(temp.read_bytes())
        finally:
            temp.unlink(missing_ok=True)
    if load_tool().sha_file(path) != hashes[relative]:
        raise ValueError(f"source SHA-256 mismatch: {path}")
    return path


def read_signal(stem, hz, hashes):
    head = fetch(stem + ".hea", hashes)
    data = fetch(stem + ".dat", hashes)
    lines = head.read_text().splitlines()
    record, num_leads, rate, length, *_ = lines[0].split()
    assert (record, int(num_leads), int(rate), int(length)) == (head.stem, 12, hz, hz * 10), head
    signals = np.fromfile(data, dtype="<i2")
    assert signals.size == hz * 10 * len(LEADS), data
    by_lead = {}
    for index, (line, samples) in enumerate(zip(lines[1:13], signals.reshape(-1, 12).T, strict=True)):
        filename, fmt, gain, adc_bits, adc_zero, first, check, skew, lead = line.split()
        assert (filename, fmt, gain, adc_bits, adc_zero, skew, lead) == (
            data.name, "16", "1000.0(0)/mV", "16", "0", "0", LEADS[index]
        ), (head, line)
        assert int(samples[0]) == int(first), (head, lead)
        assert int(samples.sum()) % 65536 == int(check) % 65536, (head, lead)
        assert not (samples == -32768).any(), (head, lead)
        by_lead[lead] = ",".join(map(str, samples.tolist()))
    return by_lead


def main():
    hashes = expected_hashes()
    tool = load_tool()
    for filename in ("ptbxl_database.csv", "scp_statements.csv", "LICENSE.txt"):
        assert tool.sha_file(SOURCE / filename) == hashes[filename], filename
    all_eligible, selected, counts = select_records()
    print(json.dumps(counts, sort_keys=True), flush=True)
    count_500 = 0
    for row in selected:
        high = read_signal(row["filename_hr"], 500, hashes)
        high_chars = sum(map(len, high.values()))
        if high_chars > tool.PROMPT_CHAR_LIMIT:
            count_500 = high_chars
            counts["500_hz_witness"] = {"ecg_id": row["id"], "signal_chars": high_chars}
            print(f"500 Hz witness exceeds prompt limit: {row['id']} {high_chars}", flush=True)
            break
    hz = 100 if count_500 else 500
    rate_key = "filename_lr" if hz == 100 else "filename_hr"
    with ThreadPoolExecutor(max_workers=32) as pool:
        signals = pool.map(lambda row: read_signal(row[rate_key], hz, hashes), all_eligible)
        write_records(all_eligible, selected, signals, hz, counts)


def write_records(all_eligible, selected, signals, hz, counts):
    selected_ids = {row["id"] for row in selected}
    sample_signal_chars = {}
    partial_records = FOLDER / "records.partial.csv"
    fields = ["id", "label_pattern", "target", *LEADS]
    with partial_records.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for index, (row, waveform) in enumerate(zip(all_eligible, signals, strict=True), 1):
            if row["id"] in selected_ids:
                sample_signal_chars[row["id"]] = sum(map(len, waveform.values()))
            if index % 250 == 0:
                print(f"Validated {index} fold-10 waveforms", flush=True)
            pattern = row["label_pattern"]
            writer.writerow({"id": row["id"], "label_pattern": pattern,
                             "target": json.dumps(list(map(int, pattern))), **waveform})
    counts["used_hz"] = hz
    counts["sample_signal_chars"] = [sample_signal_chars[row["id"]] for row in selected]
    counts["selected"] = selected
    (FOLDER / "selection.json").write_text(json.dumps(counts, indent=2) + "\n")
    partial_records.replace(FOLDER / "records.csv")
    print(f"Prepared {len(all_eligible)} records and verified the {len(selected)}-record selection at {hz} Hz",
          flush=True)


if __name__ == "__main__":
    main()
