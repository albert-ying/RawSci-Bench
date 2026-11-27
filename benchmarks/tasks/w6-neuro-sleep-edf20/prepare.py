"""Prepare the Sleep-EDF-20 records using public hypnograms and PSG byte ranges."""

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
import importlib.util
from pathlib import Path
import random
import re
import struct
import sys
from urllib.error import URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source"
BASE = "https://physionet.org/files/sleep-edfx/1.0.0"
DATA = BASE + "/sleep-cassette/"
CHANNEL = "EEG Fpz-Cz"
EPOCH_SECONDS = 30
SAMPLE_RATE = 100
WAKE_EDGE_EPOCHS = 60
PUBLISHED_COUNTS = {"W": 8285, "N1": 2804, "N2": 17799, "N3": 5703, "REM": 7717}
SEED = 20261123
SAMPLE_SIZE = 40
LABELS = {
    "Sleep stage W": "W", "Sleep stage 1": "N1", "Sleep stage 2": "N2",
    "Sleep stage 3": "N3", "Sleep stage 4": "N3", "Sleep stage R": "REM",
    "Sleep stage ?": None, "Movement time": None,
}


@dataclass(frozen=True)
class Epoch:
    psg: str
    hypnogram: str
    onset: int
    annotation: str

    @property
    def id(self):
        return f"{self.psg.removesuffix('-PSG.edf')}-{self.onset:05d}"

    @property
    def stage(self):
        return LABELS[self.annotation]


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_bytes(path):
    if not path.is_file():
        raise FileNotFoundError(f"Cannot proceed - required data file not found: {path}")
    return path.read_bytes()


def read_annotations(path):
    data = read_bytes(path)
    header_length = int(data[184:192])
    decoded = []
    for tal in data[header_length:].split(b"\0"):
        if not tal or tal.endswith(b"\x14\x14"):
            continue
        match = re.fullmatch(rb"\+(\d+)\x15(\d+)\x14([^\x14]+)\x14", tal)
        if not match:
            raise ValueError(f"{path.name}: unexpected EDF+ annotation {tal!r}")
        onset, duration = map(int, match.groups()[:2])
        annotation = match[3].decode("ascii")
        if annotation not in LABELS or onset % EPOCH_SECONDS or duration % EPOCH_SECONDS or not duration:
            raise ValueError(f"{path.name}: invalid stage annotation {tal!r}")
        decoded.append((onset, duration, annotation))
    if not decoded or decoded[0][0] != 0:
        raise ValueError(f"{path.name}: missing first annotation")
    for (start, duration, _), (next_start, _, _) in zip(decoded, decoded[1:]):
        if start + duration != next_start:
            raise ValueError(f"{path.name}: noncontiguous annotations around second {next_start}")
    return decoded


def all_epochs():
    listing = read_bytes(SOURCE / "physionet-directory.html").decode("utf-8")
    psgs = sorted(re.findall(
        r"^sleep-cassette/(SC4[01][0-9][12]E0-PSG\.edf)$",
        read_bytes(SOURCE / "RECORDS").decode("ascii"), re.MULTILINE,
    ))
    hypnograms = sorted(set(re.findall(r"SC4[01][0-9][12]E[A-Z0-9]-Hypnogram\.edf", listing)))
    ann_by_night = {name[:7]: name for name in hypnograms}
    if len(psgs) != 39 or len(hypnograms) != 39 or {name[:7] for name in psgs} != set(ann_by_night):
        raise ValueError("Expected 39 paired nights with identical SC subject and night prefixes")

    kept = []
    for psg in psgs:
        hypnogram = ann_by_night[psg[:7]]
        recording = [
            Epoch(psg, hypnogram, sec, label)
            for start, duration, label in read_annotations(SOURCE / hypnogram)
            for sec in range(start, start + duration, EPOCH_SECONDS)
            if LABELS[label] is not None
        ]
        # The published DeepSleepNet adapter removes unscored epochs before
        # retaining the 60 scored epochs on either side of the sleep period.
        sleep = [index for index, epoch in enumerate(recording) if epoch.stage != "W"]
        first = max(0, sleep[0] - WAKE_EDGE_EPOCHS)
        last = sleep[-1] + WAKE_EDGE_EPOCHS + 1
        kept.extend(recording[first:last])
    counts = Counter(epoch.stage for epoch in kept)
    if counts != PUBLISHED_COUNTS:
        raise ValueError(f"Extracted stage counts {dict(counts)} differ from the published pool")
    return kept


def select_epochs(epochs):
    tool = ROOT.parent.parent / "tool" / "rawbench.py"
    spec = importlib.util.spec_from_file_location("frozen_rawbench", tool)
    frozen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(frozen)
    rows = [{"id": epoch.id, "stage": epoch.stage} for epoch in epochs]
    selected = frozen.sample_records(rows, {"seed": SEED, "sample": SAMPLE_SIZE, "strata": "stage"})
    by_id = {epoch.id: epoch for epoch in epochs}
    return [by_id[row["id"]] for row in selected]


def range_bytes(psg, start, length, path, expected_total=None):
    end = start + length - 1
    metadata = path.with_suffix(".http")
    if path.is_file() and metadata.is_file():
        data = read_bytes(path)
        content_range = metadata.read_text(encoding="ascii").strip()
    else:
        request = Request(DATA + psg, headers={"Range": f"bytes={start}-{end}"})
        for attempt in range(3):
            try:
                with urlopen(request, timeout=25) as response:
                    if response.status != 206:
                        raise ValueError(f"{psg}: expected HTTP 206, received {response.status}")
                    content_range = response.headers["Content-Range"]
                    data = response.read(length + 1)
                break
            except (URLError, TimeoutError) as error:
                if attempt == 2:
                    raise OSError(f"Cannot proceed - required data file not found: {path} ({error})") from error
    match = re.fullmatch(fr"bytes {start}-{end}/(\d+)", content_range)
    if not match or len(data) != length:
        raise ValueError(f"{psg}: received {content_range}, {len(data)} bytes")
    total = int(match[1])
    if expected_total is not None and total != expected_total:
        raise ValueError(f"{psg}: inconsistent source size {total}, expected {expected_total}")
    path.write_bytes(data)
    metadata.write_text(content_range + "\n", encoding="ascii")
    return data, total


def read_header(epoch):
    psg = epoch.psg
    stem = psg.removesuffix(".edf")
    data, total = range_bytes(psg, 0, 2048, SOURCE / f"{stem}.header.bin")
    hypnogram = read_bytes(SOURCE / epoch.hypnogram)
    if data[168:184] != hypnogram[168:184]:
        raise ValueError(f"{psg}: PSG and hypnogram start times differ")
    header_length = int(data[184:192])
    n_records = int(data[236:244])
    n_channels = int(data[252:256])
    if header_length != 256 * (n_channels + 1) or header_length != len(data):
        raise ValueError(f"{psg}: unexpected signal header length {header_length}")
    if float(data[244:252]) != EPOCH_SECONDS or n_records <= 0:
        raise ValueError(f"{psg}: invalid number or duration of EDF records")
    offset = 256
    fields = []
    for width in (16, 80, 8, 8, 8, 8, 8, 80, 8, 32):
        fields.append([
            data[start:start+width].decode("ascii").strip()
            for start in range(offset, offset + width * n_channels, width)
        ])
        offset += width * n_channels
    names, _, unit, pmin, pmax, dmin, dmax, _, samples, _ = fields
    counts = list(map(int, samples))
    channel_index = names.index(CHANNEL)
    if names.count(CHANNEL) != 1 or counts[channel_index] != SAMPLE_RATE * EPOCH_SECONDS or unit[channel_index] != "uV":
        raise ValueError(f"{psg}: unexpected {CHANNEL} units or sampling rate")
    record_bytes = 2 * sum(counts)
    if header_length + record_bytes * n_records != total:
        raise ValueError(f"{psg}: header length and record sizes do not match the HTTP object size")
    calibration = " ".join(field[channel_index] for field in (dmin, dmax, pmin, pmax))
    return header_length, record_bytes, 2 * sum(counts[:channel_index]), calibration, n_records, total


def export_signal_records(epochs, selected):
    rows, units = [], []
    headers = {}
    rng = random.Random(SEED)
    sample_ids = {epoch.id for epoch in selected}
    used_donors = set()
    for epoch in selected:
        if epoch.psg not in headers:
            headers[epoch.psg] = read_header(epoch)
        header_length, record_bytes, channel_offset, calibration, n_records, total = headers[epoch.psg]
        index = epoch.onset // EPOCH_SECONDS
        if index >= n_records:
            raise ValueError(f"{epoch.id}: requested epoch starts past end of PSG")
        start = header_length + index * record_bytes + channel_offset
        path = SOURCE / f"{epoch.id}.fpz-cz.bin"
        count = SAMPLE_RATE * EPOCH_SECONDS
        data, _ = range_bytes(epoch.psg, start, 2 * count, path, total)
        values = struct.unpack(f"<{count}h", data)
        digital_min, digital_max, _, _ = map(int, calibration.split())
        if min(values) < digital_min or max(values) > digital_max:
            raise ValueError(f"{epoch.id}: decoded samples exceed EDF calibration limits")
        rows.append({
            "id": epoch.id, "stage": epoch.stage, "calibration": calibration,
            "counts": ",".join(map(str, values)),
        })
        candidates = [
            donor for donor in epochs
            if donor.psg == epoch.psg and abs(donor.onset - epoch.onset) >= 600
            and donor.id not in sample_ids and donor.id not in used_donors
        ]
        donor = rng.choice(candidates)
        used_donors.add(donor.id)
        units.append({
            "id": epoch.id, "subject": epoch.psg[3:5], "psg": epoch.psg,
            "hypnogram": epoch.hypnogram, "onset_seconds": epoch.onset,
            "source_annotation": epoch.annotation, "stage": epoch.stage,
            "range_start": start, "range_end": start + len(data) - 1,
            "psg_bytes": total, "matched_replacement_onset_seconds": donor.onset,
        })
    save_csv(ROOT / "records.csv", rows)
    save_csv(ROOT / "selected_units.csv", units)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inventory", "signals"))
    args = parser.parse_args()
    epochs = all_epochs()
    selected = select_epochs(epochs)
    print(f"Eligible: {len(epochs)} {dict(sorted(Counter(epoch.stage for epoch in epochs).items()))}")
    print(f"Selected: {len(selected)} {dict(sorted(Counter(epoch.stage for epoch in selected).items()))}")
    if args.command == "inventory":
        save_csv(ROOT / "eligible_epochs.csv", [
            {"id": epoch.id, "psg": epoch.psg, "hypnogram": epoch.hypnogram,
             "onset_seconds": epoch.onset, "stage": epoch.stage, "source_annotation": epoch.annotation}
            for epoch in epochs
        ])
    else:
        export_signal_records(epochs, selected)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(str(error))
