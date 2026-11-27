"""Convert the competition GDF and released label archives to rawbench inputs."""
import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
from hashlib import file_digest
from io import BytesIO
import json
from pathlib import Path
import random
from statistics import mean
from struct import unpack_from
import sys
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat

FOLDER = Path(__file__).resolve().parent
SOURCE = FOLDER / "source"
sys.path.insert(0, str(FOLDER.parents[1] / "tool"))
import rawbench

SEED = 20261123
SUBJECTS = tuple(f"B{n:02d}" for n in range(1, 10))
CHANNELS = ("C3", "Cz", "C4")
N_SAMPLES = 1000
SOURCE_URLS = {
    "BCICIV_2b_gdf.zip": "https://www.bbci.de/competition/download/competition_iv/BCICIV_2b_gdf.zip",
    "true_labels.zip": "https://www.bbci.de/competition/iv/results/ds2b/true_labels.zip",
    "competition.html": "https://www.bbci.de/competition/iv/",
    "results.html": "https://www.bbci.de/competition/iv/results/index.html",
    "desc_2b.pdf": "https://www.bbci.de/competition/iv/desc_2b.pdf",
    "bnci-datasets.html": "https://bnci-horizon-2020.eu/database/data-sets",
    "B01E.mat": "https://bnci-horizon-2020.eu/database/data-sets/004-2014/B01E.mat",
    "hmt-net.pdf": "https://mdpi-res.com/d_attachment/mathematics/mathematics-14-02149/article_deploy/mathematics-14-02149.pdf",
}
SOURCE_TERMS = {
    "BCICIV_2b_gdf.zip": "BBCI download terms require recording-group attribution and citation.",
    "true_labels.zip": "Public competition companion archive. BBCI dataset attribution terms apply.",
    "competition.html": "Official public source page for BBCI attribution and citation terms.",
    "results.html": "Official public competition source page for the released labels.",
    "desc_2b.pdf": "Official public dataset documentation from the recording group.",
    "bnci-datasets.html": "Public BNCI catalogue page identifying the licensor and dataset licence.",
    "B01E.mat": "CC BY-ND 4.0, Institute for Knowledge Discovery, Graz University of Technology.",
    "hmt-net.pdf": "CC BY 4.0, Zhang et al.",
}


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_gdf(content):
    """Read the GDF 1.99 layout in this release with explicit format checks."""
    header_size = unpack_from("<H", content, 184)[0] * 256
    size, period_num, period_den, n_channels = unpack_from("<qIIH", content, 236)
    require(content[:8] == b"GDF 1.99" and n_channels == 6 and size > 0
            and header_size == 256 * (1 + n_channels)
            and (period_num, period_den) == (1, 250), "Unexpected GDF header")
    channel_names = [content[256 + 16*i:272 + 16*i].decode("ascii").strip()
                     for i in range(n_channels)]
    require(channel_names[:3] == [f"EEG:{name}" for name in CHANNELS],
            f"Unexpected EEG channel order: {channel_names}")
    require(unpack_from("<6i", content, 256 + 216*n_channels) == (1,) * 6
            and unpack_from("<6i", content, 256 + 220*n_channels) == (3,) * 6,
            "Expected one signed 16-bit value per channel per GDF record")
    require(unpack_from("<3H", content, 256 + 102*n_channels) == (4275,) * 3,
            "Expected EEG units of microvolts")

    phys_min, phys_max, dig_min, dig_max = [
        np.asarray(unpack_from("<3d", content, 256 + start*n_channels))
        for start in (104, 112, 120, 128)
    ]
    require(np.array_equal(phys_min, -phys_max) and np.array_equal(dig_min, -dig_max)
            and np.all(dig_max > 0), "Calibration requires zero offset")
    slopes = phys_max / dig_max
    scale = Fraction(float(slopes[0])).limit_denominator(100000)
    require(np.all(slopes == float(scale)), "Expected a common exact calibration slope")

    signal = np.frombuffer(content, "<i2", size * n_channels, header_size)
    signal = signal.reshape(size, n_channels)[:, :3]
    table = header_size + size * n_channels * 2
    n_events = int.from_bytes(content[table + 1:table + 4], "little")
    require(content[table] == 3 and unpack_from("<f", content, table + 4)[0] == 250
            and len(content) == table + 8 + n_events * 12, "Unexpected GDF event table")
    positions = np.frombuffer(content, "<u4", n_events, table + 8).astype(np.int64) - 1
    codes = np.frombuffer(content, "<u2", n_events, table + 8 + n_events * 4)
    return signal, scale, dig_max, positions, codes


def session(gdf_zip, label_zip, stem):
    signal, scale, dig_max, positions, codes = read_gdf(gdf_zip.read(stem + ".gdf"))
    starts = positions[codes == 768]
    rejected = positions[codes == 1023]
    cue_mask = codes == 783 if stem.endswith("E") else np.isin(codes, (769, 770))
    cues = positions[cue_mask]
    cue_codes = codes[cue_mask]
    key = loadmat(BytesIO(label_zip.read(stem + ".mat")))["classlabel"].ravel()
    require(len(starts) == len(cues) == len(key) and np.all(np.diff(cues) > 0)
            and np.all(cues - starts == 750) and np.isin(key, [1, 2]).all()
            and set(rejected).issubset(starts) and len(set(rejected)) == len(rejected),
            f"{stem}: mismatched trial starts, cue times, keys or artifact markers")
    if stem.endswith("T"):
        require(np.array_equal(cue_codes - 768, key),
                f"{stem}: training cue code disagrees with released key")
    return signal, scale, dig_max, starts, rejected, cues, key


def compare_mat(benchmark, number, signal, scale, starts, rejected, cues, keys):
    require(benchmark["fs"] == 250 and list(benchmark["classes"]) == ["left hand", "right hand"]
            and np.array_equal(benchmark["trial"] - 1, starts)
            and np.array_equal(benchmark["y"], keys)
            and np.array_equal(benchmark["artifacts"].astype(bool), np.isin(starts, rejected)),
            f"B01 session {number}: trial metadata differ in the BNCI MAT copy")
    for start in cues:
        stop = start + N_SAMPLES
        np.testing.assert_allclose(signal[start:stop] * float(scale),
                                   benchmark["X"][start:stop, :3], rtol=0, atol=1e-11)


def make_card(sources, floor_label, floor_score, n_test):
    return {
        "id": FOLDER.name, "title": "EEG decoding of imagined hand movement",
        "version": "1", "domain": "Neuroscience", "record_type": "neural",
        "question": "infer", "track": "direct", "limits": {"prompt_chars": 60000},
        "source": {
            "name": "BCI Competition IV Dataset 2b from Graz University of Technology",
            "url": "https://www.bbci.de/competition/iv/#dataset2b",
            "data_url": SOURCE_URLS["BCICIV_2b_gdf.zip"],
            "licence": "Original BBCI data terms require attribution to the recording group and citation of Leeb et al. (doi:10.1109/TNSRE.2007.906956). BNCI Horizon 2020 identifies the Graz dataset as CC BY-ND 4.0. This conversion is for local research.",
            "access": "public", "retrieved": "2026-11-24",
            "files": [{"path": item["path"], "sha256": item["sha256"]} for item in sources],
        },
        "unit": "One four-second EEG trial",
        "context": "Three bipolar sensorimotor EEG channels were sampled at 250 Hz. Each comma-separated sequence starts at cue onset and contains 1,000 samples in time order. Multiply each signed digital count by the stated calibration factor to get microvolts.",
        "question_text": "Which hand movement was the participant cued to imagine during this EEG trial, left hand or right hand?",
        "observations": [
            {"name": "Microvolts per digital count", "kind": "value", "column": "scale"},
            *[{"name": name + " digital counts", "kind": "text", "column": name}
              for name in CHANNELS],
        ],
        "target": {"column": "class", "type": "label",
                   "labels": {"1": "left hand", "2": "right hand"}},
        "metric": {"id": "accuracy", "direction": "higher", "group_by": "participant"},
        "split": {
            "kind": "official",
            "description": "All labeled trials from official evaluation sessions 04E and 05E across nine participants.",
            "test_units_total": n_test, "sample": 40, "seed": SEED, "strata": "class",
        },
        "bars": {
            "floor": {"kind": "training majority with ties assigned to left hand",
                      "answers": {"strategy": "constant", "value": floor_label},
                      "score": floor_score},
            "specialist": {
                "name": "HMT-Net", "score": 0.896,
                "locator": "Zhang et al. (2026), Table 5, HMT-Net (Ours), Avg ± Std (%) column. Eq. 16 defines accuracy. §§4.1.2–4.1.3 specify the split and signal window.",
                "snippet": "HMT-Net achieves the best average performance with an accuracy of 89.60% and a kappa of 0.79.",
                "url": "https://www.mdpi.com/2227-7390/14/12/2149#tab5-mathematics-14-02149",
            },
            "human": None,
        },
        "comparability": "Same held-out sessions and trial window as HMT-Net, which reports participant-mean accuracy on the full evaluation split after training on the first three sessions per participant. The direct evaluation uses 40 sampled trials with no participant calibration supplied. Both use all three EEG channels at 250 Hz. This offline trial-accuracy task differs from the original online competition's time-resolved kappa.",
    }


def prepare():
    sources = []
    for name, url in SOURCE_URLS.items():
        path = SOURCE / name
        if not path.is_file():
            raise FileNotFoundError(f"Cannot proceed - required data file not found: {path}")
        sources.append({"path": f"source/{name}", "url": url, "bytes": path.stat().st_size,
                        "sha256": digest(path), "retrieved": "2026-11-24", "terms": SOURCE_TERMS[name]})
    mat = loadmat(SOURCE / "B01E.mat", simplify_cells=True)["data"]
    training = Counter()
    records = []
    sessions = {}
    out_of_range = {}
    with ZipFile(SOURCE / "BCICIV_2b_gdf.zip") as gdf, ZipFile(SOURCE / "true_labels.zip") as labels:
        for participant in SUBJECTS:
            for number in range(1, 6):
                stem = f"{participant}{number:02d}{'E' if number > 3 else 'T'}"
                try:
                    signal, scale, dig_max, starts, rejected, cues, keys = session(gdf, labels, stem)
                except (ValueError, KeyError) as error:
                    raise ValueError(f"{stem}: {error}") from error
                sessions[stem] = {"total": len(keys), "marked": len(rejected),
                                  "left": int(np.sum(keys == 1)), "right": int(np.sum(keys == 2))}
                if number <= 3:
                    training.update(map(int, keys))
                    continue
                require(len(keys) == (120 if stem == "B0204E" else 160)
                        and sessions[stem]["left"] == sessions[stem]["right"],
                        f"{stem}: unexpected fixed-split trial counts")
                if participant == "B01":
                    compare_mat(mat[number - 4], number, signal, scale, starts, rejected, cues, keys)
                for i, (cue, key, start) in enumerate(zip(cues, keys, starts, strict=True), 1):
                    window = signal[cue:cue + N_SAMPLES]
                    record_id = f"{stem}-trial-{i:03d}"
                    require(window.shape == (N_SAMPLES, 3)
                            and not np.any(np.all(window == -32768, axis=1)),
                            f"{record_id}: truncated data or inter-run gap")
                    outside = window[np.abs(window.astype(np.int32)) > dig_max]
                    if outside.size:
                        require(start in rejected and np.all(np.isin(outside, (-32768, -2048, 2048))),
                                f"{record_id}: unexpected amplitude beyond header range")
                        out_of_range[record_id] = dict(Counter(map(int, outside)))
                    records.append({
                        "id": record_id, "participant": participant,
                        "session": stem, "trial": i, "cue_sample0": int(cue),
                        "artifact": int(start in rejected), "class": str(key), "scale": str(scale),
                        **{name: ",".join(map(str, window[:, j]))
                           for j, name in enumerate(CHANNELS)},
                    })
    require(len(records) == 2840 and training == {1: 1840, 2: 1840},
            f"Unexpected split counts: train={training}, test={len(records)}")
    pick = {"sample": 40, "seed": SEED, "strata": "class"}
    selected = rawbench.sample_records(records, pick)
    by_subject = {s: Counter(row["class"] for row in selected if row["participant"] == s)
                  for s in SUBJECTS}
    require(all(by_subject.values()) and Counter(row["class"] for row in selected) == {"1": 20, "2": 20},
            "Sample must cover all participants and have 20 trials per class")
    floor_label = str(min(training, key=lambda key: (-training[key], key)))
    label_accuracy = mean(Fraction(counts[floor_label], counts.total()) for counts in by_subject.values())
    card = make_card(sources, floor_label, float(label_accuracy), len(records))

    with (FOLDER / "records.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    save_json(FOLDER / "card.json", card)
    save_json(FOLDER / "source-manifest.json", sources)
    save_json(FOLDER / "extraction-checks.json", {
        "sessions": sessions, "training_counts": dict(training), "test_counts": dict(Counter(
            row["class"] for row in records)), "sample_counts_by_participant": by_subject,
        "sample_artifact_marked": sum(row["artifact"] for row in selected),
        "out_of_header_range_counts_by_trial": out_of_range,
        "out_of_header_range_trials_in_sample": [row["id"] for row in selected
                                               if row["id"] in out_of_range],
        "bnci_mat_cross_check": {"participants": ["B01"], "test_trials": 320,
                                 "calibrated_samples": 320 * 3 * N_SAMPLES},
        "floor_exact": str(label_accuracy),
    })
    print(f"Prepared {len(records)} test trials. Sample: {dict(by_subject)}.")
    print(f"Participant-mean left-hand baseline: {float(label_accuracy):.12f}")


def build_control():
    card, prompts, grading, _ = rawbench.verified_conversion(FOLDER)
    records = rawbench.read_records(FOLDER / "records.csv", card)
    by_id = {record["id"]: record for record in records}
    units = grading["units"]
    selected_ids = {unit["source_id"] for unit in units.values()}
    candidates = defaultdict(list)
    for row in sorted(records, key=lambda record: record["id"]):
        if row["id"] not in selected_ids:
            candidates[row["session"]].append(row)
    rng = random.Random(SEED)
    matched_rows, mapping, donors = [], {}, []
    observations = ["scale", *CHANNELS]
    for item_id, unit in units.items():
        recipient = by_id[unit["source_id"]]
        pool = candidates[recipient["session"]]
        donor = pool.pop(rng.randrange(len(pool)))
        require(donor["scale"] == recipient["scale"], f"{item_id}: donor calibration differs")
        matched_rows.append({**recipient, **{column: donor[column] for column in observations}})
        mapping[item_id] = {"recipient": recipient["id"], "donor": donor["id"]}
        donors.append(donor)

    require(set(mapping) == set(units) and len({d["id"] for d in donors}) == len(units),
            "Matched-replacement IDs or donors are invalid")
    matched_bundle, matched_grading = rawbench.make_bundle(card, matched_rows, {})
    require(matched_grading == grading, "Matched-replacement grading differs from the build")
    rawbench.check_roundtrip(card, matched_rows, matched_bundle)
    rawbench.check_identifiers(card, records, matched_bundle, grading)
    rawbench.check_target_leak(card, grading, matched_bundle)
    rawbench.check_prompt_budget(card, matched_bundle)
    matched_prompts = [row for row in matched_bundle if row["view"] == "record"]
    keys = rawbench.stored_keys(card, units)
    perfect = rawbench.measured_bar(FOLDER, card, units, keys, keys)
    abstain = rawbench.measured_bar(FOLDER, card, units, keys, dict.fromkeys(units))
    constant = rawbench.floor_predictions(card["bars"]["floor"], card, units, [], keys)
    floor = rawbench.measured_bar(FOLDER, card, units, keys, constant)
    require(perfect == 1 and abstain == 0 and floor == card["bars"]["floor"]["score"],
            "Unexpected scorer verification result")
    (FOLDER / "matched-replacement.jsonl").write_bytes(rawbench.jsonl_bytes(matched_prompts))
    save_json(FOLDER / "matched-replacement-key.json", mapping)
    save_json(FOLDER / "control-checks.json", {
        "units_per_view": len(units), "matched_replacement_roundtrip": "pass",
        "matched_replacement_identifier_and_target_checks": "pass",
        "record_prompt_chars_min": min(len(row["prompt"]) for row in prompts if row["view"] == "record"),
        "record_prompt_chars_max": max(len(row["prompt"]) for row in prompts if row["view"] == "record"),
        "matched_replacement_prompt_chars_max": max(len(row["prompt"]) for row in matched_prompts),
        "perfect_accuracy": perfect, "all_abstentions_accuracy": abstain, "constant_accuracy": floor,
        "donor_label_matches": sum(d["class"] == u["target"] for d, u in zip(donors, units.values(), strict=True)),
    })
    print(f"Verified {len(units)} matched replacements. Scorer: key={perfect}, "
          f"constant={floor}, all abstentions={abstain}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "control"))
    args = parser.parse_args()
    try:
        (prepare if args.stage == "prepare" else build_control)()
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
