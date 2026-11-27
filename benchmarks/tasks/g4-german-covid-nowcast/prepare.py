import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path
from statistics import mean


FOLDER = Path(__file__).resolve().parent
COMMIT = "0081bad6deca43e19570c37dd91cd405138fab41"
REPO = "https://github.com/dwolffram/hospitalization-nowcast-hub-evaluation"
PAPER = "https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1011394"
FILES = (
    "data/scores/scores.csv.gz",
    "data/scores/wis_national.csv",
    "data/submissions_KIT-frozen_baseline.csv.gz",
    "data/truth_2022-08-08.csv",
)
QUANTILES = (0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975)
BASELINE = "KIT-frozen_baseline"


def national(row):
    return (row["location"], row["age_group"]) == ("DE", "00+")


def national_quantile(row):
    return row["type"] == "quantile" and national(row)


def unit_key(row):
    return row["forecast_date"], row["target_end_date"]


def read_rows(path):
    local = FOLDER / Path(path).name
    reader = gzip.open if local.suffix == ".gz" else open
    with reader(local, "rt", encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def prepare():
    score_rows, quantiles, losses = {}, defaultdict(Counter), defaultdict(list)
    for row in read_rows(FILES[1]):
        score_rows[row["model"]] = row
    for row in read_rows(FILES[0]):
        if national_quantile(row):
            model = row["model"]
            quantiles[model][(*unit_key(row), float(row["quantile"]))] += 1
            losses[model].append(float(row["score"]))

    best = min(score_rows, key=lambda model: float(score_rows[model]["score"]))
    scored = quantiles[BASELINE]
    keys = sorted({(origin, target) for origin, target, _ in scored})
    expected = Counter((origin, target, q) for origin, target in keys for q in QUANTILES)
    assert len(keys) == 4591 and set(score_rows) == set(quantiles)
    assert all(rows == expected for rows in quantiles.values())
    for model, values in losses.items():
        # The unit-level publication rounds component scores to five decimals.
        assert abs(mean(values) - float(score_rows[model]["score"])) < 0.000005

    report = defaultdict(dict)
    for row in read_rows(FILES[2]):
        if national_quantile(row) and row["quantile"] == "0.5":
            origin, target = unit_key(row)
            assert target not in report[origin]
            report[origin][target] = row["value"]
    truth = {}
    for row in read_rows(FILES[3]):
        if national(row):
            assert row["date"] not in truth
            truth[row["date"]] = row["truth"]
    dates = sorted(report)
    assert len(dates) == 159 and (dates[0], dates[-1]) == ("2021-11-22", "2022-04-29")

    panels = {}
    for origin, values in report.items():
        report_date = date.fromisoformat(origin)
        expected_dates = [(report_date - timedelta(days=lag)).isoformat() for lag in range(29)]
        assert set(values) == set(expected_dates)
        panels[origin] = [values[day] for day in expected_dates]

    lag_columns = [f"reported_{lag}" for lag in range(29)]
    records = []
    for index, (origin, day) in enumerate(keys, 1):
        lag = (date.fromisoformat(origin) - date.fromisoformat(day)).days
        records.append([f"g4hospital-{index:04d}", origin, lag, *panels[origin], f"[{truth[day]}]"])
    published_floor = float(score_rows[BASELINE]["score"])
    floor = mean(abs(int(report[origin][day]) - int(truth[day])) for origin, day in keys)
    assert abs(floor - published_floor) < 1e-9

    files = []
    for path in FILES:
        local = FOLDER / Path(path).name
        with local.open("rb") as stream:
            files.append({"path": local.name, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()})
    file_evidence = f"{REPO}/blob/{COMMIT}/{FILES[1]}"
    card = {
        "id": FOLDER.name,
        "title": "German COVID-19 hospitalization nowcasting",
        "version": "2",
        "domain": "Health records and society",
        "record_type": "epidemiology",
        "question": "complete",
        "source": {
            "name": "Wolffram et al. German hospitalization nowcast evaluation",
            "url": PAPER,
            "data_url": f"{REPO}/tree/{COMMIT}/data",
            "licence": "CC BY 4.0 (Robert Koch Institute hospitalization data)",
            "access": "public",
            "retrieved": "2026-11-23",
            "files": files,
        },
        "unit": "One day with a preliminary national hospitalization count",
        "context": (
            "The daily counts describe people in Germany whose positive COVID-19 test was registered "
            "in the seven days ending on each reference day and who were recorded as hospitalized. "
            "Counts can rise as hospitalization reports arrive. The observations give the preliminary counts "
            "for the 29 days covered by the nowcast. Day 0 is the report date."
        ),
        "question_text": (
            "What are the requested quantiles for the eventual seven-day hospitalization count "
            "for the specified day?"
        ),
        "observations": [
            {"name": "Report date", "kind": "value", "column": "report_date"},
            {"name": "Days back for the day of interest", "kind": "value", "column": "days_back"},
            {"name": "Preliminary seven-day counts by days back", "kind": "series",
             "columns": {"prefix": "reported_", "start": 0, "count": 29}},
        ],
        "target": {"column": "final_count", "type": "number_list", "length": 7},
        # The study takes twice the mean pinball loss over its seven quantiles.
        # Rawbench's quantile scorer implements that normalization exactly.
        "metric": {"id": "crps_quantile", "direction": "lower", "quantiles": list(QUANTILES)},
        "split": {
            "description": (
                "The common national and all-age units in Figure 7 from issue dates 2021-11-22 "
                "through 2022-04-29 and lags 0 through 28 days. Outcomes use the 2022-08-08 "
                "revision. Rawbench draws 40 origin and reference-date pairs without replacement."
            ),
            "test_units_total": len(keys),
            "sample": 40,
            "seed": 20261123,
        },
        "bars": {
            "specialist": {
                "name": best,
                "score": float(score_rows[best]["score"]),
                "locator": "Figure 7 top-left panel data, wis_national.csv, ILM row, score column",
                "snippet": ",".join(score_rows[best].values()),
                "url": file_evidence,
            },
            "floor": {"kind": "Published FrozenBaseline national mean WIS", "score": published_floor},
            "human": None,
        },
        "comparability": (
            "Same national test-unit frame and absolute WIS. Rawbench computes it as twice the mean "
            "pinball loss over the study's seven quantiles. The specialist and floor use all 4591 units. "
            "ILM also uses confirmed-case counts and a longer delay history."
        ),
    }
    with (FOLDER / "records.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "report_date", "days_back", *lag_columns, "final_count"])
        writer.writerows(records)
    (FOLDER / "card.json").write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    print(f"{len(keys)} matched units, {len(dates)} complete report dates, {len(score_rows)} published scores")
    print(f"Specialist {best}: {score_rows[best]['score']}; verified FrozenBaseline: {floor}")


if __name__ == "__main__":
    prepare()
