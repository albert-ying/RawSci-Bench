"""Extract the archived official Caco2_Wang scaffold split."""

import csv
import hashlib
from io import TextIOWrapper
import json
from pathlib import Path
from statistics import median
import sys
from zipfile import ZipFile

FOLDER = Path(__file__).resolve().parent
SOURCE = FOLDER / "source"
WORK = FOLDER.parents[2]
sys.path.append(str(WORK / "downloads/wave4-H3"))
from h3_util import card, native, observation, source, specialist, write_csv


def main():
    archive = SOURCE / "admet_group.zip"
    metadata = json.loads((SOURCE / "dataverse-dataset.json").read_text())["data"]
    assert metadata["license"]["name"] == "CC0 1.0"
    published = next(entry["dataFile"]["checksum"] for entry in metadata["files"]
                     if entry["label"] == archive.name)
    with archive.open("rb") as stream:
        assert published["type"] == "MD5" and hashlib.file_digest(stream, "md5").hexdigest() == published["value"]
    with ZipFile(archive) as data:
        def rows(name):
            with TextIOWrapper(data.open(f"admet_group/caco2_wang/{name}.csv"), encoding="utf-8") as stream:
                return list(csv.DictReader(stream))
        train_val, test = rows("train_val"), rows("test")
    assert (len(train_val), len(test)) == (728, 182)
    assert not ({row["Drug"] for row in train_val} & {row["Drug"] for row in test})
    assert len({row["Drug"] for row in train_val + test}) == 906
    write_csv(FOLDER / "records.csv",
              [dict(id=f"tdc-source-row-{i}", smiles=row["Drug"], log_papp=row["Y"])
               for i, row in enumerate(test, start=2)])
    link = "https://tdcommons.ai/benchmark/admet_group/01caco2/"
    code = "https://raw.githubusercontent.com/mims-harvard/TDC/c310c35f27e3f506411018ac43d97b8ba23ca652/"
    data_url = "https://dataverse.harvard.edu/api/access/datafile/4426004"
    urls = {
        "admet_group.zip": data_url,
        "dataverse-dataset.json": "https://dataverse.harvard.edu/api/datasets/:persistentId/versions/:latest?persistentId=doi:10.7910/DVN/21LKWG",
        "data-page.html": "https://tdcommons.ai/single_pred_tasks/adme/",
        "leaderboard.html": link,
        "tdc-evaluator.py": code + "tdc/evaluator.py", "tdc-metadata.py": code + "tdc/metadata.py",
        "tdc-LICENSE": code + "LICENSE",
        "caliciboost-submission.ipynb": "https://raw.githubusercontent.com/Calici/CaliciBoost/a11251fb87cfb7c84d3021564aa11b7154492d3d/submission.ipynb",
    }
    licence = 'Official benchmark archive “CC0 1.0” in Harvard Dataverse. TDC’s source task page states “Not Specified. CC BY 4.0.” PyTDC code is MIT.'
    card(
        FOLDER, title="Caco-2 apparent permeability", record_type="small_molecule", operation="infer",
        unit="One compound with an experimental Caco-2 permeability measurement",
        context="Caco-2 apparent permeability Papp is measured in cm/s. Report the base-10 logarithm of its value in those units.",
        question="What log10 Caco-2 apparent permeability do you predict for this compound?",
        observations=[observation("Compound SMILES", "smiles")],
        target=dict(column="log_papp", type="number"),
        metric=native("Caco-2 mean absolute error", lower=True, aggregation="pooled"),
        total=len(test), description="Caco2_Wang official ADMET group scaffold-held-out test file with 182 source rows.",
        source=source(FOLDER, "TDC ADMET Caco2_Wang", link, urls, licence),
        floor=dict(kind="Median target of the 728 official training and validation rows",
                   answers=dict(strategy="constant", value=median(float(row["Y"]) for row in train_val))),
        specialist=specialist("CaliciBoost", 0.256, "TDC Caco2_Wang leaderboard rank 1 MAE column",
                              "CaliciBoost 0.256 ± 0.006", link + "#leaderboard"),
        comparability="Caco2_Wang is the first endpoint in the ADMET leaderboard. The canonical downloadable split holds 182 test rows and 728 training and validation rows across 906 unique structures. Source rows and log10 target values are retained unchanged. TDC's standard MAE requires complete predictions on the 40 selected rows for every scored arm. CaliciBoost reports its mean over five training seeds on the full test split. Its release contains code and an aggregate score, with no saved per-compound predictions located. SMILES prompts may be redistributed under the Dataverse archive's CC0 terms. Credit Wang et al. and TDC.",
    )


if __name__ == "__main__":
    main()
