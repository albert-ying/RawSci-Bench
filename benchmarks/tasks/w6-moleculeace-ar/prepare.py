"""Select the AR cliff evaluation population from the corrected MoleculeACE release."""

from collections import Counter
import math
from pathlib import Path
from statistics import mean
import sys

FOLDER = Path(__file__).resolve().parent
SOURCE = FOLDER / "source"
WORK = FOLDER.parents[2]
sys.path.append(str(WORK / "downloads/wave4-H3"))
from h3_util import card, native, observation, read_csv, source, specialist, write_csv


def main():
    table = read_csv(SOURCE / "CHEMBL1871_Ki.csv")
    counts = Counter((row["split"], row["cliff_mol"]) for row in table)
    assert counts == {("train", "0"): 395, ("train", "1"): 130,
                      ("test", "0"): 102, ("test", "1"): 32}
    for row in table:
        value = float(row["y [pEC50/pKi]"])
        assert math.isclose(value, 9 - math.log10(float(row["exp_mean [nM]"])), abs_tol=1e-12)
        assert math.isclose(value, 9 + float(row["y"]), abs_tol=1e-12)
    train_mean = mean(float(row["y [pEC50/pKi]"]) for row in table if row["split"] == "train")
    rows = [dict(id=f"ar-source-row-{i}", smiles=row["smiles"], pki=row["y [pEC50/pKi]"])
            for i, row in enumerate(table, start=2) if (row["split"], row["cliff_mol"]) == ("test", "1")]
    assert len(rows) == len({r["smiles"] for r in rows}) == 32
    write_csv(FOLDER / "records.csv", rows)

    all_results = read_csv(SOURCE / "MoleculeACE_results.csv")
    contenders = [(i, row) for i, row in enumerate(all_results, start=2) if row["dataset"] == "CHEMBL1871_Ki"]
    line, best = min(contenders, key=lambda item: float(item[1]["cliff_rmse"]))
    code = "https://raw.githubusercontent.com/molML/MoleculeACE/7e6de0bd2968c56589c580f2a397f01c531ede26/"
    result = "MoleculeACE/Data/results/MoleculeACE_results.csv"
    result_page = "https://github.com/molML/MoleculeACE/blob/7e6de0bd2968c56589c580f2a397f01c531ede26/" + result
    paper = "https://pmc.ncbi.nlm.nih.gov/articles/PMC9749029/"
    urls = {
        "CHEMBL1871_Ki.csv": code + "MoleculeACE/Data/benchmark_data/CHEMBL1871_Ki.csv",
        "official_utils.py": code + "MoleculeACE/benchmark/utils.py",
        "MoleculeACE_results.csv": code + result,
        "README.md": code + "README.md", "LICENCE": code + "LICENCE",
        "paper.xml": "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC9749029/fullTextXML",
        "correction.html": "https://pmc.ncbi.nlm.nih.gov/articles/PMC11683855/",
        "chembl-licensing.html": "https://chembl.github.io/chembl-licensing/",
    }
    licence = 'Underlying ChEMBL v29 data “CC Attribution-ShareAlike 3.0 Unported license”. MoleculeACE scorer under the repository MIT licence.'
    card(
        FOLDER, title="Androgen receptor inhibitor potency", record_type="small_molecule", operation="intervene",
        unit="One compound with an experimentally measured androgen receptor inhibition constant",
        context="The target is the human androgen receptor. Report pKi, the negative base-10 logarithm of the inhibition constant in molar units.",
        question="What pKi do you predict for this compound against the human androgen receptor?",
        observations=[observation("Compound SMILES", "smiles")],
        target=dict(column="pki", type="number"), metric=native("Activity-cliff RMSE", lower=True, aggregation="pooled"),
        total=len(rows), description="All 32 activity-cliff rows in the corrected official androgen receptor test split of 134 compounds.",
        source=source(FOLDER, "MoleculeACE androgen receptor", paper, urls, licence),
        floor=dict(kind="Mean pKi of all 525 official training compounds", answers=dict(strategy="constant", value=train_mean)),
        specialist=specialist(f'{best["algorithm"]} with {best["descriptor"]}', float(best["cliff_rmse"]),
                              f"Corrected authors' results CSV line {line}, cliff_rmse",
                              ",".join(best.values()), result_page + f"#L{line}"),
        comparability="The abstract leads with potency prediction on activity cliffs across multiple targets. Androgen receptor is the first endpoint in corrected Table 1. Equation 2 and the released code score the 32 flagged test compounds. The prompt and floor use the released pKi column. Its nine-unit translation from the original training target leaves RMSE invariant. The 31-compound original cliff split differs from this correction. Per-compound predictions for the best verified corrected-split score were not located. Every scored arm requires all 32 finite answers. Prompt redistribution requires ChEMBL v29 attribution and CC BY-SA 3.0 terms.",
    )


if __name__ == "__main__":
    main()
