"""Join the released random-test split with CompleteRXN's saved CRB answers."""

import ast
import csv
import io
import statistics
import sys
import tarfile
from pathlib import Path

FOLDER = Path(__file__).resolve().parent
SOURCE = FOLDER / "source"
WORK = FOLDER.parents[2]
sys.path.extend([str(WORK / "downloads/wave4-H3"), str(WORK / "exp1/tool")])
from h3_util import card, native, observation, read_csv, source, specialist, write_csv, write_json
from scorer import score_pairs


def load_author_compose():
    path = SOURCE / "official/score_predictions.py"
    wanted = {"_merge_side", "compose_completed_reaction"}
    tree = ast.parse(path.read_text())
    body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in wanted]
    assert {node.name for node in body} == wanted
    namespace = {}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["compose_completed_reaction"]


def main():
    compose = load_author_compose()
    coverage = [r for r in read_csv(SOURCE / "coverage.csv") if r["split"] == "random"]
    totals = [int(r["evaluated"]) for r in coverage]
    by_rep = []
    with tarfile.open(SOURCE / "official/filtered_scores.tar.gz") as archive:
        for rep, total in enumerate(totals):
            filename = f"CRB_random_seed{42 + rep}_rep{rep}.csv"
            with io.TextIOWrapper(archive.extractfile(filename)) as data:
                released = list(csv.DictReader(data))
            eligible = read_csv(SOURCE / f"eligible-{rep}.csv")
            predictions = read_csv(SOURCE / f"predictions-{rep}.tsv", delimiter="\t")
            assert len(eligible) == len(released) == len(predictions) == total
            assert [r["Unique_identifier"] for r in eligible] == [r["Unique_identifier"] for r in released]
            assert [r["original_index"] for r in predictions] == [r["original_index"] for r in released]
            by_rep.append((released, predictions))

    split = {r["Unique_identifier"] for r in read_csv(SOURCE / "split-0.csv") if r["random_split"] == "2"}
    assert len(split) == int(coverage[0]["test_observations"])
    union = {r["Unique_identifier"] for released, _ in by_rep for r in released}
    decoded = {}
    order = []
    with (SOURCE / "benchmark_final.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            uid = row["Unique_identifier"]
            if uid in split:
                order.append(uid)
            if uid in union:
                assert uid not in decoded
                decoded[uid] = (row["InputReaction_harmonized"], row["TargetReaction_with_stereo"])
    assert decoded.keys() == union
    assert all(order[int(r["original_index"])] == r["Unique_identifier"] for r in by_rep[0][0])

    summary = []
    for rep, (released, predictions) in enumerate(by_rep):
        expected = {r["Unique_identifier"]: int(r["equivalence"]) for r in released}
        records = []
        for label, pred in zip(released, predictions):
            uid = label["Unique_identifier"]
            incomplete, reference = decoded[uid]
            records.append(dict(id=uid, reaction=incomplete, completion=reference,
                                crb_answer=compose(incomplete, pred["top1_prediction"])))
        references = [{"reaction_id": row["id"], "reference": row["completion"]} for row in records]
        responses = [{"reaction_id": row["id"], "prediction": row["crb_answer"]} for row in records]
        values, stats = score_pairs(references, responses)
        discordant = [r["reaction_id"] for r in values if expected[r["reaction_id"]] != r["equivalence"]]
        summary.append(dict(rep=rep, official_equivalence=statistics.mean(expected.values()),
                            rescored_equivalence=stats["equivalence_pct"] / 100, total=len(records),
                            mismatches=discordant))
        print(f"Repetition {rep}: {stats['equivalence_pct']:.6f}% on {len(records)}, {len(discordant)} differing calls", flush=True)
        if rep == 0:
            write_csv(FOLDER / "records.csv", records)
    write_json(FOLDER / "specialist-reproduction.json", summary)

    dataset = "https://huggingface.co/datasets/Intelligent-molecular-systems/completeRXN-benchmark/resolve/main/"
    release = "https://huggingface.co/datasets/Intelligent-molecular-systems/completeRXN-reproduction/resolve/main/"
    git = "https://raw.githubusercontent.com/Intelligent-molecular-systems/CompleteRxn-Benchmarking/ff7f30311cc74913a7e39b85bf312c8b4dfba3db/"
    paper = "https://arxiv.org/html/2605.00222"
    urls = {"benchmark_final.csv": dataset + "benchmark_final.csv", "paper.html": paper,
            "dataset-README.md": dataset + "README.md", "coverage.csv": dataset + "eligibility/coverage.csv",
            "split-0.csv": dataset + "random_splits/benchmark_final_random_splits_rep0_seed42.csv"}
    for rep in range(5):
        urls[f"eligible-{rep}.csv"] = dataset + f"eligibility/random_rep{rep}.csv"
        urls[f"predictions-{rep}.tsv"] = release + f"results/main/predictions/crb/random/random_seed{42 + rep}_rep{rep}/top1_predictions_with_stats.txt"
    for name in ["__init__.py", "balance.py", "equivalence.py", "scoring.py", "io.py", "dataset.json"]:
        key = "src/completerxn/" + name
        urls["official/" + key] = git + key
    for name, repo_path in {
        "LICENSE": "LICENSE", "pyproject.toml": "pyproject.toml",
        "score_predictions.py": "models/constrained_reaction_balancer/score_predictions.py",
        "score_benchmark.py": "analysis/score_benchmark.py",
        "filtered_scores.tar.gz": "results/main/scores/filtered_scores.tar.gz",
        "per_repetition.csv": "results/main/scores/per_repetition.csv",
        "provenance.json": "results/main/scores/provenance.json",
    }.items():
        urls["official/" + name] = git + repo_path
    licence = '“This dataset is released under the MIT License, like the code repository.” The USPTO extraction is CC0 and FlowER is MIT.'
    card(
        FOLDER, title="Completion of atom-imbalanced reactions", record_type="reaction", operation="complete",
        unit="One incomplete chemical reaction equation",
        context="The left side lists reactants and reagents, and the right side lists the recorded products. Dots delimit molecules. Add missing species on either side as needed, preserving the observed molecules and stereochemistry. Repeat a molecule if its stoichiometric count exceeds one.",
        question="What is the complete atom- and charge-balanced reaction? Give one full reaction SMILES in the form reactants>>products.",
        observations=[observation("Incomplete reaction SMILES", "reaction")],
        target=dict(column="completion", type="text_exact", normalize="none"),
        metric=native("Top-1 reaction equivalence accuracy"),
        total=totals[0], description="Vocabulary-filtered test rows of the first published random split repetition.",
        source=source(FOLDER, "CompleteRXN", paper, urls, licence),
        floor=dict(kind="Constant water identity reaction", answers=dict(strategy="constant", value="O>>O")),
        specialist=specialist("Constrained Reaction Balancer", 0.9928, "Table 1, random split, CRB, top-1 equivalence accuracy",
                              "CRB 98.22 ± 0.06 99.28% ± 0.06", paper, "crb_answer"),
        comparability="The abstract leads with the random split. The adapter uses its first released repetition and the shared in-vocabulary test population. The published specialist score averages five repetitions, and the saved predictions are rescored on the full released populations and evaluated on the same 40 units as the adapter. Input and reference stereochemistry are preserved, using the public v2 scorer with stereo enabled. Prompts may be redistributed with the CompleteRXN and FlowER MIT notices and USPTO attribution.",
    )


if __name__ == "__main__":
    main()
