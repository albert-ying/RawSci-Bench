"""Prepare the Golden split and a first-match atom-mapping baseline."""

from collections import defaultdict, deque
from pathlib import Path
import sys

from rdkit import Chem
from rdkit.Chem import AllChem

FOLDER = Path(__file__).resolve().parent
SOURCE = FOLDER / "source"
WORK = FOLDER.parents[2]
sys.path.extend([str(WORK / "downloads/wave4-H3"), str(WORK / "exp1/tool")])
from h3_util import card, native, observation, read_csv, source, specialist, write_csv
from scorer import score_unit


def remove_maps(reaction):
    parsed = AllChem.ReactionFromSmarts(reaction, useSmiles=True)
    def render(side):
        molecules = []
        for mol in side:
            copy = Chem.Mol(mol)
            for atom in copy.GetAtoms():
                atom.SetAtomMapNum(0)
            molecules.append(Chem.MolToSmiles(copy, canonical=True, isomericSmiles=True))
        return ".".join(sorted(molecules))
    return ">".join(render(side) for side in (parsed.GetReactants(), parsed.GetAgents(), parsed.GetProducts()))


def first_element_match(reaction):
    def molecules(side):
        return [Chem.MolFromSmiles(mol) for mol in side.split(".")] if side else []

    reactants, agents, products = reaction.split(">")
    left, right = molecules(reactants), molecules(products)
    available = defaultdict(deque)
    next_map = 1
    for mol in left:
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(next_map)
            available[atom.GetAtomicNum()].append(next_map)
            next_map += 1
    for mol in right:
        for atom in mol.GetAtoms():
            matches = available[atom.GetAtomicNum()]
            if matches:
                atom.SetAtomMapNum(matches.popleft())

    def render(side):
        return ".".join(Chem.MolToSmiles(mol, canonical=False, isomericSmiles=True) for mol in side)
    return ">".join((render(left), agents, render(right)))


def main():
    rows = []
    for row in read_csv(SOURCE / "golden.csv"):
        uid = "golden-" + row["original_id"]
        key = row["mapped_rxn"]
        reaction = remove_maps(key)
        baseline = first_element_match(reaction)
        if score_unit(dict(key=key, answer=key)) != 1:
            raise ValueError(f"{uid}: reference self-match failed")
        rows.append(dict(id=uid, reaction=reaction, mapped=key, element_match=baseline))
    assert len(rows) == 1758 and len({r["id"] for r in rows}) == len(rows)
    write_csv(FOLDER / "records.csv", rows)
    data = "https://raw.githubusercontent.com/snu-micc/LocalMapper/8ff6b3ff2109d834388d4e08ba69399ed3419cad/"
    code = "https://raw.githubusercontent.com/yvsgrndjn/atommap_eval/cc37c1ecbc4978ce2a9fc50562ef370cdb8ef4bf/"
    paper = "https://pmc.ncbi.nlm.nih.gov/articles/PMC13678721/"
    urls = {
        "golden.csv": data + "data/Golden/test_data.csv", "golden-LICENSE": data + "LICENSE",
        "atommap-README.md": code + "README.md", "atommap-LICENSE": code + "LICENSE",
        "paper.xml": "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC13678721/fullTextXML",
        "rxnmapper-README.md": "https://raw.githubusercontent.com/yvsgrndjn/RXNMapper_v2/bfa575bc02a075665dd9a8a222f5a960b6390895/README.md",
    }
    for path in sorted((SOURCE / "atommap_eval").glob("*.py")):
        urls["atommap_eval/" + path.name] = code + "src/atommap_eval/" + path.name
    licence = 'Golden release “Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)”. Scoring code “MIT License”.'
    card(
        FOLDER, title="Atom mapping across chemical reactions", record_type="reaction", operation="compute",
        unit="One chemical reaction equation",
        context="The equation lists reactants and products as SMILES. Write the same reaction with atom-map numbers inside square brackets. Assign each product atom one unique map number that matches its corresponding reactant atom. Retain molecular connectivity and stereochemistry.",
        question="Which reactant atoms correspond to the product atoms? Return a single atom-mapped reaction SMILES.",
        observations=[observation("Reaction SMILES", "reaction")],
        target=dict(column="mapped", type="text_exact", normalize="none"),
        metric=native("Reaction-graph isomorphism accuracy"),
        total=len(rows), description="The 1,758 Golden reactions filtered by Chen et al. and used in RXNMapper-v2 Table 1.",
        source=source(FOLDER, "RXNMapper-v2 Golden evaluation", paper, urls, licence),
        floor=dict(kind="Match each product atom to the first unused same-element reactant atom",
                   answers=dict(strategy="column", column="element_match")),
        specialist=specialist("RXNMapper-v2", 0.8912, "Table 1, Golden dataset column, RXNMapper-v2 row",
                              "RXNMapper-v2 89.12%", paper + "#tab1"),
        comparability="Golden is the first named open evaluation set in the paper and uses the 1,758 filtered references from the authors' cited Chen et al. release. Unmapped SMILES are canonicalized independently after stripping map indices. The scorer applies the published canonicalization and graph comparator, and invalid or absent model answers score zero. Saved RXNMapper-v2 per-reaction answers were not located. Prompts may be redistributed noncommercially under CC BY-NC-SA 4.0 with attribution and changes indicated.",
    )


if __name__ == "__main__":
    main()
