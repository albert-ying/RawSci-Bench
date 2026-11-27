"""One-off: 2D depiction coordinates for the input compounds of USPTO-MIT unit u001.

Reads the record from the benchmark prompt, lays each dot-separated component out with RDKit
(Compute2DCoords, CoordGen off), and writes atoms and bonds to specimen_mol_layout.json.
"""
import json, sys
from datetime import date
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem

prompts, out = sys.argv[1], sys.argv[2]
row = next(json.loads(l) for l in open(prompts) if json.loads(l)["view"] == "record")
lines = row["prompt"].split("\n")
smiles = lines[lines.index("Input compound SMILES") + 1].strip()
comps = []
for smi in smiles.split("."):
    mol = Chem.MolFromSmiles(smi)
    AllChem.Compute2DCoords(mol)
    Chem.Kekulize(mol, clearAromaticFlags=False)
    conf = mol.GetConformer()
    atoms = []
    for a in mol.GetAtoms():
        p = conf.GetAtomPosition(a.GetIdx())
        atoms.append({"el": a.GetSymbol(), "x": round(p.x, 3), "y": round(p.y, 3), "h": a.GetTotalNumHs(), "ar": a.GetIsAromatic()})
    bonds = [{"a": b.GetBeginAtomIdx(), "b": b.GetEndAtomIdx(), "order": int(b.GetBondTypeAsDouble()), "ring": b.IsInRing()} for b in mol.GetBonds()]
    comps.append({"smiles": smi, "atoms": atoms, "bonds": bonds})
json.dump({"test": "w8-uspto-mit", "item_id": row["item_id"], "smiles": smiles, "rdkit": rdBase.rdkitVersion,
           "made": date.today().isoformat(), "method": "RDKit Compute2DCoords on each dot-separated component, kekulized bond orders",
           "components": comps}, open(out, "w"), indent=1)
print(smiles, [len(c["atoms"]) for c in comps], rdBase.rdkitVersion)
