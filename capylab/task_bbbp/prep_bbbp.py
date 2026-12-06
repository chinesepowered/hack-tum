"""Precompute MoleculeNet BBBP features with a Bemis-Murcko scaffold split (70/15/15)."""
import csv
import urllib.request
from collections import defaultdict

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, Lipinski
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")


def featurize(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024)
    bits = np.asarray(fp, dtype=np.float32)
    desc = np.array([
        Descriptors.MolWt(mol),
        Descriptors.MolLogP(mol),
        Descriptors.TPSA(mol),
        Lipinski.NumHDonors(mol),
        Lipinski.NumHAcceptors(mol),
        Lipinski.NumRotatableBonds(mol),
        Lipinski.NumAromaticRings(mol),
        mol.GetNumHeavyAtoms(),
        Lipinski.FractionCSP3(mol),
        Lipinski.RingCount(mol),
    ], dtype=np.float32)
    scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    return (bits, desc), scaf


def main():
    url = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/BBBP.csv"
    urllib.request.urlretrieve(url, "/data/BBBP.csv")
    rows = []
    with open("/data/BBBP.csv", newline="") as f:
        for r in csv.DictReader(f):
            feat, scaf = featurize(r["smiles"])
            if feat is not None:
                rows.append((feat[0], feat[1], float(r["p_np"]), scaf))

    # Bemis-Murcko scaffold split (deterministic: largest scaffolds -> train, then val, then test)
    groups = defaultdict(list)
    for i, (_, _, _, scaf) in enumerate(rows):
        groups[scaf].append(i)
    ordered = sorted(groups.values(), key=lambda g: (-len(g), g[0]))
    n = len(rows)
    n_tr, n_va = int(0.70 * n), int(0.15 * n)
    tr_idx, va_idx, te_idx = [], [], []
    for g in ordered:
        if len(tr_idx) + len(g) <= n_tr:
            tr_idx.extend(g)
        elif len(va_idx) + len(g) <= n_va:
            va_idx.extend(g)
        else:
            te_idx.extend(g)

    def pack(idxs):
        bits = np.stack([rows[i][0] for i in idxs])
        desc = np.stack([rows[i][1] for i in idxs])
        y = np.array([rows[i][2] for i in idxs], dtype=np.float32)
        return bits, desc, y

    b_tr, d_tr, y_tr = pack(tr_idx)
    b_va, d_va, y_va = pack(va_idx)
    b_te, d_te, y_te = pack(te_idx)

    # Standardize physicochemical descriptors using train split only (no leakage)
    mu = d_tr.mean(axis=0, keepdims=True)
    sd = d_tr.std(axis=0, keepdims=True) + 1e-6
    X_tr = torch.tensor(np.concatenate([b_tr, (d_tr - mu) / sd], axis=1), dtype=torch.float32)
    X_va = torch.tensor(np.concatenate([b_va, (d_va - mu) / sd], axis=1), dtype=torch.float32)
    X_te = torch.tensor(np.concatenate([b_te, (d_te - mu) / sd], axis=1), dtype=torch.float32)

    torch.save({
        "X_tr": X_tr, "y_tr": torch.tensor(y_tr),
        "X_va": X_va, "y_va": torch.tensor(y_va),
        "X_te": X_te, "y_te": torch.tensor(y_te),
    }, "/data/bbbp_features.pt")
    print(f"Saved /data/bbbp_features.pt: train={len(tr_idx)}, val={len(va_idx)}, test={len(te_idx)}")


if __name__ == "__main__":
    main()
