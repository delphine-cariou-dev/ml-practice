"""
Découpage train / val / test commun à tout le projet (3D et 2D).

Une seule fonction, utilisée partout, pour que les mêmes objets soient
toujours dans la même pile : un objet du test 3D est aussi dans le test 2D.
Le découpage est enregistré dans <dossier de données>/split.json.
"""

import json
from pathlib import Path

import numpy as np


def compute_split(names, val_frac=0.15, test_frac=0.15, seed=0):
    """names : noms d'objets (sans extension). Découpage aléatoire mais reproductible."""
    names = sorted(names)
    perm = list(np.random.default_rng(seed).permutation(names))
    n_val, n_test = int(len(perm) * val_frac), int(len(perm) * test_frac)
    return {"test": sorted(perm[:n_test]),
            "val": sorted(perm[n_test:n_test + n_val]),
            "train": sorted(perm[n_test + n_val:])}


def load_or_make_split(split_file, names, seed=0, overwrite=False):
    """Lit split_file s'il existe, sinon le crée à partir de names.
    Renvoie {"train": [...], "val": [...], "test": [...]} (noms sans extension)."""
    split_file = Path(split_file)
    if split_file.exists() and not overwrite:
        data = json.loads(split_file.read_text())
        return {s: [Path(n).stem for n in data[s]] for s in ("train", "val", "test")}
    split = compute_split([Path(n).stem for n in names], seed=seed)
    split_file.parent.mkdir(parents=True, exist_ok=True)
    split_file.write_text(json.dumps({"seed": seed, **split}, indent=1))
    return split
