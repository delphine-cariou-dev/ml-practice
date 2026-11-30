"""
Étape 4 — Dataset et DataLoader PyTorch.

Rôle :
  1. découper les fichiers .npz en train / validation / test (split reproductible)
  2. Dataset : charger UN échantillon, appliquer les transformations
     (preprocessing/transforms.py), renvoyer des tenseurs
  3. DataLoader : regrouper les échantillons en batchs, mélanger (train seulement)
  4. calculer les poids de classes (class weights) sur le TRAIN pour la loss

Formes des tenseurs renvoyés par le DataLoader :
    x : float32 [B, C, N]   B = batch, C = 3 (xyz) ou 6 (xyz + normales), N = points
    y : int64   [B, N]      un label par point
  -> [B, C, N] car PointNet utilise des Conv1d (canaux en 2e dimension).

Démo :
    python dataset.py
    python dataset.py --batch-size 16 --no-normals
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, get_worker_info

ROOT = Path(__file__).resolve().parent.parent          # .../ml-practice
sys.path.insert(0, str(ROOT / "preprocessing"))
from transforms import get_transforms  # noqa: E402

DEFAULT_DATA = ROOT / "sampling" / "sampled_data"
SPLIT_FILE = Path(__file__).resolve().parent / "split.json"
CLASS_NAMES = ["box", "cylinder", "sphere", "cube", "pyramid"]
NUM_CLASSES = len(CLASS_NAMES)


# ---------------------------------------------------------------------------
# 1) Split train / val / test
# ---------------------------------------------------------------------------
def make_split(data_dir=DEFAULT_DATA, val_frac=0.15, test_frac=0.15, seed=0,
               split_file=SPLIT_FILE, overwrite=False):
    """Découpe aléatoire MAIS reproductible (seed fixe), sauvegardée dans
    split.json : le test set reste le même d'une expérience à l'autre
    (sinon on compare des modèles sur des données différentes)."""
    if split_file.exists() and not overwrite:
        return json.loads(split_file.read_text())

    files = sorted(p.name for p in Path(data_dir).glob("*.npz"))
    if not files:
        raise SystemExit(f"Aucun .npz dans {data_dir}")
    rng = np.random.default_rng(seed)
    files = list(rng.permutation(files))
    n_val, n_test = int(len(files) * val_frac), int(len(files) * test_frac)
    split = {
        "data_dir": str(Path(data_dir).resolve()),
        "seed": seed,
        "test": sorted(files[:n_test]),
        "val": sorted(files[n_test:n_test + n_val]),
        "train": sorted(files[n_test + n_val:]),
    }
    split_file.write_text(json.dumps(split, indent=1))
    return split


# ---------------------------------------------------------------------------
# 2) Dataset
# ---------------------------------------------------------------------------
class PointCloudSegDataset(Dataset):
    """Un élément = un nuage de points complet (N points) + ses N labels."""

    def __init__(self, data_dir, files, train, use_normals=True, seed=None):
        self.paths = [Path(data_dir) / f for f in files]
        self.train = train
        self.use_normals = use_normals
        self.transform = get_transforms(train=train, seed=seed)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        sample = dict(np.load(self.paths[idx]))       # points, normals, labels
        sample = self.transform(sample)               # normalisation (+ augmentations)

        feats = [sample["points"]]
        if self.use_normals:
            feats.append(sample["normals"])
        x = np.concatenate(feats, axis=1).astype(np.float32)   # [N, C]
        x = torch.from_numpy(x).transpose(0, 1).contiguous()   # [C, N]
        y = torch.from_numpy(sample["labels"].astype(np.int64))  # [N]
        return x, y


def worker_init_fn(worker_id):
    """Piège classique : avec num_workers > 0, chaque worker reçoit une COPIE
    du générateur aléatoire -> tous les workers feraient les mêmes
    augmentations. On re-crée donc les transformations avec une graine propre
    au worker (PyTorch la change aussi à chaque époque)."""
    info = get_worker_info()
    ds = info.dataset
    ds.transform = get_transforms(train=ds.train, seed=info.seed % 2**32)


# ---------------------------------------------------------------------------
# 3) Poids de classes (pour la loss, étape 5)
# ---------------------------------------------------------------------------
def class_frequencies(data_dir, files):
    counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    for f in files:
        counts += np.bincount(np.load(Path(data_dir) / f)["labels"], minlength=NUM_CLASSES)
    return counts / counts.sum()


def compute_class_weights(freqs):
    """Poids inverses de la fréquence, adoucis par un log (formule d'ENet) :
    w_c = 1 / ln(1.02 + f_c). Classe rare -> poids fort, sans exploser."""
    return 1.0 / np.log(1.02 + freqs)


# ---------------------------------------------------------------------------
# 4) DataLoaders
# ---------------------------------------------------------------------------
def make_dataloaders(data_dir=DEFAULT_DATA, batch_size=16, use_normals=True,
                     num_workers=0, seed=0):
    split = make_split(data_dir, seed=seed)
    common = dict(batch_size=batch_size, num_workers=num_workers,
                  pin_memory=torch.cuda.is_available(),
                  worker_init_fn=worker_init_fn if num_workers > 0 else None,
                  persistent_workers=num_workers > 0)

    train_ds = PointCloudSegDataset(data_dir, split["train"], train=True,
                                    use_normals=use_normals, seed=seed)
    val_ds = PointCloudSegDataset(data_dir, split["val"], train=False, use_normals=use_normals)
    test_ds = PointCloudSegDataset(data_dir, split["test"], train=False, use_normals=use_normals)

    loaders = {
        # shuffle=True seulement pour le train ; drop_last évite un dernier
        # batch de taille 1 qui perturberait la BatchNorm
        "train": DataLoader(train_ds, shuffle=True, drop_last=True, **common),
        "val": DataLoader(val_ds, shuffle=False, **common),
        "test": DataLoader(test_ds, shuffle=False, **common),
    }
    freqs = class_frequencies(data_dir, split["train"])
    return loaders, freqs, compute_class_weights(freqs)


# ---------------------------------------------------------------------------
# Démo
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--normals", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--num-workers", type=int, default=0)
    args = ap.parse_args()

    loaders, freqs, weights = make_dataloaders(args.data, args.batch_size,
                                               args.normals, args.num_workers)
    for name, dl in loaders.items():
        print(f"{name:<5}: {len(dl.dataset):>5} échantillons -> {len(dl):>4} batchs")

    x, y = next(iter(loaders["train"]))
    print(f"\nUn batch d'entraînement : x {tuple(x.shape)} {x.dtype} | "
          f"y {tuple(y.shape)} {y.dtype}")
    print(f"  coordonnées dans [{x[:, :3].min():.2f}, {x[:, :3].max():.2f}]"
          f"  (normalisées + augmentées)")

    print("\nClasse      fréquence (train)   poids")
    for i, n in enumerate(CLASS_NAMES):
        print(f"{n:<10}{100 * freqs[i]:>12.1f} %{weights[i]:>12.2f}")
    print(f"\nSplit sauvegardé dans {SPLIT_FILE}")


if __name__ == "__main__":
    main()
