"""
Étape 3 — Prétraitement (preprocessing) et augmentation de données (data augmentation).

Entrée : un échantillon issu de sampling/sampled_data/*.npz
    points  [N, 3]  float32
    normals [N, 3]  float32
    labels  [N]     int64

1) PRÉTRAITEMENT (toujours appliqué : train, validation, test ET inférence)
   - normalize_unit_sphere : centrage (soustraction du barycentre) puis mise à
     l'échelle pour que le point le plus éloigné soit à distance 1.
     -> le réseau voit toujours des données dans la même plage de valeurs.

2) AUGMENTATION (uniquement pendant l'entraînement, jamais en val/test/inférence)
   - RandomRotation : rotation 3D aléatoire (points ET normales)
   - RandomScale    : facteur d'échelle isotrope aléatoire (points seulement)
   - Jitter         : petit bruit gaussien sur les points (pas sur les normales)
   - ShufflePoints  : permutation aléatoire de l'ordre des points
                      (points, normales et labels permutés ENSEMBLE)

Usage typique (dans le Dataset PyTorch) :
    from transforms import get_transforms
    tf = get_transforms(train=True)
    sample = tf(dict(np.load(path)))

Démo :
    python transforms.py                 # applique les transformations à un échantillon
    python transforms.py --export-ply    # + .ply avant/après pour visualiser
"""

import argparse
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# 1) Prétraitement
# ---------------------------------------------------------------------------
class NormalizeUnitSphere:
    """Centre le nuage sur son barycentre et le ramène dans la sphère unité.

    Stocke 'center' et 'scale' dans l'échantillon : à l'inférence, on en a
    besoin pour revenir en millimètres (dénormalisation).
    Les normales ne changent pas : une translation et une échelle isotrope
    ne modifient pas les directions.
    """

    def __call__(self, s):
        pts = s["points"].astype(np.float32)
        center = pts.mean(axis=0)
        pts = pts - center
        scale = np.linalg.norm(pts, axis=1).max()
        s["points"] = pts / scale
        if "height" in s:                        # une longueur : même mise à l'échelle
            s["height"] = (s["height"] / scale).astype(np.float32)
        s["center"], s["scale"] = center, np.float32(scale)
        return s


# ---------------------------------------------------------------------------
# 2) Augmentations (train uniquement)
# ---------------------------------------------------------------------------
def random_rotation_matrix(rng):
    """Rotation 3D uniforme (sur SO(3)) via un quaternion unitaire aléatoire."""
    q = rng.normal(size=4)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ], dtype=np.float32)


class RandomRotation:
    """Les objets peuvent être accrochés sur n'importe quelle face :
    le modèle doit reconnaître une sphère quelle que soit l'orientation."""

    def __init__(self, rng):
        self.rng = rng

    def __call__(self, s):
        R = random_rotation_matrix(self.rng)
        s["points"] = s["points"] @ R.T
        if "normals" in s:
            s["normals"] = s["normals"] @ R.T   # les normales tournent aussi !
        return s


class RandomScale:
    """Échelle ISOTROPE (même facteur sur x, y, z) : les normales restent valides.
    (Une échelle anisotrope déformerait les formes et fausserait les normales.)"""

    def __init__(self, rng, low=0.8, high=1.2):
        self.rng, self.low, self.high = rng, low, high

    def __call__(self, s):
        factor = self.rng.uniform(self.low, self.high)
        s["points"] = s["points"] * factor
        if "height" in s:                        # la hauteur grandit avec l'objet
            s["height"] = (s["height"] * factor).astype(np.float32)
        # normal_var est sans unité : inchangée
        return s


class Jitter:
    """Bruit gaussien (sigma) écrêté (clip) : simule un capteur imparfait
    et empêche le réseau d'apprendre par cœur des coordonnées exactes."""

    def __init__(self, rng, sigma=0.01, clip=0.03):
        self.rng, self.sigma, self.clip = rng, sigma, clip

    def __call__(self, s):
        noise = np.clip(self.rng.normal(0, self.sigma, s["points"].shape),
                        -self.clip, self.clip)
        s["points"] = (s["points"] + noise).astype(np.float32)
        return s


class ShufflePoints:
    """Permute l'ordre des points. Points, normales et labels doivent être
    permutés avec LA MÊME permutation, sinon les labels ne correspondent plus."""

    def __init__(self, rng):
        self.rng = rng

    def __call__(self, s):
        perm = self.rng.permutation(len(s["points"]))
        for key in ("points", "normals", "labels", "height", "normal_var"):
            if key in s:
                s[key] = s[key][perm]
        return s


class Compose:
    """Enchaîne plusieurs transformations (comme torchvision.transforms.Compose)."""

    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, s):
        for t in self.transforms:
            s = t(s)
        return s


def get_transforms(train, seed=None):
    """train=True  -> prétraitement + augmentations
       train=False -> prétraitement seul (validation, test, inférence)"""
    rng = np.random.default_rng(seed)
    if not train:
        return Compose([NormalizeUnitSphere()])
    return Compose([
        NormalizeUnitSphere(),
        RandomRotation(rng),
        RandomScale(rng),
        Jitter(rng),
        ShufflePoints(rng),
    ])


# ---------------------------------------------------------------------------
# Démo / vérifications
# ---------------------------------------------------------------------------
COLORS = np.array([(0, 200, 0), (255, 220, 0), (255, 105, 180),
                   (255, 60, 0), (0, 220, 220)], dtype=np.uint8)


def write_point_ply(path, points, labels):
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                   ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    rec = np.empty(len(points), dtype=dt)
    rec["x"], rec["y"], rec["z"] = points.T
    rec["red"], rec["green"], rec["blue"] = COLORS[labels].T
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(points)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\n"
              "end_header\n")
    with open(path, "wb") as fh:
        fh.write(header.encode("ascii"))
        fh.write(rec.tobytes())


def describe(name, s):
    p = s["points"]
    print(f"{name:<14} centre={p.mean(0).round(3)}  "
          f"rayon max={np.linalg.norm(p, axis=1).max():.3f}  "
          f"min={p.min(0).round(2)}  max={p.max(0).round(2)}")


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path,
                    default=here.parent / "sampling" / "sampled_data" / "sample_0000.npz")
    ap.add_argument("--export-ply", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    raw = dict(np.load(args.input))
    describe("brut (mm)", raw)

    val = get_transforms(train=False)(dict(raw))
    describe("val/test", val)
    print(f"{'':<14} center={val['center'].round(2)} mm, scale={val['scale']:.2f} mm")

    tr = get_transforms(train=True, seed=args.seed)(dict(raw))
    describe("train (augm.)", tr)

    # Vérifications (sanity checks)
    n = np.linalg.norm(tr["normals"], axis=1)
    print(f"\nnormales unitaires après rotation : {np.allclose(n, 1, atol=1e-5)}")
    same = np.array_equal(np.bincount(tr["labels"], minlength=5),
                          np.bincount(raw["labels"], minlength=5))
    print(f"répartition des labels conservée : {same}")

    if args.export_ply:
        out = here / "demo"
        out.mkdir(exist_ok=True)
        write_point_ply(out / "1_brut.ply", raw["points"], raw["labels"])
        write_point_ply(out / "2_normalise.ply", val["points"], val["labels"])
        write_point_ply(out / "3_augmente.ply", tr["points"], tr["labels"])
        print(f"\n.ply écrits dans {out}")


if __name__ == "__main__":
    main()
