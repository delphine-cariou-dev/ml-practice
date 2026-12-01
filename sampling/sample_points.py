"""
Échantillonnage de surface pondéré par l'aire (area-weighted surface sampling).

Transforme chaque maillage .ply (généré par training-data/generate_data.py)
en nuage de points (point cloud) prêt pour l'entraînement :

  - N points tirés uniformément sur la SURFACE du maillage
    (un triangle est choisi avec une probabilité proportionnelle à son aire,
     puis un point est tiré uniformément dans ce triangle par coordonnées
     barycentriques)
  - chaque point hérite du label du triangle dont il est issu
  - features : x, y, z  (+ nx, ny, nz = normale du triangle si --normals)

Sortie : un fichier .npz par maillage, contenant
    points  : float32 [N, 3]
    normals : float32 [N, 3]          (si --normals)
    labels  : int64   [N]             (si le .ply est labellisé)

Usage :
    python sample_points.py                         # labelled_data -> sampled_data, N=2048, normales
    python sample_points.py -n 4096 --no-normals
    python sample_points.py --input ../training-data/no_labelled_data --output sampled_unlabelled
    python sample_points.py --export-ply            # + .ply de points colorés pour visualiser
    python sample_points.py --input ../training-data/test-set --output sampled_4096_feat/test -n 4096 --features height,normal_var
"""

import argparse
from pathlib import Path

import numpy as np

from point_features import FEATURES, compute_features

CLASS_NAMES = ["box", "cylinder", "sphere", "cube", "pyramid"]
CLASS_COLORS = np.array([(0, 200, 0), (255, 220, 0), (255, 105, 180),
                         (255, 60, 0), (0, 220, 220)], dtype=np.uint8)

PLY_TYPES = {"char": "i1", "uchar": "u1", "short": "<i2", "ushort": "<u2",
             "int": "<i4", "uint": "<u4", "float": "<f4", "double": "<f8",
             "int8": "i1", "uint8": "u1", "int32": "<i4", "uint32": "<u4",
             "float32": "<f4", "float64": "<f8"}


# ---------------------------------------------------------------------------
# Lecture PLY (binaire little-endian, maillages triangulaires)
# ---------------------------------------------------------------------------
def read_ply(path):
    """Renvoie (vertices [V,3], faces [F,3], face_labels [F] ou None)."""
    data = Path(path).read_bytes()
    end = data.index(b"end_header") + len(b"end_header")
    end = data.index(b"\n", end) + 1
    header = data[:end].decode("ascii").splitlines()
    if "format binary_little_endian 1.0" not in header:
        raise ValueError(f"{path}: seul le PLY binaire little-endian est supporté")

    elements, current = [], None
    for line in header:
        tok = line.split()
        if tok[0] == "element":
            current = {"name": tok[1], "count": int(tok[2]), "props": []}
            elements.append(current)
        elif tok[0] == "property":
            if tok[1] == "list":   # property list <count_type> <item_type> <name>
                current["props"].append((tok[4], "list", tok[2], tok[3]))
            else:
                current["props"].append((tok[2], PLY_TYPES[tok[1]]))

    offset, out = end, {}
    for el in elements:
        fields = []
        for p in el["props"]:
            if p[1] == "list":     # on suppose des triangles (liste de 3)
                fields += [(p[0] + "_n", PLY_TYPES[p[2]]), (p[0], PLY_TYPES[p[3]], 3)]
            else:
                fields.append(p)
        dt = np.dtype(fields)
        arr = np.frombuffer(data, dtype=dt, count=el["count"], offset=offset)
        offset += dt.itemsize * el["count"]
        out[el["name"]] = arr

    vtx = out["vertex"]
    vertices = np.stack([vtx["x"], vtx["y"], vtx["z"]], axis=1).astype(np.float64)
    face = out["face"]
    if not np.all(face["vertex_indices_n"] == 3):
        raise ValueError(f"{path}: le maillage doit être triangulaire")
    faces = face["vertex_indices"].astype(np.int64)
    labels = face["label"].astype(np.int64) if "label" in face.dtype.names else None
    return vertices, faces, labels


# ---------------------------------------------------------------------------
# Échantillonnage pondéré par l'aire
# ---------------------------------------------------------------------------
def triangle_areas_and_normals(vertices, faces):
    a, b, c = (vertices[faces[:, i]] for i in range(3))
    cross = np.cross(b - a, c - a)                 # norme = 2 * aire
    norm = np.linalg.norm(cross, axis=1)
    areas = 0.5 * norm
    normals = cross / np.maximum(norm, 1e-12)[:, None]   # normale unitaire sortante
    return areas, normals


def sample_surface(vertices, faces, n_points, rng, face_labels=None):
    """Area-weighted surface sampling.

    1. probabilité de chaque triangle = aire / aire totale
    2. tirage de n_points indices de triangles selon ces probabilités
    3. tirage uniforme d'un point dans chaque triangle (barycentrique)
    """
    areas, face_normals = triangle_areas_and_normals(vertices, faces)
    probs = areas / areas.sum()
    face_idx = rng.choice(len(faces), size=n_points, p=probs)

    # Coordonnées barycentriques uniformes : l'astuce sqrt(r1) évite
    # de concentrer les points près d'un sommet.
    r1, r2 = rng.random(n_points), rng.random(n_points)
    s = np.sqrt(r1)
    u, v, w = 1.0 - s, s * (1.0 - r2), s * r2

    a, b, c = (vertices[faces[face_idx, i]] for i in range(3))
    points = u[:, None] * a + v[:, None] * b + w[:, None] * c

    normals = face_normals[face_idx]
    labels = face_labels[face_idx] if face_labels is not None else None
    return points.astype(np.float32), normals.astype(np.float32), labels, face_idx


# ---------------------------------------------------------------------------
# Export d'un nuage de points coloré (pour vérifier visuellement)
# ---------------------------------------------------------------------------
def write_point_ply(path, points, normals=None, labels=None):
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(points)}",
              "property float x", "property float y", "property float z"]
    if normals is not None:
        fields += [("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4")]
        header += ["property float nx", "property float ny", "property float nz"]
    if labels is not None:
        fields += [("red", "u1"), ("green", "u1"), ("blue", "u1"), ("label", "u1")]
        header += ["property uchar red", "property uchar green",
                   "property uchar blue", "property uchar label"]
    header.append("end_header")
    rec = np.empty(len(points), dtype=np.dtype(fields))
    rec["x"], rec["y"], rec["z"] = points.T
    if normals is not None:
        rec["nx"], rec["ny"], rec["nz"] = normals.T
    if labels is not None:
        rgb = CLASS_COLORS[labels]
        rec["red"], rec["green"], rec["blue"] = rgb.T
        rec["label"] = labels
    with open(path, "wb") as fh:
        fh.write(("\n".join(header) + "\n").encode("ascii"))
        fh.write(rec.tobytes())


# ---------------------------------------------------------------------------
def distribution(values, weights=None):
    counts = np.bincount(values, weights=weights, minlength=len(CLASS_NAMES))
    return 100.0 * counts / counts.sum()


def main():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Area-weighted surface sampling des .ply")
    p.add_argument("--input", type=Path,
                   default=here.parent / "training-data" / "labelled_data")
    p.add_argument("--output", type=Path, default=here / "sampled_data")
    p.add_argument("-n", "--n-points", type=int, default=2048)
    p.add_argument("--normals", action=argparse.BooleanOptionalAction, default=True,
                   help="ajoute les normales (nx, ny, nz) aux features")
    p.add_argument("--export-ply", action="store_true",
                   help="écrit aussi un .ply de points colorés pour visualiser")
    p.add_argument("--features", default="",
                   help=f"features locales en plus, séparées par des virgules : {','.join(FEATURES)}")
    p.add_argument("--k", type=int, default=16, help="voisins pour normal_var")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    features = [f for f in args.features.split(",") if f]

    files = sorted(args.input.glob("*.ply"))
    if not files:
        raise SystemExit(f"Aucun .ply trouvé dans {args.input}")
    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    face_stats, point_stats, area_stats = [], [], []
    for path in files:
        vertices, faces, face_labels = read_ply(path)
        pts, nrm, lbl, _ = sample_surface(vertices, faces, args.n_points, rng, face_labels)

        arrays = {"points": pts}
        if args.normals:
            arrays["normals"] = nrm
        if features:                              # calculées sur le nuage seul (pas les labels)
            arrays.update(compute_features(pts, nrm, features, args.k))
        if lbl is not None:
            arrays["labels"] = lbl
            face_stats.append(face_labels)
            point_stats.append(lbl)
            areas, _ = triangle_areas_and_normals(vertices, faces)
            area_stats.append((face_labels, areas))
        np.savez_compressed(args.output / f"{path.stem}.npz", **arrays)

        if args.export_ply:
            write_point_ply(args.output / f"{path.stem}_points.ply",
                            pts, nrm if args.normals else None, lbl)
        print(f"{path.name}: {len(faces)} triangles -> {args.n_points} points")

    # Démonstration : déséquilibre par triangles vs par points
    if point_stats:
        f = distribution(np.concatenate(face_stats))
        a = distribution(np.concatenate([l for l, _ in area_stats]),
                         np.concatenate([w for _, w in area_stats]))
        pt = distribution(np.concatenate(point_stats))
        print("\nRépartition des classes (%)")
        print(f"{'classe':<10}{'triangles':>11}{'surface':>10}{'points':>9}")
        for i, name in enumerate(CLASS_NAMES):
            print(f"{name:<10}{f[i]:>11.1f}{a[i]:>10.1f}{pt[i]:>9.1f}")
        print("-> les points suivent la surface, plus le nombre de triangles.")

    print(f"\n{len(files)} nuages de points écrits dans {args.output}")


if __name__ == "__main__":
    main()
