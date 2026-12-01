"""
Générateur de données synthétiques 3D pour l'entraînement ML.

Chaque échantillon :
  - un pavé (box) centré à l'origine, L (OX) > l (OY) > h (OZ), toutes < 50 mm
  - 4 objets accrochés sur des faces différentes du pavé, qui en dépassent :
        cylindre, sphère, cube ("carré"), pyramide
  - le tout fusionné par une union booléenne (trimesh + manifold3d)
  - export .ply (unités : mm)

Si LABEL est vrai :
  - chaque triangle du .ply a une couleur (red, green, blue) et un entier "label"
  - un fichier .json décrit la scène (dimensions, positions, classes, nb de triangles)
  -> écrit dans labelled_data/
Sinon :
  - .ply avec uniquement le maillage (sommets + triangles)
  -> écrit dans no_labelled_data/

Version 2 : par défaut, aucun objet sous le pavé (face -Z) ; finesse du
maillage réglable (--sphere-subdiv, --cyl-segments).

Usage :
    python generate_data.py                 # 10 échantillons labellisés -> labelled_data/
    python generate_data.py v2/labelled_data -n 3000 --seed 0 --sphere-subdiv 3 --cyl-segments 32
    python generate_data.py v2/no_labelled_data --no-label -n 100 --seed 1
    python generate_data.py --no-label      # 10 maillages sans labels
    python generate_data.py -n 100 --seed 42
"""

import argparse
import json
import struct
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Paramètres par défaut
# ---------------------------------------------------------------------------
LABEL = True          # True -> maillage + labels ; False -> maillage seul
N_SAMPLES = 10
MAX_DIM = 50.0        # mm, dimension max du pavé

# Classes : id -> (nom, couleur RGB)
CLASSES = {
    0: ("box",      (0, 200, 0)),      # pavé     -> vert
    1: ("cylinder", (255, 220, 0)),    # cylindre -> jaune
    2: ("sphere",   (255, 105, 180)),  # sphère   -> rose
    3: ("cube",     (255, 60, 0)),     # cube     -> orange/rouge
    4: ("pyramid",  (0, 220, 220)),    # pyramide -> cyan
}
NAME_TO_ID = {name: i for i, (name, _) in CLASSES.items()}

# Faces du pavé : (axe, signe)  axe 0=X, 1=Y, 2=Z
BOX_FACES = [(0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1)]
FACE_NAMES = {(0, 1): "+X", (0, -1): "-X", (1, 1): "+Y",
              (1, -1): "-Y", (2, 1): "+Z", (2, -1): "-Z"}


# ---------------------------------------------------------------------------
# Primitives (triangles orientés vers l'extérieur, peu de triangles)
# ---------------------------------------------------------------------------
def make_box(ex, ey, ez):
    """Pavé centré à l'origine, dimensions ex, ey, ez. 12 triangles."""
    hx, hy, hz = ex / 2, ey / 2, ez / 2
    v = np.array([[-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
                  [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]], float)
    f = np.array([[0, 2, 1], [0, 3, 2],   # -Z
                  [4, 5, 6], [4, 6, 7],   # +Z
                  [0, 1, 5], [0, 5, 4],   # -Y
                  [3, 7, 6], [3, 6, 2],   # +Y
                  [0, 4, 7], [0, 7, 3],   # -X
                  [1, 2, 6], [1, 6, 5]])  # +X
    return v, f


def make_cylinder(radius, height, segments=16):
    """Cylindre d'axe Z, de z=0 à z=height. 4*segments triangles."""
    a = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    ring = np.stack([radius * np.cos(a), radius * np.sin(a)], axis=1)
    bottom = np.c_[ring, np.zeros(segments)]
    top = np.c_[ring, np.full(segments, height)]
    v = np.vstack([bottom, top, [[0, 0, 0]], [[0, 0, height]]])
    cb, ct = 2 * segments, 2 * segments + 1
    f = []
    for i in range(segments):
        j = (i + 1) % segments
        f += [[i, j, segments + j], [i, segments + j, segments + i]]  # côté
        f += [[cb, j, i]]                                             # fond
        f += [[ct, segments + i, segments + j]]                       # dessus
    return v, np.array(f)


def make_pyramid(base, height):
    """Pyramide à base carrée (côté base) en z=0, sommet en z=height. 6 triangles."""
    h = base / 2
    v = np.array([[-h, -h, 0], [h, -h, 0], [h, h, 0], [-h, h, 0], [0, 0, height]], float)
    f = np.array([[0, 2, 1], [0, 3, 2],
                  [0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
    return v, f


def make_icosphere(radius, subdivisions=2):
    """Sphère icosaédrique centrée à l'origine. 20*4^subdivisions triangles."""
    t = (1 + 5 ** 0.5) / 2
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
                  [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                  [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    f = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
         [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
         [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
         [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]]
    v = list(v / np.linalg.norm(v, axis=1, keepdims=True))
    for _ in range(subdivisions):
        cache, new_f = {}, []

        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = (v[a] + v[b]) / 2
                v.append(m / np.linalg.norm(m))
                cache[key] = len(v) - 1
            return cache[key]

        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            new_f += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        f = new_f
    return np.array(v) * radius, np.array(f)


# ---------------------------------------------------------------------------
# Géométrie : placement des objets sur les faces du pavé
# ---------------------------------------------------------------------------
def rot_z(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def face_frame(axis, sign):
    """Repère local de la face : colonnes (t1, t2, n), n = normale sortante."""
    n = np.zeros(3)
    n[axis] = sign
    t1 = np.zeros(3)
    t1[(axis + 1) % 3] = 1.0
    t2 = np.cross(n, t1)
    return np.stack([t1, t2, n], axis=1), (axis + 1) % 3, (axis + 2) % 3


def build_object(kind, rng, half, axis, sign, sphere_subdiv=2, cyl_segments=16):
    """Construit un objet dans le repère local (z = normale), puis le place
    sur la face (axis, sign) du pavé. Renvoie (vertices, faces, infos)."""
    R, a1, a2 = face_frame(axis, sign)
    face_w, face_h = 2 * half[a1], 2 * half[a2]
    thickness = 2 * half[axis]                 # épaisseur du pavé selon la normale
    s = rng.uniform(0.3, 0.6) * min(face_w, face_h)   # taille caractéristique
    s = min(s, 0.9 * thickness)                # évite de traverser le pavé
    theta = rng.uniform(0, 2 * np.pi)          # rotation autour de la normale
    info = {"type": kind, "face": FACE_NAMES[(axis, sign)]}

    if kind == "sphere":
        r = s / 2 * rng.uniform(0.9, 1.4)
        r = min(r, 0.9 * thickness)
        depth = rng.uniform(0.3, 0.8) * r      # partie enfoncée sous la face
        v, f = make_icosphere(r, sphere_subdiv)
        v = v + [0, 0, r - depth]
        foot = r
        info.update(radius=r)
    elif kind == "cylinder":
        r = s / 2
        height = rng.uniform(1.0, 2.5) * s
        depth = min(rng.uniform(0.2, 0.4) * height, 0.8 * thickness)
        v, f = make_cylinder(r, height, cyl_segments)
        v = v - [0, 0, depth]
        foot = r
        info.update(radius=r, height=height)
    elif kind == "cube":
        c = s
        depth = min(rng.uniform(0.2, 0.5) * c, 0.8 * thickness)
        v, f = make_box(c, c, c)
        v = (rot_z(theta) @ v.T).T + [0, 0, c / 2 - depth]
        foot = c * 0.71
        info.update(side=c)
    elif kind == "pyramid":
        b = s
        height = rng.uniform(1.0, 2.0) * b
        depth = min(rng.uniform(0.1, 0.3) * height, 0.8 * thickness)
        v, f = make_pyramid(b, height)
        v = (rot_z(theta) @ v.T).T - [0, 0, depth]
        foot = b * 0.71
        info.update(base=b, height=height)
    else:
        raise ValueError(kind)

    # position aléatoire sur la face (l'objet reste dans la face autant que possible)
    m1 = max(half[a1] - foot, 0.0)
    m2 = max(half[a2] - foot, 0.0)
    u, w = rng.uniform(-m1, m1), rng.uniform(-m2, m2)
    anchor = np.zeros(3)
    anchor[axis] = sign * half[axis]
    anchor[a1], anchor[a2] = u, w

    v_world = (R @ v.T).T + anchor
    info.update(anchor=anchor.round(3).tolist(),
                penetration=float(depth),
                rotation_deg=float(np.degrees(theta)))
    return v_world, f, info


def random_box(rng):
    """L > l > h, toutes < MAX_DIM."""
    L = rng.uniform(20.0, MAX_DIM - 0.5)
    W = rng.uniform(0.45, 0.9) * L
    H = rng.uniform(0.35, 0.9) * W
    H = max(H, 5.0)
    return L, W, H


# ---------------------------------------------------------------------------
# Union booléenne
# ---------------------------------------------------------------------------
def boolean_union(parts):
    """parts : liste de (vertices, faces). Renvoie (vertices, faces, ok)."""
    try:
        import trimesh
        meshes = [trimesh.Trimesh(v, f, process=True) for v, f in parts]
        res = trimesh.boolean.union(meshes, engine="manifold")
        return np.asarray(res.vertices), np.asarray(res.faces), True
    except Exception as e:  # pas de trimesh/manifold3d -> simple concaténation
        print(f"  [!] union booléenne impossible ({e}) -> concaténation des maillages")
        vs, fs, off = [], [], 0
        for v, f in parts:
            vs.append(v)
            fs.append(f + off)
            off += len(v)
        return np.vstack(vs), np.vstack(fs), False


# ---------------------------------------------------------------------------
# Labellisation : chaque triangle du résultat est attribué à la primitive
# dont il est sur la surface (toutes les primitives sont convexes).
# ---------------------------------------------------------------------------
def convex_planes(v, f):
    tri = v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    d = np.einsum("ij,ij->i", n, tri[:, 0])
    return n, d


def label_faces(v, f, parts, part_labels):
    centroids = v[f].mean(axis=1)
    scores = []
    for pv, pf in parts:
        n, d = convex_planes(pv, pf)
        # distance signée au polyèdre convexe ~ max des distances aux plans
        sd = (centroids @ n.T - d).max(axis=1)
        scores.append(np.abs(sd))
    best = np.argmin(np.stack(scores, axis=1), axis=1)
    return np.asarray(part_labels)[best]


# ---------------------------------------------------------------------------
# Export PLY (binaire little-endian)
# ---------------------------------------------------------------------------
def write_ply(path, v, f, labels=None):
    with open(path, "wb") as fh:
        header = ["ply", "format binary_little_endian 1.0",
                  f"element vertex {len(v)}",
                  "property float x", "property float y", "property float z",
                  f"element face {len(f)}",
                  "property list uchar int vertex_indices"]
        if labels is not None:
            header += ["property uchar red", "property uchar green",
                       "property uchar blue", "property uchar label"]
        header.append("end_header")
        fh.write(("\n".join(header) + "\n").encode("ascii"))
        fh.write(np.asarray(v, dtype="<f4").tobytes())
        if labels is None:
            dt = np.dtype([("n", "u1"), ("idx", "<i4", 3)])
            rec = np.empty(len(f), dtype=dt)
        else:
            dt = np.dtype([("n", "u1"), ("idx", "<i4", 3),
                           ("rgb", "u1", 3), ("label", "u1")])
            rec = np.empty(len(f), dtype=dt)
            colors = np.array([CLASSES[i][1] for i in range(len(CLASSES))], "u1")
            rec["rgb"] = colors[labels]
            rec["label"] = labels
        rec["n"] = 3
        rec["idx"] = f
        fh.write(rec.tobytes())


# ---------------------------------------------------------------------------
# Génération d'un échantillon
# ---------------------------------------------------------------------------
def generate_sample(rng, allow_bottom=False, sphere_subdiv=2, cyl_segments=16):
    """allow_bottom=False : les objets ne vont que sur le dessus (+Z) et les
    4 côtés, jamais dessous (-Z), comme une pièce posée sur une table."""
    L, W, H = random_box(rng)
    half = np.array([L, W, H]) / 2
    parts, labels, objects = [make_box(L, W, H)], [NAME_TO_ID["box"]], []

    kinds = ["cylinder", "sphere", "cube", "pyramid"]
    rng.shuffle(kinds)
    allowed = BOX_FACES if allow_bottom else [fc for fc in BOX_FACES if fc != (2, -1)]
    faces = rng.choice(len(allowed), size=4, replace=False)  # 4 faces distinctes
    for kind, fi in zip(kinds, faces):
        axis, sign = allowed[fi]
        v, f, info = build_object(kind, rng, half, axis, sign, sphere_subdiv, cyl_segments)
        parts.append((v, f))
        labels.append(NAME_TO_ID[kind])
        info["label"] = NAME_TO_ID[kind]
        objects.append(info)

    v, f, union_ok = boolean_union(parts)
    meta = {"box": {"label": 0, "length_x": L, "width_y": W, "height_z": H},
            "objects": objects, "union": union_ok, "units": "mm",
            "params": {"allow_bottom": allow_bottom, "sphere_subdiv": sphere_subdiv,
                       "cyl_segments": cyl_segments}}
    return v, f, parts, labels, meta


def main():
    p = argparse.ArgumentParser(description="Génère des pavés + primitives en .ply")
    p.add_argument("output_dir", nargs="?", type=Path, default=None,
                   help="répertoire de sortie (créé s'il n'existe pas). Défaut : "
                        "labelled_data/ ou no_labelled_data/ à côté de ce script")
    p.add_argument("-n", "--n-samples", type=int, default=N_SAMPLES)
    p.add_argument("--label", action=argparse.BooleanOptionalAction, default=LABEL,
                   help="--label (défaut) : maillage + labels ; --no-label : maillage seul")
    p.add_argument("--seed", type=int, default=None, help="graine aléatoire (reproductible)")
    p.add_argument("--allow-bottom", action="store_true",
                   help="autorise les objets sous le pavé (comportement de la version 1)")
    p.add_argument("--sphere-subdiv", type=int, default=2,
                   help="finesse de la sphère : 2 = 320 triangles, 3 = 1280, 4 = 5120")
    p.add_argument("--cyl-segments", type=int, default=16,
                   help="nombre de côtés du cylindre (16 = v1, 32 = plus rond)")
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    out_dir = args.output_dir or (Path(__file__).resolve().parent
                                  / ("labelled_data" if args.label else "no_labelled_data"))
    out_dir.mkdir(parents=True, exist_ok=True)

    for i in range(args.n_samples):
        v, f, parts, part_labels, meta = generate_sample(rng, args.allow_bottom,
                                                         args.sphere_subdiv, args.cyl_segments)
        name = f"sample_{i:04d}"
        if args.label:
            face_labels = label_faces(v, f, parts, part_labels)
            write_ply(out_dir / f"{name}.ply", v, f, face_labels)
            meta["sample"] = name
            meta["classes"] = {i: {"name": n, "rgb": c} for i, (n, c) in CLASSES.items()}
            meta["n_vertices"], meta["n_faces"] = int(len(v)), int(len(f))
            meta["faces_per_class"] = {CLASSES[k][0]: int((face_labels == k).sum())
                                       for k in CLASSES}
            with open(out_dir / f"{name}.json", "w", encoding="utf-8") as fh:
                json.dump(meta, fh, indent=2)
        else:
            write_ply(out_dir / f"{name}.ply", v, f)
        print(f"{name}: {len(f)} triangles, pavé {meta['box']['length_x']:.1f} x "
              f"{meta['box']['width_y']:.1f} x {meta['box']['height_z']:.1f} mm")

    print(f"\n{args.n_samples} fichiers écrits dans {out_dir}")


if __name__ == "__main__":
    main()
