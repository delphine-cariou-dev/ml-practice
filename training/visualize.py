"""
Visualisation des résultats sur le TEST set, SUR LE MAILLAGE.

Pipeline (le même que celui du futur programme de détection) :
  1. le modèle prédit une classe pour chacun des N points échantillonnés
  2. report sur le maillage : chaque triangle prend la classe majoritaire
     de ses k points les plus proches (vote kNN, k=5)
  3. comparaison avec la vérité terrain du .ply labellisé

Pour chaque échantillon choisi, écrit dans checkpoints/visu/ :
    <nom>_1_verite.ply      maillage coloré selon la vérité terrain (ground truth)
    <nom>_2_prediction.ply  maillage coloré selon la prédiction
    <nom>_3_erreurs.ply     gris = correct, ROUGE = triangle mal classé
    <nom>.png               vérité | prédiction | erreurs côte à côte (si matplotlib)
    courbes.png             courbes d'apprentissage

    python visualize.py                 # 5 pires échantillons du test, sur le maillage
    python visualize.py -n 10 --random  # 10 échantillons au hasard
    python visualize.py --mode cloud    # ancienne vue en nuage de points
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

from dataset import CLASS_NAMES, make_split, resolve_data_dir
from model import PointNetSeg

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "preprocessing"))
sys.path.insert(0, str(ROOT / "sampling"))
from transforms import get_transforms  # noqa: E402
from sample_points import read_ply  # noqa: E402

MESH_DIR = ROOT / "training-data" / "labelled_data"
COLORS = np.array([(0, 200, 0), (255, 220, 0), (255, 105, 180),
                   (255, 60, 0), (0, 220, 220)], dtype=np.uint8)
GREY, RED = np.array([190, 190, 190], np.uint8), np.array([230, 0, 0], np.uint8)


# ---------------------------------------------------------------------------
# Prédiction
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict_points(model, sample, use_normals, device, features=()):
    s = get_transforms(train=False)(dict(sample))            # même prétraitement qu'en val
    feats = [s["points"]] + ([s["normals"]] if use_normals else [])
    feats += [s[name][:, None] for name in features]         # mêmes canaux qu'à l'entraînement
    x = torch.from_numpy(np.concatenate(feats, 1).astype(np.float32)).T[None].to(device)
    return model(x).argmax(dim=1)[0].cpu().numpy()          # [N]


def assign_points_to_faces(vertices, faces, points, tol=1e-3, chunk=256):
    """Pour chaque point, retrouve le triangle sur lequel il se trouve
    (distance au plan ~ 0 ET coordonnées barycentriques dans [0, 1]).
    Renvoie un indice de triangle par point (-1 si aucun)."""
    scale = np.abs(vertices).max()
    owner = np.full(len(points), -1)
    for s in range(0, len(faces), chunk):
        tri = vertices[faces[s:s + chunk]]                     # [F, 3, 3]
        a, e1, e2 = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        n = np.cross(e1, e2)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        rel = points[None, :, :] - a[:, None, :]               # [F, N, 3]
        on_plane = np.abs(np.einsum("fnc,fc->fn", rel, n)) < tol * scale
        # barycentriques (u, v) de la projection du point
        d00, d01, d11 = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1)
        d20, d21 = np.einsum("fnc,fc->fn", rel, e1), np.einsum("fnc,fc->fn", rel, e2)
        den = np.maximum(d00 * d11 - d01 ** 2, 1e-12)[:, None]
        v = (d11[:, None] * d20 - d01[:, None] * d21) / den
        w = (d00[:, None] * d21 - d01[:, None] * d20) / den
        inside = on_plane & (v >= -1e-4) & (w >= -1e-4) & (v + w <= 1 + 1e-4)
        hit = inside.any(axis=0) & (owner < 0)
        owner[hit] = s + inside[:, hit].argmax(axis=0)
    return owner


def points_to_faces(vertices, faces, points, point_pred, k=5, n_classes=5,
                    point_normals=None):
    """Report des prédictions des points sur les triangles :
      1. chaque triangle vote avec les points tirés SUR lui (classe majoritaire)
      2. les triangles sans point (trop petits) : vote des k points les plus
         proches de leur barycentre (vote kNN), en privilégiant les points
         dont la normale est orientée comme celle du triangle."""
    owner = assign_points_to_faces(vertices, faces, points)
    votes = np.zeros((len(faces), n_classes), dtype=np.int64)
    ok = owner >= 0
    np.add.at(votes, (owner[ok], point_pred[ok]), 1)

    empty = votes.sum(axis=1) == 0
    if empty.any():
        centroids = vertices[faces[empty]].mean(axis=1)                  # [E, 3]
        d = ((centroids[:, None, :] - points[None, :, :]) ** 2).sum(-1)  # [E, N]
        if point_normals is not None:
            tri = vertices[faces[empty]]
            fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
            d = d + 1e6 * ((fn @ point_normals.T) < 0.5)   # pénalise les normales opposées
        knn = np.argsort(d, axis=1)[:, :k]
        ev = np.zeros((empty.sum(), n_classes), dtype=np.int64)
        np.add.at(ev, (np.repeat(np.arange(empty.sum()), k), point_pred[knn].ravel()), 1)
        votes[empty] = ev
    return votes.argmax(axis=1)                                          # [F]


def triangle_areas(vertices, faces):
    a, b, c = (vertices[faces[:, i]] for i in range(3))
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------
def write_mesh_ply(path, vertices, faces, face_rgb):
    with open(path, "wb") as fh:
        header = ("ply\nformat binary_little_endian 1.0\n"
                  f"element vertex {len(vertices)}\n"
                  "property float x\nproperty float y\nproperty float z\n"
                  f"element face {len(faces)}\n"
                  "property list uchar int vertex_indices\n"
                  "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                  "end_header\n")
        fh.write(header.encode("ascii"))
        fh.write(np.asarray(vertices, "<f4").tobytes())
        rec = np.empty(len(faces), dtype=np.dtype([("n", "u1"), ("idx", "<i4", 3),
                                                   ("rgb", "u1", 3)]))
        rec["n"], rec["idx"], rec["rgb"] = 3, faces, face_rgb
        fh.write(rec.tobytes())


def write_point_ply(path, points, rgb):
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                   ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    rec = np.empty(len(points), dtype=dt)
    rec["x"], rec["y"], rec["z"] = points.T
    rec["red"], rec["green"], rec["blue"] = rgb.T
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(points)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\n"
              "end_header\n")
    with open(path, "wb") as fh:
        fh.write(header.encode("ascii"))
        fh.write(rec.tobytes())


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------
def shade(vertices, faces, rgb):
    """Ombrage simple (lumière directionnelle) pour un rendu plus lisible."""
    a, b, c = (vertices[faces[:, i]] for i in range(3))
    n = np.cross(b - a, c - a)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    light = np.array([0.4, -0.5, 0.75]) / np.linalg.norm([0.4, -0.5, 0.75])
    k = 0.45 + 0.55 * np.clip(n @ light, 0, 1)
    return np.clip(rgb / 255 * k[:, None], 0, 1)


def plot_mesh_triptych(path, vertices, faces, panels, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    fig = plt.figure(figsize=(15, 5))
    c = vertices.mean(0)
    m = np.abs(vertices - c).max()
    for i, (name, rgb) in enumerate(panels, 1):
        ax = fig.add_subplot(1, 3, i, projection="3d")
        coll = Poly3DCollection(vertices[faces], facecolors=shade(vertices, faces, rgb),
                                edgecolors=(0, 0, 0, 0.15), linewidths=0.2)
        ax.add_collection3d(coll)
        ax.set_xlim(c[0] - m, c[0] + m), ax.set_ylim(c[1] - m, c[1] + m)
        ax.set_zlim(c[2] - m, c[2] + m)
        ax.view_init(elev=25, azim=-60)
        ax.set_title(name), ax.set_axis_off()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def plot_cloud_triptych(path, pts, panels, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(15, 5))
    m = np.abs(pts).max()
    for i, (name, rgb) in enumerate(panels, 1):
        ax = fig.add_subplot(1, 3, i, projection="3d")
        ax.scatter(*pts.T, c=rgb / 255, s=2)
        ax.set_xlim(-m, m), ax.set_ylim(-m, m), ax.set_zlim(-m, m)
        ax.set_title(name), ax.set_axis_off()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def plot_curves(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(history)))
    ep = [int(r["epoch"]) for r in rows]
    col = lambda k: [float(r[k]) for r in rows]  # noqa: E731
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.5))
    a1.plot(ep, col("train_loss"), label="train"), a1.plot(ep, col("val_loss"), label="val")
    a1.set_title("Loss"), a1.set_xlabel("époque"), a1.legend()
    a2.plot(ep, col("train_miou"), label="train mIoU"), a2.plot(ep, col("val_miou"), label="val mIoU")
    for c in CLASS_NAMES:
        a2.plot(ep, col(f"iou_{c}"), lw=0.8, alpha=0.6, label=f"val IoU {c}")
    a2.set_title("mIoU / IoU par classe"), a2.set_xlabel("époque"), a2.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=HERE / "checkpoints" / "best.pth")
    ap.add_argument("data", nargs="?", type=Path, default=None,
                    help="dossier des nuages de points (défaut : celui du checkpoint)")
    ap.add_argument("--data", dest="data_opt", type=Path, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--meshes", type=Path, default=None,
                    help="maillages du TEST (défaut : training-data/test-set si les données sont "
                         "en 3 ensembles séparés, sinon training-data/labelled_data)")
    ap.add_argument("--mode", choices=["mesh", "cloud"], default="mesh")
    ap.add_argument("-k", type=int, default=5, help="voisins pour le vote kNN")
    ap.add_argument("-n", type=int, default=5)
    ap.add_argument("--random", action="store_true", help="échantillons au hasard")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device)
    cfg = ckpt["config"]
    model = PointNetSeg(cfg["num_classes"], cfg["in_channels"], use_tnet=cfg["use_tnet"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    data_dir = resolve_data_dir(args.data or args.data_opt or cfg.get("data"))
    separate = all((data_dir / s).is_dir() for s in ("train", "val", "test"))
    meshes = args.meshes or (ROOT / "training-data" / ("test-set" if separate else "labelled_data"))
    print(f"Données : {data_dir.resolve()}\nMaillages : {Path(meshes).resolve()}")

    out = args.ckpt.parent / "visu"
    out.mkdir(exist_ok=True)
    try:
        import matplotlib  # noqa: F401
        has_mpl = True
    except ImportError:
        has_mpl = False
        print("(matplotlib absent : pas de .png — `pip install matplotlib` pour les avoir)")

    # Prédiction sur tout le test
    files = make_split(data_dir)["test"]
    results = []
    for i, f in enumerate(files):
        sample = dict(np.load(data_dir / f))
        pred_pts = predict_points(model, sample, cfg["use_normals"], device, cfg.get("features", []))
        r = {"name": Path(f).stem, "sample": sample, "pred_pts": pred_pts}
        if args.mode == "mesh":
            v, fc, truth = read_ply(Path(meshes) / f"{r['name']}.ply")
            if i == 0:
                # Garde-fou : les points doivent être SUR ce maillage. Sinon on compare
                # un nuage à un autre objet portant le même nom (ex. sample_0000 du train).
                on_mesh = (assign_points_to_faces(v, fc, sample["points"]) >= 0).mean()
                if on_mesh < 0.9:
                    raise SystemExit(f"Les maillages de {meshes} ne correspondent pas aux nuages de "
                                     f"{data_dir} ({100 * on_mesh:.0f} % des points sur le maillage). "
                                     "Vérifier --meshes.")
            pred = points_to_faces(v, fc, sample["points"], pred_pts, args.k,
                                       point_normals=sample.get("normals"))
            area = triangle_areas(v, fc)
            # accuracy pondérée par l'aire : un grand triangle compte plus qu'un petit
            r.update(v=v, f=fc, truth=truth, pred=pred,
                     acc=float(area[pred == truth].sum() / area.sum()))
        else:
            r.update(truth=sample["labels"], pred=pred_pts,
                     acc=float((pred_pts == sample["labels"]).mean()))
        results.append(r)

    accs = np.array([r["acc"] for r in results])
    unit = "surface bien classée" if args.mode == "mesh" else "points bien classés"
    print(f"Test ({args.mode}) : {len(results)} échantillons | {unit} : moyenne "
          f"{accs.mean():.4f} | pire {accs.min():.4f} | {np.sum(accs < 0.99)} sous 99 %")

    if args.random:
        idx = np.random.default_rng(0).choice(len(results), min(args.n, len(results)), replace=False)
        chosen = [results[i] for i in idx]
    else:
        chosen = sorted(results, key=lambda r: r["acc"])[:args.n]   # les pires d'abord

    for r in chosen:
        name, truth, pred = r["name"], r["truth"], r["pred"]
        err = pred != truth
        panels = [("Vérité", COLORS[truth]), ("Prédiction", COLORS[pred]),
                  (f"Erreurs ({100 * (1 - r['acc']):.1f} % de la surface)"
                   if args.mode == "mesh" else f"Erreurs ({100 * err.mean():.1f} %)",
                   np.where(err[:, None], RED, GREY))]
        if args.mode == "mesh":
            for j, (suffix, (_, rgb)) in enumerate(zip(["verite", "prediction", "erreurs"], panels), 1):
                write_mesh_ply(out / f"{name}_{j}_{suffix}.ply", r["v"], r["f"], rgb)
        else:
            for j, (suffix, (_, rgb)) in enumerate(zip(["verite", "prediction", "erreurs"], panels), 1):
                write_point_ply(out / f"{name}_{j}_{suffix}_points.ply", r["sample"]["points"], rgb)

        pairs = {}
        for t, p in zip(truth[err], pred[err]):
            key = f"{CLASS_NAMES[t]}->{CLASS_NAMES[p]}"
            pairs[key] = pairs.get(key, 0) + 1
        top = ", ".join(f"{k} ({v})" for k, v in sorted(pairs.items(), key=lambda kv: -kv[1])[:3])
        what = "triangles" if args.mode == "mesh" else "points"
        print(f"  {name}: {100 * r['acc']:.2f} % | {what} mal classés : {top or 'aucun'}")

        if has_mpl:
            title = f"{name} — {100 * r['acc']:.2f} % {unit}"
            if args.mode == "mesh":
                plot_mesh_triptych(out / f"{name}.png", r["v"], r["f"], panels, title)
            else:
                plot_cloud_triptych(out / f"{name}_points.png", r["sample"]["points"], panels, title)

    if has_mpl and (args.ckpt.parent / "history.csv").exists():
        plot_curves(args.ckpt.parent / "history.csv", out / "courbes.png")
    print(f"\nFichiers écrits dans {out}")


if __name__ == "__main__":
    main()
