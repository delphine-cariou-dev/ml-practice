"""
Features géométriques supplémentaires par point (feature engineering).

PointNet traite chaque point SEUL avant le max pooling : il ne voit pas ses
voisins. On lui donne donc des informations LOCALES calculées à l'avance.

    normal_var : variation des normales autour du point (k plus proches voisins)
                 0 sur une face plate, élevée sur une arête ou une jonction
    height     : de combien le point DÉPASSE du pavé (en mm)
                 0 sur les faces du pavé, > 0 sur ce qui en dépasse

Tout est calculé à partir du NUAGE seul (points + normales), sans les labels
ni les dimensions du pavé : on peut donc le refaire à l'inférence, sur une
pièce inconnue. Utiliser les dimensions du .json serait une fuite de données.
"""

import numpy as np

FEATURES = ("height", "normal_var")


def knn_indices(points, k=16, chunk=512):
    """Indices des k plus proches voisins de chaque point (lui-même exclu).
    Calcul exact par blocs (pas besoin de scipy)."""
    pts = points.astype(np.float32)
    sq = (pts ** 2).sum(axis=1)
    out = np.empty((len(pts), k), dtype=np.int64)
    for s in range(0, len(pts), chunk):
        block = pts[s:s + chunk]
        d = sq[s:s + chunk, None] + sq[None, :] - 2.0 * block @ pts.T     # [b, N]
        d[np.arange(len(block)), np.arange(s, s + len(block))] = np.inf   # pas soi-même
        out[s:s + chunk] = np.argpartition(d, k, axis=1)[:, :k]
    return out


def normal_variation(points, normals, k=16, knn=None):
    """Moyenne de (1 - |n_i . n_j|) sur les k voisins : 0 = tout est parallèle."""
    knn = knn_indices(points, k) if knn is None else knn
    dots = np.abs(np.einsum("nc,nkc->nk", normals, normals[knn]))
    return (1.0 - dots).mean(axis=1).astype(np.float32)


def box_planes(points, normals, min_frac=0.02, max_planes=6, d_step=0.05):
    """Retrouve les faces du pavé : ce sont les plans qui portent le plus de points.
    Pour chaque direction de normale, on garde le plan (n, d) le plus peuplé,
    s'il porte au moins min_frac des points ; au plus 6 plans (un pavé a 6 faces)."""
    d = np.einsum("nc,nc->n", normals, points)
    keys = np.round(normals, 3)
    d_keys = np.round(d / d_step).astype(np.int64)
    best = {}
    uniq, inverse = np.unique(np.c_[keys, d_keys], axis=0, return_inverse=True)
    counts = np.bincount(inverse.ravel(), minlength=len(uniq))
    for (nx, ny, nz, dk), c in zip(uniq, counts):
        key = (nx, ny, nz)
        if c > best.get(key, (0, None))[0]:
            best[key] = (c, dk)
    planes = sorted(((c, np.array(key), dk * d_step) for key, (c, dk) in best.items()),
                    key=lambda t: -t[0])
    planes = [(n / np.linalg.norm(n), dist) for c, n, dist in planes[:max_planes]
              if c >= min_frac * len(points)]
    return planes


def height_above_box(points, normals, planes=None):
    """Distance dont le point sort du pavé (convexe) : max(0, max_k(n_k . p - d_k))."""
    planes = box_planes(points, normals) if planes is None else planes
    if not planes:
        return np.zeros(len(points), dtype=np.float32)
    n = np.stack([p[0] for p in planes])
    d = np.array([p[1] for p in planes])
    return np.clip((points @ n.T - d).max(axis=1), 0, None).astype(np.float32)


def compute_features(points, normals, names, k=16):
    """-> dict {nom: tableau [N]} pour les features demandées."""
    out = {}
    if "normal_var" in names:
        out["normal_var"] = normal_variation(points, normals, k)
    if "height" in names:
        out["height"] = height_above_box(points, normals)
    unknown = set(names) - set(FEATURES)
    if unknown:
        raise ValueError(f"features inconnues : {sorted(unknown)} (possibles : {FEATURES})")
    return out
