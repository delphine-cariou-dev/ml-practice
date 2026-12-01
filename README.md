# ml-practice

Exercices de machine learning : **reconnaître des formes** (pavé, cylindre, sphère,
cube, pyramide) sur des objets 3D synthétiques, de deux façons :

1. **en 3D**, sur des nuages de points, avec **PointNet** (segmentation sémantique par point) ;
2. **sur images**, en vue de dessus, avec un **U-Net** (segmentation par pixel),
   puis avec du bruit de capteur et un **débruiteur**.

Tout est en Python / PyTorch. Les données sont générées par le projet lui-même.

## Classes

| Label | Forme | Couleur |
| --- | --- | --- |
| 0 | pavé (box) | vert |
| 1 | cylindre | jaune |
| 2 | sphère | rose |
| 3 | cube | orange |
| 4 | pyramide | cyan |

En 2D, le fond prend le label 0 et les formes sont décalées de +1.

## Structure

```
training-data/
    generate_data.py      génère les objets (.ply labellisés + .json)
    labelled_data/        3000 objets d'entraînement  (seed 0)
    validation-set/        500 objets de validation    (seed 1)
    test-set/              500 objets de test          (seed 2)
sampling/
    sample_points.py      maillage -> nuage de points (échantillonnage pondéré par l'aire)
    point_features.py     features géométriques : hauteur au-dessus du pavé, variation des normales
    split_utils.py        découpage train / val / test commun au projet
preprocessing/
    transforms.py         normalisation et augmentation des nuages de points
training/                 partie 3D (PointNet)
    dataset.py  model.py  train.py  evaluate.py  visualize.py
vision2d/                 partie images (U-Net)
    render_views.py       rendu des vues (gris + carte de hauteur + masque)
    dataset2d.py  unet.py  train_unet.py  visualize_unet.py
    noise_model.py        bruit de capteur simulé
    add_noise.py          copie bruitée des rendus
    train_denoiser.py     débruiteur (U-Net résiduel)
    eval_pipeline.py      segmentation sur images propres / bruitées / débruitées
```

Les données générées, les rendus et les checkpoints (`*.ply`, `*.npz`, `*.png`, `*.pth`)
ne sont pas versionnés (voir `.gitignore`) : on les régénère avec les commandes ci-dessous.

## Installation

```bash
conda create -n ml-practice python=3.11 -y
conda activate ml-practice
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install numpy trimesh manifold3d matplotlib pillow
```

`manifold3d` sert à l'union booléenne des formes. Vérifier le GPU :
`python -c "import torch; print(torch.cuda.is_available())"`.

## Partie 1 — 3D avec PointNet

Les objets portent leurs formes sur le dessus et les côtés, jamais dessous.
Trois ensembles sont générés séparément, avec des graines différentes.

Dans `training-data/` :

```bash
python generate_data.py test-set/ -n 500 --seed 2
python generate_data.py validation-set/ -n 500 --seed 1
python generate_data.py labelled_data/ -n 3000 --seed 0
```

Options : `--sphere-subdiv 3 --cyl-segments 32` pour des formes plus fines,
`--allow-bottom` pour autoriser des objets dessous, `--no-label` pour des maillages sans labels.

Dans `sampling/` (4 096 points par objet, avec les features géométriques) :

```bash
python sample_points.py --input ../training-data/labelled_data --output sampled_4096_feat/train -n 4096 --features height,normal_var
python sample_points.py --input ../training-data/validation-set --output sampled_4096_feat/val -n 4096 --features height,normal_var
python sample_points.py --input ../training-data/test-set --output sampled_4096_feat/test -n 4096 --features height,normal_var
```

Dans `training/` :

```bash
python dataset.py sampled_4096_feat --features height,normal_var     # vérifie les batchs
python model.py                                                     # vérifie le modèle
python train.py sampled_4096_feat --features height,normal_var      # -> checkpoints_sampled_4096_feat/
python evaluate.py --ckpt checkpoints_sampled_4096_feat/best.pth    # test
python visualize.py --ckpt checkpoints_sampled_4096_feat/best.pth   # pires objets, sur le maillage
```

Le dossier de données peut être un nom de `sampling/` (`sampled_4096_feat`) ou un chemin.
Le checkpoint enregistre le dossier de données et les features : `evaluate.py` et
`visualize.py` les relisent. Sans `--features`, l'entrée est xyz + normales (6 canaux).

## Partie 2 — images avec U-Net

Dans `vision2d/` :

```bash
python render_views.py --train ../training-data/labelled_data --val ../training-data/validation-set --test ../training-data/test-set --out renders_top
python dataset2d.py --renders renders_top
python train_unet.py --renders renders_top --out checkpoints_top --num-workers 4
python visualize_unet.py --ckpt checkpoints_top/best_unet.pth
```

Une vue de dessus par objet : image grise ombrée + carte de hauteur (2 canaux en entrée).
`render_views.py --view oblique --views 4` reproduit les vues de biais de la première version.

### Bruit et débruitage

```bash
python add_noise.py renders_top renders_top_noisy                  # --level 2 pour plus de bruit
python train_denoiser.py renders_top_noisy --num-workers 4         # -> checkpoints_denoise_renders_top_noisy/
python eval_pipeline.py renders_top_noisy --seg checkpoints_top/best_unet.pth --denoiser checkpoints_denoise_renders_top_noisy/best_denoiser.pth
```

## Résultats (jeu de test)

**3D, PointNet** — mIoU sur les 5 formes

| Version | mIoU | IoU cube |
| --- | --- | --- |
| v1 : 2 048 points, objets sur les 6 faces | 0,981 | 0,952 |
| v2 : 4 096 points, objets dessus et côtés | 0,988 | 0,970 |
| v3 : v2 + hauteur + variation des normales | 0,9965 | 0,9953 |

**Images, U-Net** — mIoU sur les 5 formes (fond exclu)

| Version | mIoU | IoU cube |
| --- | --- | --- |
| v1 : 4 vues de biais, gris | 0,972 | 0,934 |
| v2 : vue de dessus, gris + hauteur | 0,9998 | 0,9999 |
| v3 : segmenteur v2 sur images bruitées | 0,307 | 0,119 |
| v3 : segmenteur v2 sur images débruitées | 0,920 | 0,777 |

Débruiteur : PSNR 27,9 → 37,4 dB (gris), 23,7 → 43,6 dB (hauteur).

## Points d'attention

- **Split** : trois ensembles générés séparément ; les rendus 2D reprennent les mêmes dossiers.
  Un objet du test 3D est aussi dans le test images.
- **Pas de fuite de données** : les features géométriques et la détection du pavé sont
  calculées à partir du nuage seul, jamais à partir des `.json`.
- **Déséquilibre** : le pavé fait ~80 % des points (3D) et le fond ~80 % des pixels (2D) ;
  poids de classes dans la loss et suivi du mIoU plutôt que de l'accuracy.
- **Données synthétiques** : les scores très élevés ne garantissent rien sur de vrais capteurs.
