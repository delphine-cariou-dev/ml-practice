"""
Évaluation d'un checkpoint sur le TEST set (ou val), sans réentraîner.

    python evaluate.py --ckpt checkpoints_sampled_4096/best.pth            # test
    python evaluate.py --ckpt checkpoints_sampled_4096/best.pth --split val
    python evaluate.py sampled_4096 --ckpt ...    # forcer un autre dossier de données

Par défaut, les données sont celles enregistrées dans le checkpoint à l'entraînement.

Rappel : le test set ne sert qu'à mesurer la performance FINALE.
On ne s'en sert jamais pour choisir des hyperparamètres.
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn

from dataset import CLASS_NAMES, make_dataloaders, resolve_data_dir
from model import PointNetSeg
from train import run_epoch

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=HERE / "checkpoints" / "best.pth")
    ap.add_argument("--split", choices=["train", "val", "test"], default="test")
    ap.add_argument("data", nargs="?", type=Path, default=None,
                    help="dossier des nuages de points (défaut : celui du checkpoint)")
    ap.add_argument("--data", dest="data_opt", type=Path, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1) Recharger le modèle à partir du checkpoint (.pth)
    ckpt = torch.load(args.ckpt, map_location=device)
    cfg = ckpt["config"]
    model = PointNetSeg(cfg["num_classes"], cfg["in_channels"], use_tnet=cfg["use_tnet"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    data_dir = resolve_data_dir(args.data or args.data_opt or cfg.get("data"))
    print(f"Données : {data_dir.resolve()}")
    print(f"Checkpoint : {args.ckpt} (époque {ckpt['epoch']}, "
          f"mIoU val {ckpt['best_miou']:.3f}) | device : {device}")

    # 2) Données (même split, même prétraitement, SANS augmentation)
    features = cfg.get("features", [])
    loaders, _, _ = make_dataloaders(data_dir, args.batch_size, cfg["use_normals"], features=features)
    loader = loaders[args.split]
    if args.split == "train":                       # pas d'augmentation pour évaluer
        loader = torch.utils.data.DataLoader(
            type(loaders["val"].dataset)(data_dir,
                                         [str(p.relative_to(data_dir)) for p in loader.dataset.paths],
                                         train=False, use_normals=cfg["use_normals"],
                                         features=features),
            batch_size=args.batch_size)

    # 3) Évaluation (run_epoch sans optimizer = mode éval + no_grad)
    loss, oa, iou, miou, conf = run_epoch(model, loader, nn.CrossEntropyLoss(), device)

    print(f"\n=== {args.split.upper()} : {len(loader.dataset)} échantillons ===")
    print(f"Overall Accuracy : {oa:.4f}")
    print(f"mIoU             : {miou:.4f}")
    for c, v in zip(CLASS_NAMES, iou):
        print(f"  IoU {c:<9}: {v:.4f}")

    pct = 100 * conf.double() / conf.sum(1, keepdim=True).clamp(min=1)
    print("\nMatrice de confusion (lignes = vérité, colonnes = prédiction), % par ligne :")
    print(" " * 10 + "".join(f"{c[:8]:>9}" for c in CLASS_NAMES))
    for i, c in enumerate(CLASS_NAMES):
        print(f"{c:<10}" + "".join(f"{v:9.2f}" for v in pct[i].tolist()))

    out = args.ckpt.parent / f"eval_{args.split}.json"
    out.write_text(json.dumps({
        "checkpoint": str(args.ckpt), "split": args.split, "overall_accuracy": oa,
        "miou": miou, "iou": dict(zip(CLASS_NAMES, map(float, iou))),
        "confusion_matrix_points": conf.tolist(), "class_names": CLASS_NAMES,
    }, indent=1))
    print(f"\nRésultats sauvegardés dans {out}")


if __name__ == "__main__":
    main()
