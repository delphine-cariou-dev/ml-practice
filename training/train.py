"""
Étape 6 — Boucle d'entraînement : produit checkpoints/best.pth

Pour chaque époque (epoch) :
  1. TRAIN : model.train(), pour chaque batch :
        zero_grad -> forward -> loss -> backward -> optimizer.step
  2. VALIDATION : model.eval() + torch.no_grad(), matrice de confusion
        -> accuracy globale (OA), IoU par classe, mIoU
  3. si le mIoU de validation s'améliore -> sauvegarde best.pth
  4. scheduler.step() (le learning rate diminue au fil des époques)
  5. early stopping si plus d'amélioration pendant `patience` époques
À la fin : évaluation UNIQUE sur le test set avec best.pth.

Usage (le dossier de données en premier argument, comme dataset.py) :
    python train.py sampled_4096                      # -> checkpoints_sampled_4096/
    python train.py sampled_4096 --epochs 5           # essai rapide
    python train.py sampled_4096 --resume             # reprend depuis last.pth
    python train.py sampled_4096 --no-class-weights --out checkpoints_sans_poids
    python train.py sampled_4096_feat --features height,normal_var
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from dataset import CLASS_NAMES, NUM_CLASSES, describe_layout, make_dataloaders, resolve_data_dir
from model import PointNetSeg, count_parameters

HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Métriques
# ---------------------------------------------------------------------------
def update_confusion(conf, pred, target, k=NUM_CLASSES):
    """conf[i, j] = nb de points de vraie classe i prédits j."""
    idx = target.reshape(-1) * k + pred.reshape(-1)
    conf += torch.bincount(idx, minlength=k * k).reshape(k, k).cpu()
    return conf


def metrics_from_confusion(conf):
    conf = conf.double()
    tp = conf.diag()
    fp = conf.sum(0) - tp            # prédits c mais pas c
    fn = conf.sum(1) - tp            # vraiment c mais ratés
    iou = tp / (tp + fp + fn).clamp(min=1)
    oa = tp.sum() / conf.sum()
    return oa.item(), iou.numpy(), iou.mean().item()


# ---------------------------------------------------------------------------
# Une époque
# ---------------------------------------------------------------------------
def run_epoch(model, loader, criterion, device, optimizer=None):
    train = optimizer is not None
    model.train(train)               # train() ou eval() : change BatchNorm/Dropout
    conf = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long)
    total_loss, n = 0.0, 0

    with torch.set_grad_enabled(train):          # équivaut à no_grad() en éval
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            logits = model(x)                    # forward  [B, K, N]
            loss = criterion(logits, y)

            if train:
                optimizer.zero_grad()            # remet les gradients à 0
                loss.backward()                  # backpropagation
                optimizer.step()                 # mise à jour des poids

            total_loss += loss.item() * x.size(0)
            n += x.size(0)
            conf = update_confusion(conf, logits.argmax(dim=1), y)

    oa, iou, miou = metrics_from_confusion(conf)
    return total_loss / n, oa, iou, miou, conf


# ---------------------------------------------------------------------------
def save_checkpoint(path, model, optimizer, scheduler, epoch, best_miou, config):
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "epoch": epoch,
        "best_miou": best_miou,
        "config": config,            # tout ce qu'il faut pour reconstruire le modèle
    }, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="?", type=Path, default=None,
                    help="dossier des nuages de points : nom dans sampling/ ou chemin complet")
    ap.add_argument("--data", dest="data_opt", type=Path, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=15, help="early stopping")
    ap.add_argument("--normals", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--class-weights", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--tnet", action="store_true")
    ap.add_argument("--features", default="",
                    help="features en plus des xyz/normales, ex. height,normal_var "
                         "(à calculer d'abord avec sample_points.py --features)")
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None,
                    help="dossier des checkpoints (défaut : checkpoints_<nom du dossier de données>)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.data = resolve_data_dir(args.data or args.data_opt)
    args.out = args.out or HERE / f"checkpoints_{args.data.name}"   # ne pas écraser la v1

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)

    # --- Données -----------------------------------------------------------
    features = [f for f in args.features.split(",") if f]
    loaders, freqs, weights = make_dataloaders(args.data, args.batch_size,
                                               args.normals, args.num_workers, args.seed,
                                               features=features)
    in_channels = (6 if args.normals else 3) + len(features)

    # --- Modèle, loss, optimiseur, scheduler -------------------------------
    config = {"num_classes": NUM_CLASSES, "in_channels": in_channels,
              "data": str(args.data.resolve()),       # evaluate/visualize le relisent
              "use_tnet": args.tnet, "class_names": CLASS_NAMES,
              "use_normals": args.normals, "features": features,
              "n_points": int(next(iter(loaders["val"]))[0].shape[2]),
              "normalization": "unit_sphere (centroid + max radius)"}
    model = PointNetSeg(NUM_CLASSES, in_channels, use_tnet=args.tnet).to(device)

    w = torch.tensor(weights, dtype=torch.float32, device=device) if args.class_weights else None
    criterion = nn.CrossEntropyLoss(weight=w)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                 weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    start_epoch, best_miou, bad_epochs = 1, -1.0, 0
    if args.resume and (args.out / "last.pth").exists():
        ckpt = torch.load(args.out / "last.pth", map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch, best_miou = ckpt["epoch"] + 1, ckpt["best_miou"]
        print(f"Reprise à l'époque {start_epoch} (meilleur mIoU {best_miou:.3f})")

    print(f"données : {args.data.resolve()} ({describe_layout(args.data)})")
    print(f"checkpoints : {args.out.resolve()}")
    print(f"entrée : xyz{' + normales' if args.normals else ''}"
          f"{''.join(' + ' + f for f in features)} = {in_channels} canaux")
    print(f"device : {device} | {count_parameters(model):,} paramètres | "
          f"train {len(loaders['train'].dataset)} / val {len(loaders['val'].dataset)}")
    print(f"poids de classes : {np.round(weights, 2) if args.class_weights else 'aucun'}\n")

    # --- Boucle d'entraînement --------------------------------------------
    log_path = args.out / "history.csv"
    new_log = not (args.resume and log_path.exists())
    with open(log_path, "w" if new_log else "a", newline="") as fh:
        log = csv.writer(fh)
        if new_log:
            log.writerow(["epoch", "lr", "train_loss", "train_miou",
                          "val_loss", "val_oa", "val_miou"] + [f"iou_{c}" for c in CLASS_NAMES])

        for epoch in range(start_epoch, args.epochs + 1):
            t0 = time.time()
            lr = optimizer.param_groups[0]["lr"]
            tr_loss, _, _, tr_miou, _ = run_epoch(model, loaders["train"], criterion,
                                                  device, optimizer)
            va_loss, va_oa, va_iou, va_miou, _ = run_epoch(model, loaders["val"],
                                                           criterion, device)
            scheduler.step()

            improved = va_miou > best_miou
            if improved:
                best_miou, bad_epochs = va_miou, 0
                save_checkpoint(args.out / "best.pth", model, optimizer, scheduler,
                                epoch, best_miou, config)
            else:
                bad_epochs += 1
            save_checkpoint(args.out / "last.pth", model, optimizer, scheduler,
                            epoch, best_miou, config)

            log.writerow([epoch, lr, tr_loss, tr_miou, va_loss, va_oa, va_miou] + list(va_iou))
            fh.flush()
            print(f"ep {epoch:3d} | lr {lr:.1e} | train loss {tr_loss:.3f} mIoU {tr_miou:.3f} "
                  f"| val loss {va_loss:.3f} OA {va_oa:.3f} mIoU {va_miou:.3f} "
                  f"| {time.time() - t0:4.1f}s {'*' if improved else ''}")

            if bad_epochs >= args.patience:
                print(f"\nEarly stopping : pas d'amélioration depuis {args.patience} époques.")
                break

    # --- Évaluation finale UNIQUE sur le test set ---------------------------
    ckpt = torch.load(args.out / "best.pth", map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    te_loss, te_oa, te_iou, te_miou, conf = run_epoch(model, loaders["test"], criterion, device)

    print(f"\n=== TEST (best.pth, époque {ckpt['epoch']}) ===")
    print(f"OA {te_oa:.3f} | mIoU {te_miou:.3f}")
    for c, v in zip(CLASS_NAMES, te_iou):
        print(f"  IoU {c:<9}: {v:.3f}")
    print("\nMatrice de confusion (lignes = vérité, colonnes = prédiction), en % de la ligne :")
    pct = 100 * conf.double() / conf.sum(1, keepdim=True).clamp(min=1)
    print(" " * 10 + "".join(f"{c[:7]:>9}" for c in CLASS_NAMES))
    for i, c in enumerate(CLASS_NAMES):
        print(f"{c:<10}" + "".join(f"{v:9.1f}" for v in pct[i].tolist()))
    print(f"\nModèle sauvegardé : {args.out / 'best.pth'}")


if __name__ == "__main__":
    main()
