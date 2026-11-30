"""
Étape 5 — Le modèle : PointNet pour la segmentation sémantique.

Architecture (Qi et al., CVPR 2017), version segmentation :

  x [B, C, N]                         C = 6 (xyz + normales), N = 2048
   │
   ├─ (optionnel) T-Net : apprend une matrice 3x3 pour "aligner" le nuage
   │
   ├─ MLP partagé 1 : C -> 64 -> 64        => features LOCALES   [B, 64, N]
   ├─ MLP partagé 2 : 64 -> 64 -> 128 -> 1024                   [B, 1024, N]
   ├─ MAX POOLING sur les N points         => feature GLOBALE    [B, 1024]
   │      (fonction symétrique -> invariance à l'ordre des points)
   ├─ on recopie la feature globale N fois et on la CONCATÈNE
   │  aux features locales                                      [B, 64+1024, N]
   └─ tête de segmentation : 1088 -> 512 -> 256 -> 128 -> K    => logits [B, K, N]

"MLP partagé" (shared MLP) = le même petit réseau appliqué à chaque point,
implémenté par une Conv1d de noyau 1 (kernel_size=1).

Sortie [B, K, N] : c'est exactement le format attendu par nn.CrossEntropyLoss
avec des cibles y [B, N].

Démo / tests :
    python model.py
"""

import torch
import torch.nn as nn


def shared_mlp(channels):
    """Suite de (Conv1d k=1 -> BatchNorm1d -> ReLU), appliquée point par point."""
    layers = []
    for c_in, c_out in zip(channels[:-1], channels[1:]):
        layers += [nn.Conv1d(c_in, c_out, kernel_size=1),
                   nn.BatchNorm1d(c_out),
                   nn.ReLU(inplace=True)]
    return nn.Sequential(*layers)


class TNet(nn.Module):
    """Mini-PointNet qui prédit une matrice k x k (transformation d'entrée).
    Initialisée à l'identité : au départ, elle ne change rien."""

    def __init__(self, in_channels, k=3):
        super().__init__()
        self.k = k
        self.features = shared_mlp([in_channels, 64, 128, 1024])
        self.fc = nn.Sequential(
            nn.Linear(1024, 512), nn.BatchNorm1d(512), nn.ReLU(inplace=True),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(inplace=True),
            nn.Linear(256, k * k),
        )
        nn.init.zeros_(self.fc[-1].weight)
        nn.init.zeros_(self.fc[-1].bias)

    def forward(self, x):                              # x [B, C, N]
        g = self.features(x).max(dim=2).values         # [B, 1024]
        m = self.fc(g).view(-1, self.k, self.k)        # [B, k, k]
        return m + torch.eye(self.k, device=x.device)


class PointNetSeg(nn.Module):
    def __init__(self, num_classes=5, in_channels=6, use_tnet=False, dropout=0.3):
        super().__init__()
        self.use_tnet = use_tnet
        if use_tnet:
            self.tnet = TNet(in_channels, k=3)
        self.local_mlp = shared_mlp([in_channels, 64, 64])
        self.global_mlp = shared_mlp([64, 64, 128, 1024])
        self.seg_head = nn.Sequential(
            shared_mlp([64 + 1024, 512, 256, 128]),
            nn.Dropout(dropout),
            nn.Conv1d(128, num_classes, kernel_size=1),  # pas de ReLU : ce sont des logits
        )

    def forward(self, x):                              # x [B, C, N]
        n_points = x.shape[2]

        if self.use_tnet:
            m = self.tnet(x)                           # [B, 3, 3]
            xyz = torch.bmm(m, x[:, :3])               # tourne les coordonnées
            rest = x[:, 3:]
            if rest.shape[1] == 3:                     # les normales tournent aussi
                rest = torch.bmm(m, rest)
            x = torch.cat([xyz, rest], dim=1)

        local_feat = self.local_mlp(x)                         # [B, 64, N]
        point_feat = self.global_mlp(local_feat)               # [B, 1024, N]
        global_feat = point_feat.max(dim=2, keepdim=True).values  # [B, 1024, 1]
        global_feat = global_feat.expand(-1, -1, n_points)     # [B, 1024, N]

        feat = torch.cat([local_feat, global_feat], dim=1)     # [B, 1088, N]
        return self.seg_head(feat)                             # [B, K, N]


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Démo et tests de propriétés
# ---------------------------------------------------------------------------
def main():
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    B, C, N, K = 4, 6, 2048, 5

    for use_tnet in (False, True):
        model = PointNetSeg(num_classes=K, in_channels=C, use_tnet=use_tnet).to(device)
        print(f"PointNetSeg(use_tnet={use_tnet}) : {count_parameters(model):,} paramètres")

    model = PointNetSeg(num_classes=K, in_channels=C).to(device)
    model.eval()                       # BatchNorm/Dropout en mode évaluation
    x = torch.randn(B, C, N, device=device)

    with torch.no_grad():
        logits = model(x)
        print(f"\nentrée  x      : {tuple(x.shape)}")
        print(f"sortie  logits : {tuple(logits.shape)}  (B, K classes, N points)")
        pred = logits.argmax(dim=1)
        print(f"prédiction     : {tuple(pred.shape)}  (une classe par point)")

        # Test 1 : ÉQUIVARIANCE à la permutation.
        # Si on mélange les points en entrée, les prédictions sont mélangées
        # de la même façon (chaque point garde SA prédiction).
        perm = torch.randperm(N, device=device)
        logits_perm = model(x[:, :, perm])
        ok = torch.allclose(logits_perm, logits[:, :, perm], atol=1e-4)
        print(f"\nTest permutation (équivariance) : {'OK' if ok else 'ÉCHEC'}")

        # Test 2 : la feature globale est INVARIANTE à la permutation.
        g1 = model.global_mlp(model.local_mlp(x)).max(dim=2).values
        g2 = model.global_mlp(model.local_mlp(x[:, :, perm])).max(dim=2).values
        ok = torch.allclose(g1, g2, atol=1e-4)
        print(f"Test feature globale (invariance) : {'OK' if ok else 'ÉCHEC'}")

    # Test 3 : la loss et la rétropropagation fonctionnent
    model.train()
    y = torch.randint(0, K, (B, N), device=device)
    loss = nn.CrossEntropyLoss()(model(x), y)
    loss.backward()
    print(f"\nLoss initiale ≈ {loss.item():.3f}  (attendu ≈ ln({K}) = "
          f"{torch.log(torch.tensor(float(K))).item():.3f} pour un modèle non entraîné)")
    print(f"device : {device}")


if __name__ == "__main__":
    main()
