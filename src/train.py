"""Boucle d'entraînement (étape 4).

Usage :
    python -m src.train --overfit 2      # test de santé : 2 batches, doit surapprendre
    python -m src.train                  # entraînement complet
    python -m src.train --epochs 5       # essai court
    python -m src.train --balanced       # tirage pondéré (compense le déséquilibre)

Suivi en direct :
    tensorboard --logdir runs
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.config import Config, load_config
from src.data.dataset import BirdClipDataset, creer_dataloader, mixup, perte_mixup
from src.models.model import creer_modele, resume


def obtenir_peripherique() -> torch.device:
    """Exige un GPU fonctionnel.

    Pas de repli silencieux sur CPU : un entraînement qui bascule sur CPU sans
    prévenir tourne 50 fois plus lentement, et on met une heure à comprendre
    pourquoi « ça n'avance pas ».
    """
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA indisponible — entraînement interrompu.\n"
            "Vérifie l'installation PyTorch : "
            "python -c \"import torch; print(torch.cuda.is_available())\""
        )
    # Les entrées ont toujours la même forme (1, 128, 313) : cuDNN peut donc
    # chercher une fois l'algorithme de convolution le plus rapide et le
    # réutiliser. Gain réel, gratuit.
    torch.backends.cudnn.benchmark = True
    return torch.device("cuda")


@torch.no_grad()
def evaluer(modele, loader, critere, device, amp: bool):
    """Évalue sur un split. Renvoie (perte, exactitude, F1 macro).

    L'évaluation tourne en float32, pas en précision mixte — contrairement à
    l'entraînement. En mode eval, la BatchNorm utilise ses moyennes
    glissantes, encore mal estimées dans les premières epochs : les
    activations peuvent dépasser la limite du float16 (65504), devenir `inf`,
    et donner une perte `nan`. Les prédictions restent bonnes (l'argmax
    survit), mais la perte devient illisible. L'évaluation ne représente
    qu'une fraction du temps d'une epoch : le float32 ne coûte quasiment rien.
    """
    modele.eval()
    pertes, vraies, predites = [], [], []

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        sortie = modele(x)
        perte = critere(sortie, y)
        pertes.append(perte.item())
        vraies.append(y.cpu().numpy())
        predites.append(sortie.argmax(1).cpu().numpy())

    vraies = np.concatenate(vraies)
    predites = np.concatenate(predites)
    return (
        float(np.mean(pertes)),
        float((vraies == predites).mean()),
        float(f1_score(vraies, predites, average="macro", zero_division=0)),
    )


def entrainer_une_epoch(modele, loader, optimiseur, critere, scaler, device,
                        cfg: Config, amp: bool, utiliser_mixup: bool, barre_desc: str):
    modele.train()
    pertes = []

    for x, y in tqdm(loader, desc=barre_desc, leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        if utiliser_mixup:
            x, y_a, y_b, lam = mixup(x, y, cfg.augment.mixup_alpha)

        # set_to_none=True : met les gradients à None au lieu de zéro.
        # Moins d'écritures mémoire, donc légèrement plus rapide.
        optimiseur.zero_grad(set_to_none=True)

        with autocast("cuda", enabled=amp):
            sortie = modele(x)
            perte = perte_mixup(critere, sortie, y_a, y_b, lam) if utiliser_mixup \
                else critere(sortie, y)

        # En float16, les petits gradients tombent à zéro (dépassement par le
        # bas). Le scaler multiplie la perte par un grand facteur avant la
        # rétropropagation, puis divise les gradients — les valeurs restent
        # dans la plage représentable.
        scaler.scale(perte).backward()
        scaler.step(optimiseur)
        scaler.update()

        pertes.append(perte.item())

    return float(np.mean(pertes))


def main() -> int:
    p = argparse.ArgumentParser(description="Entraînement du classifieur")
    p.add_argument("--epochs", type=int, help="surcharge config.yaml")
    p.add_argument("--batch-size", type=int, help="surcharge config.yaml")
    p.add_argument("--lr", type=float, help="surcharge config.yaml")
    p.add_argument("--balanced", action="store_true",
                   help="tirage pondéré pour compenser le déséquilibre")
    p.add_argument("--no-mixup", action="store_true")
    p.add_argument("--overfit", type=int, metavar="N",
                   help="test de santé : surapprendre N batches")
    args = p.parse_args()

    cfg = load_config()
    if args.epochs:
        cfg.train.epochs = args.epochs
    if args.batch_size:
        cfg.train.batch_size = args.batch_size
    if args.lr:
        cfg.train.lr = args.lr

    device = obtenir_peripherique()
    print(f"GPU : {torch.cuda.get_device_name(0)}")

    modele = creer_modele(cfg)
    print(resume(modele, cfg))
    modele = modele.to(device)

    amp = cfg.train.mixed_precision
    utiliser_mixup = not args.no_mixup and cfg.augment.mixup_alpha > 0

    # ---- Mode test de santé ----------------------------------------------
    if args.overfit:
        # On donne au réseau une poignée de clips, sans augmentation, et on
        # boucle dessus. S'il n'arrive pas à les mémoriser (perte -> 0), le
        # problème est dans le modèle, la perte ou l'optimiseur — inutile de
        # lancer 30 epochs pour le découvrir.
        n = args.overfit * cfg.train.batch_size
        ds = BirdClipDataset(cfg, "train", augment=False)
        # Tirage aléatoire, surtout pas les N premiers : l'index est trié par
        # espèce, et surapprendre 64 clips d'une seule classe ne prouverait
        # rien du tout. Il faut un mélange d'espèces pour que le test morde.
        indices = np.random.default_rng(0).choice(len(ds), size=n, replace=False)
        petit = Subset(ds, indices.tolist())
        loader = DataLoader(petit, batch_size=cfg.train.batch_size, shuffle=True)
        optimiseur = torch.optim.AdamW(modele.parameters(), lr=1e-3)
        critere = nn.CrossEntropyLoss()
        scaler = GradScaler("cuda", enabled=amp)

        print(f"\nTest de santé : surapprentissage de {n} clips\n")
        for epoch in range(1, 61):
            perte = entrainer_une_epoch(modele, loader, optimiseur, critere, scaler,
                                        device, cfg, amp, False, f"overfit {epoch}")
            if epoch % 10 == 0 or epoch == 1:
                print(f"  epoch {epoch:>3}   perte = {perte:.4f}")
            if perte < 0.01:
                print(f"\nOK — perte {perte:.4f} à l'epoch {epoch}. "
                      "Le modèle et la boucle sont sains.")
                return 0
        print("\n/!\\ La perte ne descend pas : problème dans le modèle, "
              "la perte, l'optimiseur ou le chargement des étiquettes.")
        return 1

    # ---- Entraînement complet --------------------------------------------
    train_loader = creer_dataloader(cfg, "train", equilibre=args.balanced)
    val_loader = creer_dataloader(cfg, "val")
    print(f"\ntrain : {len(train_loader.dataset)} clips, {len(train_loader)} batches")
    print(f"val   : {len(val_loader.dataset)} clips")
    print(f"mixup={utiliser_mixup}  amp={amp}  équilibrage={args.balanced}")

    optimiseur = torch.optim.AdamW(modele.parameters(), lr=cfg.train.lr,
                                   weight_decay=cfg.train.weight_decay)
    # Cosine annealing : le learning rate décroît en cosinus jusqu'à ~0.
    # Grands pas au début pour explorer, pas minuscules à la fin pour affiner.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiseur, T_max=cfg.train.epochs)
    critere = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = GradScaler("cuda", enabled=amp)

    horodatage = datetime.now().strftime("%Y%m%d-%H%M%S")
    dossier = cfg.paths.runs / horodatage
    dossier.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(dossier)
    print(f"logs  : {dossier}\n")

    meilleur_f1 = -1.0
    patience = 0

    for epoch in range(1, cfg.train.epochs + 1):
        debut = time.time()
        perte_train = entrainer_une_epoch(
            modele, train_loader, optimiseur, critere, scaler, device,
            cfg, amp, utiliser_mixup, f"epoch {epoch}/{cfg.train.epochs}")
        perte_val, acc_val, f1_val = evaluer(modele, val_loader, critere, device, amp)
        scheduler.step()

        duree = time.time() - debut
        lr = optimiseur.param_groups[0]["lr"]
        vram = torch.cuda.max_memory_allocated() / 1e9

        writer.add_scalar("perte/train", perte_train, epoch)
        writer.add_scalar("perte/val", perte_val, epoch)
        writer.add_scalar("exactitude/val", acc_val, epoch)
        writer.add_scalar("f1_macro/val", f1_val, epoch)
        writer.add_scalar("lr", lr, epoch)

        marque = ""
        if f1_val > meilleur_f1:
            meilleur_f1, patience, marque = f1_val, 0, "  <- meilleur"
            torch.save({
                "epoch": epoch,
                "model_state": modele.state_dict(),
                "architecture": cfg.train.architecture,
                "class_names": cfg.class_names,          # indispensable à l'inférence
                "audio": dataclasses.asdict(cfg.audio),  # pour rejouer le prétraitement
                "val_f1": f1_val,
                "val_acc": acc_val,
            }, dossier / "meilleur.pt")
        else:
            patience += 1

        print(f"epoch {epoch:>3}/{cfg.train.epochs}  "
              f"train {perte_train:.4f}  val {perte_val:.4f}  "
              f"acc {acc_val:.3f}  F1 {f1_val:.3f}  "
              f"lr {lr:.2e}  {duree:.0f}s  {vram:.1f}Go{marque}")

        if patience >= cfg.train.early_stopping_patience:
            print(f"\nArrêt anticipé : aucun progrès depuis {patience} epochs.")
            break

    writer.close()
    print(f"\nMeilleur F1 macro (validation) : {meilleur_f1:.3f}")
    print(f"Modèle : {dossier / 'meilleur.pt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
