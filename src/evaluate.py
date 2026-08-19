"""Évaluation du modèle sur le jeu de test (étape 5).

Produit :
  - exactitude globale et F1 par espèce
  - matrice de confusion (PNG)
  - agrégation par enregistrement (vote des clips) — la métrique la plus
    proche de l'usage réel
  - planche des erreurs les plus confiantes (PNG)
  - courbe de robustesse au bruit

Usage :
    python -m src.evaluate                       # dernier entraînement
    python -m src.evaluate --checkpoint runs/20260819-172440/meilleur.pt
    python -m src.evaluate --no-noise            # saute le test de robustesse
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from tqdm import tqdm

from src.config import Config, load_config
from src.data.dataset import creer_dataloader
from src.models.model import creer_modele

NIVEAUX_BRUIT = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]


def dernier_checkpoint(cfg: Config) -> Path:
    """Le meilleur.pt de l'entraînement le plus récent."""
    candidats = sorted(cfg.paths.runs.glob("*/meilleur.pt"),
                       key=lambda p: p.stat().st_mtime)
    if not candidats:
        raise FileNotFoundError(
            "Aucun checkpoint dans runs/ — lance d'abord : python -m src.train")
    return candidats[-1]


def charger_modele(cfg: Config, chemin: Path, device):
    ckpt = torch.load(chemin, map_location=device, weights_only=False)

    # Le checkpoint porte SA propre liste de classes. Si config.yaml a changé
    # depuis l'entraînement, les indices ne correspondent plus et toutes les
    # prédictions seraient silencieusement décalées.
    if ckpt["class_names"] != cfg.class_names:
        raise RuntimeError(
            "Les espèces de config.yaml ne correspondent plus à celles du "
            "checkpoint. Réentraîne, ou restaure la configuration d'origine.")

    modele = creer_modele(cfg)
    modele.load_state_dict(ckpt["model_state"])
    return modele.to(device).eval(), ckpt


@torch.no_grad()
def predire(modele, loader, device, bruit: float = 0.0, desc: str = "test"):
    """Renvoie (vraies, predites, confiances)."""
    vraies, predites, confiances = [], [], []

    for x, y in tqdm(loader, desc=desc, leave=False):
        x = x.to(device, non_blocking=True)
        if bruit > 0:
            x = x + bruit * torch.randn_like(x)

        # float32 : en float16, la BatchNorm en mode eval peut faire déborder
        # les activations et produire des probabilités `nan`. Voir la note
        # dans src/train.py:evaluer.
        probas = modele(x).softmax(1)

        confiance, prediction = probas.max(1)
        vraies.append(y.numpy())
        predites.append(prediction.cpu().numpy())
        confiances.append(confiance.cpu().numpy())

    return (np.concatenate(vraies), np.concatenate(predites), np.concatenate(confiances))


def tracer_confusion(cm: np.ndarray, noms: list[str], sortie: Path) -> None:
    """Matrice de confusion normalisée par ligne (= par espèce réelle)."""
    # Normalisation par ligne : chaque ligne somme à 1. On lit donc « parmi
    # les vrais merles, quelle fraction a été prédite comme X », ce qui reste
    # interprétable malgré le déséquilibre des effectifs.
    cmn = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(13, 11))
    im = ax.imshow(cmn, cmap="magma", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.046, label="fraction de la classe réelle")

    ax.set_xticks(range(len(noms)))
    ax.set_yticks(range(len(noms)))
    ax.set_xticklabels(noms, rotation=90, fontsize=7)
    ax.set_yticklabels(noms, fontsize=7)
    ax.set_xlabel("prédiction")
    ax.set_ylabel("vérité")

    for i in range(len(noms)):
        for j in range(len(noms)):
            if cmn[i, j] >= 0.01:
                ax.text(j, i, f"{cmn[i, j] * 100:.0f}", ha="center", va="center",
                        fontsize=5.5, color="white" if cmn[i, j] < 0.5 else "black")

    ax.set_title("Matrice de confusion (%, normalisée par espèce réelle)")
    fig.tight_layout()
    fig.savefig(sortie, dpi=130)
    plt.close(fig)


def confusions_principales(cm: np.ndarray, noms: list[str], n: int = 10):
    """Les paires d'espèces les plus confondues, dans les deux sens."""
    cmn = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    paires = [(cmn[i, j], noms[i], noms[j])
              for i in range(len(noms)) for j in range(len(noms)) if i != j]
    return sorted(paires, reverse=True)[:n]


def tracer_erreurs(cfg, dataset, vraies, predites, confiances, sortie: Path, n: int = 8):
    """Les erreurs les plus confiantes — les plus instructives."""
    mauvaises = np.flatnonzero(vraies != predites)
    if len(mauvaises) == 0:
        print("Aucune erreur sur le test (suspect).")
        return
    # Trier par confiance décroissante : une erreur à 95 % de certitude
    # révèle une vraie confusion apprise, pas une hésitation.
    choisies = mauvaises[np.argsort(-confiances[mauvaises])][:n]

    noms = cfg.class_names
    lignes = (len(choisies) + 3) // 4
    fig, axes = plt.subplots(lignes, 4, figsize=(15, 3.2 * lignes))
    axes = np.atleast_1d(axes).ravel()

    for ax, idx in zip(axes, choisies):
        spec = dataset[int(idx)][0].squeeze(0).numpy()
        ax.imshow(spec, origin="lower", aspect="auto", cmap="magma")
        vraie = cfg.species_by_slug(noms[vraies[idx]]).fr
        predite = cfg.species_by_slug(noms[predites[idx]]).fr
        ax.set_title(f"{vraie}\n-> {predite} ({confiances[idx] * 100:.0f}%)", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])

    for ax in axes[len(choisies):]:
        ax.axis("off")

    fig.suptitle("Erreurs les plus confiantes", fontsize=12)
    fig.tight_layout()
    fig.savefig(sortie, dpi=130)
    plt.close(fig)


def agreger_par_enregistrement(dataset, vraies, predites):
    """Vote majoritaire des clips d'un même enregistrement.

    C'est la métrique la plus proche de l'usage réel : sur le terrain, on ne
    classe pas un clip de 5 secondes isolé, on écoute un oiseau pendant une
    minute et on agrège. Les erreurs indépendantes d'un clip à l'autre
    s'annulent en grande partie.
    """
    votes: dict[str, list[int]] = defaultdict(list)
    verites: dict[str, int] = {}

    for i, (chemin, _, etiquette) in enumerate(dataset.items):
        xc_id = Path(chemin).stem            # "turdus_merula/XC1165101.npy" -> "XC1165101"
        votes[xc_id].append(int(predites[i]))
        verites[xc_id] = int(vraies[i])

    ids = sorted(votes)
    v = np.array([verites[k] for k in ids])
    p = np.array([Counter(votes[k]).most_common(1)[0][0] for k in ids])
    return v, p


def main() -> int:
    ap = argparse.ArgumentParser(description="Évaluation sur le jeu de test")
    ap.add_argument("--checkpoint", help="chemin d'un meilleur.pt")
    ap.add_argument("--no-noise", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA indisponible.")
    device = torch.device("cuda")

    chemin = Path(args.checkpoint) if args.checkpoint else dernier_checkpoint(cfg)
    modele, ckpt = charger_modele(cfg, chemin, device)
    dossier = chemin.parent
    print(f"Checkpoint : {chemin}")
    print(f"  epoch {ckpt['epoch']}, F1 validation {ckpt['val_f1']:.3f}\n")

    loader = creer_dataloader(cfg, "test")
    dataset = loader.dataset
    noms = cfg.class_names

    # ---- Niveau clip -----------------------------------------------------
    vraies, predites, confiances = predire(modele, loader, device)
    acc = float((vraies == predites).mean())
    f1 = f1_score(vraies, predites, average="macro", zero_division=0)

    print("=" * 72)
    print(f"NIVEAU CLIP    exactitude {acc:.3f}   F1 macro {f1:.3f}   "
          f"({len(vraies)} clips)")
    print("=" * 72)
    print(classification_report(
        vraies, predites,
        labels=list(range(len(noms))),
        target_names=[cfg.species_by_slug(n).fr for n in noms],
        digits=3, zero_division=0))

    # ---- Niveau enregistrement -------------------------------------------
    v_enr, p_enr = agreger_par_enregistrement(dataset, vraies, predites)
    acc_enr = float((v_enr == p_enr).mean())
    f1_enr = f1_score(v_enr, p_enr, average="macro", zero_division=0)
    print("=" * 72)
    print(f"NIVEAU ENREGISTREMENT (vote des clips)   exactitude {acc_enr:.3f}   "
          f"F1 macro {f1_enr:.3f}   ({len(v_enr)} enregistrements)")
    print("=" * 72)

    # ---- Matrice de confusion --------------------------------------------
    cm = confusion_matrix(vraies, predites, labels=list(range(len(noms))))
    tracer_confusion(cm, noms, dossier / "confusion.png")
    print(f"\nMatrice de confusion : {dossier / 'confusion.png'}")

    print("\nConfusions les plus fréquentes :")
    for taux, vraie, predite in confusions_principales(cm, noms):
        if taux < 0.02:
            break
        print(f"  {taux * 100:5.1f}%  {cfg.species_by_slug(vraie).fr:<26} "
              f"pris pour  {cfg.species_by_slug(predite).fr}")

    # ---- Erreurs les plus confiantes -------------------------------------
    tracer_erreurs(cfg, dataset, vraies, predites, confiances, dossier / "erreurs.png")
    print(f"\nErreurs : {dossier / 'erreurs.png'}")

    # ---- Robustesse au bruit ---------------------------------------------
    if not args.no_noise:
        print("\nRobustesse au bruit :")
        print("  (bruit gaussien AJOUTÉ AU SPECTROGRAMME normalisé — c'est une")
        print("   sonde de robustesse, pas une simulation acoustique fidèle.")
        print("   Le vrai test terrain viendra à l'étape 7.)\n")
        resultats = []
        for niveau in NIVEAUX_BRUIT:
            v, p, _ = predire(modele, loader, device, bruit=niveau,
                              desc=f"bruit {niveau}")
            a = float((v == p).mean())
            f = f1_score(v, p, average="macro", zero_division=0)
            resultats.append((niveau, a, f))
            print(f"  sigma {niveau:>4}   exactitude {a:.3f}   F1 {f:.3f}")

        fig, ax = plt.subplots(figsize=(7, 4.5))
        n_, a_, f_ = zip(*resultats)
        ax.plot(n_, a_, "o-", label="exactitude")
        ax.plot(n_, f_, "s-", label="F1 macro")
        ax.axhline(1 / len(noms), ls="--", color="gray", lw=1,
                   label=f"hasard ({1 / len(noms):.3f})")
        ax.set_xlabel("écart-type du bruit ajouté")
        ax.set_ylabel("score")
        ax.set_ylim(0, 1)
        ax.set_title("Dégradation sous bruit croissant")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(dossier / "robustesse_bruit.png", dpi=130)
        plt.close(fig)
        print(f"\nCourbe : {dossier / 'robustesse_bruit.png'}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
