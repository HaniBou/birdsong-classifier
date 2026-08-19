"""Dataset PyTorch et augmentation (étape 3).

Augmentation à la volée, jamais sur disque : chaque epoch voit des variantes
différentes des mêmes clips, sans multiplier le stockage.

Uniquement sur le jeu d'entraînement — augmenter la validation reviendrait à
mesurer les performances sur des données qui n'existent pas.

Usage :
    python -m src.data.dataset            # vérification des trois splits
    python -m src.data.dataset --preview  # figure : original vs augmenté
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from src.config import AugmentConfig, Config, load_config


# ---------------------------------------------------------------------------
# Augmentation
# ---------------------------------------------------------------------------

def augmenter(spec: np.ndarray, a: AugmentConfig) -> np.ndarray:
    """Applique les augmentations à un spectrogramme (n_mels, n_frames).

    Le tableau reçu doit être une copie modifiable : les spectrogrammes
    viennent d'un memmap en lecture seule.
    """
    n_mels, n_frames = spec.shape

    # --- Décalage temporel circulaire ---
    # Le chant ne commence pas toujours au même endroit du clip. Le décalage
    # circulaire est admissible ici : ce qui sort à droite rentre à gauche,
    # ce qui reste acoustiquement plausible pour un chant répétitif.
    if a.time_shift_max > 0:
        amplitude = int(a.time_shift_max * n_frames)
        if amplitude > 0:
            spec = np.roll(spec, np.random.randint(-amplitude, amplitude + 1), axis=1)

    # --- SpecAugment : masques de fréquence ---
    # On efface des bandes horizontales entières. Le réseau ne peut plus
    # miser sur une harmonique unique et doit exploiter toute la structure.
    for _ in range(a.freq_mask_count):
        largeur = np.random.randint(0, a.freq_mask_bands + 1)
        if largeur > 0 and largeur < n_mels:
            debut = np.random.randint(0, n_mels - largeur)
            spec[debut:debut + largeur, :] = 0.0

    # --- SpecAugment : masques temporels ---
    # Bandes verticales : simule une note couverte par un bruit passager.
    for _ in range(a.time_mask_count):
        largeur = np.random.randint(0, a.time_mask_frames + 1)
        if largeur > 0 and largeur < n_frames:
            debut = np.random.randint(0, n_frames - largeur)
            spec[:, debut:debut + largeur] = 0.0

    # --- Bruit gaussien ---
    if a.noise_std > 0:
        spec = spec + np.random.normal(0, a.noise_std, spec.shape).astype(np.float32)

    return spec


def mixup(x: torch.Tensor, y: torch.Tensor, alpha: float):
    """Mélange linéaire de deux clips du même batch.

    Renvoie (x_mélangé, y_a, y_b, lam). La perte devra être calculée comme
    lam * loss(pred, y_a) + (1 - lam) * loss(pred, y_b).

    Sur des spectrogrammes, mélanger deux clips produit un exemple
    acoustiquement réaliste : deux oiseaux qui chantent en même temps. C'est
    ce qui rend le mixup particulièrement pertinent en audio, bien plus qu'en
    vision où mélanger deux photos donne une image impossible.
    """
    if alpha <= 0:
        return x, y, y, 1.0
    lam = float(np.random.beta(alpha, alpha))
    perm = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1.0 - lam) * x[perm], y, y[perm], lam


def perte_mixup(critere, prediction, y_a, y_b, lam: float):
    """Perte pondérée correspondant à un batch mixé."""
    return lam * critere(prediction, y_a) + (1.0 - lam) * critere(prediction, y_b)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class BirdClipDataset(Dataset):
    """Un clip = un spectrogramme (1, n_mels, n_frames) + un indice de classe."""

    def __init__(self, cfg: Config, split: str, augment: bool | None = None):
        self.cfg = cfg
        self.split = split
        # Par défaut : on augmente le train, jamais val ni test.
        self.augment = (split == "train" and cfg.augment.enabled) if augment is None else augment

        classes = cfg.class_names
        self.classe_vers_indice = {nom: i for i, nom in enumerate(classes)}

        chemin_split = cfg.paths.clips_index.parent / "split.csv"
        if not chemin_split.exists():
            raise FileNotFoundError("split.csv absent — lance : python -m src.data.split")

        with open(chemin_split, encoding="utf-8") as fh:
            appartenance = {r["xc_id"]: r["split"] for r in csv.DictReader(fh)}

        self.items: list[tuple[str, int, int]] = []
        with open(cfg.paths.clips_index, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if appartenance.get(r["xc_id"]) != split:
                    continue
                self.items.append((
                    r["cache_file"],
                    int(r["clip_idx"]),
                    self.classe_vers_indice[r["species_slug"]],
                ))

        # Cache de memmaps, construit paresseusement (voir __getstate__).
        self._memmaps: dict[str, np.ndarray] = {}

    def __getstate__(self):
        """Les memmaps ne sont pas sérialisables.

        Sous Windows, les workers du DataLoader sont créés par `spawn`, ce qui
        implique de pickler le Dataset. On retire le cache avant l'envoi ;
        chaque worker reconstruira le sien.
        """
        etat = self.__dict__.copy()
        etat["_memmaps"] = {}
        return etat

    def _charger(self, chemin_relatif: str) -> np.ndarray:
        memmap = self._memmaps.get(chemin_relatif)
        if memmap is None:
            memmap = np.load(self.cfg.paths.cache / chemin_relatif, mmap_mode="r")
            self._memmaps[chemin_relatif] = memmap
        return memmap

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        chemin, indice_clip, etiquette = self.items[i]
        # np.array() copie : indispensable, le memmap est en lecture seule
        # et l'augmentation écrit en place.
        spec = np.array(self._charger(chemin)[indice_clip], dtype=np.float32)

        if self.augment:
            spec = augmenter(spec, self.cfg.augment)

        return torch.from_numpy(spec).unsqueeze(0), etiquette

    def effectifs(self) -> Counter:
        """Nombre de clips par classe (pour pondérer le déséquilibre)."""
        return Counter(etiquette for _, _, etiquette in self.items)


# ---------------------------------------------------------------------------
# DataLoader
# ---------------------------------------------------------------------------

def _init_worker(worker_id: int) -> None:
    """Donne une graine différente à NumPy dans chaque worker.

    PyTorch réinitialise son propre générateur par worker, mais pas celui de
    NumPy. Sans ce hook, les 4 workers produisent exactement les mêmes
    augmentations à chaque epoch — un quart de la diversité attendue, et
    aucun message d'erreur pour le signaler.
    """
    np.random.seed(torch.initial_seed() % 2**32)


def creer_dataloader(
    cfg: Config,
    split: str,
    batch_size: int | None = None,
    equilibre: bool = False,
) -> DataLoader:
    """Construit le DataLoader d'un split.

    equilibre=True active un tirage pondéré qui compense le déséquilibre
    entre espèces (rapport 3,25:1 dans notre jeu de données).
    """
    dataset = BirdClipDataset(cfg, split)
    entrainement = split == "train"

    sampler = None
    if entrainement and equilibre:
        effectifs = dataset.effectifs()
        # Poids inversement proportionnel à l'effectif de la classe : chaque
        # espèce a alors la même probabilité d'apparaître dans un batch.
        poids = [1.0 / effectifs[etiquette] for _, _, etiquette in dataset.items]
        sampler = WeightedRandomSampler(poids, num_samples=len(poids), replacement=True)

    return DataLoader(
        dataset,
        batch_size=batch_size or cfg.train.batch_size,
        shuffle=(entrainement and sampler is None),
        sampler=sampler,
        num_workers=cfg.train.num_workers,
        pin_memory=True,          # transferts CPU->GPU plus rapides
        drop_last=entrainement,   # évite un dernier batch incomplet
        persistent_workers=cfg.train.num_workers > 0,
        worker_init_fn=_init_worker,
    )


# ---------------------------------------------------------------------------
# Vérifications
# ---------------------------------------------------------------------------

def apercu(cfg: Config) -> None:
    """Figure comparant un spectrogramme original à trois versions augmentées."""
    import matplotlib.pyplot as plt

    dataset = BirdClipDataset(cfg, "train", augment=False)
    i = np.random.randint(len(dataset))
    original = dataset[i][0].squeeze(0).numpy()
    nom = cfg.class_names[dataset.items[i][2]]

    fig, axes = plt.subplots(2, 2, figsize=(11, 6))
    axes = axes.ravel()
    axes[0].imshow(original, origin="lower", aspect="auto", cmap="magma")
    axes[0].set_title("original", fontsize=10)

    for ax in axes[1:]:
        ax.imshow(augmenter(original.copy(), cfg.augment),
                  origin="lower", aspect="auto", cmap="magma")
        ax.set_title("augmenté", fontsize=10)

    for ax in axes:
        ax.set_xlabel("trames", fontsize=7)
        ax.set_ylabel("bandes Mel", fontsize=7)
        ax.tick_params(labelsize=6)

    fig.suptitle(f"Augmentation — {cfg.species_by_slug(nom).fr}", fontsize=11)
    fig.tight_layout()

    cfg.paths.runs.mkdir(parents=True, exist_ok=True)
    sortie = cfg.paths.runs / "augmentation.png"
    fig.savefig(sortie, dpi=130)
    print(f"Écrit : {sortie}")


def main() -> int:
    p = argparse.ArgumentParser(description="Dataset et augmentation")
    p.add_argument("--preview", action="store_true", help="figure original vs augmenté")
    args = p.parse_args()

    cfg = load_config()

    if args.preview:
        apercu(cfg)
        return 0

    for split in ("train", "val", "test"):
        ds = BirdClipDataset(cfg, split)
        effectifs = ds.effectifs()
        print(f"{split:<6} {len(ds):>6} clips   augmentation={ds.augment}   "
              f"min/max par classe = {min(effectifs.values())}/{max(effectifs.values())}")

    # Un batch réel, pour valider la forme attendue par le réseau.
    loader = creer_dataloader(cfg, "train")
    x, y = next(iter(loader))
    print(f"\nbatch x : {tuple(x.shape)}  {x.dtype}")
    print(f"batch y : {tuple(y.shape)}  {y.dtype}")
    print(f"x moyenne={x.mean():.3f}  écart-type={x.std():.3f}")

    xm, y_a, y_b, lam = mixup(x, y, cfg.augment.mixup_alpha)
    print(f"mixup   : lam={lam:.3f}  x mélangé {tuple(xm.shape)}")

    attendu = (cfg.train.batch_size, 1, cfg.audio.n_mels, cfg.audio.n_frames)
    assert tuple(x.shape) == attendu, f"forme inattendue, attendu {attendu}"
    print("\nOK — le Dataset alimente correctement le réseau.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
