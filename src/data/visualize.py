"""Inspection visuelle des spectrogrammes mis en cache.

Le contrôle qualitatif de l'étape 2 : avant d'entraîner quoi que ce soit, on
regarde ce que le réseau va voir. Un cache silencieux, saturé ou à l'envers
se repère en trois secondes à l'œil, et jamais dans une courbe de loss.

Usage :
    python -m src.data.visualize                          # 1 clip par espèce
    python -m src.data.visualize --species turdus_merula  # 8 clips d'une espèce
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from src.config import load_config


def load_clip(cfg, row: dict) -> np.ndarray:
    """Charge un clip depuis le cache sans lire tout le fichier."""
    specs = np.load(cfg.paths.cache / row["cache_file"], mmap_mode="r")
    return np.array(specs[int(row["clip_idx"])])


def main() -> int:
    parser = argparse.ArgumentParser(description="Visualiser les spectrogrammes")
    parser.add_argument("--species", metavar="SLUG", help="une seule espèce")
    parser.add_argument("--n", type=int, default=8, help="nb de clips en mode --species")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cfg = load_config()
    a = cfg.audio
    random.seed(args.seed)

    if not cfg.paths.clips_index.exists():
        print("clips_index.csv absent — lance d'abord : python -m src.data.preprocess")
        return 1

    with open(cfg.paths.clips_index, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    by_species: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_species[r["species_slug"]].append(r)

    # ---- Sélection des clips à afficher ----
    if args.species:
        if args.species not in by_species:
            print(f"Espèce inconnue dans l'index : {args.species}")
            return 1
        picks = random.sample(by_species[args.species],
                              min(args.n, len(by_species[args.species])))
        titles = [f"XC{r['xc_id']} #{r['clip_idx']}" for r in picks]
        out_name = f"spectrogrammes_{args.species}.png"
    else:
        # Un clip par espèce : c'est la vue qui permet de comparer les
        # signatures visuelles et de deviner quelles espèces se confondront.
        picks, titles = [], []
        for slug in sorted(by_species):
            r = random.choice(by_species[slug])
            picks.append(r)
            titles.append(cfg.species_by_slug(slug).fr)
        out_name = "spectrogrammes_toutes_especes.png"

    # ---- Grille ----
    n = len(picks)
    ncols = 4
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 2.8 * nrows))
    axes = np.atleast_1d(axes).ravel()

    # Bornes de l'axe Y : les bandes Mel sont espacées logarithmiquement,
    # on étiquette donc en Hz réels aux extrémités seulement.
    extent = [0, a.clip_duration_s, a.fmin, a.fmax]

    for ax, row, title in zip(axes, picks, titles):
        spec = load_clip(cfg, row)
        ax.imshow(spec, origin="lower", aspect="auto", cmap="magma", extent=extent)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("temps (s)", fontsize=7)
        ax.set_ylabel("fréquence (Hz)", fontsize=7)
        ax.tick_params(labelsize=6)

    for ax in axes[n:]:
        ax.axis("off")

    fig.suptitle(
        f"log-Mel normalisés — {a.n_mels} bandes × {a.n_frames} trames "
        f"({a.clip_duration_s} s @ {a.sample_rate} Hz)",
        fontsize=11,
    )
    fig.tight_layout()

    cfg.paths.runs.mkdir(parents=True, exist_ok=True)
    out = cfg.paths.runs / out_name
    fig.savefig(out, dpi=120)
    print(f"Écrit : {out}")
    plt.show()

    return 0


if __name__ == "__main__":
    sys.exit(main())
