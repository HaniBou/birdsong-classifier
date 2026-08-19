"""Découpage train / validation / test — par enregistrement source.

On répartit les `xc_id`, jamais les clips : deux clips du même enregistrement
partagent l'oiseau, le micro et le fond sonore. À cheval sur la frontière
train/test, le modèle reconnaît l'enregistrement et pas l'espèce.

Stratifié par espèce, pour que 70/15/15 tienne espèce par espèce.

Usage :
    python -m src.data.split
"""

from __future__ import annotations

import csv
import random
import sys
from collections import defaultdict

from src.config import load_config

SPLIT_FIELDS = ["xc_id", "species_slug", "split"]


def repartir(ids: list[str], cfg_split, rng: random.Random) -> dict[str, str]:
    """Répartit les identifiants d'une espèce en train/val/test."""
    ids = sorted(ids)          # tri d'abord : le mélange devient reproductible
    rng.shuffle(ids)
    n = len(ids)

    n_train = round(n * cfg_split.train)
    n_val = round(n * cfg_split.val)

    # Avec peu d'enregistrements, l'arrondi peut vider val ou test.
    # Un jeu de validation vide fait échouer l'early stopping sans un mot.
    if n >= 3:
        n_val = max(n_val, 1)
        n_train = min(n_train, n - n_val - 1)

    attribution = {}
    for i, xc_id in enumerate(ids):
        if i < n_train:
            attribution[xc_id] = "train"
        elif i < n_train + n_val:
            attribution[xc_id] = "val"
        else:
            attribution[xc_id] = "test"
    return attribution


def main() -> int:
    cfg = load_config()

    if not cfg.paths.clips_index.exists():
        print("clips_index.csv absent — lance d'abord : python -m src.data.preprocess")
        return 1

    with open(cfg.paths.clips_index, encoding="utf-8") as fh:
        clips = list(csv.DictReader(fh))

    # Regroupement : quels enregistrements, et combien de clips chacun
    ids_par_espece: dict[str, set[str]] = defaultdict(set)
    clips_par_id: dict[str, int] = defaultdict(int)
    for c in clips:
        ids_par_espece[c["species_slug"]].add(c["xc_id"])
        clips_par_id[c["xc_id"]] += 1

    rng = random.Random(cfg.split.seed)
    attribution: dict[str, str] = {}
    especes: dict[str, str] = {}

    for slug in sorted(ids_par_espece):
        ids = list(ids_par_espece[slug])
        attribution.update(repartir(ids, cfg.split, rng))
        for xc_id in ids:
            especes[xc_id] = slug

    chemin = cfg.paths.clips_index.parent / "split.csv"
    with open(chemin, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=SPLIT_FIELDS)
        writer.writeheader()
        for xc_id in sorted(attribution, key=int):
            writer.writerow({
                "xc_id": xc_id,
                "species_slug": especes[xc_id],
                "split": attribution[xc_id],
            })

    # ---- Vérification anti-fuite : un enregistrement ne peut être que d'un côté ----
    vus: dict[str, set[str]] = defaultdict(set)
    for c in clips:
        vus[c["xc_id"]].add(attribution[c["xc_id"]])
    fuites = [k for k, v in vus.items() if len(v) > 1]
    assert not fuites, f"FUITE : {fuites[:5]} présents dans plusieurs splits"

    # ---- Récapitulatif ----
    n_enr: dict[str, int] = defaultdict(int)
    n_clips: dict[str, int] = defaultdict(int)
    par_espece: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for xc_id, split in attribution.items():
        n_enr[split] += 1
        n_clips[split] += clips_par_id[xc_id]
        par_espece[especes[xc_id]][split] += clips_par_id[xc_id]

    total_clips = sum(n_clips.values())
    print(f"Écrit : {chemin}\n")
    print(f"{'split':<8}{'enregistr.':>12}{'clips':>10}{'part':>8}")
    for split in ("train", "val", "test"):
        part = 100 * n_clips[split] / total_clips
        print(f"{split:<8}{n_enr[split]:>12}{n_clips[split]:>10}{part:>7.1f}%")
    print(f"{'total':<8}{sum(n_enr.values()):>12}{total_clips:>10}\n")

    print(f"{'espèce':<28}{'train':>8}{'val':>8}{'test':>8}")
    for slug in sorted(par_espece):
        d = par_espece[slug]
        print(f"{slug:<28}{d['train']:>8}{d['val']:>8}{d['test']:>8}")

    print("\nAucune fuite : chaque enregistrement appartient à un seul split.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
