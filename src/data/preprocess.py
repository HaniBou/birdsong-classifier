"""Prétraitement audio : fichier brut -> clips -> spectrogrammes log-Mel.

Chaîne complète de l'étape 2 :

    fichier .wav/.mp3
        | load_audio()          décoder, mono, rééchantillonner
    signal 1D
        | iter_clips()          fenêtres glissantes de 5 s
    clips de 160 000 échantillons
        | keep_loud_clips()     rejeter les clips silencieux
        | log_mel_spectrogram() STFT -> Mel -> dB
        | normalize()           centrer / réduire
    matrices 128 x 313  ->  cache .npy

Usage :
    python -m src.data.preprocess              # traite tout (reprenable)
    python -m src.data.preprocess --limit 5    # essai sur 5 fichiers
    python -m src.data.preprocess --force      # recalcule même si en cache
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Iterator

import librosa
import numpy as np
from tqdm import tqdm

from src.config import AudioConfig, load_config

# Colonnes de clips_index.csv : le lien clip -> enregistrement source, qui
# permettra un split train/val/test sans fuite de données.
INDEX_FIELDS = ["cache_file", "clip_idx", "species_slug", "xc_id"]


def load_audio(path: str | Path, sample_rate: int) -> np.ndarray:
    """Décode un fichier audio en signal mono rééchantillonné.

    Returns:
        np.ndarray 1D, float32, valeurs dans [-1, 1]
    """
    # librosa.load renvoie un tuple (signal, fréquence) : on déballe et on ne
    # garde que le signal — la fréquence, on la connaît déjà, c'est celle
    # qu'on vient d'imposer.
    signal, _ = librosa.load(path, sr=sample_rate, mono=True)
    return signal.astype(np.float32)


def iter_clips(
    signal: np.ndarray,
    clip_samples: int,
    hop_samples: int,
    min_fill: float = 0.5,
) -> Iterator[np.ndarray]:
    """Découpe un signal en fenêtres de longueur fixe qui se recouvrent.

    Tous les clips émis font exactement clip_samples échantillons : le réseau
    exige une taille d'entrée constante. Le dernier morceau, presque toujours
    incomplet, est complété par des zéros s'il contient au moins min_fill de
    signal réel, sinon il est abandonné.
    """
    n = len(signal)
    min_samples = int(clip_samples * min_fill)

    # Un signal plus court que le seuil ne produit rien du tout.
    if n < min_samples:
        return

    start = 0
    while start < n:
        chunk = signal[start:start + clip_samples]

        if len(chunk) == clip_samples:
            yield chunk
        elif len(chunk) >= min_samples:
            # Complété par du silence. On ne rééchantillonne pas pour remplir :
            # étirer le signal décalerait toutes les fréquences.
            yield np.pad(chunk, (0, clip_samples - len(chunk)))
            return          # ce morceau touchait la fin du signal
        else:
            return          # reste trop court : abandonné

        start += hop_samples


def keep_loud_clips(clips: list[np.ndarray], min_energy_ratio: float) -> list[np.ndarray]:
    """Écarte les clips quasi silencieux.

    Le seuil est relatif au niveau sonore de l'enregistrement lui-même : un
    XC enregistré de loin, au gain faible, ne doit pas être rejeté en bloc.
    On prend le 90e centile plutôt que le maximum comme référence, pour ne
    pas caler l'échelle sur un unique claquement parasite.
    """
    if not clips:
        return []

    rms = np.array([float(np.sqrt(np.mean(c ** 2))) for c in clips])
    reference = float(np.percentile(rms, 90))
    if reference <= 0:
        return []

    return [c for c, r in zip(clips, rms) if r >= min_energy_ratio * reference]


def log_mel_spectrogram(clip: np.ndarray, a: AudioConfig) -> np.ndarray:
    """Transforme un clip en spectrogramme log-Mel de forme (n_mels, n_frames).

    Deux opérations enchaînées :
      1. melspectrogram : STFT (fenêtres de n_fft, pas de hop_length) puis
         projection des bandes linéaires sur l'échelle Mel
      2. power_to_db : passage en décibels, c'est-à-dire en échelle log
    """
    mel = librosa.feature.melspectrogram(
        y=clip,
        sr=a.sample_rate,
        n_fft=a.n_fft,
        hop_length=a.hop_length,
        n_mels=a.n_mels,
        fmin=a.fmin,
        fmax=a.fmax,
        power=2.0,          # 2.0 = énergie (amplitude au carré), la convention
    )
    # ref=np.max : le point le plus fort du clip devient 0 dB, le reste est
    # négatif. L'échelle devient relative au clip, donc indépendante de la
    # distance à l'oiseau et du gain du micro.
    log_mel = librosa.power_to_db(mel, ref=np.max, top_db=a.top_db)
    return log_mel.astype(np.float32)


def normalize(spec: np.ndarray) -> np.ndarray:
    """Centre et réduit un spectrogramme (moyenne 0, écart-type 1).

    Les réseaux convergent nettement mieux sur des entrées centrées réduites.
    La normalisation est faite par clip : le modèle apprend des motifs de
    forme, pas des niveaux sonores absolus.
    """
    mean = spec.mean()
    std = spec.std()
    # L'epsilon évite la division par zéro sur un clip parfaitement uniforme.
    return (spec - mean) / (std + 1e-6)


def process_recording(path: Path, a: AudioConfig) -> np.ndarray:
    """Chaîne complète pour un fichier : renvoie un tableau (n_clips, n_mels, n_frames)."""
    signal = load_audio(path, a.sample_rate)
    clips = list(iter_clips(signal, a.clip_samples, a.clip_hop_samples))
    clips = keep_loud_clips(clips, a.min_energy_ratio)

    if not clips:
        return np.empty((0, a.n_mels, a.n_frames), dtype=np.float32)

    return np.stack([normalize(log_mel_spectrogram(c, a)) for c in clips])


def main() -> int:
    parser = argparse.ArgumentParser(description="Prétraitement audio -> spectrogrammes")
    parser.add_argument("--limit", type=int, help="ne traiter que N fichiers (essai)")
    parser.add_argument("--force", action="store_true", help="recalculer même si déjà en cache")
    args = parser.parse_args()

    cfg = load_config()
    a = cfg.audio

    with open(cfg.paths.metadata, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if args.limit:
        rows = rows[:args.limit]

    index: list[dict] = []
    n_skipped_files = 0

    for row in tqdm(rows, desc="Spectrogrammes", unit="fichier"):
        src = cfg.paths.raw / row["filename"]
        # Un .npy par enregistrement source, contenant tous ses clips :
        # 1300 gros fichiers plutôt que 26 000 petits. Sous Windows, la
        # différence à la lecture est considérable.
        dst = cfg.paths.cache / row["species_slug"] / f"XC{row['xc_id']}.npy"

        if dst.exists() and not args.force:
            specs = np.load(dst, mmap_mode="r")   # mmap : on ne lit que l'en-tête
        else:
            if not src.exists():
                n_skipped_files += 1
                continue
            try:
                specs = process_recording(src, a)
            except Exception as exc:                      # fichier corrompu, codec absent...
                tqdm.write(f"  ! {row['filename']} : {type(exc).__name__} {exc}")
                n_skipped_files += 1
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            np.save(dst, specs)

        rel = str(dst.relative_to(cfg.paths.cache)).replace("\\", "/")
        for i in range(len(specs)):
            index.append({
                "cache_file": rel,
                "clip_idx": i,
                "species_slug": row["species_slug"],
                "xc_id": row["xc_id"],
            })

    with open(cfg.paths.clips_index, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=INDEX_FIELDS)
        writer.writeheader()
        writer.writerows(index)

    # ---- Récapitulatif ----
    per_species: dict[str, int] = {}
    for r in index:
        per_species[r["species_slug"]] = per_species.get(r["species_slug"], 0) + 1

    print(f"\n{len(index)} clips depuis {len(rows) - n_skipped_files} enregistrements")
    if n_skipped_files:
        print(f"{n_skipped_files} fichiers ignorés (illisibles ou absents)")
    print(f"Forme d'un spectrogramme : ({a.n_mels}, {a.n_frames})")
    print(f"Index écrit : {cfg.paths.clips_index}\n")

    for slug in sorted(per_species, key=lambda s: per_species[s]):
        print(f"  {slug:28s} {per_species[slug]:6d}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
