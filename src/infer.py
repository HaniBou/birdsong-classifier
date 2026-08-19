"""Inférence : d'un fichier ou du micro vers une prédiction d'espèce (étape 7).

Usage :
    python -m src.infer --file enregistrement.wav
    python -m src.infer --mic 10                 # 10 s depuis le micro
    python -m src.infer --mic 10 --loop          # écoute en continu (Ctrl+C)
    python -m src.infer --list-devices

Le prétraitement doit être identique à celui de l'entraînement, d'où les
imports depuis src.data.preprocess et les paramètres audio relus depuis le
checkpoint plutôt que depuis config.yaml. Un n_fft ou un fmin qui diverge ne
lève aucune erreur, il dégrade juste les prédictions.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import librosa
import numpy as np
import torch

from src.config import AudioConfig, Config, load_config
from src.data.preprocess import log_mel_spectrogram, normalize
from src.evaluate import dernier_checkpoint
from src.models.model import creer_modele


def charger(cfg: Config, chemin: Path, device):
    """Charge le modèle ET les paramètres audio qui vont avec."""
    ckpt = torch.load(chemin, map_location=device, weights_only=False)
    audio = AudioConfig(**ckpt["audio"])
    noms = ckpt["class_names"]

    modele = creer_modele(cfg, n_classes=len(noms), architecture=ckpt["architecture"])
    modele.load_state_dict(ckpt["model_state"])
    return modele.to(device).eval(), audio, noms, ckpt


@torch.no_grad()
def analyser(signal: np.ndarray, modele, audio: AudioConfig, cfg: Config, device):
    """Découpe le signal en fenêtres et prédit sur chacune.

    Renvoie une liste de dicts : {t, statut, espece, confiance, top3}
    """
    inf = cfg.inference
    taille = audio.clip_samples
    avance = int(inf.hop_s * audio.sample_rate)

    fenetres, temps, resultats = [], [], []

    depart = 0
    while depart < max(len(signal) - taille + avance, 1):
        morceau = signal[depart:depart + taille]
        if len(morceau) < taille:
            morceau = np.pad(morceau, (0, taille - len(morceau)))

        t = depart / audio.sample_rate
        rms = float(np.sqrt(np.mean(morceau ** 2)))

        # Portail d'énergie : seuil absolu. Contrairement au prétraitement, on
        # n'a pas d'enregistrement complet auquel comparer — en flux continu,
        # il n'existe pas de "niveau du fichier".
        if rms < inf.rms_threshold:
            resultats.append({"t": t, "statut": "silence", "rms": rms})
        else:
            fenetres.append(normalize(log_mel_spectrogram(morceau, audio)))
            temps.append(t)
            resultats.append({"t": t, "statut": "a_predire", "rms": rms})

        depart += avance

    if fenetres:
        # Un seul passage pour toutes les fenêtres : bien plus rapide que
        # d'appeler le réseau une fois par fenêtre.
        x = torch.from_numpy(np.stack(fenetres)).unsqueeze(1).to(device)
        probas = modele(x).softmax(1).cpu().numpy()

        it = iter(zip(temps, probas))
        for r in resultats:
            if r["statut"] != "a_predire":
                continue
            _, p = next(it)
            ordre = np.argsort(-p)[:3]
            r["top3"] = [(int(i), float(p[i])) for i in ordre]
            r["indice"] = int(ordre[0])
            r["confiance"] = float(p[ordre[0]])
            # Sous le seuil, on refuse de trancher plutôt que de forcer une
            # des 22 espèces. Voir la note sur la classe "background" plus bas.
            r["statut"] = "detecte" if r["confiance"] >= inf.confidence_threshold \
                else "indetermine"

    return resultats


def afficher(resultats: list[dict], noms: list[str], cfg: Config) -> None:
    fr = {slug: cfg.species_by_slug(slug).fr for slug in noms}

    print(f"\n{'temps':>8}   {'résultat':<28} {'conf.':>6}")
    print("-" * 50)
    for r in resultats:
        if r["statut"] == "silence":
            print(f"{r['t']:>7.1f}s   {'— silence —':<28}")
        elif r["statut"] == "indetermine":
            i, c = r["top3"][0]
            print(f"{r['t']:>7.1f}s   {'indéterminé':<28} {'':>6}"
                  f"   (meilleur : {fr[noms[i]]} {c * 100:.0f}%)")
        else:
            print(f"{r['t']:>7.1f}s   {fr[noms[r['indice']]]:<28} {r['confiance'] * 100:>5.0f}%")

    # ---- Synthèse : vote des fenêtres détectées ----
    detectees = [r for r in resultats if r["statut"] == "detecte"]
    print("-" * 50)
    if not detectees:
        print("Aucun oiseau identifié avec assez de certitude.")
        return

    cumul: dict[int, list[float]] = {}
    for r in detectees:
        cumul.setdefault(r["indice"], []).append(r["confiance"])

    print(f"\nSynthèse ({len(detectees)}/{len(resultats)} fenêtres exploitables) :")
    for indice, confs in sorted(cumul.items(), key=lambda kv: -len(kv[1])):
        print(f"  {fr[noms[indice]]:<28} {len(confs):>3} fenêtres, "
              f"confiance moyenne {np.mean(confs) * 100:.0f}%")


def vumetre(secondes: float, device=None) -> None:
    """Affiche le niveau d'entrée en direct, pour régler le micro.

    Aucun modèle, aucun spectrogramme : juste le niveau brut. Quand une
    capture ne marche pas, il faut d'abord vérifier qu'il y a du signal —
    avant de chercher plus loin dans la chaîne.
    """
    try:
        import sounddevice as sd
    except ImportError:
        raise SystemExit("Module manquant :  pip install sounddevice")

    cible = device if device is not None else sd.default.device[0]
    info = sd.query_devices(cible, "input")
    sr = int(info["default_samplerate"])
    canaux = max(1, min(2, int(info["max_input_channels"])))

    print(f"Micro : {info['name'].strip()}  —  {sr} Hz")
    print("Parle ou fais du bruit. Ctrl+C pour arrêter.\n")

    bloc = int(sr * 0.2)          # une mesure toutes les 200 ms
    n_blocs = int(secondes / 0.2)

    with sd.InputStream(samplerate=sr, channels=canaux, dtype="float32",
                        device=cible, blocksize=bloc) as flux:
        for _ in range(n_blocs):
            donnees, _debordement = flux.read(bloc)
            crete = float(np.max(np.abs(donnees))) if donnees.size else 0.0
            # Échelle logarithmique : l'oreille et les niveaux audio sont
            # logarithmiques, une barre linéaire ne montrerait presque rien.
            db = 20 * np.log10(max(crete, 1e-9))
            barres = int(np.clip((db + 60) / 60 * 40, 0, 40))
            etat = "OK" if crete > 0.02 else ("faible" if crete > 1e-3 else "MUET")
            print(f"  [{'#' * barres:<40}] {db:>6.1f} dB  crête {crete:.5f}  {etat}")


def capturer_micro(secondes: float, sample_rate: int, device=None) -> np.ndarray:
    """Capture depuis le micro AU débit natif du périphérique, puis rééchantillonne.

    On ne demande jamais 32 000 Hz directement à la carte son : beaucoup de
    pilotes Windows (MME surtout) ne gèrent pas ce débit et renvoient alors un
    flux de zéros au lieu de lever une erreur. On capture donc à la fréquence
    que le périphérique annonce, puis on convertit — comme pour les fichiers.
    """
    try:
        import sounddevice as sd
    except ImportError:
        raise SystemExit("Module manquant :  pip install sounddevice")

    cible = device if device is not None else sd.default.device[0]
    info = sd.query_devices(cible, "input")
    sr_natif = int(info["default_samplerate"])
    canaux = max(1, min(2, int(info["max_input_channels"])))

    print(f"Micro : {info['name'].strip()}  —  {sr_natif} Hz, {canaux} canal/aux")
    print(f"Enregistrement de {secondes:.0f} s...")

    audio = sd.rec(int(secondes * sr_natif), samplerate=sr_natif,
                   channels=canaux, dtype="float32", device=cible)
    sd.wait()

    audio = audio.mean(axis=1) if audio.ndim > 1 else audio.flatten()
    if sr_natif != sample_rate:
        audio = librosa.resample(audio, orig_sr=sr_natif, target_sr=sample_rate)
    return audio.astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser(description="Inférence sur fichier ou micro")
    ap.add_argument("--file", help="fichier audio à analyser")
    ap.add_argument("--mic", type=float, metavar="SECONDES",
                    help="capturer N secondes depuis le micro")
    ap.add_argument("--loop", action="store_true",
                    help="avec --mic : écoute en continu (Ctrl+C pour arrêter)")
    ap.add_argument("--checkpoint", help="chemin d'un meilleur.pt")
    ap.add_argument("--threshold", type=float, help="seuil de confiance")
    ap.add_argument("--rms", type=float, help="seuil d'énergie (silence)")
    ap.add_argument("--device", type=int, metavar="N",
                    help="indice du périphérique d'entrée (voir --list-devices)")
    ap.add_argument("--level", type=float, metavar="SECONDES",
                    help="vumètre : affiche le niveau d'entrée, sans prédiction")
    ap.add_argument("--list-devices", action="store_true")
    args = ap.parse_args()

    if args.list_devices:
        import sounddevice as sd
        print(sd.query_devices())
        return 0

    if args.level:
        try:
            vumetre(args.level, args.device)
        except KeyboardInterrupt:
            print("\nArrêt.")
        return 0

    if not args.file and not args.mic:
        ap.error("précise --file CHEMIN, --mic SECONDES ou --level SECONDES")

    cfg = load_config()
    if args.threshold is not None:
        cfg.inference.confidence_threshold = args.threshold
    if args.rms is not None:
        cfg.inference.rms_threshold = args.rms

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    chemin = Path(args.checkpoint) if args.checkpoint else dernier_checkpoint(cfg)
    modele, audio, noms, ckpt = charger(cfg, chemin, device)

    print(f"Modèle  : {chemin.parent.name}  (epoch {ckpt['epoch']}, "
          f"F1 val {ckpt['val_f1']:.3f})")
    print(f"Calcul  : {device}   |   {len(noms)} espèces")
    print(f"Seuils  : confiance {cfg.inference.confidence_threshold:.2f}, "
          f"RMS {cfg.inference.rms_threshold}")

    if args.file:
        signal, _ = librosa.load(args.file, sr=audio.sample_rate, mono=True)
        print(f"Fichier : {args.file}  ({len(signal) / audio.sample_rate:.1f} s)")
        afficher(analyser(signal, modele, audio, cfg, device), noms, cfg)
        return 0

    # ---- Micro ----
    try:
        while True:
            signal = capturer_micro(args.mic, audio.sample_rate, args.device)
            crete = float(np.max(np.abs(signal)))
            rms = float(np.sqrt(np.mean(signal ** 2)))
            print(f"Niveau : crête {crete:.4f}   RMS {rms:.4f}")

            if crete < 1e-3:
                print(
                    "\n/!\\ Aucun signal exploitable — le micro est muet ou coupé.\n"
                    "  1. Touche de coupure micro du clavier (F4 ou Fn+F4 sur Lenovo\n"
                    "     Legion, LED allumée = coupé)\n"
                    "  2. Paramètres > Système > Son > Entrée : volume d'entrée à 100\n"
                    "  3. Paramètres > Confidentialité et sécurité > Microphone :\n"
                    "     « Accès au micro » ET « Laisser les applications de bureau\n"
                    "     accéder à votre micro » -> activés\n"
                    "  4. Autre pilote :  python -m src.infer --mic 10 --device 9\n"
                    "\n  Pour régler en direct :  python -m src.infer --level 15\n"
                )
            elif crete < 0.02:
                print("  /!\\ Signal faible — monte le volume d'entrée du micro.")
            afficher(analyser(signal, modele, audio, cfg, device), noms, cfg)
            if not args.loop:
                break
            print("\n" + "=" * 50)
    except KeyboardInterrupt:
        print("\nArrêt.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
