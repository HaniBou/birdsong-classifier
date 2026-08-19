"""Animation pédagogique de la STFT : signal brut -> fenêtre glissante -> spectrogramme.

Produit un MP4 (ou GIF sans ffmpeg) montrant, image par image :

    ┌──────────────────────────────────────────────────┐
    │  forme d'onde complète + rectangle d'analyse     │  <- le rectangle avance
    ├────────────────────────┬─────────────────────────┤
    │  contenu de la fenêtre │  spectre FFT instantané │
    │  + apodisation Hann    │  (513 bandes)           │
    ├────────────────────────┴─────────────────────────┤
    │  spectrogramme qui se construit colonne par col. │
    └──────────────────────────────────────────────────┘

Chaque sortie porte le nom de son extrait : plusieurs animations coexistent
dans runs/ sans s'écraser.

Usage :
    python -m src.data.animate_stft                              # merle noir
    python -m src.data.animate_stft --species luscinia_megarhynchos
    python -m src.data.animate_stft --species picus_viridis --index 3
    python -m src.data.animate_stft --start 12 --duration 4      # départ imposé
    python -m src.data.animate_stft --species parus_major --samples
    python -m src.data.animate_stft --species parus_major --mel

Par défaut, le départ est calé automatiquement sur le passage le plus sonore
de l'enregistrement — inutile d'animer trois secondes de silence.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Rectangle

from src.config import Config, load_config

PLANCHER_DB = -80.0     # dynamique affichée, en dB sous le maximum
DUREE_RECHERCHE = 120.0  # on ne cherche le passage sonore que dans les N 1res s


def trouver_ffmpeg() -> str | None:
    """ffmpeg du système, sinon celui livré par le paquet imageio-ffmpeg.

    `pip install imageio-ffmpeg` installe un binaire ffmpeg dans le venv :
    pas besoin de l'installer au niveau du système.
    """
    chemin = shutil.which("ffmpeg")
    if chemin:
        return chemin
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Choix de l'extrait
# ---------------------------------------------------------------------------

def choisir_source(cfg: Config, args) -> tuple[Path, str, str]:
    """Renvoie (chemin, titre lisible, étiquette pour le nom de fichier)."""
    if args.file:
        chemin = Path(args.file)
        return chemin, chemin.name, chemin.stem

    with open(cfg.paths.metadata, encoding="utf-8") as fh:
        lignes = list(csv.DictReader(fh))

    if args.species:
        lignes = [r for r in lignes if r["species_slug"] == args.species]
        if not lignes:
            raise SystemExit(f"Aucun enregistrement pour « {args.species} ».\n"
                             f"Espèces disponibles : {', '.join(cfg.class_names)}")

    ligne = lignes[args.index % len(lignes)]
    chemin = cfg.paths.raw / ligne["filename"]
    titre = f"{ligne['fr']} — XC{ligne['xc_id']}"
    etiquette = f"{ligne['species_slug']}_XC{ligne['xc_id']}"
    return chemin, titre, etiquette


def trouver_passage(y: np.ndarray, sr: int, duree: float) -> float:
    """Instant de départ de la fenêtre la plus énergique, en secondes.

    On calcule l'énergie de toutes les fenêtres candidates d'un coup, via une
    somme cumulée : l'énergie d'une fenêtre [a, b] vaut cum[b] - cum[a]. Une
    boucle Python sur des milliers de positions serait inutilement lente.
    """
    n = int(duree * sr)
    if len(y) <= n:
        return 0.0

    cumul = np.concatenate([[0.0], np.cumsum(y.astype(np.float64) ** 2)])
    debuts = np.arange(0, len(y) - n, max(1, int(0.1 * sr)))
    energies = cumul[debuts + n] - cumul[debuts]
    return float(debuts[int(np.argmax(energies))] / sr)


def charger_extrait(cfg: Config, chemin: Path, args) -> tuple[np.ndarray, float]:
    """Charge l'extrait à analyser. Renvoie (signal normalisé, instant de départ)."""
    sr = cfg.audio.sample_rate

    if args.start is not None:
        depart = args.start
    else:
        # Départ automatique : on charge un large morceau pour y chercher le
        # passage le plus sonore, puis on ne garde que celui-là.
        contexte, _ = librosa.load(chemin, sr=sr, mono=True, duration=DUREE_RECHERCHE)
        depart = trouver_passage(contexte, sr, args.duration)

    y, _ = librosa.load(chemin, sr=sr, mono=True, offset=depart, duration=args.duration)
    crete = np.max(np.abs(y))
    return ((y / crete).astype(np.float32) if crete > 0 else y), depart


# ---------------------------------------------------------------------------
# 1. L'animation principale
# ---------------------------------------------------------------------------

def animer(cfg: Config, args) -> None:
    a = cfg.audio
    sr, n_fft, hop = a.sample_rate, a.n_fft, a.hop_length

    chemin, titre, etiquette = choisir_source(cfg, args)
    y, depart = charger_extrait(cfg, chemin, args)
    duree = len(y) / sr
    print(f"Extrait : {titre}   t = {depart:.1f}s -> {depart + duree:.1f}s")

    # center=False : la trame t commence exactement à l'échantillon t*hop.
    # C'est ce qui permet de dessiner un rectangle qui correspond vraiment
    # à ce qui est analysé (avec center=True, librosa décale d'un demi-fenêtre).
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop, center=False))
    S_db = librosa.amplitude_to_db(S, ref=np.max)
    n_trames = S_db.shape[1]

    # Par défaut : une image par trame de STFT. C'est la fluidité maximale
    # possible — l'animation montre alors exactement ce que calcule la STFT,
    # sans sauter d'étape. `--frames N` permet de plafonner.
    pas = max(1, n_trames // args.frames) if args.frames else 1
    indices = list(range(0, n_trames, pas))

    # Cadence : on raisonne en vitesse relative au temps réel, pas en fps.
    # Une image d'animation couvre `pas * hop` échantillons de son ; la lire
    # en temps réel demanderait donc sr / (pas * hop) images par seconde.
    # `--speed 1.0` = vitesse réelle, `--speed 0.25` = quatre fois plus lent.
    # Cette formule garde la vitesse identique d'un extrait à l'autre, quels
    # que soient sa durée ou le nombre d'images.
    fps_temps_reel = sr / (pas * hop)
    fps = args.fps if args.fps else max(1, round(args.speed * fps_temps_reel))
    print(f"Cadence : {fps} img/s  (vitesse {fps / fps_temps_reel:.2f}× le temps réel)")

    fenetre_hann = np.hanning(n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    t_signal = np.arange(len(y)) / sr
    t_fenetre = np.arange(n_fft) / sr * 1000.0        # en millisecondes

    # ---- Mise en page ----
    fig = plt.figure(figsize=(12.5, 8.0))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.1, 1.4], hspace=0.55, wspace=0.22)
    ax_onde = fig.add_subplot(gs[0, :])
    ax_fen = fig.add_subplot(gs[1, 0])
    ax_fft = fig.add_subplot(gs[1, 1])
    ax_spec = fig.add_subplot(gs[2, :])

    # ---- Panneau 1 : forme d'onde + rectangle glissant ----
    ax_onde.plot(t_signal, y, lw=0.4, color="#3b82f6")
    ax_onde.set_xlim(0, duree)
    ax_onde.set_ylim(-1.05, 1.05)
    ax_onde.set_title(f"① Signal brut — {titre}   (t={depart:.1f}s, {sr} Hz)",
                      fontsize=10, loc="left")
    ax_onde.set_xlabel("temps (s)", fontsize=8)
    ax_onde.set_ylabel("amplitude", fontsize=8)
    rect = Rectangle((0, -1.05), n_fft / sr, 2.10,
                     facecolor="#f59e0b", alpha=0.35, edgecolor="#b45309", lw=1.5)
    ax_onde.add_patch(rect)

    # ---- Panneau 2 : contenu de la fenêtre ----
    ligne_brut, = ax_fen.plot(t_fenetre, np.zeros(n_fft), lw=0.6,
                              color="#94a3b8", label="signal brut")
    ligne_apod, = ax_fen.plot(t_fenetre, np.zeros(n_fft), lw=0.9,
                              color="#b45309", label="× fenêtre de Hann")
    ligne_hann, = ax_fen.plot(t_fenetre, fenetre_hann, lw=1.0, ls="--",
                              color="#dc2626", alpha=0.7, label="fenêtre de Hann")
    ax_fen.set_xlim(0, t_fenetre[-1])
    ax_fen.set_title(f"② Contenu de la fenêtre — {n_fft} échantillons = "
                     f"{n_fft / sr * 1000:.0f} ms", fontsize=10, loc="left")
    ax_fen.set_xlabel("temps dans la fenêtre (ms)", fontsize=8)
    ax_fen.legend(fontsize=6.5, loc="upper right", framealpha=0.9)

    # ---- Panneau 3 : spectre FFT instantané ----
    ligne_fft, = ax_fft.plot(freqs, np.full(len(freqs), PLANCHER_DB), lw=0.8, color="#7c3aed")
    ax_fft.set_xlim(0, sr / 2)
    ax_fft.set_ylim(PLANCHER_DB, 5)
    ax_fft.set_title(f"③ Spectre FFT — {len(freqs)} bandes de {sr / n_fft:.1f} Hz",
                     fontsize=10, loc="left")
    ax_fft.set_xlabel("fréquence (Hz)", fontsize=8)
    ax_fft.set_ylabel("niveau (dB)", fontsize=8)
    ax_fft.axvspan(0, a.fmin, color="#ef4444", alpha=0.10)
    ax_fft.text(a.fmin * 1.1, PLANCHER_DB + 6, f"< {a.fmin} Hz\nécarté", fontsize=6, color="#b91c1c")

    # ---- Panneau 4 : spectrogramme en construction ----
    ax_spec.imshow(S_db, origin="lower", aspect="auto", cmap="magma",
                   extent=[0, duree, 0, sr / 2], vmin=PLANCHER_DB, vmax=0)
    cache = Rectangle((0, 0), duree, sr / 2, facecolor="#0b1020", zorder=3)
    ax_spec.add_patch(cache)
    curseur = ax_spec.axvline(0, color="#f59e0b", lw=1.6, zorder=4)
    ax_spec.set_title(f"④ Spectrogramme — {S_db.shape[0]} bandes × {n_trames} trames "
                      f"(une colonne tous les {hop / sr * 1000:.0f} ms)", fontsize=10, loc="left")
    ax_spec.set_xlabel("temps (s)", fontsize=8)
    ax_spec.set_ylabel("fréquence (Hz)", fontsize=8)

    for ax in (ax_onde, ax_fen, ax_fft, ax_spec):
        ax.tick_params(labelsize=7)

    def dessiner(k: int):
        t = indices[k]
        debut = t * hop
        segment = y[debut:debut + n_fft]
        if len(segment) < n_fft:                      # sécurité en fin d'extrait
            segment = np.pad(segment, (0, n_fft - len(segment)))

        rect.set_x(debut / sr)

        ligne_brut.set_ydata(segment)
        ligne_apod.set_ydata(segment * fenetre_hann)
        # Échelle adaptative : dans les passages doux, une échelle figée sur
        # l'amplitude globale écraserait le signal en une ligne plate.
        echelle = max(float(np.max(np.abs(segment))), 0.02)
        ligne_hann.set_ydata(fenetre_hann * echelle)
        ax_fen.set_ylim(-1.25 * echelle, 1.25 * echelle)

        spectre = np.abs(np.fft.rfft(segment * fenetre_hann))
        spectre_db = 20 * np.log10(np.maximum(spectre, 1e-10) / max(spectre.max(), 1e-10))
        ligne_fft.set_ydata(np.maximum(spectre_db, PLANCHER_DB))

        fin_calculee = (t + 1) * hop / sr
        cache.set_x(fin_calculee)
        cache.set_width(max(duree - fin_calculee, 0))
        curseur.set_xdata([fin_calculee, fin_calculee])
        return rect, ligne_brut, ligne_apod, ligne_fft, cache, curseur

    anim = FuncAnimation(fig, dessiner, frames=len(indices), interval=1000 / fps, blit=False)

    cfg.paths.runs.mkdir(parents=True, exist_ok=True)
    base = cfg.paths.runs / f"stft_{etiquette}_t{depart:.0f}s"

    # MP4 si ffmpeg est disponible : ~10x plus léger qu'un GIF et réellement
    # fluide (le GIF code le délai entre images en centièmes de seconde et
    # beaucoup de visionneuses plafonnent la cadence).
    ffmpeg = trouver_ffmpeg()
    if ffmpeg:
        plt.rcParams["animation.ffmpeg_path"] = ffmpeg
        sortie = base.with_suffix(".mp4")
        anim.save(sortie, writer="ffmpeg", fps=fps, dpi=args.dpi)
    else:
        sortie = base.with_suffix(".gif")
        anim.save(sortie, writer=PillowWriter(fps=fps), dpi=min(args.dpi, 90))
        print("(GIF — pour un MP4 fluide et léger :  pip install imageio-ffmpeg)")

    # L'extrait audio, pour écouter en même temps qu'on regarde.
    wav = base.with_suffix(".wav")
    sf.write(wav, y, sr)

    print(f"Animation : {sortie}   ({len(indices)} images, "
          f"{sortie.stat().st_size / 1e6:.1f} Mo)")
    print(f"Audio     : {wav}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. Figure statique : qu'est-ce que l'échantillonnage
# ---------------------------------------------------------------------------

def figure_echantillonnage(cfg: Config, args) -> None:
    """Trois niveaux de zoom, jusqu'à voir les échantillons un par un."""
    sr = cfg.audio.sample_rate
    chemin, titre, etiquette = choisir_source(cfg, args)
    y, depart = charger_extrait(cfg, chemin, args)

    centre = int(np.argmax(np.abs(y)))
    niveaux = [
        (int(0.5 * sr), "1 seconde", False),
        (int(0.010 * sr), "20 millisecondes", False),
        (40, "80 échantillons — 2,5 ms", True),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(11, 8))
    for ax, (demi, label, points) in zip(axes, niveaux):
        i0, i1 = max(0, centre - demi), min(len(y), centre + demi)
        seg = y[i0:i1]
        t = np.arange(i0, i1) / sr * 1000.0

        if points:
            ax.plot(t, seg, lw=0.8, color="#cbd5e1", zorder=1)
            ax.vlines(t, 0, seg, color="#3b82f6", lw=1.0, zorder=2)
            ax.plot(t, seg, "o", ms=4.5, color="#1d4ed8", zorder=3)
            ax.axhline(0, color="#64748b", lw=0.6)
        else:
            ax.plot(t, seg, lw=0.6, color="#3b82f6")
            largeur = t[-1] - t[0]
            ax.axvspan(t[len(t) // 2] - largeur * 0.01, t[len(t) // 2] + largeur * 0.01,
                       color="#f59e0b", alpha=0.35)

        ax.set_title(label, fontsize=10, loc="left")
        ax.set_xlabel("temps (ms)", fontsize=8)
        ax.set_ylabel("amplitude", fontsize=8)
        ax.tick_params(labelsize=7)

    sr_lisible = f"{sr:,}".replace(",", " ")
    fig.suptitle(
        f"Échantillonnage — {titre}\n"
        f"{sr} Hz : {sr_lisible} mesures d'amplitude par seconde, "
        f"une toutes les {1e6 / sr:.1f} µs",
        fontsize=11,
    )
    fig.tight_layout()

    cfg.paths.runs.mkdir(parents=True, exist_ok=True)
    sortie = cfg.paths.runs / f"echantillonnage_{etiquette}.png"
    fig.savefig(sortie, dpi=130)
    print(f"Écrit : {sortie}   (extrait à t={depart:.1f}s)")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Figure statique : linéaire vs Mel
# ---------------------------------------------------------------------------

def figure_mel(cfg: Config, args) -> None:
    """Ce que le banc de filtres Mel fait réellement : 513 bandes -> 128."""
    a = cfg.audio
    sr = a.sample_rate
    chemin, titre, etiquette = choisir_source(cfg, args)
    y, depart = charger_extrait(cfg, chemin, args)
    duree = len(y) / sr

    S = np.abs(librosa.stft(y, n_fft=a.n_fft, hop_length=a.hop_length))
    S_db = librosa.amplitude_to_db(S, ref=np.max, top_db=a.top_db)

    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=a.n_fft, hop_length=a.hop_length,
        n_mels=a.n_mels, fmin=a.fmin, fmax=a.fmax, power=2.0,
    )
    mel_db = librosa.power_to_db(mel, ref=np.max, top_db=a.top_db)
    banc = librosa.filters.mel(sr=sr, n_fft=a.n_fft, n_mels=a.n_mels,
                               fmin=a.fmin, fmax=a.fmax)

    fig, axes = plt.subplots(3, 1, figsize=(11, 9.5))

    axes[0].imshow(S_db, origin="lower", aspect="auto", cmap="magma",
                   extent=[0, duree, 0, sr / 2], vmin=-a.top_db, vmax=0)
    axes[0].set_title(f"① Spectrogramme linéaire — {S_db.shape[0]} bandes, "
                      f"{sr / a.n_fft:.1f} Hz chacune", fontsize=10, loc="left")
    axes[0].set_ylabel("fréquence (Hz)", fontsize=8)

    # Le banc de filtres : chaque courbe est un filtre triangulaire. Ils sont
    # serrés en bas du spectre et larges en haut — c'est toute l'idée du Mel.
    freqs = np.fft.rfftfreq(a.n_fft, d=1.0 / sr)
    for i in range(0, a.n_mels, 4):
        axes[1].plot(freqs, banc[i], lw=0.7)
    axes[1].set_xlim(0, sr / 2)
    axes[1].set_title(f"② Banc de filtres Mel — {a.n_mels} filtres triangulaires "
                      f"(1 sur 4 affiché) entre {a.fmin} et {a.fmax} Hz",
                      fontsize=10, loc="left")
    axes[1].set_xlabel("fréquence (Hz)", fontsize=8)
    axes[1].set_ylabel("poids", fontsize=8)

    axes[2].imshow(mel_db, origin="lower", aspect="auto", cmap="magma",
                   extent=[0, duree, 0, a.n_mels], vmin=-a.top_db, vmax=0)
    axes[2].set_title("③ Spectrogramme Mel — "
                      f"{a.n_mels} bandes (ce que voit le réseau)", fontsize=10, loc="left")
    axes[2].set_xlabel("temps (s)", fontsize=8)
    axes[2].set_ylabel("bande Mel", fontsize=8)

    for ax in axes:
        ax.tick_params(labelsize=7)

    fig.suptitle(f"Du linéaire au Mel — {titre}", fontsize=11)
    fig.tight_layout()

    cfg.paths.runs.mkdir(parents=True, exist_ok=True)
    sortie = cfg.paths.runs / f"lineaire_vs_mel_{etiquette}.png"
    fig.savefig(sortie, dpi=130)
    print(f"Écrit : {sortie}   (extrait à t={depart:.1f}s)")
    plt.close(fig)


def main() -> int:
    p = argparse.ArgumentParser(description="Animations pédagogiques de la STFT")
    p.add_argument("--file", help="fichier audio précis")
    p.add_argument("--species", metavar="SLUG",
                   help="espèce à illustrer, ex. luscinia_megarhynchos")
    p.add_argument("--index", type=int, default=0,
                   help="quel enregistrement de l'espèce (0 = le premier)")
    p.add_argument("--start", type=float, default=None,
                   help="début de l'extrait (s) ; par défaut : passage le plus sonore")
    p.add_argument("--duration", type=float, default=3.0, help="durée de l'extrait (s)")
    p.add_argument("--frames", type=int, default=None,
                   help="plafonne le nombre d'images (défaut : une par trame STFT)")
    p.add_argument("--speed", type=float, default=0.4,
                   help="vitesse de lecture vs temps reel (1.0 = reel, 0.25 = 4x plus lent)")
    p.add_argument("--fps", type=int, default=None,
                   help="force la cadence en images/s et ignore --speed")
    p.add_argument("--dpi", type=int, default=110)
    p.add_argument("--samples", action="store_true", help="figure statique : échantillonnage")
    p.add_argument("--mel", action="store_true", help="figure statique : linéaire vs Mel")
    args = p.parse_args()

    cfg = load_config()
    if args.samples:
        figure_echantillonnage(cfg, args)
    elif args.mel:
        figure_mel(cfg, args)
    else:
        animer(cfg, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
