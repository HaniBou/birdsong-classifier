"""Serveur d'inférence : interface web, fichier ou micro.

    python -m src.webapp.server     ->  http://127.0.0.1:8000

Le navigateur capture et affiche, le serveur fait le traitement du signal.
Charger modele.onnx côté client aurait obligé à réécrire le mel-spectrogramme
en JS — exactement la divergence contre laquelle src/infer.py met en garde.
"""

from __future__ import annotations

import base64
import copy
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

import librosa
import numpy as np
import torch
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.config import PROJECT_ROOT, load_config
from src.data.preprocess import log_mel_spectrogram
from src.evaluate import dernier_checkpoint
from src.infer import analyser, charger

WEB_DIR = PROJECT_ROOT / "web"

# Modèle chargé une fois au démarrage, pas à chaque requête.
ETAT: dict = {}


@asynccontextmanager
async def cycle_de_vie(app: FastAPI):
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    chemin = dernier_checkpoint(cfg)
    modele, audio, noms, ckpt = charger(cfg, chemin, device)

    ETAT.update(cfg=cfg, device=device, modele=modele, audio=audio,
                noms=noms, ckpt=ckpt, chemin=chemin)

    print(f"\n  Modèle : {chemin.parent.name}  (epoch {ckpt['epoch']}, "
          f"F1 val {ckpt['val_f1']:.3f})")
    print(f"  Calcul : {device}   |   {len(noms)} espèces")
    print("  Interface : http://127.0.0.1:8000\n")
    yield
    ETAT.clear()


app = FastAPI(title="Birdsong classifier", lifespan=cycle_de_vie)


def mel_pour_affichage(signal: np.ndarray, audio, largeur_max: int = 1400) -> dict:
    """Log-Mel du signal entier, réduit et quantifié pour le canvas."""
    mel = log_mel_spectrogram(signal, audio)

    # Réduction par maximum : moyenner ferait disparaître les notes brèves
    # dans le plancher de bruit environnant.
    if mel.shape[1] > largeur_max:
        facteur = int(np.ceil(mel.shape[1] / largeur_max))
        reste = (-mel.shape[1]) % facteur
        if reste:
            mel = np.pad(mel, ((0, 0), (0, reste)), constant_values=float(mel.min()))
        mel = mel.reshape(mel.shape[0], -1, facteur).max(axis=2)

    # dB dans [-top_db, 0] -> octet. 175 ko en base64 contre 700 ko de JSON.
    octets = np.clip((mel + audio.top_db) / audio.top_db * 255, 0, 255).astype(np.uint8)

    return {
        "n_mels": int(octets.shape[0]),
        "n_frames": int(octets.shape[1]),
        "fmin": audio.fmin,
        "fmax": audio.fmax,
        "donnees": base64.b64encode(octets.tobytes()).decode("ascii"),
    }


def analyser_par_tranches(signal, modele, audio, cfg, device, fenetres_max=64):
    """analyser() par tranches, pour borner la mémoire GPU.

    analyser() empile toutes les fenêtres en un seul lot : sans risque en ligne
    de commande, mais un fichier de dix minutes à 0,5 s d'avance en fait 1200.
    Chaque tranche avance d'un multiple exact de `avance`, donc les positions
    de fenêtres restent celles d'un appel unique.
    """
    avance = int(cfg.inference.hop_s * audio.sample_rate)
    taille = audio.clip_samples
    pas = fenetres_max * avance

    resultats, depart = [], 0
    while depart < len(signal):
        # Prolongée de (taille - avance) pour que la dernière fenêtre de la
        # tranche soit complète plutôt que complétée par des zéros.
        tranche = signal[depart:depart + pas + taille - avance]
        decalage = depart / audio.sample_rate

        for r in analyser(tranche, modele, audio, cfg, device):
            r["t"] += decalage
            resultats.append(r)

        depart += pas

    return resultats


def habiller(resultats: list[dict], noms: list[str], cfg) -> list[dict]:
    """Indices de classe -> noms français, plus la marge top1 - top2."""
    fr = {slug: cfg.species_by_slug(slug).fr for slug in noms}
    sortie = []

    for r in resultats:
        item = {"t": round(r["t"], 2), "statut": r["statut"], "rms": round(r["rms"], 5)}

        if "top3" in r:
            item["top3"] = [
                {"slug": noms[i], "fr": fr[noms[i]], "p": round(p, 4)}
                for i, p in r["top3"]
            ]
            item["confiance"] = round(r["confiance"], 4)
            # La marge dit mieux le doute que la confiance seule : 0.55/0.05
            # est un choix net, 0.55/0.42 un pile ou face.
            item["marge"] = round(r["top3"][0][1] - r["top3"][1][1], 4)

        sortie.append(item)

    return sortie


def synthetiser(fenetres: list[dict]) -> list[dict]:
    """Vote des fenêtres détectées, trié par nombre avant confiance."""
    cumul: dict[str, list[float]] = {}
    noms_fr: dict[str, str] = {}

    for f in fenetres:
        if f["statut"] == "detecte":
            tete = f["top3"][0]
            cumul.setdefault(tete["slug"], []).append(f["confiance"])
            noms_fr[tete["slug"]] = tete["fr"]

    return [
        {
            "slug": slug,
            "fr": noms_fr[slug],
            "fenetres": len(confs),
            "confiance": round(float(np.mean(confs)), 4),
            "confiance_max": round(float(np.max(confs)), 4),
        }
        for slug, confs in sorted(cumul.items(), key=lambda kv: (-len(kv[1]), -max(kv[1])))
    ]


@app.get("/api/info")
def info():
    cfg, audio, ckpt = ETAT["cfg"], ETAT["audio"], ETAT["ckpt"]
    return {
        "modele": {
            "run": ETAT["chemin"].parent.name,
            "architecture": ckpt["architecture"],
            "epoch": ckpt["epoch"],
            "f1_val": round(float(ckpt["val_f1"]), 3),
            "device": str(ETAT["device"]),
        },
        "audio": {
            "sample_rate": audio.sample_rate,
            "clip_duration_s": audio.clip_duration_s,
            "n_mels": audio.n_mels,
            "fmin": audio.fmin,
            "fmax": audio.fmax,
        },
        "seuils": {
            "confiance": cfg.inference.confidence_threshold,
            "rms": cfg.inference.rms_threshold,
            "hop_s": cfg.inference.hop_s,
        },
        "especes": [
            {"slug": s, "fr": cfg.species_by_slug(s).fr,
             "latin": cfg.species_by_slug(s).scientific}
            for s in ETAT["noms"]
        ],
    }


@app.post("/api/analyse")
async def analyse(
    fichier: UploadFile = File(...),
    seuil_confiance: float | None = Form(None),
    seuil_rms: float | None = Form(None),
    hop_s: float | None = Form(None),
):
    audio = ETAT["audio"]

    # Copie : deux onglets ouverts ne doivent pas se marcher dessus.
    cfg = copy.copy(ETAT["cfg"])
    cfg.inference = copy.copy(cfg.inference)
    if seuil_confiance is not None:
        cfg.inference.confidence_threshold = float(seuil_confiance)
    if seuil_rms is not None:
        cfg.inference.rms_threshold = float(seuil_rms)
    if hop_s is not None:
        cfg.inference.hop_s = max(0.25, float(hop_s))

    brut = await fichier.read()
    if not brut:
        return JSONResponse({"erreur": "Fichier vide."}, status_code=400)

    # audioread veut un chemin réel pour la plupart des formats.
    suffixe = Path(fichier.filename or "son.wav").suffix or ".wav"
    tmp = tempfile.NamedTemporaryFile(suffix=suffixe, delete=False)
    try:
        tmp.write(brut)
        tmp.close()
        try:
            signal, _ = librosa.load(tmp.name, sr=audio.sample_rate, mono=True)
        except Exception as exc:
            return JSONResponse(
                {"erreur": f"Format audio illisible ({type(exc).__name__}). "
                           f"Essaie un .wav, .mp3, .flac ou .ogg."},
                status_code=400)
    finally:
        Path(tmp.name).unlink(missing_ok=True)

    if signal.size == 0:
        return JSONResponse({"erreur": "Le fichier ne contient aucun son."},
                            status_code=400)

    try:
        resultats = analyser_par_tranches(signal, ETAT["modele"], audio, cfg,
                                          ETAT["device"])
    except (RuntimeError, MemoryError) as exc:
        return JSONResponse(
            {"erreur": f"Le calcul a échoué ({type(exc).__name__}). "
                       f"Essaie une avance entre fenêtres plus grande, ou un "
                       f"extrait plus court."},
            status_code=500)

    fenetres = habiller(resultats, ETAT["noms"], cfg)

    crete = float(np.max(np.abs(signal)))
    rms = float(np.sqrt(np.mean(signal ** 2)))

    return {
        "nom": fichier.filename,
        "duree": round(len(signal) / audio.sample_rate, 2),
        "sample_rate": audio.sample_rate,
        "niveau": {
            "crete": round(crete, 5),
            "rms": round(rms, 5),
            "db": round(20 * float(np.log10(max(crete, 1e-9))), 1),
        },
        "seuils": {
            "confiance": cfg.inference.confidence_threshold,
            "rms": cfg.inference.rms_threshold,
            "hop_s": cfg.inference.hop_s,
        },
        "fenetres": fenetres,
        "synthese": synthetiser(fenetres),
        "mel": mel_pour_affichage(signal, audio),
    }


@app.get("/")
def page():
    return FileResponse(WEB_DIR / "index.html")


# Monté en dernier : les routes déclarées au-dessus gardent la priorité.
app.mount("/", StaticFiles(directory=WEB_DIR), name="web")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
