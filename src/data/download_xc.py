"""Téléchargement des enregistrements depuis Xeno-canto (API v3).

Usage :
    python -m src.data.download_xc --probe          # 1 requête de test, rien téléchargé
    python -m src.data.download_xc --dry-run        # interroge tout, ne télécharge rien
    python -m src.data.download_xc                  # téléchargement complet
    python -m src.data.download_xc --species turdus_merula

Le script est *reprenable* : un fichier déjà présent sur le disque n'est pas
retéléchargé. On peut donc l'interrompre (Ctrl+C) et le relancer.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import requests

from src.config import Species, get_xc_api_key, load_config

API_URL = "https://xeno-canto.org/api/3/recordings"

# Échelle de qualité Xeno-canto, de la meilleure à la pire.
QUALITY_ORDER = ["A", "B", "C", "D", "E"]

# Xeno-canto ne sert pas que du mp3 : on trouve aussi du wav, du flac, de l'ogg.
AUDIO_EXTENSIONS = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aif", ".aiff"}

# Colonnes conservées dans metadata.csv. `rec` et `lic` sont gardés pour
# respecter les licences Creative Commons : créditer les enregistreurs.
METADATA_FIELDS = [
    "xc_id", "species_slug", "scientific", "fr", "filename",
    "quality", "length_s", "type", "country", "location",
    "recordist", "license", "url",
]


def parse_length(value: str) -> float:
    """Convertit la durée Xeno-canto ('1:23' ou '0:42') en secondes."""
    try:
        parts = [int(p) for p in str(value).split(":")]
    except ValueError:
        return 0.0
    seconds = 0
    for p in parts:              # gère mm:ss et hh:mm:ss
        seconds = seconds * 60 + p
    return float(seconds)


def source_extension(rec: dict) -> str:
    """Extension réelle du fichier source, déduite de `file-name`.

    Nommer un .wav « .mp3 » ferait échouer le décodage à l'étape suivante —
    ou, plus vicieux, le ferait réussir de travers selon le backend audio.
    """
    ext = Path(rec.get("file-name", "")).suffix.lower()
    return ext if ext in AUDIO_EXTENSIONS else ".mp3"


def build_query(species: Species, xc_cfg) -> str:
    """Construit la chaîne de recherche avec les tags de l'API v3.

    En v3 chaque critère est un tag `clé:valeur` ; les termes libres ne sont
    plus acceptés. On filtre large côté serveur puis finement côté client.
    """
    tags = [
        f"gen:{species.gen}",
        f"sp:{species.sp}",
        "grp:birds",
        f"len:{xc_cfg.min_length_s}-{xc_cfg.max_length_s}",
    ]
    if xc_cfg.vocalization_type:
        tags.append(f"type:{xc_cfg.vocalization_type}")
    if xc_cfg.area:
        tags.append(f"area:{xc_cfg.area}")
    return " ".join(tags)


def fetch_page(query: str, key: str, page: int = 1) -> dict:
    """Une requête à l'API, avec des messages d'erreur exploitables."""
    resp = requests.get(
        API_URL,
        params={"query": query, "key": key, "page": page},
        timeout=30,
    )
    if resp.status_code in (401, 403):
        raise RuntimeError(
            f"HTTP {resp.status_code} — clé d'API refusée. Vérifie XC_API_KEY "
            f"et que ton email Xeno-canto est bien validé.\n{resp.text[:300]}"
        )
    resp.raise_for_status()

    try:
        data = resp.json()
    except json.JSONDecodeError:
        raise RuntimeError(f"Réponse non-JSON de l'API :\n{resp.text[:500]}")

    if "error" in data:
        raise RuntimeError(f"Erreur API : {data.get('message', data['error'])}")
    return data


def keep_recording(rec: dict, xc_cfg) -> bool:
    """Filtrage côté client : qualité et durée.

    On ne fait pas confiance aveuglément au filtrage serveur — c'est aussi
    une protection si la syntaxe des tags évolue à nouveau.
    """
    max_idx = QUALITY_ORDER.index(xc_cfg.min_quality)
    quality = (rec.get("q") or "").upper()
    if quality not in QUALITY_ORDER or QUALITY_ORDER.index(quality) > max_idx:
        return False

    length = parse_length(rec.get("length", "0:00"))
    if not (xc_cfg.min_length_s <= length <= xc_cfg.max_length_s):
        return False

    return bool(rec.get("file"))


def download_file(url: str, dest: Path, key: str) -> bool:
    """Télécharge un fichier audio. Renvoie False en cas d'échec non fatal."""
    # Depuis octobre 2025, le téléchargement des fichiers exige aussi la clé.
    if "key=" not in url:
        url = f"{url}{'&' if '?' in url else '?'}key={key}"

    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with requests.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(tmp, "wb") as fh:
                for chunk in r.iter_content(chunk_size=1 << 16):
                    fh.write(chunk)
    except requests.RequestException as exc:
        tmp.unlink(missing_ok=True)
        print(f"      ! échec {dest.name} : {exc}")
        return False

    # Renommage atomique : un .mp3 présent est forcément un fichier complet,
    # ce qui rend la reprise après interruption fiable.
    tmp.replace(dest)
    return True


def probe(cfg, key: str) -> None:
    """Une seule requête, pour inspecter la forme réelle de la réponse."""
    sp = cfg.species[0]
    query = build_query(sp, cfg.xenocanto)
    print(f"Requête : {query!r}\n")

    data = fetch_page(query, key)
    print(f"numRecordings : {data.get('numRecordings')}")
    print(f"numSpecies    : {data.get('numSpecies')}")
    print(f"numPages      : {data.get('numPages')}")

    recordings = data.get("recordings", [])
    if not recordings:
        print("\n/!\\ Aucun enregistrement — la syntaxe des tags a peut-être changé.")
        return

    print(f"\nChamps disponibles :\n  {sorted(recordings[0].keys())}")
    print("\nPremier enregistrement :")
    print(json.dumps(recordings[0], indent=2, ensure_ascii=False)[:1200])


def collect_species(sp: Species, cfg, key: str, dry_run: bool) -> list[dict]:
    """Interroge l'API et télécharge les enregistrements d'une espèce."""
    xc = cfg.xenocanto
    query = build_query(sp, xc)
    out_dir = cfg.paths.raw / sp.slug
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    page, total_pages = 1, 1

    while page <= total_pages and len(rows) < xc.max_per_species:
        data = fetch_page(query, key, page)
        total_pages = int(data.get("numPages", 1))

        for rec in data.get("recordings", []):
            if len(rows) >= xc.max_per_species:
                break
            if not keep_recording(rec, xc):
                continue

            xc_id = rec["id"]
            dest = out_dir / f"XC{xc_id}{source_extension(rec)}"

            if not dest.exists() and not dry_run:
                if not download_file(rec["file"], dest, key):
                    continue
                time.sleep(xc.request_delay_s)

            rows.append({
                "xc_id": xc_id,
                "species_slug": sp.slug,
                "scientific": sp.scientific,
                "fr": sp.fr,
                "filename": str(dest.relative_to(cfg.paths.raw)).replace("\\", "/"),
                "quality": rec.get("q", ""),
                "length_s": parse_length(rec.get("length", "0:00")),
                "type": rec.get("type", ""),
                "country": rec.get("cnt", ""),
                "location": rec.get("loc", ""),
                "recordist": rec.get("rec", ""),
                "license": rec.get("lic", ""),
                "url": rec.get("url", ""),
            })

        page += 1
        time.sleep(xc.request_delay_s)

    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Téléchargeur Xeno-canto (API v3)")
    parser.add_argument("--probe", action="store_true",
                        help="une requête de test, affiche la réponse brute")
    parser.add_argument("--dry-run", action="store_true",
                        help="interroge l'API sans rien télécharger")
    parser.add_argument("--species", metavar="SLUG",
                        help="ne traiter qu'une espèce, ex. turdus_merula")
    parser.add_argument("--max-per-species", type=int,
                        help="surcharge la valeur de config.yaml")
    args = parser.parse_args()

    cfg = load_config()
    key = get_xc_api_key()

    if args.max_per_species:
        cfg.xenocanto.max_per_species = args.max_per_species

    if args.probe:
        probe(cfg, key)
        return 0

    targets = cfg.species
    if args.species:
        targets = [cfg.species_by_slug(args.species)]

    all_rows: list[dict] = []
    for i, sp in enumerate(targets, 1):
        print(f"[{i}/{len(targets)}] {sp.scientific} ({sp.fr})")
        try:
            rows = collect_species(sp, cfg, key, args.dry_run)
        except RuntimeError as exc:
            print(f"      ! {exc}")
            continue
        all_rows.extend(rows)
        print(f"      {len(rows)} enregistrements retenus")

    if not args.dry_run and all_rows:
        cfg.paths.metadata.parent.mkdir(parents=True, exist_ok=True)
        with open(cfg.paths.metadata, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=METADATA_FIELDS)
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"\nMétadonnées écrites : {cfg.paths.metadata}")

    # Récapitulatif : un fort déséquilibre entre espèces se voit tout de suite.
    print(f"\nTotal : {len(all_rows)} enregistrements sur {len(targets)} espèces")
    by_species: dict[str, int] = {}
    for r in all_rows:
        by_species[r["species_slug"]] = by_species.get(r["species_slug"], 0) + 1
    for slug in sorted(by_species, key=lambda s: by_species[s]):
        print(f"  {slug:28s} {by_species[slug]:4d}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
