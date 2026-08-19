"""Chargement de la configuration centralisée (config.yaml).

Principe : un seul point d'entrée `load_config()` renvoie un objet typé.
Les dataclasses donnent l'autocomplétion dans l'IDE et font échouer le script
tôt (au chargement) plutôt qu'au milieu d'un entraînement de 2 heures si une
clé est absente ou mal orthographiée.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

# Racine du projet = le dossier parent de src/
PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Species:
    gen: str          # genre, ex. "Turdus"
    sp: str           # épithète spécifique, ex. "merula"
    fr: str           # nom français

    @property
    def scientific(self) -> str:
        return f"{self.gen} {self.sp}"

    @property
    def slug(self) -> str:
        """Identifiant sûr pour un nom de dossier : 'turdus_merula'."""
        return f"{self.gen}_{self.sp}".lower()


@dataclass
class Paths:
    raw: Path
    cache: Path
    runs: Path
    metadata: Path
    clips_index: Path

    def __post_init__(self):
        # On résout tout en absolu depuis la racine du projet : les scripts
        # fonctionnent alors quel que soit le dossier courant du terminal.
        for f in ("raw", "cache", "runs", "metadata", "clips_index"):
            setattr(self, f, PROJECT_ROOT / getattr(self, f))


@dataclass
class XenoCantoConfig:
    min_quality: str
    min_length_s: int
    max_length_s: int
    vocalization_type: str | None
    area: str | None
    max_per_species: int
    request_delay_s: float


@dataclass
class AudioConfig:
    sample_rate: int
    clip_duration_s: float
    clip_overlap_s: float
    n_fft: int
    hop_length: int
    n_mels: int
    fmin: int
    fmax: int
    top_db: int
    min_energy_ratio: float

    @property
    def clip_samples(self) -> int:
        """Nombre d'échantillons dans un clip."""
        return int(self.sample_rate * self.clip_duration_s)

    @property
    def clip_hop_samples(self) -> int:
        """Avance entre deux clips consécutifs, en échantillons.

        durée - recouvrement = 5.0 - 2.5 = 2.5 s -> 80 000 échantillons.
        """
        return int(self.sample_rate * (self.clip_duration_s - self.clip_overlap_s))

    @property
    def n_frames(self) -> int:
        """Largeur du spectrogramme en trames temporelles.

        Utile pour dimensionner le réseau : l'entrée sera (1, n_mels, n_frames).
        """
        return self.clip_samples // self.hop_length + 1


@dataclass
class SplitConfig:
    train: float
    val: float
    test: float
    seed: int

    def __post_init__(self):
        total = self.train + self.val + self.test
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Les proportions du split doivent sommer à 1.0 (obtenu {total})")


@dataclass
class InferenceConfig:
    confidence_threshold: float
    rms_threshold: float
    hop_s: float


@dataclass
class AugmentConfig:
    enabled: bool
    time_shift_max: float
    freq_mask_bands: int
    freq_mask_count: int
    time_mask_frames: int
    time_mask_count: int
    noise_std: float
    mixup_alpha: float


@dataclass
class TrainConfig:
    architecture: str
    pretrained: bool
    batch_size: int
    epochs: int
    lr: float
    weight_decay: float
    optimizer: str
    scheduler: str
    mixed_precision: bool
    num_workers: int
    early_stopping_patience: int


@dataclass
class Config:
    paths: Paths
    xenocanto: XenoCantoConfig
    species: list[Species]
    audio: AudioConfig
    split: SplitConfig
    augment: AugmentConfig
    inference: InferenceConfig
    train: TrainConfig

    @property
    def num_classes(self) -> int:
        return len(self.species)

    @property
    def class_names(self) -> list[str]:
        """Noms de classes triés — l'ordre définit les indices du modèle.

        Le tri garantit que l'indice d'une classe reste identique entre
        l'entraînement et l'inférence, même si config.yaml est réordonné.
        """
        return sorted(s.slug for s in self.species)

    def species_by_slug(self, slug: str) -> Species:
        for s in self.species:
            if s.slug == slug:
                return s
        raise KeyError(f"Espèce inconnue : {slug}")


def load_config(path: str | Path | None = None) -> Config:
    """Charge config.yaml et le valide."""
    cfg_path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    species = [Species(**s) for s in raw["species"]]
    slugs = [s.slug for s in species]
    if len(slugs) != len(set(slugs)):
        dupes = {s for s in slugs if slugs.count(s) > 1}
        raise ValueError(f"Espèces en double dans config.yaml : {dupes}")

    return Config(
        paths=Paths(**raw["paths"]),
        xenocanto=XenoCantoConfig(**raw["xenocanto"]),
        species=species,
        audio=AudioConfig(**raw["audio"]),
        split=SplitConfig(**raw["split"]),
        augment=AugmentConfig(**raw["augment"]),
        inference=InferenceConfig(**raw["inference"]),
        train=TrainConfig(**raw["train"]),
    )


def get_xc_api_key() -> str:
    """Récupère la clé d'API Xeno-canto.

    Ordre de recherche : variable d'environnement, puis fichier .env.
    La clé ne doit jamais être écrite dans config.yaml (versionné en git).
    """
    key = os.environ.get("XC_API_KEY")
    if key:
        return key.strip()

    env_file = PROJECT_ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("XC_API_KEY="):
                return line.split("=", 1)[1].strip().strip("\"'")

    raise RuntimeError(
        "Clé d'API Xeno-canto introuvable.\n"
        "  1. Crée un compte sur https://xeno-canto.org et vérifie ton email\n"
        "  2. Récupère ta clé sur https://xeno-canto.org/account\n"
        "  3. Copie .env.example en .env et colle ta clé dedans"
    )


if __name__ == "__main__":
    # Sanity check : `python -m src.config`
    cfg = load_config()
    print(f"{cfg.num_classes} espèces configurées")
    print(f"Forme d'entrée du modèle : (1, {cfg.audio.n_mels}, {cfg.audio.n_frames})")
    print(f"Racine du projet : {PROJECT_ROOT}")
    for s in cfg.species:
        print(f"  {s.slug:28s} {s.scientific:28s} {s.fr}")
