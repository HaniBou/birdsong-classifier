"""Export du modèle en ONNX (étape 7).

ONNX est un format d'échange : il décrit le graphe de calcul indépendamment de
PyTorch. Un modèle exporté tourne ensuite sous onnxruntime (C++, C#, Java,
JavaScript, mobile) sans installer PyTorch — c'est ce qui ouvre la porte à
l'étape 8 (PWA, application mobile hors-ligne).

ONNX embarque le réseau, pas le prétraitement : un .onnx seul ne dit ni quels
paramètres de spectrogramme lui donner, ni ce que vaut sa sortie n° 7. D'où le
.json exporté à côté.

Usage :
    python -m src.export_onnx
    python -m src.export_onnx --checkpoint runs/20260819-172440/meilleur.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from src.config import AudioConfig, load_config
from src.evaluate import dernier_checkpoint
from src.models.model import creer_modele


def main() -> int:
    ap = argparse.ArgumentParser(description="Export ONNX")
    ap.add_argument("--checkpoint", help="chemin d'un meilleur.pt")
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    cfg = load_config()
    chemin = Path(args.checkpoint) if args.checkpoint else dernier_checkpoint(cfg)
    ckpt = torch.load(chemin, map_location="cpu", weights_only=False)

    audio = AudioConfig(**ckpt["audio"])
    noms = ckpt["class_names"]

    modele = creer_modele(cfg, n_classes=len(noms), architecture=ckpt["architecture"])
    modele.load_state_dict(ckpt["model_state"])
    modele.eval()

    exemple = torch.zeros(1, 1, audio.n_mels, audio.n_frames)
    sortie_onnx = chemin.parent / "modele.onnx"

    try:
        torch.onnx.export(
            modele,
            exemple,
            str(sortie_onnx),
            input_names=["spectrogramme"],
            output_names=["logits"],
            # L'axe 0 reste variable : on pourra présenter 1 fenêtre comme 50
            # en un seul appel. Sans ça, le modèle exporté n'accepterait que
            # des batches de taille 1.
            dynamic_axes={"spectrogramme": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=args.opset,
        )
    except ModuleNotFoundError as exc:
        # Depuis PyTorch 2.6, l'export ONNX passe par l'exportateur Dynamo,
        # qui s'appuie sur onnxscript. Ces paquets ne viennent pas avec torch.
        raise SystemExit(
            f"Dépendance manquante pour l'export ONNX ({exc.name}).\n"
            "  pip install onnx onnxscript onnxruntime"
        ) from exc

    # ---- Le contrat qui accompagne le réseau ----
    contrat = {
        "class_names": noms,
        "class_names_fr": [cfg.species_by_slug(n).fr for n in noms],
        "input_shape": [1, audio.n_mels, audio.n_frames],
        "audio": ckpt["audio"],
        "normalisation": "log-mel (ref=max, top_db), puis centré-réduit par clip",
        "sortie": "logits bruts — appliquer softmax pour obtenir des probabilités",
        "checkpoint": chemin.name,
        "val_f1": ckpt["val_f1"],
    }
    sortie_json = chemin.parent / "modele.json"
    sortie_json.write_text(json.dumps(contrat, indent=2, ensure_ascii=False),
                           encoding="utf-8")

    taille = sortie_onnx.stat().st_size / 1e6
    print(f"ONNX    : {sortie_onnx}  ({taille:.1f} Mo)")
    print(f"Contrat : {sortie_json}")

    # ---- Vérification numérique ----
    # Un export qui produit un fichier valide mais des sorties différentes est
    # un piège classique (opérateurs approximés, ordre des axes). On compare.
    try:
        import onnxruntime as ort
    except ImportError:
        print("\nVérification sautée — pour l'activer :  pip install onnxruntime")
        return 0

    session = ort.InferenceSession(str(sortie_onnx), providers=["CPUExecutionProvider"])
    entree = np.random.randn(4, 1, audio.n_mels, audio.n_frames).astype(np.float32)

    with torch.no_grad():
        attendu = modele(torch.from_numpy(entree)).numpy()
    obtenu = session.run(None, {"spectrogramme": entree})[0]

    ecart = float(np.abs(attendu - obtenu).max())
    print(f"\nÉcart max PyTorch vs ONNX : {ecart:.2e}")
    if ecart < 1e-4:
        print("OK — les deux implémentations concordent.")
    else:
        print("/!\\ Écart anormal : ne déploie pas cet export tel quel.")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
