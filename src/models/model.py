"""Construction du modèle : un CNN ImageNet adapté aux spectrogrammes.

Le transfer learning depuis ImageNet marche ici parce que les premières
couches n'apprennent rien de spécifique aux photos : des bords, des coins,
des textures. Un spectrogramme est fait de ça.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

from src.config import Config


def _adapter_entree_mono(conv: nn.Conv2d) -> nn.Conv2d:
    """Remplace une convolution 3 canaux (RGB) par son équivalent 1 canal.

    On somme les poids des trois canaux d'entrée plutôt que d'en garder un
    seul ou de repartir d'un tirage aléatoire. Raison : appliquée à une image
    grise (R = G = B), la convolution d'origine calculait exactement cette
    somme. Le filtre adapté produit donc la même réponse qu'avant sur une
    entrée mono — on ne détruit rien de ce qui a été appris.

    L'alternative — dupliquer le spectrogramme sur 3 canaux — donnerait le
    même résultat numérique mais triplerait le calcul de la première couche.
    """
    nouveau = nn.Conv2d(
        in_channels=1,
        out_channels=conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        bias=conv.bias is not None,
    )
    with torch.no_grad():
        nouveau.weight.copy_(conv.weight.sum(dim=1, keepdim=True))
        if conv.bias is not None:
            nouveau.bias.copy_(conv.bias)
    return nouveau


def creer_modele(cfg: Config, n_classes: int | None = None,
                 architecture: str | None = None) -> nn.Module:
    """Construit le réseau décrit par config.yaml.

    Les deux surcharges servent à l'inférence : on reconstruit alors le réseau
    d'après le checkpoint, pas d'après config.yaml, qui a pu changer depuis.
    """
    arch = architecture or cfg.train.architecture
    n_classes = n_classes if n_classes is not None else cfg.num_classes

    if arch == "efficientnet_b0":
        poids = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if cfg.train.pretrained else None
        modele = models.efficientnet_b0(weights=poids)
        # features[0] est un Conv2dNormActivation ; sa position 0 est la conv.
        modele.features[0][0] = _adapter_entree_mono(modele.features[0][0])
        # La tête ImageNet sort 1000 classes : on la remplace par la nôtre.
        modele.classifier[1] = nn.Linear(modele.classifier[1].in_features, n_classes)

    elif arch == "resnet18":
        poids = models.ResNet18_Weights.IMAGENET1K_V1 if cfg.train.pretrained else None
        modele = models.resnet18(weights=poids)
        modele.conv1 = _adapter_entree_mono(modele.conv1)
        modele.fc = nn.Linear(modele.fc.in_features, n_classes)

    else:
        raise ValueError(f"Architecture inconnue : {arch}")

    return modele


def resume(modele: nn.Module, cfg: Config) -> str:
    """Quelques chiffres utiles avant de lancer l'entraînement."""
    total = sum(p.numel() for p in modele.parameters())
    entrainables = sum(p.numel() for p in modele.parameters() if p.requires_grad)
    forme = (1, 1, cfg.audio.n_mels, cfg.audio.n_frames)

    with torch.no_grad():
        sortie = modele(torch.zeros(forme))

    lisible = lambda n: f"{n:,}".replace(",", " ")
    return (
        f"{cfg.train.architecture} (pré-entraîné={cfg.train.pretrained})\n"
        f"  paramètres    : {lisible(total)} dont {lisible(entrainables)} entraînables\n"
        f"  entrée        : {forme}\n"
        f"  sortie        : {tuple(sortie.shape)} pour {cfg.num_classes} espèces"
    )


if __name__ == "__main__":
    from src.config import load_config

    cfg = load_config()
    print(resume(creer_modele(cfg), cfg))
