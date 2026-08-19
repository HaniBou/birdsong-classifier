# Birdsong Classifier

Reconnaissance de **22 espèces d'oiseaux communes en France** à partir de leur chant.
Spectrogrammes log-Mel, EfficientNet-B0 fine-tuné, et une interface web qui analyse
un fichier ou le micro en direct.

![Interface d'analyse](docs/app.png)

---

## Résultats

Jeu de test : 197 enregistrements jamais vus, 4 290 clips de 5 s.

|                                   |                               |
| --------------------------------- | ----------------------------- |
| Exactitude **par clip**           | **85,0 %**  ·  F1 macro 0,835 |
| Exactitude **par enregistrement** | **91,9 %**  ·  F1 macro 0,918 |
| Hasard (22 classes)               | 4,5 %                         |

La seconde ligne est celle qui compte : sur le terrain on n'écoute pas un clip de 5 s
isolé, on écoute un oiseau pendant une minute. Agréger les clips par vote fait gagner
7 points — les erreurs sont des accidents ponctuels, pas une confusion systématique.

<img src="docs/confusion.png" width="620" alt="Matrice de confusion">

**Ce que le modèle réussit** : moineau domestique (F1 0,96), troglodyte mignon (0,96),
chardonneret élégant (0,95), coucou gris (0,95). Des chants tonaux, rythmés, très typés.

**Ce qu'il rate** : geai des chênes (0,51), corneille noire (0,57), pic épeiche (0,63).
Le classement n'est pas aléatoire — ce sont les espèces aux cris **rauques et à large
bande**, sans structure harmonique nette. Un cri de geai et un tambourinage de pic
épeiche donnent deux salves de bruit percussif très semblables, d'où la confusion la
plus fréquente : pic épeiche pris pour geai dans 17 % des cas.

S'y ajoute un biais de collecte. Le filtre `vocalization_type: song` sélectionne les
*chants*, ce qui a du sens pour un merle et beaucoup moins pour un corvidé ou un pic,
dont le signal territorial n'est pas un chant. Ces espèces arrivent avec un matériel
plus hétérogène que les autres.

<img src="docs/erreurs.jpg" width="620" alt="Erreurs les plus confiantes">

### Robustesse au bruit

Bruit gaussien ajouté au spectrogramme normalisé — une sonde, pas une simulation
acoustique fidèle.

| σ          | 0     | 0,25  | 0,5   | 1,0   | 1,5   | 2,0   |
| ---------- | ----- | ----- | ----- | ----- | ----- | ----- |
| Exactitude | 0,850 | 0,840 | 0,748 | 0,374 | 0,191 | 0,100 |

<img src="docs/robustesse-bruit.png" width="560" alt="Courbe de robustesse au bruit">

Plateau jusqu'à σ = 0,25, puis effondrement. Le modèle tolère une dégradation modérée
et décroche brutalement au-delà — utile à savoir avant de prétendre qu'il marche
« en extérieur ».

---

## Ce que ce modèle ne sait pas faire

Cette section est volontairement avant le mode d'emploi.

**Il n'a pas de classe « rien ».** 22 sorties, un softmax : les probabilités somment à 1.
Sur du bruit de pièce, une voix ou un clavier, il ne peut que *répartir* cette masse sur
les 22 espèces, et elle se concentre sur celles dont la texture spectrale ressemble le
plus au bruit. Les seuils de confiance et d'énergie de `config.yaml` masquent le
symptôme, ils ne le corrigent pas. **La vraie correction est une classe `background`
entraînée sur des ambiances sans oiseau**, ou un passage du softmax à des sigmoïdes
multi-label.

**Décalage de domaine.** L'entraînement, c'est Xeno-canto : micro directionnel, oiseau
proche, qualité A/B. Un micro de portable ajoute son bruit propre, un contrôle de gain
automatique et un débruitage qui rabote justement les hautes fréquences. Le F1 de test
ne prédit pas la performance terrain.

**22 espèces sur environ 500 présentes en France.** Tout ce qui n'est pas dans la liste
sera classé comme l'une des 22.

L'interface affiche pour chaque fenêtre la **marge** — l'écart entre la première et la
deuxième probabilité. C'est un bien meilleur signal de doute que la confiance seule :
0,55 / 0,05 est un choix net, 0,55 / 0,42 un pile ou face déguisé.

---

## Du son à l'image

Un réseau de vision ne voit pas du son. Toute la partie intéressante du projet est dans
la conversion — et elle mérite d'être regardée plutôt que décrite.

### 1. Échantillonner

<img src="docs/echantillonnage.jpg" width="680" alt="Trois niveaux de zoom sur le signal">

Trois niveaux de zoom sur le même chant : une seconde, vingt millisecondes, puis quatre-
vingts échantillons un par un. À 32 000 Hz, une mesure d'amplitude toutes les 31 µs.
C'est tout ce qu'est un fichier audio.

### 2. Découper et transformer — la STFT

![Animation de la STFT](docs/stft-merle.gif)

Une fenêtre de 1 024 échantillons (32 ms) glisse sur le signal. À chaque position :
multiplication par une fenêtre de Hann, FFT, et une colonne de plus dans le
spectrogramme. Une colonne tous les 16 ms.

Versions complètes en vidéo :
[merle noir](docs/stft-merle.mp4) · [rossignol philomèle](docs/stft-rossignol.mp4)
(générées par `python -m src.data.animate_stft`)

### 3. Passer du linéaire au Mel

<img src="docs/lineaire-vs-mel.jpg" width="680" alt="Du spectrogramme linéaire au Mel">

513 bandes linéaires de 31 Hz, un banc de 128 filtres triangulaires espacés selon
l'échelle Mel, et le résultat : 128 bandes qui dilatent les graves et compressent les
aigus. On divise la hauteur de l'image par quatre en gardant l'information utile, et on
répartit la résolution comme le fait une oreille.

Chaque clip de 5 s devient une matrice **128 × 313**. C'est ce que le réseau reçoit.

---

## Les données

1 313 enregistrements Xeno-canto — qualité A ou B, Europe, 23,5 h d'audio — découpés en
**29 049 clips** de 5 s avec 2,5 s de recouvrement. Entre 631 et 2 050 clips par espèce.

<img src="docs/especes.jpg" width="760" alt="Un clip par espèce">

Les 22 espèces côte à côte, et on voit immédiatement pourquoi certaines sont faciles :
la mésange charbonnière répète son motif à deux notes comme un métronome, le verdier
tient une seule note rêche, le coucou n'a que deux taches vers 1,5 kHz. À l'inverse, le
geai des chênes, la corneille noire et le pic épeiche ne sont qu'une nappe large bande
sans structure — exactement les trois pires F1 du modèle.

<img src="docs/merle-clips.jpg" width="760" alt="Plusieurs clips de merle noir">

Plusieurs clips d'une même espèce, le merle noir : c'est la variabilité **intra-classe**
qui rend le problème difficile, pas la distance entre espèces.

### Augmentation

<img src="docs/augmentation.jpg" width="680" alt="Clip original et variantes augmentées">

Appliquée à la volée, jamais sur disque, et **uniquement au jeu d'entraînement** :
décalage temporel circulaire, masques de fréquence et de temps (SpecAugment), bruit
gaussien, mixup. Augmenter la validation reviendrait à mesurer les performances sur des
données qui n'existent pas.

---

## Pipeline

```
Xeno-canto API          1 313 enregistrements · 23,5 h · qualité A/B · Europe
      │  src/data/download_xc.py
      ▼
data/raw/{espece}/*.mp3
      │  src/data/preprocess.py     découpe 5 s (recouvrement 2,5 s)
      │                             rejet des clips silencieux
      │                             STFT → 128 bandes Mel → dB → centré-réduit
      ▼
data/cache/*.npy        29 049 clips · matrices 128 × 313
      │  src/data/split.py          70/15/15 par enregistrement source
      ▼
train 919 · val 197 · test 197  (enregistrements)
      │  src/train.py               EfficientNet-B0 ImageNet, entrée 1 canal
      │                             AdamW, cosine, AMP, mixup + SpecAugment
      ▼
runs/<date>/meilleur.pt
      │  src/evaluate.py            confusion, F1/classe, vote, robustesse
      │  src/export_onnx.py         .onnx + .json (contrat de prétraitement)
      ▼
src/infer.py  ·  src/webapp/        fichier ou micro → prédiction
```

### Décisions qui comptent

**Le split est fait par enregistrement source, jamais par clip.** Deux clips issus du
même fichier partagent l'oiseau, le micro, le fond sonore et l'instant. À cheval sur la
frontière train/test, le réseau reconnaît l'enregistrement et pas l'espèce, et le score
de test devient un mensonge flatteur. C'est l'erreur la plus courante en classification
audio.

**Le checkpoint est autoportant.** Il embarque ses `class_names` et ses paramètres audio.
`infer.py` les relit depuis le checkpoint, pas depuis `config.yaml` — sinon un `n_fft`
modifié après l'entraînement dégraderait silencieusement les prédictions, sans lever la
moindre erreur.

**Le serveur web fait tout le traitement du signal.** Charger le `.onnx` côté navigateur
aurait obligé à réécrire le mel-spectrogramme en JavaScript, avec le même risque de
divergence. Le navigateur capture et dessine, un point c'est tout.

**La normalisation est faite par clip** (`ref=np.max` puis centré-réduit) : le modèle
apprend des motifs de forme, pas des niveaux absolus, donc il est indifférent à la
distance à l'oiseau et au gain du micro. Corollaire gênant, exposé plus haut : sur une
fenêtre sans oiseau, le maximum c'est le bruit, et il se retrouve étiré sur 80 dB de
dynamique.

---

## Interface

<img src="docs/app-repos.png" width="760" alt="Interface au repos">

Glisser-déposer un fichier, ou enregistrer au micro (`R`). L'onde est **colorée par
statut de fenêtre** — vert détecté, ambre indéterminé, gris silence —, le spectrogramme
log-Mel affiché est celui que le réseau reçoit, et les trois seuils sont réglables à
chaud pour ré-analyser le même son.

La capture micro désactive `echoCancellation`, `noiseSuppression` et `autoGainControl` :
ces traitements sont réglés pour la voix et abîment exactement ce qu'on veut mesurer.
L'audio est encodé en WAV côté navigateur plutôt que via `MediaRecorder`, qui produit du
WebM/Opus que libsndfile n'ouvre pas sans ffmpeg.

---

## Installation

Testé sous Windows 11, Python 3.11, CUDA 12.8 (RTX, 8 Go).

```bash
python -m venv .venv
.venv\Scripts\activate

pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install -r requirements-web.txt      # interface web uniquement
```

Le téléchargement des données demande une clé d'API Xeno-canto
([compte gratuit](https://xeno-canto.org/account)) :

```bash
cp .env.example .env      # puis colle ta clé dedans
```

## Utilisation

```bash
# --- pipeline complet, dans l'ordre ---
python -m src.data.download_xc          # ~23 h d'audio, plusieurs heures
python -m src.data.preprocess           # spectrogrammes -> cache (reprenable)
python -m src.data.split
python -m src.train
python -m src.evaluate
python -m src.export_onnx

# --- figures et animations ---
python -m src.data.visualize            # planches de spectrogrammes
python -m src.data.animate_stft         # animation STFT, echantillonnage, mel

# --- inference ---
python -m src.infer --file enregistrement.wav
python -m src.infer --mic 10            # 10 s depuis le micro
python -m src.infer --level 15          # vumetre, pour regler l'entree
python -m src.infer --list-devices

# --- interface web ---
python -m src.webapp.server             # http://127.0.0.1:8000
```

`runs/` et `data/` ne sont pas versionnés : trop volumineux (13 Go de données) et
reproductibles. Les poids entraînés sont attachés aux [Releases](../../releases).

---

## Données et licences

Les enregistrements viennent de [Xeno-canto](https://xeno-canto.org) et **ne sont pas
redistribués ici** — `src/data/download_xc.py` les retélécharge, et `data/metadata.csv`
conserve pour chaque fichier son auteur, sa licence et son URL.

Sur les 1 313 enregistrements utilisés : 1 035 en CC BY-NC-SA, 217 en CC BY-NC-ND,
28 en CC BY-NC, 33 en CC0/BY/BY-SA. Merci aux enregistreurs bénévoles de Xeno-canto,
sans qui rien de tout ça n'existe.

- **Code** : [MIT](LICENSE)
- **Poids entraînés** : CC BY-NC-SA 4.0 — la quasi-totalité du corpus est en non
  commercial, le modèle qui en dérive le reste.

---

## Suite

- [ ] Classe `background` entraînée sur des ambiances sans oiseau — la correction
      principale, celle qui rendrait l'outil utilisable dehors
- [ ] Calibration des seuils sur enregistrements terrain réels
- [ ] Comparaison avec des poids BirdNET plutôt qu'ImageNet
- [ ] Export TFLite / ONNX embarqué pour un usage mobile hors-ligne
