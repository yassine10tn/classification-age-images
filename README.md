<div align="center">

# 👶 🧑 👴 Classification d'images par catégorie d'âge

**Enfant · Adulte · Personne âgée**

Pipeline complet de data science : prétraitement, extraction de caractéristiques (HOG + couleurs)
et comparaison de trois modèles classiques (KNN, arbre de décision, Naive Bayes).

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5.1-5C3EE8?logo=opencv&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-Roboflow%20(CC%20BY%204.0)-6706CE)
![Status](https://img.shields.io/badge/Statut-Termin%C3%A9-success)

*Projet Data Science · Master DSSD · ESEN, Université de la Manouba*

[📄 Rapport complet (PDF)](docs/Rapport_Classification_Images.pdf)

</div>

---

## 📑 Table des matières

1. [Présentation](#-présentation)
2. [Résultats en un coup d'œil](#-résultats-en-un-coup-dœil)
3. [Jeu de données](#-jeu-de-données)
4. [Méthodologie](#-méthodologie)
5. [Résultats détaillés](#-résultats-détaillés)
6. [Structure du dépôt](#-structure-du-dépôt)
7. [Installation](#-installation)
8. [Utilisation](#-utilisation)
9. [Reproductibilité](#-reproductibilité)
10. [Limites connues](#-limites-connues)
11. [Perspectives](#-perspectives)
12. [Dépannage](#-dépannage)
13. [Références et licence](#-références-et-licence)
14. [Auteur](#-auteur)

---

## 🎯 Présentation

L'objectif est de déterminer, à partir de l'image d'une personne, si elle est un **enfant**, un **adulte**
ou une **personne âgée**. Le projet met en œuvre un workflow de machine learning *classique*
(sans apprentissage profond) :

- les caractéristiques des images sont **extraites manuellement** (HOG, histogramme de couleurs) ;
- trois modèles sont **entraînés, réglés sur une validation, puis évalués une seule fois sur un test** ;
- les résultats sont **analysés de façon critique** (matrices de confusion, intervalles de confiance, limites).

La principale difficulté : le dataset d'origine est conçu pour la **détection d'objets** (plusieurs
personnes par image) et il est **très déséquilibré** (5,1 % de personnes âgées). Il a fallu le transformer
en un jeu de classification propre et équilibré.

<div align="center">
<img src="docs/images/pipeline.png" alt="Pipeline du projet" width="760">
</div>

## 🏆 Résultats en un coup d'œil

Évaluation sur le **jeu de test** (145 images jamais utilisées pendant le réglage) :

| Modèle | Hyperparamètres retenus | Accuracy | Précision (macro) | Rappel (macro) | F1 (macro) |
|--------|-------------------------|:--------:|:-----------------:|:--------------:|:----------:|
| **KNN** 🥇 | k = 1, distance euclidienne | **0,738** | **0,740** | **0,737** | **0,736** |
| Naive Bayes 🥈 | GaussianNB, var_smoothing = 1e-12 | 0,641 | 0,635 | 0,642 | 0,623 |
| Arbre de décision 🥉 | gini, max_depth = 10 | 0,566 | 0,567 | 0,566 | 0,565 |

> Le hasard donnerait environ 33 % (3 classes équilibrées). Intervalle de confiance à 95 % de l'accuracy
> du KNN : **[0,666 ; 0,810]** (n = 145).

<div align="center">
<img src="docs/images/compare.png" alt="Comparaison des modèles" width="560">
</div>

## 📦 Jeu de données

| | |
|---|---|
| **Nom** | Child / Adult / Elderly Computer Vision Dataset |
| **Source** | [Roboflow Universe, auteur KPZ2](https://universe.roboflow.com/kpz2/child-adult-elderly) |
| **Licence** | CC BY 4.0 |
| **Tâche d'origine** | Détection d'objets (format YOLOv8) |
| **Volume** | 3 749 images, 49 940 boîtes englobantes |
| **Classes** | `adult`, `child`, `elderly` |

| Ensemble | Images | adult | child | elderly |
|----------|-------:|------:|------:|--------:|
| train | 3 276 | 17 418 | 23 217 | 1 935 |
| valid | 315 | 2 777 | 1 719 | 357 |
| test | 158 | 1 322 | 941 | 254 |
| **Total** | **3 749** | **21 517** | **25 877** | **2 546** |

> ⚠️ Le dataset **n'est pas inclus** dans ce dépôt (taille et licence). Voir [Installation](#-installation)
> pour le télécharger.

## 🔬 Méthodologie

### 1. Du dataset de détection au dataset de classification

Chaque boîte YOLO `(x_centre, y_centre, largeur, hauteur)` est convertie en pixels puis découpée
(*crop*). Les trois ensembles d'origine sont regroupés, puis un **filtrage de qualité** retire les crops
inexploitables :

| Filtre | Valeur retenue | Rôle |
|--------|----------------|------|
| Taille minimale | plus petit côté ≥ 40 px | Écarter les personnes trop petites |
| Ratio hauteur / largeur | entre 1,2 et 4,0 | Une personne debout est plus haute que large |
| Aire maximale | ≤ 25 % de l'image | Écarter les boîtes qui couvrent une scène entière |

Les paramètres ont été ajustés en 4 itérations (voir le rapport) pour trouver un compromis entre
qualité et quantité de crops pour la classe minoritaire.

<div align="center">
<img src="docs/images/filtrage.png" alt="Effet du filtrage" width="520">
</div>

### 2. Équilibrage

Sous-échantillonnage reproductible à **321 images par classe** (taille de la plus petite classe),
soit **963 images** au total.

<div align="center">
<img src="docs/images/crops.png" alt="Exemples de crops" width="560">
</div>

### 3. Prétraitement

- Conversion BGR → RGB
- Redimensionnement en **128 × 128** pixels
- **Normalisation** dans [0, 1] (division par 255)

### 4. Extraction de caractéristiques (1 788 par image)

| Descripteur | Paramètres | Dimension | Information |
|-------------|-----------|:---------:|-------------|
| **HOG** | 9 orientations, cellules 16×16, blocs 2×2, L2-Hys, niveaux de gris | 1 764 | Forme, contours, silhouette |
| **Histogramme de couleurs** | 8 intervalles par canal R, G, B, normalisé | 24 | Distribution des couleurs |

### 5. Séparation des données

Séparation **stratifiée** (même proportion de classes partout), graine `42` :

| Ensemble | Part | Images | adult / child / elderly |
|----------|:----:|:------:|:-----------------------:|
| Apprentissage | 70 % | 674 | 225 / 225 / 224 |
| Validation | 15 % | 144 | 48 / 48 / 48 |
| Test | 15 % | 145 | 48 / 48 / 49 |

### 6. Modèles et hyperparamètres

Les hyperparamètres sont choisis **uniquement sur la validation** ; le test n'est utilisé qu'une fois.

| Modèle | Grille testée | Meilleur réglage | Accuracy validation |
|--------|--------------|------------------|:-------------------:|
| **KNN** | k ∈ {1, 3, 5, 7, 9, 11, 15, 21} × {euclidean, manhattan} | k = 1, euclidean | 0,736 |
| **Arbre de décision** | max_depth ∈ {3, 5, 7, 10, 15, 20, None} × {gini, entropy} | gini, depth = 10 | 0,576 |
| **Naive Bayes** | var_smoothing ∈ {1e-12 … 1e-2} (7 valeurs) | 1e-12 | 0,625 |

## 📊 Résultats détaillés

### Matrices de confusion (test)

<div align="center">
<img src="docs/images/cm.png" alt="Matrices de confusion" width="900">
</div>

### Métriques par classe (test)

| Modèle | Classe | Précision | Rappel | F1 |
|--------|--------|:---------:|:------:|:--:|
| KNN | adult | 0,646 | 0,646 | 0,646 |
| KNN | child | 0,810 | 0,708 | 0,756 |
| KNN | elderly | 0,764 | 0,857 | 0,808 |
| Arbre | adult | 0,529 | 0,562 | 0,545 |
| Arbre | child | 0,577 | 0,625 | 0,600 |
| Arbre | elderly | 0,595 | 0,510 | 0,549 |
| Naive Bayes | adult | 0,594 | 0,396 | 0,475 |
| Naive Bayes | child | 0,652 | 0,938 | 0,769 |
| Naive Bayes | elderly | 0,659 | 0,592 | 0,624 |

### Principaux enseignements

- **KNN est le meilleur modèle**, et validation et test concordent (0,736 → 0,738) : pas de surapprentissage
  de la validation.
- **`adult` est la classe la plus difficile** pour les trois modèles : c'est la classe intermédiaire, proche à
  la fois d'un grand enfant et d'une personne âgée.
- **Naive Bayes est biaisé vers `child`** (rappel 0,938 mais précision limitée à 0,652).
- **L'arbre de décision est le plus faible** : il teste une seule caractéristique à la fois alors que l'information
  est répartie sur 1 788 composantes corrélées.
- Au regard de l'incertitude (test de 145 images), l'avantage du KNN sur l'arbre est net, mais sa différence avec
  Naive Bayes reste à confirmer sur un échantillon plus large.

<div align="center">
<img src="docs/images/f1class.png" alt="F1 par classe" width="560">
</div>

## 🗂️ Structure du dépôt

```
classification-age-images/
├── projet.ipynb                  Notebook complet (cellules 0 à 11)
├── requirements.txt              Dépendances Python (versions utilisées)
├── README.md
├── .gitignore
├── docs/
│   ├── Rapport_Classification_Images.pdf    Rapport complet
│   └── images/                              Figures utilisées dans ce README
├── dataset/                      (non versionné) export Roboflow YOLOv8
└── crops/                        (non versionné) personnes extraites, générées par le notebook
```

### Cellules du notebook

| Cellule | Contenu |
|:-------:|---------|
| 0 – 1 | Installation, importations, graine aléatoire |
| 2 | Exploration du dataset (images et annotations par classe) |
| 3 | Extraction des crops, filtrage de qualité, équilibrage |
| 4 | Visualisation d'exemples |
| 5 | Redimensionnement 128×128 et normalisation |
| 6 | Extraction des caractéristiques HOG + couleurs |
| 7 | Séparation 70 / 15 / 15 |
| 8 – 10 | KNN, arbre de décision, Naive Bayes (validation des hyperparamètres) |
| 11 | Évaluation finale sur le test, matrices de confusion, comparaison |

## ⚙️ Installation

**Prérequis :** Python 3.10 ou supérieur, Git, et Jupyter (ou Visual Studio Code avec les extensions
*Python* et *Jupyter*).

```bash
# 1. Cloner le dépôt
git clone https://github.com/yassine10tn/classification-age-images.git
cd classification-age-images

# 2. Créer et activer un environnement virtuel
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS

# 3. Installer les dépendances
pip install -r requirements.txt
```

### Télécharger le jeu de données

1. Ouvrir la page [Roboflow Universe du dataset](https://universe.roboflow.com/kpz2/child-adult-elderly)
   (un compte gratuit peut être nécessaire).
2. Onglet **Dataset** → **Download Dataset**.
3. Format **YOLOv8** → **Download zip to computer**.
4. Décompresser l'archive dans un dossier `dataset/` à la racine du projet. Vérifier que
   `dataset/data.yaml`, `dataset/train`, `dataset/valid` et `dataset/test` existent **directement** à la racine
   (pas de dossier `dataset/dataset/`).

## ▶️ Utilisation

1. Ouvrir `projet.ipynb` dans VS Code ou Jupyter et choisir le noyau Python de l'environnement virtuel.
2. Exécuter **toutes les cellules dans l'ordre** (*Run All*).
3. La cellule 3 génère le dossier `crops/` (environ 30 secondes). Elle le **supprime et le régénère** à chaque
   exécution.
4. La cellule 11 affiche les rapports de classification, les matrices de confusion et le tableau comparatif.

Durées indicatives sur un ordinateur portable : extraction des crops 25 à 32 s, prétraitement 4,4 s,
caractéristiques 1,8 s, grilles de réglage de quelques secondes, évaluation finale 1,2 s.

## 🔁 Reproductibilité

- Graine unique `SEED = 42`, appliquée à `random`, `numpy`, à l'échantillonnage pandas, à `train_test_split` et
  à l'arbre de décision.
- Versions des bibliothèques figées dans `requirements.txt`.
- Le test n'est utilisé **qu'une seule fois** ; les choix d'hyperparamètres reposent sur la validation.

> Les résultats peuvent différer légèrement si le dataset Roboflow est mis à jour ou si les versions des
> bibliothèques changent.

## ⚠️ Limites connues

- **Qualité des annotations :** certaines boîtes de la classe `elderly` couvrent des groupes ou des portions de
  scène, ce que les filtres géométriques ne corrigent que partiellement.
- **Effectif réduit :** 963 images au total, dont 145 pour le test (intervalle de confiance d'environ ± 7 à 8 points).
- **Fuite possible train / test :** la séparation est faite sur des crops ; des crops d'une même image ou de scènes
  quasi identiques peuvent se retrouver de part et d'autre, ce qui peut rendre les performances optimistes
  (et expliquer que k = 1 soit optimal).
- **Déformation :** le redimensionnement 128×128 ne conserve pas le rapport d'aspect.
- **Descripteurs manuels :** HOG et histogrammes ne captent pas les traits fins du visage (rides, texture de la peau).
- **Évaluation :** un seul découpage, pas de validation croisée.

## 🔭 Perspectives

- Réseaux convolutifs et **transfert d'apprentissage** (ResNet, MobileNet, EfficientNet)
- Séparation **par image source** pour éliminer toute fuite, et nettoyage manuel de la classe `elderly`
- **Augmentation de données** (rotations, symétries, variations de luminosité)
- **ACP** avant KNN et Naive Bayes ; validation croisée stratifiée et `GridSearchCV`
- Autres modèles (SVM, forêts aléatoires) et descripteurs (LBP)
- Détection puis classification avec un détecteur de type YOLO

## 🛠️ Dépannage

| Problème | Cause probable | Solution |
|----------|----------------|----------|
| `FileNotFoundError: dataset/data.yaml` | Dataset absent ou dossier imbriqué | Vérifier que `data.yaml` est directement dans `dataset/` |
| `KeyError: 'cls'` à la sauvegarde des crops | `groupby().apply()` retire la colonne de groupement avec pandas 3.x | Utiliser le code du dépôt (échantillonnage séparé par classe) |
| `crops/` vide alors que la cellule 3 s'est exécutée | Échec silencieux de `cv2.imwrite` sous Windows | Le dépôt sauvegarde avec **Pillow** et affiche le nombre réel de fichiers |
| `Sample larger than population` (cellule 4) | `crops/` vide ou trop peu d'images | Réexécuter la cellule 3 puis la cellule 4 |
| `zero-size array` (cellule 5) | Aucun crop trouvé sur le disque | Même cause : vérifier la sortie de la cellule 3 |
| Aucun noyau disponible | Noyau Jupyter non sélectionné | *Select Kernel* → environnement Python du projet |

## 📚 Références et licence

- **Dataset :** KPZ2, *Child/Adult/Elderly Computer Vision Dataset*, Roboflow Universe, licence
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Attribution obligatoire en cas de réutilisation.
- N. Dalal, B. Triggs, *Histograms of Oriented Gradients for Human Detection*, CVPR, 2005.
- T. Cover, P. Hart, *Nearest neighbor pattern classification*, IEEE Trans. Information Theory, 1967.
- L. Breiman et al., *Classification and Regression Trees*, 1984.
- F. Pedregosa et al., *Scikit-learn: Machine Learning in Python*, JMLR, 2011.
- S. van der Walt et al., *scikit-image: image processing in Python*, PeerJ, 2014.

Ce dépôt est un **projet académique**. Le code est fourni à des fins pédagogiques ; le jeu de données reste soumis
à sa propre licence.

## 👤 Auteur

**Yassine Amri**
Master DSSD · ESEN, Université de la Manouba
Encadrant : Dr Riadh Bouslimi

---

<div align="center">⭐ Si ce projet vous est utile, n'hésitez pas à lui donner une étoile.</div>