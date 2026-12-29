# Prédiction de Maladies Cardiaques

Application de machine learning qui estime le risque de maladie coronarienne à
partir de treize mesures cliniques, avec une interface web Gradio. Projet de
code uniquement : téléchargement des données, nettoyage, analyse exploratoire,
comparaison de cinq modèles et application interactive.

## Aperçu

![Interface de l'application](capture_interface.png)

## Structure du projet

```
prediction_maladies_cardiaques/
├── config.py            constantes : URL des données, colonnes, libellés, chemins
├── data_loader.py       téléchargement (avec secours) et nettoyage des données
├── preprocessing.py     pipeline scikit-learn (encodage + standardisation)
├── eda.py               analyse exploratoire, 5 figures dans figures/
├── train.py             entraînement, comparaison des modèles, sauvegarde
├── app.py               interface Gradio
├── requirements.txt     dépendances épinglées (Python 3.10)
├── README.md
├── data/                cache local du CSV téléchargé (créé à l'exécution)
├── figures/             figures générées (EDA, comparaison, matrice, ROC)
└── models/              meilleur_modele.joblib et metriques.json
```

## Données

Jeu de données public **Heart Disease — Cleveland** du dépôt UCI Machine
Learning Repository (303 patients, 14 variables).

- Source principale :
  `https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data`
- Source de secours si la première ne répond pas :
  `https://archive.ics.uci.edu/static/public/45/data.csv`

Aucun fichier de données n'est livré avec le projet : `data_loader.py` le
télécharge au premier lancement, vérifie le code HTTP (une erreur explicite
nomme l'URL et le statut), essaie la seconde adresse en cas d'échec, puis met
le résultat en cache dans `data/`.

Nettoyage : les 6 lignes contenant des valeurs manquantes (`?` dans `ca` et
`thal`) sont supprimées, ce qui laisse **297 patients** (160 sains, 137
malades). La cible binaire `maladie` vaut 1 dès que le diagnostic d'origine
(`num`) est supérieur à 0.

## Installation

```bash
pip install -r requirements.txt
```

Python 3.10 (versions épinglées : numpy 2.2.6, pandas 2.3.3,
matplotlib 3.10.9, scikit-learn 1.7.2, joblib 1.6.0, gradio 6.34.0).

## Utilisation en local

```bash
python train.py     # télécharge les données, génère les figures, entraîne et sauvegarde le modèle
python app.py       # ouvre l'interface sur http://127.0.0.1:7860
```

Options de l'application :

```bash
python app.py --port 8080     # changer le port
python app.py --share         # ouvrir un lien public Gradio
```

## Utilisation dans Google Colab

1. Téléverser l'archive du projet dans Colab, puis la décompresser :

   ```python
   !unzip -q prediction_maladies_cardiaques.zip
   %cd prediction_maladies_cardiaques
   ```

2. Installer les dépendances et entraîner le modèle :

   ```python
   !pip install -q -r requirements.txt
   !python train.py
   ```

3. Lancer l'interface avec un lien partageable :

   ```python
   from app import lancer_application
   lancer_application(share=True)
   ```

   Colab affiche une adresse `https://....gradio.live` utilisable depuis un
   téléphone ou un autre onglet. `share=True` est activé automatiquement
   lorsque le module détecte Colab.

## Chaîne de traitement

1. **Prétraitement** (`preprocessing.py`) : `ColumnTransformer` qui standardise
   les variables continues (`age`, `trestbps`, `chol`, `thalach`, `oldpeak`,
   `ca`), encode en one-hot les modalités (`cp`, `restecg`, `slope`, `thal`) et
   laisse passer les binaires (`sex`, `fbs`, `exang`). Le tout est encapsulé
   dans un `Pipeline` : les paramètres sont appris sur le seul ensemble
   d'entraînement, donc sans fuite de données.
2. **Découpage** : 80 % entraînement / 20 % test, stratifié sur la cible
   (237 / 60 patients), graine fixée à 42.
3. **Validation croisée** : 5 plis stratifiés sur l'ensemble d'entraînement,
   avec exactitude, précision, rappel, F1 et ROC-AUC.
4. **Sélection** : le modèle retenu est celui dont le ROC-AUC moyen en
   validation croisée est le plus élevé. Il est réévalué sur l'ensemble de test
   puis sauvegardé dans `models/meilleur_modele.joblib`.

## Résultats (ensemble de test, 60 patients)

| Modèle | Exactitude | Précision | Rappel | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Régression logistique | 0.850 | 0.880 | 0.786 | 0.830 | 0.951 |
| **Forêt aléatoire** (retenu) | 0.817 | 0.840 | 0.750 | 0.792 | 0.931 |
| Gradient boosting | 0.833 | 0.846 | 0.786 | 0.815 | 0.900 |
| SVM (noyau RBF) | 0.850 | 0.880 | 0.786 | 0.830 | 0.959 |
| K plus proches voisins | 0.883 | 0.862 | 0.893 | 0.877 | 0.947 |

La forêt aléatoire est retenue sur le critère fixé à l'avance (ROC-AUC moyen en
validation croisée : 0.898, contre 0.891 pour la régression logistique et 0.877
pour le SVM). Le SVM obtient le meilleur ROC-AUC sur le test, mais choisir le
modèle sur l'ensemble de test reviendrait à optimiser sur les données qui
servent à le juger ; les scores de test restent donc une mesure honnête, pas un
critère de sélection. Les métriques complètes, pli par pli, sont dans
`models/metriques.json`.

## Variables du formulaire

| Champ | Type | Plage / modalités |
| --- | --- | --- |
| Âge | curseur | 20 à 100 ans |
| Sexe | bouton radio | Homme / Femme |
| Type de douleur thoracique | liste | angine typique, angine atypique, douleur non angineuse, asymptomatique |
| Tension artérielle au repos | curseur | 80 à 200 mm Hg |
| Cholestérol sérique | curseur | 100 à 600 mg/dl |
| Glycémie à jeun > 120 mg/dl | bouton radio | Oui / Non |
| ECG au repos | liste | normal, anomalie de l'onde ST-T, hypertrophie ventriculaire gauche probable |
| Fréquence cardiaque maximale | curseur | 60 à 220 bpm |
| Angine provoquée par l'effort | bouton radio | Oui / Non |
| Dépression ST induite par l'effort | curseur | 0.0 à 6.5 |
| Pente du segment ST | liste | ascendante, plate, descendante |
| Nombre de vaisseaux colorés | curseur | 0 à 3 |
| Thalassémie | liste | normal, défaut fixe, défaut réversible |

En sortie : la probabilité de maladie, une lecture en langage simple (risque
faible sous 30 %, modéré entre 30 % et 60 %, élevé au-dessus), et les
performances globales du modèle avec le tableau comparatif des cinq modèles.

## Avertissement

Le modèle est entraîné sur 297 patients d'un jeu de données public de 1988. Il
sert à illustrer une chaîne de machine learning : ce n'est pas un dispositif
médical et cela ne remplace pas un diagnostic par un médecin.
