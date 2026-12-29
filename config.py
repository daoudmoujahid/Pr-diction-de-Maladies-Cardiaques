"""Configuration centrale du projet de prédiction des maladies cardiaques.

Toutes les constantes partagées par les scripts du projet sont définies ici :
adresses des données, noms de colonnes, chemins des dossiers et libellés
français des variables catégorielles.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Chemins
# ---------------------------------------------------------------------------
RACINE = Path(__file__).resolve().parent
DOSSIER_DONNEES = RACINE / "data"
DOSSIER_FIGURES = RACINE / "figures"
DOSSIER_MODELES = RACINE / "models"

FICHIER_CACHE = DOSSIER_DONNEES / "heart_cleveland.csv"
FICHIER_SOURCE = DOSSIER_DONNEES / "source.txt"
FICHIER_MODELE = DOSSIER_MODELES / "meilleur_modele.joblib"
FICHIER_METRIQUES = DOSSIER_MODELES / "metriques.json"

# ---------------------------------------------------------------------------
# Source des données (UCI Machine Learning Repository, Cleveland, 303 lignes)
# La première adresse est la source d'origine, la seconde sert de secours.
# ---------------------------------------------------------------------------
URLS_DONNEES = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data",
    "https://archive.ics.uci.edu/static/public/45/data.csv",
)

DELAI_TELECHARGEMENT = 30  # secondes

# ---------------------------------------------------------------------------
# Colonnes du jeu de données
# ---------------------------------------------------------------------------
COLONNES = [
    "age",       # âge en années
    "sex",       # 1 = homme, 0 = femme
    "cp",        # type de douleur thoracique (1 à 4)
    "trestbps",  # tension artérielle au repos (mm Hg)
    "chol",      # cholestérol sérique (mg/dl)
    "fbs",       # glycémie à jeun > 120 mg/dl (1 = vrai)
    "restecg",   # résultat de l'ECG au repos (0 à 2)
    "thalach",   # fréquence cardiaque maximale atteinte
    "exang",     # angine provoquée par l'effort (1 = oui)
    "oldpeak",   # dépression ST induite par l'effort
    "slope",     # pente du segment ST à l'effort (1 à 3)
    "ca",        # nombre de vaisseaux principaux colorés (0 à 3)
    "thal",      # thalassémie (3, 6 ou 7)
    "num",       # diagnostic d'origine : 0 = sain, 1 à 4 = maladie
]

CIBLE = "maladie"  # variable cible binaire créée à partir de "num"

VARIABLES_NUMERIQUES = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
VARIABLES_CATEGORIELLES = ["cp", "restecg", "slope", "thal"]
VARIABLES_BINAIRES = ["sex", "fbs", "exang"]

COLONNES_ENTREE = (
    VARIABLES_NUMERIQUES[:5] + ["sex", "cp"] + ["trestbps", "chol", "fbs"]
    + ["restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"]
)
# L'ordre ci-dessus est celui du formulaire ; on le recalcule explicitement
# pour rester aligné sur l'ordre des colonnes du fichier source.
COLONNES_ENTREE = [c for c in COLONNES if c not in ("num", CIBLE)]

# ---------------------------------------------------------------------------
# Libellés français des modalités (utilisés par l'application Gradio)
# ---------------------------------------------------------------------------
LIBELLES_CP = {
    1: "Angine typique",
    2: "Angine atypique",
    3: "Douleur non angineuse",
    4: "Asymptomatique",
}

LIBELLES_RESTECG = {
    0: "Normal",
    1: "Anomalie de l'onde ST-T",
    2: "Hypertrophie ventriculaire gauche probable",
}

LIBELLES_SLOPE = {
    1: "Ascendante",
    2: "Plate",
    3: "Descendante",
}

LIBELLES_THAL = {
    3: "Normal",
    6: "Défaut fixe",
    7: "Défaut réversible",
}

LIBELLES_SEXE = {1: "Homme", 0: "Femme"}
LIBELLES_OUI_NON = {1: "Oui", 0: "Non"}

# ---------------------------------------------------------------------------
# Entraînement
# ---------------------------------------------------------------------------
GRAINE_ALEATOIRE = 42
PROPORTION_TEST = 0.20
NOMBRE_PLIS = 5
