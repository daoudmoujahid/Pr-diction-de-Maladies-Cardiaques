"""Entraînement, comparaison des modèles et sauvegarde du meilleur modèle.

Déroulé :
  1. téléchargement et nettoyage des données (data_loader.py) ;
  2. analyse exploratoire (eda.py) ;
  3. validation croisée de cinq modèles sur l'ensemble d'entraînement ;
  4. évaluation sur l'ensemble de test (exactitude, précision, rappel, F1,
     ROC-AUC, matrice de confusion) ;
  5. sélection du meilleur modèle selon le ROC-AUC moyen en validation croisée
     et sauvegarde avec joblib.

Usage : python train.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from config import (
    CIBLE,
    COLONNES_ENTREE,
    DOSSIER_FIGURES,
    DOSSIER_MODELES,
    FICHIER_METRIQUES,
    FICHIER_MODELE,
    GRAINE_ALEATOIRE,
    NOMBRE_PLIS,
    PROPORTION_TEST,
)
from data_loader import charger_donnees_propres
from eda import generer_figures
from preprocessing import construire_pipeline

METRIQUES = ["exactitude", "precision", "rappel", "f1", "roc_auc"]
NOMS_METRIQUES = {
    "exactitude": "Exactitude",
    "precision": "Précision",
    "rappel": "Rappel",
    "f1": "F1",
    "roc_auc": "ROC-AUC",
}


def definir_modeles() -> dict:
    """Les cinq modèles comparés, chacun dans son pipeline de prétraitement."""
    return {
        "Régression logistique": construire_pipeline(
            LogisticRegression(max_iter=2000, random_state=GRAINE_ALEATOIRE)
        ),
        "Forêt aléatoire": construire_pipeline(
            RandomForestClassifier(
                n_estimators=300, min_samples_leaf=2,
                random_state=GRAINE_ALEATOIRE, n_jobs=-1,
            )
        ),
        "Gradient boosting": construire_pipeline(
            GradientBoostingClassifier(random_state=GRAINE_ALEATOIRE)
        ),
        "SVM (noyau RBF)": construire_pipeline(
            SVC(probability=True, random_state=GRAINE_ALEATOIRE)
        ),
        "K plus proches voisins": construire_pipeline(
            KNeighborsClassifier(n_neighbors=7)
        ),
    }


def evaluer_sur_test(modele, X_test, y_test) -> dict:
    """Calcule les métriques et la matrice de confusion sur l'ensemble de test."""
    predictions = modele.predict(X_test)
    probabilites = modele.predict_proba(X_test)[:, 1]
    return {
        "exactitude": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "rappel": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilites)),
        "matrice_confusion": confusion_matrix(y_test, predictions).tolist(),
    }


def figure_comparaison(resultats: dict) -> str:
    """Diagramme en barres groupées des métriques de test par modèle."""
    DOSSIER_FIGURES.mkdir(parents=True, exist_ok=True)
    noms = list(resultats)
    largeur = 0.15
    positions = np.arange(len(noms))

    figure, axe = plt.subplots(figsize=(12, 5.5))
    for indice, metrique in enumerate(METRIQUES):
        valeurs = [resultats[nom]["test"][metrique] for nom in noms]
        axe.bar(
            positions + (indice - 2) * largeur, valeurs, largeur,
            label=NOMS_METRIQUES[metrique],
        )
    axe.set_xticks(positions)
    axe.set_xticklabels(noms, fontsize=9)
    axe.set_ylim(0.45, 1.02)
    axe.set_ylabel("Score sur l'ensemble de test")
    axe.set_title("Comparaison des modèles")
    axe.legend(
        ncol=5, frameon=False, fontsize=9,
        loc="upper center", bbox_to_anchor=(0.5, -0.09),
    )
    axe.spines[["top", "right"]].set_visible(False)
    chemin = DOSSIER_FIGURES / "06_comparaison_modeles.png"
    figure.tight_layout()
    figure.savefig(chemin, dpi=150)
    plt.close(figure)
    return str(chemin)


def figure_matrice_confusion(nom: str, matrice: list[list[int]]) -> str:
    """Matrice de confusion du modèle retenu."""
    DOSSIER_FIGURES.mkdir(parents=True, exist_ok=True)
    matrice_np = np.array(matrice)
    figure, axe = plt.subplots(figsize=(5.5, 4.8))
    axe.imshow(matrice_np, cmap="Blues")
    for i in range(2):
        for j in range(2):
            axe.text(
                j, i, str(matrice_np[i, j]), ha="center", va="center",
                fontsize=15, color="white" if matrice_np[i, j] > matrice_np.max() / 2 else "#222222",
            )
    axe.set_xticks([0, 1])
    axe.set_yticks([0, 1])
    axe.set_xticklabels(["Prédit sain", "Prédit malade"])
    axe.set_yticklabels(["Sain", "Malade"])
    axe.set_xlabel("Prédiction")
    axe.set_ylabel("Réalité")
    axe.set_title(f"Matrice de confusion — {nom}", fontsize=11)
    chemin = DOSSIER_FIGURES / "07_matrice_confusion.png"
    figure.tight_layout()
    figure.savefig(chemin, dpi=150)
    plt.close(figure)
    return str(chemin)


def figure_courbes_roc(modeles: dict, X_test, y_test) -> str:
    """Courbes ROC de tous les modèles sur l'ensemble de test."""
    DOSSIER_FIGURES.mkdir(parents=True, exist_ok=True)
    figure, axe = plt.subplots(figsize=(6.5, 5.5))
    for nom, modele in modeles.items():
        probabilites = modele.predict_proba(X_test)[:, 1]
        faux_positifs, vrais_positifs, _ = roc_curve(y_test, probabilites)
        aire = roc_auc_score(y_test, probabilites)
        axe.plot(faux_positifs, vrais_positifs, label=f"{nom} (AUC = {aire:.3f})")
    axe.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Hasard")
    axe.set_xlabel("Taux de faux positifs")
    axe.set_ylabel("Taux de vrais positifs")
    axe.set_title("Courbes ROC sur l'ensemble de test")
    axe.legend(frameon=False, fontsize=8, loc="lower right")
    axe.spines[["top", "right"]].set_visible(False)
    chemin = DOSSIER_FIGURES / "08_courbes_roc.png"
    figure.tight_layout()
    figure.savefig(chemin, dpi=150)
    plt.close(figure)
    return str(chemin)


def entrainer(utiliser_cache: bool = True) -> dict:
    """Exécute tout l'entraînement et renvoie le dictionnaire de métriques."""
    print("=" * 70)
    print("Prédiction des maladies cardiaques — entraînement")
    print("=" * 70)

    donnees, rapport, source = charger_donnees_propres(utiliser_cache=utiliser_cache)
    print(
        f"[données] {rapport['lignes_brutes']} lignes brutes, "
        f"{rapport['lignes_supprimees']} supprimées (valeurs manquantes), "
        f"{rapport['lignes_apres_nettoyage']} conservées "
        f"({rapport['sains']} sains / {rapport['malades']} malades)"
    )

    generer_figures(donnees)

    X = donnees[COLONNES_ENTREE]
    y = donnees[CIBLE]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=PROPORTION_TEST,
        stratify=y,
        random_state=GRAINE_ALEATOIRE,
    )
    print(f"[split] entraînement : {len(X_train)} lignes, test : {len(X_test)} lignes")

    validation = StratifiedKFold(
        n_splits=NOMBRE_PLIS, shuffle=True, random_state=GRAINE_ALEATOIRE
    )
    grille_scores = {
        "exactitude": "accuracy",
        "precision": "precision",
        "rappel": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    resultats: dict[str, dict] = {}
    modeles_entraines: dict = {}

    for nom, pipeline in definir_modeles().items():
        scores_cv = cross_validate(
            pipeline, X_train, y_train, cv=validation, scoring=grille_scores, n_jobs=-1
        )
        validation_croisee = {
            metrique: {
                "moyenne": float(np.mean(scores_cv[f"test_{metrique}"])),
                "ecart_type": float(np.std(scores_cv[f"test_{metrique}"])),
            }
            for metrique in METRIQUES
        }

        pipeline.fit(X_train, y_train)
        resultats[nom] = {
            "validation_croisee": validation_croisee,
            "test": evaluer_sur_test(pipeline, X_test, y_test),
        }
        modeles_entraines[nom] = pipeline

        test = resultats[nom]["test"]
        print(
            f"[modèle] {nom:<24} CV ROC-AUC = "
            f"{validation_croisee['roc_auc']['moyenne']:.3f} ± "
            f"{validation_croisee['roc_auc']['ecart_type']:.3f} | "
            f"test : exactitude {test['exactitude']:.3f}, "
            f"F1 {test['f1']:.3f}, ROC-AUC {test['roc_auc']:.3f}"
        )

    meilleur_nom = max(
        resultats, key=lambda nom: resultats[nom]["validation_croisee"]["roc_auc"]["moyenne"]
    )
    meilleur_modele = modeles_entraines[meilleur_nom]
    print(f"[sélection] meilleur modèle : {meilleur_nom}")

    DOSSIER_MODELES.mkdir(parents=True, exist_ok=True)
    joblib.dump(meilleur_modele, FICHIER_MODELE)
    print(f"[sauvegarde] modèle : {FICHIER_MODELE}")

    figure_comparaison(resultats)
    figure_matrice_confusion(meilleur_nom, resultats[meilleur_nom]["test"]["matrice_confusion"])
    figure_courbes_roc(modeles_entraines, X_test, y_test)

    metriques = {
        "date_entrainement": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_donnees": source,
        "lignes_brutes": rapport["lignes_brutes"],
        "lignes_supprimees_valeurs_manquantes": rapport["lignes_supprimees"],
        "lignes_apres_nettoyage": rapport["lignes_apres_nettoyage"],
        "repartition_classes": {"sains": rapport["sains"], "malades": rapport["malades"]},
        "graine_aleatoire": GRAINE_ALEATOIRE,
        "proportion_test": PROPORTION_TEST,
        "nombre_plis": NOMBRE_PLIS,
        "lignes_entrainement": int(len(X_train)),
        "lignes_test": int(len(X_test)),
        "meilleur_modele": meilleur_nom,
        "critere_selection": (
            "ROC-AUC moyen en validation croisée stratifiée à 5 plis sur l'ensemble "
            "d'entraînement"
        ),
        "metriques_meilleur_modele": resultats[meilleur_nom]["test"],
        "validation_croisee_meilleur_modele": resultats[meilleur_nom]["validation_croisee"],
        "modeles": resultats,
        "variables_entree": COLONNES_ENTREE,
    }

    with open(FICHIER_METRIQUES, "w", encoding="utf-8") as fichier:
        json.dump(metriques, fichier, ensure_ascii=False, indent=2)
    print(f"[sauvegarde] métriques : {FICHIER_METRIQUES}")

    print("\nRécapitulatif (ensemble de test) :")
    entete = f"{'Modèle':<24}{'Exact.':>8}{'Préc.':>8}{'Rappel':>8}{'F1':>8}{'AUC':>8}"
    print(entete)
    print("-" * len(entete))
    for nom, valeurs in resultats.items():
        test = valeurs["test"]
        print(
            f"{nom:<24}{test['exactitude']:>8.3f}{test['precision']:>8.3f}"
            f"{test['rappel']:>8.3f}{test['f1']:>8.3f}{test['roc_auc']:>8.3f}"
        )
    return metriques


if __name__ == "__main__":
    entrainer()
