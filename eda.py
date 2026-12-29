"""Analyse exploratoire : quelques figures enregistrées dans figures/.

Les figures servent de support visuel au projet (elles ne sont pas un rapport) :
répartition de la cible, distributions des variables, corrélations et taux de
maladie par modalité.
"""

from __future__ import annotations

import textwrap

import matplotlib

matplotlib.use("Agg")  # exécution sans écran (Colab, serveur, test headless)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import (
    CIBLE,
    DOSSIER_FIGURES,
    LIBELLES_CP,
    LIBELLES_RESTECG,
    LIBELLES_SLOPE,
    LIBELLES_THAL,
    VARIABLES_NUMERIQUES,
)

COULEURS = {0: "#2f6f9f", 1: "#c0392b"}
NOMS_CLASSES = {0: "Pas de maladie", 1: "Maladie"}


def _preparer_dossier() -> None:
    DOSSIER_FIGURES.mkdir(parents=True, exist_ok=True)


def figure_repartition_cible(df: pd.DataFrame) -> str:
    """Effectifs des deux classes."""
    _preparer_dossier()
    effectifs = df[CIBLE].value_counts().sort_index()
    figure, axe = plt.subplots(figsize=(6, 4))
    barres = axe.bar(
        [NOMS_CLASSES[i] for i in effectifs.index],
        effectifs.values,
        color=[COULEURS[i] for i in effectifs.index],
        width=0.55,
    )
    total = effectifs.sum()
    for barre, valeur in zip(barres, effectifs.values):
        axe.text(
            barre.get_x() + barre.get_width() / 2,
            valeur + 3,
            f"{valeur} ({valeur / total:.1%})",
            ha="center",
            fontsize=10,
        )
    axe.set_title("Répartition de la variable cible")
    axe.set_ylabel("Nombre de patients")
    axe.set_ylim(0, effectifs.max() * 1.18)
    axe.spines[["top", "right"]].set_visible(False)
    chemin = DOSSIER_FIGURES / "01_repartition_cible.png"
    figure.tight_layout()
    figure.savefig(chemin, dpi=150)
    plt.close(figure)
    return str(chemin)


def figure_histogrammes(df: pd.DataFrame) -> str:
    """Distribution des variables continues selon la classe."""
    _preparer_dossier()
    colonnes = [c for c in VARIABLES_NUMERIQUES if c in df.columns][:6]
    figure, axes = plt.subplots(2, 3, figsize=(13, 7))
    for axe, colonne in zip(axes.ravel(), colonnes):
        for classe in (0, 1):
            axe.hist(
                df.loc[df[CIBLE] == classe, colonne],
                bins=15,
                alpha=0.6,
                color=COULEURS[classe],
                label=NOMS_CLASSES[classe],
                edgecolor="white",
            )
        axe.set_title(colonne)
        axe.set_ylabel("Effectif")
        axe.spines[["top", "right"]].set_visible(False)
    for axe in axes.ravel()[len(colonnes):]:
        axe.set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=9)
    figure.suptitle("Distribution des variables numériques selon le diagnostic", fontsize=13)
    chemin = DOSSIER_FIGURES / "02_histogrammes_variables.png"
    figure.tight_layout()
    figure.savefig(chemin, dpi=150)
    plt.close(figure)
    return str(chemin)


def figure_correlations(df: pd.DataFrame) -> str:
    """Matrice de corrélation des variables numériques et de la cible."""
    _preparer_dossier()
    colonnes = [c for c in df.columns if df[c].dtype != object]
    matrice = df[colonnes].corr()

    figure, axe = plt.subplots(figsize=(9, 7.5))
    image = axe.imshow(matrice.values, cmap="RdBu_r", vmin=-1, vmax=1)
    axe.set_xticks(range(len(colonnes)))
    axe.set_yticks(range(len(colonnes)))
    axe.set_xticklabels(colonnes, rotation=90, fontsize=8)
    axe.set_yticklabels(colonnes, fontsize=8)
    for i in range(len(colonnes)):
        for j in range(len(colonnes)):
            valeur = matrice.values[i, j]
            axe.text(
                j, i, f"{valeur:.2f}", ha="center", va="center",
                fontsize=6.5,
                color="white" if abs(valeur) > 0.55 else "#222222",
            )
    figure.colorbar(image, ax=axe, fraction=0.046, pad=0.03)
    axe.set_title("Matrice de corrélation")
    chemin = DOSSIER_FIGURES / "03_matrice_correlation.png"
    figure.tight_layout()
    figure.savefig(chemin, dpi=150)
    plt.close(figure)
    return str(chemin)


def figure_taux_par_modalite(df: pd.DataFrame) -> str:
    """Taux de maladie observé pour chaque modalité des variables catégorielles."""
    _preparer_dossier()
    variables = [
        ("cp", LIBELLES_CP, "Type de douleur thoracique"),
        ("restecg", LIBELLES_RESTECG, "ECG au repos"),
        ("slope", LIBELLES_SLOPE, "Pente du segment ST"),
        ("thal", LIBELLES_THAL, "Thalassémie"),
    ]
    figure, axes = plt.subplots(2, 2, figsize=(13, 8))
    for axe, (variable, libelles, titre) in zip(axes.ravel(), variables):
        taux = df.groupby(variable)[CIBLE].agg(["mean", "count"]).sort_index()
        etiquettes = [
            textwrap.fill(libelles.get(int(i), str(i)), 20) + f"\n(n={int(n)})"
            for i, n in zip(taux.index, taux["count"])
        ]
        barres = axe.bar(
            range(len(taux)), taux["mean"].values, color="#2f6f9f", width=0.6
        )
        for barre, valeur in zip(barres, taux["mean"].values):
            axe.text(
                barre.get_x() + barre.get_width() / 2,
                valeur + 0.02,
                f"{valeur:.0%}",
                ha="center",
                fontsize=9,
            )
        axe.set_xticks(range(len(taux)))
        axe.set_xticklabels(etiquettes, fontsize=8)
        axe.set_ylim(0, 1.12)
        axe.set_ylabel("Taux de maladie")
        axe.set_title(titre, fontsize=10)
        axe.spines[["top", "right"]].set_visible(False)
    figure.suptitle("Taux de maladie par modalité", fontsize=13)
    chemin = DOSSIER_FIGURES / "04_taux_par_modalite.png"
    figure.tight_layout()
    figure.savefig(chemin, dpi=150)
    plt.close(figure)
    return str(chemin)


def figure_boites(df: pd.DataFrame) -> str:
    """Boîtes à moustaches de deux variables clés selon le diagnostic."""
    _preparer_dossier()
    variables = [("thalach", "Fréquence cardiaque maximale"), ("oldpeak", "Dépression ST à l'effort")]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for axe, (variable, titre) in zip(axes, variables):
        donnees = [df.loc[df[CIBLE] == classe, variable].values for classe in (0, 1)]
        boite = axe.boxplot(
            donnees, patch_artist=True, widths=0.5,
            tick_labels=[NOMS_CLASSES[0], NOMS_CLASSES[1]],
        )
        for patch, classe in zip(boite["boxes"], (0, 1)):
            patch.set_facecolor(COULEURS[classe])
            patch.set_alpha(0.65)
        axe.set_title(titre, fontsize=10)
        axe.spines[["top", "right"]].set_visible(False)
    figure.suptitle("Variables discriminantes selon le diagnostic", fontsize=13)
    chemin = DOSSIER_FIGURES / "05_boites_variables.png"
    figure.tight_layout()
    figure.savefig(chemin, dpi=150)
    plt.close(figure)
    return str(chemin)


def generer_figures(df: pd.DataFrame) -> list[str]:
    """Produit toutes les figures de l'analyse exploratoire."""
    chemins = [
        figure_repartition_cible(df),
        figure_histogrammes(df),
        figure_correlations(df),
        figure_taux_par_modalite(df),
        figure_boites(df),
    ]
    for chemin in chemins:
        print(f"[EDA] Figure enregistrée : {chemin}")
    return chemins


if __name__ == "__main__":
    from data_loader import charger_donnees_propres

    donnees, _, _ = charger_donnees_propres()
    generer_figures(donnees)
