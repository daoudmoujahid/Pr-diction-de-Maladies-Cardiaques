"""Interface Gradio de prédiction du risque de maladie cardiaque.

Lancement local :
    python app.py

Lancement dans Google Colab (lien public partageable) :
    from app import lancer_application
    lancer_application(share=True)

L'application charge le modèle sauvegardé par train.py ainsi que les métriques
globales, et renvoie pour chaque patient une probabilité de maladie, une
lecture en langage simple et les performances du modèle.
"""

from __future__ import annotations

import argparse
import json
import sys

import gradio as gr
import joblib
import pandas as pd

from config import (
    COLONNES_ENTREE,
    DOSSIER_MODELES,
    FICHIER_METRIQUES,
    FICHIER_MODELE,
    LIBELLES_CP,
    LIBELLES_OUI_NON,
    LIBELLES_RESTECG,
    LIBELLES_SEXE,
    LIBELLES_SLOPE,
    LIBELLES_THAL,
)

MESSAGE_MODELE_ABSENT = (
    "Le modèle n'a pas encore été entraîné. Lancez d'abord `python train.py` "
    "dans le dossier du projet, puis relancez l'application."
)

AVERTISSEMENT = (
    "> **Avertissement** : cette estimation provient d'un modèle statistique "
    "entraîné sur 297 patients du jeu de données public de Cleveland. Ce n'est "
    "pas un diagnostic médical et cela ne remplace pas l'avis d'un médecin."
)


# ---------------------------------------------------------------------------
# Chargement des ressources
# ---------------------------------------------------------------------------
def charger_modele():
    if not FICHIER_MODELE.exists():
        raise FileNotFoundError(MESSAGE_MODELE_ABSENT)
    return joblib.load(FICHIER_MODELE)


def charger_metriques() -> dict:
    if not FICHIER_METRIQUES.exists():
        raise FileNotFoundError(MESSAGE_MODELE_ABSENT)
    with open(FICHIER_METRIQUES, encoding="utf-8") as fichier:
        return json.load(fichier)


def tableau_metriques(metriques: dict) -> pd.DataFrame:
    lignes = []
    for nom, valeurs in metriques["modeles"].items():
        test = valeurs["test"]
        lignes.append(
            [
                nom,
                round(test["exactitude"], 3),
                round(test["precision"], 3),
                round(test["rappel"], 3),
                round(test["f1"], 3),
                round(test["roc_auc"], 3),
            ]
        )
    return pd.DataFrame(
        lignes,
        columns=["Modèle", "Exactitude", "Précision", "Rappel", "F1", "ROC-AUC"],
    )


def resume_global(metriques: dict) -> str:
    meilleur = metriques["meilleur_modele"]
    test = metriques["metriques_meilleur_modele"]
    cv = metriques["validation_croisee_meilleur_modele"]
    return (
        f"### Modèle retenu : {meilleur}\n\n"
        f"Entraîné sur **{metriques['lignes_apres_nettoyage']} patients** "
        f"({metriques['repartition_classes']['malades']} malades, "
        f"{metriques['repartition_classes']['sains']} sains), "
        f"test sur {metriques['lignes_test']} patients jamais vus.\n\n"
        f"| Métrique | Validation croisée (5 plis) | Test |\n"
        f"| --- | --- | --- |\n"
        f"| Exactitude | {cv['exactitude']['moyenne']:.3f} | {test['exactitude']:.3f} |\n"
        f"| Précision | {cv['precision']['moyenne']:.3f} | {test['precision']:.3f} |\n"
        f"| Rappel | {cv['rappel']['moyenne']:.3f} | {test['rappel']:.3f} |\n"
        f"| F1 | {cv['f1']['moyenne']:.3f} | {test['f1']:.3f} |\n"
        f"| ROC-AUC | {cv['roc_auc']['moyenne']:.3f} | {test['roc_auc']:.3f} |\n\n"
        + AVERTISSEMENT
    )


def lecture_resultat(probabilite: float) -> str:
    """Traduit une probabilité en phrase compréhensible."""
    pourcentage = probabilite * 100
    if probabilite < 0.30:
        niveau = "faible"
        commentaire = (
            "Le profil saisi ressemble surtout aux patients sans maladie "
            "coronarienne du jeu de données."
        )
    elif probabilite < 0.60:
        niveau = "modéré"
        commentaire = (
            "Le profil est intermédiaire : certains facteurs vont dans le sens "
            "d'un risque, d'autres non."
        )
    else:
        niveau = "élevé"
        commentaire = (
            "Le profil ressemble surtout aux patients diagnostiqués malades. "
            "Un avis médical rapide est recommandé."
        )
    return (
        f"**Risque estimé : {pourcentage:.1f} % — niveau {niveau}.**\n\n"
        f"{commentaire} Cette probabilité est celle du modèle, pas une certitude : "
        f"elle indique une tendance, à confronter à un examen clinique."
    )


# ---------------------------------------------------------------------------
# Prédiction
# ---------------------------------------------------------------------------
def predire_profil(
    modele,
    age, sexe, cp, trestbps, chol, fbs, restecg,
    thalach, exang, oldpeak, slope, ca, thal,
):
    """Construit le profil du patient et renvoie la probabilité et sa lecture."""
    patient = pd.DataFrame(
        [[
            age, int(sexe), int(cp), trestbps, chol, int(fbs), int(restecg),
            thalach, int(exang), oldpeak, int(slope), int(ca), int(thal),
        ]],
        columns=COLONNES_ENTREE,
    )
    probabilite = float(modele.predict_proba(patient)[0, 1])
    return (
        {"Maladie probable": probabilite, "Pas de maladie": 1 - probabilite},
        lecture_resultat(probabilite),
    )


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------
def construire_interface() -> gr.Blocks:
    modele = charger_modele()
    metriques = charger_metriques()
    comparaison = tableau_metriques(metriques)

    def predire(*valeurs):
        return predire_profil(modele, *valeurs)

    with gr.Blocks(title="Prédiction de Maladies Cardiaques") as interface:
        gr.Markdown(
            "# Prédiction de Maladies Cardiaques\n"
            "Application de machine learning qui estime le risque de maladie "
            "coronarienne à partir de treize mesures cliniques courantes. "
            "Renseignez le profil du patient puis lancez l'évaluation."
        )

        with gr.Row():
            with gr.Column(scale=3):
                gr.Markdown("### Profil du patient")
                with gr.Row():
                    age = gr.Slider(
                        20, 100, value=55, step=1,
                        label="Âge (années)",
                    )
                    sexe = gr.Radio(
                        choices=[(LIBELLES_SEXE[1], 1), (LIBELLES_SEXE[0], 0)],
                        value=1, label="Sexe",
                    )
                with gr.Row():
                    cp = gr.Dropdown(
                        choices=[(texte, code) for code, texte in LIBELLES_CP.items()],
                        value=1,
                        label="Type de douleur thoracique",
                    )
                    restecg = gr.Dropdown(
                        choices=[(texte, code) for code, texte in LIBELLES_RESTECG.items()],
                        value=0,
                        label="ECG au repos",
                    )
                with gr.Row():
                    trestbps = gr.Slider(
                        80, 200, value=130, step=1,
                        label="Tension artérielle au repos (mm Hg)",
                    )
                    chol = gr.Slider(
                        100, 600, value=240, step=1,
                        label="Cholestérol sérique (mg/dl)",
                    )
                with gr.Row():
                    fbs = gr.Radio(
                        choices=[(LIBELLES_OUI_NON[1], 1), (LIBELLES_OUI_NON[0], 0)],
                        value=0, label="Glycémie à jeun > 120 mg/dl",
                    )
                    exang = gr.Radio(
                        choices=[(LIBELLES_OUI_NON[1], 1), (LIBELLES_OUI_NON[0], 0)],
                        value=0, label="Angine provoquée par l'effort",
                    )
                with gr.Row():
                    thalach = gr.Slider(
                        60, 220, value=150, step=1,
                        label="Fréquence cardiaque maximale atteinte",
                    )
                    oldpeak = gr.Slider(
                        0.0, 6.5, value=1.0, step=0.1,
                        label="Dépression ST induite par l'effort",
                    )
                with gr.Row():
                    slope = gr.Dropdown(
                        choices=[(texte, code) for code, texte in LIBELLES_SLOPE.items()],
                        value=2,
                        label="Pente du segment ST à l'effort",
                    )
                    ca = gr.Slider(
                        0, 3, value=0, step=1,
                        label="Nombre de vaisseaux principaux colorés",
                    )
                thal = gr.Dropdown(
                    choices=[(texte, code) for code, texte in LIBELLES_THAL.items()],
                    value=3,
                    label="Thalassémie",
                )

                with gr.Row():
                    bouton = gr.Button("Évaluer le risque", variant="primary")
                    reinitialiser = gr.Button("Réinitialiser")

            with gr.Column(scale=2):
                gr.Markdown("### Résultat")
                score = gr.Label(label="Probabilité estimée", num_top_classes=2)
                lecture = gr.Markdown(
                    "Renseignez le profil du patient, puis cliquez sur "
                    "**Évaluer le risque** pour obtenir une estimation."
                )

        gr.Markdown("---")
        with gr.Accordion("Performances du modèle et comparaison", open=False):
            gr.Markdown(resume_global(metriques))
            gr.Dataframe(
                value=comparaison,
                label="Comparaison des cinq modèles sur l'ensemble de test",
                interactive=False,
                wrap=True,
            )

        entrees = [
            age, sexe, cp, trestbps, chol, fbs, restecg,
            thalach, exang, oldpeak, slope, ca, thal,
        ]
        bouton.click(predire, inputs=entrees, outputs=[score, lecture])
        reinitialiser.click(
            lambda: (
                (55, 1, 1, 130, 240, 0, 0, 150, 0, 1.0, 2, 0, 3)
                + (None, "")
            ),
            inputs=None,
            outputs=entrees + [score, lecture],
        )
    return interface


def lancer_application(share: bool | None = None, port: int | None = None) -> None:
    """Lance l'interface ; dans Colab, active par défaut le lien partageable."""
    if share is None:
        share = "google.colab" in sys.modules
    interface = construire_interface()
    interface.launch(share=share, server_port=port)


if __name__ == "__main__":
    parseur = argparse.ArgumentParser(
        description="Interface de prédiction du risque de maladie cardiaque"
    )
    parseur.add_argument(
        "--share", action="store_true",
        help="Ouvre un lien public Gradio (utile depuis Colab ou un serveur distant)",
    )
    parseur.add_argument(
        "--port", type=int, default=None, help="Port d'écoute (7860 par défaut)"
    )
    arguments = parseur.parse_args()

    if not FICHIER_MODELE.exists():
        raise SystemExit(MESSAGE_MODELE_ABSENT)
    lancer_application(share=arguments.share, port=arguments.port)
