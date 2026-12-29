"""Prétraitement des variables dans un pipeline scikit-learn.

Le codage des variables catégorielles et la standardisation sont placés dans
un ``ColumnTransformer`` lui-même encapsulé dans un ``Pipeline`` : ils sont
donc appris sur le seul ensemble d'entraînement, sans fuite de données.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import VARIABLES_BINAIRES, VARIABLES_CATEGORIELLES, VARIABLES_NUMERIQUES


def construire_preprocesseur() -> ColumnTransformer:
    """Standardise les variables continues, encode les modalités, laisse passer les binaires."""
    return ColumnTransformer(
        transformers=[
            ("numeriques", StandardScaler(), VARIABLES_NUMERIQUES),
            (
                "categorielles",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                VARIABLES_CATEGORIELLES,
            ),
            ("binaires", "passthrough", VARIABLES_BINAIRES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def construire_pipeline(modele) -> Pipeline:
    """Associe le prétraitement à un estimateur scikit-learn."""
    return Pipeline(
        steps=[
            ("preprocesseur", construire_preprocesseur()),
            ("modele", modele),
        ]
    )
