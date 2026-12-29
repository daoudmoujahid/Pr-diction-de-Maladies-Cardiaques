"""Téléchargement et nettoyage du jeu de données cardiaque de Cleveland (UCI).

Aucun fichier de données n'est livré avec le projet : il est récupéré sur le
réseau au premier lancement, puis mis en cache localement pour les exécutions
suivantes. Si la source principale ne répond pas, une seconde adresse est
essayée avant de lever une erreur explicite.
"""

from __future__ import annotations

import io
import urllib.error
import urllib.request

import pandas as pd

from config import (
    COLONNES,
    CIBLE,
    DELAI_TELECHARGEMENT,
    DOSSIER_DONNEES,
    FICHIER_CACHE,
    FICHIER_SOURCE,
    URLS_DONNEES,
)


class ErreurTelechargement(RuntimeError):
    """Erreur levée quand une source de données ne peut pas être récupérée."""


def _telecharger(url: str, delai: int = DELAI_TELECHARGEMENT) -> bytes:
    """Récupère le contenu brut d'une URL en vérifiant le code HTTP."""
    requete = urllib.request.Request(
        url,
        headers={"User-Agent": "projet-prediction-maladies-cardiaques/1.0"},
    )
    try:
        with urllib.request.urlopen(requete, timeout=delai) as reponse:
            statut = getattr(reponse, "status", None) or reponse.getcode()
            contenu = reponse.read()
    except urllib.error.HTTPError as erreur:
        raise ErreurTelechargement(
            f"{url} a répondu HTTP {erreur.code} ({erreur.reason})"
        ) from erreur
    except urllib.error.URLError as erreur:
        raise ErreurTelechargement(f"{url} est injoignable : {erreur.reason}") from erreur
    except TimeoutError as erreur:
        raise ErreurTelechargement(
            f"{url} n'a pas répondu dans les {delai} secondes"
        ) from erreur

    if statut != 200:
        raise ErreurTelechargement(f"{url} a répondu HTTP {statut}")
    if not contenu.strip():
        raise ErreurTelechargement(f"{url} a renvoyé une réponse vide")
    return contenu


def _lire_csv(contenu: bytes) -> pd.DataFrame:
    """Lit le CSV de l'UCI, avec ou sans ligne d'en-tête selon la source."""
    texte = contenu.decode("utf-8", errors="replace")
    premiere_ligne = texte.lstrip().splitlines()[0].lower()
    avec_entete = premiere_ligne.startswith("age")

    if avec_entete:
        df = pd.read_csv(
            io.StringIO(texte),
            na_values=["?", " ?"],
            skipinitialspace=True,
        )
    else:
        df = pd.read_csv(
            io.StringIO(texte),
            header=None,
            names=COLONNES,
            na_values=["?", " ?"],
            skipinitialspace=True,
        )

    df.columns = [str(c).strip().lower() for c in df.columns]
    manquantes = [c for c in COLONNES if c not in df.columns]
    if manquantes:
        raise ErreurTelechargement(
            "Le fichier téléchargé ne contient pas les colonnes attendues "
            f"(manquantes : {', '.join(manquantes)})"
        )
    return df[COLONNES]


def telecharger_donnees(utiliser_cache: bool = True) -> tuple[pd.DataFrame, str]:
    """Renvoie le jeu de données brut et l'URL (ou le cache) utilisé."""
    if utiliser_cache and FICHIER_CACHE.exists():
        origine = FICHIER_SOURCE.read_text(encoding="utf-8").strip() if FICHIER_SOURCE.exists() else FICHIER_CACHE.name
        print(f"[données] Cache local utilisé : {FICHIER_CACHE} (origine : {origine})")
        return pd.read_csv(FICHIER_CACHE), origine

    erreurs: list[str] = []
    for url in URLS_DONNEES:
        print(f"[données] Téléchargement : {url}")
        try:
            contenu = _telecharger(url)
        except ErreurTelechargement as erreur:
            print(f"[données] Échec : {erreur}")
            erreurs.append(str(erreur))
            continue

        df = _lire_csv(contenu)
        DOSSIER_DONNEES.mkdir(parents=True, exist_ok=True)
        df.to_csv(FICHIER_CACHE, index=False)
        FICHIER_SOURCE.write_text(url + "\n", encoding="utf-8")
        print(f"[données] {len(df)} lignes récupérées depuis {url}")
        return df, url

    raise RuntimeError(
        "Impossible de récupérer le jeu de données cardiaque. "
        "Sources essayées :\n  - " + "\n  - ".join(erreurs)
    )


def nettoyer_donnees(df_brut: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Nettoie les données brutes et construit la cible binaire."""
    df = df_brut.copy()

    for colonne in COLONNES:
        df[colonne] = pd.to_numeric(df[colonne], errors="coerce")

    valeurs_manquantes = {
        colonne: int(df[colonne].isna().sum())
        for colonne in COLONNES
        if df[colonne].isna().any()
    }

    lignes_brutes = len(df)
    df = df.dropna().reset_index(drop=True)
    lignes_supprimees = lignes_brutes - len(df)

    # Diagnostic d'origine : 0 = pas de maladie, 1 à 4 = maladie présente.
    df[CIBLE] = (df["num"] > 0).astype(int)
    df = df.drop(columns=["num"])

    # Typage propre : entiers pour les variables binaires et catégorielles.
    for colonne in ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]:
        df[colonne] = df[colonne].astype(int)
    df["oldpeak"] = df["oldpeak"].astype(float)

    rapport = {
        "lignes_brutes": lignes_brutes,
        "valeurs_manquantes": valeurs_manquantes,
        "lignes_supprimees": lignes_supprimees,
        "lignes_apres_nettoyage": len(df),
        "malades": int((df[CIBLE] == 1).sum()),
        "sains": int((df[CIBLE] == 0).sum()),
    }
    return df, rapport


def charger_donnees_propres(
    utiliser_cache: bool = True,
) -> tuple[pd.DataFrame, dict, str]:
    """Chaîne complète : téléchargement, nettoyage, rapport."""
    df_brut, source = telecharger_donnees(utiliser_cache=utiliser_cache)
    df, rapport = nettoyer_donnees(df_brut)
    rapport["source"] = source
    return df, rapport, source


if __name__ == "__main__":
    donnees, infos, source = charger_donnees_propres()
    print(f"\nSource : {source}")
    for cle, valeur in infos.items():
        print(f"  {cle} : {valeur}")
    print("\nAperçu :")
    print(donnees.head())
