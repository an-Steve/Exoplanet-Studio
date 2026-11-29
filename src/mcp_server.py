"""Serveur MCP du projet — Astronomie (NASA Exoplanet Archive).

Il expose TOUS les outils de l'assistant (aucun outil n'est défini dans l'agent).
Lancé par le client en transport stdio :
    python src/mcp_server.py

RÈGLE STRICTE : ne JAMAIS utiliser print() ici, car stdout est le canal du protocole MCP.
Voir docs/03_architecture.md, section 4.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

SRC = Path(__file__).resolve().parent
RACINE = SRC.parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

load_dotenv(RACINE / ".env")

import rag  # noqa: E402

mcp = FastMCP("analyste-astronomie")


def _resumer_df_leger(df: pd.DataFrame, max_lignes: int = 5) -> str:
    """Version légère et compacte (sans import Plotly) adaptée à une fenêtre de contexte de 4096 tokens."""
    max_lignes = max(1, min(int(max_lignes), 15))
    lignes: list[str] = [
        f"Dimensions : {len(df)} lignes x {len(df.columns)} colonnes.",
        f"Colonnes EXACTES : {', '.join(df.columns.tolist())}",
        "",
        "### Colonnes numériques (nom | %NA | min | médiane | moyenne | max)",
    ]
    for col in df.select_dtypes(include="number").columns:
        s = df[col]
        na = s.isna().mean() * 100
        lignes.append(
            f"- `{col}` ({s.dtype}, {na:.0f}% NA) : "
            f"min={s.min():.2f}, med={s.median():.2f}, moy={s.mean():.2f}, max={s.max():.2f}"
        )
    cols_cat = df.select_dtypes(exclude="number").columns.tolist()
    if cols_cat:
        lignes.append("\n### Colonnes catégorielles (top 4 modalités)")
        for col in cols_cat:
            na = df[col].isna().mean() * 100
            top = df[col].value_counts(dropna=True).head(4)
            resume_top = ", ".join(f"{k} ({v})" for k, v in top.items())
            lignes.append(f"- `{col}` ({na:.0f}% NA, {df[col].nunique(dropna=True)} uniq) : {resume_top}")
    lignes.append(f"\n### Échantillon aléatoire reproductible ({min(max_lignes, len(df))} lignes, seed=42)")
    cols_ech = [c for c in ["pl_name", "discoverymethod", "disc_year", "pl_orbper", "pl_rade", "pl_bmasse", "pl_bmassprov", "pl_eqt", "sy_dist"] if c in df.columns]
    lignes.append(df[cols_ech].sample(n=min(max_lignes, len(df)), random_state=42).to_string(index=False, max_colwidth=22))
    return "\n".join(lignes)

# Chargement unique du dataset au démarrage du serveur MCP
_DATASET_ENV = os.getenv("DATASET_PATH", "data/exoplanets.csv")
_DATASET_PATH = (RACINE / _DATASET_ENV) if not Path(_DATASET_ENV).is_absolute() else Path(_DATASET_ENV)
_DF: pd.DataFrame | None = None
_DATASET_ERREUR: str | None = None

try:
    _DF = pd.read_csv(_DATASET_PATH)
except Exception as exc:  # noqa: BLE001
    _DATASET_ERREUR = f"Impossible de charger le dataset ({_DATASET_PATH}) : {exc}"

OPERATIONS_AUTORISEES = {
    "mean",
    "median",
    "min",
    "max",
    "sum",
    "count",
    "std",
    "nunique",
    "value_counts",
}

OPERATEURS_FILTRE = {"==", "!=", ">", ">=", "<", "<=", "contains"}


def _verifier_df() -> tuple[pd.DataFrame | None, str | None]:
    if _DF is None:
        return None, _DATASET_ERREUR or "Dataset non chargé."
    return _DF, None


@mcp.tool()
def resumer_dataset(max_lignes: int = 5) -> str:
    """Renvoie un résumé compact du dataset NASA Exoplanet Archive (exoplanètes confirmées).

    Contenu renvoyé : dimensions (lignes x colonnes), noms exacts et types des colonnes,
    taux de valeurs manquantes, statistiques descriptives des colonnes numériques,
    top modalités des colonnes catégorielles et un échantillon aléatoire reproductible.

    Quand l'utiliser : en premier pour découvrir les noms exacts des colonnes et les ordres
    de grandeur avant d'appeler `statistiques` ou `filtrer_et_compter`, ou pour préparer
    une recommandation de visualisation.

    Arguments :
        max_lignes: nombre de lignes d'échantillon à afficher (borné automatiquement entre 1 et 15).
    """
    df, err = _verifier_df()
    if err or df is None:
        return f"Erreur : {err}"
    try:
        n = max(1, min(int(max_lignes), 15))
    except (TypeError, ValueError):
        return "Erreur : `max_lignes` doit être un entier compris entre 1 et 15."
    return _resumer_df_leger(df, max_lignes=n)


@mcp.tool()
def statistiques(
    colonne: str,
    operation: str = "mean",
    groupe_par: str | None = None,
    top_n: int = 15,
) -> str:
    """Calcule une statistique exacte sur une colonne du dataset NASA Exoplanet Archive,
    éventuellement regroupée par une colonne catégorielle.

    Quand l'utiliser : pour toute question chiffrée (moyenne, médiane, min, max, somme,
    nombre de valeurs non nulles, écart-type, nombre de valeurs distinctes ou distribution
    des modalités) sur les exoplanètes. Ne jamais inventer un chiffre sans appeler cet outil.

    Arguments :
        colonne: nom exact d'une colonne du dataset (ex: 'pl_rade', 'pl_bmasse', 'pl_eqt',
                 'pl_orbper', 'sy_dist', 'disc_year', 'discoverymethod', 'disc_facility').
        operation: opération parmi la liste fermée :
                   'mean', 'median', 'min', 'max', 'sum', 'count', 'std', 'nunique', 'value_counts'.
        groupe_par: nom exact facultatif d'une colonne de regroupement (ex: 'discoverymethod',
                    'disc_locale', 'disc_year', 'pl_bmassprov', 'disc_facility').
        top_n: nombre maximal de lignes renvoyées en cas de regroupement ou value_counts
               (borné entre 1 et 30).
    """
    df, err = _verifier_df()
    if err or df is None:
        return f"Erreur : {err}"

    if colonne not in df.columns:
        return (
            f"Erreur : la colonne '{colonne}' n'existe pas. "
            f"Colonnes disponibles : {', '.join(df.columns.tolist())}."
        )

    op = (operation or "").strip().lower()
    if op not in OPERATIONS_AUTORISEES:
        return (
            f"Erreur : opération '{operation}' non autorisée. "
            f"Opérations autorisées : {', '.join(sorted(OPERATIONS_AUTORISEES))}."
        )

    if groupe_par is not None and str(groupe_par).strip() != "":
        groupe_par = str(groupe_par).strip()
        if groupe_par not in df.columns:
            return (
                f"Erreur : la colonne de regroupement '{groupe_par}' n'existe pas. "
                f"Colonnes disponibles : {', '.join(df.columns.tolist())}."
            )
    else:
        groupe_par = None

    try:
        limite = max(1, min(int(top_n), 30))
    except (TypeError, ValueError):
        return "Erreur : `top_n` doit être un entier compris entre 1 et 30."

    ops_numeriques = {"mean", "median", "min", "max", "sum", "std"}
    est_numerique = pd.api.types.is_numeric_dtype(df[colonne])
    if op in ops_numeriques and not est_numerique:
        return (
            f"Erreur : l'opération '{op}' nécessite une colonne numérique, "
            f"or '{colonne}' est de type '{df[colonne].dtype}'. "
            "Utilisez 'count', 'nunique' ou 'value_counts' pour une colonne catégorielle."
        )

    try:
        if op == "value_counts":
            if groupe_par:
                serie = df.groupby(groupe_par)[colonne].value_counts().head(limite)
                return f"Distribution de `{colonne}` regroupée par `{groupe_par}` (top {limite}) :\n{serie.to_string()}"
            vc = df[colonne].value_counts(dropna=False).head(limite)
            pct = (vc / len(df) * 100).round(2)
            table = pd.DataFrame({"effectif": vc, "part_%": pct})
            return (
                f"Répartition de `{colonne}` (sur {len(df)} exoplanètes, top {limite}) :\n"
                f"{table.to_string()}"
            )

        if groupe_par:
            grp = df.groupby(groupe_par, dropna=True)[colonne]
            res_serie = getattr(grp, op)()
            res_serie = res_serie.dropna().sort_values(ascending=False)
            total_groupes = len(res_serie)
            affiche = res_serie.head(limite)
            if pd.api.types.is_float_dtype(affiche):
                affiche = affiche.round(4)
            info_tronc = f" (top {limite} sur {total_groupes} groupes)" if total_groupes > limite else ""
            return (
                f"Statistique `{op}` de `{colonne}` regroupée par `{groupe_par}`{info_tronc} :\n"
                f"{affiche.to_string()}"
            )

        # Calcul global sans regroupement
        serie = df[colonne]
        val = getattr(serie, op)()
        n_valides = int(serie.notna().sum())
        n_manquants = int(serie.isna().sum())
        val_fmt = f"{float(val):.4f}" if isinstance(val, float) else str(val)
        return (
            f"Statistique globale `{op}` sur `{colonne}` : {val_fmt} "
            f"(calculé sur {n_valides} valeurs non nulles, {n_manquants} manquantes)."
        )
    except Exception as exc:  # noqa: BLE001
        return f"Erreur lors du calcul de `{op}` sur `{colonne}` : {exc}"


@mcp.tool()
def filtrer_et_compter(
    colonne: str,
    operateur: str,
    valeur: str,
    colonne_stats: str | None = None,
    operation: str = "count",
) -> str:
    """Filtre le dataset NASA Exoplanet Archive selon une condition simple puis calcule un effectif
    ou une statistique sur le sous-ensemble filtré.

    Quand l'utiliser : pour répondre à des questions conditionnelles comme
    « Combien d'exoplanètes ont un rayon inférieur à 2 rayons terrestres ? »,
    « Combien d'exoplanètes ont été découvertes après 2020 ? », ou
    « Quelle est la température moyenne des planètes découvertes par Transit ? ».

    Arguments :
        colonne: nom exact de la colonne filtrée (ex: 'pl_rade', 'disc_year', 'discoverymethod', 'pl_eqt').
        operateur: opérateur parmi '==', '!=', '>', '>=', '<', '<=', 'contains'.
        valeur: valeur de comparaison sous forme de chaîne (convertie en nombre si la colonne est numérique).
        colonne_stats: colonne optionnelle sur laquelle calculer `operation` après filtrage
                       (par défaut, compte les lignes correspondantes).
        operation: opération à appliquer sur le sous-ensemble ('count', 'mean', 'median', 'min', 'max', 'sum', 'std').
    """
    df, err = _verifier_df()
    if err or df is None:
        return f"Erreur : {err}"

    if colonne not in df.columns:
        return (
            f"Erreur : la colonne '{colonne}' n'existe pas. "
            f"Colonnes disponibles : {', '.join(df.columns.tolist())}."
        )

    op_cmp = (operateur or "").strip()
    if op_cmp not in OPERATEURS_FILTRE:
        return (
            f"Erreur : opérateur '{operateur}' non autorisé. "
            f"Opérateurs autorisés : {', '.join(sorted(OPERATEURS_FILTRE))}."
        )

    op_stat = (operation or "count").strip().lower()
    if op_stat not in {"count", "mean", "median", "min", "max", "sum", "std"}:
        return (
            f"Erreur : opération '{operation}' non autorisée pour filtrer_et_compter. "
            "Opérations autorisées : count, mean, median, min, max, sum, std."
        )

    serie = df[colonne]
    est_num = pd.api.types.is_numeric_dtype(serie)

    try:
        if est_num:
            if op_cmp == "contains":
                return f"Erreur : l'opérateur 'contains' ne s'applique qu'aux colonnes textuelles, pas à '{colonne}'."
            val_num = float(str(valeur).replace(",", "."))
            if op_cmp == "==":
                masque = serie == val_num
            elif op_cmp == "!=":
                masque = serie != val_num
            elif op_cmp == ">":
                masque = serie > val_num
            elif op_cmp == ">=":
                masque = serie >= val_num
            elif op_cmp == "<":
                masque = serie < val_num
            else:
                masque = serie <= val_num
        else:
            s_str = serie.fillna("").astype(str)
            v_str = str(valeur).strip()
            if op_cmp == "==":
                masque = s_str.str.lower() == v_str.lower()
            elif op_cmp == "!=":
                masque = s_str.str.lower() != v_str.lower()
            elif op_cmp == "contains":
                masque = s_str.str.lower().str.contains(v_str.lower(), regex=False)
            else:
                return f"Erreur : l'opérateur '{op_cmp}' nécessite une colonne numérique (non applicable à '{colonne}')."

        sous_df = df[masque]
        nb = len(sous_df)
        part = (nb / len(df) * 100) if len(df) else 0.0

        if op_stat == "count" or not colonne_stats:
            exemples = sous_df["pl_name"].head(5).tolist() if "pl_name" in sous_df.columns else []
            ex_txt = f" Exemples : {', '.join(map(str, exemples))}." if exemples else ""
            return (
                f"Condition `{colonne} {op_cmp} {valeur}` : {nb} exoplanètes sur {len(df)} "
                f"({part:.2f}%).{ex_txt}"
            )

        if colonne_stats not in df.columns:
            return f"Erreur : la colonne cible '{colonne_stats}' n'existe pas."
        if not pd.api.types.is_numeric_dtype(sous_df[colonne_stats]):
            return f"Erreur : '{colonne_stats}' n'est pas numérique pour calculer '{op_stat}'."
        if nb == 0:
            return f"Condition `{colonne} {op_cmp} {valeur}` : 0 exoplanète trouvée, impossible de calculer `{op_stat}`."

        val_res = getattr(sous_df[colonne_stats].dropna(), op_stat)()
        n_val = int(sous_df[colonne_stats].notna().sum())
        return (
            f"Condition `{colonne} {op_cmp} {valeur}` ({nb} exoplanètes, {part:.2f}%) -> "
            f"`{op_stat}({colonne_stats})` = {float(val_res):.4f} (sur {n_val} valeurs non nulles)."
        )
    except ValueError:
        return f"Erreur : impossible de convertir '{valeur}' en nombre pour la colonne numérique '{colonne}'."
    except Exception as exc:  # noqa: BLE001
        return f"Erreur lors du filtrage : {exc}"


@mcp.tool()
def chercher_documentation(requete: str, k: int = 4) -> list[dict]:
    """Recherche sémantique (RAG) dans le corpus documentaire d'astronomie (NASA Exoplanet Archive).

    Contenu du corpus :
    - Dictionnaire officiel des colonnes du dataset `pscomppars` (définitions, unités, provenance).
    - Articles scientifiques de référence (Akeson et al. 2013, Fulton et al. 2017 sur le fossé
      des rayons / Radius Valley, Christiansen et al. 2025 sur la NASA Exoplanet Archive et ExoFOP).

    Langue : requête en français ou en anglais.

    Sortie : liste de dictionnaires [{"texte", "source", "page", "score"}] permettant de citer
    précisément le fichier et le numéro de page.

    Arguments :
        requete: question ou mots-clés de recherche documentaire.
        k: nombre de passages à renvoyer (borné automatiquement entre 1 et 6, défaut 4).
    """
    if not requete or not requete.strip():
        return [{"erreur": "La requête documentaire est vide."}]
    try:
        k_borne = max(1, min(int(k), 6))
    except (TypeError, ValueError):
        return [{"erreur": "`k` doit être un entier compris entre 1 et 6."}]

    try:
        from facts_store import format_fact_sheet_for_prompt, is_off_topic_for_exoplanet_corpus  # noqa: PLC0415

        req_clean = requete.strip()
        passages = rag.chercher(req_clean, k=k_borne)
        if not passages:
            hors_corpus, fiche = is_off_topic_for_exoplanet_corpus(req_clean)
            if hors_corpus and fiche is not None:
                src_info = fiche["sources"][0] if fiche.get("sources") else {}
                return [
                    {
                        "hors_sujet_corpus": True,
                        "source": src_info.get("label") or "NASA Planetary Fact Sheet",
                        "url": src_info.get("url") or "https://nssdc.gsfc.nasa.gov/planetary/planetfact.html",
                        "message": (
                            "Ce sujet n'appartient pas au corpus local NASA Exoplanet Archive (pscomppars). "
                            "Aucun extrait sur les exoplanètes ou pulsars n'a été injecté. "
                            "Utilise exclusivement la fiche de faits vérifiés ci-dessous."
                        ),
                        "fiche_faits_verifies": format_fact_sheet_for_prompt(fiche),
                    }
                ]
            return [{"message": "Aucun passage pertinent trouvé dans le corpus local pour cette requête."}]
        # Limiter la taille de chaque extrait pour préserver la fenêtre de contexte des modèles locaux
        return [
            {
                "source": p["source"],
                "page": p["page"],
                "score": p["score"],
                "texte": p["texte"][:750],
            }
            for p in passages
        ]
    except Exception as exc:  # noqa: BLE001
        return [{"erreur": f"Erreur lors de la recherche documentaire : {exc}"}]


if __name__ == "__main__":
    mcp.run()
