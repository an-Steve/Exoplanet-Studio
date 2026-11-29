"""Pipeline de visualisation autonome — Évalué pour la note Agentic DataViz.

Il peut s'appeler SEUL, hors du graphe LangGraph :
    figures, journal = pipeline(df, "Compare le rayon des exoplanètes par méthode de découverte")

Voir docs/03_architecture.md, section 7, et docs/06_guide_technique.md.
"""
from __future__ import annotations

import ast
import datetime as dt
import html
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pydantic import BaseModel, Field

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from llm import get_llm  # noqa: E402
from sortie import structurer  # noqa: E402


class Graphique(BaseModel):
    """Spécification d'un graphique recommandé par le LLM."""

    type: str = Field(
        description="Type Plotly : bar, line, area, scatter, bubble, histogram, box, violin, pie, heatmap, treemap, sunburst"
    )
    x: str = Field(description="Nom exact de la colonne en abscisse (présente dans le résumé), ou 'corr' pour heatmap")
    y: str | None = Field(default=None, description="Nom exact de la colonne en ordonnée, ou null")
    couleur: str | None = Field(default=None, description="Nom exact de la colonne de couleur/groupe, ou null")
    titre: str = Field(description="Titre explicite avec unités physiques si pertinent")
    justification: str = Field(
        description="Explication claire (1 à 2 phrases) : ce que montre ce graphique et l'enseignement attendu"
    )


class Recommandation(BaseModel):
    """Recommandation structurée : le raisonnement (chain-of-thought) est produit AVANT les graphiques."""

    raisonnement: str = Field(
        description="Raisonnement pas à pas AVANT de choisir les graphiques : "
        "analyse de la demande, colonnes disponibles, types, valeurs manquantes, échelles (lin/log) et complémentarité visuelle"
    )
    graphiques: list[Graphique] = Field(
        description="Liste de 1 à 4 graphiques complémentaires (2 à 4 pour un dashboard complet)"
    )
    relances_graphiques: list[str] = Field(
        default_factory=list,
        description="2 ou 3 questions de relance courtes, précises et variées proposant d'autres graphiques complémentaires "
        "à explorer ensuite (ex. 'Tu aimerais voir un graphique de ... ?', 'Tu voudrais que je trace ... ?', "
        "'Tu serais curieux de visualiser ... ?')",
    )


INTERDITS = (
    "import os",
    "import sys",
    "import subprocess",
    "import socket",
    "import shutil",
    "import pathlib",
    "import requests",
    "import urllib",
    "from os",
    "from sys",
    "subprocess",
    "open(",
    "__import__",
    "eval(",
    "exec(",
    "compile(",
    "socket",
    "input(",
    "__subclasses__",
    "__globals__",
    "__builtins__",
    "getattr(",
    "setattr(",
    "delattr(",
    "globals(",
    "locals(",
)

IMPORTS_AUTORISES = (
    "import pandas",
    "import plotly",
    "from plotly",
    "import numpy",
)


def resumer(df: pd.DataFrame, max_lignes: int = 5) -> str:
    """Construit un résumé compact du dataset adapté à la fenêtre de contexte
    (schéma, taux de valeurs manquantes, statistiques descriptives, modalités principales
    et échantillon aléatoire reproductible — jamais les données brutes complètes)."""
    max_lignes = max(1, min(int(max_lignes), 15))
    lignes: list[str] = [
        f"Dimensions : {len(df)} lignes x {len(df.columns)} colonnes.",
        f"Colonnes EXACTES : {', '.join(df.columns.tolist())}",
        "",
        "### Colonnes numériques (nom | %NA | min | médiane | moyenne | max)",
    ]

    cols_num = df.select_dtypes(include="number").columns.tolist()
    for col in cols_num:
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
    if not cols_ech:
        cols_ech = df.columns[:9].tolist()
    echantillon = df[cols_ech].sample(n=min(max_lignes, len(df)), random_state=42)
    lignes.append(echantillon.to_string(index=False, max_colwidth=22))

    return "\n".join(lignes)


_GLOSSAIRE_COLONNES = (
    "Correspondance des colonnes clés NASA `pscomppars` :\n"
    "- `pl_name` (nom planète), `hostname` (étoile hôte), `sy_snum` (nb étoiles), `sy_pnum` (nb planètes)\n"
    "- `discoverymethod` (méthode de détection), `disc_year` (année de découverte), `disc_locale` (Space/Ground), `disc_facility` (télescope/observatoire)\n"
    "- `pl_orbper` (période orbitale, jours), `pl_orbsmax` (demi-grand axe, UA), `pl_rade` (rayon, R⊕), `pl_bmasse` (masse, M⊕), `pl_bmassprov` (provenance masse : Mass vs M-R relationship), `pl_orbeccen` (excentricité)\n"
    "- `pl_insol` (flux d'insolation, S⊕), `pl_eqt` (température d'équilibre, K)\n"
    "- `st_spectype` (type spectral), `st_teff` (température étoile, K), `st_rad` (rayon étoile, R☉), `st_mass` (masse étoile, M☉), `st_met` (métallicité, dex), `st_logg` (gravité surface)\n"
    "- `sy_dist` (distance, pc), `sy_vmag` (magnitude apparente V)"
)


def _indice_reparation(erreur: str) -> str:
    """Fournit un conseil ciblé en fonction du message d'erreur pour accélérer la réparation."""
    err = (erreur or "").lower()
    if "keyerror" in err or "not the name of a column" in err:
        return "CONSEIL : Vérifie l'orthographe exacte des colonnes dans le résumé ci-dessus (ex. `pl_rade`, `pl_bmasse`, `discoverymethod`)."
    if "nan" in err or "size" in err or "invalid value" in err:
        return "CONSEIL : Utilise `.dropna(subset=[...])` avant de tracer (en particulier pour `size=`, `color=` ou les axes log) et filtre `> 0` avant `log_x=True` / `log_y=True`."
    if "vide" in err or "aucune trace" in err:
        return "CONSEIL : Un filtre trop strict a vidé le DataFrame ; assouplis les filtres et vérifie que le sous-ensemble n'est pas vide avant de tracer."
    if "syntaxerror" in err:
        return "CONSEIL : Vérifie les parenthèses, guillemets et l'indentation du script Python complet."
    if "interdit" in err or "import" in err:
        return "CONSEIL : N'ajoute aucun import système (`os`, `sys`, etc.) ni `open()`/`pd.read_csv()` ; `df`, `pd`, `px`, `go`, `np`, `make_subplots` sont déjà injectés."
    return "CONSEIL : Simplifie la transformation pandas, vérifie les types numériques/catégoriels et stocke chaque figure dans `figures = [...]`."


def recommander(
    llm,
    resume: str,
    demande: str,
    remarque: str | None = None,
    lang: str = "fr",
) -> Recommandation:
    """Produit une recommandation JSON validée par Pydantic avec raisonnement pas à pas."""
    bloc_remarque = ""
    if remarque:
        bloc_remarque = (
            f"\n\nREMARQUE DE L'UTILISATEUR À RESPECTER IMPÉRATIVEMENT :\n{remarque}\n"
            "Adapte ton raisonnement et tes graphiques pour satisfaire cette remarque."
        )

    lang_instr_map = {
        "fr": "Rédige le raisonnement, les titres et les justifications en français clair avec unités physiques.",
        "en": "Write the reasoning, titles, and justifications in clear English with physical units.",
        "ta": "Write the reasoning, titles, and justifications in clear Tamil (தமிழ்) with physical units.",
        "es": "Redacta el razonamiento, los títulos y las justificaciones en español claro con unidades físicas.",
        "de": "Verfasse Begründung, Titel und Erläuterungen in klarem Deutsch mit physikalischen Einheiten.",
        "it": "Scrivi il ragionamento, i titoli e le giustificazioni in italiano chiaro con unità fisiche.",
    }
    lang_instr = lang_instr_map.get(lang, lang_instr_map["en"])

    consigne = (
        "Tu es un architecte senior en datavisualisation scientifique (astronomie / exoplanètes NASA).\n"
        "Ta mission dans l'Explorateur Visuel est de concevoir les meilleurs graphiques, diagrammes ou dashboards "
        "interactifs Plotly répondant directement à la demande.\n"
        "Analyse d'abord (2 à 3 phrases claires) la demande, les variables pertinentes, les valeurs manquantes "
        "et les échelles (linéaire ou log) dans `raisonnement`, PUIS propose 1 à 4 graphiques complémentaires "
        "dans `graphiques` :\n"
        "- 1 graphique si la demande cible un seul diagramme précis ;\n"
        "- 2 à 4 graphiques complémentaires et variés si l'utilisateur demande un dashboard, une synthèse, "
        "une comparaison ou une vue complète.\n\n"
        "RÈGLES STRICTES :\n"
        "- `x`, `y` et `couleur` doivent contenir UNIQUEMENT des noms EXACTS de colonnes du résumé, ou `null` "
        "(exception : `x='corr'` autorisé pour une heatmap de corrélation multi-variables).\n"
        "- Ne mets JAMAIS `'count'`, `'nombre'` ou un nom de couleur CSS (`'blue'`, `'red'`, etc.) dans `y` ou `couleur` : "
        "mets `null` pour un comptage ou sans regroupement couleur.\n"
        "- Types autorisés : bar, line, area, scatter, bubble, histogram, box, violin, pie, heatmap, treemap, sunburst.\n"
        "- Privilégie la diversité visuelle pertinente dans un dashboard (ex. courbe temporelle + barres triées + "
        "nuage de points log-log ou boîte à moustaches / heatmap / donut).\n"
        "- Remplis `relances_graphiques` avec **2 ou 3 questions de relance** courtes, précises et naturelles "
        "proposant d'**autres graphiques complémentaires** (colonnes ou types de graphiques différents de ceux déjà "
        "choisis) afin de poursuivre l'exploration visuelle. Varie impérativement les amorces d'une question à l'autre "
        "(ex. « Tu aimerais voir ... ? », « Tu voudrais que je trace ... ? », « Tu serais curieux de visualiser ... ? », "
        "ou équivalents dans la langue cible), sans jamais utiliser de formule générique comme « Autre chose ? ».\n"
        f"- {lang_instr}\n\n"
        f"{_GLOSSAIRE_COLONNES}\n\n"
        f"RÉSUMÉ DU DATASET :\n{resume}\n\n"
        f"DEMANDE UTILISATEUR :\n{demande}"
        f"{bloc_remarque}"
    )
    return structurer(llm, Recommandation, consigne, essais=3)


_VIZ_RELANCE_GENERIQUE_RE = re.compile(
    r"^\s*(?:autre\s+chose|as-tu\s+d['’]autres\s+questions|anything\s+else|any\s+other\s+charts?)\s*[?？]?\s*$",
    flags=re.I,
)


def _nettoyer_relance_graphique(texte: str) -> str:
    """Nettoie une suggestion de graphique (retire `[[...]]`, HTML, Markdown et puces)."""
    propre = re.sub(r"^\s*\[\[\s*|\s*\]\]\s*$", "", texte or "").strip()
    propre = re.sub(r"</?(?:u|strong|b|em|i)\b[^>]*>", "", propre, flags=re.I)
    propre = re.sub(r"^[\s\-*•🔘→]+", "", propre)
    propre = re.sub(r"^\d+[\.)]\s+", "", propre)
    propre = re.sub(r"\s+", " ", propre).strip()
    for delim in ("**", "__", "*", "_"):
        while propre.startswith(delim) and propre.endswith(delim) and len(propre) > 2 * len(delim):
            propre = propre[len(delim) : -len(delim)].strip()
    propre = propre.strip("\"'«»“”[] ").strip()
    if propre and not (propre.endswith("?") or propre.endswith("？")):
        propre = propre.rstrip(".!;: ") + " ?"
    return propre


def _catalogue_relances_graphiques(lang: str) -> list[tuple[set[str], str]]:
    """Banque multilingue de relances graphiques variées associées aux colonnes principales."""
    if lang == "en":
        return [
            ({"pl_rade", "pl_bmasse"}, "Would you like to see the mass-radius scatter plot (pl_rade vs pl_bmasse, log scale) for measured masses?"),
            ({"pl_insol", "pl_eqt"}, "Would you like me to plot insolation flux (pl_insol) vs equilibrium temperature (pl_eqt) to spot the habitable zone?"),
            ({"corr", "heatmap"}, "Are you curious to visualize a correlation heatmap across planetary and stellar variables?"),
            ({"disc_facility", "disc_locale"}, "Would you like to compare the top 10 telescopes (disc_facility) alongside a Space vs Ground donut chart?"),
            ({"st_teff", "st_rad"}, "Are you curious to explore how host star temperature (st_teff) relates to planet equilibrium temperature (pl_eqt)?"),
            ({"sy_dist", "sy_vmag"}, "Would you like me to plot observational biases comparing system distance (sy_dist) vs V magnitude (sy_vmag)?"),
            ({"disc_year", "discoverymethod"}, "Would you like to track annual exoplanet discoveries (disc_year) broken down by detection method?"),
        ]
    if lang == "es":
        return [
            ({"pl_rade", "pl_bmasse"}, "¿Te gustaría ver el diagrama masa-radio (pl_rade vs pl_bmasse, escala log) con masas medidas?"),
            ({"pl_insol", "pl_eqt"}, "¿Quieres que trace el flujo de insolación (pl_insol) frente a la temperatura de equilibrio (pl_eqt)?"),
            ({"corr", "heatmap"}, "¿Tienes curiosidad por visualizar una matriz de correlación (heatmap) entre las variables físicas?"),
            ({"disc_facility", "disc_locale"}, "¿Te gustaría comparar el top 10 de telescopios (disc_facility) y el reparto Espacio vs Tierra?"),
            ({"sy_dist", "sy_vmag"}, "¿Quieres que muestre los sesgos observacionales entre distancia (sy_dist) y magnitud V (sy_vmag)?"),
        ]
    if lang == "de":
        return [
            ({"pl_rade", "pl_bmasse"}, "Möchtest du die Masse-Radius-Beziehung (pl_rade vs pl_bmasse, Log-Skala) für gemessene Massen sehen?"),
            ({"pl_insol", "pl_eqt"}, "Soll ich den Einstrahlungsfluss (pl_insol) gegen die Gleichgewichtstemperatur (pl_eqt) darstellen?"),
            ({"corr", "heatmap"}, "Bist du neugierig auf eine Korrelations-Heatmap der wichtigsten Planeten- und Sternparameter?"),
            ({"disc_facility", "disc_locale"}, "Möchtest du die Top-10-Teleskope (disc_facility) und das Verhältnis Weltraum vs. Boden vergleichen?"),
            ({"sy_dist", "sy_vmag"}, "Soll ich Beobachtungsverzerrungen zwischen Distanz (sy_dist) und Helligkeit (sy_vmag) visualisieren?"),
        ]
    if lang == "it":
        return [
            ({"pl_rade", "pl_bmasse"}, "Ti piacerebbe vedere la relazione massa-raggio (pl_rade vs pl_bmasse, scala log) per le masse misurate?"),
            ({"pl_insol", "pl_eqt"}, "Vuoi che tracci il flusso di insolazione (pl_insol) contro la temperatura di equilibrio (pl_eqt)?"),
            ({"corr", "heatmap"}, "Sei curioso di visualizzare una heatmap di correlazione tra le principali variabili fisiche?"),
            ({"disc_facility", "disc_locale"}, "Ti piacerebbe confrontare la top 10 dei telescopi (disc_facility) e la quota Spazio vs Terra?"),
            ({"sy_dist", "sy_vmag"}, "Vuoi che mostri i bias osservativi tra distanza del sistema (sy_dist) e magnitudine V (sy_vmag)?"),
        ]
    if lang == "ta":
        return [
            ({"pl_rade", "pl_bmasse"}, "அளவிடப்பட்ட நிறைகளுக்கான நிறை-ஆரம் சிதறல் வரைபடத்தை (pl_rade vs pl_bmasse) பார்க்க விருப்பமா?"),
            ({"pl_insol", "pl_eqt"}, "வாழ்தகு மண்டலத்தை அறிய pl_insol மற்றும் pl_eqt வரைபடத்தை வரைய வேண்டுமா?"),
            ({"corr", "heatmap"}, "முக்கிய இயற்பியல் மாறிகளின் தொடர்பு வெப்பவரைபடத்தை (heatmap) காண ஆர்வமா?"),
            ({"disc_facility", "disc_locale"}, "முதல் 10 தொலைநோக்கிகள் (disc_facility) மற்றும் விண்வெளி vs தரை ஒப்பீட்டைப் பார்க்க விருப்பமா?"),
        ]
    return [
        ({"pl_rade", "pl_bmasse"}, "Tu aimerais voir la relation masse-rayon (pl_rade vs pl_bmasse, axes log) filtrée sur les masses mesurées ?"),
        ({"pl_insol", "pl_eqt"}, "Tu voudrais que je trace le flux d'insolation (pl_insol) face à la température d'équilibre (pl_eqt) pour repérer la zone habitable ?"),
        ({"corr", "heatmap"}, "Tu serais curieux de visualiser une matrice de corrélation (heatmap) entre les paramètres planétaires et stellaires ?"),
        ({"disc_facility", "disc_locale"}, "Tu veux découvrir le top 10 des télescopes (disc_facility) avec un donut Espace vs Sol ?"),
        ({"st_teff", "st_rad"}, "Ça te dirait d'explorer l'influence de la température de l'étoile hôte (st_teff) sur la température des planètes (pl_eqt) ?"),
        ({"sy_dist", "sy_vmag"}, "Tu voudrais que je mette en évidence les biais observationnels entre distance (sy_dist) et magnitude V (sy_vmag) ?"),
        ({"disc_year", "discoverymethod"}, "Tu aimerais voir l'évolution annuelle des découvertes (disc_year) comparée par méthode de détection ?"),
    ]


def proposer_relances_graphiques(
    demande: str = "",
    reco: Recommandation | dict | None = None,
    lang: str = "fr",
) -> list[str]:
    """Retourne 2 ou 3 questions de relance variées et complémentaires proposant d'autres graphiques."""
    brutes: list[str] = []
    cols_deja_vues: set[str] = set()

    if isinstance(reco, Recommandation):
        brutes = list(reco.relances_graphiques or [])
        for g in reco.graphiques:
            for c in (g.x, g.y, g.couleur, g.type):
                if c:
                    cols_deja_vues.add(str(c).lower())
    elif isinstance(reco, dict):
        brutes = list(reco.get("relances_graphiques") or [])
        for g in reco.get("graphiques") or []:
            if isinstance(g, dict):
                for c in (g.get("x"), g.get("y"), g.get("couleur"), g.get("type")):
                    if c:
                        cols_deja_vues.add(str(c).lower())

    vues: set[str] = set()
    resultat: list[str] = []

    def _ajouter(cand_raw: str) -> None:
        q = _nettoyer_relance_graphique(cand_raw)
        if not (14 <= len(q) <= 220):
            return
        if _VIZ_RELANCE_GENERIQUE_RE.match(q):
            return
        cle = re.sub(r"\W+", "", q.lower())
        if cle in vues:
            return
        vues.add(cle)
        resultat.append(q)

    for raw in brutes:
        _ajouter(raw)
        if len(resultat) >= 3:
            return resultat

    # Compléter jusqu'à 3 suggestions en priorisant les variables / graphiques non encore tracés
    catalogue = _catalogue_relances_graphiques(lang)
    demande_low = (demande or "").lower()
    prioritaires = [
        q for cols, q in catalogue if not (cols & cols_deja_vues) and not any(c in demande_low for c in cols)
    ]
    secondaires = [q for _, q in catalogue if q not in prioritaires]
    for q in prioritaires + secondaires:
        _ajouter(q)
        if len(resultat) >= 3:
            break

    return resultat[:3]


def generer_code(
    llm,
    resume: str,
    reco: Recommandation,
    erreur: str | None = None,
    code_precedent: str | None = None,
    demande: str = "",
    remarque: str | None = None,
    lang: str = "fr",
) -> str:
    """Demande au LLM le code Plotly à partir du résumé et de la recommandation (jamais des données brutes).
    En cas de réparation, réinjecte le code précédent et l'erreur d'exécution."""
    reco_json = reco.model_dump_json(indent=2)
    lang_labels_map = {
        "fr": "Titres, légendes et libellés d'axes en français clair avec unités (R⊕, M⊕, jours, K, pc, S⊕).",
        "en": "Titles, legends, and axis labels in clear English with physical units (R⊕, M⊕, days, K, pc, S⊕).",
        "ta": "Titles, legends, and axis labels in clear Tamil (தமிழ்) with physical units (R⊕, M⊕, days, K, pc, S⊕).",
        "es": "Títulos, leyendas y etiquetas de ejes en español claro con unidades físicas (R⊕, M⊕, días, K, pc, S⊕).",
        "de": "Titel, Legenden und Achsenbeschriftungen in klarem Deutsch mit Einheiten (R⊕, M⊕, Tage, K, pc, S⊕).",
        "it": "Titoli, legende ed etichette degli assi in italiano chiaro con unità fisiche (R⊕, M⊕, giorni, K, pc, S⊕).",
    }
    lang_labels = lang_labels_map.get(lang, lang_labels_map["en"])

    consigne = (
        "Tu es un développeur Python expert en Plotly pour la datavisualisation scientifique.\n"
        "Écris un script Python propre, robuste et esthétique qui crée EXACTEMENT les graphiques décrits "
        "dans la recommandation JSON.\n\n"
        "CONTRAINTES TECHNIQUES STRICTES :\n"
        "1. `df` (pandas DataFrame DÉJÀ chargé en mémoire), `pd`, `px`, `go`, `np` et `make_subplots` sont DÉJÀ disponibles.\n"
        "2. INTERDIT : n'écris JAMAIS `pd.read_csv(...)`, `open(...)`, `fig.show()`, ni aucun import système (`os`, `sys`, `subprocess`).\n"
        "3. Stocke TOUTES les figures dans `figures = [...]` (liste de `go.Figure`).\n"
        "4. Pour compter des catégories ou des années, agrège proprement :\n"
        "   - Barres catégorielles : trie par effectif décroissant et limite au top 10 si beaucoup de modalités (`disc_facility`, `st_spectype`), ex. :\n"
        "     `counts = df['discoverymethod'].value_counts().head(10).reset_index(); counts.columns = ['discoverymethod', 'nb']`\n"
        "   - Courbes temporelles (`disc_year`) : trie par année croissante (`sort_values('disc_year')`).\n"
        "   - Camembert / donut (`pie`) : limite au top 6 + regroupe le reste en `'Autres'`, avec `hole=0.38`.\n"
        "   - Heatmap de corrélation (`heatmap`) : utilise `px.imshow(corr, text_auto='.2f', color_continuous_scale='RdBu_r', zmin=-1, zmax=1)` sur les colonnes numériques pertinentes.\n"
        "   - Treemap / Sunburst : filtre les valeurs nulles sur le `path` et agrège avec `.groupby(..., as_index=False).size()`.\n"
        "5. Nettoyage systématique : appelle `.dropna(subset=[...])` sur TOUTES les colonnes utilisées (y compris `size=` et `color=`). "
        "Avant tout axe logarithmique (`log_x=True` / `log_y=True`), filtre strictement `> 0`.\n"
        "6. Pour les boxplots / violins sur des variables très asymétriques (`pl_orbper`, `pl_bmasse`, `pl_rade`, `sy_dist`), "
        "utilise `log_y=True` (après filtre `> 0`) ou limite aux top 6 catégories les plus fréquentes pour une lecture nette.\n"
        "7. Enrichis l'interactivité : ajoute `hover_name='pl_name'` sur les nuages de points (`px.scatter` avec `opacity=0.72`), "
        "`text_auto=True` ou `text='nb'` sur les diagrammes en barres agrégés, et des `labels={...}` lisibles.\n"
        "8. N'utilise que des noms EXACTS de colonnes du résumé dans `df[...]`, jamais un nom de couleur CSS dans `color=`.\n"
        f"9. Utilise `template='plotly_white'`. {lang_labels}\n"
        "10. Réponds UNIQUEMENT par un bloc ```python ... ``` (ne pas appeler `fig.show()`).\n\n"
        f"{_GLOSSAIRE_COLONNES}\n\n"
        f"RÉSUMÉ DU DATASET :\n{resume}\n\n"
        f"DEMANDE UTILISATEUR :\n{demande}\n\n"
        f"RECOMMANDATION JSON À IMPLÉMENTER :\n{reco_json}\n"
    )

    if remarque:
        consigne += f"\nREMARQUE HUMAINE À APPLIQUER IMPÉRATIVEMENT :\n{remarque}\n"

    if erreur and code_precedent:
        consigne += (
            "\n--- MODE RÉPARATION ---\n"
            "Le code précédent a échoué lors de son exécution isolée.\n"
            f"CODE PRÉCÉDENT :\n```python\n{code_precedent}\n```\n\n"
            f"ERREUR OBTENUE :\n{erreur}\n"
            f"{_indice_reparation(erreur)}\n\n"
            "Corrige précisément cette erreur et renvoie le code Python complet corrigé dans un bloc ```python ... ```."
        )

    reponse = llm.invoke(consigne)
    return reponse.content if hasattr(reponse, "content") else str(reponse)


def extraire_code(texte: str) -> str:
    """Extrait le bloc ```python ... ``` de la réponse du LLM (avec repli propre si les balises manquent)."""
    texte = re.sub(r"<think>.*?</think>", "", texte or "", flags=re.S).strip()
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", texte, flags=re.S | re.I)
    if m:
        return m.group(1).strip()

    # Repli si le LLM a renvoyé directement du code Python sans triple backticks
    lignes_code = []
    for ligne in texte.splitlines():
        l = ligne.strip()
        if l.startswith(("figures", "fig", "df", "px.", "go.", "import ", "from ", "#", "for ", "if ")):
            lignes_code.append(ligne)
        elif lignes_code:
            lignes_code.append(ligne)
    return "\n".join(lignes_code).strip() if lignes_code else texte.strip()


def _valider_securite_code(code: str) -> tuple[str | None, str | None]:
    """Vérifie statiquement (motifs + AST) que le code ne contient aucune instruction dangereuse."""
    if not code or not code.strip():
        return None, "Code vide : aucun bloc Python n'a pu être extrait."

    code_lower = code.lower()
    for motif in INTERDITS:
        if motif.lower() in code_lower:
            return None, f"Code refusé par l'exécution isolée : motif interdit détecté (`{motif}`)."

    # Retirer les imports autorisés redondants (pd, px, go, np sont injectés dans l'espace de noms),
    # ainsi que les appels parasites `df = pd.read_csv(...)` (df est déjà injecté) et `*.show()`.
    lignes_filtrees = []
    for ligne in code.splitlines():
        s = ligne.strip()
        if s.startswith(IMPORTS_AUTORISES):
            continue
        if re.match(r"^df\s*=\s*pd\.read_(?:csv|parquet|excel)\s*\(.*\)\s*$", s):
            continue
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*\.show\s*\(\s*\)\s*$", s):
            continue
        lignes_filtrees.append(ligne)
    # Si un `for fig in figures:` ne contenait que `fig.show()`, retirer la boucle devenue vide
    lignes_propres = []
    for i, ligne in enumerate(lignes_filtrees):
        if re.match(r"^\s*for\s+\w+\s+in\s+figures\s*:\s*$", ligne):
            suiv = lignes_filtrees[i + 1] if i + 1 < len(lignes_filtrees) else ""
            if not suiv.strip() or not suiv.startswith((" ", "\t")):
                continue
        lignes_propres.append(ligne)
    code_nettoye = "\n".join(lignes_propres)

    for ligne in lignes_propres:
        s = ligne.strip()
        if s.startswith(("import ", "from ")):
            return None, f"Code refusé par l'exécution isolée : import non autorisé (`{s}`)."
        if "read_csv(" in s or "read_parquet(" in s or "read_excel(" in s or "to_csv(" in s:
            return None, f"Code refusé par l'exécution isolée : accès fichier pandas interdit (`{s}`)."

    try:
        arbre = ast.parse(code_nettoye)
    except SyntaxError as e:
        return None, f"SyntaxError: {e}"

    appels_interdits = {"open", "eval", "exec", "compile", "__import__", "input", "getattr", "setattr", "delattr", "globals", "locals", "vars", "breakpoint"}
    for noeud in ast.walk(arbre):
        if isinstance(noeud, (ast.Import, ast.ImportFrom)):
            return None, "Code refusé par l'exécution isolée : instruction import détectée dans l'AST."
        if isinstance(noeud, ast.Call) and isinstance(noeud.func, ast.Name):
            if noeud.func.id in appels_interdits:
                return None, f"Code refusé par l'exécution isolée : appel interdit (`{noeud.func.id}`)."
        if isinstance(noeud, ast.Attribute) and noeud.attr.startswith("__"):
            return None, f"Code refusé par l'exécution isolée : accès attribut dunder interdit (`{noeud.attr}`)."

    return code_nettoye, None


def executer_isole(code: str, df: pd.DataFrame) -> tuple[list[go.Figure] | None, str | None]:
    """Exécute le code Plotly dans un espace de noms restreint (sans os, sys, open, ni réseau).
    Renvoie (liste_de_figures, None) en cas de succès, ou (None, message_erreur) en cas d'échec."""
    code_nettoye, err_secu = _valider_securite_code(code)
    if err_secu:
        return None, err_secu

    builtins_surs = {
        "len": len,
        "range": range,
        "min": min,
        "max": max,
        "sum": sum,
        "sorted": sorted,
        "round": round,
        "abs": abs,
        "int": int,
        "float": float,
        "str": str,
        "bool": bool,
        "list": list,
        "dict": dict,
        "tuple": tuple,
        "set": set,
        "enumerate": enumerate,
        "zip": zip,
        "isinstance": isinstance,
        "any": any,
        "all": all,
        "map": map,
        "filter": filter,
        "reversed": reversed,
        "pow": pow,
    }

    espace: dict = {
        "df": df.copy(),
        "pd": pd,
        "px": px,
        "go": go,
        "np": np,
        "make_subplots": make_subplots,
    }

    try:
        exec(code_nettoye, {"__builtins__": builtins_surs, **espace}, espace)  # noqa: S102
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {e}"

    figures: list[go.Figure] = []
    if "figures" in espace and isinstance(espace["figures"], (list, tuple)):
        figures = [f for f in espace["figures"] if isinstance(f, go.Figure)]
    elif "fig" in espace and isinstance(espace["fig"], go.Figure):
        figures = [espace["fig"]]
    else:
        figures = [v for v in espace.values() if isinstance(v, go.Figure)]

    if not figures:
        return None, "Aucune figure Plotly valide n'a été produite (définissez la liste `figures = [...]`)."

    for i, fig in enumerate(figures, start=1):
        if len(fig.data) == 0:
            return None, f"La figure #{i} est vide (aucune trace tracée) : vérifiez les filtres ou les colonnes."

    return figures, None


def pipeline_detaille(
    df: pd.DataFrame,
    demande: str,
    llm=None,
    max_essais: int = 3,
    remarque: str | None = None,
    code_precedent: str | None = None,
    resume_externe: str | None = None,
    on_progress=None,
    lang: str = "fr",
) -> dict:
    """Exécute le pipeline complet et renvoie tous les artefacts intermédiaires
    (figures, recommandation, code, journal, resume, succes)."""
    def _notify(msg: str) -> None:
        if callable(on_progress):
            on_progress(msg)

    if llm is None:
        llm_reco = get_llm(temperature=0.0, max_tokens=1150, timeout=120)
        llm_code = get_llm(temperature=0.0, max_tokens=1800, timeout=150)
    else:
        llm_reco = llm
        llm_code = llm

    max_essais = max(1, min(int(max_essais), 3))
    journal: list[str] = []

    _notify("1/4 Résumé compact du dataset (sans envoyer les données brutes)...")
    resume = resume_externe if resume_externe else resumer(df, max_lignes=5)
    journal.append(f"[Résumé] Dataset résumé ({len(df)} lignes x {len(df.columns)} colonnes, {len(resume)} car.).")

    _notify("2/4 Recommandation JSON structurée (raisonnement chain-of-thought)...")
    reco = recommander(llm_reco, resume, demande, remarque=remarque, lang=lang)
    journal.append(
        f"[Recommandation] {len(reco.graphiques)} graphique(s) recommandé(s) : "
        + ", ".join(f"{g.type}({g.x}" + (f", {g.y}" if g.y else "") + ")" for g in reco.graphiques)
    )

    erreur: str | None = None
    code: str = code_precedent or ""
    figures: list[go.Figure] = []

    for essai in range(1, max_essais + 1):
        _notify(
            f"3/4 Génération & exécution isolée Plotly (essai {essai}/{max_essais}"
            + (" — réparation" if essai > 1 else "")
            + ")..."
        )
        reponse_brute = generer_code(
            llm_code,
            resume=resume,
            reco=reco,
            erreur=erreur,
            code_precedent=code if erreur else code_precedent,
            demande=demande,
            remarque=remarque,
            lang=lang,
        )
        code = extraire_code(reponse_brute)
        figs, err = executer_isole(code, df)

        if err is None and figs:
            figures = figs
            journal.append(f"[Essai {essai}/{max_essais}] Succès : {len(figures)} figure(s) Plotly générée(s).")
            _notify(f"4/4 Succès : {len(figures)} figure(s) Plotly validée(s) !")
            return {
                "figures": figures,
                "recommandation": reco,
                "relances_graphiques": proposer_relances_graphiques(demande=demande, reco=reco, lang=lang),
                "code": code,
                "journal": journal,
                "resume": resume,
                "succes": True,
            }

        erreur = err or "Erreur inconnue"
        journal.append(f"[Essai {essai}/{max_essais}] Échec : {erreur}")

    journal.append(f"[Arrêt] Échec après {max_essais} essais bornés.")
    return {
        "figures": [],
        "recommandation": reco,
        "relances_graphiques": proposer_relances_graphiques(demande=demande, reco=reco, lang=lang),
        "code": code,
        "journal": journal,
        "resume": resume,
        "succes": False,
    }


def pipeline(
    df: pd.DataFrame,
    demande: str,
    llm=None,
    max_essais: int = 3,
) -> tuple[list[go.Figure], list[str]]:
    """Point d'entrée autonome du pipeline :
    Résumé → recommandation JSON → code Plotly → exécution isolée → réparation (max 3 essais).
    Renvoie (figures, journal)."""
    resultat = pipeline_detaille(df, demande, llm=llm, max_essais=max_essais)
    return resultat["figures"], resultat["journal"]


def exporter_dashboard(
    figures: list[go.Figure],
    chemin: str = "dashboard.html",
    titre: str = "Dashboard Astronomie — Exoplanètes NASA",
    sous_titre: str = "Généré automatiquement par l'Analyste de données augmenté (NASA Exoplanet Archive)",
    *,
    readings: list[str] | None = None,
    badges: list[str] | None = None,
    summary_text: str = "",
    theme: str = "dark",
) -> str:
    """Écrit toutes les figures Plotly dans un seul fichier HTML autonome et lisible (avec thème,
    couleurs préservées et textes « Lecture du graphique ») ; renvoie le chemin."""
    if not figures:
        raise ValueError("Aucune figure à exporter dans le dashboard.")

    chemin_path = Path(chemin)
    chemin_path.parent.mkdir(parents=True, exist_ok=True)

    is_dark = theme != "light"
    bg_page = "#0b1120" if is_dark else "#f4f6fb"
    bg_card = "#131c31" if is_dark else "#ffffff"
    bg_note = "#1a2642" if is_dark else "#f1f5f9"
    fg_text = "#f1f5f9" if is_dark else "#0f172a"
    fg_muted = "#cbd5e1" if is_dark else "#334155"
    bd_col = "rgba(148, 163, 184, 0.24)" if is_dark else "#cbd5e1"
    accent_col = "#38bdf8" if is_dark else "#0369a1"

    blocs_html: list[str] = []
    for idx, fig in enumerate(figures):
        fig_html = fig.to_html(
            full_html=False,
            include_plotlyjs=True if idx == 0 else False,
            config={"responsive": True, "displaylogo": False},
        )
        badge_html = ""
        if badges and idx < len(badges) and badges[idx]:
            badge_html = f'<div class="badge-row"><span class="badge">{html.escape(str(badges[idx]))}</span></div>'
        reading_html = ""
        if readings and idx < len(readings) and readings[idx]:
            reading_html = (
                f'<div class="reading"><strong>Lecture du graphique :</strong> '
                f'<span>{html.escape(str(readings[idx]))}</span></div>'
            )
        blocs_html.append(f'<section class="card">{badge_html}{fig_html}{reading_html}</section>')

    summary_block = ""
    if summary_text:
        safe_sum = html.escape(summary_text)
        safe_sum = re.sub(r"`([^`\n]+)`", r"<code>\1</code>", safe_sum)
        summary_block = f'<section class="summary"><h2>Analyse &amp; choix de visualisation IA</h2><p>{safe_sum}</p></section>'

    horodatage = dt.datetime.now().strftime("%d/%m/%Y à %H:%M")
    contenu = f"""<!DOCTYPE html>
<html lang="fr">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{html.escape(titre)}</title>
  <style>
    :root {{
      --bg-page: {bg_page};
      --bg-card: {bg_card};
      --bg-note: {bg_note};
      --fg-text: {fg_text};
      --fg-muted: {fg_muted};
      --bd-col: {bd_col};
      --accent: {accent_col};
    }}
    body {{
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      margin: 0;
      padding: 24px;
      background: var(--bg-page);
      color: var(--fg-text);
    }}
    header {{
      max-width: 1320px;
      margin: 0 auto 20px auto;
      padding: 20px 28px;
      background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
      color: #ffffff;
      border-radius: 12px;
      box-shadow: 0 6px 20px rgba(15, 23, 42, 0.22);
    }}
    header h1 {{ margin: 0 0 6px 0; font-size: 1.5rem; }}
    header p {{ margin: 0; opacity: 0.9; font-size: 0.94rem; }}
    .meta {{ margin-top: 8px; font-size: 0.82rem; opacity: 0.78; }}
    .summary {{
      max-width: 1320px;
      margin: 0 auto 20px auto;
      padding: 16px 20px;
      background: var(--bg-card);
      border: 1px solid var(--bd-col);
      border-radius: 12px;
    }}
    .summary h2 {{ margin: 0 0 8px 0; font-size: 1.02rem; color: var(--accent); }}
    .summary p {{ margin: 0; font-size: 0.9rem; color: var(--fg-muted); line-height: 1.55; }}
    .summary code {{
      padding: 1px 6px;
      border-radius: 6px;
      background: var(--bg-note);
      color: var(--accent);
      font-size: 0.84em;
    }}
    main {{
      max-width: 1320px;
      margin: 0 auto;
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(540px, 1fr));
      gap: 20px;
    }}
    .card {{
      background: var(--bg-card);
      border: 1px solid var(--bd-col);
      border-radius: 12px;
      padding: 16px;
      box-shadow: 0 2px 12px rgba(2, 6, 23, 0.14);
    }}
    .badge-row {{ margin-bottom: 8px; }}
    .badge {{
      display: inline-block;
      padding: 3px 10px;
      border-radius: 999px;
      font-size: 0.75rem;
      font-weight: 600;
      border: 1px solid var(--accent);
      color: var(--accent);
      background: var(--bg-note);
    }}
    .reading {{
      margin-top: 10px;
      padding: 10px 13px;
      border-left: 3px solid var(--accent);
      border-radius: 0 8px 8px 0;
      background: var(--bg-note);
      font-size: 0.86rem;
      line-height: 1.5;
      color: var(--fg-muted);
    }}
    .reading strong {{ color: var(--fg-text); }}
  </style>
</head>
<body>
  <header>
    <h1>{html.escape(titre)}</h1>
    <p>{html.escape(sous_titre)}</p>
    <div class="meta">{len(figures)} figure(s) interactive(s) · Exporté le {horodatage} · Réalisé par ANTON NELCON Steve — NASA Exoplanet Archive (pscomppars)</div>
  </header>
  {summary_block}
  <main>
    {''.join(blocs_html)}
  </main>
</body>
</html>
"""
    chemin_path.write_text(contenu, encoding="utf-8")
    return str(chemin_path)
