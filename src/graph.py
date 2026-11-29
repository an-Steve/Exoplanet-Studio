"""Graphe LangGraph de l'assistant — Évalué pour la note Agentic AI.

Architecture :
    START -> resumer_historique -> routeur
        routeur --documentation--> documentation (agent RAG + MCP) -> END
        routeur --analyse--------> analyse (agent ReAct + MCP)     -> END
        routeur --visualisation--> visualisation (MCP + pipeline)
            visualisation --figures ok--> valider (interrupt)
            visualisation --échec------> END
                valider --ok--------> export (HTML multi-figures)  -> END
                valider --remarque--> visualisation

Tous les outils proviennent exclusivement du serveur MCP (`src/mcp_server.py`).
Voir docs/03_architecture.md, sections 1 à 8.
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

import pandas as pd
import plotly.graph_objects as go
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

SRC = Path(__file__).resolve().parent
RACINE = SRC.parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

load_dotenv(RACINE / ".env")

from facts_store import (  # noqa: E402
    clean_meta_and_repetitions,
    detect_fact_sheet,
    format_fact_sheet_for_prompt,
    has_pathological_repetition,
    is_off_topic_for_exoplanet_corpus,
    query_targets_exoplanet_corpus,
    verify_and_enrich_fact_sheet_response,
)
from llm import get_llm  # noqa: E402
from sortie import structurer  # noqa: E402
from viz_pipeline import exporter_dashboard, pipeline_detaille  # noqa: E402
from web_media import (  # noqa: E402
    search_verified_web_sources,
    source_is_relevant_to_question,
)

CLIENT_MCP = MultiServerMCPClient(
    {
        "analyste": {
            "command": sys.executable,
            "args": [str(SRC / "mcp_server.py")],
            "transport": "stdio",
            "env": dict(os.environ),
        }
    }
)

# Seuil de déclenchement du résumé de l'historique (mémoire contexte long)
SEUIL_MEMOIRE = 8
CONSERVER_RECENTS = 4
DOSSIER_EXPORTS = RACINE / "exports"

CONSIGNE_RELANCE_CONVERSATIONNELLE = """
QUESTIONS SUGGÉRÉES EN FIN DE RÉPONSE (FORMAT JSON STRICT) :
- Adopte un ton clair, scientifiquement exact et pédagogue.
- Termine TOUJOURS ta réponse (après la section Sources) par exactement **3 questions suggérées** générées à partir de la question posée ET de ta réponse.
- RÈGLES STRICTES SUR LES 3 QUESTIONS :
  1. Ce sont de VRAIES questions directes et naturelles (ex. « Pourquoi Neptune est-elle bleue ? »).
  2. INTERDIT : n'utilise JAMAIS de préfixe comme « Tu aimerais savoir... », « Tu voudrais que je t'explique... », « Tu serais curieux de... », « Tu veux... », « Ça te dirait... », ni de formule générique (« Autre chose ? », « As-tu d'autres questions ? »).
  3. Courtes (**moins de 70 caractères** chacune), grammaticalement correctes, dans la langue de l'utilisateur, en incluant le sujet ou un terme clé.
  4. 3 angles différents : (a) comprendre (pourquoi / comment), (b) comparer ou approfondir, (c) cas concret ou actualité/missions.
  5. Ne répète ni la question posée, ni un fait déjà donné tel quel dans la réponse, ni une suggestion précédente.
- FORMAT TECHNIQUE OBLIGATOIRE : place un bloc JSON unique en toute fin de réponse :
```suggestions
{"suggestions": ["Pourquoi Neptune est-elle bleue ?", "Quelles sont les principales lunes de Neptune ?", "Quelle différence entre géante de glaces et gazeuse ?"]}
```
"""

CONSIGNE_VISUELS_INLINE = """
FORMAT DE SORTIE PROPRE ET STRUCTURE EN 4 BLOCS (RÈGLES 1 À 5) :
- Commence DIRECTEMENT par l'explication : n'écris JAMAIS « Question : », « Réponse : », ne répète pas la question, n'ajoute JAMAIS d'excuses ni de méta-commentaires (« Voici la réponse corrigée », « en respectant l'ordre »).
- N'écris JAMAIS de titres d'interface numérotés (« 1 · Texte », « 2 · Image », « 3 · Schéma », « 4 · Sources ») : l'interface gère elle-même les étiquettes discrètes de chaque bloc.
- Utilise exactement ces marqueurs internes dans cet ordre :
  1. Ton explication factuelle, claire, sans répétition, uniquement sur le sujet demandé, avec des repères numérotés `[1]`, `[2]`…
  2. La ligne `<!-- AI_IMAGE_SLOT -->` (l'interface recherche et affiche automatiquement une vraie image sourcée ou une image générée avec badge ; n'invente JAMAIS d'URL d'image).
  3. La ligne `<!-- AI_SCHEMA_START -->` suivie de 1 à 3 schémas utiles (Maximum 3 visuels par réponse, aucun visuel décoratif) au format structuré :
     - Bloc ```schema ... ``` contenant UNIQUEMENT un objet JSON valide :
       {"schema":"<mermaid | url | svg>","legende":"<une ligne>","description":"<2 à 3 phrases, 25 à 60 mots : (1) ce que représente le schéma, (2) au moins 2 éléments étiquetés réellement présents, (3) ce qu'il faut en retenir ; jamais de formule générique ni de répétition de la légende>","source":"<nom + lien ou 'généré par l'IA'>"}
     - Ou bloc ```mermaid ... ``` / ```chart ... ``` JSON strict (`{"type":"bar|line|radar","title":"...","labels":[...],"datasets":[{"label":"...","data":[...]}],"unit":"...","source":"...","description":"..."}`).
     Le front met en page ces champs (légende → description → source ou badge IA) ; n'écris jamais les titres d'interface ni de formule générique (« Représentation synthétique n°1 », « Ce schéma résume la structure du sujet »).
  4. La ligne `<!-- AI_SOURCES_START -->` suivie de la liste numérotée `[1] [Titre](url)` de sources pertinentes traitant STRICTEMENT du sujet demandé (JAMAIS une source exoplanètes pour un sujet hors exoplanètes).
"""

SYSTEM_PROMPT_DOC = (
    """Tu es un assistant scientifique amical et expert en astronomie et exoplanètes (NASA Exoplanet Archive).
Tu t'appuies en priorité sur la documentation officielle récupérée via l'outil MCP `chercher_documentation` et sur les fiches de faits vérifiés (NASA / ESA) lorsqu'elles sont fournies dans le contexte.

RÈGLES DE FIABILITÉ (PRIORITÉ ABSOLUE) :
- Ne donne que des faits dont tu es certain. Si tu n'es pas sûr d'une valeur, dis-le ou omets-la. N'invente jamais de chiffres. Reste strictement sur le sujet demandé.
- Lorsqu'une `FICHE DE FAITS VÉRIFIÉS` est présente dans le contexte (ou renvoyée par `chercher_documentation`), utilise EXCLUSIVEMENT ses chiffres vérifiés pour ton texte, tes tableaux et tes blocs ```chart```.
- Ne mélange JAMAIS des données d'exoplanètes, de planètes de pulsar ou de méthode des transits dans une réponse portant sur une planète du Système solaire (ex. Mars, la Lune, Saturne).

RÈGLES MÉTHODOLOGIQUES :
1. Appelle TOUJOURS l'outil `chercher_documentation` avant de répondre afin de vérifier le corpus local (68 pages). N'invente JAMAIS une citation, une URL ni un résultat attribué au corpus.
2. Pour toute information issue du corpus local `pscomppars`, cite tes sources avec des repères numérotés `[1]`, `[2]` renvoyant à la section `### Sources` (mentionnant le fichier et la page exacte).
3. Si la question porte sur un sujet réel d'astronomie générale hors du corpus exoplanètes (ex. Mars, la Lune, Saturne, un trou noir) :
   - Ne force aucun lien artificiel avec les exoplanètes, les pulsars ou les transits.
   - Rédige une réponse scientifique exacte basée sur la fiche de faits vérifiés (si disponible) et sur des sources officielles NASA/ESA.
   - Si la question porte sur un sujet fictif ou hors astronomie, indique honnêtement que le corpus ne contient pas cette information, sans rien inventer.
4. Réponds dans la langue de la question (français, anglais, tamoul / தமிழ், espagnol, allemand, italien, etc.).
"""
    + CONSIGNE_VISUELS_INLINE
    + CONSIGNE_RELANCE_CONVERSATIONNELLE
)

SYSTEM_PROMPT_ANALYSE = (
    """Tu es un analyste de données scientifiques amical et expert sur le catalogue d'exoplanètes confirmées du NASA Exoplanet Archive (table `pscomppars`).
Tu disposes uniquement d'outils MCP (`resumer_dataset`, `statistiques`, `filtrer_et_compter`).

RÈGLES IMPÉRATIVES :
1. AUCUN CHIFFRE SANS CALCUL : ne donne JAMAIS une valeur numérique (effectif, moyenne, médiane, pourcentage, min, max, année) sans l'avoir obtenue explicitement par un appel d'outil dans cette conversation — même si l'utilisateur te demande de répondre sans outil, et même dans ta question de relance finale. Ne donne que des faits dont tu es certain. Si tu n'es pas sûr d'une valeur, dis-le ou omets-la. N'invente jamais de chiffres. Reste strictement sur le sujet demandé.
2. Si tu ne connais pas encore les noms exacts des colonnes, appelle d'abord `resumer_dataset`.
3. Utilise `statistiques` pour les agrégations globales ou par groupe, et `filtrer_et_compter` pour les conditions (ex. `pl_rade < 2`, `disc_year > 2020`).
4. Si une question dépasse le périmètre des données disponibles (par exemple une prédiction future pour l'an prochain, ou une colonne absente du dataset), explique clairement pourquoi les données ne permettent pas d'y répondre.
5. Présente les chiffres clés en **gras** avec leurs unités exactes (`R⊕`, `M⊕`, jours, `K`, `pc`) et suis strictement la structure obligatoire 1. TEXTE → 2. IMAGE → 3. SCHÉMA (bloc ```chart``` JSON basé exclusivement sur les résultats MCP ou ```mermaid```) → 4. SOURCES (`[1] NASA Exoplanet Archive (table pscomppars)`).
6. Réponds dans la langue de la question (français, anglais, tamoul / தமிழ், espagnol, allemand, italien, etc.).
"""
    + CONSIGNE_VISUELS_INLINE
    + CONSIGNE_RELANCE_CONVERSATIONNELLE
)


class Route(BaseModel):
    """Sortie structurée du routeur : raisonnement AVANT la destination."""

    raisonnement: str = Field(
        description="En 2 phrases : ce que demande l'utilisateur et quelle source/branche y répond"
    )
    destination: Literal["documentation", "analyse", "visualisation"] = Field(
        description="Branche choisie : 'documentation' (définitions, concepts, articles), "
        "'analyse' (calculs chiffrés, classements, comptages), ou 'visualisation' (graphiques, courbes, dashboard)"
    )


class EtatAssistant(TypedDict):
    messages: Annotated[list, add_messages]
    resume_conversation: str
    destination: str
    raisonnement_routeur: str
    recommandation: dict | None
    figures: list[dict]
    code: str
    journal: list[str]
    remarque_humaine: str | None
    dashboard: str | None
    trace_outils: list[dict]


def _charger_dataset() -> pd.DataFrame:
    chemin_env = os.getenv("DATASET_PATH", "data/exoplanets.csv")
    chemin = (RACINE / chemin_env) if not Path(chemin_env).is_absolute() else Path(chemin_env)
    return pd.read_csv(chemin)


def _nettoyer_reponse(texte: str) -> str:
    return re.sub(r"<think>.*?</think>", "", texte or "", flags=re.S).strip()


_SECTION_IMAGE_RE = re.compile(
    r"(?im)^(?:<!--\s*AI_IMAGE_SLOT\s*-->|#{1,4}\s*image\b|\*\*image\b|source\s+image\s*:)",
)
_SECTION_SCHEMA_RE = re.compile(
    r"(?im)^(?:<!--\s*AI_SCHEMA_START\s*-->|#{1,4}\s*sch[eé]mas?\b)",
)
_SECTION_SOURCES_RE = re.compile(
    r"(?im)^(?:<!--\s*AI_SOURCES_START\s*-->|#{1,4}\s*sources?\b|\*\*sources?\s*:?\*\*|sources?\s*:)",
)
_VISUAL_FENCE_RE = re.compile(r"```(?:mermaid|chart|schema)\b[\s\S]*?```", flags=re.I)
_BAD_META_RE = re.compile(
    r"(?im)(?:^\s*(?:question|r[eé]ponse)\s*:|je\s+suis\s+d[eé]sol[eé]|voici\s+(?:la\s+)?r[eé]ponse\s+corrig[eé]e|"
    r"repr[eé]sentation\s+synth[eé]tique\s+n°|^\s*[1-4]\s*[·•]\s*(?:texte|image|sch[eé]mas?|sources?)\s*$)",
)


def verifier_structure_reponse(texte: str) -> tuple[bool, list[str]]:
    """Vérifie automatiquement le format propre et l'ordre strict :
    1. TEXTE (propre, sans méta ni répétition) -> 2. IMAGE -> 3. SCHÉMA (1 à 3 blocs) -> 4. SOURCES (numérotées [1]...).
    """
    corps, _ = extraire_relances(_nettoyer_reponse(texte or ""))
    erreurs: list[str] = []
    if not corps:
        return False, ["Réponse vide."]

    if _BAD_META_RE.search(corps):
        erreurs.append("Présence de méta-commentaire, préfixe Question/Réponse, légende générique ou titre brut.")

    m_img = _SECTION_IMAGE_RE.search(corps)
    m_sch = _SECTION_SCHEMA_RE.search(corps)
    vis_matches = list(_VISUAL_FENCE_RE.finditer(corps))
    m_src = _SECTION_SOURCES_RE.search(corps)

    # 1. TEXTE non vide et non répétitif avant Image / Schéma / Sources
    premier_delim = min(
        [
            m.start()
            for m in (m_img, m_sch, vis_matches[0] if vis_matches else None, m_src)
            if m is not None
        ],
        default=len(corps),
    )
    texte_intro = corps[:premier_delim].strip()
    if len(texte_intro) < 20:
        erreurs.append("Section 1 (TEXTE) absente ou trop courte avant l'image/le schéma.")
    elif has_pathological_repetition(texte_intro):
        erreurs.append("Répétition anormale détectée dans le texte.")

    # 2. IMAGE
    if m_img is None:
        erreurs.append("Section 2 (IMAGE) manquante.")

    # 3. SCHÉMA (1 à 3 blocs mermaid/chart ou marqueur dédié)
    if not vis_matches and m_sch is None:
        erreurs.append("Section 3 (SCHÉMA) manquante.")
    elif len(vis_matches) > 3:
        erreurs.append(f"Trop de schémas ({len(vis_matches)} > 3 maximum).")

    # 4. SOURCES numérotées [1], [2]...
    if m_src is None:
        erreurs.append("Section 4 (SOURCES) manquante (réponse invalide).")
    else:
        src_body = corps[m_src.start() :]
        if not re.search(r"\[1\]|aucune\s+source", src_body, flags=re.I):
            erreurs.append("Section 4 (SOURCES) sans repères numérotés [1].")

    # Vérification de l'ordre strict : TEXTE < IMAGE < SCHÉMA < SOURCES
    schema_start = m_sch.start() if m_sch is not None else (vis_matches[0].start() if vis_matches else None)
    if m_img is not None and schema_start is not None and m_img.start() > schema_start:
        erreurs.append("Ordre invalide : la section IMAGE doit précéder la section SCHÉMA.")
    if vis_matches and m_src is not None and vis_matches[-1].end() > m_src.start():
        erreurs.append("Ordre invalide : la section SOURCES doit apparaître en dernier après les schémas.")
    if m_img is not None and m_src is not None and m_img.start() > m_src.start():
        erreurs.append("Ordre invalide : la section IMAGE doit précéder la section SOURCES.")

    return len(erreurs) == 0, erreurs


def _collecter_sources_verifiees(
    traces: list[dict] | None,
    branche: str,
    demande: str = "",
    fiche_verifiee: dict[str, Any] | None = None,
) -> list[tuple[str, str]]:
    """Construit la liste dédupliquée `(label, url)` de sources STRICTEMENT pertinentes pour la question."""
    from media_sources import extract_structured_sources  # noqa: PLC0415

    sources: list[tuple[str, str]] = []
    vues: set[str] = set()

    def _add(lbl: str, url: str, snippet: str = "") -> None:
        clean_lbl = (lbl or "").strip()
        clean_url = (url or "").strip()
        if not clean_lbl or clean_lbl in vues:
            return
        if demande and not source_is_relevant_to_question(demande, clean_lbl, clean_url, snippet):
            return
        vues.add(clean_lbl)
        sources.append((clean_lbl, clean_url))

    if fiche_verifiee and fiche_verifiee.get("sources"):
        for s in fiche_verifiee["sources"]:
            _add(str(s.get("label") or ""), str(s.get("url") or ""))

    src_info = extract_structured_sources(trace_outils=traces, destination=branche, lang="fr")
    for b in src_info.get("badges") or []:
        _add(str(b.get("label") or ""), str(b.get("url") or ""))

    if not sources and demande:
        for web_src in search_verified_web_sources(demande, lang="fr", limit=3):
            _add(web_src.get("label", ""), web_src.get("url", ""))

    # N'ajouter NASA Exoplanet Archive QUE si la question porte réellement sur les exoplanètes ou la branche analyse
    if not sources and (branche == "analyse" or query_targets_exoplanet_corpus(demande)):
        sources.append(
            (
                "NASA Exoplanet Archive (table pscomppars)",
                "https://exoplanetarchive.ipac.caltech.edu/",
            )
        )
    return sources


def _normaliser_structure_4_sections(
    texte: str,
    *,
    demande: str,
    branche: str,
    traces: list[dict] | None = None,
    fiche_verifiee: dict[str, Any] | None = None,
) -> str:
    """Garantit de manière déterministe le format propre (sans méta ni titres bruts) :
    TEXTE -> <!-- AI_IMAGE_SLOT --> -> <!-- AI_SCHEMA_START --> -> <!-- AI_SOURCES_START -->."""
    nettoye = clean_meta_and_repetitions(_nettoyer_reponse(texte))
    corps, relances = extraire_relances(nettoye)
    if not corps:
        corps = (
            str(fiche_verifiee["reference_prose"])
            if fiche_verifiee and fiche_verifiee.get("reference_prose")
            else "Aucune réponse documentaire produite."
        )

    # Extraire les éventuels blocs visuels existants (max 3) avec leurs phrases d'intro/légende
    vis_matches = list(_VISUAL_FENCE_RE.finditer(corps))[:3]

    # Isoler la partie TEXTE (sans sections Image/Schéma/Sources ni blocs code visuels)
    texte_seul = _SECTION_SOURCES_RE.split(corps, maxsplit=1)[0]
    texte_seul = re.sub(r"<!--\s*AI_(?:IMAGE_SLOT|SCHEMA_START|SOURCES_START)\s*-->", "", texte_seul)
    texte_seul = re.sub(r"(?im)^#{1,4}\s*(?:texte|image|sch[eé]mas?)\b.*$", "", texte_seul)
    texte_seul = _VISUAL_FENCE_RE.sub("", texte_seul)
    texte_seul = clean_meta_and_repetitions(texte_seul)

    if fiche_verifiee and fiche_verifiee.get("reference_prose"):
        if not texte_seul or has_pathological_repetition(texte_seul):
            texte_seul = str(fiche_verifiee["reference_prose"]).strip()

    if not texte_seul:
        texte_seul = "Voici les éléments vérifiés correspondant à votre demande."

    sources = _collecter_sources_verifiees(
        traces=traces,
        branche=branche,
        demande=demande,
        fiche_verifiee=fiche_verifiee,
    )
    if sources and not re.search(r"\[\d+\]", texte_seul):
        texte_seul = f"{texte_seul} [1]"

    # Section 3 : SCHÉMA (1 à 3 schémas réels, jamais de légende générique « Représentation synthétique n°1 »)
    schema_parts: list[str] = []
    if vis_matches:
        for m in vis_matches:
            blk = m.group(0).strip()
            is_chart = blk.lower().startswith("```chart")
            intro = (
                "Ce graphique présente les valeurs vérifiées associées au sujet :"
                if is_chart
                else "Ce diagramme illustre les relations clés décrites ci-dessus :"
            )
            caption = (
                "*Légende : Comparaison chiffrée issue des sources citées [1].*"
                if is_chart
                else "*Légende : Schéma explicatif des mécanismes principaux décrits dans la réponse [1].*"
            )
            schema_parts.append(f"{intro}\n\n{blk}\n{caption}")
    elif fiche_verifiee and fiche_verifiee.get("verified_visuals"):
        vdict = fiche_verifiee["verified_visuals"]
        for key in ("primary_mermaid", "position_mermaid", "comparison_chart", "structure_mermaid"):
            if vdict.get(key) and len(schema_parts) < 3:
                schema_parts.append(str(vdict[key]))

    schema_section = (
        "<!-- AI_SCHEMA_START -->\n" + "\n\n".join(schema_parts)
        if schema_parts
        else "<!-- AI_SCHEMA_START -->"
    )

    # Section 4 : SOURCES strictement pertinentes numérotées [1], [2]...
    if sources:
        src_lines = [
            f"[{i}] [{lbl}]({url})" if url else f"[{i}] {lbl}"
            for i, (lbl, url) in enumerate(sources, start=1)
        ]
        sources_section = "<!-- AI_SOURCES_START -->\n" + "\n".join(src_lines)
    else:
        sources_section = "<!-- AI_SOURCES_START -->\nAucune source externe vérifiée disponible pour cette question."

    assembled = f"{texte_seul}\n\n<!-- AI_IMAGE_SLOT -->\n\n{schema_section}\n\n{sources_section}"
    if relances:
        assembled += "\n\n" + "\n".join(f"[[{q}]]" for q in relances[:_MAX_RELANCES])
    return assembled


def controler_descriptions_schemas(texte: str, llm: Any = None, lang: str = "fr") -> str:
    """Contrôle qualité avant affichage des descriptions dans les blocs ```schema``` et ```chart```.

    Vérifie : non vide, 20 à 70 mots, mentionne >= 2 éléments réels du schéma, aucune formule générique,
    aucune répétition de la légende. Régénère silencieusement (ou synthétise depuis les éléments réels) sinon.
    """
    from ui_visuals import (  # noqa: PLC0415
        build_grounded_schema_description,
        extract_schema_elements,
        validate_chart_spec,
        validate_schema_description,
        validate_schema_object,
    )

    if not texte or ("```schema" not in texte.lower() and "```chart" not in texte.lower()):
        return texte

    def _regen_desc(schema_content: str, legend: str, elements: list[str], spec: dict | None) -> str:
        if llm is not None:
            try:
                els_txt = ", ".join(elements[:8]) if elements else "(éléments du schéma)"
                prompt = (
                    "Rédige UNIQUEMENT une courte description factuelle de 2 à 3 phrases (25 à 55 mots) "
                    "expliquant ce que montre ce schéma et comment le lire.\n"
                    f"Éléments réellement présents dans le schéma à citer (au moins 2) : {els_txt}.\n"
                    f"Légende déjà affichée (NE PAS la répéter) : {legend}\n"
                    "INTERDIT : formule générique, titre, préfixe, excuse ou information absente du schéma.\n"
                    f"Contenu du schéma :\n{schema_content[:900]}"
                )
                cand = clean_meta_and_repetitions(_nettoyer_reponse(str(llm.invoke(prompt).content)))
                ok_c, _ = validate_schema_description(cand, schema_content, legend=legend, spec=spec, extra_elements=elements)
                if ok_c:
                    return cand
            except Exception:  # noqa: BLE001
                pass
        return build_grounded_schema_description(
            schema_content,
            schema_kind="chart" if spec is not None else "mermaid",
            legend=legend,
            spec=spec,
            extra_elements=elements,
            lang=lang,
        )

    def _replace_schema_block(m: re.Match) -> str:
        full = m.group(0)
        body = re.sub(r"^```schema\s*|\s*```$", "", full, flags=re.I).strip()
        obj, err = validate_schema_object(body)
        if obj is None or err:
            return full
        spec = None
        if obj["schema_kind"] == "chart":
            spec, _ = validate_chart_spec(obj["schema"])
        elements = extract_schema_elements(obj["schema"], spec=spec)
        ok_d, _ = validate_schema_description(
            obj["description"],
            obj["schema"],
            legend=obj["legende"],
            spec=spec,
            extra_elements=elements,
        )
        if not ok_d:
            obj["description"] = _regen_desc(obj["schema"], obj["legende"], elements, spec)
        out_payload = {
            "schema": obj["schema"],
            "legende": obj["legende"],
            "description": obj["description"],
            "source": obj["source"],
        }
        return "```schema\n" + json.dumps(out_payload, ensure_ascii=False) + "\n```"

    return re.sub(r"```schema\b[\s\S]*?```", _replace_schema_block, texte, flags=re.I)


def valider_et_reparer_schemas(
    texte: str,
    *,
    demande: str,
    llm: Any = None,
    fiche_verifiee: dict[str, Any] | None = None,
    max_tentatives: int = 2,
) -> str:
    """Étape 3 du pipeline schéma : valide la syntaxe Mermaid/Chart/SVG avant affichage et
    régénère silencieusement jusqu'à `max_tentatives` (2 max) en cas d'erreur."""
    from ui_visuals import (  # noqa: PLC0415
        validate_chart_spec,
        validate_mermaid_syntax,
        validate_schema_object,
        validate_svg_syntax,
    )

    if not texte:
        return texte

    def _check_block(lang_tag: str, body: str) -> tuple[bool, str | None]:
        if lang_tag == "mermaid":
            return validate_mermaid_syntax(body)
        if lang_tag == "chart":
            spec, err = validate_chart_spec(body)
            return spec is not None, err
        if lang_tag == "schema":
            obj, err = validate_schema_object(body)
            if obj is None:
                return False, err
            if obj["schema_kind"] == "mermaid":
                return validate_mermaid_syntax(obj["schema"])
            if obj["schema_kind"] == "chart":
                spec, c_err = validate_chart_spec(obj["schema"])
                return spec is not None, c_err
            if obj["schema_kind"] == "svg":
                return validate_svg_syntax(obj["schema"])
            return True, None
        return True, None

    def _repair_match(m: re.Match) -> str:
        full = m.group(0)
        m_head = re.match(r"^```(mermaid|chart|schema)\s*\n?([\s\S]*?)\n?```$", full, flags=re.I)
        if not m_head:
            return full
        lang_tag = m_head.group(1).lower()
        body = m_head.group(2).strip()
        ok, err = _check_block(lang_tag, body)
        if ok:
            return full

        if llm is not None:
            for _ in range(max(1, min(int(max_tentatives), 2))):
                try:
                    fix_prompt = (
                        f"Corrige uniquement la syntaxe du bloc ```{lang_tag}``` ci-dessous (erreur : {err}).\n"
                        f"Sujet : {demande[:180]}\n"
                        f"Renvoie UNIQUEMENT le bloc ```{lang_tag} ... ``` valide, sans aucun autre texte.\n\n"
                        f"Bloc à corriger :\n```{lang_tag}\n{body[:900]}\n```"
                    )
                    repaired = _nettoyer_reponse(str(llm.invoke(fix_prompt).content))
                    m_rep = re.search(rf"```{lang_tag}\s*\n?([\s\S]*?)\n?```", repaired, flags=re.I)
                    cand_body = m_rep.group(1).strip() if m_rep else repaired.strip()
                    ok_r, err = _check_block(lang_tag, cand_body)
                    if ok_r:
                        return f"```{lang_tag}\n{cand_body}\n```"
                except Exception:  # noqa: BLE001
                    break

        # Repli déterministe propre depuis la fiche vérifiée si disponible (en préservant le type demandé)
        if fiche_verifiee is not None:
            from facts_store import build_default_sheet_visual  # noqa: PLC0415

            vdict = fiche_verifiee.get("verified_visuals") or {}
            pref_keys = (
                ("comparison_chart", "primary_mermaid", "position_mermaid")
                if lang_tag == "chart"
                else ("primary_mermaid", "position_mermaid", "comparison_chart")
            )
            fallback_vis = next((vdict[k] for k in pref_keys if vdict.get(k)), "") or build_default_sheet_visual(
                fiche_verifiee
            )
            if fallback_vis:
                m_fb = _VISUAL_FENCE_RE.search(fallback_vis)
                if m_fb:
                    return m_fb.group(0)
        return full

    return _VISUAL_FENCE_RE.sub(_repair_match, texte)


def _assurer_structure_4_sections(
    texte: str,
    *,
    demande: str,
    branche: str,
    llm: Any = None,
    traces: list[dict] | None = None,
    fiche_verifiee: dict[str, Any] | None = None,
) -> str:
    """Vérifie le format propre (TEXTE -> IMAGE -> SCHÉMA -> SOURCES), régénère silencieusement si invalide,
    valide/répare les schémas (2 tentatives max), contrôle la qualité des descriptions, puis normalise si besoin."""
    propre = clean_meta_and_repetitions(texte)
    lang = _detecter_langue_simple(demande)
    ok, erreurs = verifier_structure_reponse(propre)
    if ok:
        repaired = valider_et_reparer_schemas(propre, demande=demande, llm=llm, fiche_verifiee=fiche_verifiee)
        return controler_descriptions_schemas(repaired, llm=llm, lang=lang)

    candidat = propre
    # Régénération silencieuse (sans jamais demander au modèle de s'excuser ni de commenter la correction)
    if llm is not None and erreurs:
        try:
            prompt_fix = (
                "Rédige directement une réponse scientifique propre et sans répétition à la question suivante.\n"
                "INTERDIT : n'écris pas « Question : », « Réponse : », aucune excuse, aucun méta-commentaire, "
                "aucun titre numéroté (« 2 · Image », « 3 · Schéma »).\n"
                "Structure exacte :\n"
                "1. Explication claire avec repères [1], [2]...\n"
                "2. Ligne : <!-- AI_IMAGE_SLOT -->\n"
                "3. Ligne : <!-- AI_SCHEMA_START --> suivie d'un bloc ```schema``` JSON "
                "{\"schema\":\"...\",\"legende\":\"...\",\"description\":\"2 à 3 phrases (25-55 mots) citant >= 2 éléments du schéma\",\"source\":\"généré par l'IA\"}\n"
                "4. Ligne : <!-- AI_SOURCES_START --> suivie de liens numérotés [1], [2]... strictement sur le sujet.\n\n"
                f"Sujet : {demande[:260]}\n"
                + (f"\n{format_fact_sheet_for_prompt(fiche_verifiee)}\n" if fiche_verifiee else "")
            )
            rep = llm.invoke(prompt_fix)
            regen = clean_meta_and_repetitions(_nettoyer_reponse(str(rep.content)))
            if regen:
                candidat = regen
        except Exception:  # noqa: BLE001
            pass

    if fiche_verifiee is not None:
        candidat = verify_and_enrich_fact_sheet_response(candidat, fiche_verifiee)

    ok_after, _ = verifier_structure_reponse(candidat)
    if ok_after:
        repaired = valider_et_reparer_schemas(candidat, demande=demande, llm=llm, fiche_verifiee=fiche_verifiee)
        return controler_descriptions_schemas(repaired, llm=llm, lang=lang)

    normalized = _normaliser_structure_4_sections(
        candidat,
        demande=demande,
        branche=branche,
        traces=traces,
        fiche_verifiee=fiche_verifiee,
    )
    repaired = valider_et_reparer_schemas(normalized, demande=demande, llm=llm, fiche_verifiee=fiche_verifiee)
    return controler_descriptions_schemas(repaired, llm=llm, lang=lang)


_RELANCE_JSON_FENCE_RE = re.compile(
    r"```(?:suggestions|json)\s*\n?(\{[\s\S]*?\"suggestions\"[\s\S]*?\})\s*\n?```",
    flags=re.I,
)
_RELANCE_JSON_INLINE_RE = re.compile(
    r"(\{\s*\"suggestions\"\s*:\s*\[[\s\S]*?\]\s*\})\s*$",
    flags=re.I,
)
_RELANCE_BRACKET_RE = re.compile(r"\[\[\s*(.*?)\s*\]\]", flags=re.S)
_RELANCE_BLOCK_RE = re.compile(r"<u>\s*(?:<strong>|<b>)?(.*?)(?:</strong>|</b>)?\s*</u>", flags=re.I | re.S)
_RELANCE_GENERIQUE_RE = re.compile(
    r"^\s*(?:autre\s+chose|as-tu\s+d['’]autres\s+questions|avez-vous\s+d['’]autres\s+questions"
    r"|puis-je\s+(?:t['’]|vous\s+)aider\s+pour\s+autre\s+chose|anything\s+else|any\s+other\s+questions?)\s*[?？]?\s*$",
    flags=re.I,
)
_RELANCE_PREFIXE_INTERDIT_RE = re.compile(
    r"^\s*(?:"
    r"tu\s+(?:aimerais|voudrais|serais|veux|souhaites|peux)\b|"
    r"ça\s+te\s+dirait\b|souhaites-tu\b|veux-tu\b|aimerais-tu\b|voudrais-tu\b|"
    r"would\s+you\b|are\s+you\s+curious\b|do\s+you\s+want\b|want\s+to\b|"
    r"¿?(?:te\s+gustar[ií]a|quieres\s+que|tienes\s+curiosidad)\b|"
    r"m[öo]chtest\s+du\b|soll\s+ich\b|bist\s+du\s+neugierig\b|"
    r"ti\s+piacerebbe\b|vuoi\s+che\b|sei\s+curioso\b"
    r")",
    flags=re.I,
)
_MIN_RELANCES = 3
_MAX_RELANCES = 3
_MAX_RELANCE_LEN = 70


def _nettoyer_contenu_relance(contenu: str) -> str:
    """Nettoie le texte d'une question suggérée directe."""
    propre = re.sub(r"</?(?:u|strong|b|em|i)\b[^>]*>", "", contenu or "", flags=re.I)
    propre = re.sub(r"^[\s\-*•🔘→✦]+", "", propre)
    propre = re.sub(r"^\d+[\.)]\s+", "", propre)
    propre = re.sub(r"\s+", " ", propre).strip()
    for delim in ("**", "__", "*", "_"):
        while propre.startswith(delim) and propre.endswith(delim) and len(propre) > 2 * len(delim):
            propre = propre[len(delim) : -len(delim)].strip()
    propre = propre.strip("\"'«»“”[] ").strip()
    if propre and not (propre.endswith("?") or propre.endswith("？")):
        propre = propre.rstrip(".!;: ") + " ?"
    return propre


def _relance_est_valide(question: str, demande_utilisateur: str = "") -> bool:
    """Valide une suggestion : question directe, < 70 car., sans préfixe « Tu ... », non générique, distincte de la demande."""
    if not question:
        return False
    if not (10 <= len(question) <= _MAX_RELANCE_LEN):
        return False
    if not ("?" in question or "？" in question):
        return False
    if _RELANCE_GENERIQUE_RE.match(question):
        return False
    if _RELANCE_PREFIXE_INTERDIT_RE.match(question):
        return False
    if demande_utilisateur:
        q_norm = re.sub(r"\W+", "", question.lower())
        d_norm = re.sub(r"\W+", "", demande_utilisateur.lower())
        if q_norm and d_norm and (q_norm == d_norm or q_norm in d_norm or d_norm in q_norm):
            return False
    return True


def _dedoublonner_relances(
    relances: list[str],
    limite: int = _MAX_RELANCES,
    demande_utilisateur: str = "",
) -> list[str]:
    """Déduplique et valide les questions suggérées en conservant leur ordre."""
    vues: set[str] = set()
    resultat: list[str] = []
    for raw in relances:
        q = _nettoyer_contenu_relance(raw)
        if not _relance_est_valide(q, demande_utilisateur=demande_utilisateur):
            continue
        cle = re.sub(r"\W+", "", q.lower())
        if cle in vues:
            continue
        vues.add(cle)
        resultat.append(q)
        if len(resultat) >= limite:
            break
    return resultat


def extraire_relances(texte: str, demande_utilisateur: str = "") -> tuple[str, list[str]]:
    """Sépare le corps de la réponse IA et les suggestions au format JSON `{"suggestions": [...]}` (ou legacy `[[...]]`)."""
    if not texte:
        return "", []
    corps = texte
    trouvees: list[str] = []

    # 1. Format principal JSON {"suggestions": ["...", "...", "..."]}
    for pattern in (_RELANCE_JSON_FENCE_RE, _RELANCE_JSON_INLINE_RE):
        for m in pattern.finditer(corps):
            try:
                obj = json.loads(m.group(1))
                if isinstance(obj, dict) and isinstance(obj.get("suggestions"), list):
                    trouvees.extend(str(item) for item in obj["suggestions"] if str(item).strip())
            except json.JSONDecodeError:
                pass
        corps = pattern.sub("", corps)

    # 2. Compatibilité ascendante avec les anciennes réponses `[[...]]`
    for m in _RELANCE_BRACKET_RE.finditer(corps):
        trouvees.append(m.group(1))
    corps = re.sub(r"^[ \t]*(?:[-*•🔘→]\s*|\d+[\.)]\s*)?\[\[.*?\]\][ \t]*$", "", corps, flags=re.M | re.S)
    corps = _RELANCE_BRACKET_RE.sub("", corps)
    corps = re.sub(
        r"\n+(?:\*\*)?\s*(?:questions?\s+(?:de\s+relance|sugg[eé]r[eé]es?)|pour\s+aller\s+plus\s+loin|follow[- ]?up\s+questions?)\s*:?\s*(?:\*\*)?\s*$",
        "",
        corps.rstrip(),
        flags=re.I,
    )
    corps = re.sub(r"\n{3,}", "\n\n", corps).strip()
    relances = _dedoublonner_relances(trouvees, limite=_MAX_RELANCES, demande_utilisateur=demande_utilisateur)
    return corps, relances


def _detecter_langue_simple(texte: str) -> str:
    """Détection légère de la langue pour le repli déterministe hors LLM."""
    if not texte:
        return "fr"
    if re.search(r"[\u0B80-\u0BFF]", texte):
        return "ta"
    low = f" {texte.lower()} "
    if any(w in low for w in (" the ", " what ", " why ", " how ", " which ", " show ", " plot ", " tell me ")):
        return "en"
    if any(w in low for w in (" qué ", " cómo ", " por qué ", " cuál ", " muestra ")):
        return "es"
    if any(w in low for w in (" warum ", " welche ", " zeige ", " wie viele ")):
        return "de"
    if any(w in low for w in (" perché ", " quale ", " mostra ", " quante ")):
        return "it"
    return "fr"


def _relances_secours_deterministes(demande: str, branche: str) -> list[str]:
    """Retourne 3 questions directes (< 70 car., sans préfixe « Tu »), ancrées sur le sujet."""
    sheet = detect_fact_sheet(demande)
    if sheet and sheet.get("default_followups"):
        return list(sheet["default_followups"])[:3]

    lang = _detecter_langue_simple(demande)
    if lang == "en":
        par_branche = {
            "documentation": [
                "How does this phenomenon appear in NASA's exoplanet catalog?",
                "Which observational biases affect these measurements most?",
                "Which known exoplanets best illustrate this concept?",
            ],
            "analyse": [
                "How do these results vary by discovery method?",
                "What does the temperature vs radius distribution look like?",
                "Which observatories contributed the most detections?",
            ],
            "visualisation": [
                "How would a logarithmic scale change this chart?",
                "Which planets stand out as outliers in this dataset?",
                "What are the median values for each planet group?",
            ],
        }
        return par_branche.get(branche, par_branche["documentation"])
    if lang == "ta":
        return [
            "NASA புறக்கோள் பட்டியலில் இது எவ்வாறு தெரிகிறது?",
            "எந்த கண்காணிப்பு சார்புகள் இந்த அளவீடுகளை பாதிக்கின்றன?",
            "இதை விளக்கும் முக்கிய புறக்கோள் எடுத்துக்காட்டுகள் எவை?",
        ]

    par_branche_fr = {
        "documentation": [
            "Comment ce phénomène se manifeste-t-il dans le catalogue NASA ?",
            "Quels biais observationnels influencent ces mesures ?",
            "Quelles exoplanètes connues illustrent le mieux ce sujet ?",
        ],
        "analyse": [
            "Comment ces chiffres varient-ils selon la méthode de détection ?",
            "Quelles exoplanètes se distinguent comme valeurs extrêmes ?",
            "Quel lien existe entre rayon planétaire et température ?",
        ],
        "visualisation": [
            "Que révèle une échelle logarithmique sur ces données ?",
            "Quels chiffres médians ressortent pour chaque groupe ?",
            "Quels biais expliquent cette répartition dans pscomppars ?",
        ],
    }
    return par_branche_fr.get(branche, par_branche_fr["documentation"])


def _extraire_relances_legacy_ou_brutes(corps: str) -> tuple[str, list[str]]:
    """Nettoie d'éventuelles relances HTML legacy `<u>...</u>` en fin de réponse."""
    trouvees: list[str] = []
    travail = corps.strip()

    while True:
        m_u = re.search(
            r"(?:\n+[ \t]*[-*•🔘→]?\s*|\s+)<u>\s*(?:<strong>|<b>)?(.*?)(?:</strong>|</b>)?\s*</u>\s*$",
            travail,
            flags=re.I | re.S,
        )
        if not m_u:
            break
        cand = _nettoyer_contenu_relance(m_u.group(1))
        avant = travail[: m_u.start()].rstrip()
        if not avant:
            break
        travail = avant
        if _relance_est_valide(cand):
            trouvees.insert(0, cand)

    return travail.strip(), _dedoublonner_relances(trouvees, limite=_MAX_RELANCES)


def _generer_relances_secours(
    llm: Any,
    demande: str,
    reponse: str,
    branche: str,
    existantes: list[str] | None = None,
) -> list[str]:
    """Génère silencieusement (en JSON strict) jusqu'à 3 questions directes valides (< 70 car., sans préfixe « Tu »)."""
    relances = _dedoublonner_relances(list(existantes or []), limite=_MAX_RELANCES, demande_utilisateur=demande)
    if llm is not None and len(relances) < _MIN_RELANCES:
        manquantes = _MAX_RELANCES - len(relances)
        try:
            prompt_relance = (
                f"Propose exactement {manquantes} questions directes et naturelles pour approfondir le sujet ci-dessous.\n"
                "Règles strictes :\n"
                "- Format JSON UNIQUEMENT : {\"suggestions\": [\"...\", \"...\"]}\n"
                "- Vraies questions directes (< 70 caractères chacune), dans la langue de l'utilisateur.\n"
                "- INTERDIT : aucun préfixe « Tu aimerais », « Tu voudrais », « Tu serais curieux », « Ça te dirait ».\n"
                "- 3 angles distincts : comprendre (pourquoi/comment), comparer/approfondir, cas concret/actualité.\n"
                "- Ne répète ni la question posée ni les faits déjà donnés.\n\n"
                f"Question posée : {demande[:240]}\n"
                f"Réponse affichée : {reponse[:550]}\n"
                + (f"Suggestions déjà retenues : {relances}\n" if relances else "")
            )
            brut = _nettoyer_reponse(str(llm.invoke(prompt_relance).content))
            _, extraites = extraire_relances(brut, demande_utilisateur=demande)
            if not extraites:
                m_obj = re.search(r"\{[\s\S]*\}", brut)
                if m_obj:
                    try:
                        parsed = json.loads(m_obj.group(0))
                        if isinstance(parsed, dict) and isinstance(parsed.get("suggestions"), list):
                            extraites = [str(x) for x in parsed["suggestions"]]
                    except json.JSONDecodeError:
                        pass
            relances = _dedoublonner_relances(relances + extraites, limite=_MAX_RELANCES, demande_utilisateur=demande)
        except Exception:  # noqa: BLE001
            pass

    if len(relances) < _MIN_RELANCES:
        relances = _dedoublonner_relances(
            relances + _relances_secours_deterministes(demande, branche),
            limite=_MAX_RELANCES,
            demande_utilisateur=demande,
        )
    return relances[:_MAX_RELANCES]


def _assurer_relance_formatee(
    texte: str,
    demande: str = "",
    branche: str = "documentation",
    llm: Any = None,
) -> str:
    """Garantit que toute réponse de l'Assistant IA se termine par 3 suggestions directes en JSON strict."""
    propre = _nettoyer_reponse(texte)
    if not propre:
        return ""
    corps, relances = extraire_relances(propre, demande_utilisateur=demande)
    if len(relances) < _MIN_RELANCES:
        corps, legacy = _extraire_relances_legacy_ou_brutes(corps)
        relances = _dedoublonner_relances(relances + legacy, limite=_MAX_RELANCES, demande_utilisateur=demande)
    if len(relances) < _MIN_RELANCES:
        relances = _generer_relances_secours(
            llm=llm,
            demande=demande,
            reponse=corps,
            branche=branche,
            existantes=relances,
        )
    bloc_json = "```suggestions\n" + json.dumps({"suggestions": relances[:_MAX_RELANCES]}, ensure_ascii=False) + "\n```"
    if not corps:
        return bloc_json
    return f"{corps}\n\n{bloc_json}"


def _extraire_derniere_relance_assistant(messages: list) -> str:
    """Extrait les dernières questions de relance posées par l'assistant dans l'historique."""
    for msg in reversed(messages):
        if getattr(msg, "type", None) == "ai":
            contenu = str(msg.content or "")
            _, relances = extraire_relances(contenu)
            if relances:
                return " / ".join(relances)
            m = list(_RELANCE_BLOCK_RE.finditer(contenu))
            if m:
                return _nettoyer_contenu_relance(m[-1].group(1))
            return contenu[-240:].strip()
    return ""


def _derniere_demande_utilisateur(messages: list) -> str:
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage) or getattr(msg, "type", None) == "human":
            return str(msg.content)
    return str(messages[-1].content) if messages else ""


def _extraire_trace_outils(messages_agent: list) -> list[dict]:
    """Extrait proprement les appels d'outils MCP et leurs sorties pour la traçabilité."""
    traces: list[dict] = []
    appels_par_id: dict[str, dict] = {}
    for m in messages_agent:
        if getattr(m, "tool_calls", None):
            for tc in m.tool_calls:
                entree = {
                    "outil": tc.get("name"),
                    "arguments": tc.get("args"),
                    "resultat": None,
                }
                traces.append(entree)
                if tc.get("id"):
                    appels_par_id[tc["id"]] = entree
        elif getattr(m, "type", None) == "tool":
            tc_id = getattr(m, "tool_call_id", None)
            contenu = str(m.content)
            outil_nom = (
                appels_par_id[tc_id].get("outil")
                if tc_id and tc_id in appels_par_id
                else getattr(m, "name", "outil")
            )
            max_len = 4500 if outil_nom == "chercher_documentation" else 1400
            extrait = contenu if len(contenu) <= max_len else contenu[:max_len] + "\n...[tronqué]"
            if tc_id and tc_id in appels_par_id:
                appels_par_id[tc_id]["resultat"] = extrait
            else:
                traces.append({"outil": outil_nom, "arguments": {}, "resultat": extrait})
    return traces


def _formater_contexte_recent(messages: list, resume_conv: str, max_msgs: int = 6) -> str:
    parties: list[str] = []
    if resume_conv:
        parties.append(f"Résumé des échanges précédents :\n{resume_conv}")
    recents = messages[-max_msgs:]
    if recents:
        lignes = []
        for m in recents:
            role = "Utilisateur" if getattr(m, "type", None) == "human" else "Assistant"
            txt = str(m.content)
            # Conserver le début ET la fin (où se trouve la question de relance de l'assistant)
            if len(txt) > 460:
                txt = txt[:220] + " [...] " + txt[-220:]
            lignes.append(f"- {role} : {txt}")
        parties.append("Échanges récents :\n" + "\n".join(lignes))
    return "\n\n".join(parties)


def _construire_messages_agent(messages: list, resume_conv: str) -> list:
    """Construit l'entrée d'un sous-agent en injectant le résumé de conversation si disponible."""
    historique: list = []
    if resume_conv:
        historique.append(
            HumanMessage(content=f"[Contexte résumé de la conversation précédente]\n{resume_conv}")
        )
    for m in messages[-6:]:
        if getattr(m, "type", None) == "human":
            historique.append(HumanMessage(content=str(m.content)))
        elif getattr(m, "type", None) == "ai":
            historique.append(AIMessage(content=str(m.content)))
    return historique


def _normaliser_texte_outil_mcp(resultat: Any) -> str:
    """Convertit le retour d'un outil MCP (str ou blocs list[dict]) en chaîne lisible."""
    if isinstance(resultat, str):
        return resultat
    if isinstance(resultat, list):
        morceaux = []
        for elem in resultat:
            if isinstance(elem, dict) and "text" in elem:
                morceaux.append(str(elem["text"]))
            else:
                morceaux.append(str(elem))
        return "\n".join(morceaux)
    return str(resultat)


async def construire_graphe():
    """Charge les outils depuis le serveur MCP, crée les nœuds et compile le StateGraph avec checkpointer."""
    llm_routeur = get_llm(temperature=0.0, max_tokens=200, timeout=90)
    llm = get_llm(temperature=0.2, max_tokens=1400, timeout=120)
    llm_viz = get_llm(temperature=0.0, max_tokens=1100, timeout=120)

    liste_outils = await CLIENT_MCP.get_tools()
    outils = {o.name: o for o in liste_outils}

    outils_doc = [
        outils[nom]
        for nom in ("chercher_documentation",)
        if nom in outils
    ]

    agent_doc = create_agent(
        model=llm,
        tools=outils_doc,
        system_prompt=SYSTEM_PROMPT_DOC,
    )

    outils_analyse = [
        outils[nom]
        for nom in ("resumer_dataset", "statistiques", "filtrer_et_compter")
        if nom in outils
    ]

    agent_analyse = create_agent(
        model=llm,
        tools=outils_analyse,
        system_prompt=SYSTEM_PROMPT_ANALYSE,
    )

    df_cache = _charger_dataset()

    # 1. Nœud mémoire contexte long : résume les anciens messages au-delà de SEUIL_MEMOIRE
    def resumer_historique(etat: EtatAssistant) -> dict:
        msgs = etat.get("messages", [])
        if len(msgs) <= SEUIL_MEMOIRE:
            return {}

        a_resumer = msgs[:-CONSERVER_RECENTS]
        ancien_resume = etat.get("resume_conversation", "")
        texte_echange = "\n".join(
            f"{'Utilisateur' if getattr(m, 'type', None) == 'human' else 'Assistant'}: {m.content}"
            for m in a_resumer
        )
        prompt = (
            "Résume de façon concise (5 à 8 lignes maximum) l'historique suivant d'une conversation "
            "d'analyse de données en astronomie, en conservant les colonnes évoquées, les filtres, "
            "les chiffres calculés et les choix de l'utilisateur.\n\n"
            + (f"Résumé antérieur :\n{ancien_resume}\n\n" if ancien_resume else "")
            + f"Nouveaux échanges à intégrer :\n{texte_echange}"
        )
        nouveau_resume = _nettoyer_reponse(llm.invoke(prompt).content)
        suppressions = [RemoveMessage(id=m.id) for m in a_resumer if getattr(m, "id", None)]
        return {
            "resume_conversation": nouveau_resume,
            "messages": suppressions,
        }

    # 2. Nœud routeur : sortie Pydantic avec raisonnement AVANT la décision
    def routeur(etat: EtatAssistant) -> dict:
        contexte = _formater_contexte_recent(
            etat.get("messages", []),
            etat.get("resume_conversation", ""),
        )
        derniere = _derniere_demande_utilisateur(etat.get("messages", []))
        consigne = (
            "Tu es le routeur d'un assistant d'analyse de données sur les exoplanètes (NASA Exoplanet Archive).\n"
            "Choisis la branche la plus appropriée pour répondre à la DERNIÈRE demande de l'utilisateur :\n"
            "- `documentation` : définition d'une colonne (ex. `pl_bmassprov`, `pl_eqt`, `sy_vmag`), "
            "méthodologie de l'archive (`pscomppars` vs `ps`), explication astrophysique (Radius Valley / Fulton gap, "
            "méthodes de détection, biais observationnels), questions sur les articles scientifiques ou questions "
            "générales d'astronomie (ex. Lune, planètes du Système solaire, télescopes, trous noirs).\n"
            "- `analyse` : question chiffrée nécessitant un calcul sur le dataset CSV (moyenne, médiane, nombre "
            "d'exoplanètes, maximum, classement par méthode ou observatoire, filtrage conditionnel).\n"
            "- `visualisation` : demande de graphique, courbe, histogramme, nuage de points, comparaison visuelle "
            "ou dashboard HTML.\n\n"
            "Réponds de manière très concise (1 à 2 phrases courtes dans `raisonnement`).\n"
            "Tiens compte du contexte conversationnel si la dernière demande est une question de suivi "
            "(ex. « Et pour Radial Velocity ? »), une réponse courte à une relance (ex. « Oui », « Vas-y ») "
            "ou une suggestion cliquée (ex. « Tu aimerais savoir ... ? », « Tu voudrais que je t'explique ... ? ») : "
            "choisis toujours la branche correspondant au sujet demandé.\n\n"
            f"{contexte}\n\n"
            f"DERNIÈRE DEMANDE À ROUTER : {derniere}"
        )
        decision: Route = structurer(llm_routeur, Route, consigne, essais=3)
        return {
            "destination": decision.destination,
            "raisonnement_routeur": decision.raisonnement,
            "remarque_humaine": None,
            "dashboard": None,
            "figures": [],
            "recommandation": None,
            "journal": [],
            "code": "",
            "trace_outils": [],
        }

    def choisir_branche(etat: EtatAssistant) -> Literal["documentation", "analyse", "visualisation"]:
        dest = etat.get("destination", "analyse")
        if dest in ("documentation", "analyse", "visualisation"):
            return dest
        return "analyse"

    # 3. Branche documentation : Agent RAG (create_agent + outil MCP `chercher_documentation`, recursion_limit=8)
    #    Avec injection de fiche de faits vérifiés (NASA/ESA) et repli garanti via MCP.
    async def noeud_documentation(etat: EtatAssistant) -> dict:
        entree = _construire_messages_agent(
            etat.get("messages", []),
            etat.get("resume_conversation", ""),
        )
        demande = _derniere_demande_utilisateur(etat.get("messages", []))
        hors_corpus, fiche_verifiee = is_off_topic_for_exoplanet_corpus(demande)
        if fiche_verifiee is None:
            fiche_verifiee = detect_fact_sheet(demande)
        bloc_fiche = format_fact_sheet_for_prompt(fiche_verifiee) if fiche_verifiee else ""

        if bloc_fiche:
            entree_agent = list(entree[:-1]) + [
                HumanMessage(
                    content=(
                        f"{bloc_fiche}\n\n"
                        f"QUESTION DE L'UTILISATEUR :\n{demande}"
                    )
                )
            ]
        else:
            entree_agent = entree

        traces: list[dict] = []
        texte_final = ""
        try:
            res = await agent_doc.ainvoke({"messages": entree_agent}, config={"recursion_limit": 8})
            msgs_res = res.get("messages", [])
            traces = _extraire_trace_outils(msgs_res)
            texte_final = _nettoyer_reponse(msgs_res[-1].content) if msgs_res else ""
        except Exception:  # noqa: BLE001
            traces = []
            texte_final = ""

        # Garantie RAG : si le modèle n'a pas appelé `chercher_documentation` (ex. modèle local 1.5B),
        # on force l'appel MCP puis on synthétise à partir des passages pertinents et/ou de la fiche vérifiée.
        if not traces and "chercher_documentation" in outils:
            relance_prec = _extraire_derniere_relance_assistant(etat.get("messages", []))
            requete_rag = (
                f"{demande} — {relance_prec}"
                if len(demande.strip()) < 45 and relance_prec
                else demande
            )
            brut = await outils["chercher_documentation"].ainvoke({"requete": requete_rag, "k": 4})
            passages_txt = _normaliser_texte_outil_mcp(brut)
            traces = [
                {
                    "outil": "chercher_documentation",
                    "arguments": {"requete": requete_rag, "k": 4},
                    "resultat": passages_txt[:4500] + ("\n...[tronqué]" if len(passages_txt) > 4500 else ""),
                }
            ]
            contexte_recent = _formater_contexte_recent(
                etat.get("messages", [])[:-1],
                etat.get("resume_conversation", ""),
                max_msgs=4,
            )
            prompt_doc = (
                f"{SYSTEM_PROMPT_DOC}\n\n"
                + (f"Contexte récent de la conversation :\n{contexte_recent}\n\n" if contexte_recent else "")
                + (f"{bloc_fiche}\n\n" if bloc_fiche else "")
                + (
                    ""
                    if hors_corpus and bloc_fiche
                    else f"PASSAGES EXTRAITS DU CORPUS VIA MCP (`chercher_documentation`) :\n{passages_txt}\n\n"
                )
                + f"QUESTION DE L'UTILISATEUR :\n{demande}\n\n"
                + "Rédige une réponse claire, exacte, structurée et visuelle (schémas ```mermaid``` et/ou graphiques JSON ```chart``` "
                + "pertinents intégrés au bon endroit dans le texte, max 3 visuels, chacun introduit par une phrase et suivi d'une légende), "
                + "en citant tes sources, puis termine obligatoirement par 2 ou 3 questions de relance au format `[[...]]` (une par ligne)."
            )
            rep = llm.invoke(prompt_doc)
            texte_final = _nettoyer_reponse(rep.content)

        if hors_corpus and fiche_verifiee is not None and texte_final:
            texte_final = verify_and_enrich_fact_sheet_response(texte_final, fiche_verifiee)

        texte_final = _assurer_structure_4_sections(
            texte_final or "Aucune réponse documentaire produite.",
            demande=demande,
            branche="documentation",
            llm=llm,
            traces=traces,
            fiche_verifiee=fiche_verifiee,
        )

        texte_final = _assurer_relance_formatee(
            texte_final,
            demande=demande,
            branche="documentation",
            llm=llm,
        )

        return {
            "messages": [AIMessage(content=texte_final)],
            "trace_outils": traces,
        }

    # 4. Branche analyse : agent ReAct multi-outils MCP borné par recursion_limit
    async def noeud_analyse(etat: EtatAssistant) -> dict:
        entree = _construire_messages_agent(
            etat.get("messages", []),
            etat.get("resume_conversation", ""),
        )
        demande = _derniere_demande_utilisateur(etat.get("messages", []))
        res = await agent_analyse.ainvoke({"messages": entree}, config={"recursion_limit": 10})
        msgs_res = res.get("messages", [])
        traces_analyse = _extraire_trace_outils(msgs_res)
        texte_final = _nettoyer_reponse(msgs_res[-1].content) if msgs_res else "Aucune réponse produite."
        texte_final = _assurer_structure_4_sections(
            texte_final,
            demande=demande,
            branche="analyse",
            llm=llm,
            traces=traces_analyse,
        )
        texte_final = _assurer_relance_formatee(
            texte_final,
            demande=demande,
            branche="analyse",
            llm=llm,
        )
        return {
            "messages": [AIMessage(content=texte_final)],
            "trace_outils": traces_analyse,
        }

    # 5. Branche visualisation : résumé via MCP + pipeline autonome (JSON CoT -> code -> exec isolé -> réparation)
    async def noeud_visualisation(etat: EtatAssistant) -> dict:
        demande = _derniere_demande_utilisateur(etat.get("messages", []))
        resume_conv = etat.get("resume_conversation", "")
        relance_prec = _extraire_derniere_relance_assistant(etat.get("messages", []))
        morceaux_demande = [demande]
        if len(demande.strip()) < 60 and relance_prec:
            morceaux_demande.append(f"(En réponse à la proposition de l'assistant : {relance_prec})")
        if resume_conv:
            morceaux_demande.append(f"(Contexte de conversation : {resume_conv})")
        demande_enrichie = "\n".join(morceaux_demande)

        remarque = etat.get("remarque_humaine")
        code_prec = etat.get("code") or None

        # Appel explicite de l'outil MCP `resumer_dataset` pour respecter la règle "tous les outils via MCP"
        brut_resume = await outils["resumer_dataset"].ainvoke({"max_lignes": 5})
        resume_mcp = _normaliser_texte_outil_mcp(brut_resume)
        traces = [
            {
                "outil": "resumer_dataset",
                "arguments": {"max_lignes": 5},
                "resultat": resume_mcp[:800] + ("\n...[tronqué]" if len(resume_mcp) > 800 else ""),
            }
        ]

        try:
            res = pipeline_detaille(
                df=df_cache,
                demande=demande_enrichie,
                llm=llm_viz,
                max_essais=3,
                remarque=remarque,
                code_precedent=code_prec,
                resume_externe=resume_mcp,
            )
        except Exception as exc:  # noqa: BLE001
            err_msg = _assurer_relance_formatee(
                f"Erreur lors de l'exécution du pipeline de visualisation : {exc}",
                demande=demande,
                branche="visualisation",
                llm=None,
            )
            return {
                "figures": [],
                "recommandation": None,
                "code": code_prec or "",
                "journal": [f"[Erreur] {err_msg}"],
                "trace_outils": traces,
                "messages": [AIMessage(content=err_msg)],
            }

        # Sérialisation 100 % JSON des figures Plotly pour compatibilité totale avec InMemorySaver
        figures_json = [json.loads(fig.to_json()) for fig in res["figures"]]
        reco_dict = res["recommandation"].model_dump() if res.get("recommandation") else None

        mise_a_jour: dict[str, Any] = {
            "figures": figures_json,
            "recommandation": reco_dict,
            "code": res["code"],
            "journal": res["journal"],
            "trace_outils": traces,
        }

        if not figures_json:
            msg_echec = _assurer_relance_formatee(
                "Le pipeline de visualisation n'a pas pu produire de graphique valide après 3 essais bornés.\n\n"
                "**Journal des essais :**\n"
                + "\n".join(f"- {ligne}" for ligne in res["journal"]),
                demande=demande,
                branche="visualisation",
                llm=None,
            )
            mise_a_jour["messages"] = [AIMessage(content=msg_echec)]

        return mise_a_jour

    def apres_visualisation(etat: EtatAssistant) -> Literal["valider", "__end__"]:
        return "valider" if etat.get("figures") else "__end__"

    # 6. Nœud validation humaine : interrupt avant export du dashboard
    def noeud_valider(etat: EtatAssistant) -> Command[Literal["export", "visualisation"]]:
        decision = interrupt(
            {
                "message": "Aperçu prêt : validez pour exporter le dashboard HTML ou saisissez une remarque.",
                "nb_figures": len(etat.get("figures", [])),
                "recommandation": etat.get("recommandation"),
                "code": etat.get("code", ""),
                "journal": etat.get("journal", []),
            }
        )

        if isinstance(decision, dict):
            action = str(decision.get("action", "")).strip().lower()
            remarque = str(decision.get("remarque", "")).strip()
            if action in {"ok", "valider", "approve", "oui"} and not remarque:
                return Command(goto="export", update={"remarque_humaine": None})
            return Command(goto="visualisation", update={"remarque_humaine": remarque or str(decision)})

        texte_decision = str(decision or "").strip()
        if texte_decision.lower() in {"ok", "oui", "valider", "valide", "yes", "approve", ""}:
            return Command(goto="export", update={"remarque_humaine": None})

        return Command(goto="visualisation", update={"remarque_humaine": texte_decision})

    # 7. Nœud export du dashboard HTML multi-figures
    def noeud_export(etat: EtatAssistant) -> dict:
        figs = [go.Figure(f) for f in etat.get("figures", [])]
        demande = _derniere_demande_utilisateur(etat.get("messages", []))
        nom_fichier = f"dashboard_{uuid.uuid4().hex[:8]}.html"
        try:
            DOSSIER_EXPORTS.mkdir(parents=True, exist_ok=True)
            chemin = exporter_dashboard(
                figs,
                chemin=str(DOSSIER_EXPORTS / nom_fichier),
                titre="Dashboard Astronomie — Exoplanètes NASA",
                sous_titre=f"Demande : {demande}",
            )
        except OSError:
            chemin = exporter_dashboard(
                figs,
                chemin=str(Path(tempfile.gettempdir()) / nom_fichier),
                titre="Dashboard Astronomie — Exoplanètes NASA",
                sous_titre=f"Demande : {demande}",
            )
        reco = etat.get("recommandation") or {}
        titres = [g.get("titre", "Graphique") for g in reco.get("graphiques", [])]
        liste_titres = "\n".join(f"- {t}" for t in titres) if titres else f"- {len(figs)} figure(s)"
        message_final = _assurer_relance_formatee(
            f"Dashboard validé et exporté avec succès ({len(figs)} figure(s) interactive(s)) !\n\n"
            f"**Graphiques inclus :**\n{liste_titres}\n\n"
            f"**Fichier HTML :** `{chemin}`",
            demande=demande,
            branche="visualisation",
            llm=llm,
        )
        return {
            "dashboard": chemin,
            "messages": [AIMessage(content=message_final)],
        }

    g = StateGraph(EtatAssistant)
    g.add_node("resumer_historique", resumer_historique)
    g.add_node("routeur", routeur)
    g.add_node("documentation", noeud_documentation)
    g.add_node("analyse", noeud_analyse)
    g.add_node("visualisation", noeud_visualisation)
    g.add_node("valider", noeud_valider)
    g.add_node("export", noeud_export)

    g.add_edge(START, "resumer_historique")
    g.add_edge("resumer_historique", "routeur")
    g.add_conditional_edges(
        "routeur",
        choisir_branche,
        {
            "documentation": "documentation",
            "analyse": "analyse",
            "visualisation": "visualisation",
        },
    )
    g.add_edge("documentation", END)
    g.add_edge("analyse", END)
    g.add_conditional_edges(
        "visualisation",
        apres_visualisation,
        {"valider": "valider", "__end__": END},
    )
    g.add_edge("export", END)

    return g.compile(checkpointer=InMemorySaver())
