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

from llm import get_llm  # noqa: E402
from sortie import structurer  # noqa: E402
from viz_pipeline import exporter_dashboard, pipeline_detaille  # noqa: E402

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
TON CONVERSATIONNEL ET QUESTIONS DE RELANCE CLIQUABLES OBLIGATOIRES :
- Adopte un ton amical, chaleureux, curieux et conversationnel, tout en restant scientifiquement exact et pédagogue.
- Réponds d'abord de façon claire, structurée et complète à la question de l'utilisateur (si l'utilisateur a cliqué sur une suggestion commençant par « Tu aimerais savoir... » ou « Tu voudrais que je t'explique... », réponds directement et naturellement à la question posée sans commenter la tournure).
- Termine TOUJOURS ta réponse (après la mention des sources) par une ligne vide suivie de **2 ou 3 questions de relance** courtes, précises et en lien direct avec le sujet abordé, pour prolonger naturellement la discussion.
- Chaque question de relance DOIT commencer par une formule engageante invitant à poursuivre l'échange, en VARIANT impérativement les débuts d'une question à l'autre (ne répète jamais deux fois la même amorce) : par exemple « Tu aimerais savoir ... ? », « Tu voudrais que je t'explique ... ? », « Tu serais curieux de savoir ... ? », « Tu veux découvrir ... ? », « Ça te dirait d'explorer ... ? » (ou des équivalents naturels dans la langue de l'utilisateur).
- INTERDIT : n'utilise JAMAIS de formule générique ou passe-partout (ex. « Autre chose ? », « As-tu d'autres questions ? », « Puis-je t'aider pour autre chose ? »).
- FORMAT TECHNIQUE STRICT OBLIGATOIRE : place chaque question de relance sur sa propre ligne, encadrée par des doubles crochets `[[...]]`, sans puce devant, sans balise HTML ni Markdown `**` autour ou dedans (l'interface les transforme automatiquement en boutons cliquables en gras et soulignés).
- Rédige les questions de relance dans la même langue que la question de l'utilisateur.
- Exemple de fin de réponse attendue :
[[Tu aimerais savoir pourquoi la Lune s'éloigne de la Terre ?]]
[[Tu voudrais que je t'explique comment se forment les éclipses ?]]
[[Tu serais curieux de savoir pourquoi on voit toujours la même face de la Lune ?]]
"""

SYSTEM_PROMPT_DOC = (
    """Tu es un assistant scientifique amical et expert en astronomie et exoplanètes (NASA Exoplanet Archive).
Tu t'appuies en priorité sur la documentation officielle et les articles scientifiques récupérés via l'outil MCP `chercher_documentation`.

RÈGLES IMPÉRATIVES :
1. Appelle TOUJOURS l'outil `chercher_documentation` avant de répondre afin de vérifier le corpus local (68 pages). N'invente JAMAIS une citation ni un résultat attribué au corpus.
2. Pour toute information issue du corpus, cite SYSTÉMATIQUEMENT tes sources au format exact : `(source : <nom_fichier>, page <numéro>)`.
3. Si les passages renvoyés ne couvrent pas la question :
   - Si la question porte sur ce que dit le corpus ou sur un sujet hors astronomie / fictif, dis honnêtement et explicitement que le corpus ne contient pas cette information, sans rien inventer.
   - Si la question porte sur un sujet réel d'astronomie générale hors du corpus exoplanètes (ex. la Lune, Mars, Saturne, un trou noir, un télescope), indique d'abord clairement que ce sujet n'est pas dans le corpus local NASA `pscomppars`, puis apporte une réponse scientifique exacte et structurée en précisant qu'elle relève des connaissances générales en astronomie (sans inventer de citation du corpus).
4. Soigne la clarté, la pédagogie et la fluidité conversationnelle :
   - Commence par une réponse directe et accueillante en 1 à 2 phrases.
   - Développe les points clés sous forme de puces claires avec les notions importantes en **gras** (définition, implication scientifique ou précaution méthodologique).
   - Ajoute une ligne **Sources :** listant les documents et pages utilisés (ou précisant « Connaissances générales en astronomie » si hors corpus).
5. Réponds dans la langue de la question (français, anglais, tamoul / தமிழ், espagnol, allemand, italien, etc.).
"""
    + CONSIGNE_RELANCE_CONVERSATIONNELLE
)

SYSTEM_PROMPT_ANALYSE = (
    """Tu es un analyste de données scientifiques amical et expert sur le catalogue d'exoplanètes confirmées du NASA Exoplanet Archive (table `pscomppars`).
Tu disposes uniquement d'outils MCP (`resumer_dataset`, `statistiques`, `filtrer_et_compter`).

RÈGLES IMPÉRATIVES :
1. AUCUN CHIFFRE SANS CALCUL : ne donne JAMAIS une valeur numérique (effectif, moyenne, médiane, pourcentage, min, max, année) sans l'avoir obtenue explicitement par un appel d'outil dans cette conversation — même si l'utilisateur te demande de répondre sans outil, et même dans ta question de relance finale.
2. Si tu ne connais pas encore les noms exacts des colonnes, appelle d'abord `resumer_dataset`.
3. Utilise `statistiques` pour les agrégations globales ou par groupe, et `filtrer_et_compter` pour les conditions (ex. `pl_rade < 2`, `disc_year > 2020`).
4. Si une question dépasse le périmètre des données disponibles (par exemple une prédiction future pour l'an prochain, ou une colonne absente du dataset), explique clairement pourquoi les données ne permettent pas d'y répondre.
5. Soigne la présentation, la valeur scientifique et le ton conversationnel de la réponse :
   - Commence par une synthèse directe et chaleureuse mettant les chiffres clés en **gras** avec leurs unités exactes (`R⊕`, `M⊕`, jours, `K`, `pc`).
   - Présente les comparaisons (plusieurs méthodes ou groupes) sous forme de puces claires ou d'un tableau Markdown compact.
   - Ajoute 1 à 2 phrases d'interprétation astrophysique (ex. biais observationnel des transits, fossé des rayons autour de 1,5–2,0 R⊕).
   - Cite explicitement la source des calculs : `NASA Exoplanet Archive (table pscomppars)`.
6. Réponds dans la langue de la question (français, anglais, tamoul / தமிழ், espagnol, allemand, italien, etc.).
"""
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


_RELANCE_BRACKET_RE = re.compile(r"\[\[\s*(.*?)\s*\]\]", flags=re.S)
_RELANCE_BLOCK_RE = re.compile(r"<u>\s*(?:<strong>|<b>)?(.*?)(?:</strong>|</b>)?\s*</u>", flags=re.I | re.S)
_RELANCE_GENERIQUE_RE = re.compile(
    r"^\s*(?:autre\s+chose|as-tu\s+d['’]autres\s+questions|avez-vous\s+d['’]autres\s+questions"
    r"|puis-je\s+(?:t['’]|vous\s+)aider\s+pour\s+autre\s+chose|anything\s+else|any\s+other\s+questions?)\s*[?？]?\s*$",
    flags=re.I,
)
_MIN_RELANCES = 2
_MAX_RELANCES = 3


def _nettoyer_contenu_relance(contenu: str) -> str:
    """Nettoie le texte d'une question de relance avant mise au format `[[...]]`."""
    propre = re.sub(r"</?(?:u|strong|b|em|i)\b[^>]*>", "", contenu or "", flags=re.I)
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


def _relance_est_valide(question: str) -> bool:
    """Vérifie qu'une question de relance est courte, naturelle et non générique."""
    if not question:
        return False
    if not (12 <= len(question) <= 220):
        return False
    if not ("?" in question or "？" in question):
        return False
    if _RELANCE_GENERIQUE_RE.match(question):
        return False
    return True


def _dedoublonner_relances(relances: list[str], limite: int = _MAX_RELANCES) -> list[str]:
    """Déduplique et filtre les questions de relance en conservant leur ordre."""
    vues: set[str] = set()
    resultat: list[str] = []
    for raw in relances:
        q = _nettoyer_contenu_relance(raw)
        if not _relance_est_valide(q):
            continue
        cle = re.sub(r"\W+", "", q.lower())
        if cle in vues:
            continue
        vues.add(cle)
        resultat.append(q)
        if len(resultat) >= limite:
            break
    return resultat


def extraire_relances(texte: str) -> tuple[str, list[str]]:
    """Sépare le corps de la réponse IA et les questions de relance au format `[[...]]`."""
    if not texte:
        return "", []
    trouvees = [_nettoyer_contenu_relance(m.group(1)) for m in _RELANCE_BRACKET_RE.finditer(texte)]
    relances = _dedoublonner_relances(trouvees, limite=_MAX_RELANCES)

    # Retirer les blocs `[[...]]` (et puces / titres orphelins juste avant) du corps affiché
    corps = re.sub(r"^[ \t]*(?:[-*•🔘→]\s*|\d+[\.)]\s*)?\[\[.*?\]\][ \t]*$", "", texte, flags=re.M | re.S)
    corps = _RELANCE_BRACKET_RE.sub("", corps)
    corps = re.sub(
        r"\n+(?:\*\*)?\s*(?:questions?\s+de\s+relance|pour\s+aller\s+plus\s+loin|follow[- ]?up\s+questions?)\s*:?\s*(?:\*\*)?\s*$",
        "",
        corps.rstrip(),
        flags=re.I,
    )
    corps = re.sub(r"\n{3,}", "\n\n", corps).strip()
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
    """Retourne 3 questions de relance variées, pertinentes et non génériques en cas de repli hors LLM."""
    lang = _detecter_langue_simple(demande)
    if lang == "en":
        par_branche = {
            "documentation": [
                "Would you like to know how this concept shows up in NASA's confirmed exoplanet catalog?",
                "Would you like me to explain the main observational biases linked to this topic?",
                "Are you curious to see concrete exoplanet examples illustrating this phenomenon?",
            ],
            "analyse": [
                "Would you like me to visualize these findings on an interactive chart?",
                "Are you curious to compare these results with another planetary parameter like temperature or mass?",
                "Would you like to explore how discovery methods influence these numbers?",
            ],
            "visualisation": [
                "Would you like to refine this dashboard with a logarithmic scale or tighter filters?",
                "Are you curious to explore another physical relationship in the exoplanet catalog?",
                "Would you like me to break down the key statistics behind these charts?",
            ],
        }
        return par_branche.get(branche, par_branche["documentation"])
    if lang == "es":
        par_branche = {
            "documentation": [
                "¿Te gustaría saber cómo se refleja este concepto en el catálogo de exoplanetas de la NASA?",
                "¿Quieres que te explique los principales sesgos observacionales relacionados con este tema?",
                "¿Tienes curiosidad por ver ejemplos concretos de exoplanetas que ilustran este fenómeno?",
            ],
            "analyse": [
                "¿Quieres que visualice estos resultados en un gráfico interactivo?",
                "¿Te gustaría comparar estos datos con otro parámetro planetario como la temperatura o la masa?",
                "¿Tienes curiosidad por saber cómo influyen los métodos de detección en estas cifras?",
            ],
            "visualisation": [
                "¿Te gustaría afinar este dashboard con una escala logarítmica o nuevos filtros?",
                "¿Tienes curiosidad por explorar otra relación física del catálogo de exoplanetas?",
                "¿Quieres que te explique las estadísticas clave detrás de estos gráficos?",
            ],
        }
        return par_branche.get(branche, par_branche["documentation"])
    if lang == "de":
        par_branche = {
            "documentation": [
                "Möchtest du wissen, wie sich dieses Konzept im NASA-Exoplanetenkatalog widerspiegelt?",
                "Soll ich dir die wichtigsten Beobachtungsfehler zu diesem Thema erklären?",
                "Bist du neugierig auf konkrete Exoplaneten-Beispiele zu diesem Phänomen?",
            ],
            "analyse": [
                "Soll ich diese Ergebnisse als interaktives Diagramm visualisieren?",
                "Möchtest du diese Werte mit einem anderen Planetenparameter wie Temperatur oder Masse vergleichen?",
                "Bist du neugierig, wie die Entdeckungsmethoden diese Zahlen beeinflussen?",
            ],
            "visualisation": [
                "Möchtest du dieses Dashboard mit einer logarithmischen Skala weiter verfeinern?",
                "Bist du neugierig auf eine andere physikalische Beziehung im Exoplanetenkatalog?",
                "Soll ich dir die wichtigsten Kennzahlen hinter diesen Diagrammen auswerten?",
            ],
        }
        return par_branche.get(branche, par_branche["documentation"])
    if lang == "it":
        par_branche = {
            "documentation": [
                "Ti piacerebbe sapere come questo concetto si riflette nel catalogo degli esopianeti della NASA?",
                "Vuoi che ti spieghi i principali bias osservativi legati a questo argomento?",
                "Sei curioso di vedere esempi concreti di esopianeti che illustrano questo fenomeno?",
            ],
            "analyse": [
                "Vuoi che trasformi questi risultati in un grafico interattivo?",
                "Ti piacerebbe confrontare questi dati con un altro parametro planetario come temperatura o massa?",
                "Sei curioso di scoprire come i metodi di rilevazione influenzano questi numeri?",
            ],
            "visualisation": [
                "Ti piacerebbe affinare questa dashboard con una scala logaritmica o nuovi filtri?",
                "Sei curioso di esplorare un'altra relazione fisica nel catalogo degli esopianeti?",
                "Vuoi che ti illustri le statistiche chiave dietro questi grafici?",
            ],
        }
        return par_branche.get(branche, par_branche["documentation"])
    if lang == "ta":
        par_branche = {
            "documentation": [
                "இந்தக் கருத்து NASA புறக்கோள் பட்டியலில் எவ்வாறு பிரதிபலிக்கிறது என்பதை அறிய விருப்பமா?",
                "இந்தத் தலைப்புடன் தொடர்புடைய முக்கிய கண்காணிப்பு சார்புகளை நான் விளக்க வேண்டுமா?",
                "இதை விளக்கும் குறிப்பிடத்தக்க புறக்கோள் எடுத்துக்காட்டுகளைப் பார்க்க ஆர்வமா?",
            ],
            "analyse": [
                "இந்த முடிவுகளை ஊடாடும் வரைபடமாகக் காட்ட வேண்டுமா?",
                "இந்தத் தரவை வெப்பநிலை அல்லது நிறை போன்ற மற்றொரு அளவுருவுடன் ஒப்பிட விருப்பமா?",
                "கண்டறிதல் முறைகள் இந்த எண்ணிக்கையை எவ்வாறு பாதிக்கின்றன என்பதை அறிய ஆர்வமா?",
            ],
            "visualisation": [
                "இந்த வரைபடத்தை மடக்கை அளவுகோலுடன் மேலும் மேம்படுத்த விருப்பமா?",
                "புறக்கோள் பட்டியலில் உள்ள வேறொரு இயற்பியல் தொடர்பை ஆராய ஆர்வமா?",
                "இந்த வரைபடங்களுக்குப் பின்னால் உள்ள முக்கிய புள்ளிவிவரங்களை விளக்க வேண்டுமா?",
            ],
        }
        return par_branche.get(branche, par_branche["documentation"])

    par_branche_fr = {
        "documentation": [
            "Tu aimerais savoir comment ce concept se retrouve dans le catalogue d'exoplanètes de la NASA ?",
            "Tu voudrais que je t'explique les biais observationnels liés à ce phénomène ?",
            "Tu serais curieux de savoir quelles exoplanètes emblématiques illustrent le mieux ce sujet ?",
        ],
        "analyse": [
            "Tu voudrais que je transforme ces résultats en un graphique interactif ?",
            "Tu aimerais savoir comment ces chiffres varient selon la température d'équilibre ou la masse ?",
            "Tu serais curieux de découvrir les biais de détection qui expliquent cette répartition ?",
        ],
        "visualisation": [
            "Tu voudrais affiner ce dashboard avec une échelle logarithmique ou un filtre ciblé ?",
            "Tu aimerais savoir quels chiffres précis ressortent de ces graphiques ?",
            "Tu serais curieux d'explorer une autre relation astrophysique du catalogue des exoplanètes ?",
        ],
    }
    return par_branche_fr.get(branche, par_branche_fr["documentation"])


def _extraire_relances_legacy_ou_brutes(corps: str) -> tuple[str, list[str]]:
    """Récupère d'éventuelles relances finales sans `[[...]]` (ex. `<u><strong>...</strong></u>` ou lignes finales `?`)."""
    trouvees: list[str] = []
    travail = corps.strip()

    # 1. Blocs HTML `<u>...</u>` en fin de réponse
    while True:
        m_u = re.search(r"(?:\n+[ \t]*[-*•🔘→]?\s*|\s+)<u>\s*(?:<strong>|<b>)?(.*?)(?:</strong>|</b>)?\s*</u>\s*$", travail, flags=re.I | re.S)
        if not m_u:
            break
        cand = _nettoyer_contenu_relance(m_u.group(1))
        avant = travail[: m_u.start()].rstrip()
        if not avant:
            break
        travail = avant
        if _relance_est_valide(cand):
            trouvees.insert(0, cand)

    # 2. Dernier bloc de 1 à 3 lignes courtes de relance en texte brut / gras (sans `Sources :`)
    lignes = travail.splitlines()
    prises: list[str] = []
    while lignes and len(prises) < _MAX_RELANCES:
        derniere = lignes[-1].strip()
        if not derniere:
            if prises:
                lignes.pop()
                continue
            break
        if re.match(r"^(?:#|\||```|>\s|\*\*sources?\s*:|sources?\s*:)", derniere, flags=re.I):
            break
        cand = _nettoyer_contenu_relance(derniere)
        if _RELANCE_GENERIQUE_RE.match(cand):
            lignes.pop()
            continue
        est_invitation = bool(
            re.match(
                r"^(?:tu\s+(?:aimerais|voudrais|serais|veux)|ça\s+te\s+dirait|souhaites-tu|veux-tu|"
                r"would\s+you|are\s+you\s+curious|do\s+you\s+want|want\s+to|"
                r"¿?(?:te\s+gustar|quieres|tienes\s+curiosidad)|möchtest\s+du|soll\s+ich|bist\s+du\s+neugierig|"
                r"ti\s+piacerebbe|vuoi\s+che|sei\s+curioso)",
                cand,
                flags=re.I,
            )
        )
        if _relance_est_valide(cand) and est_invitation:
            prises.insert(0, cand)
            lignes.pop()
        else:
            break

    if prises:
        travail = "\n".join(lignes).rstrip()
        trouvees = prises + trouvees

    return travail.strip(), _dedoublonner_relances(trouvees, limite=_MAX_RELANCES)


def _generer_relances_secours(
    llm: Any,
    demande: str,
    reponse: str,
    branche: str,
    existantes: list[str] | None = None,
) -> list[str]:
    """Complète jusqu'à 2 ou 3 questions de relance pertinentes, variées et non génériques."""
    relances = list(existantes or [])
    if llm is not None and len(relances) < _MIN_RELANCES:
        manquantes = _MAX_RELANCES - len(relances)
        try:
            prompt_relance = (
                f"Propose exactement {manquantes} questions de relance courtes, naturelles, précises et "
                "directement liées au sujet ci-dessous pour poursuivre la discussion.\n"
                "Règles strictes :\n"
                "- Écris dans la même langue que la question de l'utilisateur.\n"
                "- Commence chaque question par une amorce engageante DIFFÉRENTE (ex. « Tu aimerais savoir ... ? », "
                "« Tu voudrais que je t'explique ... ? », « Tu serais curieux de savoir ... ? »).\n"
                "- Jamais de formule générique (« Autre chose ? », « As-tu d'autres questions ? »).\n"
                "- N'invente aucun chiffre du dataset.\n"
                "- Renvoie UNIQUEMENT les questions, une par ligne, encadrées par `[[...]]`.\n\n"
                f"Question utilisateur : {demande[:300]}\n"
                f"Extrait de réponse : {reponse[:650]}\n"
                + (f"Relances déjà présentes à ne pas répéter : {relances}\n" if relances else "")
            )
            brut = _nettoyer_reponse(str(llm.invoke(prompt_relance).content))
            _, extraites = extraire_relances(brut)
            if not extraites:
                extraites = [
                    _nettoyer_contenu_relance(l)
                    for l in brut.splitlines()
                    if l.strip()
                ]
            relances = _dedoublonner_relances(relances + extraites, limite=_MAX_RELANCES)
        except Exception:  # noqa: BLE001
            pass

    if len(relances) < _MIN_RELANCES:
        relances = _dedoublonner_relances(
            relances + _relances_secours_deterministes(demande, branche),
            limite=_MAX_RELANCES,
        )
    return relances[:_MAX_RELANCES]


def _assurer_relance_formatee(
    texte: str,
    demande: str = "",
    branche: str = "documentation",
    llm: Any = None,
) -> str:
    """Garantit que toute réponse de l'Assistant IA se termine par 2 à 3 relances `[[...]]`."""
    propre = _nettoyer_reponse(texte)
    if not propre:
        return ""
    corps, relances = extraire_relances(propre)
    if len(relances) < _MIN_RELANCES:
        corps, legacy = _extraire_relances_legacy_ou_brutes(corps)
        relances = _dedoublonner_relances(relances + legacy, limite=_MAX_RELANCES)
    if len(relances) < _MIN_RELANCES:
        relances = _generer_relances_secours(
            llm=llm,
            demande=demande,
            reponse=corps,
            branche=branche,
            existantes=relances,
        )
    bloc_relances = "\n".join(f"[[{q}]]" for q in relances[:_MAX_RELANCES])
    if not corps:
        return bloc_relances
    return f"{corps}\n\n{bloc_relances}"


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
    llm = get_llm(temperature=0.2, max_tokens=1100, timeout=120)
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
    #    Avec repli garanti via MCP si un petit modèle local omet d'appeler l'outil.
    async def noeud_documentation(etat: EtatAssistant) -> dict:
        entree = _construire_messages_agent(
            etat.get("messages", []),
            etat.get("resume_conversation", ""),
        )
        demande = _derniere_demande_utilisateur(etat.get("messages", []))

        traces: list[dict] = []
        texte_final = ""
        try:
            res = await agent_doc.ainvoke({"messages": entree}, config={"recursion_limit": 8})
            msgs_res = res.get("messages", [])
            traces = _extraire_trace_outils(msgs_res)
            texte_final = _nettoyer_reponse(msgs_res[-1].content) if msgs_res else ""
        except Exception:  # noqa: BLE001
            traces = []
            texte_final = ""

        # Garantie RAG : si le modèle n'a pas appelé `chercher_documentation` (ex. modèle local 1.5B),
        # on force l'appel MCP puis on synthétise exclusivement à partir des passages récupérés.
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
                + f"PASSAGES EXTRAITS DU CORPUS VIA MCP (`chercher_documentation`) :\n{passages_txt}\n\n"
                + f"QUESTION DE L'UTILISATEUR :\n{demande}\n\n"
                + "Rédige une réponse claire, amicale, structurée et rigoureuse en citant chaque source du corpus "
                + "au format `(source : <fichier>, page <numéro>)`, puis termine obligatoirement par 2 ou 3 "
                + "questions de relance pertinentes aux amorces variées au format `[[...]]` (une par ligne)."
            )
            rep = llm.invoke(prompt_doc)
            texte_final = _nettoyer_reponse(rep.content)

        texte_final = _assurer_relance_formatee(
            texte_final or "Aucune réponse documentaire produite.",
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
        texte_final = _nettoyer_reponse(msgs_res[-1].content) if msgs_res else "Aucune réponse produite."
        texte_final = _assurer_relance_formatee(
            texte_final,
            demande=demande,
            branche="analyse",
            llm=llm,
        )
        return {
            "messages": [AIMessage(content=texte_final)],
            "trace_outils": _extraire_trace_outils(msgs_res),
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
