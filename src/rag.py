"""Indexation et recherche documentaire (RAG) pour le corpus d'astronomie.

Usage en ligne de commande :
    python src/rag.py      # indexe data/corpus/ dans chroma_db/

Choix technique : embeddings locaux via `ONNXMiniLM_L6_V2` (all-MiniLM-L6-v2 exécuté par
ONNX Runtime, intégré à ChromaDB) combinés à un rappel hybride lexical pour les noms de
colonnes techniques (`pl_bmassprov`, `pl_eqt`, `pscomppars`, etc.).
Ce choix évite d'importer PyTorch dans le sous-processus MCP `stdio` (démarrage < 1s et
aucun blocage sous Windows).

Voir docs/03_architecture.md, section 5.
"""
from __future__ import annotations

import contextlib
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

RACINE = Path(__file__).resolve().parent.parent
load_dotenv(RACINE / ".env")

# Découpage justifié : 900 caractères (~140 mots) capturent un paragraphe scientifique complet
# ou une définition de colonne avec ses unités ; 180 caractères (20 %) de recouvrement évitent
# de couper une relation ou une formule entre deux morceaux consécutifs.
TAILLE, RECOUVREMENT = 900, 180
COLLECTION_NOM = "corpus_astronomie"
MODELE_EMBEDDING = "ONNXMiniLM_L6_V2 (all-MiniLM-L6-v2 via ONNX Runtime)"
CHROMA_DIR = RACINE / "chroma_db"
SEUIL_SIMILARITE_MIN = 0.28

_BRUIT_EXOPLANETES_RE = re.compile(
    r"\b(exoplan[eè]t\w*|pscomppars|pulsar\w*|transit\w*|kepler|tess|radial\s+velocit\w*|vitesses?\s+radiales?|exofop)\b",
    re.IGNORECASE,
)
_SUJETS_HORS_CORPUS_GENERAUX_RE = re.compile(
    r"\b(trou\s+noir|black\s+hole|galaxie\w*|androm[eè]de|pluton|pluto|com[eè]te\w*|ast[eé]ro[iï]de\w*|voie\s+lact[eé]e|big\s+bang)\b",
    re.IGNORECASE,
)

_EF_CACHE = None

# Glossaire léger FR -> EN pour enrichir la recherche sur les PDF astrophysiques anglophones
_EQUIVALENTS_ASTRO = {
    "rayon": "radius",
    "rayons": "radius radii",
    "fossé": "gap valley",
    "vallée": "valley gap",
    "masse": "mass",
    "période": "period orbital",
    "orbitale": "orbital period",
    "température": "temperature equilibrium",
    "équilibre": "equilibrium temperature",
    "découverte": "discovery method",
    "méthode": "method detection",
    "vitesses": "radial velocity",
    "radiales": "radial velocity",
    "microlentille": "microlensing",
    "imagerie": "imaging direct",
    "étoile": "star stellar host",
    "métallicité": "metallicity",
    "excentricité": "eccentricity",
    "biais": "bias selection",
    "archive": "exoplanet archive",
}


def _get_embedding_function():
    """Charge la fonction d'embeddings ONNX locale une seule fois sans polluer stdout."""
    global _EF_CACHE
    if _EF_CACHE is None:
        with contextlib.redirect_stdout(sys.stderr):
            from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

            _EF_CACHE = ONNXMiniLM_L6_V2()
    return _EF_CACHE


def _get_chroma_client():
    import chromadb
    from chromadb.config import Settings

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(CHROMA_DIR),
        settings=Settings(anonymized_telemetry=False),
    )


def _nettoyer_texte(texte: str) -> str:
    texte = texte.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    texte = re.sub(r"[ \t]+", " ", texte)
    texte = re.sub(r"\n{3,}", "\n\n", texte)
    return texte.strip()


def extraire_textes(dossier: Path | None = None) -> list[dict]:
    """Renvoie [{"texte", "source", "page"}] pour chaque page des PDF et fichiers .txt/.md du dossier."""
    from pypdf import PdfReader

    if dossier is None:
        corpus_env = os.getenv("CORPUS_DIR", "data/corpus")
        dossier = (RACINE / corpus_env) if not Path(corpus_env).is_absolute() else Path(corpus_env)

    dossier = Path(dossier)
    if not dossier.exists():
        raise FileNotFoundError(f"Dossier corpus introuvable : {dossier}")

    documents: list[dict] = []
    for fichier in sorted(dossier.iterdir()):
        if not fichier.is_file() or fichier.name.startswith("."):
            continue
        suffix = fichier.suffix.lower()
        if suffix == ".pdf":
            reader = PdfReader(str(fichier))
            for idx, page in enumerate(reader.pages, start=1):
                texte = _nettoyer_texte(page.extract_text() or "")
                if len(texte) >= 30:
                    documents.append({"texte": texte, "source": fichier.name, "page": idx})
        elif suffix in {".txt", ".md"}:
            brut = fichier.read_text(encoding="utf-8", errors="ignore")
            if "=== PAGE " in brut:
                sections = re.split(r"=== PAGE (\d+) ===", brut)
                for i in range(1, len(sections), 2):
                    num_page = int(sections[i])
                    texte = _nettoyer_texte(sections[i + 1])
                    if texte:
                        documents.append({"texte": texte, "source": fichier.name, "page": num_page})
            else:
                texte_complet = _nettoyer_texte(brut)
                taille_page = 2500
                for idx, start in enumerate(range(0, len(texte_complet), taille_page), start=1):
                    extrait = texte_complet[start : start + taille_page].strip()
                    if extrait:
                        documents.append({"texte": extrait, "source": fichier.name, "page": idx})
    return documents


def decouper(texte: str, taille: int = TAILLE, recouvrement: int = RECOUVREMENT) -> list[str]:
    """Découpe un texte en morceaux qui se recouvrent en respectant les frontières naturelles
    (paragraphes, phrases, mots)."""
    texte = _nettoyer_texte(texte)
    if not texte:
        return []
    if taille <= 0:
        raise ValueError("taille doit être strictement positive")
    recouvrement = max(0, min(recouvrement, taille // 2))

    if len(texte) <= taille:
        return [texte]

    morceaux: list[str] = []
    debut = 0
    longueur = len(texte)
    separateurs = ["\n\n", "\n", ". ", "? ", "! ", "; ", " "]

    while debut < longueur:
        fin = min(debut + taille, longueur)
        if fin < longueur:
            seuil = debut + int(taille * 0.5)
            coupe = -1
            for sep in separateurs:
                pos = texte.rfind(sep, seuil, fin)
                if pos != -1:
                    coupe = pos + len(sep)
                    break
            if coupe != -1:
                fin = coupe

        morceau = texte[debut:fin].strip()
        if morceau:
            morceaux.append(morceau)

        if fin >= longueur:
            break
        nouveau_debut = max(debut + 1, fin - recouvrement)
        if nouveau_debut > 0 and nouveau_debut < longueur and texte[nouveau_debut - 1] not in " \n":
            espace = texte.find(" ", nouveau_debut, min(nouveau_debut + 40, longueur))
            if espace != -1:
                nouveau_debut = espace + 1
        debut = nouveau_debut

    return morceaux


def indexer(dossier: Path | None = None) -> int:
    """Découpe, calcule les embeddings ONNX et stocke les morceaux dans ChromaDB ; renvoie le nombre de morceaux."""
    pages = extraire_textes(dossier)
    if not pages:
        return 0

    ids: list[str] = []
    textes: list[str] = []
    metadonnees: list[dict] = []

    compteur = 0
    for doc in pages:
        chunks = decouper(doc["texte"], taille=TAILLE, recouvrement=RECOUVREMENT)
        for idx_chunk, chunk in enumerate(chunks):
            compteur += 1
            ids.append(f"{doc['source']}_p{doc['page']}_c{idx_chunk}_{compteur}")
            textes.append(chunk)
            metadonnees.append(
                {
                    "source": doc["source"],
                    "page": int(doc["page"]),
                    "chunk_index": idx_chunk,
                }
            )

    ef = _get_embedding_function()
    client = _get_chroma_client()
    try:
        client.delete_collection(COLLECTION_NOM)
    except Exception:  # noqa: BLE001
        pass

    collection = client.create_collection(
        name=COLLECTION_NOM,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )

    taille_lot = 128
    for i in range(0, len(ids), taille_lot):
        collection.add(
            ids=ids[i : i + taille_lot],
            documents=textes[i : i + taille_lot],
            metadatas=metadonnees[i : i + taille_lot],
        )

    return len(ids)


def _enrichir_requete_bilingue(requete: str) -> str:
    mots = re.findall(r"[a-zA-ZÀ-ÿ0-9_]+", requete.lower())
    ajouts = [_EQUIVALENTS_ASTRO[m] for m in mots if m in _EQUIVALENTS_ASTRO]
    if ajouts:
        return f"{requete.strip()} ({' '.join(dict.fromkeys(ajouts))})"
    return requete.strip()


def _score_lexical(requete: str, texte: str) -> float:
    """Bonus lexical léger pour les identifiants techniques (ex. pl_bmassprov, pscomppars)
    et mots-clés exacts du domaine."""
    stopwords = {
        "que", "qui", "quoi", "est", "sont", "les", "des", "une", "dans", "pour",
        "avec", "sur", "par", "colonne", "signifie", "dataset", "cite", "sources",
        "source", "comment", "pourquoi", "quel", "quelle", "quels", "quelles",
    }
    tokens_req = [
        t for t in re.findall(r"[a-zA-Z0-9_]{3,}", requete.lower()) if t not in stopwords
    ]
    if not tokens_req:
        return 0.0
    texte_low = texte.lower()
    hits = 0.0
    poids_total = 0.0
    for tok in set(tokens_req):
        poids = 3.0 if "_" in tok else 1.0
        poids_total += poids
        if tok in texte_low:
            hits += poids
    return (hits / poids_total) if poids_total > 0 else 0.0


def _filtrer_passages_hors_sujet(
    requete: str,
    passages: list[dict],
    seuil_min: float = SEUIL_SIMILARITE_MIN,
) -> list[dict]:
    """Filtre les passages RAG hors sujet via un seuil de similarité et une vérification du sujet.

    Empêche d'injecter des extraits sur les exoplanètes, les pulsars ou la méthode des transits
    lorsque la question porte sur une planète du Système solaire (ex. Mars, Lune, Saturne) ou
    un autre sujet absent du corpus local `pscomppars`.
    """
    from facts_store import is_off_topic_for_exoplanet_corpus, query_targets_exoplanet_corpus  # noqa: PLC0415

    if not passages:
        return []

    est_hors_corpus_solaire, fiche = is_off_topic_for_exoplanet_corpus(requete)
    cible_exo = query_targets_exoplanet_corpus(requete)
    m_general = _SUJETS_HORS_CORPUS_GENERAUX_RE.search(requete or "")

    filtres: list[dict] = []
    for passage in passages:
        score = float(passage.get("score", 0.0))
        if score < seuil_min:
            continue
        texte = str(passage.get("texte") or "")
        texte_low = texte.lower()

        if est_hors_corpus_solaire and fiche is not None:
            mots_sujet = fiche.get("chunk_keywords") or ()
            mentionne_sujet = any(
                re.search(rf"\b{re.escape(kw)}\b", texte_low)
                for kw in mots_sujet
            )
            # Rejeter tout extrait qui ne traite pas du sujet demandé ou qui est dominé par les exoplanètes/pulsars/transits
            if not mentionne_sujet or _BRUIT_EXOPLANETES_RE.search(texte):
                continue
            if score < max(seuil_min, 0.45):
                continue

        elif m_general and not cible_exo:
            terme = m_general.group(0).lower()
            if terme not in texte_low and score < 0.48:
                continue

        filtres.append(passage)

    return filtres


def chercher(requete: str, k: int = 4, seuil_min: float = SEUIL_SIMILARITE_MIN) -> list[dict]:
    """Recherche hybride (similarité cosinus ONNX + bonus lexical / rappel exact sur noms de colonnes)
    avec filtrage anti-hors-sujet (seuil de similarité + vérification du sujet).
    Renvoie les k passages pertinents : [{"texte", "source", "page", "score"}]."""
    k = max(1, min(int(k), 10))
    if not requete or not requete.strip():
        return []

    ef = _get_embedding_function()
    client = _get_chroma_client()
    try:
        collection = client.get_collection(COLLECTION_NOM, embedding_function=ef)
        if collection.count() == 0:
            indexer()
            collection = client.get_collection(COLLECTION_NOM, embedding_function=ef)
    except Exception:  # noqa: BLE001
        indexer()
        collection = client.get_collection(COLLECTION_NOM, embedding_function=ef)

    nb_dispo = collection.count()
    if nb_dispo == 0:
        return []

    requete_enrichie = _enrichir_requete_bilingue(requete)
    n_cand = min(max(k * 4, 16), nb_dispo)
    res = collection.query(
        query_texts=[requete_enrichie],
        n_results=n_cand,
        include=["documents", "metadatas", "distances"],
    )

    candidats: dict[tuple[str, int, str], dict] = {}
    docs = (res.get("documents") or [[]])[0]
    metas = (res.get("metadatas") or [[]])[0]
    dists = (res.get("distances") or [[]])[0]

    for texte, meta, dist in zip(docs, metas, dists):
        dense = max(0.0, 1.0 - float(dist))
        lex = _score_lexical(requete_enrichie, texte)
        cle = (meta.get("source", "inconnu"), int(meta.get("page", 0)), texte[:80])
        candidats[cle] = {
            "texte": texte,
            "source": meta.get("source", "inconnu"),
            "page": int(meta.get("page", 0)),
            "score": round(min(1.0, 0.72 * dense + 0.28 * lex), 4),
        }

    # Rappel exact pour les identifiants de colonnes techniques (ex. pl_bmassprov, sy_vmag)
    identifiants = re.findall(r"\b[a-z]+_[a-z0-9_]+\b", requete.lower())
    if identifiants:
        tous = collection.get(include=["documents", "metadatas"])
        for texte, meta in zip(tous.get("documents") or [], tous.get("metadatas") or []):
            t_low = texte.lower()
            if any(ident in t_low for ident in identifiants):
                cle = (meta.get("source", "inconnu"), int(meta.get("page", 0)), texte[:80])
                lex = _score_lexical(requete_enrichie, texte)
                if cle in candidats:
                    candidats[cle]["score"] = round(min(1.0, max(candidats[cle]["score"], 0.65 + 0.35 * lex)), 4)
                else:
                    candidats[cle] = {
                        "texte": texte,
                        "source": meta.get("source", "inconnu"),
                        "page": int(meta.get("page", 0)),
                        "score": round(min(1.0, 0.60 + 0.35 * lex), 4),
                    }

    classes = sorted(candidats.values(), key=lambda x: x["score"], reverse=True)
    pertinents = _filtrer_passages_hors_sujet(requete, classes, seuil_min=seuil_min)
    return pertinents[:k]


if __name__ == "__main__":
    nb = indexer()
    print(f"{nb} morceaux indexés dans {CHROMA_DIR} (modèle : {MODELE_EMBEDDING})")
