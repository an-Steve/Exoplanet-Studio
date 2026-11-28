# Exoplanet Studio — Analyste de données augmenté (NASA Exoplanet Archive)

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Multipage-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Agentic%20AI-1C3C3C)](https://www.langchain.com/langgraph)
[![MCP](https://img.shields.io/badge/MCP-stdio%20Server-0F172A)](https://modelcontextprotocol.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Plateforme interactive d'exploration astronomique et d'analyse augmentée par IA sur le catalogue des **6 473 exoplanètes confirmées** du *NASA Exoplanet Archive* (`pscomppars`).  
L'application combine un explorateur visuel WebGL, un assistant agentique orchestré par **LangGraph + MCP** (RAG documentaire, analyse chiffrée exacte, génération autonome de dashboards Plotly avec validation humaine) et une médiathèque connectée aux archives NASA.

---

## Aperçu visuel

### Interface principale de l'Assistant IA (navigation multipage, FR / EN / தமிழ், 3 branches)

![Interface principale d'Exoplanet Studio — Assistant IA augmenté, navigation multipage et exemples des 3 branches](docs/images/assistant-home.png)

### Échange conversationnel, chronomètre temps réel, relances cliquables et synthèse vocale

![Échange avec l'Assistant IA — réponse structurée, chronomètre temps réel, 3 questions de relance cliquables et lecture vocale](docs/images/assistant-chat.png)

---

## Fonctionnalités principales

- **Assistant IA multi-branches (`LangGraph` + `MCP`)** :
  - **Routeur Pydantic *chain-of-thought*** orientant chaque requête vers `documentation`, `analyse` ou `visualisation`.
  - **Branche Documentation (RAG hybride)** : recherche sémantique locale ONNX (`all-MiniLM-L6-v2` via ChromaDB) + rappel lexical sur un corpus de **68 pages** (dictionnaire NASA + 3 publications arXiv) avec citation systématique `(fichier, page)`.
  - **Branche Analyse (Agent ReAct)** : calculs exacts et filtres conditionnels via les outils MCP (`resumer_dataset`, `statistiques`, `filtrer_et_compter`), sans jamais inventer un chiffre.
  - **Branche Visualisation (Pipeline DataViz autonome)** : résumé compact → recommandation JSON CoT → génération Plotly → exécution isolée (AST + espace de noms restreint) → boucle de réparation (≤ 3 essais) → validation humaine (`interrupt`) → export HTML multi-figures.
  - **Mémoire conversationnelle** : suivi par `thread_id`, résumé automatique de l'historique long, questions de relance cliquables et chronomètre temps réel.
- **Explorateur visuel haute performance** : cache Parquet automatique (PyArrow/Snappy), graphiques interactifs WebGL, filtres synchronisés et générateur de dashboard IA intégré.
- **Archives astronomiques NASA** : recherche directe dans la *NASA Image and Video Library*, import par URL ou fichier local (JPG/PNG/WebP ≤ 10 Mo), déduplication SHA-256, miniatures WebP et filtrage par tags.
- **Interface accessible et multilingue** : Français, English et தமிழ், thèmes sombre/clair conformes WCAG 2.1 (contraste ≥ 4.5:1) et sélecteur d'avatar.

---

## Architecture

```mermaid
flowchart TD
    U[Interface Streamlit<br/>src/app.py] --> G[StateGraph LangGraph<br/>InMemorySaver + thread_id]
    G --> MEM[resumer_historique<br/>résumé si > 8 messages]
    MEM --> R{routeur Pydantic<br/>raisonnement + destination}
    R -->|documentation| D[Agent RAG]
    R -->|analyse| A[Agent ReAct d'analyse<br/>recursion_limit=10]
    R -->|visualisation| V[Pipeline DataViz<br/>résumé → JSON CoT → Plotly<br/>→ sandbox → réparation ≤ 3]
    D --> M[(Serveur MCP stdio<br/>src/mcp_server.py)]
    A --> M
    V --> M
    V -->|figures ok| H{valider<br/>interrupt}
    V -->|échec après 3 essais| END([END])
    H -->|ok| EXP[export<br/>Dashboard HTML multi-figures]
    H -->|remarque| V
    D --> END
    A --> END
    EXP --> END
```

---

## Prérequis

- **Python 3.11** (testé avec Python `3.11.9`)
- **Git**
- **Un fournisseur LLM** au choix :
  - **Local (recommandé, gratuit)** : [Ollama](https://ollama.com/) avec `qwen3:8b`, `qwen2.5:7b` (ou `qwen2.5:1.5b` sur CPU modeste).
  - **API cloud OpenAI-compatible** : Mistral, OpenAI, OpenRouter, etc. (avec plafond de dépense recommandé).

---

## Installation pas à pas

### 1. Cloner le dépôt

```bash
git clone https://github.com/an-Steve/Exoplanet-Studio.git
cd Exoplanet-Studio
```

### 2. Créer l'environnement virtuel et installer les dépendances

```bash
python -m venv .venv

# Windows (PowerShell) :
.venv\Scripts\Activate.ps1

# Linux / macOS :
# source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

> **Note sur les versions MCP :** `requirements.txt` fixe `mcp==1.30.0` et `langchain-mcp-adapters==0.3.2` (compatibilité testée ensemble).

### 3. Configurer les variables d'environnement

Copiez le fichier modèle `.env.example` en `.env` (ce fichier est ignoré par Git et ne doit jamais être commité) :

```bash
# Windows (PowerShell) :
Copy-Item .env.example .env

# Linux / macOS :
# cp .env.example .env
```

Éditez `.env` selon votre choix de LLM :

```env
# Option A — Modèle local via Ollama (lancer `ollama serve` et `ollama pull qwen3:8b`)
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama
LLM_MODEL=qwen3:8b

# Option B — API OpenAI-compatible (ex. Mistral)
# LLM_BASE_URL=https://api.mistral.ai/v1
# LLM_API_KEY=votre-cle-api
# LLM_MODEL=mistral-small-latest

# Données incluses dans le dépôt
DATASET_PATH=data/exoplanets.csv
CORPUS_DIR=data/corpus
```

---

## Comment tester et lancer le projet

### 1. Lancer la suite de tests unitaires (sans LLM requis)

Le jeu de données (`data/exoplanets.csv`, 6 473 lignes × 24 colonnes) et le corpus documentaire (`data/corpus/`, 68 pages) sont inclus dans le dépôt. Vous pouvez immédiatement valider les 12 tests déterministes :

```bash
python tests/test_projet.py
```

**Résultat attendu :**
```text
[OK] Dataset conforme : 6473 lignes, 17 num, 7 cat
[OK] Corpus conforme : ... pages extraites
[OK] Modèles Pydantic : champ `raisonnement` placé en premier (Route & Recommandation)
[OK] Exécution isolée bloque toutes les attaques et exécute Plotly correctement
[OK] Résumé compact (...) et extraction fiable
[OK] Contrats des outils MCP vérifiés (bornage + erreurs lisibles)
[OK] Export HTML multi-figures vérifié
[OK] UI conforme (...)
[OK] Assistant IA, boucle asyncio, relances Explorateur, Navigation, langue et contraste WCAG (>= 4.5:1) vérifiés
[OK] Chronomètre temps d'attente Assistant IA (...) vérifié
[OK] Sélecteur d'avatar latéral (...) vérifié
[OK] Section Archives NASA (...) vérifiée

TOUS LES TESTS DÉTERMINISTES SONT PASSÉS.
```

### 2. Vérifier la connexion au LLM et construire l'index RAG

```bash
# Vérifier les bibliothèques et la réponse du LLM configuré dans .env
python src/check_setup.py

# Indexer les 68 pages du corpus dans chroma_db/ (quelques secondes en local via ONNX)
python src/rag.py
```

**Résultats attendus :**
- `check_setup.py` affiche `Réponse du modèle : OK` puis `OK : l'environnement est prêt.`
- `rag.py` affiche le nombre de morceaux indexés dans `chroma_db/`.

### 3. Lancer l'application Streamlit

```bash
streamlit run src/app.py
```

Ouvrez ensuite **`http://localhost:8501`** dans votre navigateur.

**Exemples de requêtes à tester dans l'Assistant IA :**
- *Documentation (RAG)* : « Que signifie la colonne `pl_bmassprov` et qu'est-ce que le fossé des rayons de Fulton ? Cite tes sources. »
- *Analyse chiffrée (MCP ReAct)* : « Combien d'exoplanètes ont un rayon inférieur à 2 rayons terrestres et quelle est la répartition par méthode de découverte ? »
- *Visualisation (Pipeline + validation humaine)* : « Fais un dashboard comparant le rayon et la période orbitale des exoplanètes par méthode de découverte. »

### 4. Tester le pipeline de visualisation seul (hors graphe)

```python
import pandas as pd
from src.viz_pipeline import pipeline, exporter_dashboard

df = pd.read_csv("data/exoplanets.csv")
figures, journal = pipeline(df, "Compare le rayon des exoplanètes par méthode de découverte")
print("\n".join(journal))
exporter_dashboard(figures, "exports/dashboard_test.html")
```

---

## Sources de données incluses

| Fichier | Description | Volume | Licence |
| --- | --- | --- | --- |
| `data/exoplanets.csv` | Table `pscomppars` (*Planetary Systems Composite Parameters*), [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/) | 6 473 lignes × 24 colonnes | Domaine public (NASA Open Data) |
| `data/corpus/01_dictionnaire_nasa_exoplanets.txt` | Dictionnaire officiel des 24 colonnes, unités et biais observationnels | 5 pages | Domaine public (NASA) |
| `data/corpus/02_akeson_2013_nasa_exoplanet_archive.pdf` | Akeson et al. (2013), [arXiv:1307.2944](https://arxiv.org/abs/1307.2944) | 23 pages | Open Access |
| `data/corpus/03_fulton_2017_radius_gap.pdf` | Fulton et al. (2017), [arXiv:1703.10375](https://arxiv.org/abs/1703.10375) | 22 pages | Open Access |
| `data/corpus/04_christiansen_2025_nasa_exoplanet_archive.pdf` | Christiansen et al. (2025), [arXiv:2506.03299](https://arxiv.org/abs/2506.03299) | 18 pages | Open Access |

---

## Structure du projet

```text
Exoplanet-Studio/
├── .streamlit/config.toml      # Configuration visuelle Streamlit
├── assets/archives/            # Médiathèque locale NASA (images, miniatures WebP, metadata.json)
├── data/
│   ├── exoplanets.csv          # Catalogue NASA pscomppars
│   └── corpus/                 # Corpus scientifique RAG (68 pages)
├── docs/                       # Documentation architecture, guide technique et captures (docs/images/)
├── src/                        # Code source applicatif (app, graph, mcp_server, rag, viz_pipeline, ui_*)
├── tests/test_projet.py        # Tests unitaires déterministes
├── .env.example                # Modèle de configuration environnement
├── .gitignore                  # Fichiers exclus du versioning
├── LICENSE                     # Licence MIT
├── README.md                   # Présentation et guide de démarrage
└── requirements.txt            # Dépendances Python
```

---

## Contribution, licence et contact

Les contributions (issues, améliorations UI/UX, nouvelles visualisations ou tests) sont les bienvenues via *Pull Request*. Merci d'exécuter `python tests/test_projet.py` avant toute soumission.

- **Licence** : distribué sous licence **MIT** — voir le fichier [`LICENSE`](LICENSE).
- **Auteur** : Steve ANTON NELCON
- **GitHub** : [@an-Steve](https://github.com/an-Steve)
- **LinkedIn** : [linkedin.com/in/ansteve](https://www.linkedin.com/in/ansteve)
