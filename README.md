# Mini-projet — Analyste de données augmenté (Astronomie)

**Agentic DataViz** et **Agentic AI** · Master 2 I2A · Université Paris 8  
**Domaine :** Astronomie — Catalogue des exoplanètes confirmées (*NASA Exoplanet Archive*)
<img width="1917" height="882" alt="image" src="https://github.com/user-attachments/assets/c77be1ac-2360-478e-b1cf-9d1c0d7d0260" />

---

## Présentation

Cet assistant répond en langage naturel sur le domaine de l'**astronomie (exoplanètes)** en combinant trois branches orchestrées par un `StateGraph` LangGraph avec mémoire conversationnelle (`thread_id` + résumé de l'historique long) et validation humaine (`interrupt`) :

1. **Documentation (RAG agentique)** : interroge un corpus de **68 pages** (dictionnaire officiel des colonnes NASA + 3 publications de référence) via ChromaDB et embeddings multilingues FR/EN, et cite systématiquement `(fichier, page)`.
2. **Analyse chiffrée (Agent ReAct multi-outils)** : calcule des statistiques exactes et des filtres sur les **6 473 exoplanètes confirmées** (`data/exoplanets.csv`) sans jamais inventer de chiffre.
3. **Visualisation automatique (Pipeline autonome DataViz)** : génère un résumé compact du dataset → recommandation JSON avec raisonnement *chain-of-thought* → code Plotly → exécution isolée (AST + espace de noms restreint) → boucle de réparation bornée à 3 essais → validation humaine (`interrupt`) → export d'un dashboard HTML multi-figures.

<img width="1917" height="876" alt="image" src="https://github.com/user-attachments/assets/0ffd81eb-ceee-46cf-b552-9a4f1c02c8f1" />


**Tous les outils** (`resumer_dataset`, `statistiques`, `filtrer_et_compter`, `chercher_documentation`) sont servis exclusivement par le serveur MCP (`src/mcp_server.py`) en transport `stdio`.

## Sources de données

| Source | Description | Taille / Volume | Licence |
| --- | --- | --- | --- |
| `data/exoplanets.csv` | Table `pscomppars` (*Planetary Systems Composite Parameters*), [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/) | 6 473 lignes × 24 colonnes (1,46 Mo) | Domaine public (NASA Open Data) |
| `data/corpus/01_dictionnaire_nasa_exoplanets.txt` | Dictionnaire officiel des 24 colonnes, unités et biais observationnels | 5 pages | Domaine public (NASA) |
| `data/corpus/02_akeson_2013_nasa_exoplanet_archive.pdf` | Akeson et al. (2013), *The NASA Exoplanet Archive* ([arXiv:1307.2944](https://arxiv.org/abs/1307.2944)) | 23 pages | Open Access |
| `data/corpus/03_fulton_2017_radius_gap.pdf` | Fulton et al. (2017), *CKS III: A Gap in the Radius Distribution of Small Planets* ([arXiv:1703.10375](https://arxiv.org/abs/1703.10375)) | 22 pages | Open Access |
| `data/corpus/04_christiansen_2025_nasa_exoplanet_archive.pdf` | Christiansen et al. (2025), *The NASA Exoplanet Archive and ExoFOP* ([arXiv:2506.03299](https://arxiv.org/abs/2506.03299)) | 18 pages | Open Access |

## Architecture

```mermaid
flowchart TD
    U[Interface Streamlit] --> G[StateGraph LangGraph<br/>Checkpointer InMemorySaver + thread_id]
    G --> MEM[resumer_historique<br/>résumé si > 8 messages]
    MEM --> R{routeur<br/>Pydantic : raisonnement + destination}
    R -->|documentation| D[Agent RAG]
    R -->|analyse| A[Agent ReAct d'analyse<br/>recursion_limit=10]
    R -->|visualisation| V[Pipeline de visualisation<br/>MCP résumé → JSON CoT → Plotly<br/>→ exécution isolée → réparation ≤ 3]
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

## Installation et lancement

### 1. Environnement Python (3.11)

```bash
python -m venv .venv
# Windows PowerShell :
.venv\Scripts\Activate.ps1
# Linux / macOS :
# source .venv/bin/activate

python -m pip install -r requirements.txt
```

### 2. Configuration du LLM

Copier `.env.example` en `.env` (jamais commité) :

```bash
copy .env.example .env
```

- **Option locale (Ollama)** : lancer `ollama serve` avec `qwen3:8b` (ou `qwen2.5:7b`).
- **Option API** : renseigner `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` avec plafond de dépense.

### 3. Vérification, indexation RAG et lancement

```bash
# 1. Vérifier les dépendances et la connexion au LLM
python src/check_setup.py

# 2. Construire l'index vectoriel ChromaDB (corpus de 68 pages)
python src/rag.py

# 3. Lancer l'interface Streamlit
streamlit run src/app.py
```

### 4. Appel autonome du pipeline de visualisation (hors graphe)

```python
import pandas as pd
from src.viz_pipeline import pipeline, exporter_dashboard

df = pd.read_csv("data/exoplanets.csv")
figures, journal = pipeline(df, "Compare le rayon des exoplanètes par méthode de découverte")
print("\n".join(journal))
exporter_dashboard(figures, "exports/test_autonome.html")
```

### 5. Reproduire les 5 scénarios de démonstration

```bash
python scenarios/run_scenarios.py
```

Les traces authentiques sont enregistrées dans [`scenarios/scenarios.md`](scenarios/scenarios.md) et le dashboard exporté dans [`scenarios/S3_dashboard.html`](scenarios/S3_dashboard.html).

## Structure du dépôt

```text
├── README.md
├── fiche_choix_donnees.md    fiche de choix des données (astronomie)
├── rapport.md                rapport complet (DataViz + Agentic AI)
├── requirements.txt
├── .env.example
├── .gitignore
├── docs/                     documentation officielle du mini-projet
├── templates/                modèles fournis
├── data/
│   ├── README.md
│   ├── exoplanets.csv        6 473 exoplanètes confirmées (NASA)
│   └── corpus/               68 pages (dictionnaire NASA + 3 articles arXiv)
├── src/
│   ├── llm.py                accès LLM borné (Ollama ou API OpenAI-compatible)
│   ├── check_setup.py        vérification de l'installation
│   ├── sortie.py             sortie structurée Pydantic robuste
│   ├── rag.py                extraction, découpage, embeddings multilingues, ChromaDB
│   ├── mcp_server.py         serveur MCP stdio (4 outils bornés)
│   ├── viz_pipeline.py       pipeline DataViz autonome + exécution isolée + réparation
│   ├── graph.py              StateGraph LangGraph, routeur, agents, interrupt, mémoire
│   └── app.py                interface Streamlit complète
└── scenarios/
    ├── run_scenarios.py      script reproductible des 5 scénarios + vérifications
    ├── scenarios.md          traces authentiques S1 à S5
    └── S3_dashboard.html     dashboard HTML multi-figures exporté
```
  Pour lancer et accéder à l'interface Streamlit (src/app.py) :
  1. Ouvre un terminal PowerShell dans le dossier du projet :

    cd C:\Users\anton\Desktop\Master2IA\MiniProjetDatavizIA

  2. Lance l'application avec l'environnement virtuel déjà configuré (.venv) :
    .venv\Scripts\streamlit.exe run src\app.py

  3. Ouvre ton navigateur à l'adresse : http://localhost:8501 (Streamlit l'ouvre généralement automatiquement).

