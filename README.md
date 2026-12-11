# Exoplanet Studio – Analyse de données exoplanètes augmentée

**Université Paris 8 · Master 2 I2A · Laboratoire LIASD (EA 4383)**  
**Cours :** *Agentic DataViz* & *Agentic AI* — Enseignant : Pr Mehdi Ammi · **Étudiant :** ANTON NELCON Steve

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Multipage-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Agentic%20AI-1C3C3C)](https://www.langchain.com/langgraph)
[![MCP](https://img.shields.io/badge/MCP-stdio%20Server-0F172A)](https://modelcontextprotocol.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## Lien du Notebook

- **Notebook principal :** [`01_exploration_ANTONNELCON_Steve.ipynb`](notebooks/01_exploration_ANTONNELCON_Steve.ipynb) ([lien direct GitHub](https://github.com/an-Steve/Exoplanet-Studio/blob/main/notebooks/01_exploration_ANTONNELCON_Steve.ipynb))

---

## Cadre, Introduction et Objectifs

### Introduction — L'ère de l'exoplanétologie

Depuis la confirmation des premières planètes hors du Système solaire dans les années 1990, l'exploration spatiale a profondément transformé notre compréhension de l'Univers. Portée par des télescopes spatiaux emblématiques — **Kepler**, **TESS** et plus récemment le **JWST** — ainsi que par des observatoires au sol de haute précision, la recherche exoplanétaire est passée de quelques détections isolées à plusieurs milliers de mondes confirmés.

Cette richesse observationnelle s'accompagne toutefois d'une grande complexité : chaque planète est décrite par de multiples paramètres orbitaux, physiques et stellaires (période orbitale, rayon, masse, excentricité, température d'équilibre, insolation, type spectral de l'étoile hôte), souvent marqués par des biais instrumentaux et des données incomplètes. Explorer ces catalogues nécessite donc de combiner **visualisation interactive** et **analyse scientifique outillée**.

### Cadre du projet

Réalisé dans le cadre du **Master 2 Intelligence Artificielle et Apprentissage (I2A)** à l'**Université Paris 8** (*Laboratoire LIASD, EA 4383*) pour les enseignements *Agentic DataViz* et *Agentic AI* (Pr Mehdi Ammi), **Exoplanet Studio** est une plateforme interactive d'exploration et d'analyse augmentée par IA du catalogue officiel **NASA Exoplanet Archive**.

Le projet associe une application **Streamlit** multipage, une orchestration multi-agents **LangGraph**, un **serveur MCP (`stdio`)** garantissant des calculs exacts sur les données réelles, une base vectorielle **ChromaDB** pour le RAG sourcé et un pipeline **DataViz autonome** à exécution isolée.

### Objectifs

- **Explorer visuellement les exoplanètes** grâce à 12 types de graphiques interactifs WebGL (diagrammes masse–rayon, bandes de Fulton, zone habitable, évolution temporelle) et une médiathèque d'archives NASA.
- **Fiabiliser les réponses documentaires (RAG)** sur un corpus scientifique de **68 pages**, avec citations exactes `(fichier, page)` et refus honnête hors corpus.
- **Garantir des analyses chiffrées sans hallucination** via un **agent ReAct** qui délègue tous ses calculs au **serveur MCP `stdio`**.
- **Automatiser la génération de dashboards** avec un **pipeline DataViz autonome** (`pipeline(df, demande)`) : recommandation JSON *chain-of-thought*, génération de code Plotly en sandbox AST, boucle de réparation bornée ($\le 3$ essais), validation humaine (`interrupt`) et export HTML multi-figures.
- **Respecter l'accessibilité et la portabilité** : interface bilingue/trilingue (FR / EN / தமிழ்), thèmes sombre et clair conformes **WCAG 2.1** ($\ge 4{,}5:1$) et bascule multi-modèles **Ollama** à chaud.

### Chiffres clés & informations de la base de données

| Caractéristique | Valeur / Détail |
| --- | --- |
| **Source officielle** | **NASA Exoplanet Archive** — Table `pscomppars` ([Portail NASA](https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=PSCompPars)) |
| **Fichier local** | [`data/exoplanets.csv`](data/exoplanets.csv) ([lien direct GitHub](https://github.com/an-Steve/Exoplanet-Studio/blob/main/data/exoplanets.csv)) |
| **Licence** | **NASA Open Data** (Domaine public) |
| **Volume total** | **6 473** exoplanètes confirmées · **4 865** étoiles hôtes distinctes |
| **Schéma des données** | **24 colonnes** (**17** numériques · **7** catégorielles) · **5,9 %** de valeurs manquantes |
| **Période couverte** | **1992 – 2026** (`disc_year`) |
| **Méthodes de découverte** | **11** méthodes — dominées par *Transit* (**4 800**), *Radial Velocity* (**1 204**), *Microlensing* (**296**), *Imaging* (**99**) |
| **Petites planètes ($< 2\,R_\oplus$)** | **1 798** exoplanètes (autour du fossé des rayons de Fulton) |
| **Corpus documentaire (RAG)** | **4 documents** (**68 pages** · **324 morceaux** indexés dans `chroma_db/` via `ONNXMiniLM_L6_V2`) |

---

## Aperçu visuel complet

| Page | Capture |
| --- | --- |
| **Accueil** – tableau de bord d'introduction | ![Accueil](docs/images/home-overview.png) |
| **Assistant IA** – vue principale (texte → image → schéma → sources) | ![Assistant IA – accueil](docs/images/assistant-home.png) |
| **Conversation IA** – échange complet avec actions | ![Assistant IA – chat](docs/images/assistant-chat.png) |
| **Explorateur visuel – Assistant de choix (wizard)** | ![Wizard](docs/images/explorer-wizard.png) |
| **Explorateur visuel – Dashboard IA (lavande Recap)** | ![Dashboard IA](docs/images/explorer-dashboard-ai.png) |
| **Explorateur visuel – Vue d'ensemble** | ![Vue d'ensemble](docs/images/explorer-overview.png) |
| **Explorateur visuel – Diagrammes physiques (WebGL)** | ![Diagrammes physiques](docs/images/explorer-physics.png) |
| **Explorateur visuel – Étoiles & Habitabilité** | ![Étoiles & Habitabilité](docs/images/explorer-stars.png) |
| **Explorateur visuel – Tableur** | ![Tableur](docs/images/explorer-table.png) |
| **À propos du dataset** | ![Dataset](docs/images/about-dataset.png) |
| **Archives NASA** | ![Archives NASA](docs/images/archives-nasa.png) |
| **Mode clair (WCAG $\ge 4{,}5:1$)** | ![Mode clair](docs/images/ui-light-mode.png) |
| **Interface en anglais (EN)** | ![Langue anglaise](docs/images/ui-lang-en.png) |
| **Interface en tamoul (தமிழ்)** | ![Langue tamoule](docs/images/ui-lang-ta.png) |

---

## Fonctionnalités principales

- **Assistant IA & Validation Humaine (HITL)** : détection d'ambiguïté, routage structuré, lecture audio, export PDF, citations sourcées et validation humaine (`interrupt`) avant export des dashboards.
- **Dashboard IA** : carte *Récap de votre demande* (graphique choisi, périmètre, mots-clés interactifs, boutons *Modifier* / *Réinitialiser*), lecture synthétique avec chiffres clés et export PNG / SVG / HTML autonome.
- **Explorateur visuel WebGL** : 12 types de visualisations (scatter WebGL, histogramme, box, heatmap, donut…), palettes sémantiques daltonisme-safe (température, bandes de Fulton, zone habitable), contrôle du périmètre et clipping P99.
- **Archives NASA** : recherche texte et API, import d'images ($\le 10\text{ Mo}$), déduplication SHA-256, miniatures WebP et filtres par tags.
- **Multilingue & Accessibilité** : interface FR / EN / தமிழ், thèmes sombre/clair conformes WCAG 2.1, protection `DOMPurify` et attributs `aria-label`.
- **Sélecteur multi-modèles IA** : bascule à chaud dans la barre latérale entre les modèles Ollama locaux (`llama3.2:latest` par défaut) ou une API OpenAI-compatible via `.env`.
- **Qualité & Tests** : 18 tests unitaires déterministes (`tests/test_projet.py`) couvrant le dataset, le RAG, les visualisations et l'interface sans appel LLM.

---

## Architecture & Composants

```mermaid
flowchart TD
    U[Interface Streamlit<br/>src/app.py] --> G[StateGraph LangGraph<br/>InMemorySaver + thread_id]
    G --> MEM[resumer_historique<br/>résumé si > 8 messages]
    MEM --> R{routeur Pydantic<br/>raisonnement + destination}
    R -->|documentation| D[Agent RAG]
    R -->|analyse| A[Agent ReAct d'analyse]
    R -->|visualisation| V[Pipeline DataViz]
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

### Composants principaux

| Composant | Fichier | Rôle |
| --- | --- | --- |
| **Serveur MCP (`stdio`)** | [`src/mcp_server.py`](src/mcp_server.py) | Expose les 4 outils (`resumer_dataset`, `statistiques`, `filtrer_et_compter`, `chercher_documentation`) avec arguments bornés et erreurs lisibles. |
| **RAG & Embeddings** | [`src/rag.py`](src/rag.py) | Extraction PDF/TXT (68 pages), découpage (`900` car. / `180` de recouvrement), indexation ChromaDB (`ONNXMiniLM_L6_V2`) + rappel lexical hybride. |
| **Pipeline DataViz autonome** | [`src/viz_pipeline.py`](src/viz_pipeline.py) | Appelable seul (`pipeline(df, demande)`). Résumé compact → recommandation JSON (CoT) → code Plotly → exécution isolée (AST + builtins restreints) → réparation ($\le 3$ essais) → export HTML multi-figures. |
| **Graphe LangGraph** | [`src/graph.py`](src/graph.py) | `StateGraph` avec checkpointer `InMemorySaver` (`thread_id`), résumé automatique $> 8$ messages, routeur Pydantic `Route`, agents ReAct bornés (`recursion_limit`) et validation humaine `interrupt` / `Command(resume=...)`. |
| **Interface Streamlit** | [`src/app.py`](src/app.py) | Application multi-pages (Accueil, Assistant IA, Explorateur visuel WebGL, Informations sur le dataset, Archives NASA) avec thèmes sombre/clair et i18n (FR / EN / தமிழ்). |

### Modèles IA configurés & stratégie multi-modèles

| Modèle | Taille | Latence locale | Usage recommandé |
| --- | --- | --- | --- |
| **`llama3.2:latest`** *(défaut Ollama)* | 2,0 GB (3B) | Rapide (2–3× plus rapide que 8B) | Usage courant, RAG, analyse MCP & JSON |
| **`qwen2.5:1.5b`** | 986 MB (1.5B) | Ultra-rapide | Démonstrations rapides sur CPU |
| **`llama3.2:1b`** | 1,3 GB (1B) | Ultra-rapide | Questions simples et tests rapides |
| **`gemma4:e2b`** | 4,6 GB | Moyenne | Synthèse documentaire |
| **`qwen3:8b`** | 5,2 GB (8B) | Plus lente | Génération Plotly complexe (`reasoning_effort="none"`) |
| **API OpenAI-compatible** | Cloud | Quasi instantanée (1–3 s) | Démonstration haute performance via `.env` |

### Structure du dépôt

```text
Exoplanet-Studio/
├── README.md                   Documentation principale du projet
├── requirements.txt            Dépendances Python
├── app.py                      Point d'entrée Streamlit racine (`python -m streamlit run app.py`)
├── agent.py                    Point d'entrée agent (`run_agent(question, thread_id)`)
├── viz.py                      Tool local `@tool make_dashboard` -> `assets/dashboard.html`
├── mcp_exoplanet_server.py     Serveur MCP racine (4 tools retournant `str`)
├── notebooks/
│   └── 01_exploration_ANTONNELCON_Steve.ipynb  Exploration, nettoyage, tests MCP, agent, dashboard & bonus
├── assets/
│   ├── architecture.png        Schéma d'architecture du projet
│   └── dashboard.html          Dashboard Plotly multi-graphiques généré par `viz.py`
├── src/
│   ├── app.py                  Interface Streamlit multipage & navigation
│   ├── graph.py                StateGraph LangGraph, routeur, mémoire, interrupt
│   ├── mcp_server.py           Serveur MCP stdio (4 outils bornés)
│   ├── rag.py                  Indexation et recherche hybride ChromaDB
│   ├── viz_pipeline.py         Pipeline DataViz autonome + exécution isolée
│   ├── data_loader.py          Chargement optimisé CSV/Parquet + cache Streamlit
│   ├── ui_assistant.py         Interface conversationnelle & validation humaine (HITL)
│   ├── ui_explorer.py          Explorateur visuel (12 graphiques WebGL + wizard)
│   ├── ui_about.py             Page Informations sur le dataset & conformité
│   ├── ui_archives.py          Médiathèque NASA (recherche, import, miniatures)
│   ├── llm.py / sortie.py      Configuration LLM & sortie structurée robuste
│   └── check_setup.py          Vérification de l'environnement et du LLM
├── data/
│   ├── exoplanets.csv          Catalogue NASA pscomppars (6 473 exoplanètes)
│   ├── SOURCE.md               URL, date de récupération, licence et 24 colonnes
│   └── corpus/                 Corpus documentaire (68 pages, 4 sources)
├── chroma_db/                  Base vectorielle ChromaDB pré-indexée
├── scenarios/
│   ├── README.md               Documentation des 5 scénarios (S1–S5)
│   └── run_scenarios.py        Script reproductible des 5 scénarios (S1–S5)
├── tests/
│   └── test_projet.py          18 tests unitaires déterministes (sans appel LLM)
├── docs/                       Cahier des charges, architecture, captures UI
└── livrables/
    ├── fiche_choix_donnees.md              Fiche de validation du dataset et du corpus
    ├── fiche_choix_donnes_Steve.pdf        Version PDF de la fiche de choix
    ├── rapport.md                          Rapport de synthèse (DataViz + Agentic AI)
    ├── rapport_MiniProjet_ANTONNELCON_Steve.pdf  Version PDF paginée du rapport
    └── questions_oral_ANTONNELCON_Steve.pdf      Réponses préparées aux questions d'oral
```

---

## Installation & Utilisation (Windows)

```powershell
# 1. Cloner le dépôt
git clone https://github.com/an-Steve/Exoplanet-Studio.git
cd Exoplanet-Studio

# 2. Créer l'environnement virtuel
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Installer les dépendances
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 4. Configurer le LLM (ex. Ollama)
ollama pull llama3.2
Copy-Item .env.example .env
# Modifier .env : LLM_BASE_URL, LLM_MODEL, etc.

# 5. Lancer les tests (18 tests unitaires)
python tests\test_projet.py

# 6. Démarrer l'application
python -m streamlit run app.py
```

Ouvrez votre navigateur sur `http://localhost:8509` (ou le port affiché). Le thème sombre est activé par défaut ; utilisez le sélecteur en haut à droite pour passer au mode clair.

### Commandes utiles & Notebook

```powershell
# Vérifier l'installation et la connexion au LLM
python src\check_setup.py

# Ré-indexer le corpus documentaire dans chroma_db/
python src\rag.py

# Générer les traces des 5 scénarios de démonstration (S1 à S5)
python scenarios\run_scenarios.py

# Ré-exécuter le notebook complet depuis le terminal
.\.venv\Scripts\jupyter.exe nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks\01_exploration_ANTONNELCON_Steve.ipynb

# (Optionnel) Retélécharger data\exoplanets.csv depuis l'API TAP NASA
Invoke-WebRequest -Uri "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+pl_name,hostname,sy_snum,sy_pnum,discoverymethod,disc_year,disc_locale,disc_facility,pl_orbper,pl_orbsmax,pl_rade,pl_bmasse,pl_bmassprov,pl_orbeccen,pl_insol,pl_eqt,st_spectype,st_teff,st_rad,st_mass,st_met,st_logg,sy_dist,sy_vmag+from+pscomppars&format=csv" -OutFile "data\exoplanets.csv"
```

> **Rappel (kernel du notebook) :** si vous relancez [`01_exploration_ANTONNELCON_Steve.ipynb`](notebooks/01_exploration_ANTONNELCON_Steve.ipynb) dans VS Code / Jupyter, sélectionnez le kernel **`.venv\Scripts\python.exe`** en haut à droite et vérifiez qu'Ollama (`llama3.2`) est lancé. Le notebook est déjà exécuté de haut en bas avec toutes ses sorties conservées (exploration, nettoyage, 3 graphiques Plotly, 4 tools MCP, 3 questions agent, `assets/dashboard.html` et Partie Bonus).

---

## Données, Corpus & Conformité

### Conformité au cahier des charges (`02_choix_des_donnees.md`)

| Critère | Exigence minimale | Valeur du projet | Statut |
| --- | --- | --- | --- |
| **Lignes du dataset** ([`data/exoplanets.csv`](data/exoplanets.csv)) | $\ge 1\,000$ | **6 473** exoplanètes confirmées | OK ✓ |
| **Colonnes numériques (17)** | $\ge 3$ | `pl_orbper`, `pl_orbsmax`, `pl_rade`, `pl_bmasse`, `pl_orbeccen`, `pl_insol`, `pl_eqt`, `st_teff`, `st_rad`, `st_mass`, `st_met`, `st_logg`, `sy_dist`, `sy_vmag`, `disc_year`, `sy_snum`, `sy_pnum` | OK ✓ |
| **Colonnes catégorielles (7)** | $\ge 2$ | `discoverymethod`, `disc_locale`, `disc_facility`, `pl_bmassprov`, `st_spectype`, `hostname`, `pl_name` | OK ✓ |
| **Corpus documentaire** ([`data/corpus/`](data/corpus/)) | $\ge 20$ pages | **68 pages** (4 sources · 324 morceaux dans `chroma_db/`) | OK ✓ |
| **Licence du dataset** | Licence ouverte | **NASA Open Data** (Domaine public) | OK ✓ |
| **Fiche de choix** ([`fiche_choix_donnees.md`](livrables/fiche_choix_donnees.md)) | Domaine, sources, 3 questions | Complétée ([version PDF](livrables/fiche_choix_donnes_Steve.pdf)) | OK ✓ |

**Complémentarité Dataset ↔ Corpus :** le corpus documente les unités et définitions exactes de `pscomppars` ([documentation API PS Columns](https://exoplanetarchive.ipac.caltech.edu/docs/API_PS_columns.html), `pl_bmassprov`, différences `ps` / `pscomppars`) tout en apportant l'interprétation astrophysique (fossé des rayons de Fulton entre $1{,}5$ et $2{,}0\,R_\oplus$, biais observationnels).

### Trois questions types mobilisant les deux sources

| Branche | Question type | Outils / Composants mobilisés |
| --- | --- | --- |
| **Documentation (RAG)** | « Que signifie la colonne `pl_bmassprov` et pourquoi faut-il y prêter attention lors d'une analyse masse-rayon ? Qu'est-ce que le fossé des rayons (*Radius Valley*) ? Cite tes sources. » | Agent RAG + outil MCP `chercher_documentation` → citations `(fichier, page)` |
| **Analyse (ReAct + MCP)** | « Quelle méthode de découverte a détecté le plus d'exoplanètes, quel est le rayon moyen (`pl_rade`) par méthode et combien d'exoplanètes ont un rayon inférieur à 2 rayons terrestres ? » | Agent ReAct + outils MCP `resumer_dataset`, `statistiques`, `filtrer_et_compter` |
| **Visualisation (DataViz)** | « Fais un dashboard en 3 graphiques qui résume les découvertes d'exoplanètes : évolution annuelle, répartition des méthodes et relation période orbitale – rayon planétaire. » | Outil MCP `resumer_dataset` + `src/viz_pipeline.py` (CoT JSON, Plotly isolé, `interrupt`, HTML) |

### Corpus documentaire utilisé (`data/corpus/` · 68 pages)

| # | Fichier dans `data/corpus/` | Contenu & Rôle dans le RAG | Source officielle & Lien | Pages |
| --- | --- | --- | --- | --- |
| 1 | `01_dictionnaire_nasa_exoplanets.txt` | Dictionnaire bilingue FR/EN des 24 colonnes `pscomppars` et biais observationnels | [NASA API PS Columns](https://exoplanetarchive.ipac.caltech.edu/docs/API_PS_columns.html) | 5 |
| 2 | `02_akeson_2013_nasa_exoplanet_archive.pdf` | Akeson et al. (2013) — *The NASA Exoplanet Archive: Data and Tools for Exoplanet Research* | [arXiv:1307.2944](https://arxiv.org/abs/1307.2944) | 23 |
| 3 | `03_fulton_2017_radius_gap.pdf` | Fulton et al. (2017) — *The California-Kepler Survey. III. A Gap in the Radius Distribution of Small Planets* | [arXiv:1703.10375](https://arxiv.org/abs/1703.10375) | 22 |
| 4 | `04_christiansen_2025_nasa_exoplanet_archive.pdf` | Christiansen et al. (2025) — *The NASA Exoplanet Archive and ExoFOP: Data, Tools, and Usage* | [arXiv:2506.03299](https://arxiv.org/abs/2506.03299) | 18 |
| **Total** | **4 documents** | **Indexés en 324 morceaux dans `chroma_db/` (`ONNXMiniLM_L6_V2`)** | [`data/corpus/` (GitHub)](https://github.com/an-Steve/Exoplanet-Studio/tree/main/data/corpus) | **68** |

---

## Documentation & Livrables

- [Réponses aux questions d'oral (PDF)](livrables/questions_oral_ANTONNELCON_Steve.pdf) — réponses détaillées aux 11 questions de la section 7 du cahier des charges.
- [Source des données (`data/SOURCE.md`)](data/SOURCE.md) — URL, date de récupération, licence et dictionnaire des 24 colonnes.
- [Schéma d'architecture (`assets/architecture.png`)](assets/architecture.png) — vue d'ensemble Streamlit → LangGraph → MCP stdio → Données.
- [Dashboard Plotly généré (`assets/dashboard.html`)](assets/dashboard.html) — dashboard multi-graphiques généré par [`viz.py`](viz.py).
- [Fiche de choix des données (MD)](livrables/fiche_choix_donnees.md) · [Version PDF](livrables/fiche_choix_donnes_Steve.pdf) — domaine, sources, justification et 3 questions types.
- [Rapport complet du projet (MD)](livrables/rapport.md) · [Version PDF (18 pages)](livrables/rapport_MiniProjet_ANTONNELCON_Steve.pdf) — cadre, captures d'écran, diagrammes, DataViz, Agentic AI, scénarios agent, pistes d'amélioration et annexe.
- [Documentation pédagogique](docs/01_cahier_des_charges.md) — cahier des charges, architecture et grille d'évaluation.

---

## Galerie des planètes & exoplanètes (Archives NASA)

| Aperçu | Planète / Système | Description | Crédit & Source |
| :---: | --- | --- | --- |
| <img src="assets/archives/thumbs/6463dfea55d8.webp" width="120" alt="Kepler-186 f"/> | **Kepler-186 f** | Première exoplanète de taille terrestre en zone habitable (Kepler) | NASA/Ames/JPL-Caltech · [`PIA19830`](https://images.nasa.gov/details/PIA19830) |
| <img src="assets/archives/thumbs/424f3177fe01.webp" width="120" alt="TRAPPIST-1"/> | **Système TRAPPIST-1** | Sept exoplanètes tempérées de taille terrestre à 40 a.l. | NASA/JPL-Caltech · [`PIA22098`](https://images.nasa.gov/details/PIA22098) |
| <img src="assets/archives/thumbs/dd4e2b49ba39.webp" width="120" alt="Mars"/> | **Mars** | La planète rouge : calottes polaires et plaines d'oxyde de fer | NASA / Wikimedia · [Source](https://en.wikipedia.org/wiki/Mars) |
| <img src="assets/archives/thumbs/b759036bda01.webp" width="120" alt="Jupiter"/> | **Jupiter** | Géante gazeuse et sa Grande Tache rouge (Hubble) | NASA / Wikimedia · [Source](https://en.wikipedia.org/wiki/Jupiter) |
| <img src="assets/archives/thumbs/e05c35082362.webp" width="120" alt="Saturne"/> | **Saturne** | Saturne et son système d'anneaux (sonde Cassini) | NASA / JPL-Caltech · [Source](https://en.wikipedia.org/wiki/Saturn) |
| <img src="assets/archives/thumbs/298958cbcfdc.webp" width="120" alt="Terre"/> | **Terre** | Lever de Terre au-dessus de l'horizon lunaire (NASA LRO) | NASA / GSFC · [`GSFC_20171208`](https://images.nasa.gov/details/GSFC_20171208_Archive_e000496) |

---

## Conclusion & Perspectives

**Exoplanet Studio** couvre l'ensemble des **12 composants** du cahier des charges (*Agentic DataViz* et *Agentic AI*) avec **18 tests unitaires déterministes** validés (`python tests/test_projet.py`).  
**Perspectives :** persistance SQLite/PostgreSQL pour le checkpointer LangGraph, conteneurisation dédiée pour l'exécution Plotly multi-utilisateurs et mise à jour automatique du corpus TESS/JWST.

```mermaid
flowchart LR
    D["Données NASA pscomppars<br/>6 473 exoplanètes · 24 colonnes<br/>+ Corpus 68 pages (ChromaDB)"] --> A["Cœur Agentic AI & DataViz<br/>LangGraph + Serveur MCP stdio<br/>+ Pipeline Plotly isolé (AST)"]
    A --> V["Garanties & Validation<br/>0 chiffre inventé · Citations exactes<br/>Validation HITL · 18 tests OK"]
    V --> P["Perspectives d'évolution<br/>Persistance SQLite / PostgreSQL<br/>Sandbox conteneurisée · Corpus TESS/JWST"]
```

---

## Licence & Contacts

| Élément | Détail |
| --- | --- |
| **Licence du code** | **MIT License** — Copyright © 2026 Steve ANTON NELCON ([`LICENSE`](LICENSE)) |
| **Licence des données** | **NASA Open Data** — Domaine public (*NASA Exoplanet Archive*, table `pscomppars`) |
| **Auteur** | **Steve ANTON NELCON** — Master 2 I2A, Université Paris 8 (Laboratoire LIASD, EA 4383) |
| **Encadrement** | **Pr Mehdi Ammi** — Cours *Agentic DataViz* & *Agentic AI* |
| **GitHub** | [@an-Steve](https://github.com/an-Steve) · [Dépôt Exoplanet-Studio](https://github.com/an-Steve/Exoplanet-Studio) |
| **E-mail** | [antonsteve05@gmail.com](mailto:antonsteve05@gmail.com) |
