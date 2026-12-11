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

## Cadre, Introduction et Objectifs

**Exoplanet Studio** est une plateforme interactive d'exploration et d'analyse augmentée par IA du catalogue **NASA Exoplanet Archive** (`pscomppars`, **6 473 exoplanètes confirmées**, **24 colonnes**). Elle répond aux 12 composants du cahier des charges *Agentic DataViz* et *Agentic AI* :
- **RAG sourcé (`68 pages`)** avec citations exactes `(fichier, page)` et refus honnête hors corpus ;
- **Agent ReAct d'analyse** sans chiffre inventé (calculs exclusifs via le **serveur MCP `stdio`**) ;
- **Pipeline DataViz autonome** (`pipeline(df, demande)`) : recommandation JSON *chain-of-thought*, code Plotly en exécution isolée (AST + builtins restreints), boucle de réparation bornée (≤ 3 essais), validation humaine (`interrupt`) et export HTML multi-figures ;
- **Explorateur visuel WebGL** (12 types de graphiques, filtres synchronisés, export PNG/SVG/HTML), **Médiathèque d'archives NASA**, design sombre/clair **WCAG 2.1** ($\ge 4{,}5:1$) et **sélecteur multi-modèles Ollama** à chaud.

---

## Aperçu visuel complet

| Page | Capture |
|------|---------|
| **Accueil** – tableau de bord d’introduction | ![Accueil](docs/images/home-overview.png) |
| **Assistant IA** – vue principale (texte → image → schéma → sources) | ![Assistant IA – accueil](docs/images/assistant-home.png) |
| **Conversation IA** – échange complet avec actions | ![Assistant IA – chat](docs/images/assistant-chat.png) |
| **Explorateur visuel – Assistant de choix (wizard)** | ![Wizard](docs/images/explorer-wizard.png) |
| **Explorateur visuel – Dashboard IA (lavande Recap)** | ![Dashboard IA](docs/images/explorer-dashboard-ai.png) |
| **Explorateur visuel – Vue d’ensemble** | ![Vue d’ensemble](docs/images/explorer-overview.png) |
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

- **Assistant IA** : analyse de la requête, détection d’ambiguïté, suggestions de graphiques (12 types avec mini‑SVG), génération **instantanée** du tableau de bord (≤ 0.3 s) grâce à un moteur serveur sécurisé.
- **Dashboard IA** :
  - Carte **lavande** « Récap de votre demande » contenant : texte de la demande, graphique choisi, périmètre, mots‑clés interactifs, boutons *Modifier*, *Revoir les exemples*, *Réinitialiser*.
  - Analyse en 3 lignes avec **Lecture du graphique** (chiffres clés en gras) et badges de compatibilité.
  - Export PNG / SVG par graphique, export HTML autonome contenant toutes les figures.
- **Explorateur visuel** :
  - 12 types de visualisations (scatter WebGL, histogramme, box, heatmap, donut …) avec palette sémantique (température : chaud/froid, catégories daltonisme‑safe, bandes de Fulton, zone habitable).
  - Contrôle du **périmètre** (jeu complet ou filtré) et du **clipping** des valeurs extrêmes (P99).
  - Barres d’actions sous chaque réponse : *Écouter / Arrêter*, *Copier*, *Partager*, *Régénérer*, *Export PDF*, *… Plus*.
  - Navigation via **segmented control** – le panneau du wizard apparaît immédiatement sous le champ d’entrée sans scroll.
- **Archives NASA** : recherche texte et API, import d’images (≤ 10 Mo), déduplication SHA‑256, miniatures WebP, filtres tags.
- **Multilingue** : FR / EN / தமிழ், traduction dynamique des libellés.
- **Sélecteur multi-modèles IA** : `llama3.2:latest` par défaut (rapide en local), avec bascule à chaud dans la barre latérale entre les modèles Ollama disponibles (`llama3.2:latest`, `qwen2.5:1.5b`, `llama3.2:1b`, `gemma4:e2b`, `qwen3:8b`).
- **Livrables intégrés** : boutons de téléchargement direct en pied de page (`fiche_choix_donnees.pdf/md` et `rapport.pdf/md`).
- **Accessibilité** : aucune injection HTML, `DOMPurify`, `aria‑label` sur les graphiques, contraste suffisant.
- **Tests déterministes** : 18 tests unitaires couvrant le dataset, le pipeline RAG, les visualisations et l’interface.

---

## Installation pas à pas (Windows)

```powershell
# 1 Cloner le dépôt
git clone https://github.com/anSteve/Exoplanet-Studio.git
cd Exoplanet-Studio

# 2 Créer lenvironnement virtuel
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3 Installer les dépendances
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 4 Configurer le LLM (ex. Ollama)
ollama pull llama3.2
Copy-Item .env.example .env
# Modifier .env  LLM_BASE_URL, LLM_MODEL, etc.

# 5 Lancer les tests (tout doit passer)
python tests\test_projet.py

# 6 Démarrer lapplication
python -m streamlit run app.py
```

Ouvrez votre navigateur sur `http://localhost:8509` (ou le port affiché).  Le thème sombre est activé par défaut; utilisez le sélecteur davatars en hautàdroite pour passer au clair.

### Dataset & fichier CSV

Le fichier CSV est déjà inclus dans le dépôt ([`data/exoplanets.csv`](data/exoplanets.csv)). Vous pouvez également consulter la page source officielle où ces données ont été extraites ou retélécharger le CSV directement depuis le **NASA Exoplanet Archive** (table `pscomppars`) :

- **Page source du dataset (table interactive NASA `pscomppars`) :** [NASA Exoplanet Archive — Table `PSCompPars`](https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=PSCompPars)
- **Documentation officielle des colonnes :** [API PS Columns (NASA)](https://exoplanetarchive.ipac.caltech.edu/docs/API_PS_columns.html)
- **Fichier CSV du dépôt :** [`data/exoplanets.csv`](data/exoplanets.csv) ([lien direct GitHub](https://github.com/an-Steve/Exoplanet-Studio/blob/main/data/exoplanets.csv))
- **Téléchargement CSV direct (API TAP NASA) :** [NASA Exoplanet Archive — `pscomppars` CSV](https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+pl_name,hostname,sy_snum,sy_pnum,discoverymethod,disc_year,disc_locale,disc_facility,pl_orbper,pl_orbsmax,pl_rade,pl_bmasse,pl_bmassprov,pl_orbeccen,pl_insol,pl_eqt,st_spectype,st_teff,st_rad,st_mass,st_met,st_logg,sy_dist,sy_vmag+from+pscomppars&format=csv)
- **Portail officiel :** [exoplanetarchive.ipac.caltech.edu](https://exoplanetarchive.ipac.caltech.edu/)

```powershell
# (Optionnel) Retélécharger data\exoplanets.csv depuis l'API TAP NASA
Invoke-WebRequest -Uri "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+pl_name,hostname,sy_snum,sy_pnum,discoverymethod,disc_year,disc_locale,disc_facility,pl_orbper,pl_orbsmax,pl_rade,pl_bmasse,pl_bmassprov,pl_orbeccen,pl_insol,pl_eqt,st_spectype,st_teff,st_rad,st_mass,st_met,st_logg,sy_dist,sy_vmag+from+pscomppars&format=csv" -OutFile "data\exoplanets.csv"
```

---

## 1. Conformité technique (Code & Données)

**Données & Corpus (`02_choix_des_donnees.md`) — Conforme ✓**

| Critère | Exigence minimale | Valeur du projet | Statut |
| --- | --- | --- | --- |
| **Lignes du dataset** ([`data/exoplanets.csv`](data/exoplanets.csv)) | $\ge 1\,000$ | **6 473** exoplanètes confirmées | OK ✓ |
| **Colonnes numériques** | $\ge 3$ | **17** colonnes numériques | OK ✓ |
| **Colonnes catégorielles** | $\ge 2$ | **7** colonnes catégorielles | OK ✓ |
| **Corpus documentaire** ([`data/corpus/`](data/corpus/)) | $\ge 20$ pages | **68 pages** (4 sources · indexées dans `chroma_db/`) | OK ✓ |
| **Licence du dataset** | Licence ouverte | **NASA Open Data** (Domaine public) | OK ✓ |
| **Fiche de choix** ([`fiche_choix_donnees.md`](fiche_choix_donnees.md)) | Domaine, sources, 3 questions | Complétée ([version PDF](fiche_choix_donnees.pdf)) | OK ✓ |

---

## Architecture (mermaid)

```mermaid
flowchart TD
    U[Interface Streamlit<br/>src/app.py] --> G[StateGraph LangGraph<br/>InMemorySaver + thread_id]
    G --> MEM[resumer_historique<br/>résumé si > 8 messages]
    MEM --> R{routeur Pydantic<br/>raisonnement + destination}
    R -->|documentation| D[Agent RAG]
    R -->|analyse| A[Agent ReAct d'analyse]
    R -->|visualisation| V[Pipeline DataViz]
    D --> M[(Serveur MCP stdio<br/>src/mcp_server.py)]
    A --> M
    V --> M
    V -->|figures ok| H{valider<br/>interrupt}
    V -->|échec après 3 essais| END([END])
    H -->|ok| EXP[export<br/>Dashboard HTML multi‑figures]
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
| **Pipeline DataViz autonome** | [`src/viz_pipeline.py`](src/viz_pipeline.py) | Appelable seul (`pipeline(df, demande)`). Résumé compact → recommandation JSON (CoT) → code Plotly → exécution isolée (AST + builtins restreints) → réparation (≤ 3 essais) → export HTML multi-figures. |
| **Graphe LangGraph** | [`src/graph.py`](src/graph.py) | `StateGraph` avec checkpointer `InMemorySaver` (`thread_id`), résumé automatique > 8 messages, routeur Pydantic `Route`, agents ReAct bornés (`recursion_limit`) et validation humaine `interrupt` / `Command(resume=...)`. |
| **Interface Streamlit** | [`src/app.py`](src/app.py) | Application multi-pages (Accueil, Assistant IA, Explorateur visuel WebGL, Informations sur le dataset, Archives NASA) avec thèmes sombre/clair et i18n (FR / EN / தமிழ்). |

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
    └── questions_oral_ANTONNELCON_Steve.pdf      Réponses préparées aux questions d'oral (section 7)
```

### Commandes utiles

```powershell
# Vérifier l'installation et la connexion au LLM
python src\check_setup.py

# Ré-indexer le corpus documentaire dans chroma_db/
python src\rag.py

# Générer les traces des 5 scénarios de démonstration (S1 à S5)
python scenarios\run_scenarios.py
```

### Notebook d'exploration (`notebooks/01_exploration_ANTONNELCON_Steve.ipynb`)

Le notebook [`notebooks/01_exploration_ANTONNELCON_Steve.ipynb`](notebooks/01_exploration_ANTONNELCON_Steve.ipynb) est déjà exécuté de haut en bas sans erreur (sorties conservées) et couvre l'exploration, le nettoyage, les 3 graphiques Plotly, les tests des 4 tools MCP (`mcp_exoplanet_server.py`), les 3 questions de l'agent (`agent.py`), la génération de [`assets/dashboard.html`](assets/dashboard.html) (`viz.py`), ainsi que la Partie Bonus (questions multimodales avec images, comparaison LLM et schéma d'architecture).

> **Rappel (choix du kernel) :** si vous relancez `notebooks/01_exploration_ANTONNELCON_Steve.ipynb` dans votre éditeur (VS Code / Jupyter), sélectionnez bien le kernel **`.venv\Scripts\python.exe`** en haut à droite (afin d'éviter l'erreur `No module named 'chromadb'` du Python global) et vérifiez qu'Ollama (`llama3.2`) est lancé.

```powershell
# Ré-exécuter le notebook complet depuis le terminal
.\.venv\Scripts\jupyter.exe nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks\01_exploration_ANTONNELCON_Steve.ipynb
```

## Choix des données (`02_choix_des_donnees.md`)

Le choix complet est détaillé dans [livrables/fiche_choix_donnees.md](livrables/fiche_choix_donnees.md) ([version PDF](livrables/fiche_choix_donnes_Steve.pdf)) :

| Élément | Détail |
| --- | --- |
| **Domaine** | Astronomie — Catalogue des exoplanètes confirmées (*NASA Exoplanet Archive*, table `pscomppars`) |
| **Dataset (`data/exoplanets.csv`)** | **6 473 lignes** ($\ge 1\,000$) · Licence **NASA Open Data** (Domaine public) |
| **Colonnes numériques (17, $\ge 3$)** | `pl_orbper`, `pl_orbsmax`, `pl_rade`, `pl_bmasse`, `pl_orbeccen`, `pl_insol`, `pl_eqt`, `st_teff`, `st_rad`, `st_mass`, `st_met`, `st_logg`, `sy_dist`, `sy_vmag`, `disc_year`, `sy_snum`, `sy_pnum` |
| **Colonnes catégorielles (7, $\ge 2$)** | `discoverymethod`, `disc_locale`, `disc_facility`, `pl_bmassprov`, `st_spectype`, `hostname`, `pl_name` |
| **Complémentarité Dataset ↔ Corpus** | Le corpus documente les unités et définitions exactes de `pscomppars` (`pl_bmassprov`, différences `ps` / `pscomppars`) tout en apportant l'interprétation astrophysique (fossé des rayons de Fulton entre $1{,}5$ et $2{,}0\,R_\oplus$, biais observationnels). |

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

### Modèles IA configurés & stratégie multi-modèles

| Modèle | Taille | Latence locale | Usage recommandé |
| --- | --- | --- | --- |
| **`llama3.2:latest`** *(défaut Ollama)* | 2,0 GB (3B) | Rapide (2–3× plus rapide que 8B) | Usage courant, RAG, analyse MCP & JSON |
| **`qwen2.5:1.5b`** | 986 MB (1.5B) | Ultra-rapide | Démonstrations rapides sur CPU |
| **`llama3.2:1b`** | 1,3 GB (1B) | Ultra-rapide | Questions simples et tests rapides |
| **`gemma4:e2b`** | 4,6 GB | Moyenne | Synthèse documentaire |
| **`qwen3:8b`** | 5,2 GB (8B) | Plus lente | Génération Plotly complexe (`reasoning_effort="none"`) |
| **API OpenAI-compatible** | Cloud | Quasi instantanée (1–3 s) | Démonstration haute performance via `.env` |

### Documentation & livrables

- [Notebook d'exploration, tests MCP & agent](notebooks/01_exploration_ANTONNELCON_Steve.ipynb) — exploration, nettoyage, 3 graphiques Plotly, tests MCP, 3 questions agent, Partie Bonus et génération de [`assets/dashboard.html`](assets/dashboard.html).
- [Réponses aux questions d'oral (PDF)](livrables/questions_oral_ANTONNELCON_Steve.pdf) — réponses détaillées aux 11 questions de la section 7 du cahier des charges.
- [Source des données (`data/SOURCE.md`)](data/SOURCE.md) — URL, date de récupération, licence et dictionnaire des 24 colonnes.
- [Schéma d'architecture (`assets/architecture.png`)](assets/architecture.png) — vue d'ensemble Streamlit → LangGraph → MCP stdio → Données.
- [Fiche de choix des données (MD)](livrables/fiche_choix_donnees.md) · [Version PDF](livrables/fiche_choix_donnes_Steve.pdf) — domaine, sources, justification et 3 questions types.
- [Rapport complet du projet (MD)](livrables/rapport.md) · [Version PDF (18 pages)](livrables/rapport_MiniProjet_ANTONNELCON_Steve.pdf) — cadre, captures d'écran, diagrammes, DataViz, Agentic AI, scénarios agent, piste d'amélioration et annexe.
- [Documentation pédagogique](docs/01_cahier_des_charges.md) — cahier des charges, architecture et grille d'évaluation.

### Galerie des planètes & exoplanètes (issue de l'interface `Archives NASA`)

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

---

## Licence & contacts

Distribué sous licence **MIT** – voir le fichier [LICENSE](LICENSE).

**Auteur** : Steve ANTON NELCON – [GitHub @an‑Steve](https://github.com/an‑Steve)

**Contact** : <antonsteve05@gmail.com>
