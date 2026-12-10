# Exoplanet Studio – Analyse de données exoplanètes augmentée

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Multipage-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Agentic%20AI-1C3C3C)](https://www.langchain.com/langgraph)
[![MCP](https://img.shields.io/badge/MCP-stdio%20Server-0F172A)](https://modelcontextprotocol.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Exoplanet Studio** est une plateforme interactive d’exploration et d’analyse augmentée par IA du catalogue NASA Exoplanet Archive (≈ 6 500 exoplanètes).  Elle combine :
- un **assistant IA** (LangGraph + MCP) qui comprend la demande, propose un tableau de bord et génère les graphiques ;
- un **explorateur visuel** avec 12 types de visualisations WebGL, filtres synchronisés, export PNG/SVG/HTML ;
- une **médiathèque d’archives NASA** (images, vidéos, métadonnées) ;
- un design sombre/clair respectant WCAG 2.1 (contraste ≥ 4.5 : 1).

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
Copy-Item .env.example .env
# Modifier .env  LLM_BASE_URL, LLM_MODEL, etc.

# 5 Lancer les tests (tout doit passer)
python tests\test_projet.py

# 6 Démarrer lapplication
streamlit run src\app.py
```

Ouvrez votre navigateur sur `http://localhost:8509` (ou le port affiché).  Le thème sombre est activé par défaut; utilisez le sélecteur davatars en hautàdroite pour passer au clair.

---

## 1. Conformité technique (Code & Données)

* **Données & Corpus (`02_choix_des_donnees.md`) — Conforme**
  * Dataset `data/exoplanets.csv` : **6 473 lignes** ($\ge 1\,000$), **17 colonnes numériques** ($\ge 3$), **7 catégorielles** ($\ge 2$), licence **NASA Open Data**.
  * Corpus (`data/corpus/`) : **68 pages** ($\ge 20$), indexées dans `chroma_db/`.
  * `fiche_choix_donnees.md` complétée avec le domaine, les sources et 3 exemples de questions.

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

---

## Contribuer

1. Fork du dépôt.
2. Créez une branche `feature/…`.
3. Assurez‑vous que tous les tests passent :`python tests\test_projet.py`.
4. Ouvrez une Pull Request décrivant le changement.

---

## Licence & contacts

Distribué sous licence **MIT** – voir le fichier [LICENSE](LICENSE).

**Auteur** : Steve ANTON NELCON – [GitHub @an‑Steve](https://github.com/an‑Steve)

**Contact** : <steve@example.com>
