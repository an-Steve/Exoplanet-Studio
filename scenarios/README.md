# Scénarios de démonstration (S1 à S5)

Ce dossier regroupe le script reproductible permettant d'exécuter de bout en bout les **5 scénarios de démonstration** d'**Exoplanet Studio** (branches LangGraph, outils MCP, pipeline DataViz et validation humaine) et d'en archiver les traces.

## Contenu du dossier

| Fichier | Rôle |
| --- | --- |
| `run_scenarios.py` | Script asynchrone qui exécute les scénarios S1 à S5 et vérifie la robustesse/sécurité du pipeline. |
| `scenarios.md` *(généré)* | Traces complètes produites par `run_scenarios.py` (routage Pydantic, appels d'outils MCP, réponses finales). |
| `S3_dashboard.html` *(généré)* | Dashboard Plotly multi-figures autonome exporté lors du scénario S3. |

## Les 5 scénarios couverts

| Scénario | Branche / Composant | Objectif vérifié |
| --- | --- | --- |
| **S1** | **Documentation (RAG + MCP)** | Routage vers `documentation`, appel à `chercher_documentation` sur le corpus de 68 pages (`pl_bmassprov` et biais masse–rayon) et réponse avec citations `(fichier, page)`. |
| **S2** | **Analyse chiffrée (Agent ReAct + MCP)** | Routage vers `analyse`, appel aux outils MCP (`resumer_dataset`, `statistiques`, `filtrer_et_compter`) et vérification indépendante des chiffres calculés. |
| **S3** | **Dashboard jusqu'à l'export (DataViz)** | Routage vers `visualisation`, recommandation JSON *chain-of-thought*, génération de code Plotly, exécution isolée et export HTML multi-figures (`S3_dashboard.html`). |
| **S4** | **Boucle de réparation (DataViz)** | Injection d'une erreur d'exécution, réinjection du traceback au LLM et correction automatique dans la limite de 3 essais. |
| **S5** | **Validation humaine (HITL)** | Pause sur `interrupt()`, reprise avec une remarque utilisateur via `Command(resume=...)`, régénération des figures puis validation finale. |

## Prérequis et exécution

1. Activer l'environnement virtuel `.venv` et vérifier que `data/exoplanets.csv` et l'index vectoriel `chroma_db/` sont présents (`python src/rag.py` si besoin).
2. Disposer d'un LLM actif configuré dans `.env` (par défaut Ollama local sur `http://localhost:11434/v1` avec `llama3.2:latest`).
3. Lancer l'exécution complète :

```powershell
.\.venv\Scripts\python.exe scenarios\run_scenarios.py
```

Les fichiers `scenarios/scenarios.md` et `scenarios/S3_dashboard.html` sont alors créés ou mis à jour automatiquement avec les traces de l'exécution.
