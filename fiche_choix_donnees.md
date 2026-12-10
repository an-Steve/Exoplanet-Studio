# Fiche de choix des données — Analyste de données augmenté

**Étudiant :** ANTON NELCON Steve  
**Formation :** Master 2 I2A · Université Paris 8  
**Domaine :** Astronomie — Catalogue des exoplanètes confirmées (*NASA Exoplanet Archive*)  
**Dépôt GitHub :** [github.com/an-Steve/Exoplanet-Studio](https://github.com/an-Steve/Exoplanet-Studio)  
**Version PDF :** [`fiche_choix_donnees.pdf`](fiche_choix_donnees.pdf)

---

## 1. Synthèse de conformité (`02_choix_des_donnees.md`)

| Critère | Exigence minimale | Valeur du projet | Statut |
| --- | --- | --- | --- |
| **Lignes du dataset** (`data/exoplanets.csv`) | $\ge 1\,000$ lignes | **6 473** exoplanètes confirmées | Conforme ✓ |
| **Colonnes numériques** | $\ge 3$ colonnes | **17** colonnes numériques | Conforme ✓ |
| **Colonnes catégorielles** | $\ge 2$ colonnes | **7** colonnes catégorielles | Conforme ✓ |
| **Licence du dataset** | Licence ouverte | **NASA Open Data** (Domaine public) | Conforme ✓ |
| **Corpus documentaire** (`data/corpus/`) | $\ge 20$ pages | **68 pages** (4 sources indexées dans `chroma_db/`) | Conforme ✓ |

---

## 2. Dataset tabulaire (`data/exoplanets.csv`)

| Information | Détail & Lien |
| --- | --- |
| **Page source officielle (table `pscomppars`)** | [NASA Exoplanet Archive — Table interactive `PSCompPars`](https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=PSCompPars) |
| **Documentation officielle des colonnes** | [NASA API PS Columns](https://exoplanetarchive.ipac.caltech.edu/docs/API_PS_columns.html) |
| **Téléchargement CSV direct (API TAP NASA)** | [Requête TAP CSV `pscomppars`](https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+pl_name,hostname,sy_snum,sy_pnum,discoverymethod,disc_year,disc_locale,disc_facility,pl_orbper,pl_orbsmax,pl_rade,pl_bmasse,pl_bmassprov,pl_orbeccen,pl_insol,pl_eqt,st_spectype,st_teff,st_rad,st_mass,st_met,st_logg,sy_dist,sy_vmag+from+pscomppars&format=csv) |
| **Fichier CSV dans le dépôt GitHub** | [`data/exoplanets.csv`](https://github.com/an-Steve/Exoplanet-Studio/blob/main/data/exoplanets.csv) |
| **Portail NASA** | [exoplanetarchive.ipac.caltech.edu](https://exoplanetarchive.ipac.caltech.edu/) |
| **Licence** | Domaine public — NASA Open Data (US Government Work, Caltech / IPAC) |
| **Dimensions** | **6 473 lignes × 24 colonnes** |
| **Colonnes numériques (17)** | `pl_orbper` (période orbitale, j), `pl_orbsmax` (demi-grand axe, UA), `pl_rade` (rayon, $R_\oplus$), `pl_bmasse` (masse, $M_\oplus$), `pl_orbeccen` (excentricité), `pl_insol` (insolation, $S_\oplus$), `pl_eqt` (température d'équilibre, K), `st_teff` ($T_\text{eff}$ stellaire, K), `st_rad` ($R_\odot$), `st_mass` ($M_\odot$), `st_met` (dex), `st_logg` ($\log g$), `sy_dist` (pc), `sy_vmag` (mag V), `disc_year`, `sy_snum`, `sy_pnum` |
| **Colonnes catégorielles (7)** | `discoverymethod` (Transit, Radial Velocity, Microlensing, Imaging…), `disc_locale` (Space, Ground), `disc_facility` (Kepler, TESS, K2, La Silla…), `pl_bmassprov` (Mass, Msini, M-R relationship), `st_spectype`, `hostname`, `pl_name` |

![Aperçu du dataset dans Exoplanet Studio](docs/images/about-dataset.png)

---

## 3. Corpus documentaire RAG (`data/corpus/` · 68 pages)

Le corpus complet est disponible dans [`data/corpus/`](https://github.com/an-Steve/Exoplanet-Studio/tree/main/data/corpus) et indexé dans `chroma_db/` (324 morceaux, `TAILLE = 900`, `RECOUVREMENT = 180`).

| Document | Référence & Lien | Pages |
| --- | --- | --- |
| `01_dictionnaire_nasa_exoplanets.txt` — Dictionnaire officiel des colonnes `pscomppars` et biais observationnels | [API PS Columns (NASA)](https://exoplanetarchive.ipac.caltech.edu/docs/API_PS_columns.html) | 5 |
| `02_akeson_2013_nasa_exoplanet_archive.pdf` — Akeson et al. (2013), *The NASA Exoplanet Archive: Data and Tools for Exoplanet Research* | [arXiv:1307.2944](https://arxiv.org/abs/1307.2944) | 23 |
| `03_fulton_2017_radius_gap.pdf` — Fulton et al. (2017), *The California-Kepler Survey. III. A Gap in the Radius Distribution of Small Planets* | [arXiv:1703.10375](https://arxiv.org/abs/1703.10375) | 22 |
| `04_christiansen_2025_nasa_exoplanet_archive.pdf` — Christiansen et al. (2025), *The NASA Exoplanet Archive and ExoFOP: Data, Tools, and Usage* | [arXiv:2506.03299](https://arxiv.org/abs/2506.03299) | 18 |
| **Total** | | **68 pages** |

### Complémentarité entre le dataset et le corpus

Le corpus documente la signification physique et les unités exactes de chaque colonne de la table `pscomppars` (notamment la provenance de la masse `pl_bmassprov` et les différences entre `ps` et `pscomppars`), tout en apportant l'interprétation astrophysique des structures observées dans le dataset (fossé des rayons de Fulton entre $1{,}5$ et $2{,}0\,R_\oplus$, biais observationnels des méthodes Transit, Vitesses Radiales et Microlentille).

---

## 4. Trois exemples de questions (mobilisant les deux sources)

| Branche | Question | Composants / Outils MCP mobilisés |
| --- | --- | --- |
| **Documentation** | « Que signifie la colonne `pl_bmassprov` et pourquoi faut-il y prêter attention lors d'une analyse masse-rayon ? Qu'est-ce que le fossé des rayons (*Radius Valley*) ? Cite tes sources. » | Agent RAG + outil MCP `chercher_documentation` → citations `(fichier, page)` |
| **Analyse** | « Quelle méthode de découverte a détecté le plus d'exoplanètes, quel est le rayon moyen (`pl_rade`) par méthode et combien d'exoplanètes ont un rayon inférieur à 2 rayons terrestres ? » | Agent ReAct + outils MCP `resumer_dataset`, `statistiques`, `filtrer_et_compter` |
| **Visualisation** | « Fais un dashboard en 3 graphiques qui résume les découvertes d'exoplanètes : évolution annuelle, répartition des méthodes et relation période orbitale – rayon planétaire. » | Outil MCP `resumer_dataset` + `src/viz_pipeline.py` (CoT JSON, code Plotly isolé, `interrupt`, export HTML) |

---
*Validation de l'enseignant :* ☐ validé · ☐ à revoir — commentaire :
