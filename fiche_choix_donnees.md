# Fiche de choix des données

**Nom :** ANTON NELCON Steve  
**Domaine :** Astronomie — Catalogue des exoplanètes confirmées (NASA Exoplanet Archive)

## Dataset

| | |
| --- | --- |
| Lien | [NASA Exoplanet Archive — Table `pscomppars`](https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+pl_name,hostname,sy_snum,sy_pnum,discoverymethod,disc_year,disc_locale,disc_facility,pl_orbper,pl_orbsmax,pl_rade,pl_bmasse,pl_bmassprov,pl_orbeccen,pl_insol,pl_eqt,st_spectype,st_teff,st_rad,st_mass,st_met,st_logg,sy_dist,sy_vmag+from+pscomppars&format=csv) (`data/exoplanets.csv`) |
| Licence | Domaine public — NASA Open Data (US Government Work, Caltech / IPAC) |
| Nombre de lignes | **6 473** exoplanètes confirmées (24 colonnes) |
| Colonnes numériques (17, ≥ 3) | `pl_orbper` (période orbitale, j), `pl_orbsmax` (demi-grand axe, UA), `pl_rade` (rayon, $R_\oplus$), `pl_bmasse` (masse, $M_\oplus$), `pl_orbeccen` (excentricité), `pl_insol` (insolation, $S_\oplus$), `pl_eqt` (température d'équilibre, K), `st_teff` (température stellaire, K), `st_rad`, `st_mass`, `st_met`, `st_logg`, `sy_dist` (distance, pc), `sy_vmag`, `disc_year`, `sy_snum`, `sy_pnum` |
| Colonnes catégorielles (7, ≥ 2) | `discoverymethod` (Transit, Radial Velocity, Microlensing, Imaging…), `disc_locale` (Space, Ground), `disc_facility` (Kepler, TESS, K2, La Silla…), `pl_bmassprov` (Mass, Msini, M-R relationship), `st_spectype`, `hostname`, `pl_name` |

## Corpus documentaire

| Document | Lien | Pages |
| --- | --- | --- |
| `01_dictionnaire_nasa_exoplanets.txt` — Dictionnaire officiel des colonnes `pscomppars` et biais observationnels (extrait de la doc NASA) | [API PS Columns (NASA)](https://exoplanetarchive.ipac.caltech.edu/docs/API_PS_columns.html) | 5 |
| `02_akeson_2013_nasa_exoplanet_archive.pdf` — Akeson et al. (2013), *The NASA Exoplanet Archive: Data and Tools for Exoplanet Research* | [arXiv:1307.2944](https://arxiv.org/abs/1307.2944) | 23 |
| `03_fulton_2017_radius_gap.pdf` — Fulton et al. (2017), *The California-Kepler Survey. III. A Gap in the Radius Distribution of Small Planets* | [arXiv:1703.10375](https://arxiv.org/abs/1703.10375) | 22 |
| `04_christiansen_2025_nasa_exoplanet_archive.pdf` — Christiansen et al. (2025), *The NASA Exoplanet Archive and ExoFOP: Data, Tools, and Usage* | [arXiv:2506.03299](https://arxiv.org/abs/2506.03299) | 18 |
| **Total** | | **68 pages (≥ 20)** |

**En quoi le corpus aide à comprendre ou interpréter le dataset (2 lignes) :**  
Le corpus documente la signification physique et les unités exactes de chaque colonne de la table `pscomppars` (notamment la provenance de la masse `pl_bmassprov` et les différences entre `ps` et `pscomppars`) tout en apportant l'interprétation astrophysique des structures visibles dans le dataset (fossé des rayons de Fulton entre $1{,}5$ et $2{,}0\,R_\oplus$, biais observationnels des méthodes Transit, Vitesses Radiales et Microlentille).

## Trois exemples de questions

| Branche | Question |
| --- | --- |
| Documentation | « Que signifie la colonne `pl_bmassprov` et pourquoi faut-il y prêter attention lors d'une analyse masse-rayon ? Qu'est-ce que le fossé des rayons (Radius Valley) ? Cite tes sources. » |
| Analyse | « Quelle méthode de découverte a détecté le plus d'exoplanètes, quel est le rayon moyen (`pl_rade`) par méthode et combien d'exoplanètes ont un rayon inférieur à 2 rayons terrestres ? » |
| Visualisation | « Fais un dashboard en 3 graphiques qui résume les découvertes d'exoplanètes : évolution annuelle, répartition des méthodes et relation période orbitale – rayon planétaire. » |

---
*Validation de l'enseignant :* ☐ validé · ☐ à revoir — commentaire :
