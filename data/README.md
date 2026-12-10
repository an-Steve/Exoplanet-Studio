# Données — Astronomie (NASA Exoplanet Archive)

- **Dataset tabulaire** : `data/exoplanets.csv` — table `pscomppars` (*Planetary Systems Composite Parameters*) du [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/) (Caltech / IPAC, domaine public NASA).
  - Téléchargement reproductible via l'API TAP publique :
    `https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+pl_name,hostname,sy_snum,sy_pnum,discoverymethod,disc_year,disc_locale,disc_facility,pl_orbper,pl_orbsmax,pl_rade,pl_bmasse,pl_bmassprov,pl_orbeccen,pl_insol,pl_eqt,st_spectype,st_teff,st_rad,st_mass,st_met,st_logg,sy_dist,sy_vmag+from+pscomppars&format=csv`
- **Corpus documentaire** (`data/corpus/`) :
  1. `01_dictionnaire_nasa_exoplanets.txt` — Dictionnaire des colonnes et définitions astrophysiques extrait de la documentation officielle [NASA Exoplanet Archive API PS Columns](https://exoplanetarchive.ipac.caltech.edu/docs/API_PS_columns.html) (français/anglais).
  2. `02_akeson_2013_nasa_exoplanet_archive.pdf` — Akeson et al. (2013), *The NASA Exoplanet Archive: Data and Tools for Exoplanet Research*, PASP / arXiv:1307.2944.
  3. `03_fulton_2017_radius_gap.pdf` — Fulton et al. (2017), *The California-Kepler Survey. III. A Gap in the Radius Distribution of Small Planets*, AJ / arXiv:1703.10375.
  4. `04_christiansen_2025_nasa_exoplanet_archive.pdf` — Christiansen et al. (2025), *The NASA Exoplanet Archive and Exoplanet Follow-up Observing Program: Data, Tools, and Usage*, arXiv:2506.03299.
- La base vectorielle (`chroma_db/`) est générée localement par `python src/rag.py` et ignorée par Git.
