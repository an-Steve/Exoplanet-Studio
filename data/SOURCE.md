# Source des données — NASA Exoplanet Archive (`pscomppars`)

- **Nom du jeu de données :** Planetary Systems Composite Parameters (`pscomppars`)
- **URL officielle :** https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=PSCompPars
- **URL de téléchargement direct (API TAP NASA) :**  
  `https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+pl_name,hostname,sy_snum,sy_pnum,discoverymethod,disc_year,disc_locale,disc_facility,pl_orbper,pl_orbsmax,pl_rade,pl_bmasse,pl_bmassprov,pl_orbeccen,pl_insol,pl_eqt,st_spectype,st_teff,st_rad,st_mass,st_met,st_logg,sy_dist,sy_vmag+from+pscomppars&format=csv`
- **Documentation officielle des colonnes :** https://exoplanetarchive.ipac.caltech.edu/docs/API_PS_columns.html
- **Date de récupération :** 2026-11-23
- **Licence :** Domaine public — NASA Open Data (US Government Work, Caltech / IPAC)
- **Dimensions :** 6 473 lignes × 24 colonnes (aucune donnée personnelle ni identifiante)

## Description des 24 colonnes

| Colonne | Type | Unité / Description |
|---|---|---|
| `pl_name` | Texte | Nom officiel de l'exoplanète confirmée |
| `hostname` | Texte | Nom de l'étoile hôte |
| `sy_snum` | Entier | Nombre d'étoiles dans le système |
| `sy_pnum` | Entier | Nombre de planètes confirmées dans le système |
| `discoverymethod` | Texte | Méthode de découverte (`Transit`, `Radial Velocity`, `Microlensing`, `Imaging`, etc.) |
| `disc_year` | Entier | Année de publication de la découverte |
| `disc_locale` | Texte | Lieu de détection (`Space`, `Ground`, `Multiple Locales`) |
| `disc_facility` | Texte | Observatoire ou télescope de découverte (Kepler, TESS, K2, etc.) |
| `pl_orbper` | Flottant | Période orbitale (jours) |
| `pl_orbsmax` | Flottant | Demi-grand axe orbital (UA) |
| `pl_rade` | Flottant | Rayon planétaire ($R_\oplus$, rayons terrestres) |
| `pl_bmasse` | Flottant | Masse ou masse minimale planétaire ($M_\oplus$, masses terrestres) |
| `pl_bmassprov` | Texte | Provenance de la masse (`Mass`, `Msini`, `M-R relationship`, `Msin(i)/sin(i)`) |
| `pl_orbeccen` | Flottant | Excentricité orbitale |
| `pl_insol` | Flottant | Flux d'insolation reçu ($S_\oplus$, flux terrestre) |
| `pl_eqt` | Flottant | Température d'équilibre (K) |
| `st_spectype` | Texte | Type spectral de l'étoile hôte |
| `st_teff` | Flottant | Température effective stellaire (K) |
| `st_rad` | Flottant | Rayon stellaire ($R_\odot$) |
| `st_mass` | Flottant | Masse stellaire ($M_\odot$) |
| `st_met` | Flottant | Métallicité stellaire `[Fe/H]` (dex) |
| `st_logg` | Flottant | Gravité de surface stellaire ($\log g$) |
| `sy_dist` | Flottant | Distance du système au Soleil (parsecs, pc) |
| `sy_vmag` | Flottant | Magnitude apparente dans la bande V |
