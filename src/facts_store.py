"""Base de fiches de faits vérifiés (NASA / ESA) pour les sujets astronomiques courants hors corpus exoplanètes.

Objectif :
- Empêcher les hallucinations chiffrées (ex. Mars annoncée 3e planète ou période de 1,88 jours).
- Fournir des valeurs numériques vérifiées directement réutilisables dans les diagrammes Mermaid,
  les graphiques JSON Chart.js et les tableaux comparatifs Markdown.
- Identifier les sujets du Système solaire afin que le filtre RAG écarte les passages hors sujet
  (exoplanètes, pulsars, transits) lorsque la question porte uniquement sur une planète du Système solaire.
"""
from __future__ import annotations

import json
import re
from typing import Any

# Mots-clés indiquant que la question porte explicitement sur le corpus exoplanètes / NASA Exoplanet Archive
_EXOPLANET_CORPUS_RE = re.compile(
    r"\b("
    r"exoplan[eè]t\w*|pscomppars|nasa\s+exoplanet|exofop|akeson|fulton|christiansen|"
    r"radius\s+(?:gap|valley)|foss[eé]\s+des\s+rayons|vall[eé]e\s+des\s+rayons|"
    r"transit\w*|radial\s+velocit\w*|vitesses?\s+radiales?|microlentille\w*|microlensing|"
    r"pulsar\w*|kepler|tess|trappist|proxima|51\s*peg|hd\s*189|55\s*cnc|"
    r"pl_[a-z0-9_]+|st_[a-z0-9_]+|sy_[a-z0-9_]+|disc_[a-z0-9_]+|discoverymethod"
    r")\b",
    re.IGNORECASE,
)

# Fiches de faits vérifiés (sources : NASA, ESA, Wikipédia)
FACT_SHEETS: list[dict[str, Any]] = [
    {
        "id": "eclipse",
        "title": "Les éclipses (solaires et lunaires)",
        "patterns": [
            r"\b[eé]clipses?\b",
            r"\beclipses?\b",
            r"\bumbre\b",
            r"\bumbra\b",
            r"\bp[eé]nombre\b",
        ],
        "chunk_keywords": ("eclipse", "éclipse", "umbra", "penumbra", "ombre", "pénombre"),
        "image_queries": [
            "total solar eclipse corona NASA",
            "éclipse totale de Soleil couronne",
            "total lunar eclipse moon",
        ],
        "diagram_queries": [
            "solar lunar eclipse geometry diagram umbra penumbra",
            "diagramme éclipse solaire lunaire ombre pénombre",
            "Geometry of a Solar Eclipse diagram",
        ],
        "facts": [
            "Une éclipse astronomique se produit lorsqu'un astre passe dans l'ombre d'un autre ou masque temporairement une source lumineuse depuis le point de vue d'un observateur.",
            "Éclipse solaire : elle survient lorsque la Lune s'interpose entre le Soleil et la Terre, uniquement en phase de nouvelle lune. La Lune projette son ombre sur une bande étroite de la surface terrestre.",
            "Types d'éclipses solaires : totale (le disque lunaire masque entièrement le Soleil, révélant la couronne solaire), partielle (seule une partie du Soleil est masquée) et annulaire (la Lune, plus éloignée sur son orbite, laisse apparaître un anneau lumineux autour de sa silhouette).",
            "Éclipse lunaire : elle survient lorsque la Terre s'interpose entre le Soleil et la Lune, uniquement en phase de pleine lune. La Lune traverse alors le cône d'ombre projeté par la Terre.",
            "Types d'éclipses lunaires : totale (la Lune entre entièrement dans l'ombre terrestre et prend souvent une teinte rougeâtre due à la réfraction atmosphérique), partielle (une partie seulement entre dans l'ombre) et par la pénombre (l'assombrissement est très subtil).",
            "Ombre et pénombre : l'ombre (umbra) est la région centrale où la lumière directe du Soleil est totalement bloquée ; la pénombre (penumbra) est la zone périphérique où le Soleil n'est que partiellement masqué.",
            "Fréquence : il n'y a pas d'éclipse à chaque lunaison car l'orbite de la Lune est inclinée d'environ 5,1° par rapport au plan de l'orbite terrestre (écliptique). On observe généralement 4 à 7 éclipses (solaires et lunaires confondues) par an.",
        ],
        "reference_prose": (
            "Une **éclipse** est un phénomène astronomique qui se produit lorsque le Soleil, la Terre et la Lune "
            "s'alignent presque parfaitement, plongeant un astre dans l'ombre d'un autre ou masquant temporairement "
            "la lumière solaire [1]. On distingue deux grandes familles :\n\n"
            "- **Éclipse solaire (nouvelle lune)** : la Lune s'interpose entre le Soleil et la Terre et projette "
            "son ombre sur une zone limitée du globe [1]. Elle peut être **totale** (le Soleil est entièrement masqué "
            "et sa couronne devient visible), **partielle** (occultation incomplète) ou **annulaire** (la Lune, plus "
            "éloignée, laisse apparaître un anneau lumineux) [1][2].\n"
            "- **Éclipse lunaire (pleine lune)** : la Terre s'interpose entre le Soleil et la Lune, qui traverse "
            "l'ombre terrestre [1]. Elle peut être **totale** (la Lune prend souvent une teinte cuivrée due à la "
            "diffusion de la lumière solaire par l'atmosphère terrestre), **partielle** ou **par la pénombre** [2][3].\n"
            "- **Ombre et pénombre** : l'**ombre** (*umbra*) correspond à la zone d'occultation totale, tandis que "
            "la **pénombre** (*penumbra*) désigne la zone périphérique où le Soleil n'est que partiellement masqué [1][3]. "
            "L'orbite lunaire étant inclinée d'environ **5,1°** sur le plan de l'écliptique, cet alignement ne se "
            "produit pas chaque mois [3]."
        ),
        "verified_visuals": {
            "primary_mermaid": (
                "Ce schéma compare l'alignement des astres et les zones d'ombre et de pénombre lors d'une éclipse solaire et d'une éclipse lunaire :\n\n"
                "```mermaid\n"
                "flowchart LR\n"
                '  subgraph SOL["Éclipse solaire (Nouvelle Lune)"]\n'
                '    S1(("Soleil")) --> L1["Lune"] --> O1["Ombre / Pénombre"] --> T1["Terre (totale, partielle, annulaire)"]\n'
                "  end\n"
                '  subgraph LUN["Éclipse lunaire (Pleine Lune)"]\n'
                '    S2(("Soleil")) --> T2["Terre"] --> O2["Cône d\'ombre / Pénombre"] --> L2["Lune (totale, partielle, pénombre)"]\n'
                "  end\n"
                "  style S1 fill:#f59e0b,stroke:#d97706,color:#0f172a\n"
                "  style S2 fill:#f59e0b,stroke:#d97706,color:#0f172a\n"
                "  style T1 fill:#0284c7,stroke:#38bdf8,color:#ffffff\n"
                "  style T2 fill:#0284c7,stroke:#38bdf8,color:#ffffff\n"
                "```\n"
                "*Légende : Géométrie comparée d'une éclipse solaire (Lune entre Soleil et Terre, nouvelle lune) et d'une éclipse lunaire (Terre entre Soleil et Lune, pleine lune), avec les zones d'ombre et de pénombre [1][2].*"
            ),
        },
        "sources": [
            {
                "label": "NASA Science — Eclipses",
                "url": "https://science.nasa.gov/eclipses/",
            },
            {
                "label": "ESA — Solar and lunar eclipses",
                "url": "https://www.esa.int/Science_Exploration/Space_Science/Eclipses",
            },
            {
                "label": "Wikipédia (FR) — Éclipse",
                "url": "https://fr.wikipedia.org/wiki/%C3%89clipse",
            },
        ],
        "default_followups": [
            "Pourquoi la Lune devient-elle rouge lors d'une éclipse totale ?",
            "Quelle différence entre éclipse totale et éclipse annulaire ?",
            "Pourquoi n'y a-t-il pas d'éclipse à chaque pleine lune ?",
        ],
    },
    {
        "id": "mars",
        "title": "Mars (4ᵉ planète du Système solaire)",
        "patterns": [
            r"\bmars\b",
            r"\bmartien(?:ne)?s?\b",
            r"\bplan[eè]te\s+rouge\b",
            r"\bred\s+planet\b",
            r"\bphobos\b",
            r"\bd[eé]imos\b",
            r"\bolympus\s+mons\b",
            r"\bperseverance\b",
        ],
        "chunk_keywords": ("mars", "martian", "martien", "phobos", "deimos", "déimos"),
        "image_queries": [
            "Planet Mars Hubble NASA",
            "Planète Mars vue espace",
            "Mars globe Valles Marineris",
        ],
        "diagram_queries": [
            "Mars internal structure diagram crust mantle core",
            "structure interne Mars schéma croûte manteau noyau",
            "Solar system planets order Mars diagram",
        ],
        "facts": [
            "Position dans le Système solaire : 4ᵉ planète à partir du Soleil (ordre : Soleil → Mercure → Vénus → Terre → Mars → Jupiter → Saturne → Uranus → Neptune).",
            "Type : planète tellurique (rocheuse), surnommée la « planète rouge » (oxyde de fer en surface).",
            "Demi-grand axe (distance moyenne AU SOLEIL, et non à la Terre) : 1,524 UA (~227,9 millions de km du Soleil).",
            "Période orbitale (année martienne) : 687 jours terrestres, soit 1,88 an terrestre (NE JAMAIS confondre avec 1,88 jours).",
            "Excentricité orbitale : 0,093 (l'une des plus élevées parmi les planètes majeures).",
            "Durée du jour martien (1 sol) : 24 h 37 min (24,62 h), très proche du jour terrestre (23 h 56 min sidéral / 24 h solaire).",
            "Masse : 0,107 M⊕ (6,417 × 10²³ kg, soit ~10,7 % de la masse de la Terre).",
            "Rayon moyen : 3 389,5 km (0,532 R⊕, environ la moitié de celui de la Terre).",
            "Gravité en surface : 3,71 m/s² (environ 38 % de la gravité terrestre de 9,81 m/s²).",
            "Température moyenne en surface : -63 °C (extrêmes d'environ -140 °C aux pôles en hiver jusqu'à +20 °C à l'équateur en été).",
            "Atmosphère : très ténue (~0,006 bar, < 1 % de la pression terrestre), composée à ~95 % de CO₂, ~2,6 % d'azote (N₂) et ~1,9 % d'argon (Ar).",
            "Satellites naturels : 2 petites lunes irrégulières, Phobos et Déimos.",
            "Structure interne (mesurée notamment par la mission NASA InSight) : croûte basaltique (24 à 72 km d'épaisseur), manteau silicaté (~1 500 à 1 800 km), noyau liquide riche en fer, nickel et éléments légers comme le soufre (~1 830 km de rayon).",
            "Reliefs remarquables : Olympus Mons (~21,9 km d'altitude, plus grand volcan du Système solaire) et Valles Marineris (~4 000 km de long).",
            "Missions historiques et en cours : Mariner 4 (1965, premier survol), Viking 1 & 2 (1976, premiers atterrisseurs), Mars Pathfinder / Sojourner (1997), Mars Express (ESA, depuis 2003, actif), MRO (NASA, depuis 2006, actif), Curiosity (NASA, depuis 2012, actif), MAVEN (NASA, depuis 2014, actif), ExoMars TGO (ESA, depuis 2016, actif), InSight (NASA, 2018–2022), Perseverance (NASA, depuis 2021, actif, accompagné d'Ingenuity 2021–2024), Tianwen-1 / Zhurong (CNSA, 2021).",
        ],
        "comparison_earth": {
            "gravite_m_s2": {"Mars": 3.71, "Terre": 9.81},
            "periode_orbitale_jours": {"Mars": 687, "Terre": 365.25},
            "duree_jour_heures": {"Mars": 24.62, "Terre": 24.0},
            "temperature_moyenne_C": {"Mars": -63, "Terre": 15},
            "distance_soleil_UA": {"Mars": 1.524, "Terre": 1.0},
            "masse_M_terre": {"Mars": 0.107, "Terre": 1.0},
        },
        "sources": [
            {
                "label": "NASA Mars Fact Sheet (NSSDC)",
                "url": "https://nssdc.gsfc.nasa.gov/planetary/factsheet/marsfact.html",
            },
            {
                "label": "NASA Science — Mars Overview",
                "url": "https://science.nasa.gov/mars/",
            },
            {
                "label": "ESA — Mars Express",
                "url": "https://www.esa.int/Science_Exploration/Space_Science/Mars_Express",
            },
        ],
        "verified_visuals": {
            "position_mermaid": (
                "Voici la place de **Mars** (4ᵉ planète) dans l'ordre du Système solaire interne et moyen :\n\n"
                "```mermaid\n"
                "flowchart LR\n"
                '  S(("Soleil")) --> Me["1. Mercure"] --> V["2. Vénus"] --> T["3. Terre"] --> Ma["4. Mars"] --> J["5. Jupiter"]\n'
                "  style Ma fill:#e05a3a,stroke:#b83b1e,stroke-width:2px,color:#ffffff\n"
                "```\n"
                "*Légende : Mars est la 4ᵉ planète à partir du Soleil, à 1,524 UA entre la Terre et Jupiter [1].*"
            ),
            "comparison_chart": (
                "Pour comparer ses paramètres physiques à ceux de la Terre, voici un graphique basé sur les mesures NASA :\n\n"
                "```chart\n"
                '{"type":"bar","title":"Mars vs Terre : gravité, année et température moyenne","labels":["Gravité (m/s²)","Année (centaines de jours)","Température moyenne (°C)"],"datasets":[{"label":"Mars","data":[3.71,6.87,-63]},{"label":"Terre","data":[9.81,3.65,15]}],"unit":"valeurs NASA","source":"NASA Mars Fact Sheet (NSSDC) [1]"}\n'
                "```\n"
                "*Légende : Gravité de 3,71 m/s² (vs 9,81 m/s²), année de 687 jours (6,87 × 100 j vs 365,25 j) et température moyenne de -63 °C (vs +15 °C) [1].*\n\n"
                "| Paramètre | Mars | Terre |\n"
                "| --- | --- | --- |\n"
                "| Rang depuis le Soleil | **4ᵉ planète** | 3ᵉ planète |\n"
                "| Distance moyenne au Soleil | **1,524 UA** (~227,9 M km) | 1,000 UA (~149,6 M km) |\n"
                "| Période orbitale | **687 jours** (1,88 an) | 365,25 jours (1 an) |\n"
                "| Durée du jour | **24 h 37 min** (1 sol) | 24 h 00 min |\n"
                "| Masse | **0,107 M⊕** | 1,00 M⊕ |\n"
                "| Gravité en surface | **3,71 m/s²** | 9,81 m/s² |\n"
                "| Excentricité orbitale | **0,093** | 0,017 |\n"
                "| Atmosphère | **~95 % CO₂** (0,006 bar) | ~78 % N₂, 21 % O₂ |\n"
                "| Lunes naturelles | **2** (Phobos et Déimos) | 1 (la Lune) |"
            ),
            "structure_mermaid": (
                "Les mesures sismiques d'InSight et les missions récentes permettent de résumer la **structure interne en coupe** de Mars :\n\n"
                "```mermaid\n"
                "flowchart TB\n"
                '  subgraph C["Croûte basaltique (24 à 72 km)"]\n'
                '    subgraph M["Manteau silicaté (~1 500 à 1 800 km)"]\n'
                '      N["Noyau liquide Fer-Nickel-Soufre (rayon ~1 830 km)"]\n'
                "    end\n"
                "  end\n"
                "  style C fill:#9a3412,stroke:#ea580c,color:#fff\n"
                "  style M fill:#c2410c,stroke:#fb923c,color:#fff\n"
                "  style N fill:#f59e0b,stroke:#fde047,color:#0f172a\n"
                "```\n"
                "*Légende : Coupe schématique des trois enveloppes internes de Mars (croûte, manteau, noyau liquide), explorées notamment par InSight, Curiosity et Perseverance [2][3].*"
            ),
        },
        "default_followups": [
            "Pourquoi Mars a-t-elle perdu son atmosphère et son eau liquide ?",
            "Que recherche le rover Perseverance dans le cratère Jezero ?",
            "Quelles sont les particularités de Phobos et Déimos ?",
        ],
    },
    {
        "id": "terre",
        "title": "La Terre (3ᵉ planète du Système solaire)",
        "patterns": [r"\bplan[eè]te\s+terre\b", r"\bplanet\s+earth\b"],
        "chunk_keywords": ("earth", "terre"),
        "facts": [
            "Position dans le Système solaire : 3ᵉ planète à partir du Soleil.",
            "Demi-grand axe : 1,000 UA (~149,6 millions de km).",
            "Période orbitale : 365,25 jours (1 an).",
            "Durée du jour solaire : 24 h 00 min (rotation sidérale : 23 h 56 min).",
            "Masse : 1,00 M⊕ (5,972 × 10²⁴ kg).",
            "Rayon moyen : 6 371 km (1,00 R⊕).",
            "Gravité en surface : 9,81 m/s².",
            "Température moyenne en surface : +15 °C.",
            "Atmosphère : ~78 % N₂, ~21 % O₂, ~0,93 % Ar, ~0,04 % CO₂ (pression ~1,013 bar).",
            "Satellite naturel : 1 lune (la Lune).",
            "Structure interne : croûte (5–70 km), manteau silicaté (~2 900 km), noyau externe liquide (fer-nickel), noyau interne solide (fer-nickel).",
        ],
        "sources": [
            {
                "label": "NASA Earth Fact Sheet (NSSDC)",
                "url": "https://nssdc.gsfc.nasa.gov/planetary/factsheet/earthfact.html",
            }
        ],
    },
    {
        "id": "lune",
        "title": "La Lune (satellite naturel de la Terre)",
        "patterns": [r"\blune\b", r"\blunaire\w*\b", r"\bmoon\b"],
        "chunk_keywords": ("moon", "lunar", "lune", "lunaire"),
        "facts": [
            "Nature : unique satellite naturel permanent de la Terre.",
            "Distance moyenne à la Terre : 384 400 km (s'éloigne d'environ 3,8 cm par an).",
            "Rayon moyen : 1 737,4 km (~27 % du rayon terrestre).",
            "Masse : 0,0123 M⊕ (7,342 × 10²² kg).",
            "Gravité en surface : 1,62 m/s² (~1/6 de celle de la Terre).",
            "Période orbitale sidérale : 27,3 jours ; cycle des phases (mois synodique) : 29,5 jours.",
            "Rotation synchrone : la Lune présente toujours la même face à la Terre.",
            "Atmosphère : quasi inexistante (exosphère très ténue).",
            "Températures en surface : de -173 °C (nuit) à +127 °C (jour équatorial).",
            "Structure interne : croûte anorthositique (~34–43 km), manteau silicaté, petit noyau métallique (~330 km de rayon).",
        ],
        "sources": [
            {
                "label": "NASA Moon Fact Sheet (NSSDC)",
                "url": "https://nssdc.gsfc.nasa.gov/planetary/factsheet/moonfact.html",
            }
        ],
    },
    {
        "id": "mercure",
        "title": "Mercure (1ʳᵉ planète du Système solaire)",
        "patterns": [r"\bmercure\b", r"\bmercury\b"],
        "chunk_keywords": ("mercury", "mercure"),
        "facts": [
            "Position : 1ʳᵉ planète du Système solaire, la plus petite et la plus proche du Soleil.",
            "Demi-grand axe : 0,387 UA (~57,9 millions de km).",
            "Période orbitale : 88 jours terrestres.",
            "Excentricité orbitale : 0,206 (la plus élevée des 8 planètes).",
            "Masse : 0,055 M⊕ ; rayon moyen : 2 439,7 km ; gravité : 3,70 m/s².",
            "Rotation sidérale : 58,6 jours terrestres (résonance spin-orbite 3:2 ; jour solaire = 176 jours terrestres).",
            "Températures : de -180 °C la nuit à +430 °C le jour.",
            "Satellites naturels : 0 lune.",
            "Structure interne : énorme noyau métallique représentant ~85 % du rayon planétaire.",
        ],
        "sources": [
            {
                "label": "NASA Mercury Fact Sheet (NSSDC)",
                "url": "https://nssdc.gsfc.nasa.gov/planetary/factsheet/mercuryfact.html",
            }
        ],
    },
    {
        "id": "venus",
        "title": "Vénus (2ᵉ planète du Système solaire)",
        "patterns": [r"\bv[eé]nus\b", r"\bvenus\b"],
        "chunk_keywords": ("venus", "vénus"),
        "facts": [
            "Position : 2ᵉ planète du Système solaire.",
            "Demi-grand axe : 0,723 UA (~108,2 millions de km).",
            "Période orbitale : 224,7 jours terrestres.",
            "Rotation rétrograde très lente : 243 jours terrestres (plus longue que son année).",
            "Masse : 0,815 M⊕ ; rayon moyen : 6 051,8 km (0,95 R⊕) ; gravité : 8,87 m/s².",
            "Température moyenne en surface : ~464 °C (planète la plus chaude du Système solaire à cause d'un effet de serre extrême).",
            "Atmosphère : ~96,5 % CO₂, ~3,5 % N₂, pression en surface ~92 bars, nuages d'acide sulfurique.",
            "Satellites naturels : 0 lune.",
        ],
        "sources": [
            {
                "label": "NASA Venus Fact Sheet (NSSDC)",
                "url": "https://nssdc.gsfc.nasa.gov/planetary/factsheet/venusfact.html",
            }
        ],
    },
    {
        "id": "jupiter",
        "title": "Jupiter (5ᵉ planète du Système solaire)",
        "patterns": [r"\bjupiter\b(?!\s+chaud)(?!\s*hot)"],
        "chunk_keywords": ("jupiter",),
        "facts": [
            "Position : 5ᵉ planète du Système solaire et la plus massive.",
            "Type : géante gazeuse (principalement hydrogène ~90 % et hélium ~10 %).",
            "Demi-grand axe : 5,204 UA (~778,5 millions de km).",
            "Période orbitale : 11,86 ans terrestres (~4 333 jours).",
            "Durée du jour (rotation) : ~9 h 55 min (rotation la plus rapide du Système solaire).",
            "Masse : 317,8 M⊕ ; rayon moyen : 69 911 km (~11 R⊕) ; gravité (niveau 1 bar) : 24,79 m/s².",
            "Satellites naturels : plus de 95 lunes confirmées, dont les 4 lunes galiléennes (Io, Europe, Ganymède, Callisto).",
            "Phénomène emblématique : la Grande Tache Rouge (anticyclone géant).",
        ],
        "sources": [
            {
                "label": "NASA Jupiter Fact Sheet (NSSDC)",
                "url": "https://nssdc.gsfc.nasa.gov/planetary/factsheet/jupiterfact.html",
            }
        ],
    },
    {
        "id": "saturne",
        "title": "Saturne (6ᵉ planète du Système solaire)",
        "patterns": [r"\bsaturne\b", r"\bsaturn\b"],
        "chunk_keywords": ("saturn", "saturne"),
        "facts": [
            "Position : 6ᵉ planète du Système solaire.",
            "Type : géante gazeuse (hydrogène et hélium), célèbre pour son vaste système d'anneaux glacés.",
            "Demi-grand axe : 9,58 UA (~1,43 milliard de km).",
            "Période orbitale : 29,45 ans terrestres (~10 759 jours).",
            "Durée du jour : ~10 h 33 min.",
            "Masse : 95,2 M⊕ ; rayon moyen : 58 232 km (~9,1 R⊕) ; densité moyenne : 0,687 g/cm³ (inférieure à celle de l'eau).",
            "Gravité (niveau 1 bar) : 10,44 m/s².",
            "Satellites naturels : plus de 145 lunes confirmées, dont Titan (dotée d'une atmosphère dense) et Encelade.",
        ],
        "sources": [
            {
                "label": "NASA Saturn Fact Sheet (NSSDC)",
                "url": "https://nssdc.gsfc.nasa.gov/planetary/factsheet/saturnfact.html",
            }
        ],
    },
    {
        "id": "uranus",
        "title": "Uranus (7ᵉ planète du Système solaire)",
        "patterns": [r"\buranus\b"],
        "chunk_keywords": ("uranus",),
        "facts": [
            "Position : 7ᵉ planète du Système solaire.",
            "Type : géante de glaces (eau, ammoniac, méthane).",
            "Demi-grand axe : 19,20 UA ; période orbitale : 84,0 ans terrestres.",
            "Inclinaison axiale : 97,8° (roule sur son orbite).",
            "Masse : 14,5 M⊕ ; rayon moyen : 25 362 km (~4 R⊕) ; gravité : 8,69 m/s².",
            "Durée du jour : 17 h 14 min (rotation rétrograde) ; 28 lunes connues et anneaux sombres.",
        ],
        "sources": [
            {
                "label": "NASA Uranus Fact Sheet (NSSDC)",
                "url": "https://nssdc.gsfc.nasa.gov/planetary/factsheet/uranusfact.html",
            }
        ],
    },
    {
        "id": "neptune",
        "title": "Neptune (8ᵉ planète du Système solaire)",
        "patterns": [r"\bneptune\b(?!\s+chaud)(?!\s*mini)(?!\s*sub)"],
        "chunk_keywords": ("neptune", "triton", "ice giant", "géante de glaces"),
        "image_queries": [
            "Neptune Voyager 2 NASA",
            "Planète Neptune vue espace",
            "Neptune planet blue NASA",
        ],
        "diagram_queries": [
            "Neptune interior structure diagram",
            "Neptune structure interne schéma",
            "Neptune planet layers diagram",
        ],
        "facts": [
            "Position : 8ᵉ et dernière planète majeure du Système solaire (la plus éloignée du Soleil).",
            "Type : géante de glaces (manteau riche en eau, ammoniac et méthane sous haute pression).",
            "Demi-grand axe (distance moyenne au Soleil) : 30,05 UA (~4,50 milliards de km).",
            "Période orbitale (année neptunienne) : 164,8 ans terrestres (~60 190 jours).",
            "Durée du jour (rotation) : 16 h 06 min (~16,1 h).",
            "Masse : 17,1 M⊕ ; rayon moyen : 24 622 km (~3,86 R⊕) ; gravité (niveau 1 bar) : 11,15 m/s².",
            "Atmosphère : hydrogène, hélium et méthane (qui absorbe la lumière rouge et donne sa teinte bleue), avec les vents les plus rapides du Système solaire (> 2 000 km/h).",
            "Satellites naturels : 16 lunes connues, dont Triton (orbite rétrograde, geysers d'azote), plus un système d'anneaux fins et sombres.",
            "Exploration : survolée une seule fois de près par la sonde NASA Voyager 2 en août 1989.",
        ],
        "verified_visuals": {
            "position_mermaid": (
                "Voici la position de **Neptune** (8ᵉ et dernière planète) dans l'ordre du Système solaire :\n\n"
                "```mermaid\n"
                "flowchart LR\n"
                '  S(("Soleil")) --> Me["1. Mercure"] --> V["2. Vénus"] --> T["3. Terre"] --> Ma["4. Mars"] --> J["5. Jupiter"] --> Sa["6. Saturne"] --> U["7. Uranus"] --> N["8. Neptune"]\n'
                "  style N fill:#2563eb,stroke:#60a5fa,stroke-width:2px,color:#ffffff\n"
                "```\n"
                "*Légende : Neptune occupe la 8ᵉ et dernière position du Système solaire, à 30,05 UA du Soleil [1].*"
            ),
            "comparison_chart": (
                "Ce graphique compare les paramètres clés de **Neptune** et de la **Terre** d'après la NASA :\n\n"
                "```chart\n"
                '{"type":"bar","title":"Neptune vs Terre : durée du jour, année et distance au Soleil","labels":["Durée du jour (h)","Année (ans terrestres)","Distance au Soleil (UA)"],"datasets":[{"label":"Neptune","data":[16.1,164.8,30.05]},{"label":"Terre","data":[24.0,1.0,1.0]}],"unit":"valeurs NASA","source":"NASA Neptune Fact Sheet (NSSDC) [1]","description":"Ce graphique en barres compare Neptune et la Terre sur la durée du jour (16,1 h contre 24 h), la période orbitale (164,8 ans contre 1 an) et la distance au Soleil (30,05 UA contre 1 UA). Il met en évidence l\'orbite très lointaine et lente de Neptune malgré une rotation rapide."}\n'
                "```\n"
                "*Légende : Neptune tourne sur elle-même en 16,1 h mais met 164,8 ans à boucler son orbite à 30,05 UA du Soleil [1].*"
            ),
        },
        "sources": [
            {
                "label": "NASA Neptune Fact Sheet (NSSDC)",
                "url": "https://nssdc.gsfc.nasa.gov/planetary/factsheet/neptunefact.html",
            },
            {
                "label": "NASA Science — Neptune Overview",
                "url": "https://science.nasa.gov/neptune/",
            },
        ],
        "default_followups": [
            "Pourquoi Neptune est-elle bleue ?",
            "Quelles sont les principales lunes de Neptune ?",
            "Quelle différence entre géante de glaces et géante gazeuse ?",
        ],
    },
    {
        "id": "soleil",
        "title": "Le Soleil (étoile du Système solaire)",
        "patterns": [r"\bsoleil\b", r"\bsun\b"],
        "chunk_keywords": ("sun", "soleil", "solar"),
        "facts": [
            "Type spectral : naine jaune G2 V, âgé d'environ 4,6 milliards d'années.",
            "Rayon moyen : 696 340 km (~109 R⊕) ; masse : 1,989 × 10³⁰ kg (~99,86 % de la masse du Système solaire).",
            "Température de surface (photosphère) : ~5 778 K (~5 505 °C) ; noyau : ~15 millions de K.",
            "Composition (en masse) : ~73 % hydrogène, ~25 % hélium, ~2 % éléments plus lourds.",
        ],
        "sources": [
            {
                "label": "NASA Sun Fact Sheet (NSSDC)",
                "url": "https://nssdc.gsfc.nasa.gov/planetary/factsheet/sunfact.html",
            }
        ],
    },
    {
        "id": "systeme_solaire",
        "title": "Le Système solaire",
        "patterns": [r"\bsyst[eè]me\s+solaire\b", r"\bsolar\s+system\b"],
        "chunk_keywords": ("solar system", "système solaire"),
        "facts": [
            "Âge : ~4,6 milliards d'années.",
            "Ordre exact des 8 planètes depuis le Soleil : 1. Mercure (0,39 UA), 2. Vénus (0,72 UA), 3. Terre (1,00 UA), 4. Mars (1,52 UA), 5. Jupiter (5,20 UA), 6. Saturne (9,58 UA), 7. Uranus (19,20 UA), 8. Neptune (30,05 UA).",
            "Planètes telluriques (rocheuses) : Mercure, Vénus, Terre, Mars. Planètes géantes : Jupiter, Saturne (gazeuses), Uranus, Neptune (de glaces).",
        ],
        "sources": [
            {
                "label": "NASA Science — Solar System Overview",
                "url": "https://science.nasa.gov/solar-system/",
            }
        ],
    },
]


def query_targets_exoplanet_corpus(question: str) -> bool:
    """Retourne True si la question mentionne explicitement les exoplanètes ou le corpus NASA `pscomppars`."""
    return bool(_EXOPLANET_CORPUS_RE.search(question or ""))


def detect_fact_sheet(question: str) -> dict[str, Any] | None:
    """Retourne la fiche de faits vérifiés correspondant à la question, ou None si aucune ne s'applique."""
    q = (question or "").strip()
    if not q:
        return None
    # Si la question porte sur une exoplanète nommée ou le catalogue pscomppars, ne pas forcer une fiche Système solaire
    # sauf si une planète du Système solaire est explicitement demandée (ex. « Parle-moi de Mars »).
    for sheet in FACT_SHEETS:
        if any(re.search(pat, q, flags=re.IGNORECASE) for pat in sheet["patterns"]):
            # Éviter un faux positif sur « Terre » dans « rayons terrestres » ou « masses terrestres » ou « taille terrestre »
            if sheet["id"] == "terre" and query_targets_exoplanet_corpus(q):
                continue
            if sheet["id"] == "soleil" and query_targets_exoplanet_corpus(q):
                continue
            return sheet
    return None


def is_off_topic_for_exoplanet_corpus(question: str) -> tuple[bool, dict[str, Any] | None]:
    """Indique si la question porte sur un sujet hors corpus exoplanètes (ex. Mars, Lune, Saturne)
    sans mentionner les exoplanètes, et retourne la fiche associée."""
    sheet = detect_fact_sheet(question)
    if sheet is not None and not query_targets_exoplanet_corpus(question):
        return True, sheet
    return False, sheet


def format_fact_sheet_for_prompt(sheet: dict[str, Any]) -> str:
    """Formate une fiche de faits vérifiés pour l'injecter directement dans le prompt de l'assistant."""
    lines: list[str] = [
        f"=== FICHE DE FAITS VÉRIFIÉS (SOURCE PRIORITAIRE — NASA / ESA) : {sheet['title']} ===",
        "RÈGLE : utilise EXCLUSIVEMENT ces chiffres vérifiés dans ton texte, tes tableaux et tes graphiques JSON.",
        "N'invente aucun autre chiffre et ne mélange AUCUNE donnée sur les exoplanètes, pulsars ou transits.",
        "",
    ]
    for fact in sheet.get("facts") or []:
        lines.append(f"- {fact}")

    comp = sheet.get("comparison_earth")
    if isinstance(comp, dict) and comp:
        lines.append("")
        lines.append("Données exactes vérifiées pour graphiques comparatifs (Mars vs Terre) :")
        for metric, vals in comp.items():
            pair = ", ".join(f"{k}={v}" for k, v in vals.items())
            lines.append(f"- {metric} : {pair}")

    sources = sheet.get("sources") or []
    if sources:
        lines.append("")
        lines.append("Sources officielles à citer en fin de réponse :")
        for s in sources:
            lines.append(f"- {s['label']} ({s['url']})")

    lines.append("")
    lines.append(
        "FORMAT ATTENDU : intègre au bon endroit dans ta réponse des blocs ```mermaid``` (ordre des planètes, "
        "structure interne, chronologie de missions) et un bloc ```chart``` JSON comparatif basé uniquement sur ces "
        "valeurs vérifiées (chaque visuel précédé d'une phrase d'introduction et suivi d'une légende en italique), "
        "puis termine par une ligne **Sources :** et 2 à 3 questions de relance [[...]] propres au sujet."
    )

    return "\n".join(lines)


_META_PREFIX_RE = re.compile(
    r"(?im)^[ \t]*(?:"
    r"je\s+suis\s+d[eé]sol[eé][^\n]*|"
    r"d[eé]sol[eé][^\n]*|"
    r"voici\s+(?:la\s+)?r[eé]ponse\s+corrig[eé]e[^\n]*|"
    r"en\s+respectant\s+l['’]ordre\s+exact[^\n]*|"
    r"voici\s+une\s+r[eé]ponse\s+structur[eé]e[^\n]*|"
    r"question\s*:\s*[^\n]*|"
    r"r[eé]ponse\s*(?:corrig[eé]e\s*)?:\s*"
    r")\n*"
)
_RAW_SECTION_LABEL_RE = re.compile(
    r"(?im)^[ \t]*(?:#{1,4}\s*)?(?:[1-4]\s*[·.\-)]\s*)?(?:texte|image|sch[eé]mas?|sources?)\s*:?[ \t]*$"
)


def has_pathological_repetition(text: str) -> bool:
    """Détecte les boucles de répétition anormales (ex. « une éclipse de lune, une éclipse de la lune et une éclipse de la lune »)."""
    if not text:
        return False
    # Répétition d'une même sous-expression de 2 à 6 mots >= 3 fois dans la même phrase
    low = re.sub(r"\s+", " ", text.lower())
    if re.search(r"\b(\w+(?:\s+\w+){1,4})\b(?:[,;\s]+(?:et\s+|ou\s+)?(?:la\s+|le\s+|de\s+|d['’])?\1\b){2,}", low):
        return True
    # Répétition d'un même bigramme/motif « éclipse de (la )?lune » 3+ fois dans un court passage
    if len(re.findall(r"[eé]clipse\s+de\s+(?:la\s+)?lune", low)) >= 3:
        return True
    if len(re.findall(r"[eé]clipse\s+de\s+(?:la\s+)?soleil", low)) >= 3:
        return True
    # Phrases dupliquées identiques
    sentences = [
        re.sub(r"\W+", " ", s.lower()).strip()
        for s in re.split(r"[.!?]+", text)
        if len(s.strip()) >= 25
    ]
    if len(sentences) >= 2 and len(set(sentences)) < len(sentences):
        return True
    return False


def clean_meta_and_repetitions(text: str) -> str:
    """Supprime `Question :`, `Réponse :`, excuses/méta-commentaires et titres bruts `2 · Image` / `3 · Schéma`."""
    if not text:
        return ""
    cleaned = text.strip()
    # Supprimer en boucle les lignes d'en-tête parasites (excuses, Question:, Réponse:)
    for _ in range(5):
        updated = _META_PREFIX_RE.sub("", cleaned).strip()
        if updated == cleaned:
            break
        cleaned = updated
    # Supprimer les méta-commentaires inline en début de phrase
    cleaned = re.sub(
        r"(?i)^(?:je\s+suis\s+d[eé]sol[eé][^.\n]*\.\s*|voici\s+(?:la\s+)?r[eé]ponse\s+corrig[eé]e[^:\n]*:\s*)",
        "",
        cleaned,
    ).strip()
    # Supprimer les numéros bruts de section hors blocs de code
    code_split = re.split(r"(```[\s\S]*?```)", cleaned)
    for idx in range(0, len(code_split), 2):
        part = code_split[idx]
        part = re.sub(r"(?im)^[ \t]*[1-4]\s*[·•]\s*(?:texte|image|sch[eé]mas?|sources?)[ \t]*$", "", part)
        part = re.sub(r"(?im)^[ \t]*(?:question|r[eé]ponse)\s*:\s*", "", part)
        code_split[idx] = part
    cleaned = "".join(code_split)
    # Supprimer les phrases strictement dupliquées consécutives
    lines = cleaned.splitlines()
    dedup_lines: list[str] = []
    prev_norm = ""
    for line in lines:
        norm = re.sub(r"\W+", "", line.lower())
        if norm and len(norm) > 20 and norm == prev_norm:
            continue
        dedup_lines.append(line)
        if norm:
            prev_norm = norm
    cleaned = "\n".join(dedup_lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


_PLANET_ORDER_META: dict[str, tuple[int, str, str]] = {
    "mercure": (1, "Mercure", "0,387 UA"),
    "venus": (2, "Vénus", "0,723 UA"),
    "terre": (3, "Terre", "1,000 UA"),
    "mars": (4, "Mars", "1,524 UA"),
    "jupiter": (5, "Jupiter", "5,204 UA"),
    "saturne": (6, "Saturne", "9,58 UA"),
    "uranus": (7, "Uranus", "19,20 UA"),
    "neptune": (8, "Neptune", "30,05 UA"),
}


def build_default_sheet_visual(sheet: dict[str, Any]) -> str:
    """Fournit un schéma Mermaid vérifié pour toute fiche du Système solaire n'ayant pas de `verified_visuals` dédiés."""
    sid = str(sheet.get("id") or "")
    if sid in _PLANET_ORDER_META:
        rank, name, dist = _PLANET_ORDER_META[sid]
        node_ids = {1: "Me", 2: "V", 3: "T", 4: "Ma", 5: "J", 6: "Sa", 7: "U", 8: "N"}
        hl = node_ids[rank]
        return (
            f"Voici la position de **{name}** ({rank}ᵉ planète) dans l'ordre du Système solaire :\n\n"
            "```mermaid\n"
            "flowchart LR\n"
            '  S(("Soleil")) --> Me["1. Mercure"] --> V["2. Vénus"] --> T["3. Terre"] --> Ma["4. Mars"] --> J["5. Jupiter"] --> Sa["6. Saturne"] --> U["7. Uranus"] --> N["8. Neptune"]\n'
            f"  style {hl} fill:#0284c7,stroke:#38bdf8,stroke-width:2px,color:#ffffff\n"
            "```\n"
            f"*Légende : {name} occupe la {rank}ᵉ position depuis le Soleil, à {dist} [1].*"
        )
    if sid == "lune":
        return (
            "Ce schéma situe la **Lune** sur son orbite autour de la Terre et ses paramètres clés :\n\n"
            "```mermaid\n"
            "flowchart LR\n"
            '  T(("Terre")) --> D["Distance : 384 400 km"] --> L["Lune (rayon 1 737 km, gravité 1,62 m/s²)"] --> C["Cycle des phases : 29,5 jours"]\n'
            "  style L fill:#64748b,stroke:#cbd5e1,color:#ffffff\n"
            "```\n"
            "*Légende : Paramètres orbitaux et physiques principaux du système Terre–Lune [1].*"
        )
    if sid in ("soleil", "systeme_solaire"):
        return (
            "Voici l'architecture ordonnée des 8 planètes autour du **Soleil** :\n\n"
            "```mermaid\n"
            "flowchart LR\n"
            '  S(("Soleil (G2 V)")) --> TEL["Planètes telluriques : Mercure, Vénus, Terre, Mars"] --> GAZ["Géantes gazeuses : Jupiter, Saturne"] --> GLA["Géantes de glaces : Uranus, Neptune"]\n'
            "  style S fill:#f59e0b,stroke:#fbbf24,color:#0f172a\n"
            "```\n"
            "*Légende : Organisation du Système solaire depuis le Soleil jusqu'aux géantes de glaces [1].*"
        )
    return ""


def verify_and_enrich_fact_sheet_response(
    response_text: str,
    sheet: dict[str, Any] | None,
) -> str:
    """Nettoie les méta-commentaires, corrige les erreurs factuelles ou répétitions des petits modèles locaux,
    et structure proprement la réponse : TEXTE -> <!-- AI_IMAGE_SLOT --> -> <!-- AI_SCHEMA_START --> -> <!-- AI_SOURCES_START -->."""
    if not sheet:
        return clean_meta_and_repetitions(response_text)

    text = clean_meta_and_repetitions((response_text or "").strip())
    if not text:
        return text

    # 1. Garde-fou factuel spécifique à Mars (erreurs récurrentes des petits modèles locaux)
    if sheet.get("id") == "mars":
        text = re.sub(
            r"(?i)\b(?:la\s+)?3[eè]me\s+plan[eè]te\b|\b3e\s+plan[eè]te\b",
            "4ᵉ planète",
            text,
        )
        text = re.sub(
            r"(?i)1[,.]88\s+jours?",
            "1,88 an (687 jours terrestres)",
            text,
        )
        text = re.sub(
            r"(?i)(227(?:[,.]\d+)?\s*millions?\s*de\s*kilom[eè]tres?\s+de\s+la\s+)Terre",
            r"\1Soleil",
            text,
        )
        text = re.sub(
            r"(?i)(227(?:[,.]\d+)?\s*millions?\s*de\s*kilom[eè]tres?\s+)de\s+la\s+Soleil",
            r"\1du Soleil",
            text,
        )
        text = re.sub(
            r"(?i)(distance\s+moyenne\s+entre\s+Mars\s+et\s+)la\s+Terre(\s+est\s+de\s+1[,.]524)",
            r"\1le Soleil\2",
            text,
        )
        text = re.sub(r"(?i)\bde\s+la\s+Soleil\b", "du Soleil", text)

    # 2. Séparer d'éventuelles relances JSON ```suggestions``` ou [[...]] en fin de réponse avant enrichissement
    _FORBIDDEN_PREFIX_RE = re.compile(
        r"^(?:tu\s+(?:aimerais|voudrais|serais|veux|souhaites|peux|savais)|"
        r"est[- ]ce\s+que\s+tu\b|[çc]a\s+te\s+dirait\b|voudrais[- ]tu\b|aimerais[- ]tu\b|"
        r"would\s+you\s+like\b|do\s+you\s+want\b)",
        flags=re.I,
    )
    followups_raw: list[str] = []
    for m_sug in re.finditer(r"```suggestions\s*([\s\S]*?)```", text, flags=re.I):
        try:
            payload = json.loads(m_sug.group(1).strip())
            if isinstance(payload, dict) and isinstance(payload.get("suggestions"), list):
                followups_raw.extend(str(q).strip() for q in payload["suggestions"] if str(q).strip())
        except Exception:
            pass
    followups_raw.extend(re.findall(r"\[\[\s*(.*?)\s*\]\]", text, flags=re.S))

    body = re.sub(r"```suggestions\s*[\s\S]*?```", "", text, flags=re.I)
    body = re.sub(r'\{\s*"suggestions"\s*:\s*\[[\s\S]*?\]\s*\}', "", body, flags=re.I)
    body = re.sub(r"^[ \t]*(?:[-*•🔘→]\s*|\d+[\.)]\s*)?\[\[.*?\]\][ \t]*$", "", body, flags=re.M | re.S)
    body = re.sub(r"\[\[\s*.*?\s*\]\]", "", body, flags=re.S).strip()

    # Filtrer les relances invalides (préfixe « Tu aimerais… », > 70 car., ou exemple Lune hors sujet)
    followups_clean: list[str] = []
    seen_q: set[str] = set()
    for q in followups_raw:
        q_clean = re.sub(r"\s+", " ", q).strip().strip("\"'«»“” ")
        if not q_clean or len(q_clean) > 70 or _FORBIDDEN_PREFIX_RE.match(q_clean):
            continue
        if sheet.get("id") != "lune" and (
            "lune s'éloigne" in q_clean.lower() or "forment les éclipses" in q_clean.lower()
        ):
            continue
        if not q_clean.endswith("?"):
            q_clean = q_clean.rstrip(".! ") + " ?"
        if len(q_clean) > 70:
            continue
        k = re.sub(r"\W+", "", q_clean.lower())
        if k not in seen_q:
            seen_q.add(k)
            followups_clean.append(q_clean)

    if len(followups_clean) < 3 and sheet.get("default_followups"):
        for fallback_q in sheet["default_followups"]:
            key = re.sub(r"\W+", "", fallback_q.lower())
            if key not in seen_q:
                followups_clean.append(fallback_q)
                seen_q.add(key)
            if len(followups_clean) >= 3:
                break

    # 3. Retirer les anciens marqueurs / section Sources pour reconstruire un bloc propre
    body_no_sources = re.sub(
        r"(?ims)\n*(?:<!--\s*AI_SOURCES_START\s*-->|#{1,4}\s*sources?\b|\*\*sources?\s*:?\*\*)[\s\S]*$",
        "",
        body,
    ).strip()

    # Extraire les éventuels schémas déjà produits par le modèle
    existing_visuals = re.findall(r"```(?:mermaid|chart)\b[\s\S]*?```", body_no_sources, flags=re.I)

    # Isoler le texte pur pour contrôler répétitions et erreurs grossières
    prose_only = re.sub(r"```(?:mermaid|chart)\b[\s\S]*?```", "", body_no_sources, flags=re.I)
    prose_only = re.sub(r"<!--\s*AI_(?:IMAGE_SLOT|SCHEMA_START|SOURCES_START)\s*-->", "", prose_only)
    prose_only = re.sub(r"(?im)^#{1,4}\s*(?:texte|image|sch[eé]mas?)\s*$", "", prose_only)
    prose_only = re.sub(r"\n{3,}", "\n\n", prose_only).strip()

    # Si le texte du modèle est répétitif, erroné ou vide et qu'une prose de référence vérifiée existe, l'utiliser
    if sheet.get("reference_prose"):
        missing_eclipse_core = (
            sheet.get("id") == "eclipse"
            and (
                "nouvelle lune" not in prose_only.lower()
                or "pleine lune" not in prose_only.lower()
                or "pénombre" not in prose_only.lower()
            )
        )
        if not prose_only or has_pathological_repetition(prose_only) or missing_eclipse_core:
            prose_only = str(sheet["reference_prose"]).strip()

    if prose_only and not re.search(r"\[\d+\]", prose_only):
        prose_only = f"{prose_only} [1]"

    # 4. Construire la section schéma (max 3 schémas, jamais vide, jamais de légende générique)
    visuals = sheet.get("verified_visuals") or {}
    if visuals and not existing_visuals:
        schema_blocks = [
            visuals[k]
            for k in ("primary_mermaid", "position_mermaid", "comparison_chart", "structure_mermaid")
            if visuals.get(k)
        ][:3]
        schema_body = "\n\n".join(schema_blocks)
    elif existing_visuals:
        # Conserver la partie schéma du modèle sans titres bruts
        m_first = re.search(r"```(?:mermaid|chart|schema)\b", body_no_sources, flags=re.I)
        schema_body = body_no_sources[m_first.start() :].strip() if m_first else ""
        schema_body = re.sub(r"(?im)^#{1,4}\s*sch[eé]mas?\s*$", "", schema_body).strip()
    else:
        schema_body = build_default_sheet_visual(sheet)

    # 5. Assembler les 4 blocs propres via marqueurs internes (jamais de titres bruts « 2 · Image »)
    sections = [
        prose_only,
        "<!-- AI_IMAGE_SLOT -->",
    ]
    if schema_body:
        sections.append(f"<!-- AI_SCHEMA_START -->\n{schema_body}")

    sources = sheet.get("sources") or []
    if sources:
        src_lines = [f"[{idx}] [{s['label']}]({s['url']})" for idx, s in enumerate(sources, start=1)]
        sections.append("<!-- AI_SOURCES_START -->\n" + "\n".join(src_lines))

    body = "\n\n".join(s for s in sections if s.strip())
    if followups_clean:
        sug_json = json.dumps({"suggestions": followups_clean[:3]}, ensure_ascii=False)
        return f"{body}\n\n```suggestions\n{sug_json}\n```"
    return body
