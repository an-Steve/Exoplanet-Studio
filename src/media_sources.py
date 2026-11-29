"""Module de sources structurées et d'illustrations astronomiques pertinentes pour l'Assistant IA.

Fournit :
1. L'extraction fiable et dédupliquée des sources documentaires (corpus RAG 68 pages,
   liens officiels NASA / arXiv, table `pscomppars`) à partir des traces d'outils MCP.
2. La détection contextuelle de sujets astronomiques (Lune, planètes du Système solaire,
   exoplanètes emblématiques, télescopes, phénomènes astrophysiques) afin d'afficher une
   image réelle (Wikimedia / NASA Image Library) avec crédit et lien source, ou un rendu
   procédural local haute définition en repli automatique hors-ligne.
"""
from __future__ import annotations

import ast
import hashlib
import io
import json
import re
import urllib.parse
from typing import Any

import numpy as np
import requests
import streamlit as st
from PIL import Image, ImageDraw, ImageFilter

NASA_ARCHIVE_URL = "https://exoplanetarchive.ipac.caltech.edu/"
NASA_DOCS_URL = "https://exoplanetarchive.ipac.caltech.edu/docs/API_PS_columns.html"

# Métadonnées officielles des 4 documents du corpus RAG local (`data/corpus/`)
CORPUS_CATALOG: dict[str, dict[str, str]] = {
    "01_dictionnaire_nasa_exoplanets.txt": {
        "short_fr": "Dictionnaire NASA pscomppars",
        "short_en": "NASA pscomppars Dictionary",
        "title_fr": "Dictionnaire officiel des 24 colonnes pscomppars et biais observationnels (NASA)",
        "title_en": "Official dictionary of the 24 pscomppars columns & observational biases (NASA)",
        "url": NASA_DOCS_URL,
    },
    "02_akeson_2013_nasa_exoplanet_archive.pdf": {
        "short_fr": "Akeson et al. (2013)",
        "short_en": "Akeson et al. (2013)",
        "title_fr": "Akeson et al. (2013) — The NASA Exoplanet Archive: Data and Tools",
        "title_en": "Akeson et al. (2013) — The NASA Exoplanet Archive: Data and Tools",
        "url": "https://arxiv.org/abs/1307.2944",
    },
    "03_fulton_2017_radius_gap.pdf": {
        "short_fr": "Fulton et al. (2017)",
        "short_en": "Fulton et al. (2017)",
        "title_fr": "Fulton et al. (2017) — CKS III: A Gap in the Radius Distribution of Small Planets",
        "title_en": "Fulton et al. (2017) — CKS III: A Gap in the Radius Distribution of Small Planets",
        "url": "https://arxiv.org/abs/1703.10375",
    },
    "04_christiansen_2025_nasa_exoplanet_archive.pdf": {
        "short_fr": "Christiansen et al. (2025)",
        "short_en": "Christiansen et al. (2025)",
        "title_fr": "Christiansen et al. (2025) — The NASA Exoplanet Archive and ExoFOP",
        "title_en": "Christiansen et al. (2025) — The NASA Exoplanet Archive and ExoFOP",
        "url": "https://arxiv.org/abs/2506.03299",
    },
}

# Catalogue ordonné (les plus spécifiques d'abord) de sujets astronomiques illustrables
ASTRONOMY_TOPICS: list[dict[str, Any]] = [
    # Exoplanètes emblématiques
    {
        "id": "trappist1",
        "patterns": [r"\btrappist[\s\-]?1\b"],
        "wiki_en": "TRAPPIST-1",
        "wiki_fr": "TRAPPIST-1",
        "nasa_q": "TRAPPIST-1 exoplanet system",
        "title_fr": "Système TRAPPIST-1",
        "title_en": "TRAPPIST-1 System",
        "caption_fr": "Système de sept exoplanètes tempérées de taille terrestre autour d'une naine ultra-froide.",
        "caption_en": "System of seven temperate Earth-sized exoplanets orbiting an ultra-cool dwarf star.",
        "fallback_style": "ocean",
    },
    {
        "id": "kepler186f",
        "patterns": [r"\bkepler[\s\-]?186\s*f\b", r"\bkepler[\s\-]?186\b"],
        "wiki_en": "Kepler-186f",
        "wiki_fr": "Kepler-186_f",
        "nasa_q": "Kepler-186f exoplanet",
        "title_fr": "Kepler-186 f",
        "title_en": "Kepler-186 f",
        "caption_fr": "Première exoplanète de taille terrestre découverte dans la zone habitable d'une autre étoile.",
        "caption_en": "First Earth-sized exoplanet discovered in the habitable zone of another star.",
        "fallback_style": "red_dwarf_planet",
    },
    {
        "id": "kepler452b",
        "patterns": [r"\bkepler[\s\-]?452\s*b\b", r"\bkepler[\s\-]?452\b"],
        "wiki_en": "Kepler-452b",
        "wiki_fr": "Kepler-452_b",
        "nasa_q": "Kepler-452b",
        "title_fr": "Kepler-452 b",
        "title_en": "Kepler-452 b",
        "caption_fr": "Super-Terre en zone habitable autour d'une étoile de type solaire.",
        "caption_en": "Super-Earth orbiting in the habitable zone of a Sun-like star.",
        "fallback_style": "ocean",
    },
    {
        "id": "kepler22b",
        "patterns": [r"\bkepler[\s\-]?22\s*b\b"],
        "wiki_en": "Kepler-22b",
        "wiki_fr": "Kepler-22_b",
        "nasa_q": "Kepler-22b",
        "title_fr": "Kepler-22 b",
        "title_en": "Kepler-22 b",
        "caption_fr": "Exoplanète tempérée de ~2,4 R⊕ découverte par le télescope spatial Kepler.",
        "caption_en": "Temperate ~2.4 R⊕ exoplanet discovered by the Kepler space telescope.",
        "fallback_style": "ocean",
    },
    {
        "id": "proxima_b",
        "patterns": [r"\bproxima\b"],
        "wiki_en": "Proxima_Centauri_b",
        "wiki_fr": "Proxima_Centauri_b",
        "nasa_q": "Proxima Centauri b",
        "title_fr": "Proxima Centauri b",
        "title_en": "Proxima Centauri b",
        "caption_fr": "Exoplanète confirmée la plus proche du Système solaire (~4,24 années-lumière).",
        "caption_en": "Closest confirmed exoplanet to the Solar System (~4.24 light-years).",
        "fallback_style": "red_dwarf_planet",
    },
    {
        "id": "51pegb",
        "patterns": [r"\b51\s*peg(?:asi)?(?:\s*b)?\b"],
        "wiki_en": "51_Pegasi_b",
        "wiki_fr": "51_Pegasi_b",
        "nasa_q": "51 Pegasi b hot jupiter",
        "title_fr": "51 Pegasi b (Dimidium)",
        "title_en": "51 Pegasi b (Dimidium)",
        "caption_fr": "Première exoplanète découverte autour d'une étoile de la séquence principale (1995, vitesses radiales).",
        "caption_en": "First exoplanet discovered around a main-sequence star (1995, radial velocity).",
        "fallback_style": "gas",
    },
    {
        "id": "hd189733b",
        "patterns": [r"\bhd\s*189733\b"],
        "wiki_en": "HD_189733_b",
        "wiki_fr": "HD_189733_b",
        "nasa_q": "HD 189733b",
        "title_fr": "HD 189733 b",
        "title_en": "HD 189733 b",
        "caption_fr": "Jupiter chaud célèbre pour sa teinte bleu cobalt due aux nuages de silicates.",
        "caption_en": "Hot Jupiter famous for its deep cobalt-blue hue caused by silicate clouds.",
        "fallback_style": "ocean",
    },
    {
        "id": "55cnce",
        "patterns": [r"\b55\s*c(?:nc|ancri)\s*e?\b"],
        "wiki_en": "55_Cancri_e",
        "wiki_fr": "55_Cancri_e",
        "nasa_q": "55 Cancri e lava planet",
        "title_fr": "55 Cancri e (Janssen)",
        "title_en": "55 Cancri e (Janssen)",
        "caption_fr": "Super-Terre ultra-chaude à période orbitale de 18 heures, potentiellement recouverte de lave.",
        "caption_en": "Ultra-hot super-Earth with an 18-hour orbit, potentially covered in molten lava.",
        "fallback_style": "lava",
    },
    {
        "id": "k218b",
        "patterns": [r"\bk2[\s\-]?18\s*b?\b"],
        "wiki_en": "K2-18b",
        "wiki_fr": "K2-18_b",
        "nasa_q": "K2-18 b exoplanet",
        "title_fr": "K2-18 b",
        "title_en": "K2-18 b",
        "caption_fr": "Sous-Neptune en zone habitable étudiée par le télescope spatial James Webb.",
        "caption_en": "Habitable-zone sub-Neptune observed by the James Webb Space Telescope.",
        "fallback_style": "ocean",
    },
    {
        "id": "toi700",
        "patterns": [r"\btoi[\s\-]?700\b"],
        "wiki_en": "TOI-700_d",
        "wiki_fr": "TOI_700_d",
        "nasa_q": "TOI 700 d exoplanet",
        "title_fr": "TOI-700 d",
        "title_en": "TOI-700 d",
        "caption_fr": "Première exoplanète de taille terrestre découverte par TESS dans une zone habitable.",
        "caption_en": "First Earth-sized habitable-zone exoplanet discovered by TESS.",
        "fallback_style": "ocean",
    },
    # Télescopes & missions spatiales
    {
        "id": "jwst",
        "patterns": [r"\bjwst\b", r"\bjames\s+webb\b"],
        "wiki_en": "James_Webb_Space_Telescope",
        "wiki_fr": "James-Webb_(télescope_spatial)",
        "nasa_q": "James Webb Space Telescope",
        "title_fr": "Télescope spatial James Webb (JWST)",
        "title_en": "James Webb Space Telescope (JWST)",
        "caption_fr": "Observatoire spatial infrarouge NASA/ESA/CSA dédié notamment à la spectroscopie d'exoplanètes.",
        "caption_en": "NASA/ESA/CSA infrared space observatory characterizing exoplanet atmospheres.",
        "fallback_style": "nebula",
    },
    {
        "id": "hubble",
        "patterns": [r"\bhubble\b"],
        "wiki_en": "Hubble_Space_Telescope",
        "wiki_fr": "Hubble_(télescope_spatial)",
        "nasa_q": "Hubble Space Telescope",
        "title_fr": "Télescope spatial Hubble",
        "title_en": "Hubble Space Telescope",
        "caption_fr": "Télescope spatial NASA/ESA en orbite basse depuis 1990.",
        "caption_en": "NASA/ESA space telescope operating in low Earth orbit since 1990.",
        "fallback_style": "nebula",
    },
    {
        "id": "tess",
        "patterns": [r"\btess\b"],
        "wiki_en": "Transiting_Exoplanet_Survey_Satellite",
        "wiki_fr": "Transiting_Exoplanet_Survey_Satellite",
        "nasa_q": "TESS Transiting Exoplanet Survey Satellite",
        "title_fr": "Mission NASA TESS",
        "title_en": "NASA TESS Mission",
        "caption_fr": "Satellite d'étude des exoplanètes en transit sur la quasi-totalité de la voûte céleste.",
        "caption_en": "All-sky space telescope searching for transiting exoplanets around bright nearby stars.",
        "fallback_style": "nebula",
    },
    {
        "id": "kepler_mission",
        "patterns": [r"\bkepler\b"],
        "wiki_en": "Kepler_space_telescope",
        "wiki_fr": "Kepler_(télescope_spatial)",
        "nasa_q": "Kepler space telescope",
        "title_fr": "Télescope spatial Kepler (NASA)",
        "title_en": "NASA Kepler Space Telescope",
        "caption_fr": "Mission pionnière ayant découvert plus de 2 600 exoplanètes par la méthode des transits.",
        "caption_en": "Pioneering mission that discovered over 2,600 exoplanets via the transit method.",
        "fallback_style": "nebula",
    },
    {
        "id": "gaia",
        "patterns": [r"\bgaia\b"],
        "wiki_en": "Gaia_(spacecraft)",
        "wiki_fr": "Gaia_(satellite)",
        "nasa_q": "Gaia spacecraft ESA",
        "title_fr": "Mission astrométrique Gaia (ESA)",
        "title_en": "ESA Gaia Astrometry Mission",
        "caption_fr": "Observatoire spatial cartographiant avec une précision inédite les distances et mouvements stellaires.",
        "caption_en": "Space observatory measuring stellar distances and astrometry with unprecedented precision.",
        "fallback_style": "nebula",
    },
    # Système solaire (Lune, planètes, Soleil, satellites)
    {
        "id": "moon",
        "patterns": [r"\blune\b", r"\blunaires?\b", r"\bmoon\b", r"\blunar\b", r"\bapollo\s*11\b"],
        "wiki_en": "Moon",
        "wiki_fr": "Lune",
        "nasa_q": "full moon lunar reconnaissance orbiter",
        "title_fr": "La Lune",
        "title_en": "The Moon",
        "caption_fr": "Unique satellite naturel de la Terre, à une distance moyenne de 384 400 km.",
        "caption_en": "Earth's only natural satellite, orbiting at an average distance of 384,400 km.",
        "fallback_style": "moon",
    },
    {
        "id": "sun",
        "patterns": [r"\bsoleil\b", r"\bsun\b", r"\bsolar\s+flare\b", r"\béruption\s+solaire\b"],
        "wiki_en": "Sun",
        "wiki_fr": "Soleil",
        "nasa_q": "Sun SDO solar dynamics observatory",
        "title_fr": "Le Soleil",
        "title_en": "The Sun",
        "caption_fr": "Étoile naine jaune (type spectral G2V) au centre du Système solaire.",
        "caption_en": "G2V yellow dwarf star at the center of the Solar System.",
        "fallback_style": "sun",
    },
    {
        "id": "mercury",
        "patterns": [r"\bmercure\b", r"\bmercury\b"],
        "wiki_en": "Mercury_(planet)",
        "wiki_fr": "Mercure_(planète)",
        "nasa_q": "Mercury planet MESSENGER",
        "title_fr": "Mercure",
        "title_en": "Mercury",
        "caption_fr": "Planète la plus proche du Soleil et la plus petite du Système solaire.",
        "caption_en": "Closest planet to the Sun and smallest planet in the Solar System.",
        "fallback_style": "moon",
    },
    {
        "id": "venus",
        "patterns": [r"\bvénus\b", r"\bvenus\b"],
        "wiki_en": "Venus",
        "wiki_fr": "Vénus_(planète)",
        "nasa_q": "Venus planet atmosphere",
        "title_fr": "Vénus",
        "title_en": "Venus",
        "caption_fr": "Planète tellurique caractérisée par un effet de serre extrême et une atmosphère dense de CO₂.",
        "caption_en": "Terrestrial planet with a dense CO₂ atmosphere and runaway greenhouse effect.",
        "fallback_style": "venus",
    },
    {
        "id": "mars",
        "patterns": [r"\bmars\b", r"\bmartien(?:ne)?s?\b", r"\bmartian\b"],
        "wiki_en": "Mars",
        "wiki_fr": "Mars_(planète)",
        "nasa_q": "Mars planet globe",
        "title_fr": "Mars",
        "title_en": "Mars",
        "caption_fr": "Quatrième planète du Système solaire, dite « planète rouge » en raison de l'oxyde de fer en surface.",
        "caption_en": "Fourth planet from the Sun, known as the Red Planet due to surface iron oxide.",
        "fallback_style": "mars",
    },
    {
        "id": "jupiter",
        "patterns": [r"\bjupiter\b", r"\bjovien(?:ne)?s?\b"],
        "wiki_en": "Jupiter",
        "wiki_fr": "Jupiter_(planète)",
        "nasa_q": "Jupiter planet Juno Hubble",
        "title_fr": "Jupiter",
        "title_en": "Jupiter",
        "caption_fr": "Plus grande planète du Système solaire, géante gazeuse de référence pour les exoplanètes géantes.",
        "caption_en": "Largest planet in the Solar System, benchmark gas giant for exoplanet studies.",
        "fallback_style": "gas",
    },
    {
        "id": "saturn",
        "patterns": [r"\bsaturne\b", r"\bsaturn\b"],
        "wiki_en": "Saturn",
        "wiki_fr": "Saturne_(planète)",
        "nasa_q": "Saturn rings Cassini",
        "title_fr": "Saturne",
        "title_en": "Saturn",
        "caption_fr": "Géante gazeuse emblématique entourée d'un vaste système d'anneaux de glace et de poussières.",
        "caption_en": "Iconic gas giant encircled by an extensive system of icy rings.",
        "fallback_style": "saturn",
    },
    {
        "id": "uranus",
        "patterns": [r"\buranus\b"],
        "wiki_en": "Uranus",
        "wiki_fr": "Uranus_(planète)",
        "nasa_q": "Uranus planet Voyager",
        "title_fr": "Uranus",
        "title_en": "Uranus",
        "caption_fr": "Géante de glaces à l'axe de rotation fortement incliné (~98°).",
        "caption_en": "Ice giant characterized by an extreme ~98° axial tilt.",
        "fallback_style": "ice",
    },
    {
        "id": "neptune",
        "patterns": [r"\bneptune\b"],
        "wiki_en": "Neptune",
        "wiki_fr": "Neptune_(planète)",
        "nasa_q": "Neptune planet Voyager",
        "title_fr": "Neptune",
        "title_en": "Neptune",
        "caption_fr": "Planète majeure la plus éloignée du Soleil, géante de glaces riche en méthane atmosphérique.",
        "caption_en": "Farthest major planet from the Sun, an ice giant with a deep blue methane-rich atmosphere.",
        "fallback_style": "ice",
    },
    {
        "id": "pluto",
        "patterns": [r"\bpluton\b", r"\bpluto\b"],
        "wiki_en": "Pluto",
        "wiki_fr": "Pluton_(planète_naine)",
        "nasa_q": "Pluto New Horizons",
        "title_fr": "Pluton",
        "title_en": "Pluto",
        "caption_fr": "Planète naine de la ceinture de Kuiper explorée par la sonde New Horizons en 2015.",
        "caption_en": "Kuiper Belt dwarf planet explored by NASA's New Horizons spacecraft in 2015.",
        "fallback_style": "moon",
    },
    {
        "id": "europa",
        "patterns": [r"\beuropa\b", r"\blune\s+europe\b"],
        "wiki_en": "Europa_(moon)",
        "wiki_fr": "Europe_(lune)",
        "nasa_q": "Europa moon Jupiter",
        "title_fr": "Europe (lune de Jupiter)",
        "title_en": "Europa (Moon of Jupiter)",
        "caption_fr": "Satellite glacé de Jupiter abritant un océan liquide sous sa croûte de glace.",
        "caption_en": "Icy moon of Jupiter harboring a subsurface liquid water ocean.",
        "fallback_style": "ice",
    },
    {
        "id": "titan",
        "patterns": [r"\btitan\b"],
        "wiki_en": "Titan_(moon)",
        "wiki_fr": "Titan_(lune)",
        "nasa_q": "Titan moon Saturn Cassini",
        "title_fr": "Titan (lune de Saturne)",
        "title_en": "Titan (Moon of Saturn)",
        "caption_fr": "Plus grande lune de Saturne, dotée d'une atmosphère dense d'azote et de lacs d'hydrocarbures.",
        "caption_en": "Saturn's largest moon, featuring a dense nitrogen atmosphere and liquid hydrocarbon lakes.",
        "fallback_style": "venus",
    },
    {
        "id": "earth",
        "patterns": [r"\bplanète\s+terre\b", r"\bla\s+terre\b", r"\bplanet\s+earth\b", r"\bthe\s+earth\b"],
        "wiki_en": "Earth",
        "wiki_fr": "Terre",
        "nasa_q": "Blue Marble Earth",
        "title_fr": "La Terre",
        "title_en": "Earth",
        "caption_fr": "Planète de référence pour les unités planétaires (1 R⊕, 1 M⊕, 1 S⊕).",
        "caption_en": "Reference planet for exoplanet units (1 R⊕, 1 M⊕, 1 S⊕).",
        "fallback_style": "ocean",
    },
    # Phénomènes & objets astrophysiques
    {
        "id": "black_hole",
        "patterns": [r"\btrous?\s+noirs?\b", r"\bblack\s+holes?\b", r"\bm87\b", r"\bsagittarius\s+a\b"],
        "wiki_en": "Black_hole",
        "wiki_fr": "Trou_noir",
        "nasa_q": "Black hole Event Horizon Telescope M87",
        "title_fr": "Trou noir",
        "title_en": "Black Hole",
        "caption_fr": "Objet astrophysique si compact que son champ gravitationnel empêche même la lumière de s'en échapper.",
        "caption_en": "Compact astrophysical object whose gravity prevents even light from escaping.",
        "fallback_style": "black_hole",
    },
    {
        "id": "nebula",
        "patterns": [r"\bnébuleuses?\b", r"\bnebulae?\b", r"\borion\b", r"\bcarina\b", r"\bpiliers\s+de\s+la\s+création\b"],
        "wiki_en": "Nebula",
        "wiki_fr": "Nébuleuse",
        "nasa_q": "Carina Nebula Webb",
        "title_fr": "Nébuleuse",
        "title_en": "Nebula",
        "caption_fr": "Nuage interstellaire de gaz et de poussières, berceau de formation d'étoiles et de systèmes planétaires.",
        "caption_en": "Interstellar cloud of gas and dust where new stars and planetary systems form.",
        "fallback_style": "nebula",
    },
    {
        "id": "milky_way",
        "patterns": [r"\bvoie\s+lactée\b", r"\bmilky\s+way\b", r"\bandromède\b", r"\bandromeda\b", r"\bgalaxies?\b", r"\bgalaxy\b"],
        "wiki_en": "Milky_Way",
        "wiki_fr": "Voie_lactée",
        "nasa_q": "Milky Way spiral galaxy",
        "title_fr": "Galaxie / Voie lactée",
        "title_en": "Galaxy / Milky Way",
        "caption_fr": "Notre galaxie spirale barrée contenant des centaines de milliards d'étoiles et d'exoplanètes.",
        "caption_en": "Our barred spiral galaxy hosting hundreds of billions of stars and exoplanets.",
        "fallback_style": "nebula",
    },
    {
        "id": "supernova",
        "patterns": [r"\bsupernovae?\b", r"\bsupernovas?\b"],
        "wiki_en": "Supernova",
        "wiki_fr": "Supernova",
        "nasa_q": "Crab Nebula supernova remnant",
        "title_fr": "Supernova",
        "title_en": "Supernova",
        "caption_fr": "Explosion cataclysmique marquant la fin de vie d'une étoile massive ou d'une naine blanche.",
        "caption_en": "Cataclysmic explosion marking the death of a massive star or white dwarf.",
        "fallback_style": "sun",
    },
    {
        "id": "eclipse",
        "patterns": [r"\béclipses?\b", r"\beclipses?\b"],
        "wiki_en": "Solar_eclipse",
        "wiki_fr": "Éclipse_solaire",
        "nasa_q": "total solar eclipse corona",
        "title_fr": "Éclipse astronomique",
        "title_en": "Astronomical Eclipse",
        "caption_fr": "Alignement céleste permettant l'occultation d'un astre par un autre.",
        "caption_en": "Celestial alignment in which one body obscures light from another.",
        "fallback_style": "black_hole",
    },
    {
        "id": "comet",
        "patterns": [r"\bcomètes?\b", r"\bcomets?\b", r"\bastéroïdes?\b", r"\basteroids?\b"],
        "wiki_en": "Comet",
        "wiki_fr": "Comète",
        "nasa_q": "Comet NEOWISE space",
        "title_fr": "Comète / Petit corps céleste",
        "title_en": "Comet / Small Solar System Body",
        "caption_fr": "Corps glacé et rocheux relique de la formation du Système solaire.",
        "caption_en": "Icy and rocky remnant from the early formation of the Solar System.",
        "fallback_style": "ice",
    },
    {
        "id": "red_dwarf",
        "patterns": [r"\bnaines?\s+rouges?\b", r"\bred\s+dwarfs?\b", r"\bétoiles?\s+m\b"],
        "wiki_en": "Red_dwarf",
        "wiki_fr": "Naine_rouge",
        "nasa_q": "red dwarf star exoplanet",
        "title_fr": "Naine rouge (type M)",
        "title_en": "Red Dwarf Star (M-type)",
        "caption_fr": "Type d'étoile le plus abondant de la Voie lactée, hôte privilégié de planètes tempérées proches.",
        "caption_en": "Most abundant star type in the Milky Way, frequent host of compact temperate systems.",
        "fallback_style": "red_dwarf_planet",
    },
    # Concepts clés des exoplanètes (uniquement si explicitement demandés dans la question)
    {
        "id": "transit_method",
        "patterns": [r"\bméthode\s+des?\s+transits?\b", r"\btransit\s+photometry\b", r"\bcomment\s+fonctionne.*transit\b", r"\bqu['’]est-ce\s+que.*transit\b"],
        "wiki_en": "Methods_of_detecting_exoplanets",
        "wiki_fr": "Méthode_des_transits",
        "nasa_q": "exoplanet transit light curve",
        "title_fr": "Méthode des transits",
        "title_en": "Transit Detection Method",
        "caption_fr": "Détection d'une exoplanète par la baisse périodique de luminosité lorsqu'elle passe devant son étoile.",
        "caption_en": "Detecting an exoplanet via the periodic dip in starlight as it crosses its host star.",
        "fallback_style": "transit",
    },
    {
        "id": "radial_velocity",
        "patterns": [r"\bvitesses?\s+radiales?\b", r"\bradial\s+velocit(?:y|ies)\b", r"\beffet\s+doppler\b"],
        "wiki_en": "Doppler_spectroscopy",
        "wiki_fr": "Méthode_des_vitesses_radiales",
        "nasa_q": "radial velocity exoplanet wobble",
        "title_fr": "Méthode des vitesses radiales",
        "title_en": "Radial Velocity Method",
        "caption_fr": "Mesure du décalage Doppler de l'étoile hôte induit par l'attraction gravitationnelle de la planète.",
        "caption_en": "Measuring the Doppler shift of a host star induced by an orbiting planet's gravitational pull.",
        "fallback_style": "sun",
    },
    {
        "id": "microlensing",
        "patterns": [r"\bmicrolentilles?\b", r"\bmicrolensing\b"],
        "wiki_en": "Gravitational_microlensing",
        "wiki_fr": "Microlentille_gravitationnelle",
        "nasa_q": "gravitational microlensing exoplanet",
        "title_fr": "Microlentille gravitationnelle",
        "title_en": "Gravitational Microlensing",
        "caption_fr": "Amplification gravitationnelle de la lumière d'une étoile d'arrière-plan révélant des planètes lointaines.",
        "caption_en": "Gravitational magnification of a background star revealing distant planetary companions.",
        "fallback_style": "black_hole",
    },
    {
        "id": "habitable_zone",
        "patterns": [r"\bzone\s+habitable\b", r"\bhabitable\s+zone\b", r"\bhabitabilité\b", r"\bhabitability\b"],
        "wiki_en": "Circumstellar_habitable_zone",
        "wiki_fr": "Zone_habitable",
        "nasa_q": "habitable zone exoplanet NASA",
        "title_fr": "Zone habitable circumstellaire",
        "title_en": "Circumstellar Habitable Zone",
        "caption_fr": "Région orbitale autour d'une étoile où l'eau liquide peut subsister durablement en surface.",
        "caption_en": "Orbital region around a star where liquid water can persist on a planetary surface.",
        "fallback_style": "ocean",
    },
    {
        "id": "radius_valley",
        "patterns": [r"\bfossé\s+des\s+rayons\b", r"\bvallée\s+des\s+rayons\b", r"\bradius\s+(?:gap|valley)\b", r"\bfulton\b"],
        "wiki_en": "Small_planet_radius_gap",
        "wiki_fr": "Fossé_de_Fulton",
        "nasa_q": "super-earth sub-neptune exoplanet",
        "title_fr": "Fossé des rayons (Fulton Gap · 1,5–2,0 R⊕)",
        "title_en": "Radius Valley (Fulton Gap · 1.5–2.0 R⊕)",
        "caption_fr": "Bimodalité séparant les super-Terres rocheuses (< 1,5 R⊕) des sous-Neptunes gazeuses (> 2,0 R⊕).",
        "caption_en": "Bimodal gap separating rocky super-Earths (< 1.5 R⊕) from volatile-rich sub-Neptunes (> 2.0 R⊕).",
        "fallback_style": "ocean",
    },
]


def detect_relevant_media(
    question: str,
    answer: str = "",
    has_figures: bool = False,
) -> dict[str, Any] | None:
    """Identifie un sujet astronomique pertinent à illustrer pour cette question/réponse.

    Retourne None si la réponse contient déjà un dashboard Plotly ou si aucun objet/concept
    astronomique illustrable n'est évoqué.
    """
    if has_figures:
        return None

    q_low = (question or "").lower()
    if not q_low.strip():
        return None

    # Exclure les requêtes purement hors-sujet ou fictives
    if any(tok in q_low for tok in ("vulcain-99", "tarte aux pommes", "recette")):
        return None

    # 1. Recherche prioritaire dans la question de l'utilisateur
    for topic in ASTRONOMY_TOPICS:
        for pat in topic["patterns"]:
            if re.search(pat, q_low, flags=re.IGNORECASE):
                return {
                    "id": topic["id"],
                    "wiki_en": topic["wiki_en"],
                    "wiki_fr": topic["wiki_fr"],
                    "nasa_q": topic["nasa_q"],
                    "title_fr": topic["title_fr"],
                    "title_en": topic["title_en"],
                    "caption_fr": topic["caption_fr"],
                    "caption_en": topic["caption_en"],
                    "fallback_style": topic["fallback_style"],
                }

    # 2. Recherche secondaire dans la réponse uniquement pour les exoplanètes/astres nommés
    a_low = (answer or "").lower()
    if a_low:
        for topic in ASTRONOMY_TOPICS[:15]:  # exoplanètes emblématiques & télescopes
            for pat in topic["patterns"]:
                if re.search(pat, a_low, flags=re.IGNORECASE):
                    return {
                        "id": topic["id"],
                        "wiki_en": topic["wiki_en"],
                        "wiki_fr": topic["wiki_fr"],
                        "nasa_q": topic["nasa_q"],
                        "title_fr": topic["title_fr"],
                        "title_en": topic["title_en"],
                        "caption_fr": topic["caption_fr"],
                        "caption_en": topic["caption_en"],
                        "fallback_style": topic["fallback_style"],
                    }

    return None


def _render_procedural_astronomy(style: str, seed_key: str, width: int = 640, height: int = 420) -> bytes:
    """Rendu astronomique local haute définition (Pillow + NumPy) garanti hors-ligne."""
    seed = int(hashlib.md5(seed_key.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)

    # Fond spatial profond étoilé
    canvas = np.zeros((height, width, 3), dtype=np.float32)
    canvas[:, :, 0] = 6.0 + 5.0 * (1.0 - yy / height)
    canvas[:, :, 1] = 10.0 + 7.0 * (1.0 - yy / height)
    canvas[:, :, 2] = 20.0 + 14.0 * (1.0 - yy / height)

    n_stars = int(width * height / 1100)
    sx = rng.integers(0, width, size=n_stars)
    sy = rng.integers(0, height, size=n_stars)
    sb = rng.uniform(0.35, 1.0, size=n_stars).astype(np.float32)
    for i in range(n_stars):
        v = 235.0 * sb[i]
        canvas[sy[i], sx[i]] = np.maximum(canvas[sy[i], sx[i]], [v * 0.92, v * 0.96, v])

    cx, cy = width * 0.50, height * 0.50
    radius = min(width, height) * 0.34
    dx = (xx - cx) / radius
    dy = (yy - cy) / radius
    r2 = dx * dx + dy * dy
    in_body = r2 <= 1.0
    nz = np.zeros_like(r2)
    nz[in_body] = np.sqrt(np.maximum(0.0, 1.0 - r2[in_body]))

    # Bruit multi-octaves pour la surface
    noise = np.zeros((height, width), dtype=np.float32)
    for ow, oh, wt in ((10, 10, 0.55), (28, 28, 0.30), (64, 64, 0.15)):
        g = rng.random((oh, ow), dtype=np.float32)
        up = Image.fromarray((g * 255).astype(np.uint8)).resize((width, height), Image.Resampling.BICUBIC)
        noise += (np.asarray(up, dtype=np.float32) / 255.0) * wt

    if style == "moon":
        # Surface lunaire réaliste : mers sombres (maria) + hauts plateaux gris clair + cratères
        lx, ly, lz = -0.45, -0.25, 0.86
        ndotl = np.clip(dx * lx + dy * ly + nz * lz, 0.03, 1.0)
        maria = np.clip((noise - 0.35) * 2.1, 0.0, 1.0)
        base_gray = 105.0 + 110.0 * maria
        surf = np.stack([base_gray * 1.01, base_gray * 1.0, base_gray * 0.97], axis=-1)
        # Cratères d'impact circulaires
        for _ in range(32):
            cr_x = float(rng.uniform(-0.78, 0.78))
            cr_y = float(rng.uniform(-0.78, 0.78))
            if cr_x * cr_x + cr_y * cr_y > 0.75:
                continue
            cr_r = float(rng.uniform(0.035, 0.14))
            d_cr = np.sqrt((dx - cr_x) ** 2 + (dy - cr_y) ** 2)
            rim = np.exp(-((d_cr - cr_r) / (cr_r * 0.22)) ** 2) * 32.0
            bowl = (d_cr < cr_r * 0.92).astype(np.float32) * (-24.0)
            delta = rim + bowl
            surf[:, :, 0] = np.clip(surf[:, :, 0] + delta, 35, 245)
            surf[:, :, 1] = np.clip(surf[:, :, 1] + delta, 35, 245)
            surf[:, :, 2] = np.clip(surf[:, :, 2] + delta, 35, 242)
        dist_r = np.sqrt(np.maximum(r2, 1e-6))
        glow = np.exp(-np.maximum(dist_r - 1.0, 0.0) * 8.0) * (dist_r >= 0.98) * 35.0
        canvas += glow[:, :, None]
        canvas[in_body] = surf[in_body] * (ndotl[in_body, None] ** 0.78)
    elif style == "black_hole":
        # Disque d'accrétion lumineux autour de l'ombre du trou noir
        dist_r = np.sqrt(np.maximum(r2, 1e-6))
        photon_ring = np.exp(-((dist_r - 1.04) / 0.09) ** 2) * 1.5
        disk_y = dy * 4.4
        disk_r = np.sqrt(dx * dx + disk_y * disk_y)
        disk = np.exp(-((disk_r - 1.65) / 0.45) ** 2) * (0.75 + 0.35 * noise)
        col_hot = np.array([255.0, 175.0, 70.0], dtype=np.float32)
        col_ring = np.array([255.0, 225.0, 155.0], dtype=np.float32)
        canvas += disk[:, :, None] * col_hot[None, None, :] * 1.15
        canvas += photon_ring[:, :, None] * col_ring[None, None, :] * 0.95
        shadow = dist_r < 0.96
        canvas[shadow] = np.array([3.0, 4.0, 8.0], dtype=np.float32)
        # Avant du disque devant l'ombre
        front_disk = (dy > 0.02) & (disk > 0.12)
        canvas[front_disk] = np.clip(canvas[front_disk] + disk[front_disk, None] * col_hot * 0.95, 0, 255)
    elif style == "sun":
        dist_r = np.sqrt(np.maximum(r2, 1e-6))
        corona = np.exp(-np.maximum(dist_r - 0.95, 0.0) * 3.5) * 0.9
        canvas += corona[:, :, None] * np.array([255.0, 130.0, 35.0], dtype=np.float32)[None, None, :]
        limb = 0.55 + 0.45 * (nz ** 0.55)
        gran = 0.78 + 0.35 * noise
        sun_col = np.stack([255.0 * limb, 195.0 * limb * gran, 65.0 * limb * gran], axis=-1)
        canvas[in_body] = np.clip(sun_col[in_body], 0, 255)
    elif style == "transit":
        # Étoile brillante traversée par une exoplanète sombre en transit
        dist_r = np.sqrt(np.maximum(r2, 1e-6))
        corona = np.exp(-np.maximum(dist_r - 0.95, 0.0) * 4.5) * 0.7
        canvas += corona[:, :, None] * np.array([255.0, 185.0, 95.0], dtype=np.float32)[None, None, :]
        limb = 0.60 + 0.40 * (nz ** 0.5)
        star_col = np.stack([255.0 * limb, 224.0 * limb, 155.0 * limb], axis=-1)
        canvas[in_body] = star_col[in_body]
        # Silhouette de la planète en transit
        pr = radius * 0.24
        p_dist = np.sqrt((xx - (cx + radius * 0.25)) ** 2 + (yy - (cy - radius * 0.08)) ** 2)
        canvas[p_dist <= pr] = np.array([10.0, 14.0, 24.0], dtype=np.float32)
    else:
        palettes = {
            "mars": ([95, 36, 22], [186, 82, 48], [235, 160, 118], [235, 120, 75], False, False),
            "venus": ([120, 86, 42], [214, 174, 102], [250, 232, 178], [248, 206, 130], False, True),
            "gas": ([84, 52, 34], [212, 148, 86], [245, 222, 188], [235, 180, 110], False, True),
            "saturn": ([118, 96, 62], [216, 192, 138], [245, 234, 198], [230, 205, 145], True, True),
            "ice": ([28, 72, 125], [88, 172, 225], [215, 244, 255], [125, 211, 252], False, True),
            "lava": ([40, 16, 20], [162, 46, 18], [255, 176, 56], [255, 110, 40], False, False),
            "red_dwarf_planet": ([62, 26, 32], [158, 76, 64], [242, 182, 146], [248, 113, 113], False, False),
            "nebula": ([36, 48, 112], [108, 76, 186], [198, 226, 255], [56, 189, 248], False, False),
            "ocean": ([16, 54, 128], [42, 138, 176], [232, 244, 252], [56, 189, 248], False, False),
        }
        c1, c2, c3, catm, has_rings, is_banded = palettes.get(style, palettes["ocean"])
        c_base = np.array(c1, dtype=np.float32)
        c_mid = np.array(c2, dtype=np.float32)
        c_hi = np.array(c3, dtype=np.float32)
        c_atmo = np.array(catm, dtype=np.float32)

        dist_r = np.sqrt(np.maximum(r2, 1e-6))
        halo = np.exp(-np.maximum(dist_r - 1.0, 0.0) * 9.0) * (dist_r >= 0.98) * 0.5
        canvas += halo[:, :, None] * c_atmo[None, None, :]

        if has_rings:
            tilt = 0.28
            rx = dx * np.cos(tilt) - dy * np.sin(tilt)
            ry = (dx * np.sin(tilt) + dy * np.cos(tilt)) * 3.1
            rr = np.sqrt(rx * rx + ry * ry)
            rb = (rr >= 1.25) & (rr <= 2.15) & (ry < 0) & (~in_body)
            ralpha = np.clip(0.55 + 0.45 * np.sin(rr * 34.0), 0.18, 0.85) * 0.7
            rcol = 0.65 * c_hi + 0.35 * c_atmo
            canvas[rb] = canvas[rb] * (1.0 - ralpha[rb, None]) + rcol * ralpha[rb, None]

        lat = np.arcsin(np.clip(dy, -1.0, 1.0))
        pat = (0.5 + 0.5 * np.sin(lat * 14.0 + noise * 4.5)) if is_banded else np.clip(noise * 1.25 - 0.1, 0.0, 1.0)
        surf = (
            (1.0 - pat[:, :, None]) * c_base[None, None, :]
            + np.clip(1.0 - np.abs(pat - 0.55) * 2.5, 0.0, 1.0)[:, :, None] * c_mid[None, None, :]
            + np.clip((pat - 0.58) * 2.4, 0.0, 1.0)[:, :, None] * c_hi[None, None, :]
        )
        ndotl = np.clip(-0.45 * dx - 0.25 * dy + 0.85 * nz, 0.04, 1.0)
        fresnel = ((1.0 - nz) ** 2.6) * np.clip(ndotl + 0.3, 0.0, 1.0)
        lit = surf * ndotl[:, :, None] + fresnel[:, :, None] * c_atmo[None, None, :] * 0.85
        canvas[in_body] = lit[in_body]

        if has_rings:
            rf = (rr >= 1.25) & (rr <= 2.15) & (ry >= 0)
            ralpha = np.clip(0.55 + 0.45 * np.sin(rr * 34.0), 0.20, 0.88) * 0.82
            rcol = 0.70 * c_hi + 0.30 * c_atmo
            canvas[rf] = canvas[rf] * (1.0 - ralpha[rf, None]) + rcol * ralpha[rf, None]

    img = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), mode="RGB")
    glow_img = img.filter(ImageFilter.GaussianBlur(radius=2))
    img = Image.blend(img, glow_img, alpha=0.10)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _normalize_image_bytes(raw: bytes, max_width: int = 760) -> bytes:
    """Valide une image téléchargée avec Pillow et la redimensionne proprement en PNG/JPEG."""
    img = Image.open(io.BytesIO(raw))
    if img.mode not in ("RGB", "RGBA"):
        img = img.convert("RGB")
    if img.width > max_width:
        ratio = max_width / float(img.width)
        img = img.resize((max_width, max(1, int(img.height * ratio))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_media_image(
    topic_id: str,
    wiki_en: str,
    wiki_fr: str,
    nasa_q: str,
    fallback_style: str,
    lang: str = "fr",
) -> tuple[bytes, str, str, bool]:
    """Récupère une image astronomique réelle (Wikipedia/Wikimedia -> NASA Images API),
    avec repli automatique sur une illustration locale hors-ligne.

    Retourne : (image_png_bytes, source_label, source_url, is_real_photo).
    """
    headers = {"User-Agent": "ExoplanetStudio/1.0 (Master2-I2A Educational Project)"}

    # 1. API REST Wikipedia / Wikimedia Commons (rapide, sans clé, images vérifiées NASA/ESA)
    wiki_candidates = (
        [("fr", wiki_fr), ("en", wiki_en)] if lang == "fr" else [("en", wiki_en), ("fr", wiki_fr)]
    )
    for w_lang, w_title in wiki_candidates:
        if not w_title:
            continue
        try:
            encoded_title = urllib.parse.quote(w_title, safe="")
            api_url = f"https://{w_lang}.wikipedia.org/api/rest_v1/page/summary/{encoded_title}"
            resp = requests.get(api_url, headers=headers, timeout=4.0)
            if resp.status_code != 200:
                continue
            data = resp.json()
            img_url = (data.get("thumbnail") or {}).get("source") or (data.get("originalimage") or {}).get("source")
            page_url = ((data.get("content_urls") or {}).get("desktop") or {}).get("page") or (
                f"https://{w_lang}.wikipedia.org/wiki/{encoded_title}"
            )
            if not img_url:
                continue
            # Demander une résolution agréable (~640px) pour les miniatures Wikimedia
            img_url_hd = re.sub(r"/\d+px-", "/640px-", img_url)
            img_resp = requests.get(img_url_hd, headers=headers, timeout=5.0)
            if img_resp.status_code != 200:
                img_resp = requests.get(img_url, headers=headers, timeout=5.0)
            if img_resp.status_code == 200 and len(img_resp.content) > 1500:
                png_bytes = _normalize_image_bytes(img_resp.content)
                src_label = f"Wikimedia Commons / Wikipedia ({w_lang.upper()})"
                return png_bytes, src_label, page_url, True
        except Exception:  # noqa: BLE001
            continue

    # 2. NASA Image and Video Library API (sans clé, domaine public NASA)
    if nasa_q:
        try:
            nasa_url = (
                "https://images-api.nasa.gov/search?"
                + urllib.parse.urlencode({"q": nasa_q, "media_type": "image", "page_size": 3})
            )
            resp = requests.get(nasa_url, headers=headers, timeout=4.5)
            if resp.status_code == 200:
                items = ((resp.json().get("collection") or {}).get("items")) or []
                for it in items:
                    links = it.get("links") or []
                    meta_list = it.get("data") or [{}]
                    nasa_id = meta_list[0].get("nasa_id", "")
                    href = next((lk.get("href") for lk in links if lk.get("href")), None)
                    if not href:
                        continue
                    img_resp = requests.get(href, headers=headers, timeout=5.0)
                    if img_resp.status_code == 200 and len(img_resp.content) > 1500:
                        png_bytes = _normalize_image_bytes(img_resp.content)
                        page_url = f"https://images.nasa.gov/details/{nasa_id}" if nasa_id else "https://images.nasa.gov/"
                        return png_bytes, "NASA Image and Video Library", page_url, True
        except Exception:  # noqa: BLE001
            pass

    # 3. Repli local procédural haute définition (garanti hors-ligne)
    png_bytes = _render_procedural_astronomy(fallback_style, seed_key=topic_id)
    fallback_label = (
        "Illustration astronomique locale (mode hors-ligne)"
        if lang == "fr"
        else "Local astronomical illustration (offline fallback)"
    )
    wiki_url = f"https://{'fr' if lang == 'fr' else 'en'}.wikipedia.org/wiki/{urllib.parse.quote(wiki_fr if lang == 'fr' else wiki_en)}"
    return png_bytes, fallback_label, wiki_url, False


def _parse_rag_passages(raw_result: Any) -> list[dict[str, Any]]:
    """Extrait la liste des passages {source, page, score, texte} depuis une trace MCP RAG.

    Gère indifféremment :
    - une liste directe de dicts Python / JSON ;
    - des blocs MCP `[{'type': 'text', 'text': '...'}]` renvoyés par langchain-mcp-adapters ;
    - une chaîne tronquée (repli regex).
    """
    if not raw_result:
        return []

    def _try_parse_str(s: str) -> Any:
        txt = s.strip()
        if txt.endswith("...[tronqué]"):
            txt = txt.rsplit("\n...[tronqué]", 1)[0].strip()
        for loader in (json.loads, ast.literal_eval):
            try:
                return loader(txt)
            except Exception:  # noqa: BLE001
                continue
        return None

    parsed: Any = _try_parse_str(raw_result) if isinstance(raw_result, str) else raw_result

    items: list[dict[str, Any]] = []
    if isinstance(parsed, dict):
        parsed = [parsed]
    if isinstance(parsed, list):
        for elem in parsed:
            if isinstance(elem, dict) and elem.get("source"):
                items.append(elem)
            elif isinstance(elem, dict) and isinstance(elem.get("text"), str):
                inner = _try_parse_str(elem["text"])
                if isinstance(inner, dict) and inner.get("source"):
                    items.append(inner)
                elif isinstance(inner, list):
                    items.extend(x for x in inner if isinstance(x, dict) and x.get("source"))

    if items:
        return [
            {
                "source": str(el["source"]),
                "page": int(el.get("page", 0) or 0),
                "score": el.get("score"),
                "texte": str(el.get("texte", "")).strip(),
                "url": str(el.get("url") or "").strip(),
            }
            for el in items
        ]

    # Repli regex si la chaîne JSON/MCP a été tronquée au milieu
    raw_str = str(raw_result).replace('\\"', '"')
    matches = re.findall(
        r"""['"]source['"]\s*:\s*['"]([^'"]+)['"][^}]*?['"]page['"]\s*:\s*(\d+)""",
        raw_str,
    )
    return [{"source": src, "page": int(pg), "score": None, "texte": ""} for src, pg in matches]


def extract_structured_sources(
    trace_outils: list[dict[str, Any]] | None,
    destination: str | None = None,
    lang: str = "fr",
) -> dict[str, Any]:
    """Construit un résumé structuré des sources consultées à partir des traces MCP.

    Retourne :
        {
            "badges": [{"label": str, "url": str, "kind": "doc" | "data"}],
            "excerpts": [{"source": str, "title": str, "page": int, "score": float | None, "texte": str, "url": str}],
        }
    """
    traces = trace_outils or []
    badges: list[dict[str, str]] = []
    seen_badges: set[str] = set()
    excerpts: list[dict[str, Any]] = []
    seen_excerpts: set[tuple[str, int]] = set()
    used_dataset_tool = False

    for tr in traces:
        outil = str(tr.get("outil") or "")
        if outil == "chercher_documentation":
            passages = _parse_rag_passages(tr.get("resultat"))
            for p in passages:
                src_file = p["source"]
                page = p["page"]
                meta = CORPUS_CATALOG.get(src_file) or {}
                short = meta.get(f"short_{lang}") or meta.get("short_en") or src_file
                title = meta.get(f"title_{lang}") or meta.get("title_en") or src_file
                url = p.get("url") or meta.get("url") or NASA_DOCS_URL
                key_ex = (src_file, page)
                if key_ex not in seen_excerpts:
                    seen_excerpts.add(key_ex)
                    excerpts.append(
                        {
                            "source": src_file,
                            "short": short,
                            "title": title,
                            "page": page,
                            "score": p.get("score"),
                            "texte": p.get("texte", ""),
                            "url": url,
                        }
                    )
                badge_lbl = f"{short} (p. {page})" if page > 0 else short
                if badge_lbl not in seen_badges:
                    seen_badges.add(badge_lbl)
                    badges.append({"label": badge_lbl, "url": url, "kind": "doc"})
        elif outil in ("resumer_dataset", "statistiques", "filtrer_et_compter"):
            used_dataset_tool = True

    if used_dataset_tool or destination in ("analyse", "visualisation"):
        ds_label = (
            "NASA Exoplanet Archive · pscomppars (6 473 exoplanètes)"
            if lang == "fr"
            else "NASA Exoplanet Archive · pscomppars (6,473 exoplanets)"
        )
        if ds_label not in seen_badges:
            seen_badges.add(ds_label)
            badges.append({"label": ds_label, "url": NASA_ARCHIVE_URL, "kind": "data"})

    return {"badges": badges, "excerpts": excerpts}
