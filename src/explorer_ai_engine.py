"""Moteur serveur de génération de dashboards IA pour la page Explorateur visuel.

Garanties :
- Assistant de choix avant génération (analyse de la demande, 12 types de graphiques avec
  icônes/mini-aperçus SVG, recommandations justifiées, types déconseillés, questions d'ambiguïté).
- Validation stricte Pydantic (extra="forbid", colonnes existantes, cohérence numérique/catégorielle,
  interdiction des axes catégoriels > 20 modalités, déduplication anti-redondance).
- Tous les chiffres, agrégations, quantiles et textes « Lecture du graphique » sont calculés
  côté serveur sur les données réelles NASA Exoplanet Archive (pscomppars).
- Sémantique couleur stricte : chaud/froid pour températures, palette accessible daltonisme
  stable par catégorie, divergente centrée sur 0 pour corrélations, repères Terre / zone habitable.
- Changement de type de graphique instantané (sans régénération LLM) et exécution < 1 s.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import html
import json
import re
from typing import Any, Literal

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from pydantic import BaseModel, ConfigDict, Field, model_validator

from data_loader import resolve_dataset_paths
from theme import apply_plotly_theme, get_tokens

PC_TO_LY: float = 3.26156
MAX_CATEGORICAL_CARDINALITY: int = 20
MAX_DONUT_SLICES: int = 6
WEBGL_SCATTER_THRESHOLD: int = 1000

ChartTypeId = Literal[
    "bar",
    "histogram",
    "donut",
    "line",
    "scatter",
    "box",
    "candlestick",
    "heatmap",
    "radar",
    "area",
    "treemap",
]

WizardChoiceId = Literal[
    "auto",
    "bar",
    "histogram",
    "donut",
    "line",
    "scatter",
    "box",
    "candlestick",
    "heatmap",
    "radar",
    "area",
    "treemap",
]

# --- Métadonnées des colonnes NASA pscomppars + colonnes dérivées serveur ---
COLUMN_META: dict[str, dict[str, Any]] = {
    "pl_eqt": {
        "kind": "numeric",
        "label_fr": "Température d'équilibre",
        "label_en": "Equilibrium temperature",
        "unit": "K",
        "is_temperature": True,
        "log_preferred": False,
        "earth_ref": 255.0,
        "earth_label_fr": "Terre (~255 K)",
        "earth_label_en": "Earth (~255 K)",
        "hz_band": (200.0, 320.0),
        "hz_label_fr": "Zone tempérée (200–320 K)",
        "hz_label_en": "Temperate zone (200–320 K)",
    },
    "pl_rade": {
        "kind": "numeric",
        "label_fr": "Rayon planétaire",
        "label_en": "Planet radius",
        "unit": "R⊕",
        "is_temperature": False,
        "log_preferred": True,
        "earth_ref": 1.0,
        "earth_label_fr": "Terre (1 R⊕)",
        "earth_label_en": "Earth (1 R⊕)",
        "hz_band": (1.5, 2.0),
        "hz_label_fr": "Fossé de Fulton (1,5–2,0 R⊕)",
        "hz_label_en": "Fulton gap (1.5–2.0 R⊕)",
    },
    "pl_bmasse": {
        "kind": "numeric",
        "label_fr": "Masse planétaire",
        "label_en": "Planet mass",
        "unit": "M⊕",
        "is_temperature": False,
        "log_preferred": True,
        "earth_ref": 1.0,
        "earth_label_fr": "Terre (1 M⊕)",
        "earth_label_en": "Earth (1 M⊕)",
    },
    "pl_orbper": {
        "kind": "numeric",
        "label_fr": "Période orbitale",
        "label_en": "Orbital period",
        "unit": "jours",
        "is_temperature": False,
        "log_preferred": True,
        "earth_ref": 365.25,
        "earth_label_fr": "Terre (365 j)",
        "earth_label_en": "Earth (365 d)",
    },
    "pl_orbsmax": {
        "kind": "numeric",
        "label_fr": "Demi-grand axe",
        "label_en": "Semi-major axis",
        "unit": "UA",
        "is_temperature": False,
        "log_preferred": True,
        "earth_ref": 1.0,
        "earth_label_fr": "Terre (1 UA)",
        "earth_label_en": "Earth (1 AU)",
    },
    "pl_insol": {
        "kind": "numeric",
        "label_fr": "Flux d'insolation",
        "label_en": "Insolation flux",
        "unit": "S⊕",
        "is_temperature": False,
        "log_preferred": True,
        "earth_ref": 1.0,
        "earth_label_fr": "Terre (1 S⊕)",
        "earth_label_en": "Earth (1 S⊕)",
        "hz_band": (0.25, 1.5),
        "hz_label_fr": "Zone habitable (0,25–1,5 S⊕)",
        "hz_label_en": "Habitable zone (0.25–1.5 S⊕)",
    },
    "pl_orbeccen": {
        "kind": "numeric",
        "label_fr": "Excentricité orbitale",
        "label_en": "Orbital eccentricity",
        "unit": "",
        "is_temperature": False,
        "log_preferred": False,
    },
    "st_teff": {
        "kind": "numeric",
        "label_fr": "Température stellaire",
        "label_en": "Stellar temperature",
        "unit": "K",
        "is_temperature": True,
        "log_preferred": False,
        "earth_ref": 5778.0,
        "earth_label_fr": "Soleil (5 778 K)",
        "earth_label_en": "Sun (5,778 K)",
    },
    "st_rad": {
        "kind": "numeric",
        "label_fr": "Rayon stellaire",
        "label_en": "Stellar radius",
        "unit": "R☉",
        "is_temperature": False,
        "log_preferred": True,
        "earth_ref": 1.0,
        "earth_label_fr": "Soleil (1 R☉)",
        "earth_label_en": "Sun (1 R☉)",
    },
    "st_mass": {
        "kind": "numeric",
        "label_fr": "Masse stellaire",
        "label_en": "Stellar mass",
        "unit": "M☉",
        "is_temperature": False,
        "log_preferred": False,
        "earth_ref": 1.0,
        "earth_label_fr": "Soleil (1 M☉)",
        "earth_label_en": "Sun (1 M☉)",
    },
    "st_met": {
        "kind": "numeric",
        "label_fr": "Métallicité stellaire",
        "label_en": "Stellar metallicity",
        "unit": "dex",
        "is_temperature": False,
        "log_preferred": False,
    },
    "st_logg": {
        "kind": "numeric",
        "label_fr": "Gravité de surface stellaire",
        "label_en": "Stellar surface gravity",
        "unit": "log g",
        "is_temperature": False,
        "log_preferred": False,
    },
    "sy_dist": {
        "kind": "numeric",
        "label_fr": "Distance du système",
        "label_en": "System distance",
        "unit": "pc",
        "is_temperature": False,
        "log_preferred": True,
    },
    "sy_dist_ly": {
        "kind": "numeric",
        "label_fr": "Distance du système",
        "label_en": "System distance",
        "unit": "années-lumière",
        "is_temperature": False,
        "log_preferred": True,
    },
    "sy_vmag": {
        "kind": "numeric",
        "label_fr": "Magnitude apparente V",
        "label_en": "Apparent V magnitude",
        "unit": "mag",
        "is_temperature": False,
        "log_preferred": False,
    },
    "sy_pnum": {
        "kind": "numeric",
        "label_fr": "Planètes dans le système",
        "label_en": "Planets in system",
        "unit": "",
        "is_temperature": False,
        "log_preferred": False,
    },
    "sy_snum": {
        "kind": "numeric",
        "label_fr": "Étoiles dans le système",
        "label_en": "Stars in system",
        "unit": "",
        "is_temperature": False,
        "log_preferred": False,
    },
    "disc_year": {
        "kind": "temporal",
        "label_fr": "Année de découverte",
        "label_en": "Discovery year",
        "unit": "année",
        "is_temperature": False,
        "log_preferred": False,
    },
    "discoverymethod": {
        "kind": "categorical",
        "label_fr": "Méthode de découverte",
        "label_en": "Discovery method",
        "unit": "",
    },
    "disc_locale": {
        "kind": "categorical",
        "label_fr": "Lieu de découverte",
        "label_en": "Discovery locale",
        "unit": "",
    },
    "disc_facility": {
        "kind": "categorical",
        "label_fr": "Observatoire / Télescope",
        "label_en": "Discovery facility",
        "unit": "",
    },
    "pl_bmassprov": {
        "kind": "categorical",
        "label_fr": "Origine de la masse",
        "label_en": "Mass provenance",
        "unit": "",
    },
    "planet_type": {
        "kind": "categorical",
        "label_fr": "Type de planète",
        "label_en": "Planet type",
        "unit": "",
    },
    "star_class": {
        "kind": "categorical",
        "label_fr": "Type d'étoile",
        "label_en": "Star spectral type",
        "unit": "",
    },
}

# Colonnes à trop forte cardinalité : JAMAIS autorisées comme axe X catégoriel
FORBIDDEN_CAT_AXIS_COLS: set[str] = {"pl_name", "hostname", "st_spectype"}

# --- Palette qualitative accessible au daltonisme (Okabe-Ito / Tol) & mapping stable ---
COLORBLIND_SAFE_PALETTE: tuple[str, ...] = (
    "#38bdf8",  # Sky blue
    "#f59e0b",  # Amber / Orange
    "#10b981",  # Bluish green / Emerald
    "#a78bfa",  # Purple / Lavender
    "#fb7185",  # Vermilion / Rose
    "#2dd4bf",  # Teal
    "#facc15",  # Yellow
    "#60a5fa",  # Blue
    "#c084fc",  # Soft violet
    "#94a3b8",  # Slate
)

CATEGORY_COLOR_MAP: dict[str, str] = {
    # Méthodes de découverte
    "Transit": "#38bdf8",
    "Radial Velocity": "#f59e0b",
    "Microlensing": "#10b981",
    "Imaging": "#a78bfa",
    "Transit Timing Variations": "#fb7185",
    "Eclipse Timing Variations": "#2dd4bf",
    "Orbital Brightness Modulation": "#facc15",
    "Pulsar Timing": "#c084fc",
    "Astrometry": "#60a5fa",
    "Disk Kinematics": "#f472b6",
    "Pulsation Timing Variations": "#818cf8",
    # Lieu de découverte
    "Space": "#38bdf8",
    "Ground": "#f59e0b",
    "Multiple Locales": "#10b981",
    # Types de planètes
    "Terrestre (< 1,25 R⊕)": "#10b981",
    "Super-Terre (1,25–2 R⊕)": "#38bdf8",
    "Sous-Neptune (2–4 R⊕)": "#818cf8",
    "Géante de glaces (4–10 R⊕)": "#f59e0b",
    "Géante gazeuse (> 10 R⊕)": "#f97316",
    "Earth-like (< 1.25 R⊕)": "#10b981",
    "Super-Earth (1.25–2 R⊕)": "#38bdf8",
    "Sub-Neptune (2–4 R⊕)": "#818cf8",
    "Ice Giant (4–10 R⊕)": "#f59e0b",
    "Gas Giant (> 10 R⊕)": "#f97316",
    # Types d'étoiles
    "M (< 3 700 K)": "#ef4444",
    "K (3 700–5 200 K)": "#f97316",
    "G (5 200–6 000 K)": "#facc15",
    "F (6 000–7 500 K)": "#38bdf8",
    "A/B/O (> 7 500 K)": "#60a5fa",
    # Origine masse
    "Mass": "#38bdf8",
    "M-R relationship": "#f59e0b",
    "Msini": "#a78bfa",
    "Msin(i)/sin(i)": "#10b981",
    # Autres
    "Autres": "#64748b",
    "Other": "#64748b",
    "Inconnu": "#64748b",
}

# Échelle séquentielle froid -> chaud pour la température (bleu -> cyan -> jaune -> orange -> rouge)
TEMPERATURE_COLORSCALE: list[list[Any]] = [
    [0.0, "#1d4ed8"],
    [0.22, "#38bdf8"],
    [0.50, "#facc15"],
    [0.76, "#f97316"],
    [1.0, "#dc2626"],
]


def get_category_color(category: str, fallback_idx: int = 0) -> str:
    """Retourne une couleur stable, cohérente et accessible daltonisme pour une catégorie donnée."""
    key = str(category or "").strip()
    if key in CATEGORY_COLOR_MAP:
        return CATEGORY_COLOR_MAP[key]
    h = int(hashlib.md5(key.encode("utf-8")).hexdigest()[:6], 16)
    return COLORBLIND_SAFE_PALETTE[(h + fallback_idx) % len(COLORBLIND_SAFE_PALETTE)]


def _temp_value_to_hex(val: float, vmin: float, vmax: float) -> str:
    """Interpole une couleur froid -> chaud (bleu -> jaune -> rouge) pour une température donnée."""
    if not np.isfinite(val) or vmax <= vmin:
        return "#38bdf8"
    t_norm = float(np.clip((val - vmin) / (vmax - vmin), 0.0, 1.0))
    stops = [
        (0.0, (29, 78, 216)),
        (0.25, (56, 189, 248)),
        (0.52, (250, 204, 21)),
        (0.78, (249, 115, 22)),
        (1.0, (220, 38, 38)),
    ]
    for i in range(len(stops) - 1):
        p0, c0 = stops[i]
        p1, c1 = stops[i + 1]
        if p0 <= t_norm <= p1:
            f = (t_norm - p0) / max(1e-9, p1 - p0)
            r = int(round(c0[0] + f * (c1[0] - c0[0])))
            g = int(round(c0[1] + f * (c1[1] - c0[1])))
            b = int(round(c0[2] + f * (c1[2] - c0[2])))
            return f"#{r:02x}{g:02x}{b:02x}"
    return "#dc2626"


def get_dataset_date_str() -> str:
    """Retourne la date du fichier de données local (NASA Exoplanet Archive)."""
    try:
        csv_path, pq_path = resolve_dataset_paths()
        target = csv_path if csv_path.exists() else pq_path
        if target.exists():
            ts = dt.datetime.fromtimestamp(target.stat().st_mtime)
            return ts.strftime("%d/%m/%Y")
    except Exception:  # noqa: BLE001
        pass
    return dt.date.today().strftime("%d/%m/%Y")


def enrich_dataframe(df: pd.DataFrame, lang: str = "fr") -> pd.DataFrame:
    """Ajoute les colonnes dérivées (`planet_type`, `star_class`, `sy_dist_ly`) sur une copie légère."""
    out = df.copy()
    is_en = lang == "en"

    if "pl_rade" in out.columns and "planet_type" not in out.columns:
        r = pd.to_numeric(out["pl_rade"], errors="coerce")
        labels = (
            [
                "Earth-like (< 1.25 R⊕)",
                "Super-Earth (1.25–2 R⊕)",
                "Sub-Neptune (2–4 R⊕)",
                "Ice Giant (4–10 R⊕)",
                "Gas Giant (> 10 R⊕)",
            ]
            if is_en
            else [
                "Terrestre (< 1,25 R⊕)",
                "Super-Terre (1,25–2 R⊕)",
                "Sous-Neptune (2–4 R⊕)",
                "Géante de glaces (4–10 R⊕)",
                "Géante gazeuse (> 10 R⊕)",
            ]
        )
        out["planet_type"] = pd.cut(
            r,
            bins=[0.0, 1.25, 2.0, 4.0, 10.0, np.inf],
            labels=labels,
            include_lowest=True,
        ).astype("object")

    if "star_class" not in out.columns:
        teff = pd.to_numeric(out["st_teff"], errors="coerce") if "st_teff" in out.columns else pd.Series(np.nan, index=out.index)
        star_labels = [
            "M (< 3 700 K)",
            "K (3 700–5 200 K)",
            "G (5 200–6 000 K)",
            "F (6 000–7 500 K)",
            "A/B/O (> 7 500 K)",
        ]
        out["star_class"] = pd.cut(
            teff,
            bins=[0.0, 3700.0, 5200.0, 6000.0, 7500.0, np.inf],
            labels=star_labels,
            include_lowest=True,
        ).astype("object")

    if "sy_dist" in out.columns and "sy_dist_ly" not in out.columns:
        out["sy_dist_ly"] = pd.to_numeric(out["sy_dist"], errors="coerce") * PC_TO_LY

    return out


# --- Catalogue complet des 12 types de graphiques (icônes SVG inline + descriptions) ---
CHART_TYPE_CATALOG: list[dict[str, Any]] = [
    {
        "id": "auto",
        "label_fr": "Laisser l'IA choisir",
        "label_en": "Let AI choose",
        "short_fr": "Sélection automatique adaptée à votre question",
        "short_en": "Automatic choice tailored to your request",
        "svg": '<svg viewBox="0 0 36 24" aria-hidden="true"><path d="M18 3l2.2 5.8L26 11l-5.8 2.2L18 19l-2.2-5.8L10 11l5.8-2.2z" fill="currentColor" opacity="0.9"/><circle cx="7" cy="6" r="1.5" fill="currentColor" opacity="0.55"/><circle cx="29" cy="18" r="1.5" fill="currentColor" opacity="0.55"/></svg>',
    },
    {
        "id": "bar",
        "label_fr": "Barres",
        "label_en": "Bar chart",
        "short_fr": "Comparaison de catégories",
        "short_en": "Compare categories",
        "svg": '<svg viewBox="0 0 36 24" aria-hidden="true"><rect x="4" y="12" width="5" height="9" rx="1" fill="currentColor" opacity="0.55"/><rect x="12" y="5" width="5" height="16" rx="1" fill="currentColor"/><rect x="20" y="9" width="5" height="12" rx="1" fill="currentColor" opacity="0.72"/><rect x="28" y="15" width="5" height="6" rx="1" fill="currentColor" opacity="0.45"/></svg>',
    },
    {
        "id": "histogram",
        "label_fr": "Histogramme",
        "label_en": "Histogram",
        "short_fr": "Distribution d'une valeur",
        "short_en": "Distribution of a value",
        "svg": '<svg viewBox="0 0 36 24" aria-hidden="true"><rect x="3" y="16" width="5" height="5" fill="#2563eb"/><rect x="8.5" y="10" width="5" height="11" fill="#38bdf8"/><rect x="14" y="4" width="5" height="17" fill="#facc15"/><rect x="19.5" y="8" width="5" height="13" fill="#f97316"/><rect x="25" y="14" width="5" height="7" fill="#ef4444"/></svg>',
    },
    {
        "id": "donut",
        "label_fr": "Circulaire / Donut",
        "label_en": "Donut / Pie",
        "short_fr": "Répartition en parts (max 6 + Autres)",
        "short_en": "Share breakdown (max 6 + Other)",
        "svg": '<svg viewBox="0 0 36 24" aria-hidden="true"><circle cx="18" cy="12" r="8" fill="none" stroke="currentColor" stroke-width="4" opacity="0.25"/><path d="M18 4a8 8 0 0 1 7.6 10.5" fill="none" stroke="#38bdf8" stroke-width="4"/><path d="M25.6 14.5a8 8 0 0 1-10.2 5" fill="none" stroke="#f59e0b" stroke-width="4"/></svg>',
    },
    {
        "id": "line",
        "label_fr": "Courbe",
        "label_en": "Line chart",
        "short_fr": "Évolution dans le temps",
        "short_en": "Trend over time",
        "svg": '<svg viewBox="0 0 36 24" aria-hidden="true"><polyline points="3,18 10,14 17,15 24,7 33,4" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/><circle cx="24" cy="7" r="2" fill="#38bdf8"/><circle cx="33" cy="4" r="2" fill="#38bdf8"/></svg>',
    },
    {
        "id": "scatter",
        "label_fr": "Nuage de points",
        "label_en": "Scatter plot",
        "short_fr": "Relation entre deux variables",
        "short_en": "Relation between two variables",
        "svg": '<svg viewBox="0 0 36 24" aria-hidden="true"><circle cx="7" cy="17" r="2" fill="#38bdf8"/><circle cx="12" cy="14" r="2" fill="#38bdf8"/><circle cx="15" cy="11" r="2" fill="#f59e0b"/><circle cx="21" cy="12" r="2" fill="#10b981"/><circle cx="25" cy="7" r="2" fill="#f59e0b"/><circle cx="30" cy="5" r="2" fill="#a78bfa"/></svg>',
    },
    {
        "id": "box",
        "label_fr": "Boîte à moustaches",
        "label_en": "Box plot",
        "short_fr": "Médiane, quartiles, valeurs extrêmes",
        "short_en": "Median, quartiles, extremes",
        "svg": '<svg viewBox="0 0 36 24" aria-hidden="true"><line x1="10" y1="4" x2="10" y2="20" stroke="currentColor" stroke-width="1.5"/><rect x="6" y="8" width="8" height="8" rx="1" fill="#38bdf8" fill-opacity="0.45" stroke="#38bdf8" stroke-width="1.5"/><line x1="6" y1="12" x2="14" y2="12" stroke="currentColor" stroke-width="1.5"/><line x1="25" y1="6" x2="25" y2="21" stroke="currentColor" stroke-width="1.5"/><rect x="21" y="10" width="8" height="7" rx="1" fill="#f59e0b" fill-opacity="0.45" stroke="#f59e0b" stroke-width="1.5"/><line x1="21" y1="13" x2="29" y2="13" stroke="currentColor" stroke-width="1.5"/></svg>',
    },
    {
        "id": "candlestick",
        "label_fr": "Chandelier",
        "label_en": "Candlestick",
        "short_fr": "Min, max, début, fin par période",
        "short_en": "Min, max, open, close per period",
        "svg": '<svg viewBox="0 0 36 24" aria-hidden="true"><line x1="9" y1="4" x2="9" y2="20" stroke="#10b981" stroke-width="1.5"/><rect x="6.5" y="8" width="5" height="7" fill="#10b981"/><line x1="18" y1="6" x2="18" y2="21" stroke="#ef4444" stroke-width="1.5"/><rect x="15.5" y="10" width="5" height="6" fill="#ef4444"/><line x1="27" y1="3" x2="27" y2="18" stroke="#10b981" stroke-width="1.5"/><rect x="24.5" y="6" width="5" height="8" fill="#10b981"/></svg>',
    },
    {
        "id": "heatmap",
        "label_fr": "Heatmap",
        "label_en": "Heatmap",
        "short_fr": "Corrélations ou croisement 2 catégories",
        "short_en": "Correlations or 2-category matrix",
        "svg": '<svg viewBox="0 0 36 24" aria-hidden="true"><rect x="4" y="3" width="8" height="5.5" rx="1" fill="#dc2626"/><rect x="14" y="3" width="8" height="5.5" rx="1" fill="#38bdf8" opacity="0.55"/><rect x="24" y="3" width="8" height="5.5" rx="1" fill="#1d4ed8"/><rect x="4" y="10" width="8" height="5.5" rx="1" fill="#38bdf8" opacity="0.55"/><rect x="14" y="10" width="8" height="5.5" rx="1" fill="#dc2626"/><rect x="24" y="10" width="8" height="5.5" rx="1" fill="#f97316"/><rect x="4" y="17" width="8" height="5.5" rx="1" fill="#1d4ed8"/><rect x="14" y="17" width="8" height="5.5" rx="1" fill="#f97316"/><rect x="24" y="17" width="8" height="5.5" rx="1" fill="#dc2626"/></svg>',
    },
    {
        "id": "radar",
        "label_fr": "Radar",
        "label_en": "Radar",
        "short_fr": "Comparaison de plusieurs planètes",
        "short_en": "Compare multiple planets",
        "svg": '<svg viewBox="0 0 36 24" aria-hidden="true"><polygon points="18,3 28,9 25,20 11,20 8,9" fill="none" stroke="currentColor" stroke-width="1" opacity="0.35"/><polygon points="18,6 25,10 22,18 13,16 12,10" fill="#38bdf8" fill-opacity="0.35" stroke="#38bdf8" stroke-width="1.5"/></svg>',
    },
    {
        "id": "area",
        "label_fr": "Aire empilée",
        "label_en": "Stacked area",
        "short_fr": "Évolution par catégorie",
        "short_en": "Evolution by category",
        "svg": '<svg viewBox="0 0 36 24" aria-hidden="true"><path d="M3 20 L11 16 L19 14 L27 9 L33 6 L33 20 Z" fill="#38bdf8" fill-opacity="0.38"/><path d="M3 20 L11 18 L19 17 L27 14 L33 12 L33 20 Z" fill="#f59e0b" fill-opacity="0.55"/></svg>',
    },
    {
        "id": "treemap",
        "label_fr": "Treemap",
        "label_en": "Treemap",
        "short_fr": "Hiérarchie (méthode, étoile, observatoire)",
        "short_en": "Hierarchy (method, star, facility)",
        "svg": '<svg viewBox="0 0 36 24" aria-hidden="true"><rect x="3" y="3" width="17" height="18" rx="1.5" fill="#38bdf8" fill-opacity="0.72"/><rect x="22" y="3" width="11" height="10" rx="1.5" fill="#f59e0b" fill-opacity="0.75"/><rect x="22" y="15" width="5" height="6" rx="1" fill="#10b981" fill-opacity="0.75"/><rect x="28" y="15" width="5" height="6" rx="1" fill="#a78bfa" fill-opacity="0.75"/></svg>',
    },
]

CHART_TYPE_LABELS_FR: dict[str, str] = {c["id"]: c["label_fr"] for c in CHART_TYPE_CATALOG}
CHART_TYPE_LABELS_EN: dict[str, str] = {c["id"]: c["label_en"] for c in CHART_TYPE_CATALOG}
CHART_TYPE_SVG_MAP: dict[str, str] = {c["id"]: c["svg"] for c in CHART_TYPE_CATALOG}


def chart_type_label(chart_type: str, lang: str = "fr") -> str:
    return (CHART_TYPE_LABELS_EN if lang == "en" else CHART_TYPE_LABELS_FR).get(chart_type, chart_type.title())


def col_name_pretty(col: str, lang: str = "fr", with_unit: bool = True) -> str:
    meta = COLUMN_META.get(col)
    if not meta:
        return col
    lbl = meta["label_en"] if lang == "en" else meta["label_fr"]
    unit = meta.get("unit") or ""
    if with_unit and unit:
        return f"{lbl} ({unit})"
    return lbl


def _fmt_int(val: int | float, lang: str = "fr") -> str:
    s = f"{int(round(val)):,}"
    return s.replace(",", "\u202f") if lang != "en" else s


def _parse_bold_parts(marked: str) -> tuple[str, list[dict[str, Any]]]:
    """Convertit un texte marqué par `**...**` en `(texte_brut_propre, liste_de_segments_bold)`
    pour un rendu DOM sûr (`createElement('strong')` + `textContent`, sans Markdown brut visible)."""
    clean_src = str(marked or "").replace("`", "")
    parts: list[dict[str, Any]] = []
    pos = 0
    for m in re.finditer(r"\*\*([^*]+)\*\*", clean_src):
        if m.start() > pos:
            parts.append({"text": clean_src[pos : m.start()], "bold": False})
        parts.append({"text": m.group(1), "bold": True})
        pos = m.end()
    if pos < len(clean_src):
        parts.append({"text": clean_src[pos:], "bold": False})
    plain = "".join(p["text"] for p in parts)
    return plain, parts


def render_reading_parts_html(parts: list[dict[str, Any]]) -> str:
    """Rend côté serveur une liste de segments `{text, bold}` en HTML échappé (`<strong>` uniquement)."""
    out: list[str] = []
    for p in parts or []:
        txt = html.escape(str(p.get("text") or ""))
        if not txt:
            continue
        out.append(f"<strong>{txt}</strong>" if p.get("bold") else txt)
    return "".join(out)


def _fmt_num(val: float, lang: str = "fr", decimals: int = 1) -> str:
    if not np.isfinite(val):
        return "—"
    if abs(val) >= 100:
        s = f"{val:,.0f}"
    elif abs(val) >= 10:
        s = f"{val:,.{min(1, decimals)}f}"
    else:
        s = f"{val:,.{decimals}f}"
    if lang != "en":
        s = s.replace(",", "\u202f").replace(".", ",")
    return s


# --- Validation stricte Pydantic des spécifications de graphiques ---
class ChartSpec(BaseModel):
    """Spécification validée côté serveur d'un graphique (extra='forbid' : rejette tout champ inconnu)."""

    model_config = ConfigDict(extra="forbid")

    chart_type: ChartTypeId
    x: str = Field(description="Colonne principale (numérique, catégorielle <= 20 modalités, temporelle ou 'corr')")
    y: str | None = Field(default=None, description="Colonne numérique secondaire ou null pour comptage/distribution")
    group_by: str | None = Field(default=None, description="Colonne catégorielle de regroupement/couleur (<= 20 modalités)")
    title: str = Field(default="", description="Titre clair avec unités")
    clip_outliers: bool = Field(default=True, description="Tronque les valeurs extrêmes au-delà du 99e percentile")
    top_n: int = Field(default=10, ge=3, le=20, description="Plafond de catégories affichées (<= 20)")
    sort_asc: bool = Field(default=False, description="Trie par ordre croissant (ex. plus petites / plus proches)")
    log_x: bool | None = Field(default=None)
    log_y: bool | None = Field(default=None)

    @model_validator(mode="after")
    def _validate_columns_and_types(self) -> "ChartSpec":
        valid_cols = set(COLUMN_META.keys()) | {"corr", "pl_name"}
        if self.x not in valid_cols:
            raise ValueError(f"Colonne x inconnue ou non autorisée : {self.x}")
        if self.x == "pl_name":
            y_is_num = bool(self.y and self.y in COLUMN_META and COLUMN_META[self.y]["kind"] == "numeric")
            if not ((self.chart_type == "bar" and y_is_num) or self.chart_type == "radar"):
                raise ValueError(f"Colonne {self.x} interdite comme axe catégoriel (trop de modalités).")
        elif self.x in FORBIDDEN_CAT_AXIS_COLS:
            raise ValueError(f"Colonne {self.x} interdite comme axe catégoriel (trop de modalités).")
        if self.y is not None and self.y not in COLUMN_META:
            raise ValueError(f"Colonne y inconnue : {self.y}")
        if self.group_by is not None:
            if self.group_by not in COLUMN_META or self.group_by in FORBIDDEN_CAT_AXIS_COLS:
                raise ValueError(f"Colonne group_by invalide : {self.group_by}")

        x_kind = "corr" if self.x == "corr" else ("identifier" if self.x == "pl_name" else COLUMN_META[self.x]["kind"])
        y_kind = COLUMN_META[self.y]["kind"] if self.y else None

        if self.chart_type == "histogram" and x_kind != "numeric":
            raise ValueError(f"Histogramme exige une colonne numérique (reçu {self.x} de type {x_kind}).")
        if self.chart_type == "bar" and x_kind not in ("categorical", "temporal", "identifier"):
            raise ValueError(f"Barres exige un axe catégoriel, temporel ou un classement borné (reçu {self.x}).")
        if self.chart_type == "scatter":
            if x_kind not in ("numeric", "temporal") or y_kind != "numeric":
                raise ValueError("Nuage de points exige deux colonnes numériques (x et y).")
        if self.chart_type == "box":
            target_kind = y_kind if self.y else x_kind
            if target_kind != "numeric":
                raise ValueError("Boîte à moustaches exige au moins une variable numérique.")
        if self.chart_type in ("line", "area", "candlestick") and x_kind not in ("temporal", "numeric"):
            raise ValueError(f"{self.chart_type} exige un axe temporel ou ordonné (ex. disc_year).")
        if self.chart_type == "donut" and x_kind != "categorical":
            raise ValueError("Donut exige une variable catégorielle (max 6 parts + Autres).")
        return self


class DashboardPlan(BaseModel):
    """Plan complet validé pour une génération de dashboard."""

    model_config = ConfigDict(extra="forbid")

    understood: str
    reasoning: str
    specs: list[ChartSpec] = Field(min_length=1, max_length=4)


def deduplicate_specs(specs: list[ChartSpec]) -> list[ChartSpec]:
    """Garantit la complémentarité : élimine tout graphique redondant (même type + même variable cible)."""
    seen_exact: set[tuple[str, str, str | None]] = set()
    seen_same_target: set[tuple[str, str]] = set()
    out: list[ChartSpec] = []
    for sp in specs:
        target = sp.y if sp.chart_type == "box" and sp.y else sp.x
        sig_exact = (sp.chart_type, sp.x, sp.y)
        sig_target = (sp.chart_type, target)
        if sig_exact in seen_exact or sig_target in seen_same_target:
            continue
        seen_exact.add(sig_exact)
        seen_same_target.add(sig_target)
        out.append(sp)
        if len(out) >= 3:
            break
    return out


# --- PARTIE 1 : Analyse de la demande pour l'assistant de choix (instantané, < 30 ms) ---
def _detect_intent_from_prompt(prompt: str) -> dict[str, Any]:
    """Analyse rapide déterministe de la demande utilisateur (variables, regroupement, intention)."""
    low = (prompt or "").lower()
    fold = (
        low.replace("é", "e")
        .replace("è", "e")
        .replace("ê", "e")
        .replace("à", "a")
        .replace("ô", "o")
        .replace("î", "i")
        .replace("û", "u")
        .replace("ç", "c")
    )

    vars_found: list[str] = []
    var_patterns: list[tuple[str, str]] = [
        ("pl_eqt", r"\b(?:pl_eqt|temp[eé]rature\w*|chaud\w*|froid\w*|kelvin|thermiqu\w*|climat|brulant\w*|glace\w*)\b"),
        ("st_teff", r"\b(?:st_teff|temp[eé]rature\s+(?:de\s+l['’])?[eé]toile|stellaire)\b"),
        ("pl_rade", r"\b(?:pl_rade|rayon\w*|taille\w*|radius|fulton|grand\w*|petit\w*|gros\w*|diametre\w*|size|big\w*|small\w*|large\w*|tiny)\b"),
        ("pl_bmasse", r"\b(?:pl_bmasse|masse\w*|poids|mass|lourd\w*|leger\w*|massi\w*|heavy|light)\b"),
        ("pl_orbper", r"\b(?:pl_orbper|p[eé]riode\w*|orbite\w*|orbital\w*)\b"),
        ("pl_insol", r"\b(?:pl_insol|insolation|flux|habitables?|zone\s+habitable)\b"),
        ("sy_dist_ly", r"\b(?:sy_dist|distance\w*|parsec|ann[eé]es?[- ]lumi[eè]re|proche\w*|lointain\w*|eloign\w*|closest|near\w*)\b"),
        ("sy_vmag", r"\b(?:sy_vmag|magnitude|luminosit[eé]|brillance)\b"),
        ("pl_orbeccen", r"\b(?:pl_orbeccen|excentricit[eé]|eccentricity)\b"),
    ]
    for col, pat in var_patterns:
        if re.search(pat, fold):
            # Si on dit "température" sans "étoile", garder pl_eqt en priorité
            if col == "st_teff" and "etoile" not in fold and "st_teff" not in fold and "stellaire" not in fold:
                continue
            if col not in vars_found:
                vars_found.append(col)

    group_by: str | None = None
    if re.search(r"\b(?:discoverymethod|m[eé]thode\w*|d[eé]tection|transit|vitesse\s+radiale)\b", fold):
        group_by = "discoverymethod"
    elif re.search(r"\b(?:disc_facility|t[eé]lescope\w*|observatoire\w*|kepler|tess)\b", fold):
        group_by = "disc_facility"
    elif re.search(r"\b(?:disc_locale|espace|sol|space|ground)\b", fold):
        group_by = "disc_locale"
    elif re.search(r"\b(?:star_class|types?\s+d['’]etoiles?|spectral\w*|naine\w*)\b", fold):
        group_by = "star_class"
    elif re.search(r"\b(?:planet_type|types?\s+de\s+plan[eè]tes?|cat[eé]gories?\s+de\s+plan[eè]tes?|g[eé]antes?|super[- ]terres?|terrestres?|sous[- ]neptunes?)\b", fold):
        group_by = "planet_type"

    wants_time = bool(re.search(r"\b(?:disc_year|[eé]volution|ann[eé]e\w*|temps|chronolog\w*|historique|tendance|d[eé]couverte\w*\s+par\s+an)\b", fold))
    wants_corr = bool(re.search(r"\b(?:corr[eé]lation\w*|matrice|heatmap|lien\s+entre\s+toutes)\b", fold))
    wants_share = bool(re.search(r"\b(?:r[eé]partition|part\w*|proportion\w*|pourcentage|camembert|donut|circulaire)\b", fold))
    wants_ranking = bool(
        re.search(
            r"\b(?:top\s*\d+|classement|palmares|record\w*|plus\s+(?:grand\w*|petit\w*|chaud\w*|froid\w*|massi\w*|lourd\w*|l[eé]g[eè]r\w*|proche\w*|lointain\w*))\b",
            fold,
        )
    )
    wants_compare = bool(re.search(r"\b(?:compar\w*|versus|\bvs\b|relation|face\s+a|en\s+fonction)\b", fold)) or wants_ranking
    wants_hierarchy = bool(re.search(r"\b(?:hi[eé]rarchie|treemap|arborescence)\b", fold))
    wants_radar = bool(re.search(r"\b(?:radar|profil\s+de\s+plan[eè]te|plusieurs\s+plan[eè]tes)\b", fold))
    wants_candle = bool(re.search(r"\b(?:chandelier|candlestick|bougie)\b", fold))
    wants_planet_entity = bool(
        re.search(
            r"\b(?:exoplan[eè]tes?|plan[eè]tes?|plantes?|mondes?|top\s*\d+|classement|"
            r"plus\s+(?:grand\w*|petit\w*|chaud\w*|froid\w*|massi\w*|lourd\w*|l[eé]g[eè]r\w*|proche\w*|lointain\w*))\b",
            fold,
        )
    )
    sort_asc = bool(re.search(r"\b(?:plus\s+(?:petit\w*|froid\w*|proche\w*|faible\w*|l[eé]g[eè]r\w*)|minimum|closest|smallest|coldest)\b", fold))
    top_m = re.search(r"\btop\s*(\d{1,2})\b", fold)
    top_n = max(3, min(20, int(top_m.group(1)))) if top_m else 12

    # Intention principale
    if wants_corr:
        intent = "correlation"
    elif wants_time and (not vars_found or (len(vars_found) == 1 and not wants_compare)):
        intent = "evolution"
    elif wants_share and group_by and not vars_found:
        intent = "share"
    elif group_by and (not vars_found or (len(vars_found) == 1 and wants_compare)):
        intent = "category_compare"
    elif len(vars_found) >= 2 and (wants_compare or not wants_share):
        intent = "relation"
    elif len(vars_found) == 1 and not group_by and (wants_compare or wants_radar or wants_ranking) and wants_planet_entity:
        intent = "planet_compare"
    elif vars_found:
        intent = "distribution"
    else:
        intent = "ambiguous"

    return {
        "intent": intent,
        "vars_found": vars_found,
        "primary_var": vars_found[0] if vars_found else None,
        "secondary_var": vars_found[1] if len(vars_found) >= 2 else None,
        "group_by": group_by,
        "wants_time": wants_time,
        "wants_corr": wants_corr,
        "wants_share": wants_share,
        "wants_compare": wants_compare,
        "wants_hierarchy": wants_hierarchy,
        "wants_radar": wants_radar,
        "wants_candle": wants_candle,
        "sort_asc": sort_asc,
        "top_n": top_n,
    }


def analyze_prompt_for_wizard(
    prompt: str,
    df_full: pd.DataFrame,
    df_filtered: pd.DataFrame | None = None,
    lang: str = "fr",
) -> dict[str, Any]:
    """Construit l'état complet de l'assistant de choix avant génération (Partie 1)."""
    info = _detect_intent_from_prompt(prompt)
    intent = info["intent"]
    pvar = info["primary_var"]
    svar = info["secondary_var"]
    grp = info["group_by"]
    is_en = lang == "en"
    total_n = len(df_full)

    def _valid_count(col: str | None) -> int:
        if not col:
            return total_n
        if col in df_full.columns:
            return int(df_full[col].notna().sum())
        if col == "sy_dist_ly" and "sy_dist" in df_full.columns:
            return int(df_full["sy_dist"].notna().sum())
        if col == "planet_type" and "pl_rade" in df_full.columns:
            return int(df_full["pl_rade"].notna().sum())
        if col == "star_class" and "st_teff" in df_full.columns:
            return int(df_full["st_teff"].notna().sum())
        return total_n

    recommended: list[dict[str, str]] = []
    discouraged: dict[str, str] = {}

    if intent == "planet_compare" and pvar:
        n_val = _fmt_int(_valid_count(pvar), lang)
        p_lbl = col_name_pretty(pvar, lang, with_unit=False)
        understood = (
            f"Comparison of exoplanets by {p_lbl.lower()} (`{pvar}`) — {n_val} measured planets out of {_fmt_int(total_n, lang)}"
            if is_en
            else f"Comparaison des exoplanètes selon leur {p_lbl.lower()} (`{pvar}`) — {n_val} planètes mesurées sur {_fmt_int(total_n, lang)}"
        )
        recommended = [
            {
                "id": "bar",
                "reason": (
                    f"Directly compares named exoplanets (Top 12) with their exact {p_lbl.lower()} values and Earth reference."
                    if is_en
                    else f"Compare directement les noms de planètes (Top 12) avec leurs valeurs exactes de {p_lbl.lower()} et le repère Terre."
                ),
            },
            {
                "id": "box",
                "reason": (
                    "Compares medians, quartiles, and extremes across planet types."
                    if is_en
                    else "Compare les médianes, quartiles et extrêmes par type de planète."
                ),
            },
            {
                "id": "radar",
                "reason": (
                    "Compares multi-variable profiles across representative planets."
                    if is_en
                    else "Compare le profil multi-critères de plusieurs planètes."
                ),
            },
        ]
        discouraged = {
            "donut": "Not suited for comparing numeric values across planets." if is_en else "Déconseillé pour comparer une valeur numérique entre planètes.",
            "treemap": "Better suited for categorical hierarchies." if is_en else "Peu adapté à une comparaison numérique directe entre planètes.",
        }
        auto_expl = (
            "Will generate a sorted Bar chart of named planets + a Box plot by planet type."
            if is_en
            else "Générera un graphique en Barres comparant des planètes nommées + une Boîte à moustaches par type de planète."
        )
    elif intent == "distribution" and pvar:
        n_val = _fmt_int(_valid_count(pvar), lang)
        p_lbl = col_name_pretty(pvar, lang, with_unit=False)
        understood = (
            f"{p_lbl} (`{pvar}`) — {n_val} known values out of {_fmt_int(total_n, lang)}"
            if is_en
            else f"{p_lbl} (`{pvar}`) — {n_val} valeurs connues sur {_fmt_int(total_n, lang)}"
        )
        default_group = grp or "planet_type"
        g_lbl = col_name_pretty(default_group, lang, with_unit=False).lower()
        recommended = [
            {
                "id": "histogram",
                "reason": (
                    f"Ideal to see how {n_val} values of {col_name_pretty(pvar, lang, False).lower()} are distributed (median, spread)."
                    if is_en
                    else f"Idéal pour voir comment se répartissent {n_val} mesures de {col_name_pretty(pvar, lang, False).lower()} (médiane, dispersion)."
                ),
            },
            {
                "id": "box",
                "reason": (
                    f"Compares median, quartiles, and extremes across {g_lbl}."
                    if is_en
                    else f"Compare la médiane, les quartiles et les valeurs extrêmes par {g_lbl}."
                ),
            },
        ]
        if info["wants_time"]:
            recommended.append(
                {
                    "id": "line",
                    "reason": "Shows how the median value evolved by discovery year." if is_en else "Montre l'évolution de la médiane par année de découverte.",
                }
            )
        discouraged = {
            "donut": "Not suited for a continuous numeric variable." if is_en else "Déconseillé pour une variable continue.",
            "treemap": "Better suited for categorical hierarchies than a single continuous variable." if is_en else "Peu adapté à une seule variable continue sans hiérarchie.",
        }
        auto_expl = (
            "Will generate a Histogram + Box plot by planet type, with outliers handled cleanly."
            if is_en
            else f"Générera un Histogramme + une Boîte à moustaches par {g_lbl}, avec gestion explicite des valeurs extrêmes."
        )
    elif intent == "relation" and pvar and svar:
        p_lbl = col_name_pretty(pvar, lang, True)
        s_lbl = col_name_pretty(svar, lang, True)
        understood = (
            f"You want to compare {p_lbl} (`{pvar}`) against {s_lbl} (`{svar}`)."
            if is_en
            else f"Vous voulez analyser la relation entre {p_lbl.lower()} (`{pvar}`) et {s_lbl.lower()} (`{svar}`)."
        )
        recommended = [
            {
                "id": "scatter",
                "reason": "Directly reveals trends, regimes, and clusters between two numeric variables." if is_en else "Montre directement la corrélation, les régimes physiques et les groupes entre deux variables numériques.",
            },
            {
                "id": "box",
                "reason": "Summarizes median and spread across planet classes." if is_en else "Synthétise la médiane et la dispersion par catégorie de planète.",
            },
            {
                "id": "heatmap",
                "reason": "Quantifies linear correlations across related planetary parameters." if is_en else "Quantifie les corrélations chiffrées avec les variables associées.",
            },
        ]
        discouraged = {
            "donut": "Cannot represent a 2-variable numeric relation." if is_en else "Déconseillé pour croiser deux variables continues.",
        }
        auto_expl = (
            "Will generate a WebGL Scatter plot (markers only, log axes when needed) + complementary Box plot."
            if is_en
            else "Générera un Nuage de points WebGL (marqueurs seuls, échelle log si nécessaire) + Boîte à moustaches complémentaire."
        )
    elif intent in ("share", "category_compare"):
        cat_col = grp or "discoverymethod"
        c_lbl = col_name_pretty(cat_col, lang, False)
        if pvar and intent == "category_compare":
            p_lbl = col_name_pretty(pvar, lang, False).lower()
            understood = (
                f"You want to compare {p_lbl} (`{pvar}`) by {c_lbl.lower()} (`{cat_col}`)."
                if is_en
                else f"Vous voulez comparer {p_lbl} (`{pvar}`) par {c_lbl.lower()} (`{cat_col}`)."
            )
            recommended = [
                {
                    "id": "bar",
                    "reason": f"Compares median {p_lbl} across {c_lbl.lower()}." if is_en else f"Compare la médiane de {p_lbl} selon {c_lbl.lower()}.",
                },
                {
                    "id": "box",
                    "reason": "Shows median, quartiles, and spread per category." if is_en else "Affiche médiane, quartiles et dispersion par catégorie.",
                },
            ]
            auto_expl = "Will generate a Bar chart + Box plot by category." if is_en else f"Générera un graphique en Barres + une Boîte à moustaches par {c_lbl.lower()}."
        else:
            understood = (
                f"You want to analyze exoplanets broken down by {c_lbl.lower()} (`{cat_col}`)."
                if is_en
                else f"Vous voulez analyser la répartition des exoplanètes par {c_lbl.lower()} (`{cat_col}`)."
            )
            if intent == "share":
                recommended = [
                    {
                        "id": "donut",
                        "reason": "Highlights the share of each category (top 6 + Other)." if is_en else "Met en évidence la part relative de chaque catégorie (6 parts max + Autres).",
                    },
                    {
                        "id": "bar",
                        "reason": "Allows exact sorted comparison of planet counts." if is_en else "Permet une comparaison exacte et triée des effectifs.",
                    },
                    {
                        "id": "treemap",
                        "reason": "Visualizes hierarchical breakdown (e.g. method and locale)." if is_en else "Visualise la hiérarchie (ex. méthode puis lieu de découverte).",
                    },
                ]
                auto_expl = "Will generate a Donut (max 6 slices + Other) + sorted horizontal Bar chart." if is_en else "Générera un Donut (6 parts max + Autres) + Barres horizontales triées."
            else:
                recommended = [
                    {
                        "id": "bar",
                        "reason": "Sorted bars make category ranking immediate to read." if is_en else "Les barres triées rendent le classement des catégories immédiatement lisible.",
                    },
                    {
                        "id": "donut",
                        "reason": "Shows each category's percentage share (max 6 + Other)." if is_en else "Affiche la part en pourcentage de chaque catégorie (6 parts max + Autres).",
                    },
                ]
                auto_expl = "Will generate sorted Bar chart + Donut chart with stable category colors." if is_en else "Générera un graphique en Barres triées + un Donut aux couleurs de catégories stables."
        discouraged = {
            "histogram": "Histograms are for continuous numeric values, not categories." if is_en else "Déconseillé pour une variable catégorielle (réservé aux variables continues).",
            "scatter": "Scatter plots require two numeric axes." if is_en else "Déconseillé sans deux variables numériques.",
        }
    elif intent == "evolution":
        if pvar:
            p_lbl = col_name_pretty(pvar, lang, False).lower()
            understood = (
                f"You want to track how {p_lbl} (`{pvar}`) evolved over discovery years (`disc_year`)."
                if is_en
                else f"Vous voulez suivre l'évolution de {p_lbl} (`{pvar}`) par année de découverte (`disc_year`)."
            )
            recommended = [
                {
                    "id": "line",
                    "reason": f"Tracks annual median {p_lbl} over time." if is_en else f"Suit l'évolution annuelle de la médiane de {p_lbl}.",
                },
                {
                    "id": "candlestick",
                    "reason": "Shows annual Min, Q1, Median, Q3, and Max." if is_en else "Montre Min, Q1, Médiane, Q3 et Max chaque année.",
                },
            ]
            auto_expl = f"Will generate a Line chart of {p_lbl} over time + Candlestick." if is_en else f"Générera une Courbe d'évolution de {p_lbl} + un Chandelier annuel."
        else:
            understood = (
                "You want to track how exoplanet discoveries evolved over time (`disc_year`)."
                if is_en
                else "Vous voulez visualiser l'évolution des découvertes d'exoplanètes dans le temps (`disc_year`)."
            )
            recommended = [
                {
                    "id": "line",
                    "reason": "Clearly displays annual discovery growth and peak years." if is_en else "Montre clairement l'évolution annuelle et les pics de découvertes.",
                },
                {
                    "id": "area",
                    "reason": "Breaks down yearly evolution by discovery method." if is_en else "Décompose l'évolution annuelle par méthode de découverte.",
                },
                {
                    "id": "candlestick",
                    "reason": "Shows yearly open/close progression (previous vs current year) and extremes." if is_en else "Montre la progression annuelle (début/fin d'année, hausses/baisses) par période.",
                },
            ]
            auto_expl = "Will generate a Line chart of annual discoveries + Stacked Area by discovery method." if is_en else "Générera une Courbe d'évolution annuelle + une Aire empilée par méthode de découverte."
        discouraged = {
            "donut": "Not suited for chronological evolution across 30+ years." if is_en else "Déconseillé pour une évolution chronologique sur plus de 30 ans.",
            "radar": "Not suited for a time series evolution." if is_en else "Déconseillé pour une évolution dans le temps (réservé aux profils multi-variables).",
        }
    elif intent == "correlation":
        understood = (
            "You want to explore correlations between planetary and stellar physical variables."
            if is_en
            else "Vous voulez explorer les corrélations entre les variables physiques planétaires et stellaires."
        )
        recommended = [
            {
                "id": "heatmap",
                "reason": "Displays all Pearson correlations with a diverging scale centered on 0." if is_en else "Affiche toutes les corrélations avec une échelle divergente centrée sur 0 et les valeurs exactes.",
            },
            {
                "id": "scatter",
                "reason": "Inspects the strongest numeric pair in detail." if is_en else "Permet d'inspecter en détail la paire numérique la plus corrélée.",
            },
        ]
        discouraged = {
            "donut": "Cannot represent numeric correlations." if is_en else "Déconseillé pour des corrélations numériques.",
        }
        auto_expl = "Will generate a Correlation Heatmap (diverging scale) + WebGL Scatter of the strongest pair." if is_en else "Générera une Heatmap de corrélations (échelle divergente) + Nuage de points de la paire la plus corrélée."
    else:
        understood = (
            f"Your request \"{prompt.strip()}\" is broad — pick a variable and chart type below, or let the AI choose an overview."
            if is_en
            else f"Votre demande « {prompt.strip()} » peut s'explorer sous plusieurs angles : précisez une variable ou laissez l'IA choisir une vue d'ensemble."
        )
        recommended = [
            {
                "id": "histogram",
                "reason": "Explores the distribution of a key physical variable." if is_en else "Explore la distribution d'une variable physique clé (température, rayon…).",
            },
            {
                "id": "bar",
                "reason": "Compares exoplanet counts across discovery methods." if is_en else "Compare les effectifs par méthode de découverte.",
            },
            {
                "id": "line",
                "reason": "Tracks discoveries over time." if is_en else "Suit l'évolution des découvertes par année.",
            },
        ]
        auto_expl = "Will build a balanced 2-chart overview (annual trend + discovery methods)." if is_en else "Générera une vue d'ensemble équilibrée (évolution annuelle + méthodes de découverte)."

    is_ambiguous = intent in ("ambiguous", "distribution")
    default_var = pvar or "pl_eqt"
    default_group = grp or ("discoverymethod" if intent in ("share", "category_compare", "evolution") else "planet_type")

    return {
        "prompt": prompt.strip(),
        "intent": intent,
        "understood": understood,
        "primary_var": default_var,
        "has_explicit_var": bool(pvar),
        "secondary_var": svar,
        "group_by": default_group,
        "sort_asc": bool(info.get("sort_asc", False)),
        "top_n": int(info.get("top_n") or 12),
        "is_ambiguous": is_ambiguous,
        "recommended": recommended,
        "recommended_ids": [r["id"] for r in recommended],
        "discouraged": discouraged,
        "auto_explanation": auto_expl,
        "total_rows": total_n,
        "filtered_rows": len(df_filtered) if df_filtered is not None else total_n,
    }


def build_specs_from_wizard(
    *,
    prompt: str,
    selected_types: list[str],
    primary_var: str = "pl_eqt",
    secondary_var: str | None = None,
    group_by: str = "planet_type",
    clip_outliers: bool = True,
    lang: str = "fr",
    wizard_info: dict[str, Any] | None = None,
) -> DashboardPlan:
    """Construit et valide (Pydantic) un `DashboardPlan` sans redondance à partir du choix utilisateur."""
    info = wizard_info or _detect_intent_from_prompt(prompt)
    intent = info.get("intent", "distribution")
    pvar = primary_var if primary_var in COLUMN_META else "pl_eqt"
    svar = secondary_var if (secondary_var and secondary_var in COLUMN_META and secondary_var != pvar) else None
    grp = group_by if (group_by in COLUMN_META and group_by not in FORBIDDEN_CAT_AXIS_COLS) else "planet_type"

    chosen = [c for c in (selected_types or []) if c in CHART_TYPE_LABELS_FR and c != "auto"]
    if not chosen:
        # Option par défaut « Laisser l'IA choisir »
        rec_ids = info.get("recommended_ids") or []
        chosen = list(rec_ids[:2]) if rec_ids else ["histogram", "box"]

    # Associer une 2e variable cohérente si scatter demandé avec 1 seule variable
    default_pair_map = {
        "pl_eqt": "pl_insol",
        "pl_rade": "pl_bmasse",
        "pl_bmasse": "pl_rade",
        "pl_orbper": "pl_rade",
        "pl_insol": "pl_eqt",
        "sy_dist_ly": "sy_vmag",
        "st_teff": "pl_eqt",
    }

    raw_specs: list[ChartSpec] = []
    for ct in chosen[:3]:
        if ct == "histogram":
            x_col = pvar if COLUMN_META[pvar]["kind"] == "numeric" else "pl_eqt"
            raw_specs.append(
                ChartSpec(
                    chart_type="histogram",
                    x=x_col,
                    y=None,
                    group_by=None,
                    clip_outliers=clip_outliers,
                )
            )
        elif ct == "box":
            y_col = pvar if COLUMN_META[pvar]["kind"] == "numeric" else "pl_eqt"
            x_cat = grp if COLUMN_META[grp]["kind"] == "categorical" else "planet_type"
            raw_specs.append(
                ChartSpec(
                    chart_type="box",
                    x=x_cat,
                    y=y_col,
                    group_by=x_cat,
                    clip_outliers=clip_outliers,
                )
            )
        elif ct == "donut":
            x_cat = grp if COLUMN_META[grp]["kind"] == "categorical" else "discoverymethod"
            raw_specs.append(
                ChartSpec(
                    chart_type="donut",
                    x=x_cat,
                    y=None,
                    group_by=x_cat,
                    top_n=MAX_DONUT_SLICES,
                    clip_outliers=clip_outliers,
                )
            )
        elif ct == "bar":
            if intent == "planet_compare" and COLUMN_META[pvar]["kind"] == "numeric" and grp == "planet_type":
                raw_specs.append(
                    ChartSpec(
                        chart_type="bar",
                        x="pl_name",
                        y=pvar,
                        group_by="planet_type",
                        top_n=int(info.get("top_n") or 12),
                        sort_asc=bool(info.get("sort_asc", False)),
                        clip_outliers=clip_outliers,
                    )
                )
            elif intent == "category_compare" and info.get("has_explicit_var", False) and COLUMN_META[pvar]["kind"] == "numeric":
                x_cat = grp if COLUMN_META[grp]["kind"] == "categorical" else "discoverymethod"
                raw_specs.append(
                    ChartSpec(
                        chart_type="bar",
                        x=x_cat,
                        y=pvar,
                        group_by=x_cat,
                        top_n=12,
                        clip_outliers=clip_outliers,
                    )
                )
            elif intent in ("share", "category_compare", "evolution") or COLUMN_META[pvar]["kind"] != "numeric":
                x_cat = grp if COLUMN_META[grp]["kind"] == "categorical" else "discoverymethod"
                raw_specs.append(
                    ChartSpec(
                        chart_type="bar",
                        x=x_cat,
                        y=None,
                        group_by=x_cat,
                        top_n=12,
                        clip_outliers=clip_outliers,
                    )
                )
            else:
                x_cat = grp if COLUMN_META[grp]["kind"] == "categorical" else "planet_type"
                raw_specs.append(
                    ChartSpec(
                        chart_type="bar",
                        x=x_cat,
                        y=pvar,
                        group_by=x_cat,
                        top_n=12,
                        clip_outliers=clip_outliers,
                    )
                )
        elif ct == "scatter":
            x_num = pvar if COLUMN_META[pvar]["kind"] == "numeric" else "pl_orbper"
            y_num = svar or default_pair_map.get(x_num, "pl_rade")
            if y_num == x_num:
                y_num = "pl_rade" if x_num != "pl_rade" else "pl_bmasse"
            raw_specs.append(
                ChartSpec(
                    chart_type="scatter",
                    x=x_num,
                    y=y_num,
                    group_by=grp if COLUMN_META[grp]["kind"] == "categorical" else "discoverymethod",
                    clip_outliers=clip_outliers,
                )
            )
        elif ct in ("line", "area", "candlestick"):
            has_pvar_in_prompt = bool(info.get("has_explicit_var", bool(info.get("primary_var"))))
            y_target = (
                pvar
                if (
                    ((intent == "distribution") or (intent == "evolution" and has_pvar_in_prompt))
                    and COLUMN_META[pvar]["kind"] == "numeric"
                    and ct != "area"
                )
                else None
            )
            g_col = grp if (ct == "area" and COLUMN_META[grp]["kind"] == "categorical") else ("discoverymethod" if ct == "area" else None)
            raw_specs.append(
                ChartSpec(
                    chart_type=ct,
                    x="disc_year",
                    y=y_target,
                    group_by=g_col,
                    clip_outliers=clip_outliers,
                )
            )
        elif ct == "heatmap":
            if intent in ("share", "category_compare"):
                raw_specs.append(
                    ChartSpec(
                        chart_type="heatmap",
                        x=grp if COLUMN_META[grp]["kind"] == "categorical" else "discoverymethod",
                        y="planet_type" if grp != "planet_type" else "disc_locale",
                        clip_outliers=clip_outliers,
                    )
                )
            else:
                raw_specs.append(
                    ChartSpec(
                        chart_type="heatmap",
                        x="corr",
                        y=None,
                        clip_outliers=clip_outliers,
                    )
                )
        elif ct == "radar":
            raw_specs.append(
                ChartSpec(
                    chart_type="radar",
                    x="pl_name" if intent == "planet_compare" else (pvar if COLUMN_META[pvar]["kind"] == "numeric" else "pl_eqt"),
                    y=pvar if (intent == "planet_compare" and COLUMN_META[pvar]["kind"] == "numeric") else None,
                    group_by="planet_type",
                    clip_outliers=clip_outliers,
                )
            )
        elif ct == "treemap":
            x_cat = grp if COLUMN_META[grp]["kind"] == "categorical" else "discoverymethod"
            y_cat = "disc_locale" if x_cat != "disc_locale" else "planet_type"
            raw_specs.append(
                ChartSpec(
                    chart_type="treemap",
                    x=x_cat,
                    y=y_cat,
                    group_by=x_cat,
                    top_n=10,
                    clip_outliers=clip_outliers,
                )
            )

    specs = deduplicate_specs(raw_specs)
    if not specs:
        specs = [ChartSpec(chart_type="histogram", x="pl_eqt", clip_outliers=clip_outliers)]

    type_names = ", ".join(chart_type_label(s.chart_type, lang) for s in specs)
    used_cols = sorted(
        {
            c
            for sp in specs
            for c in (sp.x, sp.y, sp.group_by)
            if c and c != "corr"
        }
    )
    cols_md = ", ".join(f"`{c}`" for c in used_cols)
    understood = info.get("understood") or f"Analyse de « {prompt.strip()} »."
    reasoning = (
        f"Choix retenu : {type_names}. Colonnes exploitées : {cols_md}. "
        "Tous les effectifs, quantiles et agrégations sont calculés côté serveur sur les données réelles NASA (`pscomppars`)."
        if lang != "en"
        else f"Selected charts: {type_names}. Columns used: {cols_md}. "
        "All counts, quantiles, and aggregations are computed server-side from real NASA (`pscomppars`) data."
    )
    return DashboardPlan(understood=understood, reasoning=reasoning, specs=specs)


# --- PARTIE 1 & 2 : Cohérence serveur, synthèse claire (3 lignes) et récap structuré ---
INTENT_COMPATIBLE_TYPES: dict[str, tuple[str, ...]] = {
    "evolution": ("line", "area", "bar", "candlestick"),
    "distribution": ("histogram", "box"),
    "planet_compare": ("bar", "box", "radar", "histogram"),
    "share": ("donut", "bar", "treemap"),
    "category_compare": ("bar", "donut", "treemap"),
    "relation": ("scatter", "heatmap", "box"),
    "correlation": ("heatmap", "scatter"),
    "ambiguous": ("line", "bar", "histogram", "donut", "scatter", "box", "area", "heatmap", "treemap", "candlestick", "radar"),
}

_INTENT_DEFAULT_SPEC_BUILDER: dict[str, str] = {
    "evolution": "line",
    "distribution": "histogram",
    "planet_compare": "bar",
    "share": "donut",
    "category_compare": "bar",
    "relation": "scatter",
    "correlation": "heatmap",
    "ambiguous": "line",
}

_INTENT_CONTEXT_FR: dict[str, str] = {
    "evolution": "une évolution dans le temps",
    "distribution": "une distribution de variable continue",
    "planet_compare": "une comparaison de planètes",
    "share": "une répartition en parts",
    "category_compare": "une comparaison de catégories",
    "relation": "une relation entre deux variables",
    "correlation": "une analyse de corrélations",
}

_INTENT_CONTEXT_EN: dict[str, str] = {
    "evolution": "a trend over time",
    "distribution": "a continuous distribution",
    "planet_compare": "a planet comparison",
    "share": "a share breakdown",
    "category_compare": "a category comparison",
    "relation": "a relationship between two variables",
    "correlation": "a correlation analysis",
}


def verify_plan_coherence(
    *,
    intent: str,
    specs: list[ChartSpec],
    user_explicit: bool,
    primary_var: str = "pl_eqt",
    secondary_var: str | None = None,
    group_by: str = "discoverymethod",
    clip_outliers: bool = True,
    lang: str = "fr",
) -> tuple[list[ChartSpec], list[dict[str, Any]]]:
    """Vérifie côté serveur la cohérence entre l'intention, le type de graphique et les colonnes.

    - Si choix automatique (IA) et incohérence détectée : régénération silencieuse (2 essais) puis repli adapté.
    - Si choix explicite peu adapté (ex. Radar sur une évolution temporelle) : respecte le choix mais
      renvoie une note d'avertissement claire + un bouton « Passer en courbe » (ou type idéal).
    """
    is_en = lang == "en"
    allowed = INTENT_COMPATIBLE_TYPES.get(intent, INTENT_COMPATIBLE_TYPES["ambiguous"])
    ideal_type = _INTENT_DEFAULT_SPEC_BUILDER.get(intent, "line")

    def _build_ideal_spec() -> ChartSpec:
        if ideal_type == "line":
            return ChartSpec(chart_type="line", x="disc_year", y=None, clip_outliers=clip_outliers)
        if ideal_type == "histogram":
            col = primary_var if COLUMN_META.get(primary_var, {}).get("kind") == "numeric" else "pl_eqt"
            return ChartSpec(chart_type="histogram", x=col, clip_outliers=clip_outliers)
        if ideal_type == "donut":
            cat = group_by if COLUMN_META.get(group_by, {}).get("kind") == "categorical" else "discoverymethod"
            return ChartSpec(chart_type="donut", x=cat, group_by=cat, top_n=MAX_DONUT_SLICES)
        if ideal_type == "bar":
            if intent == "planet_compare" and COLUMN_META.get(primary_var, {}).get("kind") == "numeric":
                return ChartSpec(chart_type="bar", x="pl_name", y=primary_var, group_by="planet_type", top_n=12, clip_outliers=clip_outliers)
            cat = group_by if COLUMN_META.get(group_by, {}).get("kind") == "categorical" else "discoverymethod"
            return ChartSpec(chart_type="bar", x=cat, group_by=cat, top_n=12)
        if ideal_type == "scatter":
            x_c = primary_var if COLUMN_META.get(primary_var, {}).get("kind") == "numeric" else "pl_orbper"
            y_c = secondary_var if (secondary_var and COLUMN_META.get(secondary_var, {}).get("kind") == "numeric" and secondary_var != x_c) else ("pl_rade" if x_c != "pl_rade" else "pl_bmasse")
            return ChartSpec(chart_type="scatter", x=x_c, y=y_c, group_by="discoverymethod", clip_outliers=clip_outliers)
        if ideal_type == "heatmap":
            return ChartSpec(chart_type="heatmap", x="corr")
        return ChartSpec(chart_type="line", x="disc_year")

    # Cas 1 : choix automatique -> aucune incohérence tolérée (2 essais silencieux puis repli idéal)
    if not user_explicit:
        clean_specs: list[ChartSpec] = []
        for sp in specs:
            cur = sp
            for _attempt in range(2):
                if cur.chart_type in allowed and not (intent == "evolution" and cur.x != "disc_year"):
                    break
                cur = _build_ideal_spec()
            if cur.chart_type not in allowed or (intent == "evolution" and cur.x != "disc_year"):
                cur = _build_ideal_spec()
            clean_specs.append(cur)
        clean_specs = deduplicate_specs(clean_specs) or [_build_ideal_spec()]
        return clean_specs, []

    # Cas 2 : choix explicite utilisateur -> respecter le choix, mais signaler tout type peu adapté
    warnings: list[dict[str, Any]] = []
    ctx_txt = (_INTENT_CONTEXT_EN if is_en else _INTENT_CONTEXT_FR).get(intent, "")
    ideal_lbl = chart_type_label(ideal_type, lang).lower()
    for idx, sp in enumerate(specs):
        is_unsuited = sp.chart_type not in allowed
        if is_unsuited and ctx_txt:
            cur_lbl = chart_type_label(sp.chart_type, lang).lower()
            article = "un" if ideal_type in ("histogram", "donut", "scatter", "candlestick", "treemap", "radar") else "une"
            if ideal_type == "bar":
                article = "un graphique en"
            msg = (
                f"A {cur_lbl} is not well suited for {ctx_txt}; a {ideal_lbl} would be clearer."
                if is_en
                else f"Le {cur_lbl} convient mal à {ctx_txt} ; {article} {ideal_lbl} serait plus lisible."
            )
            btn_lbl = f"Switch to {ideal_lbl}" if is_en else f"Passer en {ideal_lbl}"
            warnings.append(
                {
                    "chart_idx": idx,
                    "current_type": sp.chart_type,
                    "suggested_type": ideal_type,
                    "message": msg,
                    "button_label": btn_lbl,
                }
            )
    return specs, warnings


def _describe_single_artifact_plain(art: dict[str, Any], lang: str = "fr") -> tuple[str, str]:
    """Décrit un graphique en langage simple (sans nom technique brut) et donne une courte raison (1 ligne)."""
    is_en = lang == "en"
    sp = art.get("spec") or {}
    ct = str(art.get("chart_type") or sp.get("chart_type") or "bar")
    x = str(sp.get("x") or "")
    y = sp.get("y")
    grp = sp.get("group_by")
    ct_lbl = chart_type_label(ct, lang).lower()

    x_name = col_name_pretty(x, lang, with_unit=False).lower() if x in COLUMN_META else ""
    y_name = col_name_pretty(str(y), lang, with_unit=False).lower() if (y and str(y) in COLUMN_META) else ""
    g_name = col_name_pretty(str(grp), lang, with_unit=False).lower() if (grp and str(grp) in COLUMN_META) else ""

    if ct == "line":
        if y_name:
            desc = f"{ct_lbl} de la médiane de {y_name} par année de découverte"
        else:
            desc = f"{ct_lbl} du nombre de découvertes par année de découverte" if not is_en else f"{ct_lbl} of annual discoveries by year"
        why = "car le temps est la variable principale" if not is_en else "since time is the main variable"
    elif ct == "area":
        desc = f"{ct_lbl} des découvertes par année" + (f" et par {g_name}" if g_name else "")
        why = "pour suivre l'évolution cumulée par catégorie" if not is_en else "to track stacked evolution by category"
    elif ct == "candlestick":
        desc = f"{ct_lbl} des variations annuelles" + (f" de {y_name}" if y_name else " des découvertes")
        why = "pour lire les hausses, baisses et extrêmes par année" if not is_en else "to inspect yearly rises, drops, and extremes"
    elif ct == "histogram":
        desc = f"{ct_lbl} de la {x_name}" if not is_en else f"{ct_lbl} of {x_name}"
        why = "pour visualiser la distribution et la médiane" if not is_en else "to see distribution and median"
    elif ct == "box":
        desc = f"{ct_lbl} de la {y_name or x_name}" + (f" par {g_name or x_name}" if (g_name or (y_name and x_name)) else "")
        why = "pour comparer médianes, quartiles et valeurs extrêmes" if not is_en else "to compare medians, quartiles, and extremes"
    elif ct == "donut":
        desc = f"{ct_lbl} de répartition par {x_name}" if not is_en else f"{ct_lbl} breakdown by {x_name}"
        why = "pour lire immédiatement la part de chaque catégorie" if not is_en else "to highlight each category's share"
    elif ct == "bar":
        if x == "pl_name" and y_name:
            desc = (
                f"sorted bar chart comparing {y_name} across named exoplanets"
                if is_en
                else f"barres triées comparant {y_name} entre exoplanètes nommées"
            )
            why = "to compare named planets and their exact values" if is_en else "pour comparer directement des planètes nommées et leurs valeurs exactes"
        elif y_name:
            desc = f"barres comparant la médiane de {y_name} par {x_name}"
            why = "pour classer et comparer précisément les catégories" if not is_en else "to rank and compare categories precisely"
        else:
            desc = f"barres triées des effectifs par {x_name}" if not is_en else f"sorted bars by {x_name}"
            why = "pour classer et comparer précisément les catégories" if not is_en else "to rank and compare categories precisely"
    elif ct == "scatter":
        desc = f"{ct_lbl} croisant {x_name} et {y_name}"
        why = "pour observer la relation entre deux mesures continues" if not is_en else "to inspect the relationship between two numeric measures"
    elif ct == "heatmap":
        if x == "corr" or not y_name:
            desc = "heatmap des corrélations entre paramètres physiques" if not is_en else "correlation heatmap of physical parameters"
            why = "pour repérer d'un coup d'œil les corrélations fortes" if not is_en else "to spot strong correlations at a glance"
        else:
            desc = f"heatmap croisant {x_name} et {y_name}"
            why = "pour mesurer les combinaisons les plus fréquentes" if not is_en else "to inspect the most frequent combinations"
    elif ct == "radar":
        desc = f"{ct_lbl} comparant les profils multi-variables par {g_name or 'type de planète'}"
        why = "pour comparer plusieurs profils sur plusieurs critères" if not is_en else "to compare multi-variable profiles"
    elif ct == "treemap":
        desc = f"{ct_lbl} hiérarchique par {x_name}" + (f" puis {y_name}" if y_name else "")
        why = "pour lire les proportions hiérarchiques" if not is_en else "to inspect hierarchical proportions"
    else:
        desc = f"{ct_lbl} sur {x_name or 'les exoplanètes'}"
        why = "adapté aux données sélectionnées"
    return desc, why


def build_plain_summary_and_recap(
    *,
    prompt: str,
    intent: str,
    artifacts: list[dict[str, Any]],
    total_full: int,
    nb_rows: int,
    use_filtered: bool,
    dataset_date: str,
    lang: str = "fr",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Construit à partir des spécifications RÉELLEMENT affichées :
    1. Le bloc « Analyse & choix de visualisation IA » (3 lignes max en langage simple + badges utiles + détails techniques repliables).
    2. Le bloc « Récap de votre demande » (2–3 phrases courtes + puces de mots-clés cliquables), 100 % cohérent avec les figures."""
    is_en = lang == "en"
    first_art = artifacts[0] if artifacts else {}
    first_spec = first_art.get("spec") or {}
    x0 = str(first_spec.get("x") or "")
    y0 = first_spec.get("y")
    g0 = first_spec.get("group_by")

    # 1. Reformulation en langage simple STRICTEMENT cohérente avec la spécification réelle
    if x0 == "disc_year" and not y0:
        want_plain = "the evolution of exoplanet discoveries per year." if is_en else "l'évolution du nombre d'exoplanètes découvertes chaque année."
    elif x0 == "disc_year" and y0 and str(y0) in COLUMN_META:
        yn = col_name_pretty(str(y0), lang, False).lower()
        want_plain = f"how {yn} evolved over discovery years." if is_en else f"l'évolution de la {yn} selon l'année de découverte."
    elif x0 == "corr":
        want_plain = "correlations between planetary and stellar physical parameters." if is_en else "les corrélations entre les paramètres physiques des exoplanètes et de leurs étoiles."
    elif first_art.get("chart_type") == "radar":
        if x0 == "pl_name":
            want_plain = "a multi-variable comparison across named exoplanets." if is_en else "la comparaison des profils physiques de plusieurs exoplanètes nommées."
        else:
            want_plain = "a multi-variable comparison across planet classes." if is_en else "la comparaison des profils physiques par type de planète."
    elif x0 == "pl_name" and y0 and str(y0) in COLUMN_META:
        yn = col_name_pretty(str(y0), lang, False).lower()
        want_plain = f"a comparison of {yn} across exoplanets." if is_en else f"la comparaison de {yn} entre exoplanètes."
    elif first_art.get("chart_type") == "scatter" and x0 in COLUMN_META and y0 and str(y0) in COLUMN_META:
        want_plain = (
            f"the relationship between {col_name_pretty(x0, lang, False).lower()} and {col_name_pretty(str(y0), lang, False).lower()}."
            if is_en
            else f"la relation entre {col_name_pretty(x0, lang, False).lower()} et {col_name_pretty(str(y0), lang, False).lower()}."
        )
    elif first_art.get("chart_type") in ("donut", "bar", "treemap") and x0 in COLUMN_META and not y0:
        xn = col_name_pretty(x0, lang, False).lower()
        want_plain = f"the breakdown of exoplanets by {xn}." if is_en else f"la répartition des exoplanètes par {xn}."
    elif x0 in COLUMN_META:
        target_col = str(y0) if (y0 and str(y0) in COLUMN_META and COLUMN_META[str(y0)]["kind"] == "numeric") else x0
        tn = col_name_pretty(target_col, lang, False).lower()
        want_plain = f"the distribution of {tn} across exoplanets." if is_en else f"la distribution de la {tn} des exoplanètes."
    else:
        want_plain = f"an exploration of « {prompt.strip()} »." if is_en else f"une analyse de « {prompt.strip()} »."

    # 2. Graphique(s) réellement choisi(s) + raison
    descs = [_describe_single_artifact_plain(a, lang=lang) for a in artifacts]
    chart_desc_joined = " + ".join(d[0] for d in descs) if descs else ""
    first_why = descs[0][1] if descs else ""
    chart_line = (
        f"{chart_desc_joined[:1].upper()}{chart_desc_joined[1:]}."
        if chart_desc_joined
        else ("Graphique adapté aux données." if not is_en else "Chart tailored to data.")
    )
    recap_chart_line = (
        f"{chart_desc_joined[:1].upper()}{chart_desc_joined[1:]}, {first_why}."
        if (chart_desc_joined and first_why)
        else chart_line
    )

    # 3. Effectifs & valeurs manquantes réellement utilisées (calculées sur les figures)
    n_used = int(first_art.get("n_valid") or nb_rows)
    n_total = int(first_art.get("total_n") or nb_rows)
    n_missing = max(0, n_total - n_used)

    data_line = (
        f"{_fmt_int(n_used, lang)} exoplanets (NASA Exoplanet Archive, updated {dataset_date})."
        if is_en
        else f"{_fmt_int(n_used, lang)} exoplanètes (NASA Exoplanet Archive, mise à jour le {dataset_date})."
    )
    scope_line = (
        (
            f"filtered sidebar subset ({_fmt_int(nb_rows, lang)} out of {_fmt_int(total_full, lang)} planets)."
            if is_en
            else f"sous-ensemble filtré de la barre latérale ({_fmt_int(nb_rows, lang)} sur {_fmt_int(total_full, lang)} planètes)."
        )
        if use_filtered
        else (
            f"all exoplanets ({_fmt_int(nb_rows, lang)})."
            if is_en
            else f"toutes les exoplanètes ({_fmt_int(nb_rows, lang)})."
        )
    )

    # 4. Colonnes techniques exactes utilisées (UNIQUEMENT pour infobulle / Détails techniques)
    tech_cols: list[str] = []
    for a in artifacts:
        sp = a.get("spec") or {}
        for c in (sp.get("x"), sp.get("y"), sp.get("group_by")):
            if c and c != "corr" and str(c) not in tech_cols:
                tech_cols.append(str(c))

    # 5. Badges utiles (source+date, type avec icône, effectif utilisé, valeurs manquantes si > 0)
    seen_types: set[str] = set()
    type_badges: list[dict[str, str]] = []
    for a in artifacts:
        ct = str(a.get("chart_type") or "")
        if ct and ct not in seen_types:
            seen_types.add(ct)
            type_badges.append(
                {
                    "id": ct,
                    "label": chart_type_label(ct, lang),
                    "svg": CHART_TYPE_SVG_MAP.get(ct, ""),
                }
            )

    summary = {
        "want_line": want_plain,
        "chart_line": chart_line,
        "data_line": data_line,
        "source_badge": f"NASA Exoplanet Archive · {('updated' if is_en else 'mis à jour le')} {dataset_date}",
        "type_badges": type_badges,
        "count_badge": f"{_fmt_int(n_used, lang)} / {_fmt_int(n_total, lang)} {'planets' if is_en else 'planètes'}",
        "missing_count": n_missing,
        "missing_badge": (
            f"{'Missing values excluded' if is_en else 'Valeurs manquantes exclues'} : {_fmt_int(n_missing, lang)}"
            if n_missing > 0
            else ""
        ),
        "tech_columns": tech_cols,
    }

    # 6. Mots-clés cliquables du récap (construits STRICTEMENT depuis les specs réelles)
    keywords: list[dict[str, str]] = []
    seen_kw: set[str] = set()

    def _add_kw(kind: str, label: str, value: str) -> None:
        k = f"{kind}:{label.lower()}"
        if label and k not in seen_kw:
            seen_kw.add(k)
            keywords.append({"kind": kind, "label": label, "value": value})

    if x0 == "disc_year" and not y0:
        _add_kw("var", "Discoveries" if is_en else "Découvertes", "disc_year")
        _add_kw("axis", "Year" if is_en else "Année", "disc_year")
    elif x0 == "corr":
        _add_kw("var", "Correlations" if is_en else "Corrélations", "corr")
    else:
        for col_c in tech_cols:
            meta_c = COLUMN_META.get(col_c)
            if not meta_c:
                continue
            if meta_c["kind"] == "numeric":
                _add_kw("var", col_name_pretty(col_c, lang, False), col_c)
            elif meta_c["kind"] == "temporal":
                _add_kw("axis", "Year" if is_en else "Année", col_c)
            elif meta_c["kind"] == "categorical":
                short_grp = {
                    "discoverymethod": "by method" if is_en else "par méthode",
                    "planet_type": "by planet type" if is_en else "par type de planète",
                    "star_class": "by star type" if is_en else "par type d'étoile",
                    "disc_locale": "by locale" if is_en else "par lieu",
                    "disc_facility": "by telescope" if is_en else "par télescope",
                }.get(col_c, col_name_pretty(col_c, lang, False))
                _add_kw("group", short_grp, col_c)

    for tb in type_badges:
        _add_kw("type", tb["label"], tb["id"])

    _add_kw("scope", f"{_fmt_int(nb_rows, lang)} {'planets' if is_en else 'planètes'}", "filtered" if use_filtered else "all")

    recap = {
        "seeking": want_plain,
        "chosen": recap_chart_line,
        "scope": scope_line,
        "keywords": keywords,
    }
    return summary, recap


def validate_spec_with_retry(
    raw_spec: dict[str, Any],
    *,
    fallback_spec: ChartSpec,
    repair_fn=None,
    max_retries: int = 2,
) -> tuple[ChartSpec, bool]:
    """Valide une spécification via Pydantic ; en cas d'échec, régénère silencieusement (2 essais max),
    puis bascule sur un graphique par défaut adapté."""
    candidate = raw_spec
    for _ in range(max_retries + 1):
        try:
            return ChartSpec.model_validate(candidate), True
        except Exception:  # noqa: BLE001
            if callable(repair_fn):
                try:
                    candidate = repair_fn(candidate)
                    continue
                except Exception:  # noqa: BLE001
                    break
            break
    return fallback_spec, False


def get_compatible_switch_types(spec: ChartSpec) -> list[str]:
    """Types vers lesquels l'utilisateur peut basculer instantanément sans régénération LLM."""
    ct = spec.chart_type
    if ct in ("histogram", "box"):
        return ["histogram", "box", "bar", "line"]
    if ct in ("donut", "bar", "treemap"):
        if spec.y and COLUMN_META.get(spec.y, {}).get("kind") == "numeric":
            return ["bar", "box", "histogram"]
        return ["bar", "donut", "treemap"]
    if ct in ("candlestick", "line", "area"):
        return ["line", "candlestick", "area", "bar"]
    if ct == "scatter":
        return ["scatter", "box", "heatmap"]
    if ct == "heatmap":
        return ["heatmap", "scatter", "bar"]
    if ct == "radar":
        return ["radar", "bar", "box"]
    return ["bar", "histogram", "donut"]


def switch_spec_type(spec: ChartSpec, new_type: str) -> ChartSpec:
    """Convertit proprement une `ChartSpec` vers un autre type compatible (sans appel LLM)."""
    if new_type == spec.chart_type:
        return spec
    data = spec.model_dump()
    data["chart_type"] = new_type

    if new_type == "histogram":
        num_col = spec.y if (spec.y and COLUMN_META.get(spec.y, {}).get("kind") == "numeric") else (
            spec.x if COLUMN_META.get(spec.x, {}).get("kind") == "numeric" else "pl_eqt"
        )
        data.update({"x": num_col, "y": None, "group_by": None})
    elif new_type == "box":
        num_col = spec.y if (spec.y and COLUMN_META.get(spec.y, {}).get("kind") == "numeric") else (
            spec.x if COLUMN_META.get(spec.x, {}).get("kind") == "numeric" else "pl_eqt"
        )
        cat_col = spec.group_by if (spec.group_by and COLUMN_META.get(spec.group_by, {}).get("kind") == "categorical") else (
            spec.x if COLUMN_META.get(spec.x, {}).get("kind") == "categorical" else "planet_type"
        )
        data.update({"x": cat_col, "y": num_col, "group_by": cat_col})
    elif new_type == "donut":
        cat_col = spec.x if COLUMN_META.get(spec.x, {}).get("kind") == "categorical" else (
            spec.group_by if (spec.group_by and COLUMN_META.get(spec.group_by, {}).get("kind") == "categorical") else "discoverymethod"
        )
        data.update({"x": cat_col, "y": None, "group_by": cat_col, "top_n": MAX_DONUT_SLICES})
    elif new_type == "bar":
        if COLUMN_META.get(spec.x, {}).get("kind") == "numeric":
            data.update({"x": spec.group_by or "planet_type", "y": spec.x, "group_by": spec.group_by or "planet_type"})
        elif spec.x == "disc_year":
            data.update({"x": "disc_year", "y": spec.y, "group_by": None})
        else:
            cat_col = spec.x if COLUMN_META.get(spec.x, {}).get("kind") == "categorical" else "discoverymethod"
            data.update({"x": cat_col, "group_by": cat_col, "top_n": 12})
    elif new_type == "treemap":
        cat_col = spec.x if COLUMN_META.get(spec.x, {}).get("kind") == "categorical" else "discoverymethod"
        sub_col = "disc_locale" if cat_col != "disc_locale" else "planet_type"
        data.update({"x": cat_col, "y": sub_col, "group_by": cat_col})
    elif new_type in ("line", "candlestick", "area"):
        y_col = spec.y if (spec.y and COLUMN_META.get(spec.y, {}).get("kind") == "numeric" and new_type != "area") else (
            spec.x if (COLUMN_META.get(spec.x, {}).get("kind") == "numeric" and new_type != "area") else None
        )
        g_col = "discoverymethod" if new_type == "area" else None
        data.update({"x": "disc_year", "y": y_col, "group_by": g_col})
    elif new_type == "scatter":
        x_num = spec.x if COLUMN_META.get(spec.x, {}).get("kind") == "numeric" else "pl_orbper"
        y_num = spec.y if (spec.y and COLUMN_META.get(spec.y, {}).get("kind") == "numeric" and spec.y != x_num) else (
            "pl_rade" if x_num != "pl_rade" else "pl_bmasse"
        )
        data.update({"x": x_num, "y": y_num, "group_by": "discoverymethod"})
    elif new_type == "heatmap":
        data.update({"x": "corr", "y": None, "group_by": None})
    elif new_type == "radar":
        if spec.x == "pl_name":
            data.update({"x": "pl_name", "y": spec.y or "pl_rade", "group_by": "planet_type"})
        else:
            data.update({"x": "pl_eqt", "y": None, "group_by": "planet_type"})

    return ChartSpec.model_validate(data)


# --- PARTIE 2 & 3 : Constructeurs serveur des 11 graphiques Plotly + stats exactes ---
def _add_source_footer(fig: go.Figure, source_txt: str, tk: dict[str, str]) -> None:
    fig.add_annotation(
        text=source_txt,
        xref="paper",
        yref="paper",
        x=0,
        y=-0.19,
        xanchor="left",
        yanchor="top",
        showarrow=False,
        font={"size": 10.5, "color": tk["text_muted"]},
    )


def _apply_common_layout(
    fig: go.Figure,
    *,
    title: str,
    theme: str,
    source_footer: str,
    height: int = 440,
) -> None:
    tk = get_tokens(theme)
    fig.update_layout(title={"text": title, "x": 0.01, "xanchor": "left"})
    apply_plotly_theme(fig, theme_name=theme, height=height)
    cur_margin = fig.layout.margin.to_plotly_json() if fig.layout.margin else {}
    fig.update_layout(
        margin={
            "l": cur_margin.get("l", 56),
            "r": max(28, cur_margin.get("r", 28)),
            "t": max(58, cur_margin.get("t", 58)),
            "b": max(76, cur_margin.get("b", 76)),
        }
    )
    _add_source_footer(fig, source_footer, tk)


def _top_n_with_other(series: pd.Series, top_n: int, other_label: str) -> pd.Series:
    """Regroupe les modalités au-delà du top_n dans « Autres » (garantit <= 20 catégories)."""
    top_n = max(2, min(int(top_n), MAX_CATEGORICAL_CARDINALITY))
    vc = series.dropna().astype(str).value_counts()
    if len(vc) <= top_n:
        return series.astype(str)
    keep = set(vc.head(top_n).index.tolist())
    return series.astype(str).where(series.astype(str).isin(keep), other_label)


def build_chart_artifact(
    df_raw: pd.DataFrame,
    spec: ChartSpec,
    *,
    theme: str = "dark",
    lang: str = "fr",
    dataset_date: str | None = None,
) -> dict[str, Any]:
    """Calcule les agrégations côté serveur, génère la figure Plotly aux couleurs sémantiques,
    calcule la « Lecture du graphique » exacte et prépare le tableau de données alternatif."""
    df = enrich_dataframe(df_raw, lang=lang)
    tk = get_tokens(theme)
    is_en = lang == "en"
    other_lbl = "Other" if is_en else "Autres"
    total_n = len(df)
    date_str = dataset_date or get_dataset_date_str()
    source_footer = (
        f"Source : NASA Exoplanet Archive (pscomppars) · Données au {date_str}"
        if not is_en
        else f"Source: NASA Exoplanet Archive (pscomppars) · Data as of {date_str}"
    )

    ct = spec.chart_type
    fig = go.Figure()
    n_valid = total_n
    masked_outliers = 0
    clip_threshold: float | None = None
    reading_text = ""
    reading_parts: list[dict[str, Any]] = []
    table_df = pd.DataFrame()
    title = spec.title.strip()
    has_outliers_option = False

    # 1. HISTOGRAMME (distribution continue + couleur chaud/froid si température + repères Terre/HZ)
    if ct == "histogram":
        col = spec.x
        meta = COLUMN_META[col]
        unit = meta.get("unit") or ""
        unit_sp = f" {unit}" if unit else ""
        s_all = pd.to_numeric(df[col], errors="coerce").dropna()
        s_all = s_all[s_all > 0] if meta.get("log_preferred") else s_all
        n_valid = len(s_all)
        if n_valid == 0:
            raise ValueError(f"Aucune valeur valide pour {col}.")

        has_outliers_option = True
        raw_min, raw_max = float(s_all.min()), float(s_all.max())
        q1, med, q3 = [float(x) for x in np.percentile(s_all, [25, 50, 75])]
        p99 = float(np.percentile(s_all, 99))
        s_plot = s_all
        if spec.clip_outliers and raw_max > p99 * 1.05:
            s_plot = s_all[s_all <= p99]
            masked_outliers = int(n_valid - len(s_plot))
            clip_threshold = p99

        counts, edges = np.histogram(s_plot.to_numpy(dtype=np.float64), bins=34)
        centers = (edges[:-1] + edges[1:]) / 2.0
        widths = (edges[1:] - edges[:-1]) * 0.92
        peak_idx = int(np.argmax(counts))
        peak_lo, peak_hi = float(edges[peak_idx]), float(edges[peak_idx + 1])

        if meta.get("is_temperature"):
            cmin, cmax = float(s_plot.min()), float(s_plot.max())
            fig.add_trace(
                go.Bar(
                    x=centers,
                    y=counts,
                    width=widths,
                    name=col_name_pretty(col, lang, True),
                    marker={
                        "color": centers,
                        "colorscale": TEMPERATURE_COLORSCALE,
                        "cmin": cmin,
                        "cmax": cmax,
                        "colorbar": {"title": f"{col_name_pretty(col, lang, False)} ({unit})"},
                        "line": {"width": 0.4, "color": tk["bg_card"]},
                    },
                    hovertemplate=(
                        f"{col_name_pretty(col, lang, False)} : %{{x:.0f}}{unit_sp}<br>"
                        f"{'Planètes' if not is_en else 'Planets'} : %{{y}}<extra></extra>"
                    ),
                )
            )
        else:
            bar_colors = [
                tk["accent"] if i == peak_idx else tk["band_line"]
                for i in range(len(counts))
            ]
            fig.add_trace(
                go.Bar(
                    x=centers,
                    y=counts,
                    width=widths,
                    name=col_name_pretty(col, lang, True),
                    marker={"color": bar_colors, "line": {"width": 0.4, "color": tk["bg_card"]}},
                    hovertemplate=(
                        f"{col_name_pretty(col, lang, False)} : %{{x:.2g}}{unit_sp}<br>"
                        f"{'Planètes' if not is_en else 'Planets'} : %{{y}}<extra></extra>"
                    ),
                )
            )

        # Repères Terre / zone habitable
        if meta.get("hz_band"):
            hz0, hz1 = meta["hz_band"]
            if hz0 <= float(s_plot.max()):
                fig.add_vrect(
                    x0=hz0,
                    x1=hz1,
                    fillcolor=tk["hz_fill"],
                    line_color=tk["hz_line"],
                    line_width=1,
                    line_dash="dot",
                    annotation_text=meta["hz_label_en"] if is_en else meta["hz_label_fr"],
                    annotation_position="top right",
                    annotation_font_color=tk["text_primary"],
                )
        if meta.get("earth_ref") is not None and meta["earth_ref"] <= float(s_plot.max()) * 1.1:
            fig.add_vline(
                x=meta["earth_ref"],
                line_width=2,
                line_dash="dash",
                line_color="#10b981",
                annotation_text=meta["earth_label_en"] if is_en else meta["earth_label_fr"],
                annotation_position="top left",
                annotation_font_color="#10b981",
            )
        fig.add_vline(
            x=med,
            line_width=1.6,
            line_dash="dot",
            line_color=tk["accent_text"],
            annotation_text=(f"Médiane : {_fmt_num(med, lang)}{unit_sp}" if not is_en else f"Median: {_fmt_num(med, lang)}{unit_sp}"),
            annotation_position="top",
            annotation_font_color=tk["accent_text"],
        )

        title = title or (
            f"Distribution — {col_name_pretty(col, lang, True)}"
            if not is_en
            else f"Distribution — {col_name_pretty(col, lang, True)}"
        )
        fig.update_layout(
            xaxis_title=col_name_pretty(col, lang, True),
            yaxis_title="Nombre d'exoplanètes" if not is_en else "Number of exoplanets",
            showlegend=False,
        )
        outlier_suffix = (
            f" ; **{_fmt_int(masked_outliers, lang)}** valeurs extrêmes (> {_fmt_num(clip_threshold or p99, lang)}{unit_sp}, max {_fmt_num(raw_max, lang)}{unit_sp}) masquées"
            if masked_outliers > 0
            else f" (min **{_fmt_num(raw_min, lang)}{unit_sp}**, max **{_fmt_num(raw_max, lang)}{unit_sp}**)"
        )
        col_fr = col_name_pretty(col, lang, False).lower()
        reading_marked = (
            f"La valeur médiane de {col_fr} est de **{_fmt_num(med, lang)}{unit_sp}** (**n = {_fmt_int(n_valid, lang)}** sur {_fmt_int(total_n, lang)}) ; "
            f"**50 %** des planètes se situent entre **{_fmt_num(q1, lang)}{unit_sp}** et **{_fmt_num(q3, lang)}{unit_sp}**{outlier_suffix}."
        )
        reading_text, reading_parts = _parse_bold_parts(reading_marked)
        table_df = pd.DataFrame(
            {
                f"Tranche ({unit or 'val'})": [f"{_fmt_num(edges[i], lang)} – {_fmt_num(edges[i + 1], lang)}" for i in range(len(counts))],
                "Planètes": counts.astype(int),
            }
        )

    # 2. BOÎTE À MOUSTACHES (par catégorie <= 12, médiane/quartiles/extrêmes, couleur par température ou catégorie)
    elif ct == "box":
        y_col = spec.y if (spec.y and COLUMN_META[spec.y]["kind"] == "numeric") else (
            spec.x if COLUMN_META[spec.x]["kind"] == "numeric" else "pl_eqt"
        )
        x_cat = spec.x if COLUMN_META[spec.x]["kind"] == "categorical" else (spec.group_by or "planet_type")
        meta_y = COLUMN_META[y_col]
        unit = meta_y.get("unit") or ""
        unit_sp = f" {unit}" if unit else ""

        sub = df[[x_cat, y_col]].dropna().copy()
        sub[y_col] = pd.to_numeric(sub[y_col], errors="coerce")
        sub = sub.dropna()
        if meta_y.get("log_preferred"):
            sub = sub[sub[y_col] > 0]
        n_valid = len(sub)
        if n_valid == 0:
            raise ValueError(f"Aucune donnée valide pour {x_cat} x {y_col}.")

        has_outliers_option = True
        raw_max = float(sub[y_col].max())
        p99 = float(np.percentile(sub[y_col], 99))
        if spec.clip_outliers and raw_max > p99 * 1.05:
            sub_plot = sub[sub[y_col] <= p99].copy()
            masked_outliers = int(n_valid - len(sub_plot))
            clip_threshold = p99
        else:
            sub_plot = sub.copy()

        sub_plot[x_cat] = _top_n_with_other(sub_plot[x_cat], top_n=min(spec.top_n, 8), other_label=other_lbl)
        stats_rows = (
            sub_plot.groupby(x_cat, observed=False)[y_col]
            .agg(
                n="count",
                median="median",
                q1=lambda s: float(np.percentile(s, 25)),
                q3=lambda s: float(np.percentile(s, 75)),
                min="min",
                max="max",
            )
            .reset_index()
            .sort_values("median", ascending=False)
        )
        med_min, med_max = float(stats_rows["median"].min()), float(stats_rows["median"].max())

        for idx_r, row in stats_rows.iterrows():
            cat_val = str(row[x_cat])
            vals = sub_plot.loc[sub_plot[x_cat] == cat_val, y_col].to_numpy(dtype=np.float64)
            box_color = (
                _temp_value_to_hex(float(row["median"]), med_min, med_max)
                if meta_y.get("is_temperature")
                else get_category_color(cat_val, int(idx_r))
            )
            fig.add_trace(
                go.Box(
                    y=vals,
                    name=cat_val,
                    marker_color=box_color,
                    line={"width": 1.6, "color": box_color},
                    boxpoints="outliers",
                    marker={"size": 4, "opacity": 0.55, "color": box_color},
                )
            )

        if meta_y.get("earth_ref") is not None:
            fig.add_hline(
                y=meta_y["earth_ref"],
                line_width=1.8,
                line_dash="dash",
                line_color="#10b981",
                annotation_text=meta_y["earth_label_en"] if is_en else meta_y["earth_label_fr"],
                annotation_position="top right",
                annotation_font_color="#10b981",
            )
        if meta_y.get("log_preferred") and float(sub_plot[y_col].max() / max(1e-6, float(sub_plot[y_col].min()))) > 100:
            fig.update_yaxes(type="log")

        title = title or f"{col_name_pretty(y_col, lang, True)} par {col_name_pretty(x_cat, lang, False).lower()}"
        fig.update_layout(
            xaxis_title=col_name_pretty(x_cat, lang, False),
            yaxis_title=col_name_pretty(y_col, lang, True),
            showlegend=True,
            legend_title_text=col_name_pretty(x_cat, lang, False),
        )
        top_r = stats_rows.iloc[0]
        low_r = stats_rows.iloc[-1]
        out_txt = (
            f" ; **{_fmt_int(masked_outliers, lang)}** extrêmes (> {_fmt_num(clip_threshold or p99, lang)}{unit_sp}) masqués"
            if masked_outliers > 0
            else ""
        )
        reading_marked = (
            f"La médiane culmine à **{_fmt_num(float(top_r['median']), lang)}{unit_sp}** pour **{top_r[x_cat]}** "
            f"(IQR : **{_fmt_num(float(top_r['q1']), lang)}–{_fmt_num(float(top_r['q3']), lang)}{unit_sp}**), "
            f"contre **{_fmt_num(float(low_r['median']), lang)}{unit_sp}** pour **{low_r[x_cat]}** "
            f"(**n = {_fmt_int(n_valid, lang)}** sur {_fmt_int(total_n, lang)}{out_txt})."
        )
        reading_text, reading_parts = _parse_bold_parts(reading_marked)
        table_df = stats_rows.rename(
            columns={x_cat: col_name_pretty(x_cat, lang, False), "n": "Effectif", "median": f"Médiane ({unit})"}
        )

    # 3. DONUT / CIRCULAIRE (strictement <= 6 parts + Autres, couleurs stables par catégorie)
    elif ct == "donut":
        x_cat = spec.x
        s_cat = df[x_cat].dropna().astype(str)
        n_valid = len(s_cat)
        if n_valid == 0:
            raise ValueError(f"Aucune valeur valide pour {x_cat}.")

        vc = s_cat.value_counts()
        max_slices = min(int(spec.top_n), MAX_DONUT_SLICES)
        if len(vc) > max_slices:
            top_part = vc.head(max_slices)
            other_cnt = int(vc.iloc[max_slices:].sum())
            labels_list = top_part.index.tolist() + [other_lbl]
            values_list = [int(v) for v in top_part.values.tolist()] + [other_cnt]
        else:
            labels_list = vc.index.tolist()
            values_list = [int(v) for v in vc.values.tolist()]

        colors = [get_category_color(lbl, idx) for idx, lbl in enumerate(labels_list)]
        fig.add_trace(
            go.Pie(
                labels=labels_list,
                values=values_list,
                hole=0.48,
                sort=False,
                marker={"colors": colors, "line": {"color": tk["bg_card"], "width": 2}},
                textinfo="percent+label",
                textposition="outside",
                hovertemplate="<b>%{label}</b><br>Planètes : %{value:,} (%{percent})<extra></extra>",
            )
        )
        title = title or f"Répartition par {col_name_pretty(x_cat, lang, False).lower()}"
        fig.update_layout(showlegend=True, legend_title_text=col_name_pretty(x_cat, lang, False))
        top_lbl, top_val = labels_list[0], values_list[0]
        top_pct = (top_val / max(1, n_valid)) * 100.0
        second_txt = (
            f", devant **{labels_list[1]}** (**{_fmt_num(values_list[1] / n_valid * 100.0, lang, 1)} %**)"
            if len(labels_list) > 1
            else ""
        )
        reading_marked = (
            f"**{top_lbl}** représente **{_fmt_num(top_pct, lang, 1)} %** des exoplanètes "
            f"(**{_fmt_int(top_val, lang)}** sur **n = {_fmt_int(n_valid, lang)}**){second_txt}."
        )
        reading_text, reading_parts = _parse_bold_parts(reading_marked)
        table_df = pd.DataFrame(
            {
                col_name_pretty(x_cat, lang, False): labels_list,
                "Planètes": values_list,
                "Part (%)": [round(v / max(1, n_valid) * 100.0, 1) for v in values_list],
            }
        )

    # 4. BARRES TRIÉES (horizontales si noms longs, <= 20 catégories, couleur dominante en accent ou palette stable)
    elif ct == "bar":
        x_col = spec.x
        y_col = spec.y if (spec.y and COLUMN_META[spec.y]["kind"] == "numeric") else None
        if x_col == "pl_name" and y_col is not None:
            meta_y = COLUMN_META[y_col]
            unit = meta_y.get("unit") or ""
            unit_sp = f" {unit}" if unit else ""
            grp_col = spec.group_by if (spec.group_by and spec.group_by in df.columns) else (
                "planet_type" if "planet_type" in df.columns else None
            )
            cols_need = ["pl_name", y_col] + ([grp_col] if grp_col else [])
            sub = df[cols_need].dropna(subset=["pl_name", y_col]).copy()
            sub[y_col] = pd.to_numeric(sub[y_col], errors="coerce")
            sub = sub.dropna(subset=[y_col])
            if meta_y.get("log_preferred"):
                sub = sub[sub[y_col] > 0]
            n_valid = len(sub)
            if n_valid == 0:
                raise ValueError(f"Aucune donnée valide pour {y_col}.")
            n_show = max(3, min(int(spec.top_n), 20))
            top_df = sub.sort_values(y_col, ascending=bool(spec.sort_asc)).drop_duplicates(subset=["pl_name"]).head(n_show)
            names = top_df["pl_name"].astype(str).tolist()
            vals = top_df[y_col].to_numpy(dtype=np.float64)
            if meta_y.get("is_temperature"):
                v_min, v_max = float(vals.min()), float(vals.max())
                colors = [_temp_value_to_hex(float(v), v_min, v_max) for v in vals]
            elif grp_col:
                colors = [get_category_color(str(g), idx) for idx, g in enumerate(top_df[grp_col].astype(str))]
            else:
                colors = [tk["accent"] if idx == 0 else tk["band_line"] for idx in range(len(names))]

            hover_grp = (
                top_df[grp_col].astype(str).tolist()[::-1]
                if grp_col
                else ["" for _ in names]
            )
            fig.add_trace(
                go.Bar(
                    x=vals[::-1],
                    y=names[::-1],
                    orientation="h",
                    marker_color=colors[::-1],
                    customdata=hover_grp,
                    text=[f"{_fmt_num(float(v), lang)}{unit_sp}" for v in vals[::-1]],
                    textposition="outside",
                    cliponaxis=False,
                    name=col_name_pretty(y_col, lang, True),
                    hovertemplate=(
                        f"<b>%{{y}}</b><br>{col_name_pretty(y_col, lang, False)} : %{{x:.3g}}{unit_sp}"
                        + ("<br>%{customdata}" if grp_col else "")
                        + "<extra></extra>"
                    ),
                )
            )
            if meta_y.get("earth_ref") is not None and meta_y["earth_ref"] <= float(vals.max()) * 1.1:
                fig.add_vline(
                    x=meta_y["earth_ref"],
                    line_width=1.8,
                    line_dash="dash",
                    line_color="#10b981",
                    annotation_text=meta_y["earth_label_en"] if is_en else meta_y["earth_label_fr"],
                    annotation_position="top right",
                    annotation_font_color="#10b981",
                )
            y_lbl_plain = col_name_pretty(y_col, lang, False).lower()
            order_word = ("plus faibles" if not is_en else "lowest") if spec.sort_asc else ("Top" if not is_en else "Top")
            title = title or (
                f"{'Lowest' if spec.sort_asc else 'Top'} {len(names)} exoplanets by {y_lbl_plain}"
                if is_en
                else (
                    f"{len(names)} exoplanètes aux plus faibles {y_lbl_plain} ({meta_y.get('unit') or ''})"
                    if spec.sort_asc and meta_y.get("unit")
                    else (
                        f"{len(names)} exoplanètes — plus faibles {y_lbl_plain}"
                        if spec.sort_asc
                        else f"Top {len(names)} exoplanètes — {col_name_pretty(y_col, lang, True)}"
                    )
                )
            )
            fig.update_layout(
                xaxis_title=col_name_pretty(y_col, lang, True),
                yaxis_title="Exoplanète" if not is_en else "Exoplanet",
                showlegend=False,
            )
            med_all = float(sub[y_col].median())
            second_part = (
                f", devant **{names[1]}** (**{_fmt_num(float(vals[1]), lang)}{unit_sp}**)"
                if len(names) > 1
                else ""
            )
            reading_text, reading_parts = _parse_bold_parts(
                f"**{names[0]}** arrive en tête avec **{_fmt_num(float(vals[0]), lang)}{unit_sp}**{second_part} "
                f"(médiane globale : **{_fmt_num(med_all, lang)}{unit_sp}** sur **n = {_fmt_int(n_valid, lang)}** planètes)."
            )
            table_cols_map = {"pl_name": "Planète" if not is_en else "Planet", y_col: col_name_pretty(y_col, lang, True)}
            if grp_col:
                table_cols_map[grp_col] = col_name_pretty(grp_col, lang, False)
            table_df = top_df[list(table_cols_map.keys())].rename(columns=table_cols_map)
        elif x_col == "disc_year":
            sub = df[["disc_year"] + ([y_col] if y_col else [])].dropna()
            n_valid = len(sub)
            if y_col:
                agg = sub.groupby("disc_year", as_index=False)[y_col].median().sort_values("disc_year")
                y_vals = agg[y_col].to_numpy(dtype=np.float64)
                y_title = f"Médiane — {col_name_pretty(y_col, lang, True)}"
            else:
                agg = sub.groupby("disc_year", as_index=False).size().rename(columns={"size": "count"}).sort_values("disc_year")
                y_vals = agg["count"].to_numpy(dtype=np.float64)
                y_title = "Nombre d'exoplanètes"
            peak_i = int(np.argmax(y_vals))
            colors = [tk["accent"] if i == peak_i else tk["band_line"] for i in range(len(y_vals))]
            fig.add_trace(
                go.Bar(
                    x=agg["disc_year"],
                    y=y_vals,
                    marker_color=colors,
                    name=y_title,
                )
            )
            title = title or f"{y_title} par année de découverte"
            fig.update_layout(xaxis_title="Année de découverte", yaxis_title=y_title, showlegend=False)
            reading_text, reading_parts = _parse_bold_parts(
                f"Le pic annuel atteint **{_fmt_num(float(y_vals[peak_i]), lang)}** en **{int(agg.iloc[peak_i]['disc_year'])}** (**n = {_fmt_int(n_valid, lang)}** planètes datées)."
            )
            table_df = agg
        elif y_col is None:
            s_cat = df[x_col].dropna().astype(str)
            n_valid = len(s_cat)
            capped = _top_n_with_other(s_cat, top_n=min(spec.top_n, 12), other_label=other_lbl)
            vc = capped.value_counts()
            cats = vc.index.tolist()
            vals = [int(v) for v in vc.values.tolist()]
            long_names = max((len(c) for c in cats), default=0) > 12 or len(cats) >= 6
            colors = [get_category_color(c, idx) for idx, c in enumerate(cats)]
            if long_names:
                fig.add_trace(
                    go.Bar(
                        x=vals[::-1],
                        y=cats[::-1],
                        orientation="h",
                        marker_color=colors[::-1],
                        text=[_fmt_int(v, lang) for v in vals[::-1]],
                        textposition="outside",
                        cliponaxis=False,
                        name=col_name_pretty(x_col, lang, False),
                    )
                )
                fig.update_layout(
                    xaxis_title="Nombre d'exoplanètes" if not is_en else "Number of exoplanets",
                    yaxis_title=col_name_pretty(x_col, lang, False),
                    showlegend=False,
                )
            else:
                fig.add_trace(
                    go.Bar(
                        x=cats,
                        y=vals,
                        marker_color=colors,
                        text=[_fmt_int(v, lang) for v in vals],
                        textposition="outside",
                        cliponaxis=False,
                        name=col_name_pretty(x_col, lang, False),
                    )
                )
                fig.update_layout(
                    xaxis_title=col_name_pretty(x_col, lang, False),
                    yaxis_title="Nombre d'exoplanètes" if not is_en else "Number of exoplanets",
                    showlegend=False,
                )
            title = title or f"Comparaison des effectifs par {col_name_pretty(x_col, lang, False).lower()}"
            share0 = vals[0] / max(1, n_valid) * 100.0
            second_b = f", devant **{cats[1]}** (**{_fmt_int(vals[1], lang)}**)" if len(cats) > 1 else ""
            reading_text, reading_parts = _parse_bold_parts(
                f"**{cats[0]}** arrive en tête avec **{_fmt_int(vals[0], lang)}** planètes (**{_fmt_num(share0, lang, 1)} %** sur **n = {_fmt_int(n_valid, lang)}**){second_b}."
            )
            table_df = pd.DataFrame({col_name_pretty(x_col, lang, False): cats, "Planètes": vals})
        else:
            meta_y = COLUMN_META[y_col]
            unit = meta_y.get("unit") or ""
            unit_sp = f" {unit}" if unit else ""
            sub = df[[x_col, y_col]].dropna().copy()
            sub[y_col] = pd.to_numeric(sub[y_col], errors="coerce")
            sub = sub.dropna()
            n_valid = len(sub)
            sub[x_col] = _top_n_with_other(sub[x_col], top_n=min(spec.top_n, 10), other_label=other_lbl)
            agg = sub.groupby(x_col, observed=False)[y_col].agg(n="count", median="median").reset_index().sort_values("median", ascending=False)
            cats = agg[x_col].astype(str).tolist()
            meds = agg["median"].to_numpy(dtype=np.float64)
            colors = (
                [_temp_value_to_hex(float(m), float(meds.min()), float(meds.max())) for m in meds]
                if meta_y.get("is_temperature")
                else [get_category_color(c, idx) for idx, c in enumerate(cats)]
            )
            fig.add_trace(
                go.Bar(
                    x=meds[::-1],
                    y=cats[::-1],
                    orientation="h",
                    marker_color=colors[::-1],
                    text=[f"{_fmt_num(float(m), lang)}{unit_sp}" for m in meds[::-1]],
                    textposition="outside",
                    cliponaxis=False,
                    name=col_name_pretty(y_col, lang, True),
                )
            )
            if meta_y.get("earth_ref") is not None:
                fig.add_vline(
                    x=meta_y["earth_ref"],
                    line_width=1.8,
                    line_dash="dash",
                    line_color="#10b981",
                    annotation_text=meta_y["earth_label_fr"],
                    annotation_position="top right",
                    annotation_font_color="#10b981",
                )
            title = title or f"Médiane de {col_name_pretty(y_col, lang, False).lower()} par {col_name_pretty(x_col, lang, False).lower()}"
            fig.update_layout(
                xaxis_title=f"Médiane — {col_name_pretty(y_col, lang, True)}",
                yaxis_title=col_name_pretty(x_col, lang, False),
                showlegend=False,
            )
            reading_text, reading_parts = _parse_bold_parts(
                f"**{cats[0]}** affiche la médiane la plus élevée (**{_fmt_num(float(meds[0]), lang)}{unit_sp}**), "
                f"contre **{_fmt_num(float(meds[-1]), lang)}{unit_sp}** pour **{cats[-1]}** (**n = {_fmt_int(n_valid, lang)}**)."
            )
            table_df = agg.rename(columns={x_col: col_name_pretty(x_col, lang, False), "n": "Planètes", "median": f"Médiane ({unit})"})

    # 5. COURBE TEMPORELLE (par disc_year)
    elif ct == "line":
        y_col = spec.y if (spec.y and COLUMN_META[spec.y]["kind"] == "numeric") else None
        sub = df[["disc_year"] + ([y_col] if y_col else [])].dropna().copy()
        sub["disc_year"] = pd.to_numeric(sub["disc_year"], errors="coerce")
        sub = sub.dropna().sort_values("disc_year")
        n_valid = len(sub)
        if y_col:
            meta_y = COLUMN_META[y_col]
            unit = meta_y.get("unit") or ""
            unit_sp = f" {unit}" if unit else ""
            agg = sub.groupby("disc_year", as_index=False)[y_col].agg(n="count", median="median").sort_values("disc_year")
            fig.add_trace(
                go.Scatter(
                    x=agg["disc_year"],
                    y=agg["median"],
                    mode="lines+markers",
                    name=f"Médiane {col_name_pretty(y_col, lang, True)}",
                    line={"color": tk["accent"], "width": 2.4},
                    marker={"size": 6, "color": tk["accent"]},
                )
            )
            if meta_y.get("earth_ref") is not None:
                fig.add_hline(
                    y=meta_y["earth_ref"],
                    line_dash="dash",
                    line_color="#10b981",
                    annotation_text=meta_y["earth_label_fr"],
                    annotation_font_color="#10b981",
                )
            title = title or f"Évolution de la médiane de {col_name_pretty(y_col, lang, False).lower()} par année"
            fig.update_layout(xaxis_title="Année de découverte", yaxis_title=col_name_pretty(y_col, lang, True), showlegend=True)
            peak_row = agg.loc[agg["median"].idxmax()]
            reading_text, reading_parts = _parse_bold_parts(
                f"Sur **{int(agg['disc_year'].min())}–{int(agg['disc_year'].max())}** (**n = {_fmt_int(n_valid, lang)}**), "
                f"la médiane culmine à **{_fmt_num(float(peak_row['median']), lang)}{unit_sp}** en **{int(peak_row['disc_year'])}** "
                f"(**{_fmt_num(float(agg.iloc[-1]['median']), lang)}{unit_sp}** en **{int(agg.iloc[-1]['disc_year'])}**)."
            )
            table_df = agg.rename(columns={"disc_year": "Année", "n": "Planètes", "median": f"Médiane ({unit})"})
        else:
            agg = sub.groupby("disc_year", as_index=False).size().rename(columns={"size": "discoveries"}).sort_values("disc_year")
            agg["cumul"] = agg["discoveries"].cumsum()
            peak_row = agg.loc[agg["discoveries"].idxmax()]
            fig.add_trace(
                go.Scatter(
                    x=agg["disc_year"],
                    y=agg["discoveries"],
                    mode="lines+markers",
                    name="Découvertes / an" if not is_en else "Discoveries / year",
                    line={"color": tk["accent"], "width": 2.4},
                    marker={"size": 6, "color": tk["accent"]},
                    fill="tozeroy",
                    fillcolor=tk["band_fill"],
                )
            )
            fig.add_annotation(
                x=int(peak_row["disc_year"]),
                y=int(peak_row["discoveries"]),
                text=f"Pic {int(peak_row['disc_year'])} ({_fmt_int(int(peak_row['discoveries']), lang)})",
                showarrow=True,
                arrowhead=2,
                font={"color": tk["accent_text"], "size": 11},
                arrowcolor=tk["accent"],
            )
            title = title or ("Évolution annuelle des découvertes d'exoplanètes" if not is_en else "Annual exoplanet discoveries")
            fig.update_layout(
                xaxis_title="Année de découverte" if not is_en else "Discovery year",
                yaxis_title="Planètes découvertes" if not is_en else "Discovered planets",
                showlegend=True,
            )
            reading_text, reading_parts = _parse_bold_parts(
                f"Les découvertes progressent de **{int(agg['disc_year'].min())}** à **{int(agg['disc_year'].max())}** (**n = {_fmt_int(n_valid, lang)}**), "
                f"avec un pic de **{_fmt_int(int(peak_row['discoveries']), lang)}** planètes en **{int(peak_row['disc_year'])}** "
                f"(médiane : **{_fmt_num(float(agg['discoveries'].median()), lang)}**/an)."
            )
            table_df = agg.rename(columns={"disc_year": "Année", "discoveries": "Découvertes", "cumul": "Cumul"})

    # 6. CHANDELIER / CANDLESTICK (min, max, début, fin par année — cohérent avec le tableau et la courbe !)
    elif ct == "candlestick":
        y_col = spec.y if (spec.y and COLUMN_META[spec.y]["kind"] == "numeric") else None
        sub = df[["disc_year"] + ([y_col] if y_col else [])].dropna().copy()
        sub["disc_year"] = pd.to_numeric(sub["disc_year"], errors="coerce")
        sub = sub.dropna().sort_values("disc_year")
        n_valid = len(sub)

        if y_col:
            meta_y = COLUMN_META[y_col]
            unit = meta_y.get("unit") or ""
            unit_sp = f" {unit}" if unit else ""
            has_outliers_option = True
            p99 = float(np.percentile(sub[y_col], 99))
            if spec.clip_outliers and float(sub[y_col].max()) > p99 * 1.05:
                sub_p = sub[sub[y_col] <= p99]
                masked_outliers = int(n_valid - len(sub_p))
                clip_threshold = p99
            else:
                sub_p = sub
            agg = (
                sub_p.groupby("disc_year", as_index=False)[y_col]
                .agg(
                    n="count",
                    low="min",
                    open=lambda s: float(np.percentile(s, 25)),
                    median="median",
                    close=lambda s: float(np.percentile(s, 75)),
                    high="max",
                )
                .sort_values("disc_year")
            )
            agg_filtered = agg[agg["n"] >= 3]
            if not agg_filtered.empty:
                agg = agg_filtered
            fig.add_trace(
                go.Candlestick(
                    x=agg["disc_year"],
                    open=agg["open"],
                    high=agg["high"],
                    low=agg["low"],
                    close=agg["close"],
                    name=f"Q1–Q3 / Min–Max ({unit})",
                    increasing_line_color="#10b981",
                    decreasing_line_color="#ef4444",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=agg["disc_year"],
                    y=agg["median"],
                    mode="lines+markers",
                    name="Médiane annuelle",
                    line={"color": tk["accent"], "width": 1.8},
                    marker={"size": 4},
                )
            )
            title = title or f"Chandelier annuel — {col_name_pretty(y_col, lang, True)} (Min / Q1 / Médiane / Q3 / Max)"
            fig.update_layout(xaxis_title="Année de découverte", yaxis_title=col_name_pretty(y_col, lang, True), xaxis_rangeslider_visible=False)
            peak_r = agg.loc[agg["high"].idxmax()]
            out_c = f" ; **{_fmt_int(masked_outliers, lang)}** extrêmes masqués" if masked_outliers > 0 else ""
            reading_text, reading_parts = _parse_bold_parts(
                f"Sur **{int(agg['disc_year'].min())}–{int(agg['disc_year'].max())}** (**n = {_fmt_int(n_valid, lang)}**{out_c}), "
                f"le maximum annuel atteint **{_fmt_num(float(peak_r['high']), lang)}{unit_sp}** en **{int(peak_r['disc_year'])}** "
                f"(médiane : **{_fmt_num(float(peak_r['median']), lang)}{unit_sp}**)."
            )
            table_df = agg.rename(columns={"disc_year": "Année", "n": "Planètes", "low": "Min", "open": "Q1", "median": "Médiane", "close": "Q3", "high": "Max"})
        else:
            # Chandelier d'évolution annuelle des découvertes :
            # open = effectif année précédente, close = effectif année courante (EXACTEMENT identique à la courbe !),
            # low = min(open, close), high = max(open, close)
            agg = sub.groupby("disc_year", as_index=False).size().rename(columns={"size": "discoveries"}).sort_values("disc_year")
            agg["open"] = agg["discoveries"].shift(1).fillna(agg["discoveries"]).astype(int)
            agg["close"] = agg["discoveries"].astype(int)
            agg["low"] = np.minimum(agg["open"], agg["close"]).astype(int)
            agg["high"] = np.maximum(agg["open"], agg["close"]).astype(int)
            agg["variation"] = (agg["close"] - agg["open"]).astype(int)

            fig.add_trace(
                go.Candlestick(
                    x=agg["disc_year"],
                    open=agg["open"],
                    high=agg["high"],
                    low=agg["low"],
                    close=agg["close"],
                    name="Variation annuelle (N-1 → N)",
                    increasing_line_color="#10b981",
                    decreasing_line_color="#ef4444",
                )
            )
            title = title or "Chandelier des découvertes annuelles (début = année N-1, fin = année N)"
            fig.update_layout(
                xaxis_title="Année de découverte",
                yaxis_title="Planètes découvertes",
                xaxis_rangeslider_visible=False,
                showlegend=True,
            )
            peak_r = agg.loc[agg["close"].idxmax()]
            best_jump = agg.loc[agg["variation"].idxmax()]
            n_up = int((agg["variation"] > 0).sum())
            reading_text, reading_parts = _parse_bold_parts(
                f"De **{int(agg['disc_year'].min())}** à **{int(agg['disc_year'].max())}** (**n = {_fmt_int(n_valid, lang)}**), "
                f"**{n_up}** années sont en hausse avec un pic de **{_fmt_int(int(peak_r['close']), lang)}** découvertes en **{int(peak_r['disc_year'])}** "
                f"(plus forte hausse : **+{_fmt_int(int(best_jump['variation']), lang)}**)."
            )
            table_df = agg[["disc_year", "open", "close", "low", "high", "variation"]].rename(
                columns={"disc_year": "Année", "open": "Début (N-1)", "close": "Découvertes (N)", "low": "Min", "high": "Max", "variation": "Variation"}
            )

    # 7. AIRE EMPILÉE (évolution temporelle par catégorie <= 6 + Autres)
    elif ct == "area":
        grp_col = spec.group_by or "discoverymethod"
        sub = df[["disc_year", grp_col]].dropna().copy()
        sub["disc_year"] = pd.to_numeric(sub["disc_year"], errors="coerce")
        sub = sub.dropna()
        n_valid = len(sub)
        sub[grp_col] = _top_n_with_other(sub[grp_col], top_n=5, other_label=other_lbl)
        piv = sub.groupby(["disc_year", grp_col], observed=False).size().unstack(fill_value=0).sort_index()
        col_order = piv.sum().sort_values(ascending=False).index.tolist()
        for idx_c, cat_name in enumerate(col_order):
            c_hex = get_category_color(str(cat_name), idx_c)
            fig.add_trace(
                go.Scatter(
                    x=piv.index,
                    y=piv[cat_name],
                    mode="lines",
                    stackgroup="one",
                    name=str(cat_name),
                    line={"width": 1.2, "color": c_hex},
                )
            )
        title = title or f"Aire empilée des découvertes par {col_name_pretty(grp_col, lang, False).lower()}"
        fig.update_layout(
            xaxis_title="Année de découverte",
            yaxis_title="Planètes découvertes",
            legend_title_text=col_name_pretty(grp_col, lang, False),
        )
        top_cat = str(col_order[0])
        top_tot = int(piv[top_cat].sum())
        reading_text, reading_parts = _parse_bold_parts(
            f"**{top_cat}** concentre **{_fmt_num(top_tot / max(1, n_valid) * 100.0, lang, 1)} %** des découvertes cumulées "
            f"(**{_fmt_int(top_tot, lang)}** sur **n = {_fmt_int(n_valid, lang)}**, **{int(piv.index.min())}–{int(piv.index.max())}**)."
        )
        table_df = piv[col_order].reset_index().rename(columns={"disc_year": "Année"})

    # 8. NUAGE DE POINTS (marqueurs seuls, JAMAIS de lignes, WebGL > 1000 pts, log auto, couleur sémantique)
    elif ct == "scatter":
        x_col = spec.x
        y_col = spec.y or "pl_rade"
        color_col = spec.group_by or "discoverymethod"
        meta_x, meta_y = COLUMN_META[x_col], COLUMN_META[y_col]
        cols_need = list(dict.fromkeys([x_col, y_col, color_col, "pl_name"]))
        cols_need = [c for c in cols_need if c in df.columns]
        sub = df[cols_need].dropna(subset=[x_col, y_col]).copy()
        sub[x_col] = pd.to_numeric(sub[x_col], errors="coerce")
        sub[y_col] = pd.to_numeric(sub[y_col], errors="coerce")
        sub = sub.dropna(subset=[x_col, y_col])
        if meta_x.get("log_preferred"):
            sub = sub[sub[x_col] > 0]
        if meta_y.get("log_preferred"):
            sub = sub[sub[y_col] > 0]
        n_valid = len(sub)
        if n_valid == 0:
            raise ValueError(f"Aucune paire valide pour {x_col} vs {y_col}.")

        has_outliers_option = True
        if spec.clip_outliers and n_valid >= 30:
            px99 = float(np.percentile(sub[x_col], 99.5))
            py99 = float(np.percentile(sub[y_col], 99.5))
            sub_plot = sub[(sub[x_col] <= px99) & (sub[y_col] <= py99)].copy()
            masked_outliers = int(n_valid - len(sub_plot))
        else:
            sub_plot = sub.copy()

        trace_cls = go.Scattergl if len(sub_plot) > WEBGL_SCATTER_THRESHOLD else go.Scatter
        if meta_x.get("is_temperature") or meta_y.get("is_temperature"):
            t_col = x_col if meta_x.get("is_temperature") else y_col
            names = sub_plot["pl_name"].astype(str).to_numpy() if "pl_name" in sub_plot.columns else np.arange(len(sub_plot))
            fig.add_trace(
                trace_cls(
                    x=sub_plot[x_col].to_numpy(),
                    y=sub_plot[y_col].to_numpy(),
                    mode="markers",
                    name="Exoplanètes",
                    text=names,
                    marker={
                        "size": 6,
                        "opacity": 0.65,
                        "color": sub_plot[t_col].to_numpy(),
                        "colorscale": TEMPERATURE_COLORSCALE,
                        "colorbar": {"title": col_name_pretty(t_col, lang, True)},
                    },
                    hovertemplate=f"<b>%{{text}}</b><br>{col_name_pretty(x_col, lang, True)} : %{{x:.3g}}<br>{col_name_pretty(y_col, lang, True)} : %{{y:.3g}}<extra></extra>",
                )
            )
        else:
            sub_plot[color_col] = _top_n_with_other(sub_plot[color_col].fillna(other_lbl), top_n=7, other_label=other_lbl)
            for idx_g, (g_name, g_df) in enumerate(sub_plot.groupby(color_col, observed=False)):
                names = g_df["pl_name"].astype(str).to_numpy() if "pl_name" in g_df.columns else np.arange(len(g_df))
                fig.add_trace(
                    trace_cls(
                        x=g_df[x_col].to_numpy(),
                        y=g_df[y_col].to_numpy(),
                        mode="markers",
                        name=str(g_name),
                        text=names,
                        marker={"size": 6, "opacity": 0.62, "color": get_category_color(str(g_name), idx_g)},
                        hovertemplate=f"<b>%{{text}}</b><br>{col_name_pretty(x_col, lang, True)} : %{{x:.3g}}<br>{col_name_pretty(y_col, lang, True)} : %{{y:.3g}}<extra>{html.escape(str(g_name))}</extra>",
                    )
                )

        # Échelle logarithmique automatique si les valeurs couvrent > 2 ordres de grandeur
        use_log_x = spec.log_x if spec.log_x is not None else (
            bool(meta_x.get("log_preferred")) and float(sub_plot[x_col].min()) > 0 and float(sub_plot[x_col].max() / sub_plot[x_col].min()) >= 100
        )
        use_log_y = spec.log_y if spec.log_y is not None else (
            bool(meta_y.get("log_preferred")) and float(sub_plot[y_col].min()) > 0 and float(sub_plot[y_col].max() / sub_plot[y_col].min()) >= 100
        )
        if use_log_x:
            fig.update_xaxes(type="log")
        if use_log_y:
            fig.update_yaxes(type="log")

        if meta_x.get("earth_ref") is not None:
            fig.add_vline(x=meta_x["earth_ref"], line_dash="dash", line_color="#10b981", annotation_text=meta_x["earth_label_fr"], annotation_font_color="#10b981")
        if meta_y.get("earth_ref") is not None:
            fig.add_hline(y=meta_y["earth_ref"], line_dash="dash", line_color="#10b981", annotation_text=meta_y["earth_label_fr"], annotation_font_color="#10b981")

        title = title or f"{col_name_pretty(y_col, lang, True)} vs {col_name_pretty(x_col, lang, True)}"
        fig.update_layout(
            xaxis_title=col_name_pretty(x_col, lang, True),
            yaxis_title=col_name_pretty(y_col, lang, True),
            legend_title_text=col_name_pretty(color_col, lang, False),
        )
        corr_r = float(np.corrcoef(np.log10(sub_plot[x_col]) if use_log_x else sub_plot[x_col], np.log10(sub_plot[y_col]) if use_log_y else sub_plot[y_col])[0, 1]) if len(sub_plot) >= 3 else 0.0
        if not np.isfinite(corr_r):
            corr_r = 0.0
        out_txt = f" ; **{_fmt_int(masked_outliers, lang)}** extrêmes masqués" if masked_outliers > 0 else ""
        u_x = f" {meta_x.get('unit')}" if meta_x.get("unit") else ""
        u_y = f" {meta_y.get('unit')}" if meta_y.get("unit") else ""
        reading_text, reading_parts = _parse_bold_parts(
            f"Corrélation **r = {_fmt_num(corr_r, lang, 2)}** sur **n = {_fmt_int(n_valid, lang)}** planètes "
            f"(médianes : **{_fmt_num(float(sub_plot[x_col].median()), lang)}{u_x}** et **{_fmt_num(float(sub_plot[y_col].median()), lang)}{u_y}**{out_txt})."
        )
        table_df = sub_plot[[c for c in ["pl_name", x_col, y_col, color_col] if c in sub_plot.columns]].head(25)

    # 9. HEATMAP (corrélations divergentes centrées sur 0 ou croisement 2 catégories <= 12x12)
    elif ct == "heatmap":
        if spec.x == "corr" or spec.y is None:
            cand_cols = [c for c in ["pl_eqt", "pl_rade", "pl_bmasse", "pl_orbper", "pl_insol", "st_teff", "st_mass", "sy_dist_ly"] if c in df.columns]
            num_df = df[cand_cols].apply(pd.to_numeric, errors="coerce")
            n_valid = int(num_df.dropna(how="all").shape[0])
            corr = num_df.corr().round(2)
            pretty_lbls = [col_name_pretty(c, lang, False) for c in corr.columns]
            fig.add_trace(
                go.Heatmap(
                    z=corr.to_numpy(),
                    x=pretty_lbls,
                    y=pretty_lbls,
                    zmin=-1.0,
                    zmax=1.0,
                    zmid=0.0,
                    colorscale="RdBu_r",
                    text=corr.to_numpy(),
                    texttemplate="%{text:.2f}",
                    colorbar={"title": "Corrélation (r)"},
                )
            )
            title = title or ("Matrice de corrélation des paramètres physiques" if not is_en else "Physical parameters correlation matrix")
            # Trouver la plus forte corrélation hors diagonale
            best_pair = ("", "", 0.0)
            for i in range(len(corr.columns)):
                for j in range(i + 1, len(corr.columns)):
                    v = float(corr.iloc[i, j])
                    if np.isfinite(v) and abs(v) > abs(best_pair[2]):
                        best_pair = (pretty_lbls[i], pretty_lbls[j], v)
            reading_text, reading_parts = _parse_bold_parts(
                f"Plus forte corrélation entre **{best_pair[0]}** et **{best_pair[1]}** (**r = {_fmt_num(best_pair[2], lang, 2)}**, **n = {_fmt_int(n_valid, lang)}**)."
            )
            table_df = corr.reset_index().rename(columns={"index": "Variable"})
        else:
            sub = df[[spec.x, spec.y]].dropna().copy()
            n_valid = len(sub)
            sub[spec.x] = _top_n_with_other(sub[spec.x], top_n=7, other_label=other_lbl)
            sub[spec.y] = _top_n_with_other(sub[spec.y], top_n=6, other_label=other_lbl)
            ctab = pd.crosstab(sub[spec.y], sub[spec.x])
            fig.add_trace(
                go.Heatmap(
                    z=ctab.to_numpy(),
                    x=ctab.columns.astype(str).tolist(),
                    y=ctab.index.astype(str).tolist(),
                    colorscale="Blues",
                    text=ctab.to_numpy(),
                    texttemplate="%{text}",
                    colorbar={"title": "Planètes"},
                )
            )
            title = title or f"Croisement {col_name_pretty(spec.x, lang, False)} × {col_name_pretty(spec.y, lang, False)}"
            max_v = int(ctab.to_numpy().max())
            max_pos = np.unravel_index(int(np.argmax(ctab.to_numpy())), ctab.shape)
            reading_text, reading_parts = _parse_bold_parts(
                f"Le croisement le plus fréquent réunit **{ctab.columns[max_pos[1]]}** et **{ctab.index[max_pos[0]]}** (**{_fmt_int(max_v, lang)}** planètes sur **n = {_fmt_int(n_valid, lang)}**)."
            )
            table_df = ctab.reset_index()

    # 10. RADAR (comparaison normalisée des profils types de planètes ou planètes représentatives)
    elif ct == "radar":
        axes_cols = [c for c in ["pl_eqt", "pl_rade", "pl_bmasse", "pl_orbper", "st_teff"] if c in df.columns]
        if spec.x == "pl_name" and "pl_name" in df.columns:
            sort_col = spec.y if (spec.y and spec.y in axes_cols) else "pl_rade"
            sub = df[["pl_name"] + axes_cols].dropna().copy()
            n_valid = len(sub)
            top_p = sub.sort_values(sort_col, ascending=False).drop_duplicates(subset=["pl_name"]).head(5).set_index("pl_name")
            norm = top_p.copy()
            for c in axes_cols:
                c_min, c_max = float(norm[c].min()), float(norm[c].max())
                norm[c] = (norm[c] - c_min) / max(1e-9, c_max - c_min) * 100.0
            theta_labels = [col_name_pretty(c, lang, False) for c in axes_cols]
            theta_closed = theta_labels + [theta_labels[0]]
            for idx_p, (pname, row) in enumerate(norm.iterrows()):
                r_vals = [float(row[c]) for c in axes_cols]
                r_closed = r_vals + [r_vals[0]]
                col_hex = get_category_color(str(pname), idx_p)
                fig.add_trace(
                    go.Scatterpolar(
                        r=r_closed,
                        theta=theta_closed,
                        fill="toself",
                        name=str(pname),
                        line={"color": col_hex, "width": 2},
                        opacity=0.65,
                    )
                )
            title = title or ("Profil comparé de 5 exoplanètes (indices normalisés 0–100)" if not is_en else "Compared profiles of 5 exoplanets (normalized 0–100)")
            fig.update_layout(polar={"radialaxis": {"visible": True, "range": [0, 100]}}, showlegend=True)
            reading_text, reading_parts = _parse_bold_parts(
                f"Profils normalisés (0–100) comparant **{len(norm)}** exoplanètes nommées (**{', '.join(norm.index.astype(str).tolist()[:3])}…**) sur **n = {_fmt_int(n_valid, lang)}** planètes complètes."
            )
            table_df = top_p.round(2).reset_index().rename(columns={"pl_name": "Planète" if not is_en else "Planet"})
        else:
            sub = df[["planet_type"] + axes_cols].dropna().copy()
            n_valid = len(sub)
            meds = sub.groupby("planet_type", observed=False)[axes_cols].median()
            norm = meds.copy()
            for c in axes_cols:
                c_min, c_max = float(norm[c].min()), float(norm[c].max())
                norm[c] = (norm[c] - c_min) / max(1e-9, c_max - c_min) * 100.0
            theta_labels = [col_name_pretty(c, lang, False) for c in axes_cols]
            theta_closed = theta_labels + [theta_labels[0]]
            for idx_p, (ptype, row) in enumerate(norm.iterrows()):
                r_vals = [float(row[c]) for c in axes_cols]
                r_closed = r_vals + [r_vals[0]]
                col_hex = get_category_color(str(ptype), idx_p)
                fig.add_trace(
                    go.Scatterpolar(
                        r=r_closed,
                        theta=theta_closed,
                        fill="toself",
                        name=str(ptype),
                        line={"color": col_hex, "width": 2},
                        opacity=0.65,
                    )
                )
            title = title or "Profil comparé des types de planètes (indices normalisés 0–100)"
            fig.update_layout(polar={"radialaxis": {"visible": True, "range": [0, 100]}}, showlegend=True)
            reading_text, reading_parts = _parse_bold_parts(
                f"Profils médians normalisés (0–100) comparant **{len(norm)}** types de planètes sur **n = {_fmt_int(n_valid, lang)}** planètes complètes."
            )
            table_df = meds.round(2).reset_index()

    # 11. TREEMAP (hiérarchie sur 2 niveaux catégoriels <= 10 chacun)
    elif ct == "treemap":
        p1 = spec.x if COLUMN_META[spec.x]["kind"] == "categorical" else "discoverymethod"
        p2 = spec.y if (spec.y and COLUMN_META[spec.y]["kind"] == "categorical" and spec.y != p1) else (
            "disc_locale" if p1 != "disc_locale" else "planet_type"
        )
        sub = df[[p1, p2]].dropna().copy()
        n_valid = len(sub)
        sub[p1] = _top_n_with_other(sub[p1], top_n=7, other_label=other_lbl)
        sub[p2] = _top_n_with_other(sub[p2], top_n=6, other_label=other_lbl)
        agg = sub.groupby([p1, p2], observed=False).size().reset_index(name="count")
        agg = agg[agg["count"] > 0].sort_values("count", ascending=False)

        labels_t: list[str] = ["Exoplanètes"]
        parents_t: list[str] = [""]
        values_t: list[int] = [int(agg["count"].sum())]
        colors_t: list[str] = [tk["bg_card_elevated"]]
        for g1, grp_df in agg.groupby(p1, observed=False):
            g1_s = str(g1)
            labels_t.append(g1_s)
            parents_t.append("Exoplanètes")
            values_t.append(int(grp_df["count"].sum()))
            colors_t.append(get_category_color(g1_s))
            for _, r in grp_df.iterrows():
                labels_t.append(f"{g1_s} · {r[p2]}")
                parents_t.append(g1_s)
                values_t.append(int(r["count"]))
                colors_t.append(get_category_color(g1_s))

        fig.add_trace(
            go.Treemap(
                labels=labels_t,
                parents=parents_t,
                values=values_t,
                branchvalues="total",
                marker={"colors": colors_t},
                textinfo="label+value+percent parent",
            )
        )
        title = title or f"Hiérarchie : {col_name_pretty(p1, lang, False)} → {col_name_pretty(p2, lang, False)}"
        top_row = agg.iloc[0]
        reading_text, reading_parts = _parse_bold_parts(
            f"Le bloc principal associe **{top_row[p1]}** et **{top_row[p2]}** avec **{_fmt_int(int(top_row['count']), lang)}** planètes "
            f"(**{_fmt_num(int(top_row['count']) / max(1, n_valid) * 100.0, lang, 1)} %** sur **n = {_fmt_int(n_valid, lang)}**)."
        )
        table_df = agg.rename(columns={p1: col_name_pretty(p1, lang, False), p2: col_name_pretty(p2, lang, False), "count": "Planètes"})

    _apply_common_layout(fig, title=title, theme=theme, source_footer=source_footer)
    return {
        "spec": spec.model_dump(),
        "chart_type": ct,
        "chart_type_label": chart_type_label(ct, lang),
        "title": title,
        "fig": fig,
        "fig_json": json.loads(fig.to_json()),
        "n_valid": int(n_valid),
        "total_n": int(total_n),
        "masked_outliers": int(masked_outliers),
        "clip_threshold": float(clip_threshold) if clip_threshold is not None else None,
        "has_outliers_option": bool(has_outliers_option),
        "reading_text": reading_text,
        "reading_parts": reading_parts,
        "source_label": f"NASA Exoplanet Archive (pscomppars) · {date_str}",
        "compatible_types": get_compatible_switch_types(spec),
        "table_records": json.loads(table_df.head(50).to_json(orient="records")) if not table_df.empty else [],
        "table_columns": [str(c) for c in table_df.columns.tolist()] if not table_df.empty else [],
    }


def generate_explorer_dashboard(
    df: pd.DataFrame,
    *,
    prompt: str,
    selected_types: list[str],
    primary_var: str | None = None,
    secondary_var: str | None = None,
    group_by: str | None = None,
    clip_outliers: bool = True,
    theme: str = "dark",
    lang: str = "fr",
    total_full_rows: int | None = None,
    use_filtered: bool = False,
    on_progress=None,
) -> dict[str, Any]:
    """Orchestre les 3 étapes rapides côté serveur (objectif << 20 s, généralement < 1 s) :
    1. Analyse + cohérence serveur -> 2. Calcul des données -> 3. Création des graphiques + synthèse/récap."""
    def _step(msg: str) -> None:
        if callable(on_progress):
            on_progress(msg)

    _step("Étape 1/3 : Analyse de la demande et vérification de cohérence…")
    wiz = analyze_prompt_for_wizard(prompt, df, df, lang=lang)
    explicit_choices = [c for c in (selected_types or []) if c in CHART_TYPE_LABELS_FR and c != "auto"]
    user_explicit = bool(explicit_choices)
    eff_pvar = primary_var if (primary_var and primary_var in COLUMN_META) else wiz["primary_var"]
    eff_svar = secondary_var if (secondary_var and secondary_var in COLUMN_META) else wiz.get("secondary_var")
    eff_grp = group_by if (group_by and group_by in COLUMN_META) else wiz["group_by"]

    plan = build_specs_from_wizard(
        prompt=prompt,
        selected_types=selected_types,
        primary_var=eff_pvar,
        secondary_var=eff_svar,
        group_by=eff_grp,
        clip_outliers=clip_outliers,
        lang=lang,
        wizard_info=wiz,
    )
    checked_specs, coherence_warnings = verify_plan_coherence(
        intent=wiz["intent"],
        specs=plan.specs,
        user_explicit=user_explicit,
        primary_var=eff_pvar,
        secondary_var=eff_svar,
        group_by=eff_grp,
        clip_outliers=clip_outliers,
        lang=lang,
    )

    _step("Étape 2/3 : Calcul des données réelles et agrégations serveur (NASA pscomppars)…")
    date_str = get_dataset_date_str()

    _step("Étape 3/3 : Création des graphiques interactifs et textes de lecture…")
    artifacts: list[dict[str, Any]] = []
    for sp in checked_specs:
        art = build_chart_artifact(df, sp, theme=theme, lang=lang, dataset_date=date_str)
        artifacts.append(art)

    summary_data, recap_data = build_plain_summary_and_recap(
        prompt=prompt,
        intent=wiz["intent"],
        artifacts=artifacts,
        total_full=int(total_full_rows if total_full_rows is not None else len(df)),
        nb_rows=len(df),
        use_filtered=use_filtered,
        dataset_date=date_str,
        lang=lang,
    )

    return {
        "prompt": prompt.strip(),
        "intent": wiz["intent"],
        "understood": plan.understood,
        "reasoning": plan.reasoning,
        "summary": summary_data,
        "recap": recap_data,
        "coherence_warnings": coherence_warnings,
        "artifacts": artifacts,
        "total_rows": len(df),
        "dataset_date": date_str,
        "clip_outliers": clip_outliers,
    }


def render_markdown_inline_code_html(text: str) -> str:
    """Rend proprement le texte d'analyse en convertissant `col` en <code class="sci-inline-code">col</code>
    et **gras** en <strong>gras</strong>, tout en échappant le HTML pour prévenir toute faille XSS."""
    escaped = html.escape(str(text or ""))
    escaped = re.sub(r"`([^`\n]+)`", r'<code class="sci-inline-code">\1</code>', escaped)
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
    return escaped
