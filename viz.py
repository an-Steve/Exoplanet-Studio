"""Tool local de visualisation (`make_dashboard`) — point d'entrée racine."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from langchain_core.tools import tool
from plotly.subplots import make_subplots

RACINE = Path(__file__).resolve().parent
SRC = RACINE / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from viz_pipeline import exporter_dashboard  # noqa: E402


@tool
def make_dashboard(
    titre: str = "Dashboard Exoplanètes — NASA Exoplanet Archive",
    rayon_max: float = 6.0,
) -> str:
    """Génère un dashboard Plotly à 2 graphiques (top méthodes et distribution des rayons) et l'enregistre dans assets/dashboard.html."""
    chemin_csv = RACINE / "data" / "exoplanets.csv"
    if not chemin_csv.exists():
        return f"Erreur : fichier dataset introuvable ({chemin_csv})."

    df = pd.read_csv(chemin_csv)
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Top 5 méthodes de découverte",
            f"Distribution du rayon planétaire (<= {rayon_max} R_Terre)",
        ),
    )

    top5 = df["discoverymethod"].value_counts().head(5)
    fig.add_trace(
        go.Bar(x=top5.index.tolist(), y=top5.values.tolist(), name="Méthodes"),
        row=1,
        col=1,
    )

    rayons = df.loc[df["pl_rade"].notna() & (df["pl_rade"] > 0) & (df["pl_rade"] <= rayon_max), "pl_rade"]
    fig.add_trace(
        go.Histogram(x=rayons.tolist(), nbinsx=50, name="Rayon (R_Terre)"),
        row=1,
        col=2,
    )

    fig.update_layout(title_text=titre, height=480, showlegend=False)
    chemin_sortie = RACINE / "assets" / "dashboard.html"
    chemin_sortie.parent.mkdir(parents=True, exist_ok=True)
    chemin_final = exporter_dashboard(
        [fig],
        chemin=str(chemin_sortie),
        titre=titre,
        sous_titre="Catalogue NASA Exoplanet Archive (pscomppars)",
    )
    return (
        f"Dashboard généré avec succès (2 graphiques, {len(df)} exoplanètes) : "
        f"{os.path.relpath(chemin_final, RACINE)}"
    )
