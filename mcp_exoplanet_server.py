"""Point d'entrée MCP à la racine — délègue vers `src/mcp_server.py`.

Garantit que chaque tool MCP retourne strictement une chaîne de caractères (`str`),
conformément au cahier des charges du mini-projet.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from mcp.server.fastmcp import FastMCP

RACINE = Path(__file__).resolve().parent
SRC = RACINE / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import mcp_server as _srv  # noqa: E402

mcp = FastMCP("analyste-astronomie")


@mcp.tool()
def resumer_dataset(max_lignes: int = 5) -> str:
    """Renvoie un résumé compact du dataset NASA Exoplanet Archive (dimensions, colonnes, stats, échantillon)."""
    return str(_srv.resumer_dataset(max_lignes=max_lignes))


@mcp.tool()
def statistiques(
    colonne: str,
    operation: str = "mean",
    groupe_par: str | None = None,
    top_n: int = 15,
) -> str:
    """Calcule une statistique exacte sur une colonne du dataset, éventuellement regroupée par une colonne catégorielle."""
    return str(
        _srv.statistiques(
            colonne=colonne,
            operation=operation,
            groupe_par=groupe_par,
            top_n=top_n,
        )
    )


@mcp.tool()
def filtrer_et_compter(
    colonne: str,
    operateur: str,
    valeur: str,
    colonne_stats: str | None = None,
    operation: str = "count",
) -> str:
    """Filtre le dataset selon une condition simple puis calcule un effectif ou une statistique sur le sous-ensemble."""
    return str(
        _srv.filtrer_et_compter(
            colonne=colonne,
            operateur=operateur,
            valeur=valeur,
            colonne_stats=colonne_stats,
            operation=operation,
        )
    )


@mcp.tool()
def chercher_documentation(requete: str, k: int = 4) -> str:
    """Recherche sémantique (RAG) dans le corpus documentaire d'astronomie et retourne les passages en JSON (str)."""
    res = _srv.chercher_documentation(requete=requete, k=k)
    if isinstance(res, str):
        return res
    return json.dumps(res, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    mcp.run()
