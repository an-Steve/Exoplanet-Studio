"""Chargement haute performance du catalogue NASA Exoplanet Archive (pscomppars).

Optimisations mises en œuvre :
- Conversion automatique CSV -> Parquet (PyArrow / Snappy) pour des lectures locales rapides.
- Réduction mémoire par typage fin (category, float32, int8/int16).
- Mise en cache Streamlit (@st.cache_data avec ttl=3600) pour le chargement, le filtrage
  et les pré-agrégations.
- Échantillonnage reproductible pour limiter le nombre de points tracés en WebGL.
"""
from __future__ import annotations

import datetime as dt
import os
import tempfile
import time
from pathlib import Path

import pandas as pd
import streamlit as st

RACINE = Path(__file__).resolve().parent.parent

CATEGORY_COLS: tuple[str, ...] = (
    "discoverymethod",
    "disc_locale",
    "disc_facility",
    "pl_bmassprov",
    "st_spectype",
)
INT8_COLS: tuple[str, ...] = ("sy_snum", "sy_pnum")
INT16_COLS: tuple[str, ...] = ("disc_year",)
FLOAT32_COLS: tuple[str, ...] = (
    "pl_orbper",
    "pl_orbsmax",
    "pl_rade",
    "pl_bmasse",
    "pl_orbeccen",
    "pl_insol",
    "pl_eqt",
    "st_teff",
    "st_rad",
    "st_mass",
    "st_met",
    "st_logg",
    "sy_dist",
    "sy_vmag",
)


def resolve_dataset_paths() -> tuple[Path, Path]:
    """Résout les chemins CSV source et cache Parquet local."""
    chemin_env = os.getenv("DATASET_PATH", "data/exoplanets.csv")
    csv_path = (RACINE / chemin_env) if not Path(chemin_env).is_absolute() else Path(chemin_env)
    parquet_path = csv_path.with_suffix(".parquet")
    return csv_path, parquet_path


def optimize_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Convertit les colonnes en types compacts (category, float32, int8/int16)."""
    opt = df.copy()
    for col in CATEGORY_COLS:
        if col in opt.columns:
            opt[col] = opt[col].astype("category")
    for col in INT8_COLS:
        if col in opt.columns and not opt[col].isna().any():
            opt[col] = opt[col].astype("int8")
    for col in INT16_COLS:
        if col in opt.columns and not opt[col].isna().any():
            opt[col] = opt[col].astype("int16")
    for col in FLOAT32_COLS:
        if col in opt.columns:
            opt[col] = pd.to_numeric(opt[col], errors="coerce").astype("float32")
    return opt


def ensure_parquet_cache(csv_path: Path, parquet_path: Path) -> tuple[Path | None, float | None]:
    """Crée ou rafraîchit le fichier Parquet optimisé si absent ou obsolète par rapport au CSV.
    Bascule automatiquement vers le dossier temporaire si le répertoire `data/` est en lecture seule.
    Renvoie (parquet_path_ou_None, csv_raw_mem_mb_si_mesure)."""
    csv_mem_mb: float | None = None
    candidates = [parquet_path, Path(tempfile.gettempdir()) / parquet_path.name]

    # Si un Parquet à jour existe déjà sur l'un des emplacements, l'utiliser directement
    for cand in candidates:
        if cand.exists() and (not csv_path.exists() or cand.stat().st_mtime >= csv_path.stat().st_mtime):
            return cand, None

    if not csv_path.exists():
        return None, None

    raw_df = pd.read_csv(csv_path)
    csv_mem_mb = float(raw_df.memory_usage(deep=True).sum() / (1024**2))
    opt_df = optimize_dtypes(raw_df)

    for cand in candidates:
        try:
            cand.parent.mkdir(parents=True, exist_ok=True)
            opt_df.to_parquet(cand, engine="pyarrow", compression="snappy", index=False)
            return cand, csv_mem_mb
        except OSError:
            continue

    return None, csv_mem_mb


@st.cache_data(ttl=3600, show_spinner=False)
def load_exoplanets() -> tuple[pd.DataFrame, dict]:
    """Charge le dataset une seule fois (Parquet prioritaire, repli CSV) avec métadonnées dynamiques."""
    csv_path, parquet_path = resolve_dataset_paths()
    pq_ready, measured_csv_mb = ensure_parquet_cache(csv_path, parquet_path)

    t0 = time.perf_counter()
    if pq_ready is not None:
        df = pd.read_parquet(pq_ready, engine="pyarrow")
        # Sécuriser les types si le parquet a été généré ailleurs
        df = optimize_dtypes(df)
        storage_format = "Parquet (PyArrow / Snappy)"
        active_file = pq_ready
    else:
        raw_df = pd.read_csv(csv_path)
        measured_csv_mb = float(raw_df.memory_usage(deep=True).sum() / (1024**2))
        df = optimize_dtypes(raw_df)
        storage_format = "CSV"
        active_file = csv_path
    load_time_ms = (time.perf_counter() - t0) * 1000.0

    opt_mem_mb = float(df.memory_usage(deep=True).sum() / (1024**2))
    if measured_csv_mb is None and csv_path.exists():
        # Estimation légère de référence sans relire tout le CSV à chaque démarrage chaud :
        # mesure exacte une seule fois lors de la mise en cache (ttl=3600s)
        measured_csv_mb = float(pd.read_csv(csv_path).memory_usage(deep=True).sum() / (1024**2))
    csv_mem_mb = measured_csv_mb or opt_mem_mb
    mem_reduction_pct = max(0.0, (1.0 - opt_mem_mb / csv_mem_mb) * 100.0) if csv_mem_mb > 0 else 0.0

    mtime_source = csv_path if csv_path.exists() else active_file
    last_updated = dt.datetime.fromtimestamp(mtime_source.stat().st_mtime).strftime("%Y-%m-%d")

    total_cells = df.shape[0] * df.shape[1]
    completeness_pct = float((1.0 - df.isna().sum().sum() / total_cells) * 100.0) if total_cells else 0.0

    meta = {
        "rows": int(len(df)),
        "cols": int(len(df.columns)),
        "methods_count": int(df["discoverymethod"].nunique(dropna=True)) if "discoverymethod" in df.columns else 0,
        "year_min": int(df["disc_year"].min()) if "disc_year" in df.columns else 0,
        "year_max": int(df["disc_year"].max()) if "disc_year" in df.columns else 0,
        "hosts_count": int(df["hostname"].nunique(dropna=True)) if "hostname" in df.columns else 0,
        "completeness_pct": round(completeness_pct, 1),
        "storage_format": storage_format,
        "csv_size_kb": round(csv_path.stat().st_size / 1024.0, 1) if csv_path.exists() else 0.0,
        "parquet_size_kb": round(pq_ready.stat().st_size / 1024.0, 1) if (pq_ready is not None and pq_ready.exists()) else 0.0,
        "opt_mem_mb": round(opt_mem_mb, 3),
        "csv_mem_mb": round(csv_mem_mb, 3),
        "mem_reduction_pct": round(mem_reduction_pct, 1),
        "load_time_ms": round(load_time_ms, 1),
        "last_updated": last_updated,
        "methods_list": sorted(df["discoverymethod"].dropna().astype(str).unique().tolist())
        if "discoverymethod" in df.columns
        else [],
        "locales_list": sorted(df["disc_locale"].dropna().astype(str).unique().tolist())
        if "disc_locale" in df.columns
        else [],
        "radius_max_p99": float(df["pl_rade"].quantile(0.995)) if "pl_rade" in df.columns else 30.0,
    }
    return df, meta


@st.cache_data(ttl=3600, show_spinner=False)
def filter_exoplanets(
    df: pd.DataFrame,
    methods: tuple[str, ...],
    year_range: tuple[int, int],
    radius_range: tuple[float, float],
    include_na_radius: bool,
    locale: str,
) -> pd.DataFrame:
    """Filtre le DataFrame de manière vectorisée et mise en cache."""
    mask = (df["disc_year"] >= year_range[0]) & (df["disc_year"] <= year_range[1])

    if methods:
        mask &= df["discoverymethod"].isin(methods)

    if locale != "__ALL__":
        mask &= df["disc_locale"].astype(str) == locale

    rad_ok = df["pl_rade"].between(radius_range[0], radius_range[1])
    if include_na_radius:
        mask &= rad_ok | df["pl_rade"].isna()
    else:
        mask &= rad_ok

    return df.loc[mask]


def sample_for_scatter(df: pd.DataFrame, max_points: int, seed: int = 42) -> tuple[pd.DataFrame, bool]:
    """Limite le nombre de points tracés via échantillonnage reproductible."""
    if max_points <= 0 or len(df) <= max_points:
        return df, False
    return df.sample(n=max_points, random_state=seed), True


@st.cache_data(ttl=3600, show_spinner=False)
def aggregate_discoveries_by_year(df: pd.DataFrame) -> pd.DataFrame:
    """Pré-agrège les découvertes par année et lieu d'observation."""
    agg = (
        df.groupby(["disc_year", "disc_locale"], observed=True)
        .size()
        .reset_index(name="count")
        .sort_values("disc_year")
    )
    return agg


@st.cache_data(ttl=3600, show_spinner=False)
def aggregate_by_method(df: pd.DataFrame) -> pd.DataFrame:
    """Pré-agrège effectif et rayon médian par méthode de détection."""
    agg = (
        df.groupby("discoverymethod", observed=True)
        .agg(
            count=("pl_name", "count"),
            median_radius=("pl_rade", "median"),
        )
        .reset_index()
        .sort_values("count", ascending=True)
    )
    return agg
