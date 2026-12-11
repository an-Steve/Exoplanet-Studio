"""Page dédiée « Informations sur le dataset » (accessible via le bouton de la barre latérale).

Affiche :
- description scientifique, lien direct vers le dataset utilisé (API TAP CSV NASA), site officiel,
  documentation des colonnes, téléchargement CSV, date de mise à jour et licence ;
- capture visuelle haute définition du dataset (`data/exoplanets.csv`) + extrait CSV brut ;
- corpus documentaire RAG associé (68 pages) avec liens directs vers chaque publication ;
- vérification dynamique de la conformité au cahier des charges Master 2 I2A ;
- statistiques clés (cartes KPI interactives) ;
- dictionnaire bilingue interactif des 24 variables (nom, libellé, unité, type, % NA, description) ;
- aperçu tabulaire interactif et diagnostics de session, mémoire et cache Parquet.
"""
from __future__ import annotations

import html
import io
from pathlib import Path

import pandas as pd
import streamlit as st

from data_loader import load_exoplanets, resolve_dataset_paths
from i18n import build_variable_dictionary, format_int, get_lang, t
from theme import get_theme, render_cosmic_hero_html, render_metric_card_html
from ui_archives import render_archives_section

NASA_ARCHIVE_URL = "https://exoplanetarchive.ipac.caltech.edu/"
# Page interactive officielle de la table pscomppars d'où provient data/exoplanets.csv
NASA_TABLE_PAGE_URL = "https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=PSCompPars"
NASA_DOCS_URL = "https://exoplanetarchive.ipac.caltech.edu/docs/API_PS_columns.html"
NASA_TAP_CSV_URL = (
    "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?"
    "query=select+pl_name,hostname,sy_snum,sy_pnum,discoverymethod,disc_year,disc_locale,"
    "disc_facility,pl_orbper,pl_orbsmax,pl_rade,pl_bmasse,pl_bmassprov,pl_orbeccen,"
    "pl_insol,pl_eqt,st_spectype,st_teff,st_rad,st_mass,st_met,st_logg,sy_dist,sy_vmag"
    "+from+pscomppars&format=csv"
)

CORPUS_SOURCES: list[dict[str, str | int]] = [
    {
        "file": "01_dictionnaire_nasa_exoplanets.txt",
        "title_fr": "Dictionnaire officiel des 24 colonnes `pscomppars` et biais observationnels (NASA)",
        "title_en": "Official dictionary of the 24 `pscomppars` columns & observational biases (NASA)",
        "pages": 5,
        "url": NASA_DOCS_URL,
        "link_label": "NASA API PS Columns",
    },
    {
        "file": "02_akeson_2013_nasa_exoplanet_archive.pdf",
        "title_fr": "Akeson et al. (2013) — The NASA Exoplanet Archive: Data and Tools for Exoplanet Research",
        "title_en": "Akeson et al. (2013) — The NASA Exoplanet Archive: Data and Tools for Exoplanet Research",
        "pages": 23,
        "url": "https://arxiv.org/abs/1307.2944",
        "link_label": "arXiv:1307.2944",
    },
    {
        "file": "03_fulton_2017_radius_gap.pdf",
        "title_fr": "Fulton et al. (2017) — CKS III: A Gap in the Radius Distribution of Small Planets (Radius Valley)",
        "title_en": "Fulton et al. (2017) — CKS III: A Gap in the Radius Distribution of Small Planets (Radius Valley)",
        "pages": 22,
        "url": "https://arxiv.org/abs/1703.10375",
        "link_label": "arXiv:1703.10375",
    },
    {
        "file": "04_christiansen_2025_nasa_exoplanet_archive.pdf",
        "title_fr": "Christiansen et al. (2025) — The NASA Exoplanet Archive and ExoFOP: Data, Tools, and Usage",
        "title_en": "Christiansen et al. (2025) — The NASA Exoplanet Archive and ExoFOP: Data, Tools, and Usage",
        "pages": 18,
        "url": "https://arxiv.org/abs/2506.03299",
        "link_label": "arXiv:2506.03299",
    },
]


@st.cache_data(ttl=3600, show_spinner=False)
def _render_dataset_capture_png(df: pd.DataFrame, lang: str) -> bytes:
    """Génère une capture PNG haute définition et fidèle du dataset utilisé (`data/exoplanets.csv`)."""
    from PIL import Image, ImageDraw, ImageFont  # noqa: PLC0415

    cols = [
        c
        for c in (
            "pl_name",
            "hostname",
            "discoverymethod",
            "disc_year",
            "disc_locale",
            "pl_orbper",
            "pl_rade",
            "pl_bmasse",
            "pl_bmassprov",
            "pl_eqt",
            "sy_dist",
        )
        if c in df.columns
    ]
    sample = df[cols].head(12).copy()
    n_num = int(len(df.select_dtypes(include="number").columns))
    n_cat = int(len(df.select_dtypes(exclude="number").columns))

    w, h = 1600, 815
    img = Image.new("RGB", (w, h), (11, 17, 32))
    draw = ImageDraw.Draw(img)

    def _load_font(size: int, bold: bool = False):
        candidates = (
            ("C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
            if bold
            else ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
        )
        for p in candidates:
            if Path(p).exists():
                return ImageFont.truetype(p, size)
        return ImageFont.load_default()

    def _load_mono(size: int):
        for p in ("C:/Windows/Fonts/consola.ttf", "C:/Windows/Fonts/cour.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"):
            if Path(p).exists():
                return ImageFont.truetype(p, size)
        return ImageFont.load_default()

    f_title = _load_font(25, bold=True)
    f_sub = _load_font(15, bold=False)
    f_badge = _load_font(13, bold=True)
    f_th = _load_font(13, bold=True)
    f_td = _load_mono(13)
    f_foot = _load_font(12, bold=False)

    # En-tête de la capture
    draw.rounded_rectangle([28, 20, w - 28, 134], radius=14, fill=(19, 28, 49), outline=(56, 189, 248), width=1)
    title_txt = (
        "Capture du dataset — NASA Exoplanet Archive (table pscomppars)"
        if lang == "fr"
        else "Dataset Capture — NASA Exoplanet Archive (pscomppars table)"
    )
    sub_txt = (
        f"Fichier : data/exoplanets.csv  |  {len(df):,} exoplanètes confirmées × {len(df.columns)} colonnes ({n_num} numériques, {n_cat} catégorielles)  |  Domaine public (NASA Open Data)".replace(",", " ")
        if lang == "fr"
        else f"File: data/exoplanets.csv  |  {len(df):,} confirmed exoplanets × {len(df.columns)} columns ({n_num} numeric, {n_cat} categorical)  |  Public Domain (NASA Open Data)"
    )
    draw.text((50, 34), title_txt, fill=(241, 245, 249), font=f_title)
    draw.text((50, 70), sub_txt, fill=(148, 163, 184), font=f_sub)

    badges = (
        [
            (f"{len(df):,} lignes (>= 1 000)".replace(",", " "), (14, 116, 144)),
            (f"{n_num} col. numériques (>= 3)", (67, 56, 202)),
            (f"{n_cat} col. catégorielles (>= 2)", (15, 118, 110)),
            ("Corpus RAG : 68 pages (>= 20)", (126, 34, 206)),
        ]
        if lang == "fr"
        else [
            (f"{len(df):,} rows (>= 1,000)", (14, 116, 144)),
            (f"{n_num} numeric cols (>= 3)", (67, 56, 202)),
            (f"{n_cat} categorical cols (>= 2)", (15, 118, 110)),
            ("RAG Corpus: 68 pages (>= 20)", (126, 34, 206)),
        ]
    )
    bx = 50
    for label, bg in badges:
        bbox = draw.textbbox((0, 0), label, font=f_badge)
        bw = (bbox[2] - bbox[0]) + 22
        draw.rounded_rectangle([bx, 98, bx + bw, 122], radius=10, fill=bg)
        draw.text((bx + 11, 102), label, fill=(248, 250, 252), font=f_badge)
        bx += bw + 12

    # Tableau de capture
    tx, ty, tw = 28, 152, w - 56
    base_widths = [165, 140, 155, 78, 92, 118, 92, 112, 168, 96, 108][: len(cols)]
    scale = tw / sum(base_widths)
    col_widths = [int(cw * scale) for cw in base_widths]
    col_widths[-1] += tw - sum(col_widths)

    row_h = 46
    header_h = 52
    table_h = header_h + len(sample) * row_h

    draw.rounded_rectangle([tx, ty, tx + tw, ty + table_h], radius=12, fill=(15, 23, 42), outline=(51, 65, 85), width=1)
    draw.rounded_rectangle([tx, ty, tx + tw, ty + header_h], radius=12, fill=(30, 41, 59))
    draw.rectangle([tx, ty + header_h - 12, tx + tw, ty + header_h], fill=(30, 41, 59))

    units = {
        "pl_name": "str",
        "hostname": "str",
        "discoverymethod": "cat",
        "disc_year": "year",
        "disc_locale": "cat",
        "pl_orbper": "days",
        "pl_rade": "R_earth",
        "pl_bmasse": "M_earth",
        "pl_bmassprov": "cat",
        "pl_eqt": "K",
        "sy_dist": "pc",
    }

    cx = tx
    for col, cw in zip(cols, col_widths):
        draw.text((cx + 10, ty + 8), col, fill=(125, 211, 252), font=f_th)
        draw.text((cx + 10, ty + 27), f"({units.get(col, '')})", fill=(148, 163, 184), font=f_foot)
        cx += cw

    for r_idx, (_, row) in enumerate(sample.iterrows()):
        ry = ty + header_h + r_idx * row_h
        bg = (19, 28, 49) if r_idx % 2 == 0 else (15, 23, 42)
        draw.rectangle([tx + 1, ry, tx + tw - 1, ry + row_h - 1], fill=bg)
        draw.line([(tx, ry), (tx + tw, ry)], fill=(30, 41, 59), width=1)
        cx = tx
        for col, cw in zip(cols, col_widths):
            val = row[col]
            if pd.isna(val):
                s = "NaN"
                fg = (100, 116, 139)
            elif isinstance(val, float):
                s = f"{val:.2f}" if abs(val) < 10000 else f"{val:.1e}"
                fg = (226, 232, 240)
            else:
                s = str(val)
                if len(s) > 17:
                    s = s[:16] + "..."
                fg = (56, 189, 248) if col == "pl_name" else (226, 232, 240)
            draw.text((cx + 10, ry + 15), s, fill=fg, font=f_td)
            cx += cw

    fy = ty + table_h + 15
    foot_txt = (
        f"Source officielle : {NASA_ARCHIVE_URL}  |  Table TAP : pscomppars  |  12 premières lignes sur {len(df):,} (11 colonnes principales sur {len(df.columns)})".replace(",", " ")
        if lang == "fr"
        else f"Official source: {NASA_ARCHIVE_URL}  |  TAP table: pscomppars  |  First 12 rows of {len(df):,} (11 key columns of {len(df.columns)})"
    )
    draw.text((34, fy), foot_txt, fill=(148, 163, 184), font=f_foot)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@st.fragment
def _fragment_variable_dictionary(df: pd.DataFrame, lang: str) -> None:
    dict_df = build_variable_dictionary(df, lang=lang)
    cat_col = t("about_dict_col_category", lang)

    c_search, c_cat = st.columns([2.0, 1.0])
    with c_search:
        search = st.text_input(
            t("about_dict_search", lang),
            placeholder=t("about_dict_search_placeholder", lang),
            key="about_dict_search_input",
        ).strip()
    with c_cat:
        categories = [t("cat_all", lang)] + sorted(dict_df[cat_col].unique().tolist())
        selected_cat = st.selectbox(
            t("about_dict_category", lang),
            options=categories,
            placeholder=t("filter_choose_option", lang),
            key="about_dict_cat_select",
        )

    filtered = dict_df
    if selected_cat != t("cat_all", lang):
        filtered = filtered[filtered[cat_col] == selected_cat]
    if search:
        q = search.lower()
        mask = filtered.astype(str).apply(lambda col: col.str.lower().str.contains(q, regex=False)).any(axis=1)
        filtered = filtered[mask]

    st.dataframe(filtered, use_container_width=True, hide_index=True, height=420)


@st.fragment
def _fragment_dataset_preview(df: pd.DataFrame, lang: str) -> None:
    n_rows = st.slider(
        t("about_preview_rows", lang),
        min_value=10,
        max_value=200,
        value=25,
        step=5,
        key="about_preview_rows_slider",
    )
    st.dataframe(df.head(n_rows), use_container_width=True, hide_index=True, height=340)


def render_about(df: pd.DataFrame, meta: dict) -> None:
    """Rend la page complète d'informations sur le dataset NASA pscomppars."""
    lang = get_lang()
    csv_path, _ = resolve_dataset_paths()
    n_num = int(len(df.select_dtypes(include="number").columns))
    n_cat = int(len(df.select_dtypes(exclude="number").columns))

    # En-tête cosmique harmonisé
    theme = get_theme()
    badges_html = (
        '<span class="sci-badge">NASA Exoplanet Archive · pscomppars</span>'
        f'<span class="sci-badge secondary">{html.escape(t("about_last_updated", lang))}: {html.escape(str(meta["last_updated"]))}</span>'
        f'<span class="sci-badge secondary">{html.escape(str(meta["storage_format"]))}</span>'
    )
    st.markdown(
        render_cosmic_hero_html(
            title=t("about_title", lang),
            subtitle=t("about_subtitle", lang),
            theme=theme,
            variant="about",
            badges_html=badges_html,
        ),
        unsafe_allow_html=True,
    )

    # 1. Statistiques clés dynamiques (jamais codées en dur) avec icône explicative (?)
    st.subheader(t("about_stats_heading", lang))
    row1_specs = (
        (t("about_metric_exoplanets", lang), format_int(meta["rows"], lang), t("kpi_tip_exoplanets", lang)),
        (t("about_metric_variables", lang), format_int(meta["cols"], lang), t("kpi_tip_variables", lang)),
        (t("about_metric_methods", lang), format_int(meta["methods_count"], lang), t("kpi_tip_methods", lang)),
        (t("about_metric_period", lang), f"{meta['year_min']}–{meta['year_max']}", t("kpi_tip_period", lang)),
    )
    row2_specs = (
        (t("about_metric_hosts", lang), format_int(meta["hosts_count"], lang), t("kpi_tip_hosts", lang)),
        (t("about_metric_completeness", lang), f"{meta['completeness_pct']:.1f} %", t("kpi_tip_completeness", lang)),
        (t("about_compliance_num", lang), f"{n_num} (≥ 3)", t("kpi_tip_num_cols", lang)),
        (t("about_compliance_cat", lang), f"{n_cat} (≥ 2)", t("kpi_tip_cat_cols", lang)),
    )
    for specs in (row1_specs, row2_specs):
        cols = st.columns(4, gap="medium")
        for col, (lbl, val, tip) in zip(cols, specs):
            col.markdown(
                render_metric_card_html(
                    label=lbl,
                    value=val,
                    tooltip=tip,
                    aria_label=t("kpi_help_aria", lang, label=lbl),
                ),
                unsafe_allow_html=True,
            )

    st.divider()

    # 1bis. Conformité technique (Code & Données)
    # Vérification dynamique des artefacts locaux (base vectorielle ChromaDB et fiche de choix)
    # afin que l'utilisateur voie en un coup d'œil l'état réel de préparation du projet.
    root_dir = Path(__file__).resolve().parent.parent
    chroma_ok = (root_dir / "chroma_db" / "chroma.sqlite3").exists()
    fiche_ok = (root_dir / "livrables" / "fiche_choix_donnees.md").exists()
    github_repo_url = "https://github.com/an-Steve/Exoplanet-Studio"
    github_csv_url = f"{github_repo_url}/blob/main/data/exoplanets.csv"
    github_corpus_url = f"{github_repo_url}/tree/main/data/corpus"
    github_fiche_url = f"{github_repo_url}/blob/main/livrables/fiche_choix_donnees.md"

    is_fr = lang == "fr"
    st.subheader(
        "1. Conformité technique (Code & Données)"
        if is_fr
        else "1. Technical Compliance (Code & Data)"
    )

    st.markdown(
        f"""
<div class="sources-strip" style="margin-bottom: 12px;">
  <span class="sci-badge">{"Données & Corpus (02_choix_des_donnees.md) — Conforme ✓" if is_fr else "Data & Corpus (02_choix_des_donnees.md) — Compliant ✓"}</span>
  <span class="sci-badge secondary">{"Licence : NASA Open Data (Domaine public)" if is_fr else "License: NASA Open Data (Public Domain)"}</span>
  <span class="sci-badge secondary">{"Indexation : chroma_db/ prête ✓" if (is_fr and chroma_ok) else ("Index: chroma_db/ ready ✓" if chroma_ok else "chroma_db/")}</span>
</div>
""",
        unsafe_allow_html=True,
    )

    # 4 cartes KPI de conformité
    comp_cards = (
        (
            "Lignes du dataset" if is_fr else "Dataset rows",
            f"{format_int(meta['rows'], lang)} (≥ 1 000)",
            "Exigence minimale : ≥ 1 000 lignes dans data/exoplanets.csv" if is_fr else "Minimum requirement: ≥ 1,000 rows in data/exoplanets.csv",
        ),
        (
            "Colonnes numériques" if is_fr else "Numeric columns",
            f"{n_num} (≥ 3)",
            "Exigence minimale : ≥ 3 colonnes numériques" if is_fr else "Minimum requirement: ≥ 3 numeric columns",
        ),
        (
            "Colonnes catégorielles" if is_fr else "Categorical columns",
            f"{n_cat} (≥ 2)",
            "Exigence minimale : ≥ 2 colonnes catégorielles" if is_fr else "Minimum requirement: ≥ 2 categorical columns",
        ),
        (
            "Corpus documentaire RAG" if is_fr else "RAG Document Corpus",
            f"68 {'pages' if is_fr else 'pages'} (≥ 20)",
            "4 documents indexés dans chroma_db/" if is_fr else "4 documents indexed in chroma_db/",
        ),
    )
    comp_cols = st.columns(4, gap="medium")
    for col, (lbl, val, tip) in zip(comp_cols, comp_cards):
        col.markdown(
            render_metric_card_html(
                label=lbl,
                value=val,
                tooltip=tip,
                aria_label=t("kpi_help_aria", lang, label=lbl),
            ),
            unsafe_allow_html=True,
        )

    # 2 cartes détaillées avec liens cliquables
    c_card1, c_card2 = st.columns(2, gap="medium")
    with c_card1:
        st.markdown(
            f"""
<div class="sci-card" style="margin-top: 12px;">
  <h3>{"Dataset tabulaire · data/exoplanets.csv" if is_fr else "Tabular dataset · data/exoplanets.csv"}</h3>
  <p style="margin-bottom: 8px;">
    <strong>{"Table :" if is_fr else "Table:"}</strong> <code>pscomppars</code> (NASA Exoplanet Archive)<br/>
    <strong>{"Licence :" if is_fr else "License:"}</strong> NASA Open Data (Public Domain)
  </p>
  <div class="sources-strip">
    <a class="source-chip data" href="{html.escape(NASA_TABLE_PAGE_URL)}" target="_blank" rel="noopener noreferrer">{"Page source NASA (Table pscomppars)" if is_fr else "NASA Source Page (pscomppars Table)"} ↗</a>
    <a class="source-chip" href="{html.escape(github_csv_url)}" target="_blank" rel="noopener noreferrer">{"Voir data/exoplanets.csv (GitHub)" if is_fr else "View data/exoplanets.csv (GitHub)"} ↗</a>
    <a class="source-chip" href="{html.escape(NASA_TAP_CSV_URL)}" target="_blank" rel="noopener noreferrer">{"Télécharger CSV (API TAP NASA)" if is_fr else "Download CSV (NASA TAP API)"} ↗</a>
    <a class="source-chip" href="{html.escape(NASA_ARCHIVE_URL)}" target="_blank" rel="noopener noreferrer">{"Portail NASA Exoplanet Archive" if is_fr else "NASA Exoplanet Archive Portal"} ↗</a>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )

    with c_card2:
        st.markdown(
            f"""
<div class="sci-card" style="margin-top: 12px;">
  <h3>{"Corpus RAG & Fiche de choix" if is_fr else "RAG Corpus & Data Choice Sheet"}</h3>
  <p style="margin-bottom: 8px;">
    <strong>{"Corpus :" if is_fr else "Corpus:"}</strong> {"68 pages (4 sources) indexées dans" if is_fr else "68 pages (4 sources) indexed in"} <code>chroma_db/</code><br/>
    <strong>{"Fiche :" if is_fr else "Sheet:"}</strong> <code>fiche_choix_donnees.md</code> ({"complétée ✓" if (is_fr and fiche_ok) else ("completed ✓" if fiche_ok else "—")})
  </p>
  <div class="sources-strip">
    <a class="source-chip" href="{html.escape(github_corpus_url)}" target="_blank" rel="noopener noreferrer">{"Dossier data/corpus/ (GitHub)" if is_fr else "data/corpus/ folder (GitHub)"} ↗</a>
    <a class="source-chip" href="{html.escape(github_fiche_url)}" target="_blank" rel="noopener noreferrer">{"fiche_choix_donnees.md (GitHub)" if is_fr else "fiche_choix_donnees.md (GitHub)"} ↗</a>
    <a class="source-chip" href="{html.escape(NASA_DOCS_URL)}" target="_blank" rel="noopener noreferrer">{"Doc colonnes NASA" if is_fr else "NASA Columns Docs"} ↗</a>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )

    # Boutons d'accès direct et téléchargement local (CSV local, API TAP, page source NASA, dépôt GitHub)
    b_dl, b_tap, b_src, b_repo = st.columns(4, gap="small")
    with b_dl:
        if csv_path.exists():
            st.download_button(
                label="Télécharger exoplanets.csv" if is_fr else "Download exoplanets.csv",
                data=csv_path.read_bytes(),
                file_name=csv_path.name,
                mime="text/csv",
                type="primary",
                icon=":material/download:",
                use_container_width=True,
                key="btn_comp_dl_csv",
            )
    with b_tap:
        st.link_button(
            "CSV officiel NASA (TAP)" if is_fr else "Official NASA CSV (TAP)",
            NASA_TAP_CSV_URL,
            icon=":material/cloud_download:",
            use_container_width=True,
        )
    with b_src:
        st.link_button(
            "Page source NASA (Table)" if is_fr else "NASA Source Table Page",
            NASA_TABLE_PAGE_URL,
            icon=":material/table_view:",
            use_container_width=True,
        )
    with b_repo:
        st.link_button(
            "Dépôt GitHub du projet" if is_fr else "Project GitHub Repo",
            github_repo_url,
            icon=":material/code:",
            use_container_width=True,
        )

    st.divider()

    # 2. Source officielle, lien direct vers le dataset utilisé, méthodologie & licence
    st.subheader(t("about_source_heading", lang))
    col_desc, col_meta = st.columns([1.55, 1.05], gap="large")

    with col_desc:
        st.markdown(t("about_desc_p1", lang))
        st.markdown(t("about_desc_p2", lang))
        st.info(t("about_desc_caveat", lang))
        st.caption(t("about_tap_url_label", lang))
        st.code(NASA_TAP_CSV_URL, language="text")

    with col_meta:
        st.link_button(t("about_tap_link", lang), NASA_TAP_CSV_URL, type="primary", use_container_width=True)
        st.link_button(t("about_official_link", lang), NASA_ARCHIVE_URL, use_container_width=True)
        st.link_button(t("about_docs_link", lang), NASA_DOCS_URL, use_container_width=True)
        if csv_path.exists():
            st.download_button(
                label=t("about_download_csv", lang),
                data=csv_path.read_bytes(),
                file_name=csv_path.name,
                mime="text/csv",
                use_container_width=True,
                key="btn_about_dl_csv",
            )
        st.markdown(
            f"""
<div class="sci-card" style="margin-top: 10px;">
  <h3>{html.escape(t("about_license_label", lang))}</h3>
  <p style="margin-bottom: 8px;">{html.escape(t("about_license_value", lang))}</p>
  <p style="margin-bottom: 0;"><strong>{html.escape(t("about_last_updated", lang))} :</strong> {html.escape(str(meta["last_updated"]))}</p>
</div>
""",
            unsafe_allow_html=True,
        )

    st.divider()

    # 3. Capture visuelle du dataset utilisé + bouton CSV en face + source en bas
    cap_hdr_l, cap_hdr_r = st.columns([2.15, 1.25], vertical_alignment="center")
    with cap_hdr_l:
        st.subheader(t("about_capture_heading", lang))
    with cap_hdr_r:
        if csv_path.exists():
            st.download_button(
                label=t("about_download_csv", lang),
                data=csv_path.read_bytes(),
                file_name=csv_path.name,
                mime="text/csv",
                type="primary",
                icon=":material/download:",
                use_container_width=True,
                key="btn_capture_dl_csv",
            )
    capture_bytes = _render_dataset_capture_png(df, lang=lang)
    st.image(capture_bytes, caption=t("about_capture_caption", lang), use_container_width=True)

    cap_c1, cap_c2 = st.columns([1.2, 2.2])
    with cap_c1:
        st.download_button(
            label=t("about_capture_download", lang),
            data=capture_bytes,
            file_name="capture_dataset_exoplanets_nasa.png",
            mime="image/png",
            use_container_width=True,
            key="btn_dl_dataset_capture",
        )
    if csv_path.exists():
        raw_lines = csv_path.read_text(encoding="utf-8", errors="ignore").splitlines()[:10]
        with st.expander(t("about_raw_csv_expander", lang), expanded=False):
            st.code("\n".join(raw_lines), language="csv")
    st.markdown(
        f'<div class="sources-strip" style="margin-top: 8px;">'
        f'<span class="sources-label">{html.escape(t("assistant_sources_label", lang))} :</span>'
        f'<a class="source-chip data" href="{html.escape(NASA_TAP_CSV_URL)}" target="_blank" rel="noopener noreferrer">'
        f'{html.escape(t("about_tap_link", lang))} ↗</a>'
        f'<a class="source-chip" href="{html.escape(NASA_ARCHIVE_URL)}" target="_blank" rel="noopener noreferrer">'
        f'{html.escape(t("about_official_link", lang))} ↗</a>'
        f"</div>",
        unsafe_allow_html=True,
    )

    st.divider()

    # 4. Corpus documentaire RAG associé (68 pages) + conformité cahier des charges
    st.subheader(t("about_corpus_heading", lang))
    st.caption(t("about_corpus_desc", lang))
    for doc in CORPUS_SOURCES:
        c_info, c_pages, c_link = st.columns([3.0, 0.7, 1.0])
        title = str(doc.get(f"title_{lang}") or doc["title_en"])
        with c_info:
            st.markdown(f"**`{doc['file']}`** — {title}")
        with c_pages:
            st.caption(f"{doc['pages']} {t('about_pages_unit', lang)}")
        with c_link:
            st.link_button(str(doc["link_label"]), str(doc["url"]), use_container_width=True)

    with st.expander(t("about_compliance_heading", lang), expanded=True):
        root_dir = Path(__file__).resolve().parent.parent
        chroma_ok = (root_dir / "chroma_db" / "chroma.sqlite3").exists()
        fiche_ok = (root_dir / "livrables" / "fiche_choix_donnees.md").exists()
        scenarios_md_ok = (root_dir / "scenarios" / "scenarios.md").exists()
        scenarios_html_ok = (root_dir / "scenarios" / "S3_dashboard.html").exists()
        rapport_md_ok = (root_dir / "livrables" / "rapport.md").exists()
        rapport_pdf_ok = (root_dir / "livrables" / "rapport_MiniProjet_ANTONNELCON_Steve.pdf").exists()

        c_crit = t("about_comp_col_criterion", lang)
        c_req = t("about_comp_col_req", lang)
        c_val = t("about_comp_col_val", lang)
        c_stat = t("about_comp_col_status", lang)
        pages_u = t("about_pages_unit", lang)
        comp_df = pd.DataFrame(
            [
                {
                    c_crit: t("about_compliance_rows", lang),
                    c_req: "≥ 1 000",
                    c_val: format_int(meta["rows"], lang),
                    c_stat: "OK ✓" if meta["rows"] >= 1000 else "KO",
                },
                {
                    c_crit: t("about_compliance_num", lang),
                    c_req: "≥ 3",
                    c_val: str(n_num),
                    c_stat: "OK ✓" if n_num >= 3 else "KO",
                },
                {
                    c_crit: t("about_compliance_cat", lang),
                    c_req: "≥ 2",
                    c_val: str(n_cat),
                    c_stat: "OK ✓" if n_cat >= 2 else "KO",
                },
                {
                    c_crit: t("about_compliance_corpus", lang),
                    c_req: f"≥ 20 {pages_u}",
                    c_val: f"68 {pages_u} (4) · chroma_db/" if chroma_ok else f"68 {pages_u} (4)",
                    c_stat: "OK ✓" if chroma_ok else "À indexer",
                },
                {
                    c_crit: t("about_compliance_license", lang),
                    c_req: t("about_comp_open_license", lang),
                    c_val: "NASA Open Data (Public Domain)",
                    c_stat: "OK ✓",
                },
                {
                    c_crit: "fiche_choix_donnees.md" if lang == "fr" else "Data choice sheet (fiche_choix_donnees.md)",
                    c_req: "Domaine, sources, 3 questions" if lang == "fr" else "Domain, sources, 3 questions",
                    c_val: "Complétée" if (lang == "fr" and fiche_ok) else ("Completed" if fiche_ok else "—"),
                    c_stat: "OK ✓" if fiche_ok else "KO",
                },
            ]
        )
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        if lang == "fr":
            st.success(
                "**Données & Corpus (`02_choix_des_donnees.md`) — Conforme**\n"
                f"- **Dataset `data/exoplanets.csv`** : **{format_int(meta['rows'], lang)} lignes** (≥ 1 000), "
                f"**{n_num} colonnes numériques** (≥ 3), **{n_cat} catégorielles** (≥ 2), licence **NASA Open Data**.\n"
                f"- **Corpus (`data/corpus/`)** : **68 pages** (≥ 20), indexées dans `chroma_db/` ({'présente' if chroma_ok else 'à générer'}).\n"
                f"- **`fiche_choix_donnees.md`** : {'complétée avec le domaine, les sources et 3 exemples de questions.' if fiche_ok else 'manquante.'}"
            )
            st.warning(
                "**Points manquants / à vérifier avant la remise (`04_livrables.md`)**\n"
                f"- {'[x]' if scenarios_md_ok and scenarios_html_ok else '[ ]'} **Traces des 5 scénarios (`scenarios/`)** : "
                + (
                    "`scenarios/scenarios.md` et `scenarios/S3_dashboard.html` présents."
                    if scenarios_md_ok and scenarios_html_ok
                    else "`scenarios/scenarios.md` (S1–S5) et `scenarios/S3_dashboard.html` absents — exécuter `python scenarios/run_scenarios.py` avec un LLM actif."
                )
                + "\n"
                f"- {'[x]' if rapport_pdf_ok else '[ ]'} **Rapport PDF (`rapport.md` → PDF)** : "
                + (
                    "`rapport_MiniProjet_ANTONNELCON_Steve.pdf` prêt pour Moodle."
                    if rapport_pdf_ok
                    else (
                        "`rapport.md` présent : renseigner le lien du dépôt Git (`https://github.com/an-Steve/Exoplanet-Studio`) puis exporter en **PDF** pour Moodle."
                        if rapport_md_ok
                        else "`rapport.md` manquant."
                    )
                )
                + "\n"
                "- [ ] **Dépôt Git & `.env`** : vérifier `git status`, que `.env` reste bien ignoré par `.gitignore`, et pousser sur `https://github.com/an-Steve/Exoplanet-Studio`."
            )
        else:
            st.success(
                "**Data & Corpus (`02_choix_des_donnees.md`) — Compliant**\n"
                f"- **Dataset `data/exoplanets.csv`**: **{format_int(meta['rows'], lang)} rows** (≥ 1,000), "
                f"**{n_num} numeric columns** (≥ 3), **{n_cat} categorical** (≥ 2), **NASA Open Data** license.\n"
                f"- **Corpus (`data/corpus/`)**: **68 pages** (≥ 20), indexed in `chroma_db/` ({'ready' if chroma_ok else 'missing'}).\n"
                f"- **`fiche_choix_donnees.md`**: {'completed with domain, sources and 3 sample questions.' if fiche_ok else 'missing.'}"
            )
            st.warning(
                "**Remaining items before submission (`04_livrables.md`)**\n"
                f"- {'[x]' if scenarios_md_ok and scenarios_html_ok else '[ ]'} **5 demo scenario traces (`scenarios/`)**: "
                + (
                    "`scenarios/scenarios.md` and `scenarios/S3_dashboard.html` present."
                    if scenarios_md_ok and scenarios_html_ok
                    else "`scenarios/scenarios.md` (S1–S5) and `scenarios/S3_dashboard.html` missing — run `python scenarios/run_scenarios.py` with an active LLM."
                )
                + "\n"
                f"- {'[x]' if rapport_pdf_ok else '[ ]'} **PDF Report (`rapport.md` → PDF)**: "
                + (
                    "`rapport_MiniProjet_ANTONNELCON_Steve.pdf` ready for Moodle."
                    if rapport_pdf_ok
                    else "`rapport.md` ready: fill in the Git repository URL (`https://github.com/an-Steve/Exoplanet-Studio`) and export to **PDF** for Moodle."
                )
                + "\n"
                "- [ ] **Git & `.env`**: verify `git status`, ensure `.env` stays ignored by `.gitignore`, and push to `https://github.com/an-Steve/Exoplanet-Studio`."
            )

    st.divider()

    # 5. Dictionnaire bilingue des variables
    st.subheader(t("about_dict_heading", lang))
    _fragment_variable_dictionary(df, lang)

    st.divider()

    # 6. Aperçu interactif du dataset
    st.subheader(t("about_preview_heading", lang))
    _fragment_dataset_preview(df, lang)

    st.divider()

    # 7. Informations de session, mémoire et cache Parquet
    st.subheader(t("about_perf_heading", lang))
    p1, p2, p3, p4 = st.columns(4)
    p1.metric(
        t("about_perf_shape", lang),
        f"{format_int(meta['rows'], lang)} × {meta['cols']}",
    )
    p2.metric(
        t("about_perf_mem_opt", lang),
        f"{meta['opt_mem_mb']:.2f} MB",
        delta=t("about_perf_mem_gain", lang, pct=meta["mem_reduction_pct"], csv_mb=meta["csv_mem_mb"]),
        delta_color="normal",
    )
    storage_detail = (
        f"{meta['parquet_size_kb']:.0f} KB (CSV: {meta['csv_size_kb']:.0f} KB)"
        if meta["parquet_size_kb"] > 0
        else f"{meta['csv_size_kb']:.0f} KB"
    )
    p3.metric(t("about_perf_storage", lang), storage_detail)
    p4.metric(t("about_perf_load_time", lang), f"{meta['load_time_ms']:.1f} ms")

    s_left, s_mid, s_right = st.columns([2.2, 1.0, 1.0])
    with s_left:
        st.caption(t("about_perf_thread", lang))
        st.code(st.session_state.get("thread_id", "—"), language=None)
    with s_mid:
        st.metric(
            t("about_perf_messages", lang),
            format_int(len(st.session_state.get("historique_ui", [])), lang),
        )
    with s_right:
        st.markdown('<div style="height: 24px;"></div>', unsafe_allow_html=True)
        if st.button(t("about_clear_cache", lang), use_container_width=True, key="btn_clear_data_cache"):
            load_exoplanets.clear()
            st.toast(t("about_cache_cleared", lang))
            st.rerun()

    st.divider()

    # 8. Archives d'images NASA
    render_archives_section()
