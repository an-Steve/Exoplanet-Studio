"""Page Explorateur visuel — Dashboard scientifique haute performance.

Optimisations :
- Ne calcule que la vue analytique actuellement affichée (st.segmented_control).
- Isole les interactions locales dans des fragments (@st.fragment).
- Pré-agrège les séries temporelles et répartitions par méthode avant tracé.
- Utilise WebGL (go.Scattergl) + échantillonnage reproductible plafonné pour tous
  les nuages de points.
- Adapte intégralement les textes (FR/EN) et les graphiques (sombre/clair).
"""
from __future__ import annotations

import html
import json
import queue
import re
import tempfile
import threading
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from data_loader import (
    aggregate_by_method,
    aggregate_discoveries_by_year,
    sample_for_scatter,
)
from explorer_ai_engine import (
    CHART_TYPE_CATALOG,
    ChartSpec,
    analyze_prompt_for_wizard,
    build_chart_artifact,
    build_plain_summary_and_recap,
    chart_type_label,
    col_name_pretty,
    generate_explorer_dashboard,
    render_markdown_inline_code_html,
    render_reading_parts_html,
    switch_spec_type,
    verify_plan_coherence,
)
from i18n import col_label, format_int, get_lang, t
from theme import (
    SCIENTIFIC_COLORWAY,
    apply_plotly_theme,
    get_theme,
    get_tokens,
    render_cosmic_hero_html,
    render_waiting_animation_html,
)
from ui_assistant import format_wait_duration
from viz_pipeline import exporter_dashboard, pipeline_detaille, proposer_relances_graphiques

PLOTLY_CONFIG: dict = {"responsive": True, "displaylogo": False}
PC_TO_LY: float = 3.26156
_MD_ESCAPE_RE = re.compile(r"([\\*_`$~\[\]])")


def _escape_button_markdown(label: str) -> str:
    """Échappe les caractères Markdown dans un libellé de bouton Streamlit (ex. `pl_rade`)."""
    return _MD_ESCAPE_RE.sub(r"\\\1", label or "")


def _build_webgl_scatter(
    df_valid: pd.DataFrame,
    x_col: str,
    y_col: str,
    color_col: str,
    title: str,
    x_title: str,
    y_title: str,
    theme: str,
    lang: str,
    max_points: int,
    log_x: bool = False,
    log_y: bool = False,
    reverse_y: bool = False,
    height: int = 430,
) -> tuple[go.Figure, int, int, bool]:
    """Construit un nuage de points WebGL (go.Scattergl) échantillonné et adapté au thème."""
    total_valid = len(df_valid)
    df_plot, was_sampled = sample_for_scatter(df_valid, max_points=max_points)

    fig = go.Figure()
    groups = df_plot[color_col].astype(str).fillna("N/A")
    top_groups = groups.value_counts().index.tolist()

    hover_tpl = (
        "<b>%{customdata[0]}</b><br>"
        f"{col_label(x_col, True, lang)}: %{{x:.3g}}<br>"
        f"{col_label(y_col, True, lang)}: %{{y:.3g}}<br>"
        f"{col_label('disc_year', False, lang)}: %{{customdata[1]}}"
        "<extra>%{fullData.name}</extra>"
    )

    for idx, grp_name in enumerate(top_groups):
        sub = df_plot.loc[groups == grp_name]
        color = SCIENTIFIC_COLORWAY[idx % len(SCIENTIFIC_COLORWAY)]
        custom = np.column_stack(
            [
                sub["pl_name"].astype(str).to_numpy(),
                sub["disc_year"].astype(str).to_numpy(),
            ]
        )
        fig.add_trace(
            go.Scattergl(
                x=sub[x_col].to_numpy(),
                y=sub[y_col].to_numpy(),
                mode="markers",
                name=str(grp_name),
                customdata=custom,
                hovertemplate=hover_tpl,
                marker={
                    "size": 6,
                    "opacity": 0.78,
                    "color": color,
                    "line": {"width": 0},
                },
            )
        )

    fig.update_layout(
        title=title,
        xaxis_title=x_title,
        yaxis_title=y_title,
        legend_title_text=col_label(color_col, False, lang),
    )
    if log_x:
        fig.update_xaxes(type="log")
    if log_y:
        fig.update_yaxes(type="log")
    if reverse_y:
        fig.update_yaxes(autorange="reversed")

    apply_plotly_theme(fig, theme_name=theme, height=height)
    return fig, len(df_plot), total_valid, was_sampled


def _render_sampling_badge(displayed: int, available: int, was_sampled: bool, lang: str) -> None:
    msg_key = "sampling_notice" if was_sampled else "all_points_notice"
    txt = t(
        msg_key,
        lang,
        displayed=format_int(displayed, lang),
        available=format_int(available, lang),
    )
    st.markdown(f'<div class="sci-note">{html.escape(txt)}</div>', unsafe_allow_html=True)


@st.fragment
def _fragment_overview(df_filtered: pd.DataFrame, theme: str, lang: str) -> None:
    tk = get_tokens(theme)

    col_left, col_right = st.columns([1.35, 1.0], gap="medium")

    with col_left:
        show_cum = st.toggle(
            t("chart_timeline_cumulative", lang),
            value=False,
            key="explorer_timeline_cum",
        )
        agg_year = aggregate_discoveries_by_year(df_filtered)
        fig_time = go.Figure()
        if show_cum:
            yearly_tot = (
                agg_year.groupby("disc_year", as_index=False)["count"]
                .sum()
                .sort_values("disc_year")
            )
            yearly_tot["cum"] = yearly_tot["count"].cumsum()
            fig_time.add_trace(
                go.Scatter(
                    x=yearly_tot["disc_year"],
                    y=yearly_tot["cum"],
                    mode="lines",
                    fill="tozeroy",
                    line={"color": SCIENTIFIC_COLORWAY[0], "width": 2.4},
                    fillcolor=tk["band_fill"],
                    name=t("chart_timeline_y_cum", lang),
                )
            )
            y_label = t("chart_timeline_y_cum", lang)
        else:
            locales = agg_year["disc_locale"].astype(str).unique().tolist()
            for idx, loc in enumerate(locales):
                sub = agg_year[agg_year["disc_locale"].astype(str) == loc]
                fig_time.add_trace(
                    go.Bar(
                        x=sub["disc_year"],
                        y=sub["count"],
                        name=loc,
                        marker_color=SCIENTIFIC_COLORWAY[idx % len(SCIENTIFIC_COLORWAY)],
                    )
                )
            fig_time.update_layout(barmode="stack")
            y_label = t("chart_timeline_y", lang)

        fig_time.update_layout(
            title=t("chart_timeline_title", lang),
            xaxis_title=t("chart_timeline_x", lang),
            yaxis_title=y_label,
            legend_title_text=t("chart_legend_locale", lang),
        )
        apply_plotly_theme(fig_time, theme_name=theme, height=390)
        st.plotly_chart(fig_time, use_container_width=True, theme=None, config=PLOTLY_CONFIG)

    with col_right:
        st.markdown('<div style="height: 36px;"></div>', unsafe_allow_html=True)
        agg_meth = aggregate_by_method(df_filtered)
        fig_meth = go.Figure(
            go.Bar(
                x=agg_meth["count"],
                y=agg_meth["discoverymethod"].astype(str),
                orientation="h",
                marker_color=SCIENTIFIC_COLORWAY[1],
                text=agg_meth["count"],
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig_meth.update_layout(
            title=t("chart_methods_title", lang),
            xaxis_title=t("chart_methods_x", lang),
            yaxis_title=t("chart_methods_y", lang),
        )
        apply_plotly_theme(fig_meth, theme_name=theme, height=390)
        st.plotly_chart(fig_meth, use_container_width=True, theme=None, config=PLOTLY_CONFIG)

    # Distribution pré-agrégée en bins logarithmiques pour illustrer le fossé des rayons
    rad_valid = df_filtered["pl_rade"].dropna()
    rad_valid = rad_valid[rad_valid > 0]
    if not rad_valid.empty:
        log_vals = np.log10(rad_valid.to_numpy(dtype=np.float64))
        counts, edges = np.histogram(log_vals, bins=42)
        centers = 10 ** ((edges[:-1] + edges[1:]) / 2.0)
        widths = (10 ** edges[1:]) - (10 ** edges[:-1])

        fig_rad = go.Figure(
            go.Bar(
                x=centers,
                y=counts,
                width=widths * 0.92,
                marker_color=SCIENTIFIC_COLORWAY[0],
                opacity=0.88,
                name=t("chart_radius_dist_y", lang),
            )
        )
        fig_rad.add_vrect(
            x0=1.5,
            x1=2.0,
            fillcolor=tk["band_fill"],
            line_color=tk["band_line"],
            line_width=1,
            line_dash="dot",
            annotation_text=t("chart_fulton_annotation", lang),
            annotation_position="top right",
            annotation_font_color=tk["accent_text"],
        )
        fig_rad.update_layout(
            title=t("chart_radius_dist_title", lang),
            xaxis_title=t("chart_radius_dist_x", lang),
            yaxis_title=t("chart_radius_dist_y", lang),
            showlegend=False,
        )
        fig_rad.update_xaxes(type="log")
        apply_plotly_theme(fig_rad, theme_name=theme, height=320)
        st.plotly_chart(fig_rad, use_container_width=True, theme=None, config=PLOTLY_CONFIG)


@st.fragment
def _fragment_physics(df_filtered: pd.DataFrame, max_points: int, theme: str, lang: str) -> None:
    tk = get_tokens(theme)

    ctrl1, ctrl2 = st.columns([1.2, 1.5])
    color_options = ["discoverymethod", "disc_locale", "pl_bmassprov"]
    with ctrl1:
        color_col = st.selectbox(
            t("chart_color_by", lang),
            options=color_options,
            placeholder=t("filter_choose_option", lang),
            format_func=lambda c: col_label(c, False, lang),
            key="phys_color_by",
        )
    with ctrl2:
        st.markdown('<div style="height: 28px;"></div>', unsafe_allow_html=True)
        true_mass_only = st.toggle(
            t("chart_mr_true_mass_only", lang),
            value=True,
            key="phys_true_mass_only",
        )

    c_left, c_right = st.columns(2, gap="medium")

    # 1. Période orbitale vs Rayon planétaire (WebGL)
    with c_left:
        pr_df = df_filtered.dropna(subset=["pl_orbper", "pl_rade"])
        pr_df = pr_df[(pr_df["pl_orbper"] > 0) & (pr_df["pl_rade"] > 0)]
        fig_pr, n_disp, n_avail, sampled = _build_webgl_scatter(
            df_valid=pr_df,
            x_col="pl_orbper",
            y_col="pl_rade",
            color_col=color_col,
            title=t("chart_pr_title", lang),
            x_title=t("chart_pr_x", lang),
            y_title=t("chart_pr_y", lang),
            theme=theme,
            lang=lang,
            max_points=max_points,
            log_x=True,
            log_y=True,
        )
        fig_pr.add_hrect(
            y0=1.5,
            y1=2.0,
            fillcolor=tk["band_fill"],
            line_color=tk["band_line"],
            line_width=1,
            line_dash="dot",
            annotation_text=t("chart_fulton_annotation", lang),
            annotation_position="top left",
            annotation_font_color=tk["accent_text"],
        )
        _render_sampling_badge(n_disp, n_avail, sampled, lang)
        st.plotly_chart(fig_pr, use_container_width=True, theme=None, config=PLOTLY_CONFIG)

    # 2. Relation Masse – Rayon (WebGL)
    with c_right:
        mr_df = df_filtered.dropna(subset=["pl_rade", "pl_bmasse"])
        mr_df = mr_df[(mr_df["pl_rade"] > 0) & (mr_df["pl_bmasse"] > 0)]
        if true_mass_only and "pl_bmassprov" in mr_df.columns:
            mr_df = mr_df[mr_df["pl_bmassprov"].astype(str) == "Mass"]

        fig_mr, n_disp_m, n_avail_m, sampled_m = _build_webgl_scatter(
            df_valid=mr_df,
            x_col="pl_rade",
            y_col="pl_bmasse",
            color_col=color_col,
            title=t("chart_mr_title", lang),
            x_title=t("chart_mr_x", lang),
            y_title=t("chart_mr_y", lang),
            theme=theme,
            lang=lang,
            max_points=max_points,
            log_x=True,
            log_y=True,
        )
        _render_sampling_badge(n_disp_m, n_avail_m, sampled_m, lang)
        st.plotly_chart(fig_mr, use_container_width=True, theme=None, config=PLOTLY_CONFIG)


@st.fragment
def _fragment_stars(df_filtered: pd.DataFrame, max_points: int, theme: str, lang: str) -> None:
    tk = get_tokens(theme)

    c_left, c_right = st.columns(2, gap="medium")

    # 1. Insolation vs Température d'équilibre (Zone habitable conservatrice)
    with c_left:
        hz_df = df_filtered.dropna(subset=["pl_insol", "pl_eqt"])
        hz_df = hz_df[(hz_df["pl_insol"] > 0) & (hz_df["pl_eqt"] > 0)]
        fig_hz, n_disp, n_avail, sampled = _build_webgl_scatter(
            df_valid=hz_df,
            x_col="pl_insol",
            y_col="pl_eqt",
            color_col="discoverymethod",
            title=t("chart_hz_title", lang),
            x_title=t("chart_hz_x", lang),
            y_title=t("chart_hz_y", lang),
            theme=theme,
            lang=lang,
            max_points=max_points,
            log_x=True,
            log_y=False,
        )
        fig_hz.add_vrect(
            x0=0.25,
            x1=1.5,
            fillcolor=tk["hz_fill"],
            line_color=tk["hz_line"],
            line_width=1,
            line_dash="dot",
            annotation_text=t("chart_hz_band", lang),
            annotation_position="top right",
            annotation_font_color=tk["text_primary"],
        )
        _render_sampling_badge(n_disp, n_avail, sampled, lang)
        st.plotly_chart(fig_hz, use_container_width=True, theme=None, config=PLOTLY_CONFIG)

    # 2. Distance vs Magnitude V (biais observationnels Space vs Ground)
    with c_right:
        dist_unit = st.session_state.get("dist_unit", "ly")
        bias_df = df_filtered.dropna(subset=["sy_dist", "sy_vmag"])
        bias_df = bias_df[bias_df["sy_dist"] > 0]
        if dist_unit == "ly":
            bias_df = bias_df.copy()
            bias_df["sy_dist"] = bias_df["sy_dist"] * PC_TO_LY
            x_bias_title = t("chart_bias_x_ly", lang)
        else:
            x_bias_title = t("chart_bias_x", lang)
        fig_bias, n_disp_b, n_avail_b, sampled_b = _build_webgl_scatter(
            df_valid=bias_df,
            x_col="sy_dist",
            y_col="sy_vmag",
            color_col="disc_locale",
            title=t("chart_bias_title", lang),
            x_title=x_bias_title,
            y_title=t("chart_bias_y", lang),
            theme=theme,
            lang=lang,
            max_points=max_points,
            log_x=True,
            log_y=False,
            reverse_y=True,
        )
        _render_sampling_badge(n_disp_b, n_avail_b, sampled_b, lang)
        st.plotly_chart(fig_bias, use_container_width=True, theme=None, config=PLOTLY_CONFIG)


@st.fragment
def _fragment_table(df_filtered: pd.DataFrame, lang: str) -> None:
    default_cols = [
        c
        for c in [
            "pl_name",
            "hostname",
            "discoverymethod",
            "disc_year",
            "disc_locale",
            "pl_rade",
            "pl_bmasse",
            "pl_orbper",
            "pl_eqt",
            "sy_dist",
        ]
        if c in df_filtered.columns
    ]

    c1, c2 = st.columns([1.2, 2.0])
    with c1:
        query = st.text_input(
            t("table_search_label", lang),
            placeholder=t("table_search_placeholder", lang),
            key="explorer_table_search",
        ).strip()
    with c2:
        selected_cols = st.multiselect(
            t("table_columns_label", lang),
            options=df_filtered.columns.tolist(),
            default=default_cols,
            placeholder=t("filter_methods_placeholder", lang),
            format_func=lambda c: f"{c} — {col_label(c, False, lang)}",
            key="explorer_table_cols",
        )

    view_df = df_filtered
    if query:
        q_low = query.lower()
        mask = view_df["pl_name"].astype(str).str.lower().str.contains(q_low, regex=False) | view_df[
            "hostname"
        ].astype(str).str.lower().str.contains(q_low, regex=False)
        view_df = view_df.loc[mask]

    cols_to_show = selected_cols or default_cols
    max_display = 500
    display_df = view_df[cols_to_show].head(max_display)

    bar_left, bar_right = st.columns([2.2, 1.0])
    with bar_left:
        st.caption(
            t(
                "table_rows_shown",
                lang,
                shown=format_int(len(display_df), lang),
                total=format_int(len(view_df), lang),
            )
        )
    with bar_right:
        csv_bytes = view_df[cols_to_show].to_csv(index=False).encode("utf-8")
        st.download_button(
            label=t("table_download_csv", lang),
            data=csv_bytes,
            file_name="exoplanets_selection.csv",
            mime="text/csv",
            use_container_width=True,
            key="explorer_dl_csv",
        )

    st.dataframe(display_df, use_container_width=True, hide_index=True, height=440)


def _render_explorer_wait_badge_html(
    wait_time_s: float | None,
    *,
    lang: str,
    running: bool = False,
    failed: bool = False,
) -> str:
    """Construit le badge vert (ou rouge en cas d'échec) du temps d'attente, identique à l'Assistant IA."""
    if not running and wait_time_s is None:
        return ""
    dur_txt = format_wait_duration(wait_time_s if wait_time_s is not None else 0.0)
    wait_lbl = t("assistant_wait_label", lang)
    if running:
        title_attr = html.escape(f"{wait_lbl} ({t('assistant_wait_running', lang)})", quote=True)
        return (
            f'<span class="chat-wait-badge" title="{title_attr}" aria-live="polite">'
            f'<span class="chat-wait-dot" aria-hidden="true"></span>'
            f"<span>{html.escape(dur_txt)}</span>"
            f"</span>"
        )
    if failed:
        fail_lbl = t("assistant_wait_failed", lang)
        title_attr = html.escape(f"{wait_lbl} — {fail_lbl}", quote=True)
        return (
            f'<span class="chat-wait-badge error" title="{title_attr}">'
            f'<span aria-hidden="true">✕</span>'
            f"<span>{html.escape(dur_txt)} · {html.escape(fail_lbl)}</span>"
            f"</span>"
        )
    title_attr = html.escape(wait_lbl, quote=True)
    return (
        f'<span class="chat-wait-badge" title="{title_attr}">'
        f"<span>{html.escape(dur_txt)}</span>"
        f"</span>"
    )


def _render_explorer_toast(message: str, *, is_error: bool = False) -> None:
    """Affiche une notification légère fixe en bas à droite (ne recouvre jamais un graphique),
    disparaît après 2 s, annoncée via aria-live='polite' et construite strictement via DOM (textContent)."""
    if not message:
        return
    cfg_json = json.dumps({"msg": message, "isError": bool(is_error)}, ensure_ascii=False).replace("</", "<\\/")
    components.html(
        f"""<!DOCTYPE html><html><head><meta charset="utf-8"></head><body style="margin:0;padding:0;background:transparent;">
<script>
(function() {{
  const CFG = {cfg_json};
  try {{
    const pdoc = window.parent && window.parent.document;
    if (!pdoc || !pdoc.body) return;
    let host = pdoc.getElementById("exo-action-toast-host");
    if (!host) {{
      host = pdoc.createElement("div");
      host.id = "exo-action-toast-host";
      host.className = "exo-action-toast-host";
      host.setAttribute("role", "status");
      host.setAttribute("aria-live", "polite");
      pdoc.body.appendChild(host);
    }}
    const toast = pdoc.createElement("div");
    toast.className = "exo-action-toast" + (CFG.isError ? " is-error" : "");
    toast.textContent = CFG.msg;
    host.replaceChildren(toast);
    window.setTimeout(function() {{
      if (toast.parentNode) {{
        toast.classList.add("is-hiding");
        window.setTimeout(function() {{
          if (toast.parentNode) toast.parentNode.removeChild(toast);
        }}, 220);
      }}
    }}, 2000);
  }} catch (_e) {{}}
}})();
</script></body></html>""",
        height=0,
        scrolling=False,
    )


def _render_chart_download_bar(chart_idx: int, filename_base: str, theme: str, lang: str) -> None:
    """Boutons compacts Télécharger PNG et Télécharger SVG reliés au graphique Plotly parent via DOM (textContent)."""
    tk = get_tokens(theme)
    is_en = lang == "en"
    cfg_json = json.dumps(
        {
            "idx": int(chart_idx),
            "fname": re.sub(r"[^a-z0-9_-]+", "_", (filename_base or "graphique").lower()).strip("_")[:48] or "graphique",
            "lblPng": "Download PNG" if is_en else "Télécharger PNG",
            "lblSvg": "Download SVG" if is_en else "Télécharger SVG",
            "toastOk": "Image exported" if is_en else "Image téléchargée",
            "toastErr": "Chart export unavailable" if is_en else "Export indisponible sur ce navigateur",
        },
        ensure_ascii=False,
    ).replace("</", "<\\/")
    components.html(
        f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
:root {{
  --dl-bg: {tk["bg_card_elevated"]};
  --dl-bd: {tk["border"]};
  --dl-fg: {tk["text_primary"]};
  --dl-acc: {tk["accent"]};
  --dl-acc-soft: {tk["accent_soft"]};
  --dl-acc-fg: {tk["accent_text"]};
}}
html, body {{ margin: 0; padding: 0; background: transparent; font-family: Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; }}
.exp-dl-row {{ display: flex; flex-wrap: wrap; gap: 6px; padding: 2px 0; }}
.exp-dl-btn {{
  display: inline-flex; align-items: center; gap: 5px;
  padding: 5px 10px; border-radius: 9px; font-size: 0.80rem; font-weight: 500;
  border: 1px solid var(--dl-bd); background: var(--dl-bg); color: var(--dl-fg); cursor: pointer;
  transition: border-color 0.15s ease, background-color 0.15s ease, color 0.15s ease;
}}
.exp-dl-btn:hover, .exp-dl-btn:focus-visible {{
  border-color: var(--dl-acc); background: var(--dl-acc-soft); color: var(--dl-acc-fg); outline: none;
}}
.exp-dl-btn:focus-visible {{ outline: 2px solid var(--dl-acc); outline-offset: 2px; }}
.exp-dl-btn svg {{ width: 14px; height: 14px; stroke: currentColor; fill: none; stroke-width: 1.8; stroke-linecap: round; stroke-linejoin: round; }}
@media (prefers-reduced-motion: reduce) {{ .exp-dl-btn {{ transition: none !important; }} }}
</style></head><body>
<div class="exp-dl-row" id="row" role="group" aria-label="Export graphique"></div>
<script>
(function() {{
  const CFG = {cfg_json};
  const SVG_NS = "http://www.w3.org/2000/svg";
  const row = document.getElementById("row");

  function dlIcon() {{
    const s = document.createElementNS(SVG_NS, "svg");
    s.setAttribute("viewBox", "0 0 24 24");
    s.setAttribute("aria-hidden", "true");
    const p1 = document.createElementNS(SVG_NS, "path");
    p1.setAttribute("d", "M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4");
    const p2 = document.createElementNS(SVG_NS, "polyline");
    p2.setAttribute("points", "7 10 12 15 17 10");
    const p3 = document.createElementNS(SVG_NS, "line");
    p3.setAttribute("x1", "12"); p3.setAttribute("y1", "15"); p3.setAttribute("x2", "12"); p3.setAttribute("y2", "3");
    s.appendChild(p1); s.appendChild(p2); s.appendChild(p3);
    return s;
  }}

  function showToast(msg, isErr) {{
    try {{
      const pdoc = window.parent && window.parent.document;
      if (!pdoc || !pdoc.body) return;
      let host = pdoc.getElementById("exo-action-toast-host");
      if (!host) {{
        host = pdoc.createElement("div");
        host.id = "exo-action-toast-host";
        host.className = "exo-action-toast-host";
        host.setAttribute("role", "status");
        host.setAttribute("aria-live", "polite");
        pdoc.body.appendChild(host);
      }}
      const t = pdoc.createElement("div");
      t.className = "exo-action-toast" + (isErr ? " is-error" : "");
      t.textContent = msg;
      host.replaceChildren(t);
      window.setTimeout(function() {{
        if (t.parentNode) {{
          t.classList.add("is-hiding");
          window.setTimeout(function() {{ if (t.parentNode) t.parentNode.removeChild(t); }}, 220);
        }}
      }}, 2000);
    }} catch (_e) {{}}
  }}

  function findPlotDiv() {{
    try {{
      const pdoc = window.parent && window.parent.document;
      if (!pdoc) return null;
      const anchor = pdoc.querySelector('[data-exp-chart-idx="' + CFG.idx + '"]');
      if (anchor) {{
        const card = anchor.closest('div[data-testid="stVerticalBlock"]');
        if (card) {{
          const gd = card.querySelector(".js-plotly-plot");
          if (gd) return gd;
        }}
      }}
      const all = pdoc.querySelectorAll(".js-plotly-plot");
      return all[CFG.idx] || all[0] || null;
    }} catch (_e) {{ return null; }}
  }}

  function triggerDownload(fmt) {{
    try {{
      const pwin = window.parent;
      const gd = findPlotDiv();
      if (pwin && pwin.Plotly && gd) {{
        pwin.Plotly.downloadImage(gd, {{
          format: fmt,
          filename: CFG.fname,
          width: 1200,
          height: 700,
          scale: fmt === "png" ? 2 : 1
        }}).then(function() {{ showToast(CFG.toastOk, false); }}).catch(function() {{ showToast(CFG.toastErr, true); }});
        return;
      }}
      // Repli clic sur le bouton appareil photo Plotly si window.parent.Plotly non exposé
      if (gd) {{
        const btn = gd.querySelector('a[data-title*="PNG"], a[data-val="png"]');
        if (btn) {{ btn.click(); showToast(CFG.toastOk, false); return; }}
      }}
      showToast(CFG.toastErr, true);
    }} catch (_e) {{
      showToast(CFG.toastErr, true);
    }}
  }}

  [["png", CFG.lblPng], ["svg", CFG.lblSvg]].forEach(function(pair) {{
    const b = document.createElement("button");
    b.type = "button";
    b.className = "exp-dl-btn";
    b.setAttribute("aria-label", pair[1]);
    b.title = pair[1];
    b.appendChild(dlIcon());
    const sp = document.createElement("span");
    sp.textContent = pair[1];
    b.appendChild(sp);
    b.addEventListener("click", function() {{ triggerDownload(pair[0]); }});
    row.appendChild(b);
  }});
}})();
</script></body></html>""",
        height=38,
        scrolling=False,
    )


def _inject_wizard_a11y_and_scroll(panel_token: str, *, is_en: bool = False) -> None:
    """Rend le panneau de choix immédiatement visible (scrollIntoView fluide si nécessaire),
    place le focus sur la 1re option, piège le focus (Tab), gère les flèches, Entrée = Générer, Échap = Annuler."""
    cfg_json = json.dumps(
        {
            "token": panel_token,
            "ariaLabel": "Chart type selection" if is_en else "Choix du type de graphique",
            "confirmLabel": "Generate" if is_en else "Générer",
            "cancelLabel": "Cancel" if is_en else "Annuler",
        },
        ensure_ascii=False,
    ).replace("</", "<\\/")
    components.html(
        f"""<!DOCTYPE html><html><head><meta charset="utf-8"></head><body style="margin:0;padding:0;background:transparent;">
<script>
(function() {{
  const CFG = {cfg_json};
  try {{
    const pwin = window.parent;
    const pdoc = pwin && pwin.document;
    if (!pdoc) return;

    function attach() {{
      const marker = pdoc.querySelector('[data-exp-wizard-panel="1"]');
      if (!marker) return;
      const panel =
        marker.closest('div[data-testid="stVerticalBlockBorderWrapper"]') ||
        marker.closest('div[data-testid="stVerticalBlock"]');
      if (!panel) return;

      panel.setAttribute("role", "region");
      panel.setAttribute("aria-label", CFG.ariaLabel);
      panel.setAttribute("tabindex", "-1");

      const reduced = Boolean(pwin.matchMedia && pwin.matchMedia("(prefers-reduced-motion: reduce)").matches);
      const rect = panel.getBoundingClientRect();
      const vh = pwin.innerHeight || pdoc.documentElement.clientHeight || 800;
      const fullyVisible = rect.top >= 12 && rect.bottom <= (vh - 12);
      if (!fullyVisible || panel.dataset.expScrolledToken !== CFG.token) {{
        panel.scrollIntoView({{ behavior: reduced ? "auto" : "smooth", block: "nearest" }});
        panel.dataset.expScrolledToken = CFG.token;
      }}

      const allBtns = Array.prototype.slice.call(panel.querySelectorAll("button"));
      const focusables = Array.prototype.slice.call(
        panel.querySelectorAll('button:not([disabled]), input:not([disabled]), select:not([disabled]), [tabindex]:not([tabindex="-1"])')
      );
      const findBtnByText = function(label) {{
        return allBtns.find(function(b) {{
          return (b.textContent || "").trim().toLowerCase() === label.toLowerCase();
        }}) || null;
      }};
      const confirmBtn = findBtnByText(CFG.confirmLabel);
      const cancelBtn = findBtnByText(CFG.cancelLabel);

      // Boutons d'options de graphiques (hors Modifier / Générer / Passer / Annuler)
      const optionBtns = allBtns.filter(function(b) {{
        const t = (b.textContent || "").trim().toLowerCase();
        return t && t !== CFG.confirmLabel.toLowerCase() && t !== CFG.cancelLabel.toLowerCase() &&
          t.indexOf("modifier") === -1 && t.indexOf("edit") === -1 &&
          t.indexOf("passer") === -1 && t.indexOf("skip") === -1;
      }});

      if (panel.dataset.expFocusedToken !== CFG.token) {{
        const targetFocus = optionBtns[0] || focusables[0] || panel;
        try {{ targetFocus.focus({{ preventScroll: true }}); }} catch (_e) {{}}
        panel.dataset.expFocusedToken = CFG.token;
      }}

      if (pwin.__exoWizardKeyHandler) {{
        pdoc.removeEventListener("keydown", pwin.__exoWizardKeyHandler, true);
      }}
      pwin.__exoWizardKeyHandler = function(ev) {{
        if (!pdoc.body.contains(panel)) {{
          pdoc.removeEventListener("keydown", pwin.__exoWizardKeyHandler, true);
          return;
        }}
        if (ev.key === "Escape") {{
          if (cancelBtn) {{
            ev.preventDefault();
            cancelBtn.click();
          }}
          return;
        }}
        const inside = panel.contains(pdoc.activeElement);
        if (ev.key === "Tab" && focusables.length > 1) {{
          if (!inside) {{
            ev.preventDefault();
            focusables[0].focus();
            return;
          }}
          const first = focusables[0];
          const last = focusables[focusables.length - 1];
          if (ev.shiftKey && pdoc.activeElement === first) {{
            ev.preventDefault();
            last.focus();
          }} else if (!ev.shiftKey && pdoc.activeElement === last) {{
            ev.preventDefault();
            first.focus();
          }}
          return;
        }}
        if (!inside) return;
        const optIdx = optionBtns.indexOf(pdoc.activeElement);
        if (optIdx !== -1) {{
          if (ev.key === "ArrowRight") {{
            ev.preventDefault();
            optionBtns[(optIdx + 1) % optionBtns.length].focus();
          }} else if (ev.key === "ArrowLeft") {{
            ev.preventDefault();
            optionBtns[(optIdx - 1 + optionBtns.length) % optionBtns.length].focus();
          }} else if (ev.key === "ArrowDown") {{
            ev.preventDefault();
            optionBtns[(optIdx + 6) % optionBtns.length].focus();
          }} else if (ev.key === "ArrowUp") {{
            ev.preventDefault();
            optionBtns[(optIdx - 6 + optionBtns.length) % optionBtns.length].focus();
          }} else if (ev.key === "Enter" && confirmBtn) {{
            ev.preventDefault();
            confirmBtn.click();
          }}
        }} else if (ev.key === "Enter" && pdoc.activeElement === panel && confirmBtn) {{
          ev.preventDefault();
          confirmBtn.click();
        }}
      }};
      pdoc.addEventListener("keydown", pwin.__exoWizardKeyHandler, true);
    }}

    attach();
    pwin.setTimeout(attach, 90);
  }} catch (_e) {{}}
}})();
</script></body></html>""",
        height=0,
        scrolling=False,
    )


def _inject_result_scroll_and_dom_readings(
    *,
    scroll_to_result: bool = False,
    focus_prompt_input: bool = False,
) -> None:
    """Hydrate les textes (Lecture du graphique, Synthèse IA, Récap) via DOM (textContent / createElement),
    gère le focus sur le champ de saisie après « Modifier la demande » et le défilement fluide vers le résultat."""
    cfg_json = json.dumps(
        {"scroll": bool(scroll_to_result), "focusInput": bool(focus_prompt_input)},
        ensure_ascii=False,
    ).replace("</", "<\\/")
    components.html(
        f"""<!DOCTYPE html><html><head><meta charset="utf-8"></head><body style="margin:0;padding:0;background:transparent;">
<script>
(function() {{
  const CFG = {cfg_json};
  try {{
    const pwin = window.parent;
    const pdoc = pwin && pwin.document;
    if (!pdoc) return;

    function hydrateAll() {{
      const els = pdoc.querySelectorAll('.exp-reading-text[data-reading-parts]');
      for (let i = 0; i < els.length; i += 1) {{
        const el = els[i];
        const raw = el.getAttribute("data-reading-parts") || "";
        if (el.dataset.readingHydrated === raw) continue;
        try {{
          const parts = JSON.parse(raw);
          if (!Array.isArray(parts)) continue;
          const nodes = [];
          for (let j = 0; j < parts.length; j += 1) {{
            const seg = parts[j] || {{}};
            const txt = String(seg.text || "");
            if (!txt) continue;
            if (seg.bold) {{
              const st = pdoc.createElement("strong");
              st.textContent = txt;
              nodes.push(st);
            }} else {{
              nodes.push(pdoc.createTextNode(txt));
            }}
          }}
          el.replaceChildren.apply(el, nodes);
          el.dataset.readingHydrated = raw;
        }} catch (_err) {{}}
      }}

      const plainEls = pdoc.querySelectorAll('[data-dom-text]');
      for (let k = 0; k < plainEls.length; k += 1) {{
        const pe = plainEls[k];
        const val = pe.getAttribute("data-dom-text") || "";
        if (pe.dataset.domHydrated !== val) {{
          pe.textContent = val;
          pe.dataset.domHydrated = val;
        }}
      }}
    }}

    function focusPrompt() {{
      if (!CFG.focusInput) return;
      const formEl = pdoc.querySelector('div[data-testid="stForm"]');
      const inp = formEl && formEl.querySelector('input[type="text"]');
      if (inp) {{
        const reduced = Boolean(pwin.matchMedia && pwin.matchMedia("(prefers-reduced-motion: reduce)").matches);
        inp.scrollIntoView({{ behavior: reduced ? "auto" : "smooth", block: "center" }});
        inp.focus();
        try {{ inp.select(); }} catch (_e) {{}}
      }}
    }}

    function scrollResult() {{
      if (!CFG.scroll) return;
      const anchor = pdoc.querySelector('[data-exp-dashboard-result="1"]');
      if (!anchor) return;
      const reduced = Boolean(pwin.matchMedia && pwin.matchMedia("(prefers-reduced-motion: reduce)").matches);
      anchor.scrollIntoView({{ behavior: reduced ? "auto" : "smooth", block: "start" }});
    }}

    hydrateAll();
    focusPrompt();
    scrollResult();
    pwin.setTimeout(function() {{ hydrateAll(); focusPrompt(); scrollResult(); }}, 120);
  }} catch (_e) {{}}
}})();
</script></body></html>""",
        height=0,
        scrolling=False,
    )


def _render_reading_box_html(art: dict, lang: str) -> str:
    """Rend la boîte sobre « Lecture du graphique » (titre discret + chiffres clés en gras, prêt pour hydratation DOM)."""
    parts = art.get("reading_parts") or []
    txt = str(art.get("reading_text") or "").strip()
    if not parts and not txt:
        return ""
    if not parts:
        parts = [{"text": txt, "bold": False}]
    title_lbl = "Chart reading" if lang == "en" else "Lecture du graphique"
    parts_attr = html.escape(json.dumps(parts, ensure_ascii=False), quote=True)
    inner_ssr = render_reading_parts_html(parts)
    return (
        f'<div class="exp-reading-box" role="note" aria-label="{html.escape(title_lbl, quote=True)}">'
        f'<div class="exp-reading-title">{html.escape(title_lbl)}</div>'
        f'<p class="exp-reading-text" data-reading-parts="{parts_attr}">{inner_ssr}</p>'
        f"</div>"
    )


@st.dialog("Aperçu agrandi du graphique", width="large")
def _open_enlarged_chart_dialog(art: dict, theme: str, lang: str) -> None:
    """Affiche le graphique agrandi en modale avec sa lecture exacte et son tableau alternatif."""
    fig = go.Figure(art["fig_json"])
    apply_plotly_theme(fig, theme_name=theme, height=560)
    st.plotly_chart(fig, use_container_width=True, theme=None, config=PLOTLY_CONFIG, key=f"exp_dlg_{art['chart_type']}_{uuid.uuid4().hex[:6]}")
    r_html = _render_reading_box_html(art, lang)
    if r_html:
        st.markdown(r_html, unsafe_allow_html=True)
    if art.get("table_records"):
        st.dataframe(pd.DataFrame(art["table_records"]), use_container_width=True, hide_index=True)


def _export_saved_dashboard_html(saved: dict, theme: str) -> tuple[bytes | None, str, str | None]:
    """Construit le fichier HTML autonome contenant les graphiques interactifs, les couleurs et les lectures."""
    arts = saved.get("artifacts") or []
    if not arts:
        return None, "dashboard.html", None
    figs = [go.Figure(a["fig_json"]) for a in arts]
    readings = [str(a.get("reading_text") or "") for a in arts]
    badges = [f"{a.get('chart_type_label', '')} · {a.get('source_label', '')}" for a in arts]
    summary_txt = f"{saved.get('understood', '')} {saved.get('reasoning', '')}".strip()

    exports_dir = Path(__file__).resolve().parent.parent / "exports"
    fname = f"dashboard_explorer_{uuid.uuid4().hex[:8]}.html"
    try:
        html_path = exporter_dashboard(
            figs,
            chemin=str(exports_dir / fname),
            titre="Dashboard Astronomie — Exoplanètes NASA",
            sous_titre=f"Demande : {saved.get('demande', '')}",
            readings=readings,
            badges=badges,
            summary_text=summary_txt,
            theme=theme,
        )
    except OSError:
        html_path = exporter_dashboard(
            figs,
            chemin=str(Path(tempfile.gettempdir()) / fname),
            titre="Dashboard Astronomie — Exoplanètes NASA",
            sous_titre=f"Demande : {saved.get('demande', '')}",
            readings=readings,
            badges=badges,
            summary_text=summary_txt,
            theme=theme,
        )
    return Path(html_path).read_bytes(), Path(html_path).name, html_path


@st.cache_data(ttl=600, show_spinner=False)
def _cached_server_dashboard(
    df_key_rows: int,
    df: pd.DataFrame,
    prompt: str,
    selected_types_tuple: tuple[str, ...],
    primary_var: str,
    secondary_var: str | None,
    group_by: str,
    clip_outliers: bool,
    theme: str,
    lang: str,
    total_full_rows: int = 0,
    use_filtered: bool = False,
) -> dict:
    """Cache serveur des agrégations et graphiques pour une réponse quasi instantanée (<< 20 s)."""
    del df_key_rows
    res = generate_explorer_dashboard(
        df,
        prompt=prompt,
        selected_types=list(selected_types_tuple),
        primary_var=primary_var,
        secondary_var=secondary_var,
        group_by=group_by,
        clip_outliers=clip_outliers,
        theme=theme,
        lang=lang,
        total_full_rows=total_full_rows or len(df),
        use_filtered=use_filtered,
    )
    # Ne stocker que les structures sérialisables dans le cache (pas les objets Figure non hashables)
    for a in res["artifacts"]:
        a.pop("fig", None)
    return res


def _fragment_ai_dashboard(
    df_full: pd.DataFrame,
    df_filtered: pd.DataFrame,
    theme: str,
    lang: str,
) -> None:
    """Section « Décrivez le dashboard à générer automatiquement » (Explorateur visuel).

    Flux en 2 temps :
    1. Clic sur « Générer le dashboard IA » -> ouvre l'assistant de choix (compréhension,
       12 types cliquables avec mini-aperçu SVG, recommandations justifiées, types déconseillés,
       questions d'ambiguïté, boutons « Générer » et « Passer cette étape »).
    2. Validation -> calcul rapide côté serveur (< 1 s) avec progression 3 étapes, graphiques
       justes aux couleurs sémantiques, « Lecture du graphique » calculée, changement de type
       instantané, Agrandir, PNG/SVG, tableau alternatif et export HTML complet.
    """
    is_en = lang == "en"
    if "explorer_ai_dashboard" not in st.session_state:
        st.session_state["explorer_ai_dashboard"] = None
    if "explorer_ai_wizard" not in st.session_state:
        st.session_state["explorer_ai_wizard"] = None
    if "explorer_ai_prompt_input" not in st.session_state:
        st.session_state["explorer_ai_prompt_input"] = ""
    if "explorer_last_chart_choices" not in st.session_state:
        st.session_state["explorer_last_chart_choices"] = ["auto"]
    if "explorer_toast_msg" not in st.session_state:
        st.session_state["explorer_toast_msg"] = None
    if "explorer_show_examples_override" not in st.session_state:
        st.session_state["explorer_show_examples_override"] = False

    pending_prompt = st.session_state.pop("explorer_ai_pending_prompt", None)
    if pending_prompt is not None:
        st.session_state["explorer_ai_prompt_input"] = pending_prompt
    should_focus_prompt = bool(st.session_state.pop("explorer_focus_prompt_input", False))

    # Afficher un toast discret bas-droite s'il y en a un en file d'attente
    toast_msg = st.session_state.pop("explorer_toast_msg", None)
    if toast_msg:
        _render_explorer_toast(toast_msg)

    with st.form("explorer_ai_dash_form", border=True):
        c_in, c_btn = st.columns([4.2, 1.3], gap="small")
        with c_in:
            demande = st.text_input(
                t("ai_dash_input_label", lang),
                key="explorer_ai_prompt_input",
                placeholder=t("ai_dash_input_placeholder", lang),
            )
        with c_btn:
            st.markdown('<div style="height: 28px;"></div>', unsafe_allow_html=True)
            gen_clicked = st.form_submit_button(
                t("ai_dash_generate_btn", lang),
                type="primary",
                use_container_width=True,
            )
        use_filtered = st.checkbox(
            t(
                "ai_dash_use_filtered",
                lang,
                shown=format_int(len(df_filtered), lang),
                total=format_int(len(df_full), lang),
            ),
            value=False,
            key="explorer_ai_use_filtered_chk",
        )

    def _open_wizard_for(
        prompt_str: str,
        use_filt_val: bool,
        *,
        expand_advanced: bool = False,
        preselect_types: list[str] | None = None,
    ) -> None:
        wiz_info = analyze_prompt_for_wizard(prompt_str.strip(), df_full, df_filtered, lang=lang)
        st.session_state["explorer_ai_wizard"] = {
            "open_token": uuid.uuid4().hex[:8],
            "info": wiz_info,
            "selected_types": list(preselect_types) if preselect_types else ["auto"],
            "primary_var": wiz_info["primary_var"],
            "group_by": wiz_info["group_by"],
            "clip_outliers": True,
            "use_filtered": bool(use_filt_val),
            "expand_advanced": bool(expand_advanced),
        }

    def _run_server_generation(
        *,
        prompt_str: str,
        selected_types: list[str],
        primary_var: str,
        secondary_var: str | None,
        group_by: str,
        clip_outliers: bool,
        use_filt: bool,
    ) -> None:
        source_df = df_filtered if use_filt else df_full
        t0 = time.perf_counter()
        wait_placeholder = st.empty()
        wait_title = "Génération du dashboard IA" if not is_en else "Generating AI dashboard"

        def _show_step(step_txt: str) -> None:
            badge = _render_explorer_wait_badge_html(time.perf_counter() - t0, lang=lang, running=True, failed=False)
            wait_placeholder.markdown(
                render_waiting_animation_html(wait_title, step_txt, wait_badge_html=badge),
                unsafe_allow_html=True,
            )

        _show_step("Étape 1/3 : Analyse de la demande et vérification de cohérence…")
        _show_step("Étape 2/3 : Calcul des données (NASA Exoplanet Archive)…")
        gen_res = _cached_server_dashboard(
            len(source_df),
            source_df,
            prompt_str,
            tuple(selected_types),
            primary_var,
            secondary_var,
            group_by,
            clip_outliers,
            theme,
            lang,
            total_full_rows=len(df_full),
            use_filtered=use_filt,
        )
        _show_step("Étape 3/3 : Création des graphiques interactifs…")
        artifacts = json.loads(json.dumps(gen_res["artifacts"]))
        elapsed_final = round(max(0.01, time.perf_counter() - t0), 2)
        wait_placeholder.empty()

        saved_obj: dict = {
            "demande": prompt_str,
            "intent": gen_res.get("intent", "ambiguous"),
            "succes": bool(artifacts),
            "understood": gen_res["understood"],
            "reasoning": gen_res["reasoning"],
            "summary": gen_res["summary"],
            "recap": gen_res["recap"],
            "coherence_warnings": gen_res.get("coherence_warnings") or [],
            "artifacts": artifacts,
            "nb_rows": len(source_df),
            "total_full_rows": len(df_full),
            "use_filtered": use_filt,
            "clip_outliers": clip_outliers,
            "dataset_date": gen_res["dataset_date"],
            "wait_time_s": elapsed_final,
            "wait_status": "ok" if artifacts else "error",
            "relances_graphiques": proposer_relances_graphiques(demande=prompt_str, reco=None, lang=lang),
        }
        html_bytes, html_name, html_path = _export_saved_dashboard_html(saved_obj, theme=theme)
        saved_obj["html_bytes"] = html_bytes
        saved_obj["html_name"] = html_name
        saved_obj["html_path"] = html_path

        st.session_state["explorer_ai_dashboard"] = saved_obj
        st.session_state["explorer_ai_wizard"] = None
        st.session_state["explorer_show_examples_override"] = False
        st.session_state["explorer_scroll_to_result"] = True
        st.session_state["explorer_toast_msg"] = (
            f"Dashboard généré ({len(artifacts)} graphique{'s' if len(artifacts) > 1 else ''})"
            if not is_en
            else f"Dashboard ready ({len(artifacts)} chart{'s' if len(artifacts) > 1 else ''})"
        )

    # CORRECTION 1 : Clic sur le bouton OU touche Entrée dans le champ -> même comportement immédiat
    if gen_clicked:
        if not demande.strip():
            st.warning(t("ai_dash_empty_warning", lang))
        else:
            _open_wizard_for(demande.strip(), bool(use_filtered))
            st.rerun()

    saved_current = st.session_state.get("explorer_ai_dashboard")
    has_active_dashboard = bool(saved_current and saved_current.get("artifacts"))
    show_examples_override = bool(st.session_state.get("explorer_show_examples_override", False))

    def _render_examples_cards() -> None:
        st.markdown('<div class="exp-examples-wrap">', unsafe_allow_html=True)
        st.caption(t("ai_dash_examples_label", lang))
        examples = [
            (t("ai_dash_ex1_label", lang), t("ai_dash_ex1_prompt", lang)),
            (t("ai_dash_ex2_label", lang), t("ai_dash_ex2_prompt", lang)),
            (t("ai_dash_ex3_label", lang), t("ai_dash_ex3_prompt", lang)),
            (t("ai_dash_ex4_label", lang), t("ai_dash_ex4_prompt", lang)),
            (t("ai_dash_ex5_label", lang), t("ai_dash_ex5_prompt", lang)),
            (t("ai_dash_ex6_label", lang), t("ai_dash_ex6_prompt", lang)),
        ]
        for row_start in (0, 3):
            ex_cols = st.columns(3)
            for offset, (lbl, prm) in enumerate(examples[row_start : row_start + 3]):
                idx = row_start + offset
                with ex_cols[offset]:
                    if st.button(lbl, use_container_width=True, help=prm, key=f"exp_ai_ex_{idx}"):
                        st.session_state["explorer_ai_pending_prompt"] = prm
                        st.session_state["explorer_show_examples_override"] = False
                        _open_wizard_for(prm, bool(use_filtered))
                        st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    # PARTIE 2 : Avant génération -> exemples affichés ; dès que les graphiques s'affichent -> Récap de votre demande
    if not has_active_dashboard:
        _render_examples_cards()
    else:
        recap = saved_current.get("recap") or {}
        if not recap:
            _, recap = build_plain_summary_and_recap(
                prompt=str(saved_current.get("demande") or ""),
                intent=str(saved_current.get("intent") or "ambiguous"),
                artifacts=saved_current.get("artifacts") or [],
                total_full=len(df_full),
                nb_rows=int(saved_current.get("nb_rows") or len(df_full)),
                use_filtered=bool(saved_current.get("use_filtered")),
                dataset_date=str(saved_current.get("dataset_date") or ""),
                lang=lang,
            )
            saved_current["recap"] = recap

        recap_icon = '<svg viewBox="0 0 20 20" width="16" height="16" aria-hidden="true"><path d="M10 2l1.8 4.8L17 8.5l-4.5 2.4L13.5 16 10 13.2 6.5 16l1-5.1L3 8.5l5.2-1.7z" fill="currentColor"/></svg>'
        seeking_txt = str(recap.get("seeking") or "")
        chosen_txt = str(recap.get("chosen") or "")
        scope_txt = str(recap.get("scope") or "")

        with st.container(border=True):
            st.markdown(
                f'<div class="exp-recap-card" role="status" aria-live="polite">'
                f'<div class="exp-recap-head">'
                f'<span class="exp-recap-icon">{recap_icon}</span>'
                f'<span class="exp-recap-title">{"Request recap" if is_en else "Récap de votre demande"}</span>'
                f"</div>"
                f'<ul class="exp-recap-lines">'
                f'<li><strong>{"What you want" if is_en else "Vous cherchez"} :</strong> <span data-dom-text="{html.escape(seeking_txt, quote=True)}">{html.escape(seeking_txt)}</span></li>'
                f'<li><strong>{"Selected chart" if is_en else "Graphique choisi"} :</strong> <span data-dom-text="{html.escape(chosen_txt, quote=True)}">{html.escape(chosen_txt)}</span></li>'
                f'<li><strong>{"Scope" if is_en else "Périmètre"} :</strong> <span data-dom-text="{html.escape(scope_txt, quote=True)}">{html.escape(scope_txt)}</span></li>'
                f"</ul></div>",
                unsafe_allow_html=True,
            )

            # Puces de mots-clés cliquables (cliquer ouvre le choix ou bascule le périmètre et relance)
            kw_list = recap.get("keywords") or []
            if kw_list:
                st.markdown('<div class="exp-recap-kw-marker"></div>', unsafe_allow_html=True)
                kw_cols = st.columns(min(len(kw_list), 6), gap="small")
                for k_idx, kw in enumerate(kw_list[:6]):
                    with kw_cols[k_idx]:
                        kw_tip = (
                            "Cliquer pour basculer le périmètre (complet / filtré)"
                            if kw.get("kind") == "scope"
                            else (
                                "Cliquer pour changer le type de graphique"
                                if kw.get("kind") == "type"
                                else "Cliquer pour modifier cette variable ou ce regroupement"
                            )
                        )
                        if st.button(
                            str(kw.get("label") or ""),
                            key=f"exp_recap_kw_{saved_current.get('html_name', 'r')}_{k_idx}",
                            help=kw_tip,
                            use_container_width=True,
                        ):
                            kind_kw = kw.get("kind")
                            if kind_kw == "scope":
                                next_filt = not bool(saved_current.get("use_filtered"))
                                cur_types = [a["chart_type"] for a in (saved_current.get("artifacts") or [])] or ["auto"]
                                first_sp = (saved_current.get("artifacts") or [{}])[0].get("spec") or {}
                                _run_server_generation(
                                    prompt_str=str(saved_current.get("demande") or ""),
                                    selected_types=cur_types,
                                    primary_var=str(first_sp.get("x") or "pl_eqt"),
                                    secondary_var=first_sp.get("y"),
                                    group_by=str(first_sp.get("group_by") or "planet_type"),
                                    clip_outliers=bool(saved_current.get("clip_outliers", True)),
                                    use_filt=next_filt,
                                )
                                st.rerun()
                            elif kind_kw == "type":
                                cur_types = [a["chart_type"] for a in (saved_current.get("artifacts") or [])] or ["auto"]
                                _open_wizard_for(
                                    str(saved_current.get("demande") or ""),
                                    bool(saved_current.get("use_filtered")),
                                    expand_advanced=False,
                                    preselect_types=cur_types,
                                )
                                st.rerun()
                            else:
                                cur_types = [a["chart_type"] for a in (saved_current.get("artifacts") or [])] or ["auto"]
                                _open_wizard_for(
                                    str(saved_current.get("demande") or ""),
                                    bool(saved_current.get("use_filtered")),
                                    expand_advanced=True,
                                    preselect_types=cur_types,
                                )
                                st.rerun()

            # Actions du récap : Modifier la demande (principal), Revoir les exemples et Réinitialiser (secondaires)
            st.markdown('<div class="exp-recap-actions-marker"></div>', unsafe_allow_html=True)
            rb1, rb2, rb3 = st.columns([1.4, 1.4, 1.1], gap="small")
            with rb1:
                if st.button(
                    "Modifier la demande" if not is_en else "Edit request",
                    key="exp_recap_btn_edit",
                    type="primary",
                    use_container_width=True,
                ):
                    st.session_state["explorer_ai_pending_prompt"] = str(saved_current.get("demande") or "")
                    st.session_state["explorer_focus_prompt_input"] = True
                    st.rerun()
            with rb2:
                toggle_ex_lbl = (
                    ("Masquer les exemples" if not is_en else "Hide examples")
                    if show_examples_override
                    else ("Revoir les exemples" if not is_en else "Show examples again")
                )
                if st.button(toggle_ex_lbl, key="exp_recap_btn_examples", use_container_width=True):
                    st.session_state["explorer_show_examples_override"] = not show_examples_override
                    st.rerun()
            with rb3:
                if st.button(
                    "Réinitialiser" if not is_en else "Reset",
                    key="exp_recap_btn_reset",
                    use_container_width=True,
                ):
                    st.session_state["explorer_ai_dashboard"] = None
                    st.session_state["explorer_ai_wizard"] = None
                    st.session_state["explorer_show_examples_override"] = False
                    st.session_state["explorer_toast_msg"] = "Affichage réinitialisé" if not is_en else "Dashboard reset"
                    st.rerun()

        if show_examples_override:
            _render_examples_cards()

    # --- PANNEAU COMPACT DE CHOIX DU TYPE DE GRAPHIQUE (VISIBLE SUR 1 SEULE VUE, JUSTE SOUS LE CHAMP) ---
    wiz_state = st.session_state.get("explorer_ai_wizard")
    if wiz_state:
        w_info = wiz_state["info"]
        sel_types: list[str] = list(wiz_state.get("selected_types") or ["auto"])
        rec_map = {r["id"]: r["reason"] for r in (w_info.get("recommended") or [])}
        disc_map = w_info.get("discouraged") or {}
        open_token = str(wiz_state.get("open_token") or "wiz")

        with st.container(border=True):
            st.markdown('<div class="exp-wizard-panel-marker" data-exp-wizard-panel="1"></div>', unsafe_allow_html=True)

            # 1. Une phrase compacte rappelant la demande comprise + bouton Modifier
            u_col, mod_col = st.columns([4.6, 1.0], gap="small")
            with u_col:
                rec_inline = " · ".join(
                    f"{chart_type_label(r['id'], lang)} ({r['reason']})"
                    for r in (w_info.get("recommended") or [])[:2]
                )
                rec_line_html = (
                    f'<div class="exp-wizard-rec-inline">✦ <strong>{"Recommended" if is_en else "Recommandés"} :</strong> {html.escape(rec_inline)}</div>'
                    if rec_inline
                    else ""
                )
                st.markdown(
                    f'<div class="exp-wizard-understood">'
                    f'<span class="exp-wizard-pill">{"Request" if is_en else "Demande comprise"}</span> '
                    f'<span>{render_markdown_inline_code_html(w_info["understood"])}</span>'
                    f"</div>{rec_line_html}",
                    unsafe_allow_html=True,
                )
            with mod_col:
                if st.button("Modifier" if not is_en else "Edit", use_container_width=True, key="exp_wiz_edit"):
                    st.session_state["explorer_ai_wizard"] = None
                    st.rerun()

            # 2. Grille compacte 6×2 (tient sur une seule vue, multi-sélection, badges Recommandé)
            st.markdown(
                f'<div class="exp-wizard-section-title">{"Choose chart type(s)" if is_en else "Choisissez le type de graphique"} '
                f'<span class="exp-wizard-hint">({"Space/click: select · Enter: generate · Esc: cancel" if is_en else "clic/Espace : choisir · Entrée : générer · Échap : annuler"})</span></div>',
                unsafe_allow_html=True,
            )

            for row_i in range(0, len(CHART_TYPE_CATALOG), 6):
                row_items = CHART_TYPE_CATALOG[row_i : row_i + 6]
                cols = st.columns(6, gap="small")
                for col_j, item in enumerate(row_items):
                    cid = item["id"]
                    is_sel = cid in sel_types
                    is_rec = cid in rec_map
                    is_disc = cid in disc_map
                    lbl = item["label_en"] if is_en else item["label_fr"]
                    short_desc = item["short_en"] if is_en else item["short_fr"]

                    badge_html = ""
                    if is_rec:
                        badge_html = f'<span class="exp-tile-tag is-rec">{"Recommended" if is_en else "Recommandé"}</span>'
                    elif is_disc:
                        badge_html = f'<span class="exp-tile-tag is-disc">{"Not ideal" if is_en else "Déconseillé"}</span>'
                    elif cid == "auto":
                        badge_html = f'<span class="exp-tile-tag is-auto">{"Default" if is_en else "Par défaut"}</span>'

                    tile_cls = "exp-type-tile is-compact"
                    if is_sel:
                        tile_cls += " is-selected"
                    if is_rec:
                        tile_cls += " is-recommended"
                    if is_disc:
                        tile_cls += " is-discouraged"

                    tip_txt = rec_map.get(cid) or disc_map.get(cid) or (w_info.get("auto_explanation") if cid == "auto" else short_desc)

                    with cols[col_j]:
                        st.markdown(
                            f'<div class="{tile_cls}" title="{html.escape(str(tip_txt or ""), quote=True)}">'
                            f'<div class="exp-tile-head"><span class="exp-tile-svg">{item["svg"]}</span>{badge_html}</div>'
                            f"</div>",
                            unsafe_allow_html=True,
                        )
                        btn_lbl = f"✓ {lbl}" if is_sel else lbl
                        if st.button(
                            btn_lbl,
                            key=f"exp_wiz_type_{cid}",
                            type="primary" if is_sel else "secondary",
                            help=str(tip_txt or short_desc),
                            use_container_width=True,
                        ):
                            if cid == "auto":
                                sel_types = ["auto"]
                            else:
                                sel_types = [x for x in sel_types if x != "auto"]
                                if cid in sel_types:
                                    sel_types.remove(cid)
                                else:
                                    sel_types.append(cid)
                                if not sel_types:
                                    sel_types = ["auto"]
                            wiz_state["selected_types"] = sel_types
                            st.session_state["explorer_last_chart_choices"] = list(sel_types)
                            st.rerun()

            # 3. Options avancées repliables (s'ouvrent automatiquement si l'utilisateur clique un mot-clé variable/groupe)
            with st.expander(
                "Options avancées (variable, regroupement, extrêmes, données)" if not is_en else "Advanced options",
                expanded=bool(wiz_state.get("expand_advanced", False)),
            ):
                opt1, opt2, opt3, opt4 = st.columns([1.2, 1.2, 1.1, 1.1], gap="small")
                var_opts = ["pl_eqt", "pl_rade", "pl_bmasse", "pl_orbper", "pl_insol", "st_teff", "sy_dist_ly"]
                grp_opts = ["planet_type", "discoverymethod", "star_class", "disc_locale", "disc_facility"]
                with opt1:
                    cur_v = wiz_state.get("primary_var") if wiz_state.get("primary_var") in var_opts else "pl_eqt"
                    wiz_state["primary_var"] = st.selectbox(
                        "Variable principale" if not is_en else "Main variable",
                        options=var_opts,
                        index=var_opts.index(cur_v),
                        format_func=lambda c: col_name_pretty(c, lang, True),
                        key="exp_wiz_var_sel",
                    )
                with opt2:
                    cur_g = wiz_state.get("group_by") if wiz_state.get("group_by") in grp_opts else "planet_type"
                    wiz_state["group_by"] = st.selectbox(
                        "Regrouper par" if not is_en else "Group by",
                        options=grp_opts,
                        index=grp_opts.index(cur_g),
                        format_func=lambda c: col_name_pretty(c, lang, False),
                        key="exp_wiz_grp_sel",
                    )
                with opt3:
                    wiz_state["clip_outliers"] = bool(
                        st.radio(
                            "Valeurs extrêmes" if not is_en else "Extreme values",
                            options=[True, False],
                            index=0 if wiz_state.get("clip_outliers", True) else 1,
                            format_func=lambda v: ("Masquer > P99" if not is_en else "Clip > P99") if v else ("Inclure toutes" if not is_en else "Include all"),
                            key="exp_wiz_outliers_rad",
                        )
                    )
                with opt4:
                    wiz_state["use_filtered"] = bool(
                        st.radio(
                            "Données" if not is_en else "Dataset scope",
                            options=[False, True],
                            index=1 if wiz_state.get("use_filtered") else 0,
                            format_func=lambda v: (
                                f"Filtré ({format_int(len(df_filtered), lang)})"
                                if v
                                else f"Complet ({format_int(len(df_full), lang)})"
                            ),
                            key="exp_wiz_scope_rad",
                        )
                    )

            # 4. Boutons Générer (Entrée), Passer cette étape, Annuler (Échap)
            act_l, act_m, act_r = st.columns([1.6, 1.5, 1.0], gap="small")
            with act_l:
                confirm_gen = st.button(
                    "Générer" if not is_en else "Generate",
                    type="primary",
                    use_container_width=True,
                    key="exp_wiz_confirm_gen",
                )
            with act_m:
                skip_gen = st.button(
                    "Passer cette étape (l'IA choisit)" if not is_en else "Skip this step (AI chooses)",
                    use_container_width=True,
                    key="exp_wiz_skip_gen",
                )
            with act_r:
                cancel_wiz = st.button(
                    "Annuler" if not is_en else "Cancel",
                    use_container_width=True,
                    key="exp_wiz_cancel",
                )

            if cancel_wiz:
                st.session_state["explorer_ai_wizard"] = None
                st.rerun()
            if confirm_gen or skip_gen:
                chosen_list = ["auto"] if skip_gen else list(wiz_state.get("selected_types") or ["auto"])
                st.session_state["explorer_last_chart_choices"] = list(chosen_list)
                _run_server_generation(
                    prompt_str=w_info["prompt"],
                    selected_types=chosen_list,
                    primary_var=wiz_state["primary_var"],
                    secondary_var=w_info.get("secondary_var"),
                    group_by=wiz_state["group_by"],
                    clip_outliers=wiz_state["clip_outliers"],
                    use_filt=wiz_state["use_filtered"],
                )
                st.rerun()

        _inject_wizard_a11y_and_scroll(open_token, is_en=is_en)
        return

    # --- RENDU DU DASHBOARD GÉNÉRÉ (PARTIES 2, 3, 4) ---
    saved = st.session_state.get("explorer_ai_dashboard")
    if not saved:
        return

    artifacts = saved.get("artifacts") or []
    if not artifacts:
        st.error(t("ai_dash_failed", lang))
        return

    st.divider()
    st.markdown('<div data-exp-dashboard-result="1"></div>', unsafe_allow_html=True)
    should_scroll_result = bool(st.session_state.pop("explorer_scroll_to_result", False))
    source_df_active = df_filtered if saved.get("use_filtered") else df_full

    hdr_l, hdr_r = st.columns([2.2, 1.0])
    with hdr_l:
        wait_badge = _render_explorer_wait_badge_html(
            saved.get("wait_time_s"),
            lang=lang,
            running=False,
            failed=(saved.get("wait_status") == "error"),
        )
        heading_txt = html.escape(t("ai_dash_result_heading", lang, count=len(artifacts)))
        st.markdown(
            f'<div class="explorer-result-head-row"><h3>{heading_txt}</h3>{wait_badge}</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            t(
                "ai_dash_result_meta",
                lang,
                rows=format_int(saved["nb_rows"], lang),
                prompt=saved["demande"],
            )
        )
    with hdr_r:
        if saved.get("html_bytes"):
            st.download_button(
                label=t("ai_dash_download_html", lang),
                data=saved["html_bytes"],
                file_name=saved["html_name"],
                mime="text/html",
                type="primary",
                use_container_width=True,
                key=f"dl_exp_ai_{saved['html_name']}",
            )

    # PARTIE 1 : Bloc « Analyse & choix de visualisation IA » (3 lignes simples, badges utiles avec icône, cohérence garantie)
    summary_data = saved.get("summary") or {}
    if not summary_data:
        summary_data, _ = build_plain_summary_and_recap(
            prompt=str(saved.get("demande") or ""),
            intent=str(saved.get("intent") or "ambiguous"),
            artifacts=artifacts,
            total_full=int(saved.get("total_full_rows") or len(df_full)),
            nb_rows=int(saved.get("nb_rows") or len(source_df_active)),
            use_filtered=bool(saved.get("use_filtered")),
            dataset_date=str(saved.get("dataset_date") or ""),
            lang=lang,
        )
        saved["summary"] = summary_data

    def _rebuild_single_artifact(idx: int, new_spec: ChartSpec) -> None:
        fresh = build_chart_artifact(
            source_df_active,
            new_spec,
            theme=theme,
            lang=lang,
            dataset_date=saved.get("dataset_date"),
        )
        fresh.pop("fig", None)
        artifacts[idx] = fresh
        saved["artifacts"] = artifacts
        # Recalculer la cohérence, la synthèse 3 lignes et le récap à partir des nouvelles specs réelles
        updated_specs = [ChartSpec.model_validate(a["spec"]) for a in artifacts]
        _, new_warns = verify_plan_coherence(
            intent=str(saved.get("intent") or "ambiguous"),
            specs=updated_specs,
            user_explicit=True,
            lang=lang,
        )
        saved["coherence_warnings"] = new_warns
        new_sum, new_recap = build_plain_summary_and_recap(
            prompt=str(saved.get("demande") or ""),
            intent=str(saved.get("intent") or "ambiguous"),
            artifacts=artifacts,
            total_full=int(saved.get("total_full_rows") or len(df_full)),
            nb_rows=int(saved.get("nb_rows") or len(source_df_active)),
            use_filtered=bool(saved.get("use_filtered")),
            dataset_date=str(saved.get("dataset_date") or ""),
            lang=lang,
        )
        saved["summary"] = new_sum
        saved["recap"] = new_recap
        hb, hn, hp = _export_saved_dashboard_html(saved, theme=theme)
        saved["html_bytes"], saved["html_name"], saved["html_path"] = hb, hn, hp
        st.session_state["explorer_ai_dashboard"] = saved

    want_txt = str(summary_data.get("want_line") or "")
    chart_txt = str(summary_data.get("chart_line") or "")
    data_txt = str(summary_data.get("data_line") or "")
    tech_cols = summary_data.get("tech_columns") or []
    tech_tip = ("Colonnes utilisées : " + ", ".join(tech_cols)) if tech_cols else ""

    type_badges_html = "".join(
        f'<span class="sci-badge secondary exp-badge-with-icon" title="{html.escape(tech_tip, quote=True)}">'
        f'<span class="exp-badge-svg">{tb.get("svg", "")}</span>'
        f'<span>{html.escape(str(tb.get("label") or ""))}</span></span>'
        for tb in (summary_data.get("type_badges") or [])
    )
    missing_badge_html = (
        f'<span class="sci-badge secondary exp-badge-missing">{html.escape(str(summary_data["missing_badge"]))}</span>'
        if summary_data.get("missing_badge")
        else ""
    )

    st.markdown(
        f'<div class="sci-card exp-summary-card">'
        f'<h3>{html.escape(t("ai_dash_summary_title", lang))}</h3>'
        f'<ul class="exp-summary-lines">'
        f'<li><strong>{"You want" if is_en else "Vous voulez"} :</strong> <span data-dom-text="{html.escape(want_txt, quote=True)}">{html.escape(want_txt)}</span></li>'
        f'<li><strong>{"Selected chart" if is_en else "Graphique choisi"} :</strong> <span data-dom-text="{html.escape(chart_txt, quote=True)}">{html.escape(chart_txt)}</span></li>'
        f'<li><strong>{"Data" if is_en else "Données"} :</strong> <span data-dom-text="{html.escape(data_txt, quote=True)}">{html.escape(data_txt)}</span></li>'
        f"</ul>"
        f'<div class="sci-badges">'
        f'<span class="sci-badge">{html.escape(str(summary_data.get("source_badge") or ""))}</span>'
        f"{type_badges_html}"
        f'<span class="sci-badge secondary">{html.escape(str(summary_data.get("count_badge") or ""))}</span>'
        f"{missing_badge_html}"
        f"</div></div>",
        unsafe_allow_html=True,
    )

    # Note de cohérence + bouton « Passer en courbe / … » si l'utilisateur a choisi un type peu adapté
    for w_idx, warn in enumerate(saved.get("coherence_warnings") or []):
        wc1, wc2 = st.columns([3.8, 1.3], gap="small")
        with wc1:
            st.markdown(
                f'<div class="exp-mismatch-banner" role="note">'
                f'<span data-dom-text="{html.escape(str(warn.get("message") or ""), quote=True)}">{html.escape(str(warn.get("message") or ""))}</span>'
                f"</div>",
                unsafe_allow_html=True,
            )
        with wc2:
            if st.button(
                str(warn.get("button_label") or "Passer au type conseillé"),
                type="primary",
                use_container_width=True,
                key=f"exp_warn_switch_{saved.get('html_name', 'w')}_{w_idx}",
            ):
                target_idx = int(warn.get("chart_idx") or 0)
                if 0 <= target_idx < len(artifacts):
                    cur_sp = ChartSpec.model_validate(artifacts[target_idx]["spec"])
                    fixed_sp = switch_spec_type(cur_sp, str(warn.get("suggested_type") or "line"))
                    _rebuild_single_artifact(target_idx, fixed_sp)
                    st.session_state["explorer_toast_msg"] = f"Passé en {chart_type_label(fixed_sp.chart_type, lang).lower()}"
                    st.rerun()

    # Détails techniques repliables (noms exacts des colonnes uniquement ici et en infobulle)
    if tech_cols:
        with st.expander("Détails techniques (colonnes et spécifications)" if not is_en else "Technical details (columns & specs)", expanded=False):
            cols_html = " ".join(f'<code class="sci-inline-code">{html.escape(c)}</code>' for c in tech_cols)
            st.markdown(f'<div><strong>{"Columns used" if is_en else "Colonnes utilisées"} :</strong> {cols_html}</div>', unsafe_allow_html=True)
            st.json([a["spec"] for a in artifacts])
            st.caption(f"Moteur serveur déterministe + pipeline autonome `{pipeline_detaille.__name__}` disponible.")

    def _render_single_artifact(art: dict, idx: int, height: int) -> None:
        spec_obj = ChartSpec.model_validate(art["spec"])
        with st.container(border=True):
            # Ancre DOM pour export PNG/SVG et aria-label
            st.markdown(f'<div class="exp-chart-anchor" data-exp-chart-idx="{idx}"></div>', unsafe_allow_html=True)

            # En-tête : 1 seul badge réel par graphique (type + source) + n retenues + mention valeurs masquées
            outlier_chip = ""
            n_masked = int(art.get("masked_outliers") or 0)
            if n_masked > 0:
                mask_txt = f"{format_int(n_masked, lang)} extrêmes masqués"
                outlier_chip = f'<span class="sci-badge secondary">{html.escape(mask_txt)}</span>'
            st.markdown(
                f'<div class="exp-chart-head">'
                f'<span class="sci-badge">{html.escape(art["chart_type_label"])} · NASA pscomppars</span>'
                f'<span class="sci-badge secondary">n = {html.escape(format_int(art["n_valid"], lang))} / {html.escape(format_int(art["total_n"], lang))}</span>'
                f"{outlier_chip}</div>",
                unsafe_allow_html=True,
            )

            # Barre d'actions par graphique : Changer de type instantanément, Agrandir, Afficher les valeurs extrêmes
            c_sw, c_ext, c_zoom = st.columns([1.8, 1.5, 0.9], gap="small")
            with c_sw:
                compat = art.get("compatible_types") or [art["chart_type"]]
                if art["chart_type"] not in compat:
                    compat = [art["chart_type"]] + list(compat)
                new_type = st.selectbox(
                    "Changer de type de graphique" if not is_en else "Change chart type",
                    options=compat,
                    index=compat.index(art["chart_type"]),
                    format_func=lambda ct_id: chart_type_label(ct_id, lang),
                    key=f"exp_switch_type_{saved['html_name']}_{idx}",
                    label_visibility="collapsed",
                )
                if new_type != art["chart_type"]:
                    switched_spec = switch_spec_type(spec_obj, new_type)
                    _rebuild_single_artifact(idx, switched_spec)
                    st.session_state["explorer_toast_msg"] = f"Type changé : {chart_type_label(new_type, lang)}"
                    st.rerun()
            with c_ext:
                if art.get("has_outliers_option"):
                    show_ext = st.checkbox(
                        "Afficher les valeurs extrêmes" if not is_en else "Show extreme values",
                        value=not bool(spec_obj.clip_outliers),
                        key=f"exp_show_ext_{saved['html_name']}_{idx}",
                    )
                    if show_ext == bool(spec_obj.clip_outliers):
                        updated_spec = spec_obj.model_copy(update={"clip_outliers": not show_ext})
                        _rebuild_single_artifact(idx, updated_spec)
                        st.rerun()
            with c_zoom:
                if st.button("Agrandir" if not is_en else "Expand", key=f"exp_zoom_{saved['html_name']}_{idx}", use_container_width=True):
                    _open_enlarged_chart_dialog(art, theme=theme, lang=lang)

            # Figure Plotly interactive (accessible)
            fig = go.Figure(art["fig_json"])
            apply_plotly_theme(fig, theme_name=theme, height=height)
            aria_desc = html.escape(f"{art['title']} — {art.get('reading_text', '')}", quote=True)
            st.markdown(f'<div role="img" aria-label="{aria_desc}">', unsafe_allow_html=True)
            st.plotly_chart(fig, use_container_width=True, theme=None, config=PLOTLY_CONFIG, key=f"exp_ai_fig_{saved['html_name']}_{idx}")
            st.markdown("</div>", unsafe_allow_html=True)

            # Export PNG / SVG par graphique
            _render_chart_download_bar(idx, art["title"], theme=theme, lang=lang)

            # Lecture du graphique exacte calculée côté serveur (chiffres clés en gras, rendu DOM)
            reading_box_html = _render_reading_box_html(art, lang)
            if reading_box_html:
                st.markdown(reading_box_html, unsafe_allow_html=True)

            # Tableau de données alternatif accessible
            if art.get("table_records"):
                with st.expander("Tableau de données (alternatif accessible)" if not is_en else "Data table (accessible alternative)", expanded=False):
                    st.dataframe(pd.DataFrame(art["table_records"]), use_container_width=True, hide_index=True)

    # Mise en page adaptative : 1 pleine largeur, 2 côte à côte, 3 (2 haut + 1 large bas)
    n_arts = len(artifacts)
    if n_arts == 1:
        _render_single_artifact(artifacts[0], 0, height=460)
    elif n_arts == 3:
        top_cols = st.columns(2, gap="medium")
        with top_cols[0]:
            _render_single_artifact(artifacts[0], 0, height=410)
        with top_cols[1]:
            _render_single_artifact(artifacts[1], 1, height=410)
        _render_single_artifact(artifacts[2], 2, height=440)
    else:
        g_cols = st.columns(2, gap="medium")
        for idx, art in enumerate(artifacts):
            with g_cols[idx % 2]:
                _render_single_artifact(art, idx, height=420)

    _inject_result_scroll_and_dom_readings(
        scroll_to_result=should_scroll_result,
        focus_prompt_input=should_focus_prompt,
    )

    # Suggestions de graphiques complémentaires (cliquer ouvre l'assistant de choix sur la nouvelle demande)
    relances_graph = saved.get("relances_graphiques") or []
    if relances_graph:
        st.caption(t("ai_dash_followups_label", lang))
        st.markdown('<div class="assistant-followups-marker"></div>', unsafe_allow_html=True)
        for g_idx, g_q in enumerate(relances_graph[:3]):
            if st.button(
                _escape_button_markdown(g_q),
                key=f"exp_ai_followup_{saved.get('html_name', 'dash')}_{g_idx}",
                use_container_width=True,
            ):
                st.session_state["explorer_ai_pending_prompt"] = g_q
                _open_wizard_for(g_q, bool(saved.get("use_filtered")))
                st.rerun()


def render_explorer(df_full: pd.DataFrame, df_filtered: pd.DataFrame, max_points: int) -> None:
    """Affiche la page principale d'exploration interactive des exoplanètes."""
    lang = get_lang()
    theme = get_theme()
    total_n = len(df_full)
    shown_n = len(df_filtered)

    # En-tête cosmique harmonisé
    badges_html = (
        f'<span class="sci-badge">{html.escape(t("explorer_badge_filtered", lang, shown=format_int(shown_n, lang), total=format_int(total_n, lang)))}</span>'
        f'<span class="sci-badge secondary">{html.escape(t("explorer_badge_webgl", lang))}</span>'
        f'<span class="sci-badge secondary">{html.escape(t("explorer_badge_parquet", lang))}</span>'
    )
    st.markdown(
        render_cosmic_hero_html(
            title=t("explorer_title", lang),
            subtitle_heading=t("explorer_subtitle_heading", lang),
            subtitle=t("explorer_subtitle", lang),
            theme=theme,
            variant="explorer",
            badges_html=badges_html,
        ),
        unsafe_allow_html=True,
    )

    if shown_n == 0:
        st.warning(t("explorer_empty_warning", lang))
        return

    # Sélecteur de vue analytique : seule la vue active est calculée et rendue
    view_keys = ["ai_dashboard", "overview", "physics", "stars", "table"]
    view_labels = {
        "ai_dashboard": t("view_ai_dashboard", lang),
        "overview": t("view_overview", lang),
        "physics": t("view_physics", lang),
        "stars": t("view_stars", lang),
        "table": t("view_table", lang),
    }

    if "explorer_view" not in st.session_state or st.session_state["explorer_view"] not in view_keys:
        st.session_state["explorer_view"] = "ai_dashboard"

    active_view = st.segmented_control(
        t("explorer_view_label", lang),
        options=view_keys,
        default=st.session_state["explorer_view"],
        format_func=lambda k: view_labels[k],
        label_visibility="collapsed",
    )
    if active_view is None:
        active_view = st.session_state["explorer_view"]
    else:
        st.session_state["explorer_view"] = active_view

    if active_view == "ai_dashboard":
        _fragment_ai_dashboard(df_full, df_filtered, theme, lang)
    elif active_view == "overview":
        _fragment_overview(df_filtered, theme, lang)
    elif active_view == "physics":
        _fragment_physics(df_filtered, max_points, theme, lang)
    elif active_view == "stars":
        _fragment_stars(df_filtered, max_points, theme, lang)
    elif active_view == "table":
        _fragment_table(df_filtered, lang)
