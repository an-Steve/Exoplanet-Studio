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

from data_loader import (
    aggregate_by_method,
    aggregate_discoveries_by_year,
    sample_for_scatter,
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


def _fragment_ai_dashboard(
    df_full: pd.DataFrame,
    df_filtered: pd.DataFrame,
    theme: str,
    lang: str,
) -> None:
    """Générateur automatique de dashboards Plotly à la demande via `src/viz_pipeline.py`."""
    if "explorer_ai_dashboard" not in st.session_state:
        st.session_state["explorer_ai_dashboard"] = None
    if "explorer_ai_prompt_input" not in st.session_state:
        st.session_state["explorer_ai_prompt_input"] = ""
    pending_prompt = st.session_state.pop("explorer_ai_pending_prompt", None)
    if pending_prompt is not None:
        st.session_state["explorer_ai_prompt_input"] = pending_prompt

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
        )

    # Exemples rapides de demandes de dashboard (placés sous le champ de description)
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
                    st.rerun()

    def _run_pipeline_and_store(prompt_str: str, remarque_str: str | None = None, code_prec: str | None = None) -> bool:
        source_df = df_filtered if use_filtered else df_full
        t0 = time.perf_counter()
        wait_placeholder = st.empty()
        wait_title = t("wait_anim_dash_title", lang)
        current_step = [t("wait_anim_dash_sub", lang)]

        def _render_wait_card(elapsed_s: float) -> None:
            badge = _render_explorer_wait_badge_html(elapsed_s, lang=lang, running=True, failed=False)
            wait_placeholder.markdown(
                render_waiting_animation_html(wait_title, current_step[0], wait_badge_html=badge),
                unsafe_allow_html=True,
            )

        _render_wait_card(0.0)
        with st.status(t("ai_dash_spinner", lang), expanded=False) as status_box:
            progress_q: queue.Queue[str] = queue.Queue()
            result_box: dict[str, object] = {}

            def _progress_cb(msg: str) -> None:
                progress_q.put(str(msg))

            def _worker() -> None:
                try:
                    result_box["res"] = pipeline_detaille(
                        df=source_df,
                        demande=prompt_str,
                        max_essais=3,
                        remarque=remarque_str,
                        code_precedent=code_prec,
                        on_progress=_progress_cb,
                        lang=lang,
                    )
                except Exception as exc:  # noqa: BLE001
                    result_box["exc"] = exc

            worker = threading.Thread(target=_worker, name="explorer-dataviz-worker", daemon=True)
            worker.start()

            last_tick = time.perf_counter()
            while worker.is_alive():
                try:
                    msg = progress_q.get(timeout=0.05)
                    current_step[0] = msg
                    status_box.write(msg)
                    _render_wait_card(time.perf_counter() - t0)
                    last_tick = time.perf_counter()
                except queue.Empty:
                    pass
                now = time.perf_counter()
                if now - last_tick >= 0.1:
                    _render_wait_card(now - t0)
                    last_tick = now

            worker.join()
            while not progress_q.empty():
                try:
                    msg = progress_q.get_nowait()
                    current_step[0] = msg
                    status_box.write(msg)
                except queue.Empty:
                    break

            if "exc" in result_box:
                exc = result_box["exc"]
                elapsed_final = time.perf_counter() - t0
                wait_placeholder.empty()
                status_box.update(label=str(exc), state="error", expanded=True)
                err_badge = _render_explorer_wait_badge_html(elapsed_final, lang=lang, running=False, failed=True)
                if err_badge:
                    st.markdown(f'<div class="explorer-result-head-row">{err_badge}</div>', unsafe_allow_html=True)
                st.error(t("ai_dash_error", lang, error=str(exc)))
                return False

            res = result_box["res"]
            assert isinstance(res, dict)

            figs = res.get("figures") or []
            html_bytes: bytes | None = None
            html_path: str | None = None
            if figs:
                exports_dir = Path(__file__).resolve().parent.parent / "exports"
                fname = f"dashboard_explorer_{uuid.uuid4().hex[:8]}.html"
                try:
                    html_path = exporter_dashboard(
                        figs,
                        chemin=str(exports_dir / fname),
                        titre="Dashboard Astronomie — Exoplanètes NASA",
                        sous_titre=f"Demande : {prompt_str}",
                    )
                except OSError:
                    html_path = exporter_dashboard(
                        figs,
                        chemin=str(Path(tempfile.gettempdir()) / fname),
                        titre="Dashboard Astronomie — Exoplanètes NASA",
                        sous_titre=f"Demande : {prompt_str}",
                    )
                html_bytes = Path(html_path).read_bytes()
                status_box.update(
                    label=t("ai_dash_result_heading", lang, count=len(figs)),
                    state="complete",
                    expanded=False,
                )
            else:
                status_box.update(label=t("ai_dash_failed", lang), state="error", expanded=True)

            elapsed_final = time.perf_counter() - t0
            wait_placeholder.empty()

        reco_obj = res.get("recommandation")
        reco_dict = reco_obj.model_dump() if reco_obj is not None else None
        relances_g = res.get("relances_graphiques") or proposer_relances_graphiques(
            demande=prompt_str,
            reco=reco_dict,
            lang=lang,
        )
        ok_gen = bool(res.get("succes")) and bool(figs)
        st.session_state["explorer_ai_dashboard"] = {
            "demande": prompt_str,
            "succes": bool(res.get("succes")),
            "figures_json": [json.loads(f.to_json()) for f in figs],
            "recommandation": reco_dict,
            "relances_graphiques": relances_g,
            "code": res.get("code", ""),
            "journal": res.get("journal") or [],
            "resume": res.get("resume", ""),
            "html_bytes": html_bytes,
            "html_name": Path(html_path).name if html_path else "dashboard.html",
            "html_path": html_path,
            "nb_rows": len(source_df),
            "wait_time_s": round(max(0.0, elapsed_final), 2),
            "wait_status": "ok" if ok_gen else "error",
        }
        return True

    if gen_clicked:
        if not demande.strip():
            st.warning(t("ai_dash_empty_warning", lang))
        else:
            if _run_pipeline_and_store(demande.strip()):
                st.rerun()

    saved = st.session_state.get("explorer_ai_dashboard")
    if not saved:
        return

    st.divider()
    figs_json = saved.get("figures_json") or []
    reco = saved.get("recommandation") or {}
    reco_graphs = reco.get("graphiques") or []

    def _render_single_ai_fig(fig_dict: dict, idx: int, height: int) -> None:
        fig = go.Figure(fig_dict)
        apply_plotly_theme(fig, theme_name=theme, height=height)
        st.plotly_chart(fig, use_container_width=True, theme=None, config=PLOTLY_CONFIG, key=f"exp_ai_fig_{idx}")
        if idx < len(reco_graphs):
            g_meta = reco_graphs[idx]
            g_type = str(g_meta.get("type") or "").upper()
            justif = str(g_meta.get("justification") or "").strip()
            if justif:
                tag_txt = f"{t('ai_dash_chart_insight', lang)}" + (f" ({g_type})" if g_type else "")
                st.markdown(
                    f'<div class="ai-dash-insight"><strong>{html.escape(tag_txt)} :</strong> {html.escape(justif)}</div>',
                    unsafe_allow_html=True,
                )

    if not saved.get("succes") or not figs_json:
        err_badge = _render_explorer_wait_badge_html(
            saved.get("wait_time_s"),
            lang=lang,
            running=False,
            failed=True,
        )
        if err_badge:
            st.markdown(f'<div class="explorer-result-head-row">{err_badge}</div>', unsafe_allow_html=True)
        st.error(t("ai_dash_failed", lang))
    else:
        hdr_l, hdr_r = st.columns([2.2, 1.0])
        with hdr_l:
            wait_badge = _render_explorer_wait_badge_html(
                saved.get("wait_time_s"),
                lang=lang,
                running=False,
                failed=(saved.get("wait_status") == "error"),
            )
            heading_txt = html.escape(t("ai_dash_result_heading", lang, count=len(figs_json)))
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

        # Carte de synthèse IA (raisonnement + types de graphiques + source NASA)
        if reco.get("raisonnement"):
            types_badges = "".join(
                f'<span class="sci-badge secondary">{html.escape(str(g.get("type", "")).upper())}</span>'
                for g in reco_graphs
                if g.get("type")
            )
            st.markdown(
                f"""
<div class="sci-card">
  <h3>{html.escape(t("ai_dash_summary_title", lang))}</h3>
  <p style="margin-bottom: 10px;">{html.escape(str(reco["raisonnement"]))}</p>
  <div class="sci-badges">
    <span class="sci-badge">NASA Exoplanet Archive · pscomppars</span>
    {types_badges}
  </div>
</div>
""",
                unsafe_allow_html=True,
            )

        # Mise en page adaptative : 1 pleine largeur, 2 côte à côte, 3 (2 haut + 1 large bas), 4+ grille 2x2
        n_figs = len(figs_json)
        if n_figs == 1:
            _render_single_ai_fig(figs_json[0], 0, height=460)
        elif n_figs == 3:
            top_cols = st.columns(2, gap="medium")
            with top_cols[0]:
                _render_single_ai_fig(figs_json[0], 0, height=400)
            with top_cols[1]:
                _render_single_ai_fig(figs_json[1], 1, height=400)
            _render_single_ai_fig(figs_json[2], 2, height=440)
        else:
            g_cols = st.columns(2, gap="medium")
            for idx, fdict in enumerate(figs_json):
                with g_cols[idx % 2]:
                    _render_single_ai_fig(fdict, idx, height=410)

        # Questions de relance cliquables proposant d'autres graphiques complémentaires (gras + souligné)
        relances_graph = saved.get("relances_graphiques") or proposer_relances_graphiques(
            demande=str(saved.get("demande") or ""),
            reco=reco,
            lang=lang,
        )
        clicked_next_graph: str | None = None
        followups_holder = None
        if relances_graph:
            followups_holder = st.empty()
            with followups_holder.container():
                st.caption(t("ai_dash_followups_label", lang))
                st.markdown('<div class="assistant-followups-marker"></div>', unsafe_allow_html=True)
                for g_idx, g_q in enumerate(relances_graph):
                    if st.button(
                        _escape_button_markdown(g_q),
                        key=f"exp_ai_followup_{saved.get('html_name', 'dash')}_{g_idx}",
                        use_container_width=True,
                    ):
                        clicked_next_graph = g_q

        if clicked_next_graph:
            if followups_holder is not None:
                followups_holder.empty()
            st.session_state["explorer_ai_pending_prompt"] = clicked_next_graph
            if _run_pipeline_and_store(clicked_next_graph):
                st.rerun()

        # Affinages rapides en 1 clic
        st.caption(t("ai_dash_quick_refine_label", lang))
        quick_refs = [
            (t("ai_dash_ref1_label", lang), t("ai_dash_ref1_prompt", lang)),
            (t("ai_dash_ref2_label", lang), t("ai_dash_ref2_prompt", lang)),
            (t("ai_dash_ref3_label", lang), t("ai_dash_ref3_prompt", lang)),
            (t("ai_dash_ref4_label", lang), t("ai_dash_ref4_prompt", lang)),
        ]
        ref_cols = st.columns(4)
        quick_ref_clicked: str | None = None
        for r_idx, (r_lbl, r_prm) in enumerate(quick_refs):
            with ref_cols[r_idx]:
                if st.button(r_lbl, use_container_width=True, help=r_prm, key=f"exp_ai_qref_{r_idx}"):
                    quick_ref_clicked = r_prm

        # Affinage itératif libre du dashboard généré
        with st.form("explorer_ai_refine_form", border=False):
            r_in, r_btn = st.columns([3.5, 1.2], gap="small")
            with r_in:
                remarque_val = st.text_input(
                    t("hitl_feedback_label", lang),
                    placeholder=t("hitl_feedback_placeholder", lang),
                )
            with r_btn:
                st.markdown('<div style="height: 28px;"></div>', unsafe_allow_html=True)
                refine_clicked = st.form_submit_button(
                    t("ai_dash_refine_btn", lang),
                    use_container_width=True,
                )

        active_remarque = quick_ref_clicked or (remarque_val.strip() if refine_clicked and remarque_val.strip() else None)
        if active_remarque:
            if followups_holder is not None:
                followups_holder.empty()
            if _run_pipeline_and_store(
                saved["demande"],
                remarque_str=active_remarque,
                code_prec=saved.get("code") or None,
            ):
                st.rerun()

    # Détails du pipeline DataViz (transparence complète pour l'évaluation DataViz)
    reco = saved.get("recommandation")
    if reco:
        with st.expander(t("hitl_reco_expander", lang), expanded=False):
            if reco.get("raisonnement"):
                st.markdown(f"**{t('hitl_reasoning_label', lang)} :** {reco['raisonnement']}")
            st.json(reco)

    c_d1, c_d2 = st.columns(2, gap="medium")
    with c_d1:
        if saved.get("code"):
            with st.expander(t("hitl_code_expander", lang), expanded=False):
                st.code(saved["code"], language="python")
    with c_d2:
        if saved.get("journal"):
            with st.expander(t("hitl_log_expander", lang), expanded=False):
                for ligne in saved["journal"]:
                    st.markdown(f"- {ligne}")

    if saved.get("resume"):
        with st.expander(t("ai_dash_resume_expander", lang), expanded=False):
            st.code(saved["resume"], language="markdown")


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
