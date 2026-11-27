"""Page d'accueil (« Accueil ») — Présentation claire, visuelle et interactive d'Exoplanet Studio.

Présente :
- un hero d'accueil avec accès rapides en un clic vers les 3 espaces ;
- 4 indicateurs clés dynamiques (exoplanètes, variables, corpus RAG, archives NASA) ;
- les 3 espaces de l'application enrichis de badges fonctionnels ;
- 3 requêtes de démarrage rapide lançant directement l'Assistant IA (RAG, ReAct, Dashboard) ;
- un aperçu visuel des Archives astronomiques (images réelles NASA/Wikimedia) ;
- un guide de prise en main actualisé (FR / EN / தமிழ், mode sombre/clair) et l'architecture.
"""
from __future__ import annotations

import html
from typing import Any

import pandas as pd
import streamlit as st

from archives_store import get_thumbnail_data_uri, load_archive_items
from i18n import format_int, get_lang, t
from theme import get_app_logo_data_uri, render_metric_card_html

_SVG_ASSISTANT = (
    '<svg viewBox="0 0 24 24"><path d="M12 3l1.8 4.2L18 9l-4.2 1.8L12 15l-1.8-4.2L6 9l4.2-1.8L12 3z"/>'
    '<path d="M19 15l.9 2.1L22 18l-2.1.9L19 21l-.9-2.1L16 18l2.1-.9L19 15z"/></svg>'
)
_SVG_EXPLORER = (
    '<svg viewBox="0 0 24 24"><path d="M3 3v18h18"/>'
    '<path d="m19 9-5 5-4-4-3 3"/></svg>'
)
_SVG_DATASET = (
    '<svg viewBox="0 0 24 24"><ellipse cx="12" cy="5" rx="9" ry="3"/>'
    '<path d="M3 5v14c0 1.7 4 3 9 3s9-1.3 9-3V5"/>'
    '<path d="M3 12c0 1.7 4 3 9 3s9-1.3 9-3"/></svg>'
)


def _select_featured_archives(items: list[dict[str, Any]], limit: int = 4) -> list[dict[str, Any]]:
    """Sélectionne jusqu'à 4 images variées (trou noir, nébuleuse, planète, exoplanète) pour l'accueil."""
    if len(items) <= limit:
        return list(items)
    preferred_buckets = (
        ("trou noir",),
        ("nebuleuses",),
        ("systeme_solaire",),
        ("exoplanetes",),
    )
    chosen: list[dict[str, Any]] = []
    chosen_ids: set[str] = set()
    for bucket in preferred_buckets:
        for it in items:
            iid = str(it.get("id") or "")
            if iid in chosen_ids:
                continue
            tags_low = {str(tg).lower() for tg in (it.get("tags") or [])}
            if any(b in tags_low for b in bucket):
                chosen.append(it)
                chosen_ids.add(iid)
                break
        if len(chosen) >= limit:
            break
    for it in items:
        if len(chosen) >= limit:
            break
        iid = str(it.get("id") or "")
        if iid not in chosen_ids:
            chosen.append(it)
            chosen_ids.add(iid)
    return chosen


def _render_feature_tags_html(tags_str: str) -> str:
    parts = [p.strip() for p in tags_str.split("·") if p.strip()]
    if not parts:
        return ""
    pills = "".join(f'<span class="home-feature-tag">{html.escape(p)}</span>' for p in parts)
    return f'<div class="home-feature-tags">{pills}</div>'


def render_home(
    df: pd.DataFrame,
    meta: dict,
    page_assistant,
    page_explorer,
    page_about,
) -> None:
    """Affiche la page d'accueil présentant l'interface et ses fonctionnalités actualisées."""
    del df
    lang = get_lang()
    logo_uri = get_app_logo_data_uri(96)
    archive_items = load_archive_items()
    n_archives = len(archive_items)

    # 1. Hero d'accueil centré + badges dynamiques + accès directs
    st.markdown(
        f"""
<div class="home-hero">
  <div style="margin-bottom: 12px;">
    <img src="{logo_uri}" alt="Exoplanet Studio" width="60" height="60"
         style="border-radius: 15px; box-shadow: 0 8px 24px rgba(56, 189, 248, 0.28);" />
  </div>
  <div class="home-eyebrow">{html.escape(t("home_eyebrow", lang))}</div>
  <h1>{html.escape(t("home_title", lang))}</h1>
  <p>{html.escape(t("home_subtitle", lang))}</p>
  <div class="home-hero-pills">
    <span class="sci-badge">pscomppars · {html.escape(str(meta["year_min"]))}–{html.escape(str(meta["year_max"]))}</span>
    <span class="sci-badge secondary">FR · EN · தமிழ்</span>
    <span class="sci-badge secondary">{html.escape(t("archives_count_badge", lang, count=n_archives))}</span>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    h_c1, h_c2, h_c3 = st.columns(3, gap="medium")
    with h_c1:
        if st.button(
            t("home_hero_cta_assistant", lang),
            type="primary",
            icon=":material/chat:",
            use_container_width=True,
            key="home_hero_btn_assistant",
        ):
            st.switch_page(page_assistant)
    with h_c2:
        if st.button(
            t("home_hero_cta_explorer", lang),
            icon=":material/bar_chart:",
            use_container_width=True,
            key="home_hero_btn_explorer",
        ):
            st.switch_page(page_explorer)
    with h_c3:
        if st.button(
            t("home_hero_cta_archives", lang),
            icon=":material/database:",
            use_container_width=True,
            key="home_hero_btn_archives",
        ):
            st.switch_page(page_about)

    st.markdown('<div style="height: 14px;"></div>', unsafe_allow_html=True)

    # 2. Chiffres clés dynamiques (avec deltas contextuels et icône explicative ?)
    home_kpis = (
        (
            t("home_stat_planets", lang),
            format_int(meta["rows"], lang),
            t(
                "home_stat_hosts_delta",
                lang,
                hosts=format_int(meta["hosts_count"], lang),
                year_min=meta["year_min"],
                year_max=meta["year_max"],
            ),
            t("kpi_tip_exoplanets", lang),
        ),
        (
            t("home_stat_vars", lang),
            format_int(meta["cols"], lang),
            t(
                "home_stat_vars_delta",
                lang,
                methods=format_int(meta["methods_count"], lang),
                pct=meta["completeness_pct"],
            ),
            t("kpi_tip_variables", lang),
        ),
        (
            t("home_stat_corpus", lang),
            "68",
            t("home_stat_corpus_delta", lang),
            t("kpi_tip_corpus_rag", lang),
        ),
        (
            t("home_stat_archives", lang),
            format_int(n_archives, lang),
            t("home_stat_archives_delta", lang),
            t("kpi_tip_archives", lang),
        ),
    )
    for col, (lbl, val, delta_txt, tip) in zip(st.columns(4, gap="medium"), home_kpis):
        col.markdown(
            render_metric_card_html(
                label=lbl,
                value=val,
                tooltip=tip,
                delta=delta_txt,
                aria_label=t("kpi_help_aria", lang, label=lbl),
            ),
            unsafe_allow_html=True,
        )

    st.divider()

    # 3. Présentation des 3 modules de l'interface + boutons d'accès rapide
    st.subheader(t("home_sections_heading", lang))
    st.caption(t("home_sections_intro", lang))

    c1, c2, c3 = st.columns(3, gap="medium")

    with c1:
        st.markdown(
            f"""
<div class="home-feature-card">
  <div class="home-feature-icon">{_SVG_ASSISTANT}</div>
  <h3>{html.escape(t("home_card_assistant_title", lang))}</h3>
  <p>{html.escape(t("home_card_assistant_desc", lang))}</p>
  {_render_feature_tags_html(t("home_card_assistant_tags", lang))}
</div>
""",
            unsafe_allow_html=True,
        )
        if st.button(
            t("home_card_assistant_cta", lang),
            icon=":material/chat:",
            use_container_width=True,
            key="home_cta_assistant",
        ):
            st.switch_page(page_assistant)

    with c2:
        st.markdown(
            f"""
<div class="home-feature-card">
  <div class="home-feature-icon secondary">{_SVG_EXPLORER}</div>
  <h3>{html.escape(t("home_card_explorer_title", lang))}</h3>
  <p>{html.escape(t("home_card_explorer_desc", lang))}</p>
  {_render_feature_tags_html(t("home_card_explorer_tags", lang))}
</div>
""",
            unsafe_allow_html=True,
        )
        if st.button(
            t("home_card_explorer_cta", lang),
            icon=":material/bar_chart:",
            use_container_width=True,
            key="home_cta_explorer",
        ):
            st.switch_page(page_explorer)

    with c3:
        st.markdown(
            f"""
<div class="home-feature-card">
  <div class="home-feature-icon">{_SVG_DATASET}</div>
  <h3>{html.escape(t("home_card_about_title", lang))}</h3>
  <p>{html.escape(t("home_card_about_desc", lang))}</p>
  {_render_feature_tags_html(t("home_card_about_tags", lang))}
</div>
""",
            unsafe_allow_html=True,
        )
        if st.button(
            t("home_card_about_cta", lang),
            icon=":material/database:",
            use_container_width=True,
            key="home_cta_about",
        ):
            st.switch_page(page_about)

    st.divider()

    # 4. Démarrage en 1 clic vers l'Assistant IA (3 branches LangGraph)
    st.subheader(t("home_quick_heading", lang))
    st.caption(t("home_quick_intro", lang))

    q1, q2, q3 = st.columns(3, gap="medium")
    quick_specs = (
        (q1, "home_quick_1_title", "home_quick_1_desc", "home_quick_1_prompt", ":material/menu_book:", "home_q_rag"),
        (q2, "home_quick_2_title", "home_quick_2_desc", "home_quick_2_prompt", ":material/query_stats:", "home_q_ana"),
        (q3, "home_quick_3_title", "home_quick_3_desc", "home_quick_3_prompt", ":material/monitoring:", "home_q_viz"),
    )
    for col, tk_title, tk_desc, tk_prompt, ico, btn_key in quick_specs:
        with col:
            st.markdown(
                f"""
<div class="home-quick-card">
  <h4>{html.escape(t(tk_title, lang))}</h4>
  <p>{html.escape(t(tk_desc, lang))}</p>
</div>
""",
                unsafe_allow_html=True,
            )
            if st.button(
                t("home_card_assistant_cta", lang),
                icon=ico,
                use_container_width=True,
                key=btn_key,
            ):
                st.session_state["question_preremplie"] = t(tk_prompt, lang)
                st.switch_page(page_assistant)

    # 5. Aperçu visuel des Archives astronomiques NASA (si présentes)
    featured = _select_featured_archives(archive_items, limit=4)
    if featured:
        st.divider()
        st.subheader(t("home_archives_heading", lang))
        st.caption(t("home_archives_intro", lang))

        a_cols = st.columns(len(featured), gap="medium")
        for col, item in zip(a_cols, featured):
            thumb_uri = get_thumbnail_data_uri(item)
            title_esc = html.escape(str(item.get("title") or "NASA Image"))
            credit_esc = html.escape(t("archives_credit_prefix", lang, credit=item.get("credit") or "NASA"))
            img_tag = (
                f'<img src="{thumb_uri}" loading="lazy" decoding="async" class="home-showcase-thumb" alt="{title_esc}" />'
                if thumb_uri
                else ""
            )
            with col:
                st.markdown(
                    f"""
<div class="home-showcase-card">
  {img_tag}
  <div class="home-showcase-body">
    <div class="home-showcase-title">{title_esc}</div>
    <div class="home-showcase-meta">{credit_esc}</div>
  </div>
</div>
""",
                    unsafe_allow_html=True,
                )

        ac_l, ac_m, ac_r = st.columns([1.2, 1.6, 1.2])
        with ac_m:
            if st.button(
                t("home_archives_cta", lang, count=n_archives),
                icon=":material/photo_library:",
                use_container_width=True,
                key="home_cta_archives_strip",
            ):
                st.switch_page(page_about)

    st.divider()

    # 6. Guide rapide en 3 étapes
    st.subheader(t("home_guide_heading", lang))
    g1, g2, g3 = st.columns(3, gap="medium")
    for col, title_k, desc_k in (
        (g1, "home_guide_step1_title", "home_guide_step1_desc"),
        (g2, "home_guide_step2_title", "home_guide_step2_desc"),
        (g3, "home_guide_step3_title", "home_guide_step3_desc"),
    ):
        with col:
            st.markdown(
                f"""
<div class="home-step-card">
  <h4>{html.escape(t(title_k, lang))}</h4>
  <p>{html.escape(t(desc_k, lang))}</p>
</div>
""",
                unsafe_allow_html=True,
            )

    st.markdown('<div style="height: 14px;"></div>', unsafe_allow_html=True)

    # 7. Architecture & garanties scientifiques
    st.markdown(
        f"""
<div class="sci-card">
  <h3>{html.escape(t("home_arch_heading", lang))}</h3>
  <p style="margin-bottom: 6px;">{html.escape(t("home_arch_desc", lang))}</p>
  <div class="home-arch-list">
    <div class="home-arch-item">
      <div class="home-arch-item-title">{html.escape(t("home_arch_branch_doc_title", lang))}</div>
      {html.escape(t("home_arch_branch_doc", lang))}
    </div>
    <div class="home-arch-item secondary">
      <div class="home-arch-item-title">{html.escape(t("home_arch_branch_ana_title", lang))}</div>
      {html.escape(t("home_arch_branch_ana", lang))}
    </div>
    <div class="home-arch-item emerald">
      <div class="home-arch-item-title">{html.escape(t("home_arch_branch_viz_title", lang))}</div>
      {html.escape(t("home_arch_branch_viz", lang))}
    </div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )
