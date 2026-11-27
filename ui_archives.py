"""Section « Archives » (images NASA) intégrée en bas de la page Informations sur le dataset.

Fonctionnalités :
- Grille responsive de cartes-images (miniature WebP + `loading="lazy"`, titre, courte description,
  crédit « Image : NASA », tags, chargement progressif par lots).
- Bouton « Ajouter une image » ouvrant une fenêtre modale à 3 options :
  1) Importer un fichier depuis l'ordinateur (JPG, PNG, WebP, max 10 Mo) ;
  2) Coller l'URL d'une image NASA ;
  3) Rechercher dans la NASA Image and Video Library (`images-api.nasa.gov`) avec suggestions
     (`exoplanet`, `Kepler`, `TESS`, `JWST`) et archivage individuel ou par sélection multiple.
- Clic sur une image : aperçu agrandi (image pleine résolution chargée à la demande) avec titre,
  description, source, crédit NASA, lien vers la page d'origine, tags et date d'ajout.
- Modification du titre / de la description / des tags et suppression avec confirmation.
- Filtre par tag (exoplanètes, télescopes, missions, etc.).
"""
from __future__ import annotations

import html
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st

from archives_store import (
    CANONICAL_TAGS,
    NASA_IMAGES_HOME_URL,
    NASA_SUGGESTED_QUERIES,
    ArchiveError,
    add_archive_from_nasa_result,
    add_archive_from_upload,
    add_archive_from_url,
    collect_available_tags,
    delete_archive_item,
    filter_archive_items,
    format_file_size,
    get_full_image_bytes,
    get_thumbnail_data_uri,
    load_archive_items,
    normalize_tags,
    search_nasa_library,
    update_archive_item,
)
from i18n import get_lang, t

PAGE_BATCH_SIZE = 9
GRID_COLS = 3


def format_tag_label(tag: str, lang: str) -> str:
    """Retourne le libellé traduit d'un tag canonique, ou le tag personnalisé tel quel."""
    if tag == "__ALL__":
        return t("archives_filter_all", lang)
    if tag in CANONICAL_TAGS:
        return t(f"archives_tag_{tag}", lang)
    return tag


def format_added_date(iso_str: str | None, lang: str) -> str:
    """Formate une date d'ajout ISO selon la langue active."""
    if not iso_str:
        return "—"
    try:
        dt = datetime.fromisoformat(str(iso_str))
    except ValueError:
        return str(iso_str)
    if lang == "fr":
        return dt.strftime("%d/%m/%Y à %H:%M")
    return dt.strftime("%Y-%m-%d · %H:%M")


def format_archive_error(exc: ArchiveError, lang: str) -> str:
    """Traduit une erreur typée `ArchiveError` en message clair dans la langue active."""
    mapping = {
        "invalid_url": "archives_err_invalid_url",
        "unreachable_image": "archives_err_unreachable",
        "invalid_format": "archives_err_invalid_format",
        "file_too_large": "archives_err_file_too_large",
        "duplicate_image": "archives_err_duplicate",
        "api_quota": "archives_err_api_quota",
        "api_error": "archives_err_api_error",
        "io_error": "archives_err_io",
    }
    key = mapping.get(exc.code, "archives_err_generic")
    return t(key, lang, detail=exc.detail or exc.code)


def _format_origin_label(origin: str | None, lang: str) -> str:
    if origin == "nasa_api":
        return t("archives_origin_nasa_api", lang)
    if origin == "url":
        return t("archives_origin_url", lang)
    return t("archives_origin_upload", lang)


def _merge_selected_and_custom_tags(selected: list[str], custom_raw: str) -> list[str]:
    return normalize_tags(list(selected) + [custom_raw])


def _open_add_dialog(lang: str, base_dir: Path | None = None) -> None:
    """Affiche la modale « Ajouter une image » avec ses 3 onglets."""

    @st.dialog(t("archives_dialog_add_title", lang), width="large")
    def _dialog_add_body() -> None:
        tab_upload, tab_url, tab_nasa = st.tabs(
            [
                t("archives_tab_upload", lang),
                t("archives_tab_url", lang),
                t("archives_tab_nasa", lang),
            ]
        )

        # --- Option 1 : Importer un fichier depuis l'ordinateur ---
        with tab_upload:
            with st.form("archives_upload_form", border=False):
                uploaded = st.file_uploader(
                    t("archives_upload_file_label", lang),
                    type=["jpg", "jpeg", "png", "webp"],
                    help=t("archives_upload_file_help", lang),
                    key="archives_file_uploader",
                )
                u_title = st.text_input(
                    t("archives_field_title", lang),
                    placeholder=t("archives_field_title_placeholder", lang),
                )
                u_desc = st.text_area(
                    t("archives_field_desc", lang),
                    placeholder=t("archives_field_desc_placeholder", lang),
                    height=82,
                )
                uc1, uc2 = st.columns(2)
                with uc1:
                    u_source = st.text_input(
                        t("archives_field_source_url", lang),
                        placeholder=t("archives_field_source_url_placeholder", lang),
                    )
                with uc2:
                    u_credit = st.text_input(
                        t("archives_field_credit", lang),
                        value="NASA",
                        help=t("archives_field_credit_help", lang),
                    )
                ut1, ut2 = st.columns(2)
                with ut1:
                    u_tags = st.multiselect(
                        t("archives_field_tags", lang),
                        options=list(CANONICAL_TAGS),
                        default=["exoplanetes"],
                        format_func=lambda tg: format_tag_label(tg, lang),
                    )
                with ut2:
                    u_custom_tags = st.text_input(
                        t("archives_field_custom_tags", lang),
                        placeholder=t("archives_field_custom_tags_placeholder", lang),
                    )

                submitted_upload = st.form_submit_button(
                    t("archives_submit_upload", lang),
                    type="primary",
                    use_container_width=True,
                )

            if submitted_upload:
                if uploaded is None:
                    st.warning(t("archives_err_no_file", lang))
                else:
                    try:
                        raw_bytes = uploaded.getvalue()
                        entry = add_archive_from_upload(
                            raw_bytes=raw_bytes,
                            original_filename=uploaded.name,
                            title=u_title,
                            description=u_desc,
                            tags=_merge_selected_and_custom_tags(u_tags, u_custom_tags),
                            source_url=u_source,
                            credit=u_credit,
                            base_dir=base_dir,
                        )
                        st.session_state["archives_toast"] = t(
                            "archives_added_success", lang, title=entry["title"]
                        )
                        st.rerun()
                    except ArchiveError as exc:
                        st.error(format_archive_error(exc, lang))

        # --- Option 2 : Coller l'URL d'une image NASA ---
        with tab_url:
            with st.form("archives_url_form", border=False):
                img_url = st.text_input(
                    t("archives_field_image_url", lang),
                    placeholder=t("archives_field_image_url_placeholder", lang),
                )
                page_url = st.text_input(
                    t("archives_field_source_url", lang),
                    placeholder=t("archives_field_source_url_placeholder", lang),
                )
                r_title = st.text_input(
                    t("archives_field_title", lang),
                    placeholder=t("archives_field_title_placeholder", lang),
                )
                r_desc = st.text_area(
                    t("archives_field_desc", lang),
                    placeholder=t("archives_field_desc_placeholder", lang),
                    height=82,
                )
                r_credit = st.text_input(
                    t("archives_field_credit", lang),
                    value="NASA",
                    help=t("archives_field_credit_help", lang),
                )
                rt1, rt2 = st.columns(2)
                with rt1:
                    r_tags = st.multiselect(
                        t("archives_field_tags", lang),
                        options=list(CANONICAL_TAGS),
                        default=["exoplanetes"],
                        format_func=lambda tg: format_tag_label(tg, lang),
                    )
                with rt2:
                    r_custom_tags = st.text_input(
                        t("archives_field_custom_tags", lang),
                        placeholder=t("archives_field_custom_tags_placeholder", lang),
                    )

                submitted_url = st.form_submit_button(
                    t("archives_submit_url", lang),
                    type="primary",
                    use_container_width=True,
                )

            if submitted_url:
                if not img_url.strip():
                    st.warning(t("archives_err_no_url", lang))
                else:
                    try:
                        with st.spinner(t("archives_nasa_searching", lang)):
                            entry = add_archive_from_url(
                                image_url=img_url,
                                title=r_title,
                                description=r_desc,
                                tags=_merge_selected_and_custom_tags(r_tags, r_custom_tags),
                                source_url=page_url,
                                credit=r_credit,
                                base_dir=base_dir,
                            )
                        st.session_state["archives_toast"] = t(
                            "archives_added_success", lang, title=entry["title"]
                        )
                        st.rerun()
                    except ArchiveError as exc:
                        st.error(format_archive_error(exc, lang))

        # --- Option 3 : Rechercher dans la NASA Image and Video Library ---
        with tab_nasa:
            st.caption(t("archives_nasa_suggestions_label", lang))
            sugg_cols = st.columns(len(NASA_SUGGESTED_QUERIES))
            triggered_query: str | None = None
            for idx, q_sugg in enumerate(NASA_SUGGESTED_QUERIES):
                with sugg_cols[idx]:
                    if st.button(q_sugg, use_container_width=True, key=f"arch_nasa_sugg_{q_sugg}"):
                        st.session_state["archives_nasa_query_input"] = q_sugg
                        triggered_query = q_sugg

            q_col, btn_col = st.columns([3.0, 1.0])
            with q_col:
                query_val = st.text_input(
                    t("archives_nasa_search_label", lang),
                    placeholder=t("archives_nasa_search_placeholder", lang),
                    key="archives_nasa_query_input",
                )
            with btn_col:
                st.markdown('<div style="height: 28px;"></div>', unsafe_allow_html=True)
                search_clicked = st.button(
                    t("archives_nasa_search_btn", lang),
                    type="primary",
                    use_container_width=True,
                    key="arch_nasa_search_submit",
                )

            effective_query = triggered_query or (query_val.strip() if search_clicked else None)
            if effective_query:
                try:
                    with st.spinner(t("archives_nasa_searching", lang)):
                        res = search_nasa_library(effective_query, page=1, page_size=12)
                    st.session_state["archives_nasa_results"] = res
                    st.session_state.pop("archives_nasa_error", None)
                except ArchiveError as exc:
                    st.session_state["archives_nasa_error"] = format_archive_error(exc, lang)

            if st.session_state.get("archives_nasa_error"):
                st.error(st.session_state["archives_nasa_error"])

            nasa_res = st.session_state.get("archives_nasa_results")
            if isinstance(nasa_res, dict) and nasa_res.get("query"):
                items_found = nasa_res.get("items") or []
                total_hits = int(nasa_res.get("total_hits") or len(items_found))
                if not items_found:
                    st.info(t("archives_nasa_no_results", lang))
                else:
                    st.caption(
                        t(
                            "archives_nasa_results_count",
                            lang,
                            shown=len(items_found),
                            total=total_hits,
                            query=nasa_res["query"],
                        )
                    )
                    import_tags = st.multiselect(
                        t("archives_nasa_tags_for_import", lang),
                        options=list(CANONICAL_TAGS),
                        default=[],
                        format_func=lambda tg: format_tag_label(tg, lang),
                        key="arch_nasa_import_tags",
                    )

                    existing_items = load_archive_items(base_dir)
                    existing_nasa_ids = {
                        str(it.get("nasa_id") or "").strip().lower()
                        for it in existing_items
                        if it.get("nasa_id")
                    }

                    selected_results: list[dict[str, Any]] = []
                    res_cols = st.columns(2, gap="medium")
                    for idx, item in enumerate(items_found):
                        nasa_id = str(item.get("nasa_id") or "")
                        is_dup = nasa_id.lower() in existing_nasa_ids
                        with res_cols[idx % 2]:
                            thumb_esc = html.escape(str(item.get("thumb_url") or ""), quote=True)
                            title_esc = html.escape(str(item.get("title") or nasa_id))
                            desc_raw = str(item.get("description") or "")
                            desc_esc = html.escape(desc_raw[:150] + ("…" if len(desc_raw) > 150 else ""))
                            src_esc = html.escape(str(item.get("source_url") or NASA_IMAGES_HOME_URL), quote=True)
                            credit_esc = html.escape(t("archives_credit_prefix", lang, credit=item.get("credit") or "NASA"))

                            st.markdown(
                                f"""
<div class="archive-nasa-card">
  <img src="{thumb_esc}" loading="lazy" decoding="async" alt="{title_esc}" />
  <div class="archive-nasa-card-body">
    <div class="archive-nasa-card-title">{title_esc}</div>
    <div class="archive-nasa-card-desc">{desc_esc}</div>
    <div class="archive-nasa-card-foot">
      <span>{credit_esc}</span>
      <a href="{src_esc}" target="_blank" rel="noopener noreferrer">{html.escape(t("archives_nasa_open_details", lang))} ↗</a>
    </div>
  </div>
</div>
""",
                                unsafe_allow_html=True,
                            )
                            if is_dup:
                                st.caption(f"✓ {t('archives_nasa_already_archived', lang)}")
                            else:
                                a_c1, a_c2 = st.columns([1.2, 1.0])
                                with a_c1:
                                    checked = st.checkbox(
                                        t("archives_nasa_select_label", lang),
                                        key=f"arch_nasa_chk_{nasa_id}_{idx}",
                                    )
                                    if checked:
                                        selected_results.append(item)
                                with a_c2:
                                    if st.button(
                                        t("archives_nasa_archive_one", lang),
                                        use_container_width=True,
                                        key=f"arch_nasa_add_{nasa_id}_{idx}",
                                    ):
                                        try:
                                            chosen_tags = import_tags if import_tags else None
                                            saved = add_archive_from_nasa_result(
                                                item,
                                                tags=chosen_tags,
                                                base_dir=base_dir,
                                            )
                                            st.session_state["archives_toast"] = t(
                                                "archives_added_success", lang, title=saved["title"]
                                            )
                                            st.rerun()
                                        except ArchiveError as exc:
                                            st.error(format_archive_error(exc, lang))

                    if selected_results:
                        st.divider()
                        if st.button(
                            t("archives_nasa_archive_selected", lang, count=len(selected_results)),
                            type="primary",
                            use_container_width=True,
                            key="arch_nasa_bulk_add",
                        ):
                            added_n = 0
                            skipped_n = 0
                            last_err = ""
                            chosen_tags = import_tags if import_tags else None
                            for sel_item in selected_results:
                                try:
                                    add_archive_from_nasa_result(
                                        sel_item,
                                        tags=chosen_tags,
                                        base_dir=base_dir,
                                    )
                                    added_n += 1
                                except ArchiveError as exc:
                                    skipped_n += 1
                                    last_err = format_archive_error(exc, lang)
                            if added_n > 0 and skipped_n == 0:
                                st.session_state["archives_toast"] = t(
                                    "archives_nasa_bulk_done", lang, added=added_n
                                )
                                st.rerun()
                            elif added_n > 0:
                                st.session_state["archives_toast"] = t(
                                    "archives_nasa_bulk_partial",
                                    lang,
                                    added=added_n,
                                    skipped=skipped_n,
                                )
                                st.rerun()
                            else:
                                st.error(last_err or t("archives_err_generic", lang, detail=""))

    _dialog_add_body()


def _open_preview_dialog(item: dict[str, Any], lang: str, base_dir: Path | None = None) -> None:
    """Affiche l'aperçu agrandi d'une archive avec ses métadonnées complètes."""

    @st.dialog(item.get("title") or t("archives_preview_title", lang), width="large")
    def _dialog_preview_body() -> None:
        full_bytes = get_full_image_bytes(item, base_dir=base_dir)
        if full_bytes:
            st.image(full_bytes, use_container_width=True)
        else:
            st.warning(t("archives_err_unreachable", lang, detail=str(item.get("filename") or "")))

        desc = str(item.get("description") or "").strip()
        if desc:
            st.markdown(desc)
        else:
            st.caption(t("archives_preview_no_desc", lang))

        tags = item.get("tags") or []
        tags_html = "".join(
            f'<span class="archive-tag-pill">{html.escape(format_tag_label(tg, lang))}</span>'
            for tg in tags
        )
        credit_txt = t("archives_credit_prefix", lang, credit=item.get("credit") or "NASA")
        source_url = str(item.get("source_url") or NASA_IMAGES_HOME_URL)
        added_fmt = format_added_date(item.get("added_at"), lang)
        origin_lbl = _format_origin_label(item.get("origin"), lang)
        dims_txt = (
            f"{item.get('format', 'IMG')} · {item.get('width', '?')}×{item.get('height', '?')} px · "
            f"{format_file_size(item.get('size_bytes', 0))}"
        )

        st.markdown(
            f"""
<div class="archive-preview-meta">
  <div class="archive-preview-meta-row"><strong>{html.escape(t("archives_preview_credit", lang))} :</strong> {html.escape(credit_txt)}</div>
  <div class="archive-preview-meta-row"><strong>{html.escape(t("archives_preview_origin", lang))} :</strong> {html.escape(origin_lbl)}</div>
  <div class="archive-preview-meta-row"><strong>{html.escape(t("archives_preview_added_at", lang))} :</strong> {html.escape(added_fmt)}</div>
  <div class="archive-preview-meta-row"><strong>{html.escape(t("archives_preview_dimensions", lang))} :</strong> {html.escape(dims_txt)}</div>
  <div class="archive-preview-meta-row"><strong>{html.escape(t("archives_preview_source", lang))} :</strong> <a href="{html.escape(source_url, quote=True)}" target="_blank" rel="noopener noreferrer">{html.escape(source_url)}</a></div>
  {f'<div class="archive-tag-list" style="margin-top:8px;">{tags_html}</div>' if tags_html else ''}
</div>
""",
            unsafe_allow_html=True,
        )

        b1, b2, b3, b4 = st.columns([1.4, 1.2, 0.9, 0.9])
        with b1:
            st.link_button(
                t("archives_preview_open_source", lang),
                source_url,
                type="primary",
                use_container_width=True,
            )
        with b2:
            if full_bytes:
                st.download_button(
                    t("archives_preview_download", lang),
                    data=full_bytes,
                    file_name=str(item.get("filename") or "nasa_archive.jpg"),
                    mime=str(item.get("mime_type") or "image/jpeg"),
                    use_container_width=True,
                    key=f"arch_prev_dl_{item['id']}",
                )
        with b3:
            if st.button(
                t("archives_btn_edit", lang),
                icon=":material/edit:",
                use_container_width=True,
                key=f"arch_prev_edit_{item['id']}",
            ):
                st.session_state["archives_pending_action"] = ("edit", item["id"])
                st.rerun()
        with b4:
            if st.button(
                t("archives_btn_delete", lang),
                icon=":material/delete:",
                use_container_width=True,
                key=f"arch_prev_del_{item['id']}",
            ):
                st.session_state["archives_pending_action"] = ("delete", item["id"])
                st.rerun()

    _dialog_preview_body()


def _open_edit_dialog(item: dict[str, Any], lang: str, base_dir: Path | None = None) -> None:
    """Affiche la modale de modification du titre, de la description et des tags."""

    @st.dialog(t("archives_edit_title", lang))
    def _dialog_edit_body() -> None:
        current_tags = list(item.get("tags") or [])
        preset_default = [tg for tg in current_tags if tg in CANONICAL_TAGS]
        custom_default = ", ".join(tg for tg in current_tags if tg not in CANONICAL_TAGS)

        with st.form(f"archives_edit_form_{item['id']}", border=False):
            new_title = st.text_input(
                t("archives_field_title", lang),
                value=str(item.get("title") or ""),
            )
            new_desc = st.text_area(
                t("archives_field_desc", lang),
                value=str(item.get("description") or ""),
                height=110,
            )
            new_preset_tags = st.multiselect(
                t("archives_field_tags", lang),
                options=list(CANONICAL_TAGS),
                default=preset_default,
                format_func=lambda tg: format_tag_label(tg, lang),
            )
            new_custom_tags = st.text_input(
                t("archives_field_custom_tags", lang),
                value=custom_default,
                placeholder=t("archives_field_custom_tags_placeholder", lang),
            )
            new_credit = st.text_input(
                t("archives_field_credit", lang),
                value=str(item.get("credit") or "NASA"),
                help=t("archives_field_credit_help", lang),
            )
            new_source = st.text_input(
                t("archives_field_source_url", lang),
                value=str(item.get("source_url") or NASA_IMAGES_HOME_URL),
            )

            c_save, c_cancel = st.columns(2)
            save_clicked = c_save.form_submit_button(
                t("archives_edit_save", lang),
                type="primary",
                use_container_width=True,
            )
            cancel_clicked = c_cancel.form_submit_button(
                t("archives_edit_cancel", lang),
                use_container_width=True,
            )

        if cancel_clicked:
            st.rerun()

        if save_clicked:
            try:
                update_archive_item(
                    item["id"],
                    title=new_title,
                    description=new_desc,
                    tags=_merge_selected_and_custom_tags(new_preset_tags, new_custom_tags),
                    credit=new_credit,
                    source_url=new_source,
                    base_dir=base_dir,
                )
                st.session_state["archives_toast"] = t("archives_edit_saved", lang)
                st.rerun()
            except ArchiveError as exc:
                st.error(format_archive_error(exc, lang))

    _dialog_edit_body()


def _open_delete_dialog(item: dict[str, Any], lang: str, base_dir: Path | None = None) -> None:
    """Affiche la modale de confirmation avant suppression définitive."""

    @st.dialog(t("archives_delete_title", lang))
    def _dialog_delete_body() -> None:
        thumb_uri = get_thumbnail_data_uri(item, base_dir=base_dir)
        if thumb_uri:
            st.markdown(
                f'<div class="archive-thumb-wrap" style="border-radius:10px;margin-bottom:12px;">'
                f'<img src="{thumb_uri}" loading="lazy" decoding="async" class="archive-thumb" '
                f'alt="{html.escape(str(item.get("title") or ""))}" /></div>',
                unsafe_allow_html=True,
            )
        st.warning(t("archives_delete_confirm_msg", lang, title=str(item.get("title") or "")))
        c_cancel, c_confirm = st.columns(2)
        with c_cancel:
            if st.button(
                t("archives_delete_cancel_btn", lang),
                use_container_width=True,
                key=f"arch_del_cancel_{item['id']}",
            ):
                st.rerun()
        with c_confirm:
            if st.button(
                t("archives_delete_confirm_btn", lang),
                type="primary",
                use_container_width=True,
                key=f"arch_del_confirm_{item['id']}",
            ):
                delete_archive_item(item["id"], base_dir=base_dir)
                st.session_state["archives_toast"] = t("archives_delete_done", lang)
                st.rerun()

    _dialog_delete_body()


def _render_archive_card(item: dict[str, Any], lang: str, base_dir: Path | None = None) -> str | None:
    """Affiche une carte-image de la grille Archives et retourne l'action cliquée éventuelle."""
    thumb_uri = get_thumbnail_data_uri(item, base_dir=base_dir)
    title = str(item.get("title") or "NASA Image")
    desc = str(item.get("description") or "").strip()
    credit = t("archives_credit_prefix", lang, credit=item.get("credit") or "NASA")
    source_url = str(item.get("source_url") or NASA_IMAGES_HOME_URL)
    tags = item.get("tags") or []

    tags_html = "".join(
        f'<span class="archive-tag-pill">{html.escape(format_tag_label(tg, lang))}</span>'
        for tg in tags[:4]
    )
    img_html = (
        f'<img src="{thumb_uri}" loading="lazy" decoding="async" class="archive-thumb" '
        f'alt="{html.escape(title)}" />'
        if thumb_uri
        else ""
    )

    st.markdown(
        f"""
<div class="archive-card">
  <div class="archive-thumb-wrap">{img_html}</div>
  <div class="archive-card-body">
    <div class="archive-card-title">{html.escape(title)}</div>
    <div class="archive-card-desc">{html.escape(desc) if desc else "&nbsp;"}</div>
    <div class="archive-tag-list">{tags_html}</div>
    <div class="archive-card-credit">
      <span>{html.escape(credit)}</span>
      <a href="{html.escape(source_url, quote=True)}" target="_blank" rel="noopener noreferrer">NASA ↗</a>
    </div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    b_prev, b_edit, b_del = st.columns([2.0, 0.9, 0.9], gap="small")
    action: str | None = None
    with b_prev:
        if st.button(
            t("archives_btn_preview", lang),
            icon=":material/zoom_in:",
            use_container_width=True,
            key=f"arch_card_prev_{item['id']}",
        ):
            action = "preview"
    with b_edit:
        if st.button(
            "",
            icon=":material/edit:",
            help=t("archives_btn_edit", lang),
            use_container_width=True,
            key=f"arch_card_edit_{item['id']}",
        ):
            action = "edit"
    with b_del:
        if st.button(
            "",
            icon=":material/delete:",
            help=t("archives_btn_delete", lang),
            use_container_width=True,
            key=f"arch_card_del_{item['id']}",
        ):
            action = "delete"
    return action


@st.fragment
def render_archives_section(base_dir: Path | None = None) -> None:
    """Rend la section « Archives » (images NASA) avec le style des autres sections de la page."""
    lang = get_lang()

    toast_msg = st.session_state.pop("archives_toast", None)
    if toast_msg:
        st.toast(toast_msg)

    items = load_archive_items(base_dir)

    # En-tête de section + bouton « Ajouter une image »
    h_left, h_right = st.columns([3.0, 1.15], gap="medium")
    with h_left:
        st.subheader(t("archives_heading", lang))
        st.caption(t("archives_subtitle", lang))
    with h_right:
        st.markdown('<div style="height: 22px;"></div>', unsafe_allow_html=True)
        add_clicked = st.button(
            t("archives_add_btn", lang),
            type="primary",
            icon=":material/add_photo_alternate:",
            use_container_width=True,
            key="btn_archives_open_add",
        )

    # Badge compteur + note stockage dédié
    st.markdown(
        f'<div class="sci-badges" style="margin-bottom: 12px;">'
        f'<span class="sci-badge">{html.escape(t("archives_count_badge", lang, count=len(items)))}</span>'
        f'<span class="sci-badge secondary">{html.escape(t("archives_credit_prefix", lang, credit="NASA"))}</span>'
        f"</div>",
        unsafe_allow_html=True,
    )

    # Gestion d'une action différée déclenchée depuis la modale d'aperçu
    dialog_opened = False
    pending = st.session_state.pop("archives_pending_action", None)
    if pending:
        act_kind, act_id = pending
        target_item = next((it for it in items if it.get("id") == act_id), None)
        if target_item is not None:
            if act_kind == "edit":
                _open_edit_dialog(target_item, lang, base_dir=base_dir)
                dialog_opened = True
            elif act_kind == "delete":
                _open_delete_dialog(target_item, lang, base_dir=base_dir)
                dialog_opened = True

    if add_clicked and not dialog_opened:
        _open_add_dialog(lang, base_dir=base_dir)
        dialog_opened = True

    # Filtre par tag
    available_tags = collect_available_tags(items)
    tag_options = ["__ALL__"] + available_tags
    if st.session_state.get("archives_tag_pills") not in tag_options:
        st.session_state["archives_tag_pills"] = "__ALL__"

    def _tag_pill_label(tag_key: str) -> str:
        lbl = format_tag_label(tag_key, lang)
        if tag_key == "__ALL__":
            return f"{lbl} ({len(items)})"
        cnt = len(filter_archive_items(items, tag_key))
        return f"{lbl} ({cnt})" if cnt > 0 else lbl

    selected_tag = st.pills(
        t("archives_filter_label", lang),
        options=tag_options,
        format_func=_tag_pill_label,
        selection_mode="single",
        key="archives_tag_pills",
    )
    active_tag = selected_tag or "__ALL__"

    filtered_items = filter_archive_items(items, active_tag)

    # État vide ou grille responsive de cartes-images
    if not items:
        st.markdown(
            f"""
<div class="archive-empty-card">
  <h4>{html.escape(t("archives_empty_title", lang))}</h4>
  <p>{html.escape(t("archives_empty_desc", lang))}</p>
</div>
""",
            unsafe_allow_html=True,
        )
        ec1, ec2, ec3 = st.columns([1.2, 1.6, 1.2])
        with ec2:
            if st.button(
                t("archives_empty_cta", lang),
                type="primary",
                icon=":material/add_photo_alternate:",
                use_container_width=True,
                key="btn_archives_empty_add",
            ) and not dialog_opened:
                _open_add_dialog(lang, base_dir=base_dir)
                dialog_opened = True
    elif not filtered_items:
        st.info(t("archives_empty_filtered", lang))
    else:
        if "archives_visible_count" not in st.session_state:
            st.session_state["archives_visible_count"] = PAGE_BATCH_SIZE
        visible_n = int(st.session_state["archives_visible_count"])
        shown_items = filtered_items[:visible_n]

        clicked_action: tuple[str, dict[str, Any]] | None = None
        for row_start in range(0, len(shown_items), GRID_COLS):
            row_slice = shown_items[row_start : row_start + GRID_COLS]
            cols = st.columns(GRID_COLS, gap="medium")
            for col, item in zip(cols, row_slice):
                with col:
                    act = _render_archive_card(item, lang, base_dir=base_dir)
                    if act and clicked_action is None:
                        clicked_action = (act, item)

        remaining = len(filtered_items) - len(shown_items)
        if remaining > 0:
            lm1, lm2, lm3 = st.columns([1.3, 1.4, 1.3])
            with lm2:
                if st.button(
                    t("archives_load_more", lang, remaining=remaining),
                    use_container_width=True,
                    key="btn_archives_load_more",
                ):
                    st.session_state["archives_visible_count"] = visible_n + PAGE_BATCH_SIZE
                    st.rerun()

        if clicked_action is not None and not dialog_opened:
            act_kind, act_item = clicked_action
            if act_kind == "preview":
                _open_preview_dialog(act_item, lang, base_dir=base_dir)
            elif act_kind == "edit":
                _open_edit_dialog(act_item, lang, base_dir=base_dir)
            elif act_kind == "delete":
                _open_delete_dialog(act_item, lang, base_dir=base_dir)

    st.caption(t("archives_storage_caption", lang))
