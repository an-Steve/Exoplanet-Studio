"""Barre d'actions complète sous chaque réponse de l'assistant IA.

Inclut :
- Écouter / Arrêter (Web Speech API, pause/reprise, état actif, Arrêter désactivé hors lecture)
- Copier (Markdown propre + sources + descriptions de schémas sans code Mermaid ; Maj+clic = inclut la question ; repli execCommand)
- Partager (Web Share API natif sur mobile + menu de repli Copier le lien / E-mail / WhatsApp / X / LinkedIn)
- Régénérer (remplacement en place de la réponse avec l'animation d'attente habituelle)
- J'aime / Je n'aime pas (retour anonyme backend + panneau optionnel « Qu'est-ce qui n'allait pas ? »)
- Exporter (Markdown .md + PDF structuré Texte -> Image -> Schéma en image -> Sources nettoyé par DOMPurify)
- Menu responsive « ⋯ Plus » sur mobile + toasts accessibles (aria-live="polite") + navigation clavier flèches G/D.
"""
from __future__ import annotations

import hashlib
import html
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from theme import get_tokens
from ui_visuals import (
    build_grounded_schema_description,
    parse_4_sections,
    split_visual_segments,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
SHARED_STORE_PATH = DATA_DIR / "shared_responses.json"
FEEDBACK_STORE_PATH = DATA_DIR / "feedback_log.json"

NEGATIVE_FEEDBACK_REASONS_FR: list[tuple[str, str]] = [
    ("incorrect", "Réponse incorrecte"),
    ("off_topic", "Hors sujet"),
    ("missing_visual", "Schéma ou image manquant"),
    ("bad_source", "Source inadaptée"),
    ("other", "Autre"),
]

NEGATIVE_FEEDBACK_REASONS_EN: list[tuple[str, str]] = [
    ("incorrect", "Incorrect answer"),
    ("off_topic", "Off topic"),
    ("missing_visual", "Missing diagram or image"),
    ("bad_source", "Unsuitable source"),
    ("other", "Other"),
]


def compute_response_key(question: str, body_text: str) -> str:
    """Calcule un identifiant anonyme court (12 hex) pour une réponse donnée, sans données personnelles."""
    h = hashlib.sha256(f"{(question or '').strip()}||{(body_text or '').strip()[:600]}".encode("utf-8")).hexdigest()
    return h[:12]


def _strip_meta_and_html_for_markdown(text: str) -> str:
    """Nettoie les balises HTML, marqueurs internes, blocs suggestions et mentions Question/Réponse."""
    if not text:
        return ""
    cleaned = str(text)
    cleaned = re.sub(r"```suggestions\s*[\s\S]*?```", "", cleaned, flags=re.I)
    cleaned = re.sub(r'\{\s*"suggestions"\s*:\s*\[[\s\S]*?\]\s*\}', "", cleaned, flags=re.I)
    cleaned = re.sub(r"\[\[\s*.*?\s*\]\]", "", cleaned, flags=re.S)
    cleaned = re.sub(r"<!--\s*AI_(?:IMAGE_SLOT|SCHEMA_START|SOURCES_START)\s*-->", "", cleaned)
    cleaned = re.sub(r"(?im)^\s*(?:Question|R[eé]ponse|Answer)\s*:\s*", "", cleaned)
    # Remplacer quelques balises HTML simples par leur équivalent Markdown puis retirer le reste
    cleaned = re.sub(r"</?(?:strong|b)\b[^>]*>", "**", cleaned, flags=re.I)
    cleaned = re.sub(r"</?(?:em|i)\b[^>]*>", "*", cleaned, flags=re.I)
    cleaned = re.sub(r"<br\s*/?>", "\n", cleaned, flags=re.I)
    cleaned = re.sub(r"<[^>]+>", "", cleaned)
    cleaned = html.unescape(cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def _describe_visual_segments_for_markdown(
    schema_md: str,
    *,
    diagram_info: dict[str, Any] | None = None,
    lang: str = "fr",
) -> list[dict[str, str]]:
    """Transforme les blocs visuels (Mermaid/Chart/Schema + schéma web) en résumés textuels (description + source),
    sans jamais inclure de code Mermaid brut."""
    entries: list[dict[str, str]] = []
    if diagram_info and isinstance(diagram_info, dict):
        cap = str(diagram_info.get("caption") or "").strip()
        desc = str(diagram_info.get("description") or "").strip()
        if not desc:
            desc = build_grounded_schema_description(
                str(diagram_info.get("caption") or diagram_info.get("svg") or ""),
                schema_kind="svg" if diagram_info.get("svg") else "url",
                legend=cap,
                extra_elements=diagram_info.get("elements") or [],
                lang=lang,
            )
        src_name = str(diagram_info.get("source_name") or "").strip()
        src_url = str(diagram_info.get("source_url") or "").strip()
        is_ai = bool(diagram_info.get("is_ai_generated"))
        source_txt = (
            ("AI-generated diagram" if lang == "en" else "Schéma généré par l'IA")
            if is_ai
            else (f"{src_name} ({src_url})" if src_name and src_url else (src_name or src_url))
        )
        entries.append({"legend": cap, "description": desc, "source": source_txt})

    segs = split_visual_segments(schema_md or "")
    for seg in segs:
        kind = seg.get("kind")
        if kind == "mermaid":
            src_code = str(seg.get("source") or "")
            desc = build_grounded_schema_description(src_code, schema_kind="mermaid", lang=lang)
            entries.append(
                {
                    "legend": "Diagram" if lang == "en" else "Schéma",
                    "description": desc,
                    "source": "AI-generated diagram" if lang == "en" else "Schéma généré par l'IA",
                }
            )
        elif kind == "chart":
            spec = seg.get("spec")
            if isinstance(spec, dict):
                title = str(spec.get("title") or ("Chart" if lang == "en" else "Graphique")).strip()
                desc = build_grounded_schema_description("", schema_kind="chart", legend=title, spec=spec, lang=lang)
                src_txt = str(spec.get("source") or ("AI-generated chart" if lang == "en" else "Schéma généré par l'IA")).strip()
                entries.append({"legend": title, "description": desc, "source": src_txt})
        elif kind == "schema":
            obj = seg.get("schema_obj")
            if isinstance(obj, dict):
                cap = str(obj.get("legende") or ("Diagram" if lang == "en" else "Schéma")).strip()
                desc = str(obj.get("description") or "").strip() or build_grounded_schema_description(
                    str(obj.get("schema") or ""),
                    schema_kind=str(obj.get("schema_kind") or "mermaid"),
                    legend=cap,
                    lang=lang,
                )
                src_txt = str(obj.get("source") or ("AI-generated diagram" if lang == "en" else "Schéma généré par l'IA")).strip()
                entries.append({"legend": cap, "description": desc, "source": src_txt})
    return entries


def build_clean_markdown_export(
    body_text: str,
    *,
    question: str = "",
    include_question: bool = False,
    extra_sources: list[dict[str, Any]] | None = None,
    image_info: dict[str, Any] | None = None,
    diagram_info: dict[str, Any] | None = None,
    lang: str = "fr",
) -> str:
    """Produit le Markdown propre prêt pour Copier / Partager / Exporter en .md :
    - Sans balises HTML, sans code Mermaid, sans « Question : » / « Réponse : ».
    - Schémas inclus via leur description et leur source.
    - Liste des sources numérotées avec leurs liens à la suite.
    """
    parsed = parse_4_sections(body_text or "")
    main_prose = _strip_meta_and_html_for_markdown(parsed["text"] if parsed["structured"] else body_text)
    # Si non structuré, retirer tout bloc mermaid/chart/schema brut du texte principal
    if not parsed["structured"]:
        main_prose = re.sub(r"```(?:mermaid|chart|schema)\b[\s\S]*?```", "", main_prose, flags=re.I)
        main_prose = re.sub(r"\n{3,}", "\n\n", main_prose).strip()

    parts: list[str] = []
    q_clean = re.sub(r"\s+", " ", str(question or "")).strip()
    if include_question and q_clean:
        parts.append(f"# {q_clean}")

    if main_prose:
        parts.append(main_prose)

    # Illustration (légende + crédit si présente)
    if image_info and isinstance(image_info, dict) and image_info.get("caption"):
        img_cap = str(image_info.get("caption") or "").strip()
        img_src = str(image_info.get("source_name") or "").strip()
        img_url = str(image_info.get("source_url") or "").strip()
        credit = f"{img_src} ({img_url})" if img_src and img_url else (img_src or img_url)
        img_lbl = "Illustration" if lang == "en" else "Illustration"
        line = f"**{img_lbl} :** {img_cap}" + (f" — *Source : {credit}*" if credit else "")
        parts.append(line)

    # Schémas : description + source (jamais le code Mermaid brut)
    schema_src_md = parsed["schema"] if parsed["structured"] else (body_text or "")
    schema_entries = _describe_visual_segments_for_markdown(schema_src_md, diagram_info=diagram_info, lang=lang)
    if schema_entries:
        sec_title = "## Diagrams" if lang == "en" else "## Schémas"
        sch_lines = [sec_title]
        for idx_e, entry in enumerate(schema_entries, start=1):
            leg = entry.get("legend") or (("Diagram" if lang == "en" else "Schéma") + f" {idx_e}")
            desc = entry.get("description") or ""
            src = entry.get("source") or ""
            block = f"- **{leg}** — {desc}".strip(" —")
            if src:
                block += f"\n  *Source : {src}*"
            sch_lines.append(block)
        parts.append("\n".join(sch_lines))

    # Sources numérotées avec liens
    sources_list: list[dict[str, Any]] = list(parsed.get("sources") or [])
    seen_urls = {str(s.get("url") or "").strip().lower() for s in sources_list if s.get("url")}
    for extra in (extra_sources or []):
        url = str(extra.get("url") or "").strip()
        lbl = str(extra.get("label") or "").strip()
        if lbl and (not url or url.lower() not in seen_urls):
            sources_list.append({"num": len(sources_list) + 1, "label": lbl, "url": url})
            if url:
                seen_urls.add(url.lower())

    if sources_list:
        src_lines = ["## Sources"]
        for idx_s, src in enumerate(sources_list, start=1):
            num = src.get("num") or idx_s
            lbl = str(src.get("label") or "").strip()
            url = str(src.get("url") or "").strip()
            if url.startswith(("http://", "https://")):
                src_lines.append(f"[{num}] [{lbl}]({url})")
            elif lbl:
                src_lines.append(f"[{num}] {lbl}")
        parts.append("\n".join(src_lines))

    return "\n\n".join(p for p in parts if p.strip()).strip()


def save_shared_response(
    question: str,
    clean_markdown: str,
    *,
    lang: str = "fr",
    store_path: Path | None = None,
) -> str:
    """Enregistre uniquement la réponse sélectionnée (zéro donnée privée, zéro thread_id) et retourne un ID public court."""
    path = store_path or SHARED_STORE_PATH
    share_id = compute_response_key(question, clean_markdown)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        store: dict[str, Any] = {}
        if path.exists():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    store = raw
            except Exception:  # noqa: BLE001
                store = {}
        store[share_id] = {
            "id": share_id,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "question": re.sub(r"\s+", " ", str(question or "")).strip()[:240],
            "markdown": str(clean_markdown or "").strip(),
            "lang": lang if lang in ("fr", "en", "ta") else "fr",
        }
        # Borner la taille du fichier local aux 200 derniers partages explicites
        if len(store) > 200:
            keys_keep = list(store.keys())[-200:]
            store = {k: store[k] for k in keys_keep}
        path.write_text(json.dumps(store, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    return share_id


def load_shared_response(share_id: str, *, store_path: Path | None = None) -> dict[str, Any] | None:
    """Charge une réponse partagée par son ID anonyme (sans exposer l'historique privé)."""
    sid = re.sub(r"[^a-f0-9]", "", str(share_id or "").lower())
    if not sid:
        return None
    path = store_path or SHARED_STORE_PATH
    if not path.exists():
        return None
    try:
        store = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(store, dict) and sid in store and isinstance(store[sid], dict):
            return store[sid]
    except Exception:  # noqa: BLE001
        return None
    return None


def save_feedback(
    response_key: str,
    rating: str,
    *,
    reason: str = "",
    comment: str = "",
    topic: str = "",
    store_path: Path | None = None,
) -> dict[str, Any]:
    """Enregistre un retour J'aime / Je n'aime pas de manière anonyme (sans données personnelles ni thread_id)."""
    clean_rating = rating if rating in ("up", "down", "none") else "none"
    clean_key = re.sub(r"[^a-zA-Z0-9_-]", "", str(response_key or ""))[:32] or "unknown"
    record = {
        "response_key": clean_key,
        "rating": clean_rating,
        "reason": str(reason or "").strip()[:80],
        "comment": str(comment or "").strip()[:400],
        "topic": re.sub(r"\s+", " ", str(topic or "")).strip()[:120],
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    path = store_path or FEEDBACK_STORE_PATH
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        store: dict[str, Any] = {}
        if path.exists():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    store = raw
            except Exception:  # noqa: BLE001
                store = {}
        store[clean_key] = record
        path.write_text(json.dumps(store, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    return record


def _markdown_inline_to_safe_html(md_text: str) -> str:
    """Convertit un texte Markdown simple en HTML échappé sûr (paragraphes, listes, gras, liens) avant DOMPurify."""
    if not md_text:
        return ""
    lines = md_text.splitlines()
    out: list[str] = []
    in_ul = False

    def _fmt_inline(line: str) -> str:
        esc = html.escape(line)
        # Liens [label](https://...)
        esc = re.sub(
            r"\[([^\]]+)\]\((https?://[^)\s]+)\)",
            r'<a href="\2" target="_blank" rel="noopener noreferrer">\1</a>',
            esc,
        )
        esc = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", esc)
        esc = re.sub(r"`([^`]+)`", r"<code>\1</code>", esc)
        return esc

    for raw in lines:
        s = raw.strip()
        if not s:
            if in_ul:
                out.append("</ul>")
                in_ul = False
            continue
        m_h = re.match(r"^(#{1,4})\s+(.+)$", s)
        if m_h:
            if in_ul:
                out.append("</ul>")
                in_ul = False
            lvl = min(4, len(m_h.group(1)) + 1)
            out.append(f"<h{lvl}>{_fmt_inline(m_h.group(2))}</h{lvl}>")
        elif re.match(r"^[-*•]\s+", s):
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            item_txt = re.sub(r"^[-*•]\s+", "", s)
            out.append(f"<li>{_fmt_inline(item_txt)}</li>")
        else:
            if in_ul:
                out.append("</ul>")
                in_ul = False
            out.append(f"<p>{_fmt_inline(s)}</p>")
    if in_ul:
        out.append("</ul>")
    return "\n".join(out)


def build_pdf_export_sections(
    body_text: str,
    *,
    question: str = "",
    image_info: dict[str, Any] | None = None,
    diagram_info: dict[str, Any] | None = None,
    lang: str = "fr",
) -> dict[str, Any]:
    """Prépare les données structurées pour l'export PDF dans l'ordre strict : Texte -> Image -> Schéma -> Sources."""
    parsed = parse_4_sections(body_text or "")
    prose_md = _strip_meta_and_html_for_markdown(parsed["text"] if parsed["structured"] else body_text)
    if not parsed["structured"]:
        prose_md = re.sub(r"```(?:mermaid|chart|schema)\b[\s\S]*?```", "", prose_md, flags=re.I).strip()

    schema_src_md = parsed["schema"] if parsed["structured"] else (body_text or "")
    schema_entries = _describe_visual_segments_for_markdown(schema_src_md, diagram_info=diagram_info, lang=lang)

    img_payload: dict[str, str] | None = None
    if image_info and isinstance(image_info, dict) and image_info.get("image_url"):
        img_payload = {
            "url": str(image_info.get("image_url") or ""),
            "caption": str(image_info.get("caption") or ""),
            "source_name": str(image_info.get("source_name") or ""),
            "source_url": str(image_info.get("source_url") or ""),
        }

    diag_img_url = ""
    diag_svg = ""
    if diagram_info and isinstance(diagram_info, dict):
        diag_img_url = str(diagram_info.get("image_url") or "")
        diag_svg = str(diagram_info.get("svg") or "")

    return {
        "title": re.sub(r"\s+", " ", str(question or ("Réponse Assistant IA" if lang != "en" else "AI Assistant Answer"))).strip(),
        "text_html": _markdown_inline_to_safe_html(prose_md),
        "image": img_payload,
        "diagram_image_url": diag_img_url,
        "diagram_svg": diag_svg,
        "schemas": schema_entries,
        "sources": parsed.get("sources") or [],
    }


def _slugify_filename(text: str, default: str = "reponse-assistant") -> str:
    raw = re.sub(r"[^\w\s-]", "", (text or "").lower(), flags=re.UNICODE).strip()
    slug = re.sub(r"[\s_-]+", "-", raw).strip("-")[:48]
    return slug or default


def build_response_action_bar_html(
    *,
    msg_idx: int,
    question: str,
    body_text: str,
    spoken_text: str,
    speech_lang: str,
    theme: str = "dark",
    lang: str = "fr",
    share_id: str = "",
    initial_feedback: dict[str, Any] | None = None,
    image_info: dict[str, Any] | None = None,
    diagram_info: dict[str, Any] | None = None,
    extra_sources: list[dict[str, Any]] | None = None,
    regen_trigger_id: str = "",
    feedback_bridge_key: str = "",
    audio_labels: dict[str, str] | None = None,
) -> str:
    """Construit le composant autonome HTML/CSS/JS de la barre d'actions sous chaque réponse.

    - Zéro `innerHTML` non nettoyé : construction 100 % DOM (`createElement`, `createElementNS`, `textContent`).
    - Couleurs exclusivement via variables CSS (`--act-*`) alimentées par les tokens du thème actif (clair & sombre).
    - Respecte `prefers-reduced-motion`, `role="toolbar"`, navigation clavier flèches gauche/droite, toasts `aria-live="polite"`.
    """
    tk = get_tokens(theme)
    is_dark = theme != "light"
    is_en = lang == "en"

    clean_md = build_clean_markdown_export(
        body_text,
        question=question,
        include_question=False,
        extra_sources=extra_sources,
        image_info=image_info,
        diagram_info=diagram_info,
        lang=lang,
    )
    clean_md_with_q = build_clean_markdown_export(
        body_text,
        question=question,
        include_question=True,
        extra_sources=extra_sources,
        image_info=image_info,
        diagram_info=diagram_info,
        lang=lang,
    )
    pdf_sections = build_pdf_export_sections(
        body_text,
        question=question,
        image_info=image_info,
        diagram_info=diagram_info,
        lang=lang,
    )
    response_key = share_id or compute_response_key(question, clean_md)
    filename_slug = _slugify_filename(question)

    a_lbl = audio_labels or {}
    labels = {
        "toolbarAria": "Response actions" if is_en else "Actions sur la réponse",
        "listen": a_lbl.get("listen") or ("Listen" if is_en else "Écouter"),
        "pause": a_lbl.get("pause") or "Pause",
        "resume": a_lbl.get("resume") or ("Resume" if is_en else "Reprendre"),
        "playing": a_lbl.get("playing") or ("Reading..." if is_en else "Lecture..."),
        "unsupported": a_lbl.get("unsupported") or ("Speech unavailable" if is_en else "Synthèse vocale indisponible"),
        "stop": a_lbl.get("stop") or ("Stop" if is_en else "Arrêter"),
        "copy": "Copy" if is_en else "Copier",
        "copyTitle": (
            "Copy clean Markdown (Shift+click to include question)"
            if is_en
            else "Copier en Markdown propre (Maj+clic pour inclure la question)"
        ),
        "copied": "Copied ✓" if is_en else "Copié ✓",
        "copyWithQuestion": "Copy with question" if is_en else "Copier avec la question",
        "share": "Share" if is_en else "Partager",
        "shareLink": "Copy link" if is_en else "Copier le lien",
        "shareEmail": "Email" if is_en else "E-mail",
        "shareWhatsapp": "WhatsApp",
        "shareX": "X",
        "shareLinkedin": "LinkedIn",
        "regenerate": "Regenerate" if is_en else "Régénérer",
        "regenerateTitle": "Regenerate answer for the same question" if is_en else "Régénérer la réponse à la même question",
        "like": "Like" if is_en else "J'aime",
        "dislike": "Dislike" if is_en else "Je n'aime pas",
        "export": "Export" if is_en else "Exporter",
        "exportPdf": "Download as PDF" if is_en else "Télécharger en PDF",
        "exportMd": "Download as Markdown" if is_en else "Télécharger en Markdown",
        "more": "More" if is_en else "Plus",
        "feedbackHeading": "What went wrong?" if is_en else "Qu'est-ce qui n'allait pas ?",
        "feedbackPlaceholder": "Optional details..." if is_en else "Précision optionnelle...",
        "feedbackSend": "Send" if is_en else "Envoyer",
        "feedbackCancel": "Cancel" if is_en else "Annuler",
        "toastCopied": "Copied to clipboard" if is_en else "Copié dans le presse-papiers",
        "toastCopiedQ": "Question and answer copied" if is_en else "Question et réponse copiées",
        "toastCopyErr": "Unable to copy automatically." if is_en else "Impossible de copier automatiquement.",
        "toastLinkCopied": "Link copied" if is_en else "Lien copié",
        "toastFeedback": "Thank you for your feedback" if is_en else "Merci pour votre retour",
        "toastRegen": "Regenerating answer..." if is_en else "Régénération en cours…",
        "toastMdDone": "Markdown downloaded" if is_en else "Markdown téléchargé",
        "toastPdfDone": "PDF export ready" if is_en else "Export PDF prêt",
        "pdfSecImage": "Illustration" if is_en else "Illustration",
        "pdfSecSchema": "Diagrams" if is_en else "Schémas",
        "pdfSecSources": "Sources",
    }

    reasons = NEGATIVE_FEEDBACK_REASONS_EN if is_en else NEGATIVE_FEEDBACK_REASONS_FR
    cfg = {
        "msgIdx": int(msg_idx),
        "responseKey": response_key,
        "shareId": share_id or response_key,
        "question": question or "",
        "spoken": spoken_text or "",
        "speechLang": speech_lang or "fr-FR",
        "cleanMd": clean_md,
        "cleanMdWithQ": clean_md_with_q,
        "pdfSections": pdf_sections,
        "filenameSlug": filename_slug,
        "regenTriggerId": regen_trigger_id,
        "feedbackBridgeKey": feedback_bridge_key,
        "initialFeedback": initial_feedback or {},
        "reasons": [{"id": rid, "label": rlbl} for rid, rlbl in reasons],
        "labels": labels,
        "isDark": is_dark,
    }
    cfg_json = json.dumps(cfg, ensure_ascii=False).replace("</", "<\\/")

    success_fg = "#34d399" if is_dark else "#047857"
    success_bg = tk.get("hz_fill", "rgba(16, 185, 129, 0.14)")
    success_bd = tk.get("hz_line", "rgba(16, 185, 129, 0.50)")
    danger_fg = "#f87171" if is_dark else "#b91c1c"
    danger_bg = "rgba(239, 68, 68, 0.14)" if is_dark else "rgba(220, 38, 38, 0.10)"
    danger_bd = "rgba(248, 113, 113, 0.45)" if is_dark else "rgba(220, 38, 38, 0.36)"

    return f"""<!DOCTYPE html>
<html lang="{html.escape(lang)}">
<head>
<meta charset="utf-8" />
<script src="https://cdn.jsdelivr.net/npm/dompurify@3.1.6/dist/purify.min.js"></script>
<style>
  :root {{
    --act-bg: {tk["bg_card_elevated"]};
    --act-surface: {tk["bg_card"]};
    --act-hover: {tk["bg_hover"]};
    --act-border: {tk["border"]};
    --act-text: {tk["text_primary"]};
    --act-secondary: {tk["text_secondary"]};
    --act-muted: {tk["text_muted"]};
    --act-accent: {tk["accent"]};
    --act-accent-soft: {tk["accent_soft"]};
    --act-accent-border: {tk["accent_border"]};
    --act-accent-text: {tk["accent_text"]};
    --act-success: {success_fg};
    --act-success-soft: {success_bg};
    --act-success-border: {success_bd};
    --act-danger: {danger_fg};
    --act-danger-soft: {danger_bg};
    --act-danger-border: {danger_bd};
    --act-shadow: {tk["shadow_md"]};
    --act-shadow-sm: {tk["shadow_sm"]};
    --act-radius: 11px;
  }}
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0;
    padding: 0;
    background: transparent;
    color: var(--act-text);
    font-family: Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    overflow-x: hidden;
  }}
  .act-root {{
    position: relative;
    padding: 4px 2px 6px 2px;
  }}
  .act-toolbar {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: flex-start;
    gap: 7px;
  }}
  .act-sep {{
    width: 1px;
    height: 18px;
    background: var(--act-border);
    margin: 0 2px;
    flex-shrink: 0;
  }}
  .act-btn {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 6px;
    padding: 6px 11px;
    min-height: 32px;
    font-size: 0.85rem;
    font-weight: 500;
    line-height: 1.2;
    border-radius: var(--act-radius);
    border: 1px solid var(--act-border);
    background: var(--act-bg);
    color: var(--act-text);
    cursor: pointer;
    user-select: none;
    white-space: nowrap;
    transition: border-color 0.16s ease, background-color 0.16s ease, color 0.16s ease, transform 0.12s ease;
  }}
  .act-btn svg {{
    width: 16px;
    height: 16px;
    stroke: currentColor;
    fill: none;
    stroke-width: 1.75;
    stroke-linecap: round;
    stroke-linejoin: round;
    flex-shrink: 0;
    transition: color 0.16s ease, stroke 0.16s ease;
  }}
  .act-btn:hover:not(:disabled),
  .act-btn:focus-visible:not(:disabled) {{
    border-color: var(--act-accent);
    background: var(--act-accent-soft);
    color: var(--act-accent-text);
  }}
  .act-btn:hover:not(:disabled) svg,
  .act-btn:focus-visible:not(:disabled) svg {{
    stroke: var(--act-accent);
  }}
  .act-btn:focus-visible {{
    outline: 2px solid var(--act-accent);
    outline-offset: 2px;
  }}
  .act-btn:active:not(:disabled) {{
    transform: translateY(1px) scale(0.975);
  }}
  .act-btn:disabled {{
    opacity: 0.42;
    cursor: default;
  }}
  .act-btn.is-active {{
    border-color: var(--act-accent);
    background: var(--act-accent-soft);
    color: var(--act-accent-text);
  }}
  .act-btn.is-active svg {{
    stroke: var(--act-accent);
  }}
  .act-btn.is-success {{
    border-color: var(--act-success-border);
    background: var(--act-success-soft);
    color: var(--act-success);
  }}
  .act-btn.is-success svg {{
    stroke: var(--act-success);
  }}
  .act-btn.is-danger {{
    border-color: var(--act-danger-border);
    background: var(--act-danger-soft);
    color: var(--act-danger);
  }}
  .act-btn.is-danger svg {{
    stroke: var(--act-danger);
  }}
  .act-btn-icon-only {{
    padding: 6px 9px;
  }}
  .act-status {{
    font-size: 0.78rem;
    color: var(--act-muted);
    margin-left: 2px;
  }}
  .act-error-note {{
    margin-top: 6px;
    font-size: 0.78rem;
    color: var(--act-danger);
    display: none;
  }}
  .act-error-note.is-open {{
    display: block;
  }}
  .act-popover {{
    margin-top: 8px;
    padding: 6px;
    border-radius: 12px;
    border: 1px solid var(--act-border);
    background: var(--act-surface);
    box-shadow: var(--act-shadow);
    display: none;
    flex-wrap: wrap;
    gap: 6px;
    max-width: 100%;
    animation: actPopIn 0.16s ease both;
  }}
  .act-popover.is-open {{
    display: flex;
  }}
  .act-menu-item {{
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 6px 11px;
    border-radius: 9px;
    border: 1px solid var(--act-border);
    background: var(--act-bg);
    color: var(--act-text);
    font-size: 0.82rem;
    font-weight: 500;
    text-decoration: none;
    cursor: pointer;
    transition: border-color 0.14s ease, background-color 0.14s ease, color 0.14s ease;
  }}
  .act-menu-item svg {{
    width: 15px;
    height: 15px;
    stroke: currentColor;
    fill: none;
    stroke-width: 1.75;
    stroke-linecap: round;
    stroke-linejoin: round;
    flex-shrink: 0;
  }}
  .act-menu-item:hover,
  .act-menu-item:focus-visible {{
    border-color: var(--act-accent);
    background: var(--act-accent-soft);
    color: var(--act-accent-text);
    outline: none;
  }}
  .act-menu-item:focus-visible {{
    outline: 2px solid var(--act-accent);
    outline-offset: 1px;
  }}
  .act-feedback-box {{
    margin-top: 8px;
    padding: 10px 12px;
    border-radius: 12px;
    border: 1px solid var(--act-border);
    background: var(--act-surface);
    box-shadow: var(--act-shadow-sm);
    display: none;
    flex-direction: column;
    gap: 8px;
    animation: actPopIn 0.16s ease both;
  }}
  .act-feedback-box.is-open {{
    display: flex;
  }}
  .act-feedback-title {{
    font-size: 0.84rem;
    font-weight: 600;
    color: var(--act-text);
  }}
  .act-chips {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }}
  .act-chip {{
    padding: 5px 10px;
    border-radius: 999px;
    border: 1px solid var(--act-border);
    background: var(--act-bg);
    color: var(--act-secondary);
    font-size: 0.78rem;
    font-weight: 500;
    cursor: pointer;
    transition: border-color 0.14s ease, background-color 0.14s ease, color 0.14s ease;
  }}
  .act-chip:hover,
  .act-chip:focus-visible {{
    border-color: var(--act-accent);
    color: var(--act-accent-text);
    outline: none;
  }}
  .act-chip.is-selected {{
    border-color: var(--act-danger-border);
    background: var(--act-danger-soft);
    color: var(--act-danger);
  }}
  .act-fb-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    align-items: center;
  }}
  .act-fb-input {{
    flex: 1 1 200px;
    min-width: 0;
    padding: 6px 10px;
    border-radius: 9px;
    border: 1px solid var(--act-border);
    background: var(--act-bg);
    color: var(--act-text);
    font-size: 0.82rem;
    font-family: inherit;
  }}
  .act-fb-input:focus {{
    outline: 2px solid var(--act-accent);
    border-color: var(--act-accent);
  }}
  .act-sr-only {{
    position: absolute;
    width: 1px;
    height: 1px;
    padding: 0;
    margin: -1px;
    overflow: hidden;
    clip: rect(0, 0, 0, 0);
    white-space: nowrap;
    border: 0;
  }}
  @keyframes actPopIn {{
    from {{ opacity: 0; transform: translateY(-4px); }}
    to {{ opacity: 1; transform: translateY(0); }}
  }}
  @media (max-width: 640px) {{
    .act-btn-label {{
      display: none;
    }}
    .act-btn {{
      padding: 7px 10px;
      min-height: 36px;
      min-width: 36px;
    }}
    .act-mobile-overflow {{
      display: none !important;
    }}
    .act-sep {{
      display: none;
    }}
  }}
  @media (prefers-reduced-motion: reduce) {{
    .act-btn,
    .act-btn svg,
    .act-menu-item,
    .act-chip,
    .act-popover,
    .act-feedback-box {{
      transition: none !important;
      animation: none !important;
      transform: none !important;
    }}
  }}
</style>
</head>
<body>
<div class="act-root" id="act-root"></div>
<div class="act-sr-only" id="act-live" role="status" aria-live="polite"></div>
<script>
(function() {{
  const CFG = {cfg_json};
  const L = CFG.labels;
  const SVG_NS = "http://www.w3.org/2000/svg";
  const root = document.getElementById("act-root");
  const liveEl = document.getElementById("act-live");
  const FEEDBACK_STORAGE_KEY = "exo_ai_feedback_v1";

  function makeIcon(name) {{
    const svg = document.createElementNS(SVG_NS, "svg");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("aria-hidden", "true");
    const add = function(tag, attrs) {{
      const el = document.createElementNS(SVG_NS, tag);
      for (const k in attrs) {{
        if (Object.prototype.hasOwnProperty.call(attrs, k)) {{
          el.setAttribute(k, attrs[k]);
        }}
      }}
      svg.appendChild(el);
    }};
    if (name === "volume") {{
      add("polygon", {{ points: "11 5 6 9 2 9 2 15 6 15 11 19 11 5" }});
      add("path", {{ d: "M15.54 8.46a5 5 0 0 1 0 7.07" }});
      add("path", {{ d: "M19.07 4.93a10 10 0 0 1 0 14.14" }});
    }} else if (name === "pause") {{
      add("rect", {{ x: "6", y: "5", width: "4", height: "14", rx: "1" }});
      add("rect", {{ x: "14", y: "5", width: "4", height: "14", rx: "1" }});
    }} else if (name === "stop") {{
      add("rect", {{ x: "6", y: "6", width: "12", height: "12", rx: "2" }});
    }} else if (name === "copy") {{
      add("rect", {{ x: "9", y: "9", width: "13", height: "13", rx: "2" }});
      add("path", {{ d: "M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" }});
    }} else if (name === "check") {{
      add("polyline", {{ points: "20 6 9 17 4 12" }});
    }} else if (name === "share") {{
      add("circle", {{ cx: "18", cy: "5", r: "3" }});
      add("circle", {{ cx: "6", cy: "12", r: "3" }});
      add("circle", {{ cx: "18", cy: "19", r: "3" }});
      add("line", {{ x1: "8.59", y1: "13.51", x2: "15.42", y2: "17.49" }});
      add("line", {{ x1: "15.41", y1: "6.51", x2: "8.59", y2: "10.49" }});
    }} else if (name === "refresh") {{
      add("polyline", {{ points: "23 4 23 10 17 10" }});
      add("path", {{ d: "M20.49 15a9 9 0 1 1-2.12-9.36L23 10" }});
    }} else if (name === "thumbUp") {{
      add("path", {{ d: "M7 10v12" }});
      add("path", {{ d: "M15 5.88 14 10h5.83a2 2 0 0 1 1.92 2.56l-2.33 8A2 2 0 0 1 17.5 22H4a2 2 0 0 1-2-2v-8a2 2 0 0 1 2-2h2.76a2 2 0 0 0 1.79-1.11L12 2a3.13 3.13 0 0 1 3 3.88Z" }});
    }} else if (name === "thumbDown") {{
      add("path", {{ d: "M17 14V2" }});
      add("path", {{ d: "M9 18.12 10 14H4.17a2 2 0 0 1-1.92-2.56l2.33-8A2 2 0 0 1 6.5 2H20a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2h-2.76a2 2 0 0 0-1.79 1.11L12 22a3.13 3.13 0 0 1-3-3.88Z" }});
    }} else if (name === "download") {{
      add("path", {{ d: "M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" }});
      add("polyline", {{ points: "7 10 12 15 17 10" }});
      add("line", {{ x1: "12", y1: "15", x2: "12", y2: "3" }});
    }} else if (name === "more") {{
      add("circle", {{ cx: "5", cy: "12", r: "1.6" }});
      add("circle", {{ cx: "12", cy: "12", r: "1.6" }});
      add("circle", {{ cx: "19", cy: "12", r: "1.6" }});
    }} else if (name === "link") {{
      add("path", {{ d: "M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71" }});
      add("path", {{ d: "M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71" }});
    }} else if (name === "mail") {{
      add("rect", {{ x: "2", y: "4", width: "20", height: "16", rx: "2" }});
      add("polyline", {{ points: "22 6 12 13 2 6" }});
    }} else if (name === "file") {{
      add("path", {{ d: "M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" }});
      add("polyline", {{ points: "14 2 14 8 20 8" }});
    }}
    return svg;
  }}

  function resizeFrame() {{
    try {{
      if (window.frameElement) {{
        const h = Math.max(44, Math.ceil(document.body.scrollHeight) + 6);
        window.frameElement.style.height = h + "px";
      }}
    }} catch (_e) {{}}
  }}

  function showToast(msg, isError) {{
    liveEl.textContent = "";
    window.setTimeout(function() {{ liveEl.textContent = msg; }}, 20);
    try {{
      const pdoc = window.parent && window.parent.document;
      if (pdoc && pdoc.body) {{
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
        toast.className = "exo-action-toast" + (isError ? " is-error" : "");
        toast.textContent = msg;
        host.replaceChildren(toast);
        window.setTimeout(function() {{
          if (toast.parentNode) {{
            toast.classList.add("is-hiding");
            window.setTimeout(function() {{
              if (toast.parentNode) toast.parentNode.removeChild(toast);
            }}, 220);
          }}
        }}, 2000);
        return;
      }}
    }} catch (_e) {{}}
  }}

  function getShareUrl() {{
    try {{
      const loc = (window.parent && window.parent.location) || window.location;
      const base = loc.origin + loc.pathname;
      return base + "?shared=" + encodeURIComponent(CFG.shareId);
    }} catch (_e) {{
      return "?shared=" + encodeURIComponent(CFG.shareId);
    }}
  }}

  function copyText(text) {{
    const fallback = function() {{
      try {{
        const ta = document.createElement("textarea");
        ta.value = text;
        ta.setAttribute("readonly", "");
        ta.style.position = "fixed";
        ta.style.left = "-9999px";
        ta.style.top = "0";
        document.body.appendChild(ta);
        ta.focus();
        ta.select();
        const ok = document.execCommand("copy");
        document.body.removeChild(ta);
        return Boolean(ok);
      }} catch (_e) {{
        return false;
      }}
    }};
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {{
      return navigator.clipboard.writeText(text).then(
        function() {{ return true; }},
        function() {{ return fallback(); }}
      );
    }}
    return Promise.resolve(fallback());
  }}

  function readSavedFeedback() {{
    try {{
      const raw = window.localStorage.getItem(FEEDBACK_STORAGE_KEY);
      if (raw) {{
        const map = JSON.parse(raw);
        if (map && map[CFG.responseKey]) return map[CFG.responseKey];
      }}
    }} catch (_e) {{}}
    return CFG.initialFeedback || {{}};
  }}

  function persistFeedback(payload) {{
    try {{
      const raw = window.localStorage.getItem(FEEDBACK_STORAGE_KEY);
      const map = raw ? JSON.parse(raw) : {{}};
      map[CFG.responseKey] = payload;
      window.localStorage.setItem(FEEDBACK_STORAGE_KEY, JSON.stringify(map));
    }} catch (_e) {{}}
    // Synchronisation anonyme vers le backend Streamlit si le pont caché est présent
    try {{
      if (CFG.feedbackBridgeKey && window.parent && window.parent.document) {{
        const pdoc = window.parent.document;
        const marker = pdoc.querySelector('[data-fb-bridge="' + CFG.feedbackBridgeKey + '"]');
        if (marker) {{
          const wrap = marker.closest('div[data-testid="stVerticalBlock"]');
          const inp = wrap && wrap.querySelector("input");
          const btn = wrap && wrap.querySelector("button");
          if (inp && btn) {{
            const setter = Object.getOwnPropertyDescriptor(window.parent.HTMLInputElement.prototype, "value").set;
            setter.call(inp, JSON.stringify(payload));
            inp.dispatchEvent(new Event("input", {{ bubbles: true }}));
            inp.dispatchEvent(new Event("change", {{ bubbles: true }}));
            window.setTimeout(function() {{ btn.click(); }}, 40);
          }}
        }}
      }}
    }} catch (_e) {{}}
  }}

  function triggerRegenerate() {{
    showToast(L.toastRegen, false);
    try {{
      const pdoc = window.parent && window.parent.document;
      if (pdoc && CFG.regenTriggerId) {{
        const marker = pdoc.querySelector('[data-regen-bridge="' + CFG.regenTriggerId + '"]');
        if (marker) {{
          const wrap = marker.closest('div[data-testid="stVerticalBlock"]');
          const btn = wrap && wrap.querySelector("button");
          if (btn) {{
            btn.click();
            return;
          }}
        }}
      }}
    }} catch (_e) {{}}
  }}

  function downloadMarkdownFile() {{
    const blob = new Blob([CFG.cleanMd], {{ type: "text/markdown;charset=utf-8" }});
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = CFG.filenameSlug + ".md";
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    window.setTimeout(function() {{ URL.revokeObjectURL(url); }}, 1000);
    showToast(L.toastMdDone, false);
  }}

  function captureRenderedSchemasFromParent() {{
    const captured = [];
    try {{
      const pdoc = window.parent && window.parent.document;
      if (!pdoc) return captured;
      const iframes = pdoc.querySelectorAll("iframe");
      for (let i = 0; i < iframes.length; i += 1) {{
        try {{
          const idoc = iframes[i].contentDocument;
          if (!idoc) continue;
          const card = idoc.querySelector('[id^="card-m' + CFG.msgIdx + '_"], [id^="card-c' + CFG.msgIdx + '_"], [id^="card-sc' + CFG.msgIdx + '_"], [id^="card-s4m' + CFG.msgIdx + '_"], [id^="card-s4c' + CFG.msgIdx + '_"], [id^="card-s4sc' + CFG.msgIdx + '_"]');
          if (!card) continue;
          const canvas = card.querySelector("canvas");
          if (canvas && canvas.width > 0 && canvas.height > 0) {{
            captured.push({{ type: "img", src: canvas.toDataURL("image/png") }});
            continue;
          }}
          const svg = card.querySelector("svg");
          if (svg) {{
            const xml = new XMLSerializer().serializeToString(svg);
            captured.push({{ type: "svg", markup: xml }});
          }}
        }} catch (_inner) {{}}
      }}
    }} catch (_e) {{}}
    return captured;
  }}

  function exportCleanPdf() {{
    const sec = CFG.pdfSections || {{}};
    const sanitize = function(rawHtml) {{
      if (window.DOMPurify && typeof window.DOMPurify.sanitize === "function") {{
        return window.DOMPurify.sanitize(String(rawHtml || ""), {{
          USE_PROFILES: {{ html: true, svg: true, svgFilters: true }},
          ADD_ATTR: ["target", "rel"]
        }});
      }}
      return "";
    }};
    const captured = captureRenderedSchemasFromParent();

    const pwin = window.open("", "_blank", "noopener,noreferrer");
    if (!pwin) {{
      showToast(L.toastCopyErr, true);
      return;
    }}
    const d = pwin.document;
    d.open();
    d.write("<!DOCTYPE html><html><head><meta charset='utf-8'><title></title></head><body></body></html>");
    d.close();
    d.title = sec.title || "Export PDF";

    const stEl = d.createElement("style");
    stEl.textContent = [
      "@page {{ margin: 16mm; }}",
      "body {{ font-family: Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; color: #0f172a; line-height: 1.55; max-width: 780px; margin: 0 auto; padding: 12px; }}",
      "h1 {{ font-size: 1.35rem; margin: 0 0 14px 0; padding-bottom: 8px; border-bottom: 2px solid #0369a1; }}",
      "h2 {{ font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.04em; color: #0369a1; margin: 18px 0 8px 0; }}",
      "p, li {{ font-size: 0.94rem; }}",
      "figure {{ margin: 10px 0 14px 0; padding: 10px; border: 1px solid #cbd5e1; border-radius: 10px; page-break-inside: avoid; }}",
      "figure img, figure svg {{ max-width: 100%; height: auto; display: block; margin: 0 auto; border-radius: 6px; }}",
      "figcaption {{ margin-top: 8px; font-size: 0.82rem; color: #334155; }}",
      ".pdf-desc {{ margin-top: 6px; padding: 6px 10px; border-left: 3px solid #38bdf8; background: #f8fafc; color: #334155; font-size: 0.83rem; }}",
      ".pdf-src {{ margin-top: 4px; font-size: 0.78rem; color: #475569; }}",
      "ol.pdf-sources {{ padding-left: 20px; font-size: 0.85rem; }}",
      "a {{ color: #0369a1; }}"
    ].join("\\n");
    d.head.appendChild(stEl);

    const h1 = d.createElement("h1");
    h1.textContent = sec.title || "";
    d.body.appendChild(h1);

    // 1. TEXTE (nettoyé par DOMPurify)
    const proseBox = d.createElement("section");
    const safeProse = sanitize(sec.text_html || "");
    if (safeProse) {{
      const parser = new DOMParser();
      const parsedDoc = parser.parseFromString(safeProse, "text/html");
      while (parsedDoc.body.firstChild) {{
        proseBox.appendChild(d.importNode(parsedDoc.body.firstChild, true));
      }}
    }}
    d.body.appendChild(proseBox);

    // 2. IMAGE
    if (sec.image && sec.image.url) {{
      const hImg = d.createElement("h2");
      hImg.textContent = L.pdfSecImage;
      d.body.appendChild(hImg);
      const fig = d.createElement("figure");
      const img = d.createElement("img");
      img.src = sec.image.url;
      img.alt = sec.image.caption || sec.title || "";
      fig.appendChild(img);
      const cap = d.createElement("figcaption");
      cap.textContent = sec.image.caption || "";
      if (sec.image.source_name) {{
        const sp = d.createElement("div");
        sp.className = "pdf-src";
        sp.textContent = "Source : " + sec.image.source_name + (sec.image.source_url ? " (" + sec.image.source_url + ")" : "");
        cap.appendChild(sp);
      }}
      fig.appendChild(cap);
      d.body.appendChild(fig);
    }}

    // 3. SCHÉMA (intégré comme image ou SVG nettoyé par DOMPurify + description + source)
    const hasSchema = (sec.schemas && sec.schemas.length > 0) || sec.diagram_image_url || sec.diagram_svg || captured.length > 0;
    if (hasSchema) {{
      const hSch = d.createElement("h2");
      hSch.textContent = L.pdfSecSchema;
      d.body.appendChild(hSch);

      if (sec.diagram_image_url) {{
        const fWeb = d.createElement("figure");
        const im = d.createElement("img");
        im.src = sec.diagram_image_url;
        im.alt = (sec.schemas && sec.schemas[0] && sec.schemas[0].legend) || L.pdfSecSchema;
        fWeb.appendChild(im);
        d.body.appendChild(fWeb);
      }} else if (sec.diagram_svg) {{
        const safeSvg = sanitize(sec.diagram_svg);
        if (safeSvg) {{
          const fSvg = d.createElement("figure");
          const parsedSvg = new DOMParser().parseFromString(safeSvg, "image/svg+xml");
          if (parsedSvg.documentElement && parsedSvg.documentElement.tagName.toLowerCase() === "svg") {{
            fSvg.appendChild(d.importNode(parsedSvg.documentElement, true));
            d.body.appendChild(fSvg);
          }}
        }}
      }}

      for (let c = 0; c < captured.length; c += 1) {{
        const item = captured[c];
        const fCap = d.createElement("figure");
        if (item.type === "img") {{
          const im = d.createElement("img");
          im.src = item.src;
          im.alt = L.pdfSecSchema;
          fCap.appendChild(im);
          d.body.appendChild(fCap);
        }} else if (item.type === "svg") {{
          const safeCapSvg = sanitize(item.markup);
          if (safeCapSvg) {{
            const parsedSvg = new DOMParser().parseFromString(safeCapSvg, "image/svg+xml");
            if (parsedSvg.documentElement && parsedSvg.documentElement.tagName.toLowerCase() === "svg") {{
              fCap.appendChild(d.importNode(parsedSvg.documentElement, true));
              d.body.appendChild(fCap);
            }}
          }}
        }}
      }}

      const schemasMeta = sec.schemas || [];
      for (let s = 0; s < schemasMeta.length; s += 1) {{
        const meta = schemasMeta[s];
        const box = d.createElement("div");
        box.className = "pdf-desc";
        if (meta.legend) {{
          const st = d.createElement("strong");
          st.textContent = meta.legend + " — ";
          box.appendChild(st);
        }}
        const spDesc = d.createElement("span");
        spDesc.textContent = meta.description || "";
        box.appendChild(spDesc);
        if (meta.source) {{
          const spSrc = d.createElement("div");
          spSrc.className = "pdf-src";
          spSrc.textContent = "Source : " + meta.source;
          box.appendChild(spSrc);
        }}
        d.body.appendChild(box);
      }}
    }}

    // 4. SOURCES
    if (sec.sources && sec.sources.length > 0) {{
      const hSrc = d.createElement("h2");
      hSrc.textContent = L.pdfSecSources;
      d.body.appendChild(hSrc);
      const ol = d.createElement("ol");
      ol.className = "pdf-sources";
      for (let k = 0; k < sec.sources.length; k += 1) {{
        const src = sec.sources[k];
        const li = d.createElement("li");
        if (src.url && /^https?:\/\//i.test(src.url)) {{
          const a = d.createElement("a");
          a.href = src.url;
          a.target = "_blank";
          a.rel = "noopener noreferrer";
          a.textContent = src.label || src.url;
          li.appendChild(a);
        }} else {{
          li.textContent = src.label || "";
        }}
        ol.appendChild(li);
      }}
      d.body.appendChild(ol);
    }}

    showToast(L.toastPdfDone, false);
    window.setTimeout(function() {{
      try {{ pwin.focus(); pwin.print(); }} catch (_e) {{}}
    }}, 350);
  }}

  // --- Construction DOM de la barre d'actions ---
  const toolbar = document.createElement("div");
  toolbar.className = "act-toolbar";
  toolbar.setAttribute("role", "toolbar");
  toolbar.setAttribute("aria-label", L.toolbarAria);

  const errorNote = document.createElement("div");
  errorNote.className = "act-error-note";
  errorNote.setAttribute("role", "alert");

  const sharePop = document.createElement("div");
  sharePop.className = "act-popover";
  sharePop.setAttribute("role", "menu");
  sharePop.setAttribute("aria-label", L.share);

  const exportPop = document.createElement("div");
  exportPop.className = "act-popover";
  exportPop.setAttribute("role", "menu");
  exportPop.setAttribute("aria-label", L.export);

  const morePop = document.createElement("div");
  morePop.className = "act-popover";
  morePop.setAttribute("role", "menu");
  morePop.setAttribute("aria-label", L.more);

  const fbBox = document.createElement("div");
  fbBox.className = "act-feedback-box";

  function closeAllPopovers(except) {{
    [sharePop, exportPop, morePop].forEach(function(pop) {{
      if (pop !== except) pop.classList.remove("is-open");
    }});
    shareBtn.setAttribute("aria-expanded", sharePop.classList.contains("is-open") ? "true" : "false");
    exportBtn.setAttribute("aria-expanded", exportPop.classList.contains("is-open") ? "true" : "false");
    moreBtn.setAttribute("aria-expanded", morePop.classList.contains("is-open") ? "true" : "false");
    resizeFrame();
  }}

  function makeActionButton(opts) {{
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "act-btn" + (opts.extraClass ? " " + opts.extraClass : "");
    btn.setAttribute("aria-label", opts.aria || opts.label);
    btn.title = opts.title || opts.aria || opts.label;
    if (opts.disabled) btn.disabled = true;
    const iconEl = makeIcon(opts.icon);
    btn.appendChild(iconEl);
    let lblEl = null;
    if (!opts.iconOnly) {{
      lblEl = document.createElement("span");
      lblEl.className = "act-btn-label";
      lblEl.textContent = opts.label;
      btn.appendChild(lblEl);
    }}
    return {{ btn: btn, iconEl: iconEl, lblEl: lblEl }};
  }}

  // 1. Écouter / Arrêter (Web Speech API intact)
  const playObj = makeActionButton({{ icon: "volume", label: L.listen, title: L.listen }});
  const playBtn = playObj.btn;
  const stopObj = makeActionButton({{ icon: "stop", label: L.stop, title: L.stop, disabled: true, extraClass: "act-mobile-overflow" }});
  const stopBtn = stopObj.btn;
  const statusTxt = document.createElement("span");
  statusTxt.className = "act-status";

  const synth = window.speechSynthesis || (window.parent && window.parent.speechSynthesis);
  let isPaused = false;
  let isSpeaking = false;

  function setPlayVisual(iconName, labelText, active) {{
    const freshIcon = makeIcon(iconName);
    playBtn.replaceChild(freshIcon, playBtn.firstChild);
    if (playObj.lblEl) playObj.lblEl.textContent = labelText;
    playBtn.setAttribute("aria-label", labelText);
    playBtn.title = labelText;
    playBtn.setAttribute("aria-pressed", active ? "true" : "false");
    playBtn.classList.toggle("is-active", Boolean(active));
  }}

  function resetAudioUI() {{
    isSpeaking = false;
    isPaused = false;
    setPlayVisual("volume", L.listen, false);
    stopBtn.disabled = true;
    statusTxt.textContent = "";
  }}

  function pickVoice() {{
    const voices = (synth && synth.getVoices && synth.getVoices()) || [];
    const prefix = CFG.speechLang.slice(0, 2).toLowerCase();
    return (
      voices.find(function(v) {{
        return v.lang && v.lang.toLowerCase() === CFG.speechLang.toLowerCase() && /natural|online|google|microsoft/i.test(v.name);
      }}) ||
      voices.find(function(v) {{ return v.lang && v.lang.toLowerCase().startsWith(prefix); }}) ||
      null
    );
  }}

  function handleStopAudio() {{
    if (!synth) return;
    synth.cancel();
    resetAudioUI();
  }}

  if (!synth || !CFG.spoken) {{
    playBtn.disabled = true;
    statusTxt.textContent = !synth ? L.unsupported : "";
  }} else {{
    playBtn.addEventListener("click", function() {{
      if (isSpeaking && !isPaused) {{
        synth.pause();
        isPaused = true;
        setPlayVisual("volume", L.resume, true);
        statusTxt.textContent = "";
        return;
      }}
      if (isSpeaking && isPaused) {{
        synth.resume();
        isPaused = false;
        setPlayVisual("pause", L.pause, true);
        statusTxt.textContent = L.playing;
        return;
      }}
      synth.cancel();
      const utt = new SpeechSynthesisUtterance(CFG.spoken);
      utt.lang = CFG.speechLang;
      utt.rate = 1.0;
      const v = pickVoice();
      if (v) utt.voice = v;
      utt.onstart = function() {{
        isSpeaking = true;
        isPaused = false;
        setPlayVisual("pause", L.pause, true);
        stopBtn.disabled = false;
        statusTxt.textContent = L.playing;
      }};
      utt.onend = resetAudioUI;
      utt.onerror = resetAudioUI;
      synth.speak(utt);
    }});
    stopBtn.addEventListener("click", handleStopAudio);
    if (synth.onvoiceschanged !== undefined) {{
      synth.onvoiceschanged = function() {{ pickVoice(); }};
    }}
  }}

  // 2. Copier (Maj+clic = avec question ; Copié ✓ vert 2s)
  const copyObj = makeActionButton({{ icon: "copy", label: L.copy, title: L.copyTitle }});
  const copyBtn = copyObj.btn;
  let copyTimer = null;

  function doCopy(withQuestion) {{
    errorNote.classList.remove("is-open");
    const payload = withQuestion ? CFG.cleanMdWithQ : CFG.cleanMd;
    copyText(payload).then(function(ok) {{
      if (!ok) {{
        errorNote.textContent = L.toastCopyErr;
        errorNote.classList.add("is-open");
        showToast(L.toastCopyErr, true);
        resizeFrame();
        return;
      }}
      copyBtn.classList.add("is-success");
      copyBtn.replaceChild(makeIcon("check"), copyBtn.firstChild);
      if (copyObj.lblEl) copyObj.lblEl.textContent = L.copied;
      showToast(withQuestion ? L.toastCopiedQ : L.toastCopied, false);
      if (copyTimer) window.clearTimeout(copyTimer);
      copyTimer = window.setTimeout(function() {{
        copyBtn.classList.remove("is-success");
        copyBtn.replaceChild(makeIcon("copy"), copyBtn.firstChild);
        if (copyObj.lblEl) copyObj.lblEl.textContent = L.copy;
      }}, 2000);
    }});
  }}

  copyBtn.addEventListener("click", function(ev) {{
    doCopy(Boolean(ev.shiftKey));
  }});

  // 3. Partager (Web Share API natif ou menu de repli desktop)
  const shareObj = makeActionButton({{ icon: "share", label: L.share, title: L.share }});
  const shareBtn = shareObj.btn;
  shareBtn.setAttribute("aria-haspopup", "menu");
  shareBtn.setAttribute("aria-expanded", "false");

  function buildShareMenu() {{
    const url = getShareUrl();
    const title = CFG.question || "Assistant IA";
    const snippet = CFG.cleanMd.slice(0, 220);

    const btnCopyLink = document.createElement("button");
    btnCopyLink.type = "button";
    btnCopyLink.className = "act-menu-item";
    btnCopyLink.setAttribute("role", "menuitem");
    btnCopyLink.appendChild(makeIcon("link"));
    const spLink = document.createElement("span");
    spLink.textContent = L.shareLink;
    btnCopyLink.appendChild(spLink);
    btnCopyLink.addEventListener("click", function() {{
      copyText(url).then(function(ok) {{
        showToast(ok ? L.toastLinkCopied : L.toastCopyErr, !ok);
        closeAllPopovers(null);
      }});
    }});

    const makeExtLink = function(label, href, iconName) {{
      const a = document.createElement("a");
      a.className = "act-menu-item";
      a.setAttribute("role", "menuitem");
      a.href = href;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      a.appendChild(makeIcon(iconName));
      const sp = document.createElement("span");
      sp.textContent = label;
      a.appendChild(sp);
      return a;
    }};

    const mailHref = "mailto:?subject=" + encodeURIComponent(title) + "&body=" + encodeURIComponent(snippet + "\\n\\n" + url);
    const waHref = "https://wa.me/?text=" + encodeURIComponent(title + " — " + url);
    const xHref = "https://twitter.com/intent/tweet?text=" + encodeURIComponent(title) + "&url=" + encodeURIComponent(url);
    const liHref = "https://www.linkedin.com/sharing/share-offsite/?url=" + encodeURIComponent(url);

    sharePop.replaceChildren(
      btnCopyLink,
      makeExtLink(L.shareEmail, mailHref, "mail"),
      makeExtLink(L.shareWhatsapp, waHref, "share"),
      makeExtLink(L.shareX, xHref, "share"),
      makeExtLink(L.shareLinkedin, liHref, "share")
    );
  }}
  buildShareMenu();

  shareBtn.addEventListener("click", function() {{
    const url = getShareUrl();
    const title = CFG.question || "Assistant IA";
    if (navigator.share && typeof navigator.share === "function") {{
      navigator.share({{ title: title, text: CFG.cleanMd.slice(0, 240), url: url }}).catch(function() {{
        const open = !sharePop.classList.contains("is-open");
        closeAllPopovers(open ? sharePop : null);
        if (open) {{
          sharePop.classList.add("is-open");
          shareBtn.setAttribute("aria-expanded", "true");
          resizeFrame();
        }}
      }});
      return;
    }}
    const willOpen = !sharePop.classList.contains("is-open");
    closeAllPopovers(willOpen ? sharePop : null);
    sharePop.classList.toggle("is-open", willOpen);
    shareBtn.setAttribute("aria-expanded", willOpen ? "true" : "false");
    resizeFrame();
  }});

  // 4. Régénérer
  const regenObj = makeActionButton({{
    icon: "refresh",
    label: L.regenerate,
    title: L.regenerateTitle,
    extraClass: "act-mobile-overflow"
  }});
  const regenBtn = regenObj.btn;
  regenBtn.addEventListener("click", triggerRegenerate);

  // 5. J'aime / Je n'aime pas + panneau optionnel « Qu'est-ce qui n'allait pas ? »
  const likeObj = makeActionButton({{
    icon: "thumbUp",
    label: L.like,
    aria: L.like,
    title: L.like,
    iconOnly: true,
    extraClass: "act-btn-icon-only act-mobile-overflow"
  }});
  const likeBtn = likeObj.btn;
  const dislikeObj = makeActionButton({{
    icon: "thumbDown",
    label: L.dislike,
    aria: L.dislike,
    title: L.dislike,
    iconOnly: true,
    extraClass: "act-btn-icon-only act-mobile-overflow"
  }});
  const dislikeBtn = dislikeObj.btn;

  let fbState = readSavedFeedback();
  let selectedReason = fbState.reason || "";

  function applyFeedbackUI() {{
    const isUp = fbState.rating === "up";
    const isDown = fbState.rating === "down";
    likeBtn.classList.toggle("is-active", isUp);
    likeBtn.setAttribute("aria-pressed", isUp ? "true" : "false");
    dislikeBtn.classList.toggle("is-danger", isDown);
    dislikeBtn.setAttribute("aria-pressed", isDown ? "true" : "false");
  }}

  function buildFeedbackDrawer() {{
    const titleEl = document.createElement("div");
    titleEl.className = "act-feedback-title";
    titleEl.textContent = L.feedbackHeading;

    const chipsWrap = document.createElement("div");
    chipsWrap.className = "act-chips";
    const chipEls = [];
    for (let i = 0; i < CFG.reasons.length; i += 1) {{
      const r = CFG.reasons[i];
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "act-chip" + (selectedReason === r.id ? " is-selected" : "");
      chip.textContent = r.label;
      chip.setAttribute("aria-pressed", selectedReason === r.id ? "true" : "false");
      chip.addEventListener("click", function() {{
        selectedReason = selectedReason === r.id ? "" : r.id;
        for (let j = 0; j < chipEls.length; j += 1) {{
          const active = chipEls[j].dataset.rid === selectedReason;
          chipEls[j].classList.toggle("is-selected", active);
          chipEls[j].setAttribute("aria-pressed", active ? "true" : "false");
        }}
      }});
      chip.dataset.rid = r.id;
      chipEls.push(chip);
      chipsWrap.appendChild(chip);
    }}

    const row = document.createElement("div");
    row.className = "act-fb-row";
    const input = document.createElement("input");
    input.type = "text";
    input.className = "act-fb-input";
    input.placeholder = L.feedbackPlaceholder;
    input.setAttribute("aria-label", L.feedbackPlaceholder);
    input.maxLength = 300;
    input.value = fbState.comment || "";

    const sendBtn = document.createElement("button");
    sendBtn.type = "button";
    sendBtn.className = "act-btn is-active";
    sendBtn.textContent = L.feedbackSend;
    sendBtn.addEventListener("click", function() {{
      fbState = {{
        response_key: CFG.responseKey,
        rating: "down",
        reason: selectedReason,
        comment: input.value.trim(),
        topic: CFG.question.slice(0, 100)
      }};
      persistFeedback(fbState);
      applyFeedbackUI();
      fbBox.classList.remove("is-open");
      showToast(L.toastFeedback, false);
      resizeFrame();
    }});

    const cancelBtn = document.createElement("button");
    cancelBtn.type = "button";
    cancelBtn.className = "act-btn";
    cancelBtn.textContent = L.feedbackCancel;
    cancelBtn.addEventListener("click", function() {{
      fbBox.classList.remove("is-open");
      resizeFrame();
    }});

    row.appendChild(input);
    row.appendChild(sendBtn);
    row.appendChild(cancelBtn);
    fbBox.replaceChildren(titleEl, chipsWrap, row);
  }}
  buildFeedbackDrawer();
  applyFeedbackUI();

  function handleLike() {{
    const nextRating = fbState.rating === "up" ? "none" : "up";
    fbState = {{
      response_key: CFG.responseKey,
      rating: nextRating,
      reason: "",
      comment: "",
      topic: CFG.question.slice(0, 100)
    }};
    fbBox.classList.remove("is-open");
    persistFeedback(fbState);
    applyFeedbackUI();
    if (nextRating === "up") showToast(L.toastFeedback, false);
    resizeFrame();
  }}

  function handleDislike() {{
    const openDrawer = fbState.rating !== "down" || !fbBox.classList.contains("is-open");
    fbState = {{
      response_key: CFG.responseKey,
      rating: "down",
      reason: selectedReason,
      comment: fbState.comment || "",
      topic: CFG.question.slice(0, 100)
    }};
    applyFeedbackUI();
    persistFeedback(fbState);
    fbBox.classList.toggle("is-open", openDrawer);
    if (!openDrawer) showToast(L.toastFeedback, false);
    resizeFrame();
  }}

  likeBtn.addEventListener("click", handleLike);
  dislikeBtn.addEventListener("click", handleDislike);

  // 6. Exporter (PDF + Markdown)
  const exportObj = makeActionButton({{
    icon: "download",
    label: L.export,
    title: L.export,
    extraClass: "act-mobile-overflow"
  }});
  const exportBtn = exportObj.btn;
  exportBtn.setAttribute("aria-haspopup", "menu");
  exportBtn.setAttribute("aria-expanded", "false");

  function makeMenuBtn(iconName, label, onClick) {{
    const b = document.createElement("button");
    b.type = "button";
    b.className = "act-menu-item";
    b.setAttribute("role", "menuitem");
    b.appendChild(makeIcon(iconName));
    const sp = document.createElement("span");
    sp.textContent = label;
    b.appendChild(sp);
    b.addEventListener("click", function() {{
      closeAllPopovers(null);
      onClick();
    }});
    return b;
  }}

  exportPop.replaceChildren(
    makeMenuBtn("file", L.exportPdf, exportCleanPdf),
    makeMenuBtn("download", L.exportMd, downloadMarkdownFile)
  );

  exportBtn.addEventListener("click", function() {{
    const willOpen = !exportPop.classList.contains("is-open");
    closeAllPopovers(willOpen ? exportPop : null);
    exportPop.classList.toggle("is-open", willOpen);
    exportBtn.setAttribute("aria-expanded", willOpen ? "true" : "false");
    resizeFrame();
  }});

  // 7. Bouton « ⋯ Plus » (Copier avec la question sur desktop + toutes actions secondaires sur mobile)
  const moreObj = makeActionButton({{
    icon: "more",
    label: L.more,
    aria: L.more,
    title: L.more,
    iconOnly: true,
    extraClass: "act-btn-icon-only"
  }});
  const moreBtn = moreObj.btn;
  moreBtn.setAttribute("aria-haspopup", "menu");
  moreBtn.setAttribute("aria-expanded", "false");

  function populateMoreMenu() {{
    const narrow = window.matchMedia && window.matchMedia("(max-width: 640px)").matches;
    const items = [
      makeMenuBtn("copy", L.copyWithQuestion, function() {{ doCopy(true); }})
    ];
    if (narrow) {{
      if (isSpeaking) {{
        items.unshift(makeMenuBtn("stop", L.stop, handleStopAudio));
      }}
      items.push(
        makeMenuBtn("refresh", L.regenerate, triggerRegenerate),
        makeMenuBtn("thumbUp", L.like, handleLike),
        makeMenuBtn("thumbDown", L.dislike, handleDislike),
        makeMenuBtn("file", L.exportPdf, exportCleanPdf),
        makeMenuBtn("download", L.exportMd, downloadMarkdownFile)
      );
    }}
    morePop.replaceChildren.apply(morePop, items);
  }}

  moreBtn.addEventListener("click", function() {{
    populateMoreMenu();
    const willOpen = !morePop.classList.contains("is-open");
    closeAllPopovers(willOpen ? morePop : null);
    morePop.classList.toggle("is-open", willOpen);
    moreBtn.setAttribute("aria-expanded", willOpen ? "true" : "false");
    resizeFrame();
  }});

  // Assemblage dans l'ordre exact demandé
  const makeSep = function() {{
    const s = document.createElement("span");
    s.className = "act-sep";
    s.setAttribute("aria-hidden", "true");
    return s;
  }};

  toolbar.appendChild(playBtn);
  toolbar.appendChild(stopBtn);
  toolbar.appendChild(makeSep());
  toolbar.appendChild(copyBtn);
  toolbar.appendChild(shareBtn);
  toolbar.appendChild(regenBtn);
  toolbar.appendChild(makeSep());
  toolbar.appendChild(likeBtn);
  toolbar.appendChild(dislikeBtn);
  toolbar.appendChild(exportBtn);
  toolbar.appendChild(moreBtn);
  toolbar.appendChild(statusTxt);

  // Navigation clavier flèches gauche/droite (roving tabindex sur la toolbar)
  toolbar.addEventListener("keydown", function(ev) {{
    if (ev.key === "Escape") {{
      closeAllPopovers(null);
      fbBox.classList.remove("is-open");
      resizeFrame();
      return;
    }}
    if (!["ArrowRight", "ArrowLeft", "Home", "End"].includes(ev.key)) return;
    const btns = Array.prototype.slice.call(toolbar.querySelectorAll("button.act-btn")).filter(function(b) {{
      return !b.disabled && b.offsetParent !== null;
    }});
    if (!btns.length) return;
    const idx = btns.indexOf(document.activeElement);
    if (idx === -1) return;
    ev.preventDefault();
    let nextIdx = idx;
    if (ev.key === "ArrowRight") nextIdx = (idx + 1) % btns.length;
    else if (ev.key === "ArrowLeft") nextIdx = (idx - 1 + btns.length) % btns.length;
    else if (ev.key === "Home") nextIdx = 0;
    else if (ev.key === "End") nextIdx = btns.length - 1;
    btns[nextIdx].focus();
  }});

  document.addEventListener("keydown", function(ev) {{
    if (ev.key === "Escape") {{
      closeAllPopovers(null);
      fbBox.classList.remove("is-open");
      resizeFrame();
    }}
  }});

  root.appendChild(toolbar);
  root.appendChild(errorNote);
  root.appendChild(sharePop);
  root.appendChild(exportPop);
  root.appendChild(morePop);
  root.appendChild(fbBox);

  window.addEventListener("resize", resizeFrame);
  resizeFrame();
  window.setTimeout(resizeFrame, 120);
}})();
</script>
</body>
</html>"""
