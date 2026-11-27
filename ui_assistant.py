"""Page Assistant IA — Orchestration complète LangGraph + Serveur MCP + Validation humaine.

Architecture conforme au cahier des charges M2 I2A (Agentic DataViz & Agentic AI) :
- Appelle le StateGraph LangGraph (`src/graph.py`) avec checkpointer InMemorySaver et `thread_id`.
- Routeur structuré Pydantic (raisonnement + destination : documentation, analyse, visualisation).
- Tous les outils (`resumer_dataset`, `statistiques`, `filtrer_et_compter`, `chercher_documentation`)
  sont exécutés exclusivement via le serveur MCP (`src/mcp_server.py`, transport stdio).
- Gère la pause `interrupt` avant l'export du dashboard HTML : aperçu interactif des figures,
  recommandation JSON (CoT), code Plotly généré, journal de réparation, boutons « Valider »
  et « Refuser avec remarque » reprenant le graphe via `Command(resume=...)`.
- Affiche le dashboard HTML multi-figures exporté et permet de le télécharger.
"""
from __future__ import annotations

import asyncio
import html
import json
import os
import queue
import re
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from i18n import format_int, get_lang, get_speech_locale, t
from media_sources import (
    detect_relevant_media,
    extract_structured_sources,
    fetch_media_image,
)
from theme import (
    apply_plotly_theme,
    get_app_logo_image,
    get_theme,
    get_tokens,
    get_user_avatar_image,
    render_cosmic_hero_html,
    render_waiting_animation_html,
)

PLOTLY_CONFIG: dict = {"responsive": True, "displaylogo": False}
SHOW_SOURCES_AND_CALCULATIONS: bool = True


def _now_iso() -> str:
    """Retourne la date et l'heure locales actuelles au format ISO."""
    return datetime.now().isoformat(timespec="seconds")


def _format_timestamp(iso_str: str | None, lang: str) -> str:
    """Formate un horodatage ISO en date et heure lisibles selon la langue active."""
    if not iso_str:
        return ""
    try:
        dt = datetime.fromisoformat(iso_str)
    except ValueError:
        return str(iso_str)
    if lang == "fr":
        return dt.strftime("%d/%m/%Y à %H:%M")
    if lang in {"es", "it"}:
        return dt.strftime("%d/%m/%Y · %H:%M")
    if lang == "de":
        return dt.strftime("%d.%m.%Y · %H:%M")
    return dt.strftime("%Y-%m-%d · %H:%M")


def format_wait_duration(seconds: float) -> str:
    """Formate une durée d'attente : `0.8 s` sous 60 secondes, `1 min 12 s` au-delà."""
    secs = max(0.0, float(seconds))
    if round(secs, 1) < 60.0:
        return f"{secs:.1f} s"
    mins, rem = divmod(int(round(secs)), 60)
    return f"{mins} min {rem} s"


def _render_user_message_html(
    content: str,
    *,
    lang: str,
    timestamp: str | None = None,
    wait_time_s: float | None = None,
    running: bool = False,
    failed: bool = False,
) -> str:
    """Construit le HTML d'un message utilisateur avec le temps d'attente aligné en face."""
    q_html = html.escape(str(content or ""))
    badge_html = ""
    if running or wait_time_s is not None:
        dur_txt = format_wait_duration(wait_time_s if wait_time_s is not None else 0.0)
        wait_lbl = t("assistant_wait_label", lang)
        if running:
            title_attr = html.escape(f"{wait_lbl} ({t('assistant_wait_running', lang)})", quote=True)
            badge_html = (
                f'<span class="chat-wait-badge" title="{title_attr}" aria-live="polite">'
                f'<span class="chat-wait-dot" aria-hidden="true"></span>'
                f'<span>{html.escape(dur_txt)}</span>'
                f"</span>"
            )
        elif failed:
            fail_lbl = t("assistant_wait_failed", lang)
            title_attr = html.escape(f"{wait_lbl} — {fail_lbl}", quote=True)
            badge_html = (
                f'<span class="chat-wait-badge error" title="{title_attr}">'
                f'<span aria-hidden="true">✕</span>'
                f'<span>{html.escape(dur_txt)} · {html.escape(fail_lbl)}</span>'
                f"</span>"
            )
        else:
            title_attr = html.escape(wait_lbl, quote=True)
            badge_html = (
                f'<span class="chat-wait-badge" title="{title_attr}">'
                f'<span>{html.escape(dur_txt)}</span>'
                f"</span>"
            )

    ts_str = _format_timestamp(timestamp, lang)
    ts_html = f'<div class="chat-msg-time">{html.escape(ts_str)}</div>' if ts_str else ""
    return (
        f'<div class="chat-user-row">'
        f'<div class="chat-user-question">{q_html}</div>'
        f"{badge_html}"
        f"</div>"
        f"{ts_html}"
    )


def _store_user_wait_time(
    user_msg_idx: int | None,
    elapsed_s: float,
    failed: bool = False,
) -> None:
    """Enregistre la durée réelle d'attente et son statut sur le message utilisateur concerné."""
    hist = st.session_state.get("historique_ui")
    if not isinstance(hist, list) or not hist:
        return
    idx = user_msg_idx
    if idx is None or not (0 <= idx < len(hist)) or hist[idx].get("role") != "user":
        idx = next((i for i in range(len(hist) - 1, -1, -1) if hist[i].get("role") == "user"), None)
    if idx is None:
        return
    hist[idx]["wait_time_s"] = round(max(0.0, float(elapsed_s)), 2)
    hist[idx]["wait_status"] = "error" if failed else "ok"


def _save_current_conversation() -> None:
    """Enregistre ou met à jour la conversation courante dans l'historique de session."""
    hist = st.session_state.get("historique_ui") or []
    if not hist:
        return
    convs = st.session_state.setdefault("conversations_history", {})
    tid = st.session_state.get("thread_id")
    if not tid:
        return
    first_user = next((m for m in hist if m.get("role") == "user" and m.get("content")), hist[0])
    title = re.sub(r"\s+", " ", str(first_user.get("content", ""))).strip()
    existing = convs.get(tid) or {}
    created_at = existing.get("created_at") or first_user.get("timestamp") or _now_iso()
    last_ts = next((m.get("timestamp") for m in reversed(hist) if m.get("timestamp")), None)
    updated_at = last_ts or existing.get("updated_at") or created_at
    convs[tid] = {
        "thread_id": tid,
        "title": title,
        "created_at": created_at,
        "updated_at": updated_at,
        "historique_ui": list(hist),
        "interruption": st.session_state.get("interruption"),
        "dernier_etat": st.session_state.get("dernier_etat"),
    }


def _load_conversation(tid: str) -> None:
    """Sauvegarde la conversation courante puis charge une conversation de l'historique."""
    _save_current_conversation()
    convs = st.session_state.get("conversations_history") or {}
    entry = convs.get(tid)
    if not entry:
        return
    st.session_state.thread_id = entry["thread_id"]
    st.session_state.historique_ui = list(entry.get("historique_ui") or [])
    st.session_state.interruption = entry.get("interruption")
    st.session_state.dernier_etat = entry.get("dernier_etat")
    st.session_state["question_preremplie"] = None
    st.rerun()


@st.cache_resource(show_spinner=False)
def _get_background_loop() -> asyncio.AbstractEventLoop:
    """Démarre une unique boucle asyncio persistante dans un thread dédié pour la session Streamlit.

    Évite `RuntimeError: Event loop is closed` lorsque le client HTTP asynchrone de `ChatOpenAI`
    et les outils MCP mis en cache via `@st.cache_resource` sont réutilisés d'un tour à l'autre.
    """
    loop = asyncio.new_event_loop()
    ready = threading.Event()

    def _runner() -> None:
        asyncio.set_event_loop(loop)
        ready.set()
        loop.run_forever()

    thread = threading.Thread(target=_runner, name="langgraph-mcp-loop", daemon=True)
    thread.start()
    ready.wait(timeout=5.0)
    return loop


def _run_async(coro):
    """Exécute une coroutine sur la boucle asyncio persistante dédiée."""
    loop = _get_background_loop()
    if loop.is_closed():
        _get_background_loop.clear()
        loop = _get_background_loop()
    return asyncio.run_coroutine_threadsafe(coro, loop).result()


@st.cache_resource(show_spinner=False)
def _get_compiled_graph():
    """Compile le StateGraph LangGraph + client MCP une seule fois par processus Streamlit."""
    from graph import construire_graphe  # noqa: PLC0415

    return _run_async(construire_graphe())


def _extract_last_ai_message(res: dict[str, Any]) -> str:
    """Extrait le contenu textuel du dernier AIMessage renvoyé par le graphe."""
    for msg in reversed(res.get("messages", [])):
        if getattr(msg, "type", None) == "ai":
            return str(msg.content)
    return ""


def _extract_interrupt_payload(res: dict[str, Any]) -> dict[str, Any] | None:
    """Extrait les données d'une pause `interrupt` LangGraph si le graphe est suspendu."""
    raw_int = res.get("__interrupt__")
    if not raw_int:
        return None
    premier = raw_int[0] if isinstance(raw_int, (list, tuple)) else raw_int
    val = getattr(premier, "value", premier)
    if isinstance(val, dict):
        return val
    return {"message": str(val)}


def _clean_text_for_speech(text: str, lang: str) -> str:
    """Nettoie le HTML, les balises `[[...]]`, le Markdown et les symboles astronomiques pour la lecture vocale."""
    cleaned = html.unescape(text or "")
    cleaned = re.sub(r"\[\[\s*.*?\s*\]\]", " ", cleaned, flags=re.S)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    if lang == "fr":
        replacements = {
            "R⊕": " rayons terrestres",
            "M⊕": " masses terrestres",
            "S⊕": " flux terrestres",
            "R☉": " rayons solaires",
            "M☉": " masses solaires",
            "→": " vers ",
        }
    else:
        replacements = {
            "R⊕": " Earth radii",
            "M⊕": " Earth masses",
            "S⊕": " Earth flux",
            "R☉": " Solar radii",
            "M☉": " Solar masses",
            "→": " to ",
        }
    for sym, spoken in replacements.items():
        cleaned = cleaned.replace(sym, spoken)
    cleaned = re.sub(r"[`*_#$~]", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


_CODE_SEGMENT_RE = re.compile(r"(```[\s\S]*?```|`[^`\n]+`)")
_NON_CODE_TAG_RE = re.compile(r"<(?=/|[a-zA-Z!?])(?!(?:/?(?:u|strong)>|https?://))", re.IGNORECASE)
_FOLLOWUP_BRACKET_RE = re.compile(r"\[\[\s*(.*?)\s*\]\]", flags=re.S)
_MD_ESCAPE_RE = re.compile(r"([\\*_`$~\[\]])")


def _extract_followups_from_text(text: str) -> tuple[str, list[str]]:
    """Extrait les questions de relance `[[...]]` d'une réponse IA et retourne `(corps, relances)`."""
    if not text:
        return "", []
    seen: set[str] = set()
    followups: list[str] = []
    for m in _FOLLOWUP_BRACKET_RE.finditer(text):
        q = re.sub(r"</?(?:u|strong|b|em|i)\b[^>]*>", "", m.group(1), flags=re.I)
        q = re.sub(r"\s+", " ", q).strip().strip("\"'«»“” ")
        if not q:
            continue
        key = re.sub(r"\W+", "", q.lower())
        if key in seen:
            continue
        seen.add(key)
        followups.append(q)
        if len(followups) >= 3:
            break

    body = re.sub(r"^[ \t]*(?:[-*•🔘→]\s*|\d+[\.)]\s*)?\[\[.*?\]\][ \t]*$", "", text, flags=re.M | re.S)
    body = _FOLLOWUP_BRACKET_RE.sub("", body)
    body = re.sub(
        r"\n+(?:\*\*)?\s*(?:questions?\s+de\s+relance|pour\s+aller\s+plus\s+loin|follow[- ]?up\s+questions?)\s*:?\s*(?:\*\*)?\s*$",
        "",
        body.rstrip(),
        flags=re.I,
    )
    body = re.sub(r"\n{3,}", "\n\n", body).strip()
    return body, followups


def _split_assistant_content(item: dict[str, Any]) -> tuple[str, list[str]]:
    """Retourne le corps nettoyé et la liste de questions de relance d'un message assistant."""
    raw_content = str(item.get("content") or "")
    body, extracted = _extract_followups_from_text(raw_content)
    stored = item.get("followups")
    if isinstance(stored, list) and stored:
        followups = [str(q).strip() for q in stored if str(q).strip()][:3]
    else:
        followups = extracted
    return body, followups


def _escape_button_markdown(label: str) -> str:
    """Échappe les caractères Markdown dans un libellé de bouton Streamlit (ex. `pl_rade`)."""
    return _MD_ESCAPE_RE.sub(r"\\\1", label or "")


def _sanitize_assistant_markdown(text: str) -> str:
    """Autorise uniquement `<u>` et `<strong>` en HTML dans les réponses IA, tout en protégeant le reste."""
    if not text:
        return ""
    segments = _CODE_SEGMENT_RE.split(text)
    out: list[str] = []
    for idx, seg in enumerate(segments):
        if idx % 2 == 1:
            # Préserver intégralement les blocs et extraits de code Markdown
            out.append(seg)
        else:
            out.append(_NON_CODE_TAG_RE.sub("&lt;", seg))
    return "".join(out)


def _render_audio_player(text: str, lang: str, msg_idx: int) -> None:
    """Affiche un lecteur vocal compact (Web Speech API) sans rechargement Streamlit."""
    spoken = _clean_text_for_speech(text, lang)
    if not spoken:
        return

    tk = get_tokens(get_theme())
    speech_lang = get_speech_locale(lang)
    lbl_listen = html.escape(t("assistant_audio_listen", lang))
    lbl_stop = html.escape(t("assistant_audio_stop", lang))

    js_text = json.dumps(spoken)
    js_lang = json.dumps(speech_lang)
    js_labels = json.dumps(
        {
            "listen": t("assistant_audio_listen", lang),
            "pause": t("assistant_audio_pause", lang),
            "resume": t("assistant_audio_resume", lang),
            "playing": t("assistant_audio_playing", lang),
            "unsupported": t("assistant_audio_unsupported", lang),
        }
    )

    player_html = f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  html, body {{
    margin: 0;
    padding: 0;
    background: transparent;
    font-family: Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
  }}
  .tts-bar {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 3px 0;
  }}
  .tts-btn {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 11px;
    font-size: 12.5px;
    font-weight: 500;
    border-radius: 8px;
    border: 1px solid {tk["border"]};
    background: {tk["bg_card_elevated"]};
    color: {tk["text_primary"]};
    cursor: pointer;
    transition: border-color 0.15s ease, background-color 0.15s ease;
  }}
  .tts-btn:hover {{
    border-color: {tk["accent"]};
    background: {tk["bg_hover"]};
  }}
  .tts-btn.active {{
    border-color: {tk["accent"]};
    background: {tk["accent_soft"]};
    color: {tk["accent_text"]};
  }}
  .tts-btn:disabled {{
    opacity: 0.45;
    cursor: default;
  }}
  .tts-status {{
    font-size: 12px;
    color: {tk["text_secondary"]};
  }}
  svg {{
    width: 14px;
    height: 14px;
    fill: currentColor;
    flex-shrink: 0;
  }}
</style>
</head>
<body>
  <div class="tts-bar" id="tts_{msg_idx}">
    <button class="tts-btn" id="playBtn" type="button" title="{lbl_listen}">
      <svg viewBox="0 0 24 24"><path d="M3 9v6h4l5 5V4L7 9H3zm13.5 3c0-1.77-1.02-3.29-2.5-4.03v8.05c1.48-.73 2.5-2.25 2.5-4.02zM14 3.23v2.06c2.89.86 5 3.54 5 6.71s-2.11 5.85-5 6.71v2.06c4.01-.91 7-4.49 7-8.77s-2.99-7.86-7-8.77z"/></svg>
      <span id="playLbl">{lbl_listen}</span>
    </button>
    <button class="tts-btn" id="stopBtn" type="button" disabled title="{lbl_stop}">
      <svg viewBox="0 0 24 24"><path d="M6 6h12v12H6z"/></svg>
      <span>{lbl_stop}</span>
    </button>
    <span class="tts-status" id="statusTxt"></span>
  </div>
  <script>
    (function() {{
      const text = {js_text};
      const targetLang = {js_lang};
      const labels = {js_labels};
      const playBtn = document.getElementById("playBtn");
      const playLbl = document.getElementById("playLbl");
      const stopBtn = document.getElementById("stopBtn");
      const statusTxt = document.getElementById("statusTxt");
      const synth = window.speechSynthesis || (window.parent && window.parent.speechSynthesis);

      if (!synth) {{
        playBtn.disabled = true;
        statusTxt.textContent = labels.unsupported;
        return;
      }}

      let isPaused = false;
      let isActive = false;

      function resetUI() {{
        isActive = false;
        isPaused = false;
        playBtn.classList.remove("active");
        playLbl.textContent = labels.listen;
        stopBtn.disabled = true;
        statusTxt.textContent = "";
      }}

      function pickVoice() {{
        const voices = synth.getVoices() || [];
        const prefix = targetLang.slice(0, 2).toLowerCase();
        return (
          voices.find(v => v.lang && v.lang.toLowerCase() === targetLang.toLowerCase() && /natural|online|google|microsoft/i.test(v.name)) ||
          voices.find(v => v.lang && v.lang.toLowerCase().startsWith(prefix)) ||
          null
        );
      }}

      playBtn.addEventListener("click", function() {{
        if (isActive && !isPaused) {{
          synth.pause();
          isPaused = true;
          playLbl.textContent = labels.resume;
          statusTxt.textContent = "";
          return;
        }}
        if (isActive && isPaused) {{
          synth.resume();
          isPaused = false;
          playLbl.textContent = labels.pause;
          statusTxt.textContent = labels.playing;
          return;
        }}
        synth.cancel();
        const utt = new SpeechSynthesisUtterance(text);
        utt.lang = targetLang;
        utt.rate = 1.0;
        const v = pickVoice();
        if (v) utt.voice = v;
        utt.onstart = function() {{
          isActive = true;
          isPaused = false;
          playBtn.classList.add("active");
          playLbl.textContent = labels.pause;
          stopBtn.disabled = false;
          statusTxt.textContent = labels.playing;
        }};
        utt.onend = resetUI;
        utt.onerror = resetUI;
        synth.speak(utt);
      }});

      stopBtn.addEventListener("click", function() {{
        synth.cancel();
        resetUI();
      }});
    }})();
  </script>
</body>
</html>
"""
    components.html(player_html, height=42, scrolling=False)


def _render_figures_grid(figures_json: list[dict], theme: str, key_prefix: str) -> None:
    """Affiche une liste de figures Plotly sérialisées en JSON, adaptées au thème actif."""
    if not figures_json:
        return
    if len(figures_json) == 1:
        fig = go.Figure(figures_json[0])
        apply_plotly_theme(fig, theme_name=theme, height=430)
        st.plotly_chart(fig, use_container_width=True, theme=None, config=PLOTLY_CONFIG, key=f"{key_prefix}_0")
        return

    cols = st.columns(2, gap="medium")
    for idx, fig_dict in enumerate(figures_json):
        fig = go.Figure(fig_dict)
        apply_plotly_theme(fig, theme_name=theme, height=400)
        with cols[idx % 2]:
            st.plotly_chart(
                fig,
                use_container_width=True,
                theme=None,
                config=PLOTLY_CONFIG,
                key=f"{key_prefix}_{idx}",
            )


def _render_media_card(media: dict[str, Any], lang: str) -> tuple[str, str] | None:
    """Affiche une illustration astronomique pertinente avec sa légende et sa source."""
    if not media or not media.get("id"):
        return None
    img_bytes, src_label, src_url, _is_photo = fetch_media_image(
        topic_id=str(media["id"]),
        wiki_en=str(media.get("wiki_en") or ""),
        wiki_fr=str(media.get("wiki_fr") or ""),
        nasa_q=str(media.get("nasa_q") or ""),
        fallback_style=str(media.get("fallback_style") or "ocean"),
        lang=lang,
    )
    title = str(media.get(f"title_{lang}") or media.get("title_en") or media.get("title_fr") or media["id"])
    caption = str(media.get(f"caption_{lang}") or media.get("caption_en") or media.get("caption_fr") or "")
    img_col, info_col = st.columns([1.05, 1.95], gap="medium")
    with img_col:
        st.image(img_bytes, use_container_width=True)
    with info_col:
        st.markdown(
            f"""
<div class="media-info-card">
  <div class="media-info-tag">{html.escape(t("assistant_media_tag", lang))}</div>
  <div class="media-info-title">{html.escape(title)}</div>
  <div class="media-info-caption">{html.escape(caption)}</div>
  <div class="media-info-credit">
    {html.escape(t("assistant_media_source", lang))} :
    <a href="{html.escape(src_url)}" target="_blank" rel="noopener noreferrer">{html.escape(src_label)} ↗</a>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )
    return src_label, src_url


def _render_sources_section(
    item: dict[str, Any],
    lang: str,
    media_source: tuple[str, str] | None = None,
) -> None:
    """Affiche des badges de sources cliquables et les extraits documentaires consultés."""
    src_info = extract_structured_sources(
        trace_outils=item.get("trace_outils"),
        destination=item.get("destination"),
        lang=lang,
    )
    badges = list(src_info.get("badges") or [])
    if media_source:
        m_label, m_url = media_source
        if not any(b.get("url") == m_url for b in badges):
            badges.append({"label": m_label, "url": m_url, "kind": "media"})

    if badges:
        chips_html = []
        for b in badges:
            kind = html.escape(str(b.get("kind", "doc")))
            url = html.escape(str(b.get("url", "#")))
            lbl = html.escape(str(b.get("label", "")))
            chips_html.append(
                f'<a class="source-chip {kind}" href="{url}" target="_blank" rel="noopener noreferrer">{lbl} ↗</a>'
            )
        st.markdown(
            f'<div class="sources-strip"><span class="sources-label">{html.escape(t("assistant_sources_label", lang))} :</span>{"".join(chips_html)}</div>',
            unsafe_allow_html=True,
        )

    excerpts = src_info.get("excerpts") or []
    if excerpts:
        with st.expander(t("assistant_sources_expander", lang, count=len(excerpts)), expanded=False):
            for ex in excerpts:
                meta_bits = []
                if ex.get("page"):
                    meta_bits.append(t("assistant_source_page", lang, page=ex["page"]))
                if isinstance(ex.get("score"), (int, float)):
                    meta_bits.append(t("assistant_source_score", lang, score=float(ex["score"])))
                meta_txt = f" — {' · '.join(meta_bits)}" if meta_bits else ""
                body_txt = str(ex.get("texte") or "")
                body_html = f'<div class="source-excerpt-body">{html.escape(body_txt)}</div>' if body_txt else ""
                st.markdown(
                    f"""
<div class="source-excerpt-card">
  <div class="source-excerpt-head">
    {html.escape(str(ex.get("title") or ex.get("source")))}{html.escape(meta_txt)}
    <a href="{html.escape(str(ex.get("url") or "#"))}" target="_blank" rel="noopener noreferrer">{html.escape(t("assistant_source_open", lang))} ↗</a>
  </div>
  {body_html}
</div>
""",
                    unsafe_allow_html=True,
                )


def _render_message_details(
    item: dict[str, Any],
    lang: str,
    theme: str,
    msg_idx: int,
    body_text: str | None = None,
    followups: list[str] | None = None,
) -> tuple[str | None, Any]:
    """Affiche l'illustration, les figures, les boutons de relance cliquables, le lecteur audio et les sources."""
    # Illustration astronomique pertinente (si la question/réponse porte sur un objet céleste et sans dashboard)
    figures_json = item.get("figures") or []
    media_source: tuple[str, str] | None = None
    if item.get("media") and not figures_json:
        media_source = _render_media_card(item["media"], lang=lang)

    # Figures et dashboard HTML exporté
    if figures_json:
        _render_figures_grid(figures_json, theme=theme, key_prefix=f"msg_{msg_idx}_fig")

    dashboard_path = item.get("dashboard")
    if dashboard_path and Path(dashboard_path).exists():
        html_bytes = Path(dashboard_path).read_bytes()
        dl_col, prev_col = st.columns([1.2, 2.0])
        with dl_col:
            st.download_button(
                label=t("assistant_download_dashboard", lang),
                data=html_bytes,
                file_name=Path(dashboard_path).name,
                mime="text/html",
                type="primary",
                use_container_width=True,
                key=f"dl_dash_{msg_idx}",
            )
        with prev_col:
            st.caption(f"HTML : `{dashboard_path}`")

    # Boutons de relance cliquables (uniquement affichés sous la dernière réponse de l'assistant)
    clicked_followup: str | None = None
    followup_holder = None
    if followups:
        followup_holder = st.empty()
        with followup_holder.container():
            st.markdown('<div class="assistant-followups-marker"></div>', unsafe_allow_html=True)
            for f_idx, fq in enumerate(followups):
                if st.button(
                    _escape_button_markdown(fq),
                    key=f"followup_btn_{msg_idx}_{f_idx}",
                    use_container_width=True,
                ):
                    clicked_followup = fq

    _render_audio_player(
        body_text if body_text is not None else item.get("content", ""),
        lang=lang,
        msg_idx=msg_idx,
    )

    if SHOW_SOURCES_AND_CALCULATIONS:
        # Sources structurées (badges cliquables + extraits RAG)
        _render_sources_section(item, lang=lang, media_source=media_source)

        # Détails techniques LangGraph / MCP / DataViz (pour transparence & soutenance)
        dest = item.get("destination")
        raison = item.get("raisonnement_routeur")
        if dest or raison:
            st.caption(f"**{t('assistant_router_branch', lang)} :** `{dest or '—'}` — {raison or ''}")

        trace_outils = item.get("trace_outils") or []
        if trace_outils:
            with st.expander(
                t("assistant_mcp_trace_expander", lang, count=len(trace_outils)),
                expanded=False,
            ):
                for idx_t, tr in enumerate(trace_outils, start=1):
                    args_str = json.dumps(tr.get("arguments", {}), ensure_ascii=False)
                    st.markdown(f"**{idx_t}. `{tr.get('outil', 'outil')}`** (`{args_str}`)")
                    if tr.get("resultat"):
                        st.code(str(tr["resultat"])[:1400], language="text")

        reco = item.get("recommandation")
        if reco:
            with st.expander(t("hitl_reco_expander", lang), expanded=False):
                if isinstance(reco, dict) and reco.get("raisonnement"):
                    st.markdown(f"**{t('hitl_reasoning_label', lang)} :** {reco['raisonnement']}")
                st.json(reco)

        if item.get("code"):
            with st.expander(t("hitl_code_expander", lang), expanded=False):
                st.code(item["code"], language="python")

        if item.get("journal"):
            with st.expander(t("hitl_log_expander", lang), expanded=False):
                for ligne in item["journal"]:
                    st.markdown(f"- {ligne}")

    return clicked_followup, followup_holder


def _render_human_validation_panel(lang: str, theme: str) -> None:
    """Affiche l'écran de pause `interrupt` LangGraph (validation humaine avant export HTML)."""
    inter = st.session_state.get("interruption")
    if not inter:
        return

    st.warning(t("hitl_warning", lang))

    etat_int = inter.get("etat") or {}
    payload = inter.get("payload") or {}
    figures_json = etat_int.get("figures") or []
    reco = etat_int.get("recommandation") or payload.get("recommandation")
    code = etat_int.get("code") or payload.get("code") or ""
    journal = etat_int.get("journal") or payload.get("journal") or []

    # Routage + raisonnement
    if etat_int.get("raisonnement_routeur"):
        st.caption(
            f"**{t('assistant_router_branch', lang)} :** `visualisation` — {etat_int['raisonnement_routeur']}"
        )

    # Aperçu interactif des figures Plotly
    if figures_json:
        st.subheader(t("hitl_preview_title", lang, count=len(figures_json)))
        _render_figures_grid(figures_json, theme=theme, key_prefix="hitl_preview_fig")

    # Recommandation JSON (CoT), code isolé et journal de réparation
    if reco:
        with st.expander(t("hitl_reco_expander", lang), expanded=True):
            if isinstance(reco, dict) and reco.get("raisonnement"):
                st.markdown(f"**{t('hitl_reasoning_label', lang)} :** {reco['raisonnement']}")
            st.json(reco)

    c_code, c_log = st.columns([1.4, 1.0], gap="medium")
    with c_code:
        if code:
            with st.expander(t("hitl_code_expander", lang), expanded=False):
                st.code(code, language="python")
    with c_log:
        if journal:
            with st.expander(t("hitl_log_expander", lang), expanded=True):
                for ligne in journal:
                    st.markdown(f"- {ligne}")

    # Actions humaines : Valider (Command(resume="ok")) ou Refuser avec remarque (Command(resume=remarque))
    col_ok, col_fb = st.columns([1.0, 2.2], gap="medium")
    with col_ok:
        st.markdown('<div style="height: 28px;"></div>', unsafe_allow_html=True)
        approve_clicked = st.button(
            t("hitl_approve_btn", lang),
            type="primary",
            use_container_width=True,
            key="btn_hitl_approve",
        )
    with col_fb:
        with st.form("hitl_feedback_form", border=False):
            fb_in, fb_btn = st.columns([3.0, 1.2], gap="small")
            with fb_in:
                remarque = st.text_input(
                    t("hitl_feedback_label", lang),
                    placeholder=t("hitl_feedback_placeholder", lang),
                )
            with fb_btn:
                st.markdown('<div style="height: 28px;"></div>', unsafe_allow_html=True)
                reject_clicked = st.form_submit_button(
                    t("hitl_reject_btn", lang),
                    use_container_width=True,
                )

    if approve_clicked:
        _resume_graph("ok", lang=lang)
    elif reject_clicked:
        if not remarque.strip():
            st.info(t("hitl_feedback_required", lang))
        else:
            user_idx = len(st.session_state.historique_ui)
            st.session_state.historique_ui.append(
                {
                    "role": "user",
                    "content": f"{t('hitl_feedback_prefix', lang)} {remarque.strip()}",
                    "timestamp": _now_iso(),
                }
            )
            _save_current_conversation()
            _resume_graph(remarque.strip(), lang=lang, user_msg_idx=user_idx)


def _handle_graph_result(res: dict[str, Any], lang: str, question: str = "") -> None:
    """Met à jour l'état UI à partir du résultat d'une exécution ou reprise du StateGraph."""
    st.session_state.dernier_etat = {
        "destination": res.get("destination"),
        "raisonnement_routeur": res.get("raisonnement_routeur"),
        "resume_conversation": res.get("resume_conversation", ""),
    }

    int_payload = _extract_interrupt_payload(res)
    if int_payload is not None:
        st.session_state.interruption = {
            "payload": int_payload,
            "etat": {
                "destination": res.get("destination", "visualisation"),
                "raisonnement_routeur": res.get("raisonnement_routeur", ""),
                "recommandation": res.get("recommandation"),
                "figures": res.get("figures") or [],
                "code": res.get("code", ""),
                "journal": res.get("journal") or [],
                "trace_outils": res.get("trace_outils") or [],
            },
        }
        return

    st.session_state.interruption = None
    texte_ai = _extract_last_ai_message(res) or t("assistant_no_answer", lang)
    body_ai, followups_ai = _extract_followups_from_text(texte_ai)
    figs = res.get("figures") or []
    q_ref = question or next(
        (str(m.get("content", "")) for m in reversed(st.session_state.get("historique_ui") or []) if m.get("role") == "user"),
        "",
    )
    media = detect_relevant_media(question=q_ref, answer=body_ai, has_figures=bool(figs))
    st.session_state.historique_ui.append(
        {
            "role": "assistant",
            "content": texte_ai,
            "followups": followups_ai,
            "destination": res.get("destination"),
            "raisonnement_routeur": res.get("raisonnement_routeur"),
            "trace_outils": res.get("trace_outils") or [],
            "recommandation": res.get("recommandation"),
            "figures": figs,
            "code": res.get("code", ""),
            "journal": res.get("journal") or [],
            "dashboard": res.get("dashboard"),
            "media": media,
        }
    )
    _save_current_conversation()


def _stream_graph_with_status(
    entree: Any,
    cfg: dict[str, Any],
    status_box,
    lang: str,
    wait_placeholder=None,
    wait_title: str | None = None,
    on_tick=None,
    start_time: float | None = None,
) -> dict[str, Any]:
    """Exécute le graphe LangGraph en streamant les étapes en direct dans `st.status` et l'animation."""
    anim_title = wait_title or t("wait_anim_title", lang)
    t_start = start_time if start_time is not None else time.perf_counter()

    def _push_step(step_msg: str) -> None:
        status_box.write(step_msg)
        if wait_placeholder is not None:
            wait_placeholder.markdown(
                render_waiting_animation_html(anim_title, step_msg),
                unsafe_allow_html=True,
            )

    _push_step(t("tx_step_init", lang))

    def _execute_once() -> dict[str, Any]:
        graphe = _get_compiled_graph()
        if on_tick is not None:
            on_tick(time.perf_counter() - t_start)
        loop = _get_background_loop()
        if loop.is_closed():
            _get_background_loop.clear()
            _get_compiled_graph.clear()
            loop = _get_background_loop()
            graphe = _get_compiled_graph()

        progress_q: queue.Queue[str] = queue.Queue()

        async def _run_stream() -> dict[str, Any]:
            interrupt_items: list[Any] = []
            async for update in graphe.astream(entree, config=cfg, stream_mode="updates"):
                if not isinstance(update, dict):
                    continue
                for node_name, node_out in update.items():
                    if node_name == "__interrupt__":
                        interrupt_items = list(node_out) if isinstance(node_out, (list, tuple)) else [node_out]
                        progress_q.put(t("tx_step_interrupt", lang))
                    elif node_name == "resumer_historique":
                        progress_q.put(t("tx_step_mem_done", lang))
                    elif node_name == "routeur" and isinstance(node_out, dict):
                        dest = node_out.get("destination", "analyse")
                        branch_key = {
                            "documentation": "tx_step_branch_doc",
                            "analyse": "tx_step_branch_analyse",
                            "visualisation": "tx_step_branch_viz",
                        }.get(dest, "tx_step_branch_generic")
                        desc = t(branch_key, lang, dest=dest)
                        progress_q.put(t("tx_step_2_prefix", lang, desc=desc))
                    elif node_name in ("documentation", "analyse"):
                        progress_q.put(t("tx_step_3_done", lang))
                    elif node_name == "visualisation" and isinstance(node_out, dict):
                        n_figs = len(node_out.get("figures") or [])
                        if n_figs:
                            progress_q.put(t("tx_step_3_viz_ok", lang, count=n_figs))
                        else:
                            progress_q.put(t("tx_step_3_viz_fail", lang))
                    elif node_name == "export":
                        progress_q.put(t("tx_step_export_done", lang))

            snapshot = await graphe.aget_state(cfg)
            final_state = dict(snapshot.values) if snapshot and snapshot.values else {}
            if interrupt_items:
                final_state["__interrupt__"] = interrupt_items
            elif snapshot and getattr(snapshot, "tasks", None):
                collected = []
                for task in snapshot.tasks:
                    for intr in getattr(task, "interrupts", ()) or ():
                        collected.append(intr)
                if collected:
                    final_state["__interrupt__"] = collected
            return final_state

        future = asyncio.run_coroutine_threadsafe(_run_stream(), loop)
        last_tick = time.perf_counter()
        while not future.done():
            try:
                msg = progress_q.get(timeout=0.05)
                _push_step(msg)
            except queue.Empty:
                pass
            if on_tick is not None:
                now = time.perf_counter()
                if now - last_tick >= 0.1:
                    on_tick(now - t_start)
                    last_tick = now
        while not progress_q.empty():
            try:
                _push_step(progress_q.get_nowait())
            except queue.Empty:
                break
        return future.result()

    try:
        return _execute_once()
    except RuntimeError as exc:
        if "event loop is closed" in str(exc).lower():
            _get_background_loop.clear()
            _get_compiled_graph.clear()
            return _execute_once()
        raise


def _invoke_graph(
    question: str,
    lang: str,
    timestamp: str | None = None,
    user_msg_idx: int | None = None,
) -> None:
    """Envoie la question au StateGraph LangGraph avec chronomètre temps réel et animation d'attente."""
    cfg = {"configurable": {"thread_id": st.session_state.thread_id}}
    t0 = time.perf_counter()

    with st.chat_message("user", avatar=get_user_avatar_image(64)):
        user_msg_placeholder = st.empty()
        user_msg_placeholder.markdown(
            _render_user_message_html(
                question,
                lang=lang,
                timestamp=timestamp,
                wait_time_s=0.0,
                running=True,
                failed=False,
            ),
            unsafe_allow_html=True,
        )

    def _update_timer(elapsed_s: float) -> None:
        user_msg_placeholder.markdown(
            _render_user_message_html(
                question,
                lang=lang,
                timestamp=timestamp,
                wait_time_s=elapsed_s,
                running=True,
                failed=False,
            ),
            unsafe_allow_html=True,
        )

    wait_placeholder = st.empty()
    wait_placeholder.markdown(
        render_waiting_animation_html(t("wait_anim_title", lang), t("wait_anim_sub", lang)),
        unsafe_allow_html=True,
    )

    with st.status(t("tx_title_query", lang), expanded=False) as status_box:
        try:
            res = _stream_graph_with_status(
                {"messages": [HumanMessage(content=question)]},
                cfg=cfg,
                status_box=status_box,
                lang=lang,
                wait_placeholder=wait_placeholder,
                wait_title=t("wait_anim_title", lang),
                on_tick=_update_timer,
                start_time=t0,
            )
            elapsed_final = time.perf_counter() - t0
            user_msg_placeholder.markdown(
                _render_user_message_html(
                    question,
                    lang=lang,
                    timestamp=timestamp,
                    wait_time_s=elapsed_final,
                    running=False,
                    failed=False,
                ),
                unsafe_allow_html=True,
            )
            _store_user_wait_time(user_msg_idx, elapsed_final, failed=False)
            wait_placeholder.empty()
            status_box.update(label=t("tx_step_3_done", lang), state="complete", expanded=False)
            _handle_graph_result(res, lang=lang, question=question)
            _save_current_conversation()
        except Exception as exc:  # noqa: BLE001
            elapsed_final = time.perf_counter() - t0
            user_msg_placeholder.markdown(
                _render_user_message_html(
                    question,
                    lang=lang,
                    timestamp=timestamp,
                    wait_time_s=elapsed_final,
                    running=False,
                    failed=True,
                ),
                unsafe_allow_html=True,
            )
            _store_user_wait_time(user_msg_idx, elapsed_final, failed=True)
            wait_placeholder.empty()
            status_box.update(label=str(exc), state="error", expanded=True)
            st.session_state.interruption = None
            st.session_state.historique_ui.append(
                {
                    "role": "assistant",
                    "content": t("assistant_graph_error", lang, error=str(exc)),
                }
            )
            _save_current_conversation()
    st.rerun()


def _resume_graph(decision: str, lang: str, user_msg_idx: int | None = None) -> None:
    """Reprend le StateGraph après `interrupt` via `Command(resume=decision)`."""
    cfg = {"configurable": {"thread_id": st.session_state.thread_id}}
    t0 = time.perf_counter()
    title_key = "tx_title_export" if decision == "ok" else "tx_title_regen"
    init_step = t("tx_step_export_init", lang) if decision == "ok" else t("tx_step_regen_init", lang)
    wait_placeholder = st.empty()
    wait_placeholder.markdown(
        render_waiting_animation_html(t(title_key, lang), init_step),
        unsafe_allow_html=True,
    )
    with st.status(t(title_key, lang), expanded=False) as status_box:
        try:
            res = _stream_graph_with_status(
                Command(resume=decision),
                cfg=cfg,
                status_box=status_box,
                lang=lang,
                wait_placeholder=wait_placeholder,
                wait_title=t(title_key, lang),
                start_time=t0,
            )
            if user_msg_idx is not None:
                _store_user_wait_time(user_msg_idx, time.perf_counter() - t0, failed=False)
            wait_placeholder.empty()
            status_box.update(label=t("tx_step_export_done", lang), state="complete", expanded=False)
            _handle_graph_result(res, lang=lang)
            _save_current_conversation()
        except Exception as exc:  # noqa: BLE001
            if user_msg_idx is not None:
                _store_user_wait_time(user_msg_idx, time.perf_counter() - t0, failed=True)
            wait_placeholder.empty()
            status_box.update(label=str(exc), state="error", expanded=True)
            st.session_state.interruption = None
            st.session_state.historique_ui.append(
                {
                    "role": "assistant",
                    "content": t("assistant_graph_error", lang, error=str(exc)),
                }
            )
            _save_current_conversation()
    st.rerun()


def render_assistant(df: pd.DataFrame, dataset_meta: dict) -> None:
    """Affiche la page principale de l'Assistant IA (LangGraph + MCP + RAG + ReAct + DataViz HITL)."""
    del df  # Toutes les données sont accédées via le serveur MCP dans src/graph.py
    lang = get_lang()
    theme = get_theme()
    total_str = format_int(dataset_meta["rows"], lang)

    # Barre d'infos discrète en haut à droite : badge LangGraph & MCP en petit + modèle & thread_id
    active_model = os.getenv("LLM_MODEL") or t("assistant_model_unconfigured", lang)
    short_tid = f"{st.session_state.thread_id[:12]}…"
    hero_html = render_cosmic_hero_html(
        title=t("assistant_title", lang),
        subtitle=t("assistant_subtitle", lang, total=total_str),
        theme=theme,
        variant="assistant",
    )
    st.markdown(
        f"""
<div class="assistant-top-meta">
  <span class="assistant-tech-pill">{html.escape(t("assistant_tech_tag", lang))}</span>
  <span class="assistant-meta-pill">
    <span class="live-dot" aria-hidden="true"></span>
    {html.escape(t("assistant_model_label", lang))} : <code>{html.escape(active_model)}</code>
  </span>
  <span class="assistant-meta-pill">
    <code>thread_id</code> : <code>{html.escape(short_tid)}</code>
  </span>
</div>
{hero_html}
""",
        unsafe_allow_html=True,
    )

    # Barre d'outils locale : Nouvelle conversation et Historique
    _, tb_new, tb_hist = st.columns([3.1, 1.15, 0.9])
    with tb_new:
        if st.button(t("assistant_new_session", lang), use_container_width=True, key="btn_reset_chat"):
            _save_current_conversation()
            st.session_state.thread_id = str(uuid.uuid4())
            st.session_state.historique_ui = []
            st.session_state.interruption = None
            st.session_state.dernier_etat = None
            st.session_state["question_preremplie"] = None
            st.rerun()
    with tb_hist:
        _save_current_conversation()
        with st.popover(t("assistant_history_btn", lang), use_container_width=True):
            st.markdown(f"**{t('assistant_history_title', lang)}**")
            convs = st.session_state.get("conversations_history") or {}
            if not convs:
                st.caption(t("assistant_history_empty", lang))
            else:
                ordered = sorted(
                    convs.values(),
                    key=lambda c: c.get("updated_at", ""),
                    reverse=True,
                )
                for conv in ordered:
                    cid = conv["thread_id"]
                    is_current = cid == st.session_state.thread_id
                    title = conv.get("title") or cid[:12]
                    if len(title) > 48:
                        title = title[:47] + "…"
                    n_msgs = len(conv.get("historique_ui") or [])
                    ts_label = _format_timestamp(conv.get("updated_at") or conv.get("created_at"), lang)
                    btn_label = f"● {title}" if is_current else title
                    if st.button(
                        btn_label,
                        key=f"hist_conv_{cid}",
                        use_container_width=True,
                        type="primary" if is_current else "secondary",
                    ):
                        if not is_current:
                            _load_conversation(cid)
                    meta_parts = [p for p in [ts_label, t("assistant_history_messages", lang, count=n_msgs)] if p]
                    if is_current:
                        meta_parts.append(t("assistant_history_current", lang))
                    st.markdown(
                        f'<div class="hist-item-meta">{html.escape(" · ".join(meta_parts))}</div>',
                        unsafe_allow_html=True,
                    )

    # Mémoire contexte long (affichée si le résumé automatique a été déclenché)
    dernier_etat = st.session_state.get("dernier_etat") or {}
    resume_conv = dernier_etat.get("resume_conversation")
    if resume_conv:
        with st.expander(t("assistant_memory_summary_expander", lang), expanded=False):
            st.markdown(resume_conv)

    # Historique de la conversation (avatars personnalisés : logo de l'onglet pour l'assistant)
    assistant_avatar = get_app_logo_image(64)
    user_avatar = get_user_avatar_image(64)
    has_interruption = bool(st.session_state.get("interruption"))
    last_idx = len(st.session_state.historique_ui) - 1
    clicked_followup: str | None = None
    followup_placeholder = None

    for idx, item in enumerate(st.session_state.historique_ui):
        avatar_img = assistant_avatar if item["role"] == "assistant" else user_avatar
        with st.chat_message(item["role"], avatar=avatar_img):
            if item["role"] == "assistant":
                body_text, followups = _split_assistant_content(item)
                st.markdown(_sanitize_assistant_markdown(body_text), unsafe_allow_html=True)
                is_latest_assistant = (idx == last_idx) and not has_interruption
                chosen, fp_holder = _render_message_details(
                    item,
                    lang=lang,
                    theme=theme,
                    msg_idx=idx,
                    body_text=body_text,
                    followups=followups if is_latest_assistant else [],
                )
                if chosen:
                    clicked_followup = chosen
                if fp_holder is not None:
                    followup_placeholder = fp_holder
            else:
                st.markdown(
                    _render_user_message_html(
                        item["content"],
                        lang=lang,
                        timestamp=item.get("timestamp"),
                        wait_time_s=item.get("wait_time_s"),
                        running=False,
                        failed=(item.get("wait_status") == "error"),
                    ),
                    unsafe_allow_html=True,
                )

    # Si une validation humaine (interrupt LangGraph) est en attente, afficher le panneau HITL
    if has_interruption:
        _render_human_validation_panel(lang=lang, theme=theme)
        return

    # Barre de saisie améliorée (conteneur mis en valeur + icône de recherche + bouton dégradé)
    st.markdown('<div class="assistant-search-marker"></div>', unsafe_allow_html=True)
    with st.form("assistant_search_form", clear_on_submit=True, border=False):
        s_col, b_col = st.columns([5.0, 1.15], gap="small")
        with s_col:
            question_saisie = st.text_input(
                t("assistant_chat_placeholder", lang),
                placeholder=t("assistant_chat_placeholder", lang),
                label_visibility="collapsed",
            )
        with b_col:
            submitted = st.form_submit_button(
                f"{t('assistant_send_btn', lang)}  →",
                type="primary",
                use_container_width=True,
            )

    # Exemples couvrant les 3 branches du graphe (Documentation RAG, Analyse ReAct, Visualisation Dashboard)
    quick_placeholder = st.empty()
    clicked_prompt: str | None = None
    if not st.session_state.historique_ui:
        with quick_placeholder.container():
            st.caption(t("assistant_quick_title", lang))
            quick_prompts = [
                (t("quick_1_label", lang), t("quick_1_prompt", lang)),
                (t("quick_2_label", lang), t("quick_2_prompt", lang)),
                (t("quick_3_label", lang), t("quick_3_prompt", lang)),
            ]
            q_cols = st.columns(3)
            for col_idx, (label, prompt_text) in enumerate(quick_prompts):
                with q_cols[col_idx]:
                    if st.button(
                        label,
                        use_container_width=True,
                        help=prompt_text,
                        key=f"quick_prompt_{col_idx}",
                    ):
                        clicked_prompt = prompt_text

    question_pre = st.session_state.pop("question_preremplie", None)
    question = clicked_followup or clicked_prompt or question_pre or (question_saisie if submitted else None)

    if question and str(question).strip():
        quick_placeholder.empty()
        if followup_placeholder is not None:
            followup_placeholder.empty()
        clean_q = str(question).strip()
        ts_now = _now_iso()
        user_idx = len(st.session_state.historique_ui)
        st.session_state.historique_ui.append({"role": "user", "content": clean_q, "timestamp": ts_now})
        _save_current_conversation()
        _invoke_graph(clean_q, lang=lang, timestamp=ts_now, user_msg_idx=user_idx)
