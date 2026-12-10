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
from ui_actions import (
    build_clean_markdown_export,
    build_response_action_bar_html,
    load_shared_response,
    save_feedback,
    save_shared_response,
)
from ui_visuals import (
    render_ai_svg_diagram_card_html,
    render_assistant_markdown_with_visuals,
    render_schema_meta_block_html,
    render_section_divider_html,
    strip_visual_blocks_for_speech,
)
from web_media import (
    search_verified_diagram,
    search_verified_image,
    source_is_relevant_to_question,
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
    """Nettoie le HTML, les blocs visuels (Mermaid/Chart), les blocs suggestions JSON / `[[...]]`, le Markdown et les symboles astronomiques pour la lecture vocale."""
    cleaned = html.unescape(strip_visual_blocks_for_speech(text or ""))
    cleaned = re.sub(r"```suggestions\s*[\s\S]*?```", " ", cleaned, flags=re.I)
    cleaned = re.sub(r'\{\s*"suggestions"\s*:\s*\[[\s\S]*?\]\s*\}', " ", cleaned, flags=re.I)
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
_FOLLOWUP_SUGGESTIONS_FENCE_RE = re.compile(r"```suggestions\s*([\s\S]*?)```", flags=re.I)
_FOLLOWUP_SUGGESTIONS_JSON_RE = re.compile(r'\{\s*"suggestions"\s*:\s*\[[\s\S]*?\]\s*\}', flags=re.I)
_FOLLOWUP_BRACKET_RE = re.compile(r"\[\[\s*(.*?)\s*\]\]", flags=re.S)
_FOLLOWUP_FORBIDDEN_PREFIX_RE = re.compile(
    r"^(?:tu\s+(?:aimerais|voudrais|serais|veux|souhaites|peux|savais)|"
    r"est[- ]ce\s+que\s+tu\b|[çc]a\s+te\s+dirait\b|voudrais[- ]tu\b|aimerais[- ]tu\b|"
    r"would\s+you\s+like\b|do\s+you\s+want\b)",
    flags=re.I,
)
_MD_ESCAPE_RE = re.compile(r"([\\*_`$~\[\]])")


def _extract_followups_from_text(text: str) -> tuple[str, list[str]]:
    """Extrait les questions suggérées JSON (`suggestions`) ou legacy `[[...]]` et retourne `(corps, suggestions)`."""
    if not text:
        return "", []
    seen: set[str] = set()
    followups: list[str] = []

    def _push_candidate(raw_q: str) -> None:
        if len(followups) >= 3:
            return
        q = re.sub(r"</?(?:u|strong|b|em|i)\b[^>]*>", "", str(raw_q or ""), flags=re.I)
        q = re.sub(r"\s+", " ", q).strip().strip("\"'«»“” ")
        if not q or len(q) > 70 or _FOLLOWUP_FORBIDDEN_PREFIX_RE.match(q):
            return
        key = re.sub(r"\W+", "", q.lower())
        if not key or key in seen:
            return
        seen.add(key)
        followups.append(q)

    # 1. Format JSON structuré ```suggestions\n{"suggestions": [...]}\n```
    for m in _FOLLOWUP_SUGGESTIONS_FENCE_RE.finditer(text):
        try:
            payload = json.loads(m.group(1).strip())
            if isinstance(payload, dict) and isinstance(payload.get("suggestions"), list):
                for item in payload["suggestions"]:
                    _push_candidate(str(item))
        except Exception:
            pass

    # 2. JSON nu {"suggestions": [...]}
    if len(followups) < 3:
        for m in _FOLLOWUP_SUGGESTIONS_JSON_RE.finditer(text):
            try:
                payload = json.loads(m.group(0).strip())
                if isinstance(payload, dict) and isinstance(payload.get("suggestions"), list):
                    for item in payload["suggestions"]:
                        _push_candidate(str(item))
            except Exception:
                pass

    # 3. Compatibilité legacy [[...]] (filtrée contre les préfixes « Tu aimerais… »)
    if len(followups) < 3:
        for m in _FOLLOWUP_BRACKET_RE.finditer(text):
            _push_candidate(m.group(1))

    body = _FOLLOWUP_SUGGESTIONS_FENCE_RE.sub("", text)
    body = _FOLLOWUP_SUGGESTIONS_JSON_RE.sub("", body)
    body = re.sub(r"^[ \t]*(?:[-*•🔘→]\s*|\d+[\.)]\s*)?\[\[.*?\]\][ \t]*$", "", body, flags=re.M | re.S)
    body = _FOLLOWUP_BRACKET_RE.sub("", body)
    body = re.sub(
        r"\n+(?:\*\*)?\s*(?:questions?\s+(?:de\s+relance|sugg[eé]r[eé]es?)|pour\s+aller\s+plus\s+loin|follow[- ]?up\s+questions?)\s*:?\s*(?:\*\*)?\s*$",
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


def _render_response_action_bar(
    *,
    item: dict[str, Any],
    body_text: str,
    question: str,
    lang: str,
    theme: str,
    msg_idx: int,
    image_info: dict[str, Any] | None = None,
    diagram_info: dict[str, Any] | None = None,
    extra_sources: list[dict[str, Any]] | None = None,
) -> bool:
    """Affiche la barre d'actions complète sous la réponse (Écouter/Arrêter, Copier, Partager,
    Régénérer, J'aime/Je n'aime pas, Exporter PDF/Markdown, Plus) et retourne True si Régénérer est cliqué."""
    spoken = _clean_text_for_speech(body_text or "", lang)
    speech_lang = get_speech_locale(lang)
    clean_md = build_clean_markdown_export(
        body_text or "",
        question=question,
        include_question=False,
        extra_sources=extra_sources,
        image_info=image_info,
        diagram_info=diagram_info,
        lang=lang,
    )
    share_id = item.get("share_id") or save_shared_response(question, clean_md, lang=lang)
    item["share_id"] = share_id

    regen_trigger_id = f"regen_{msg_idx}"
    fb_bridge_key = f"fb_{msg_idx}"

    bar_html = build_response_action_bar_html(
        msg_idx=msg_idx,
        question=question,
        body_text=body_text or "",
        spoken_text=spoken,
        speech_lang=speech_lang,
        theme=theme,
        lang=lang,
        share_id=share_id,
        initial_feedback=item.get("feedback") if isinstance(item.get("feedback"), dict) else None,
        image_info=image_info,
        diagram_info=diagram_info,
        extra_sources=extra_sources,
        regen_trigger_id=regen_trigger_id,
        feedback_bridge_key=fb_bridge_key,
        audio_labels={
            "listen": t("assistant_audio_listen", lang),
            "pause": t("assistant_audio_pause", lang),
            "resume": t("assistant_audio_resume", lang),
            "playing": t("assistant_audio_playing", lang),
            "unsupported": t("assistant_audio_unsupported", lang),
            "stop": t("assistant_audio_stop", lang),
        },
    )
    components.html(bar_html, height=48, scrolling=False)

    # Pont caché (visually hidden) pour déclencher Régénérer dans Streamlit sans polluer l'interface
    regen_clicked = False
    with st.container():
        st.markdown(
            f'<div class="ai-action-bridge-marker" data-regen-bridge="{html.escape(regen_trigger_id, quote=True)}"></div>',
            unsafe_allow_html=True,
        )
        if st.button("regen", key=f"hidden_regen_btn_{msg_idx}"):
            regen_clicked = True

    # Pont caché pour enregistrer le feedback anonyme côté backend (zéro donnée personnelle)
    with st.container():
        st.markdown(
            f'<div class="ai-action-bridge-marker" data-fb-bridge="{html.escape(fb_bridge_key, quote=True)}"></div>',
            unsafe_allow_html=True,
        )
        with st.form(f"hidden_fb_form_{msg_idx}", clear_on_submit=True, border=False):
            raw_fb = st.text_input("fb_payload", key=f"hidden_fb_in_{msg_idx}", label_visibility="collapsed")
            fb_submitted = st.form_submit_button("fb_send")
            if fb_submitted and raw_fb:
                try:
                    fb_obj = json.loads(raw_fb)
                    if isinstance(fb_obj, dict):
                        rec = save_feedback(
                            str(fb_obj.get("response_key") or share_id),
                            str(fb_obj.get("rating") or "none"),
                            reason=str(fb_obj.get("reason") or ""),
                            comment=str(fb_obj.get("comment") or ""),
                            topic=str(fb_obj.get("topic") or question[:100]),
                        )
                        item["feedback"] = rec
                        _save_current_conversation()
                except Exception:  # noqa: BLE001
                    pass

    return regen_clicked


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


def _render_web_or_ai_image_block(
    question: str,
    media: dict[str, Any] | None,
    lang: str,
    *,
    source_ref_num: int | None = None,
    meta_out: dict[str, Any] | None = None,
) -> tuple[str, str] | None:
    """RÈGLE 2 : affiche une vraie image sourcée (Wikimedia Commons / NASA, HTTP 200 + licence),
    ou l'image générée en repli avec badge explicite « Image générée par IA »."""
    topic_id = str(media.get("id") or "") if isinstance(media, dict) else ""
    res = search_verified_image(question=question, topic_id=topic_id, lang=lang)
    if not res or not res.get("bytes"):
        return None
    if meta_out is not None:
        meta_out.update(
            {
                "caption": str(res.get("caption") or "").strip(),
                "source_name": str(res.get("source_name") or "").strip(),
                "source_url": str(res.get("source_url") or "").strip(),
                "image_url": str(res.get("image_url") or res.get("url") or "").strip(),
                "license": str(res.get("license") or "").strip(),
            }
        )

    img_bytes = res["bytes"]
    caption = str(res.get("caption") or "").strip()
    is_gen = bool(res.get("generated"))
    src_name = str(res.get("source_name") or "")
    src_url = str(res.get("source_url") or "")
    lic = str(res.get("license") or "")
    ref_badge = f" [{source_ref_num}]" if source_ref_num and not is_gen else ""

    img_col, info_col = st.columns([1.05, 1.95], gap="medium")
    with img_col:
        st.image(img_bytes, use_container_width=True)
    with info_col:
        if is_gen:
            model_lbl = str(res.get("model_label") or "moteur graphique ExoStudio")
            badge_txt = f"Image générée par IA ({model_lbl})"
            st.markdown(
                f'<div class="media-info-card">'
                f'<div class="ai-gen-badge">{html.escape(badge_txt)}</div>'
                f'<div class="media-info-caption">{html.escape(caption)}</div>'
                f'<div class="media-info-credit">{html.escape(badge_txt)}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )
            return ("__generated__", "")

        lic_html = f' · Licence : <span>{html.escape(lic)}</span>' if lic else ""
        st.markdown(
            f'<div class="media-info-card">'
            f'<div class="media-info-tag">{html.escape(t("assistant_media_tag", lang))}</div>'
            f'<div class="media-info-caption">{html.escape(caption)}</div>'
            f'<div class="media-info-credit">Source : '
            f'<a href="{html.escape(src_url, quote=True)}" target="_blank" rel="noopener noreferrer">'
            f'{html.escape(src_name)}{html.escape(ref_badge)} ↗</a>{lic_html}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )
        return (f"{src_name} ({lic})" if lic else src_name, src_url)


def _render_web_or_ai_diagram_block(
    question: str,
    media: dict[str, Any] | None,
    lang: str,
    *,
    source_ref_num: int | None = None,
    do_render: bool = True,
    meta_out: dict[str, Any] | None = None,
) -> tuple[str, str] | None:
    """RÈGLE 3 : affiche un vrai schéma pédagogique libre (Wikimedia Commons), un lien si licence non libre,
    ou un schéma SVG étiqueté généré avec badge « Schéma généré par l'IA »."""
    topic_id = str(media.get("id") or "") if isinstance(media, dict) else ""
    diag = search_verified_diagram(question=question, topic_id=topic_id, lang=lang)
    if not diag:
        return None
    if meta_out is not None:
        meta_out.update(
            {
                "caption": str(diag.get("caption") or "").strip(),
                "description": str(diag.get("description") or "").strip(),
                "source_name": str(diag.get("source_name") or "").strip(),
                "source_url": str(diag.get("source_url") or "").strip(),
                "image_url": str(diag.get("image_url") or diag.get("url") or "").strip(),
                "svg": str(diag.get("svg") or "").strip(),
                "elements": list(diag.get("elements") or []),
                "is_ai_generated": bool(diag.get("kind") == "ai_svg"),
            }
        )
    if not do_render:
        return ("__probe__", "")

    kind = diag.get("kind")
    uid_diag = f"diag_{abs(hash(question)) % 100000}"
    if kind == "web_diagram" and diag.get("bytes"):
        caption = str(diag.get("caption") or "")
        desc = str(diag.get("description") or "")
        src_name = str(diag.get("source_name") or "Wikimedia Commons")
        src_url = str(diag.get("source_url") or "")
        lic = str(diag.get("license") or "")
        ref_badge = f"[{source_ref_num}]" if source_ref_num else ""
        st.image(diag["bytes"], use_container_width=True)
        st.markdown(
            render_schema_meta_block_html(
                legend=caption,
                description=desc,
                desc_id=f"desc-{uid_diag}",
                source_name=src_name,
                source_url=src_url,
                license_name=lic,
                source_ref=ref_badge,
                is_ai_generated=False,
                lang=lang,
            ),
            unsafe_allow_html=True,
        )
        return (f"{src_name} ({lic})" if lic else src_name, src_url)

    if kind == "external_link" and diag.get("source_url"):
        caption = str(diag.get("caption") or diag.get("title") or "Schéma pédagogique externe")
        desc = str(diag.get("description") or "")
        src_name = str(diag.get("source_name") or "Source")
        src_url = str(diag.get("source_url") or "")
        st.markdown(
            render_schema_meta_block_html(
                legend=caption,
                description=desc,
                desc_id=f"desc-{uid_diag}",
                source_name=src_name,
                source_url=src_url,
                is_ai_generated=False,
                lang=lang,
            ),
            unsafe_allow_html=True,
        )
        return (src_name, src_url)

    if kind == "ai_svg" and diag.get("svg"):
        badge_lbl = "AI-generated diagram" if lang == "en" else "Schéma généré par l'IA"
        st.markdown(
            render_ai_svg_diagram_card_html(
                diag["svg"],
                str(diag.get("caption") or ""),
                description=str(diag.get("description") or ""),
                uid=uid_diag,
                badge_label=badge_lbl,
                source_ref="[1]",
                lang=lang,
            ),
            unsafe_allow_html=True,
        )
        return ("__ai_svg__", "")

    return None


def _render_media_card(
    media: dict[str, Any] | None,
    lang: str,
    *,
    source_ref_num: int | None = None,
    strict_verified: bool = False,
) -> tuple[str, str] | None:
    """Affiche une illustration astronomique fiable avec légende d'une ligne et crédit (`target="_blank" rel="noopener noreferrer"`)."""
    if not media or not media.get("id"):
        return None
    img_bytes, src_label, src_url, is_photo = fetch_media_image(
        topic_id=str(media["id"]),
        wiki_en=str(media.get("wiki_en") or ""),
        wiki_fr=str(media.get("wiki_fr") or ""),
        nasa_q=str(media.get("nasa_q") or ""),
        fallback_style=str(media.get("fallback_style") or "ocean"),
        lang=lang,
    )
    if strict_verified and not is_photo:
        return None
    title = str(media.get(f"title_{lang}") or media.get("title_en") or media.get("title_fr") or media["id"])
    caption = str(media.get(f"caption_{lang}") or media.get("caption_en") or media.get("caption_fr") or "")
    ref_badge = f" [{source_ref_num}]" if source_ref_num else ""
    img_col, info_col = st.columns([1.05, 1.95], gap="medium")
    with img_col:
        st.image(img_bytes, use_container_width=True)
    with info_col:
        st.markdown(
            f'<div class="media-info-card">'
            f'<div class="media-info-tag">{html.escape(t("assistant_media_tag", lang))}</div>'
            f'<div class="media-info-title">{html.escape(title)}</div>'
            f'<div class="media-info-caption">{html.escape(caption)}</div>'
            f'<div class="media-info-credit">{html.escape(t("assistant_media_source", lang))} : '
            f'<a href="{html.escape(src_url, quote=True)}" target="_blank" rel="noopener noreferrer">'
            f'{html.escape(src_label)}{html.escape(ref_badge)} ↗</a></div>'
            f"</div>",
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
    badges = [
        b
        for b in (src_info.get("badges") or [])
        if not item.get("question")
        or source_is_relevant_to_question(str(item.get("question") or ""), str(b.get("label") or ""), str(b.get("url") or ""))
    ]
    if media_source and media_source[0] not in ("__handled__", "__generated__", "__ai_svg__"):
        m_label, m_url = media_source
        if m_url and not any(b.get("url") == m_url for b in badges):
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
    inline_media_source: tuple[str, str] | None = None,
    question: str = "",
    image_info: dict[str, Any] | None = None,
    diagram_info: dict[str, Any] | None = None,
) -> tuple[str | None, Any, bool]:
    """Affiche l'illustration, les figures, les suggestions, la barre d'actions complète et les sources."""
    # Illustration astronomique pertinente (si non déjà rendue dans la section 2 IMAGE)
    figures_json = item.get("figures") or []
    media_source: tuple[str, str] | None = (
        None
        if inline_media_source and inline_media_source[0] == "__handled__"
        else inline_media_source
    )
    if inline_media_source is None and item.get("media") and not figures_json:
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

    # Boutons de questions suggérées (« POUR ALLER PLUS LOIN », affichés sous la dernière réponse)
    clicked_followup: str | None = None
    followup_holder = None
    if followups:
        followup_holder = st.empty()
        with followup_holder.container():
            st.markdown('<div class="assistant-followups-marker"></div>', unsafe_allow_html=True)
            further_label = "Further reading" if lang == "en" else "Pour aller plus loin"
            st.markdown(render_section_divider_html(further_label), unsafe_allow_html=True)
            for f_idx, fq in enumerate(followups[:3]):
                if st.button(
                    _escape_button_markdown(fq),
                    key=f"followup_btn_{msg_idx}_{f_idx}",
                    use_container_width=True,
                ):
                    clicked_followup = fq

    regen_requested = _render_response_action_bar(
        item=item,
        body_text=body_text if body_text is not None else item.get("content", ""),
        question=question or str(item.get("question") or ""),
        lang=lang,
        theme=theme,
        msg_idx=msg_idx,
        image_info=image_info,
        diagram_info=diagram_info,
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

    return clicked_followup, followup_holder, regen_requested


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


def _handle_graph_result(
    res: dict[str, Any],
    lang: str,
    question: str = "",
    replace_idx: int | None = None,
) -> None:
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
    new_entry = {
        "role": "assistant",
        "question": q_ref,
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
    if (
        replace_idx is not None
        and 0 <= replace_idx < len(st.session_state.historique_ui)
        and st.session_state.historique_ui[replace_idx].get("role") == "assistant"
    ):
        st.session_state.historique_ui[replace_idx] = new_entry
    else:
        st.session_state.historique_ui.append(new_entry)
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
    replace_idx: int | None = None,
) -> None:
    """Envoie la question au StateGraph LangGraph avec chronomètre temps réel et animation d'attente.
    Si `replace_idx` est fourni (action Régénérer), remplace la réponse existante en place."""
    cfg = {"configurable": {"thread_id": st.session_state.thread_id}}
    t0 = time.perf_counter()

    user_msg_placeholder = None
    if replace_idx is None:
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
        if user_msg_placeholder is not None:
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
        render_waiting_animation_html(t("tx_title_query", lang), t("tx_step_init", lang)),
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
                wait_title=t("tx_title_query", lang),
                on_tick=_update_timer if user_msg_placeholder is not None else None,
                start_time=t0,
            )
            elapsed_final = time.perf_counter() - t0
            if user_msg_placeholder is not None:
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
            _handle_graph_result(res, lang=lang, question=question, replace_idx=replace_idx)
            _save_current_conversation()
        except Exception as exc:  # noqa: BLE001
            elapsed_final = time.perf_counter() - t0
            if user_msg_placeholder is not None:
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
            err_entry = {
                "role": "assistant",
                "question": question,
                "content": t("assistant_graph_error", lang, error=str(exc)),
            }
            if replace_idx is not None and 0 <= replace_idx < len(st.session_state.historique_ui):
                st.session_state.historique_ui[replace_idx] = err_entry
            else:
                st.session_state.historique_ui.append(err_entry)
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
    from llm import list_available_models  # noqa: PLC0415

    active_model = os.getenv("LLM_MODEL") or "llama3.2:latest"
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

    # Barre d'outils locale : Sélecteur cliquable du modèle actif (Ollama par défaut), Nouvelle conversation et Historique
    available_models = list_available_models()
    if active_model not in available_models:
        available_models = [active_model, *available_models]
    model_badges = {
        "llama3.2:latest": "Rapide · 3B (défaut Ollama)" if lang == "fr" else "Fast · 3B (Ollama default)",
        "qwen2.5:1.5b": "Ultra-rapide · 1.5B" if lang == "fr" else "Ultra-fast · 1.5B",
        "llama3.2:1b": "Ultra-rapide · 1B" if lang == "fr" else "Ultra-fast · 1B",
        "gemma4:e2b": "Équilibré · E2B" if lang == "fr" else "Balanced · E2B",
        "qwen3:8b": "Précision max · 8B" if lang == "fr" else "Max accuracy · 8B",
    }

    _, tb_model, tb_new, tb_hist = st.columns([1.65, 1.55, 1.15, 0.9])
    with tb_model:
        pop_label = f"Modèle : {active_model}" if lang == "fr" else f"Model: {active_model}"
        with st.popover(pop_label, icon=":material/smart_toy:", use_container_width=True):
            st.markdown(
                "**Choisir le modèle IA (Ollama par défaut)**"
                if lang == "fr"
                else "**Choose AI Model (Ollama default)**"
            )
            st.caption(
                f"Actif : `{active_model}`" if lang == "fr" else f"Active: `{active_model}`"
            )
            for m_name in available_models:
                is_cur = m_name == active_model
                desc = model_badges.get(m_name, "Ollama")
                btn_lbl = f"{'✓ ' if is_cur else ''}{m_name} — {desc}"
                if st.button(
                    btn_lbl,
                    type="primary" if is_cur else "secondary",
                    use_container_width=True,
                    key=f"assistant_pick_model_{m_name}",
                ):
                    if not is_cur:
                        os.environ["LLM_MODEL"] = m_name
                        os.environ.setdefault("LLM_BASE_URL", "http://localhost:11434/v1")
                        os.environ.setdefault("LLM_API_KEY", "ollama")
                        st.session_state["selected_llm_model"] = m_name
                        _get_compiled_graph.clear()
                        st.toast(
                            f"Modèle activé : {m_name}" if lang == "fr" else f"Model activated: {m_name}"
                        )
                        st.rerun()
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

    # Aperçu lecture seule si l'utilisateur ouvre un lien partagé (?shared=<id>), sans exposer l'historique privé
    shared_id = ""
    try:
        qp = st.query_params.get("shared")
        shared_id = str(qp[0] if isinstance(qp, list) and qp else (qp or "")).strip()
    except Exception:  # noqa: BLE001
        shared_id = ""
    if shared_id:
        shared_rec = load_shared_response(shared_id)
        if shared_rec:
            with st.container(border=True):
                st.caption("Réponse partagée (lecture seule)" if lang != "en" else "Shared answer (read-only)")
                if shared_rec.get("question"):
                    st.markdown(f"### {shared_rec['question']}")
                st.markdown(_sanitize_assistant_markdown(shared_rec.get("markdown") or ""), unsafe_allow_html=True)
                if st.button("Fermer l'aperçu partagé" if lang != "en" else "Close shared preview", key="btn_close_shared"):
                    try:
                        del st.query_params["shared"]
                    except Exception:  # noqa: BLE001
                        pass
                    st.rerun()

    # Historique de la conversation (avatars personnalisés : logo de l'onglet pour l'assistant)
    assistant_avatar = get_app_logo_image(64)
    user_avatar = get_user_avatar_image(64)
    has_interruption = bool(st.session_state.get("interruption"))
    last_idx = len(st.session_state.historique_ui) - 1
    clicked_followup: str | None = None
    followup_placeholder = None
    regen_target: tuple[int, str] | None = None

    for idx, item in enumerate(st.session_state.historique_ui):
        avatar_img = assistant_avatar if item["role"] == "assistant" else user_avatar
        with st.chat_message(item["role"], avatar=avatar_img):
            if item["role"] == "assistant":
                body_text, followups = _split_assistant_content(item)
                q_item = str(item.get("question") or "")
                if not q_item and idx > 0 and st.session_state.historique_ui[idx - 1].get("role") == "user":
                    q_item = str(st.session_state.historique_ui[idx - 1].get("content") or "")
                has_figs = bool(item.get("figures") or [])
                img_meta: dict[str, Any] = {}
                diag_meta: dict[str, Any] = {}
                inline_media_cb = (
                    (
                        lambda ref_num, q=q_item, m=item.get("media"), mo=img_meta: _render_web_or_ai_image_block(
                            q, m, lang=lang, source_ref_num=ref_num, meta_out=mo
                        )
                    )
                    if not has_figs
                    else None
                )
                inline_diag_cb = (
                    (
                        lambda ref_num, do_render=True, q=q_item, m=item.get("media"), mo=diag_meta: _render_web_or_ai_diagram_block(
                            q, m, lang=lang, source_ref_num=ref_num, do_render=do_render, meta_out=mo
                        )
                    )
                    if not has_figs
                    else None
                )
                _, inline_media_src = render_assistant_markdown_with_visuals(
                    body_text,
                    sanitize_fn=_sanitize_assistant_markdown,
                    theme=theme,
                    lang=lang,
                    msg_idx=idx,
                    inline_media_renderer=inline_media_cb,
                    inline_diagram_renderer=inline_diag_cb,
                    question=q_item,
                )
                is_latest_assistant = (idx == last_idx) and not has_interruption
                chosen, fp_holder, regen_req = _render_message_details(
                    item,
                    lang=lang,
                    theme=theme,
                    msg_idx=idx,
                    body_text=body_text,
                    followups=followups if is_latest_assistant else [],
                    inline_media_source=inline_media_src,
                    question=q_item,
                    image_info=img_meta or None,
                    diagram_info=diag_meta or None,
                )
                if chosen:
                    clicked_followup = chosen
                if fp_holder is not None:
                    followup_placeholder = fp_holder
                if regen_req and q_item:
                    regen_target = (idx, q_item)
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

    if regen_target is not None:
        regen_idx, regen_q = regen_target
        quick_placeholder.empty()
        if followup_placeholder is not None:
            followup_placeholder.empty()
        _invoke_graph(regen_q, lang=lang, replace_idx=regen_idx)
        return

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
