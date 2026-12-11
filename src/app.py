"""Point d'entrée Streamlit multipage — Observatoire Exoplanètes (NASA Exoplanet Archive).

Architecture multipage (st.navigation / st.Page) :
- Explorateur visuel : dashboard interactif WebGL (scattergl) + filtres en st.form + fragments.
- Assistant IA : orchestration LangGraph + serveur MCP + RAG + ReAct + validation humaine.
- À propos du dataset : documentation NASA, métriques dynamiques, dictionnaire bilingue,
  aperçu tabulaire et diagnostic session/mémoire.

Lancer l'application :
    streamlit run src/app.py
"""
from __future__ import annotations

import html
import json
import os
import sys
import uuid
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data_loader import filter_exoplanets, load_exoplanets  # noqa: E402
from i18n import LANGUAGE_OPTIONS, SUPPORTED_LANGUAGES, get_lang, t  # noqa: E402
from llm import list_available_models  # noqa: E402
from theme import (  # noqa: E402
    build_ai_wait_script,
    build_kpi_tooltip_script,
    get_app_logo_data_uri,
    get_app_logo_image,
    get_theme,
    get_user_avatar_catalog,
    get_user_avatar_data_uri,
    inject_theme_css,
)
from ui_about import render_about  # noqa: E402
from ui_assistant import _get_compiled_graph, render_assistant  # noqa: E402
from ui_explorer import render_explorer  # noqa: E402
from ui_home import render_home  # noqa: E402

AUTHOR_PROFILE: dict[str, str] = {
    "name": "ANTON NELCON Steve",
    "linkedin": "https://www.linkedin.com/in/ansteve",
    "github": "https://github.com/an-Steve",
}

_ICON_LINKEDIN = (
    '<svg viewBox="0 0 24 24" aria-hidden="true">'
    '<path d="M19 3a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h14m-.5 15.5v-5.3a3.26 3.26 0 0 0-3.26-3.26c-.85 0-1.84.52-2.28 1.3v-1.11h-2.79v8.37h2.79v-4.93c0-.77.62-1.4 1.39-1.4a1.4 1.4 0 0 1 1.4 1.4v4.93h2.75M6.88 8.56a1.68 1.68 0 0 0 1.68-1.68c0-.93-.75-1.69-1.68-1.69a1.69 1.69 0 0 0-1.69 1.69c0 .93.76 1.68 1.69 1.68m1.39 9.94v-8.37H5.5v8.37h2.77z"/>'
    "</svg>"
)
_ICON_GITHUB = (
    '<svg viewBox="0 0 24 24" aria-hidden="true">'
    '<path d="M12 2A10 10 0 0 0 2 12c0 4.42 2.87 8.17 6.84 9.5.5.08.66-.23.66-.5v-1.69c-2.77.6-3.36-1.34-3.36-1.34-.46-1.16-1.11-1.47-1.11-1.47-.91-.62.07-.6.07-.6 1 .07 1.53 1.03 1.53 1.03.87 1.52 2.34 1.07 2.91.83.09-.65.35-1.09.63-1.34-2.22-.25-4.55-1.11-4.55-4.92 0-1.11.38-2 1.03-2.71-.1-.25-.45-1.29.1-2.64 0 0 .84-.27 2.75 1.02.79-.22 1.65-.33 2.5-.33.85 0 1.71.11 2.5.33 1.91-1.29 2.75-1.02 2.75-1.02.55 1.35.2 2.39.1 2.64.65.71 1.03 1.6 1.03 2.71 0 3.82-2.34 4.66-4.57 4.91.36.31.69.92.69 1.85V21c0 .27.16.59.67.5C19.14 20.16 22 16.42 22 12A10 10 0 0 0 12 2z"/>'
    "</svg>"
)

st.set_page_config(
    page_title="Exoplanet Studio — NASA Archive",
    page_icon=get_app_logo_image(64),
    layout="wide",
    initial_sidebar_state="expanded",
)


_PREFS_PATH = SRC.parent / ".streamlit" / "user_prefs.json"
_VALID_THEMES = ("dark", "light")


def _read_user_prefs() -> dict:
    """Lit les préférences utilisateur locales (langue, thème) si le fichier existe."""
    try:
        if _PREFS_PATH.exists():
            loaded = json.loads(_PREFS_PATH.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                return loaded
    except (OSError, ValueError, TypeError):
        pass
    return {}


def _write_user_pref(key: str, value: str) -> None:
    """Enregistre une préférence utilisateur dans `.streamlit/user_prefs.json` et `st.query_params`."""
    try:
        st.query_params[key] = value
    except Exception:  # noqa: BLE001
        pass
    try:
        _PREFS_PATH.parent.mkdir(parents=True, exist_ok=True)
        data = _read_user_prefs()
        data[key] = value
        _PREFS_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass


def _load_saved_lang() -> str:
    """Charge la langue sauvegardée (paramètre URL prioritaire, puis fichier local, défaut 'fr')."""
    try:
        q_lang = st.query_params.get("lang")
        if isinstance(q_lang, list):
            q_lang = q_lang[0] if q_lang else None
        if q_lang in SUPPORTED_LANGUAGES:
            return str(q_lang)
    except Exception:  # noqa: BLE001
        pass
    saved = _read_user_prefs().get("lang")
    return str(saved) if saved in SUPPORTED_LANGUAGES else "fr"


def _save_lang_pref(lang_code: str) -> None:
    """Sauvegarde la langue sélectionnée pour les prochaines visites (URL + fichier local)."""
    if lang_code in SUPPORTED_LANGUAGES:
        _write_user_pref("lang", lang_code)


def _load_saved_theme() -> str:
    """Charge le thème sauvegardé (paramètre URL prioritaire, puis fichier local, défaut 'dark')."""
    try:
        q_theme = st.query_params.get("theme")
        if isinstance(q_theme, list):
            q_theme = q_theme[0] if q_theme else None
        if q_theme in _VALID_THEMES:
            return str(q_theme)
    except Exception:  # noqa: BLE001
        pass
    saved = _read_user_prefs().get("theme")
    return str(saved) if saved in _VALID_THEMES else "dark"


def _save_theme_pref(theme_name: str) -> None:
    """Sauvegarde le thème sélectionné pour les prochaines visites (URL + fichier local)."""
    if theme_name in _VALID_THEMES:
        _write_user_pref("theme", theme_name)


def _init_session_state(meta: dict) -> None:
    """Initialise les préférences persistantes (langue, thème, filtres, session IA)."""
    if "lang" not in st.session_state or st.session_state["lang"] not in SUPPORTED_LANGUAGES:
        st.session_state["lang"] = _load_saved_lang()
    if "theme" not in st.session_state or st.session_state["theme"] not in _VALID_THEMES:
        st.session_state["theme"] = _load_saved_theme()
    if "response_style" not in st.session_state:
        st.session_state["response_style"] = "concise"
    st.session_state["dist_unit"] = "ly"
    # Sources et calculs toujours affichés (aucun réglage utilisateur susceptible de les masquer)
    st.session_state["show_sources"] = True
    st.session_state.pop("sidebar_show_sources_widget", None)
    try:
        if "show_sources" in st.query_params:
            del st.query_params["show_sources"]
    except Exception:  # noqa: BLE001
        pass
    prefs = _read_user_prefs()
    if "show_sources" in prefs:
        prefs.pop("show_sources", None)
        try:
            _PREFS_PATH.write_text(json.dumps(prefs, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError:
            pass

    # Session IA (utilisée par la page Assistant et inspectée sur la page À propos)
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())
    if "historique_ui" not in st.session_state:
        st.session_state.historique_ui = []
    if "conversations_history" not in st.session_state:
        st.session_state["conversations_history"] = {}
    if "interruption" not in st.session_state:
        st.session_state.interruption = None
    if "dernier_etat" not in st.session_state:
        st.session_state.dernier_etat = None
    if "question_preremplie" not in st.session_state:
        st.session_state["question_preremplie"] = None
    if "duree_moyenne" not in st.session_state:
        modele = os.getenv("LLM_MODEL", "").lower()
        st.session_state.duree_moyenne = (
            18.0 if any(tok in modele for tok in ("3b", "3.2", "1.5b", "e2b")) else 45.0
        )

    # Filtres persistants de l'explorateur
    default_rad_max = round(max(25.0, float(meta.get("radius_max_p99", 30.0))), 1)
    if "explorer_filters" not in st.session_state:
        st.session_state["explorer_filters"] = {
            "methods": [],
            "year_range": (meta["year_min"], meta["year_max"]),
            "radius_range": (0.0, default_rad_max),
            "include_na_radius": True,
            "locale": "__ALL__",
            "max_points": 3000,
        }


def _render_sidebar(pg, page_home, page_assistant, page_explorer, page_about, meta: dict) -> None:
    """Barre latérale épurée : navigation (Accueil en premier), filtres, préférences et infos personnelles."""
    lang = get_lang()
    theme = get_theme()
    default_rad_max = round(max(25.0, float(meta.get("radius_max_p99", 30.0))), 1)

    with st.sidebar:
        # En-tête de marque minimal (logo identique à celui de l'onglet et de l'assistant IA)
        logo_uri = get_app_logo_data_uri(64)
        st.markdown(
            f"""
<div class="sidebar-brand">
  <img src="{logo_uri}" alt="Exoplanet Studio" width="34" height="34" style="border-radius: 8px; flex-shrink: 0;" />
  <div>
    <div class="sidebar-brand-title">{html.escape(t("brand_title", lang))}</div>
    <div class="sidebar-brand-sub">{html.escape(t("brand_subtitle", lang))}</div>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )

        # 1. Navigation (Accueil en premier par défaut)
        st.markdown(
            f'<div class="sidebar-section-label">{html.escape(t("sidebar_nav_section", lang))}</div>',
            unsafe_allow_html=True,
        )
        with st.container():
            st.markdown('<div class="sidebar-nav-marker"></div>', unsafe_allow_html=True)
            if st.button(
                t("nav_home", lang),
                type="primary" if pg.url_path == "home" else "secondary",
                icon=":material/home:",
                use_container_width=True,
                key="nav_btn_home",
            ):
                st.switch_page(page_home)

            if st.button(
                t("nav_assistant", lang),
                type="primary" if pg.url_path == "assistant" else "secondary",
                icon=":material/chat:",
                use_container_width=True,
                key="nav_btn_assistant",
            ):
                st.switch_page(page_assistant)

            if st.button(
                t("nav_explorer", lang),
                type="primary" if pg.url_path == "explorer" else "secondary",
                icon=":material/bar_chart:",
                use_container_width=True,
                key="nav_btn_explorer",
            ):
                st.switch_page(page_explorer)

            if st.button(
                t("nav_about_btn", lang),
                type="primary" if pg.url_path == "about" else "secondary",
                icon=":material/database:",
                use_container_width=True,
                key="nav_btn_about",
            ):
                st.switch_page(page_about)

        # 2. Filtres utiles (uniquement sur l'Explorateur, regroupés dans un st.form)
        if pg.url_path == "explorer":
            st.markdown(
                f'<div class="sidebar-section-label">{html.escape(t("sidebar_filters_section", lang))}</div>',
                unsafe_allow_html=True,
            )
            cur = st.session_state["explorer_filters"]
            with st.form("sidebar_filters_form", border=True):
                sel_methods = st.multiselect(
                    t("filter_methods", lang),
                    options=meta["methods_list"],
                    default=cur["methods"],
                    placeholder=t("filter_methods_placeholder", lang),
                    help=t("filter_methods_help", lang),
                )
                sel_years = st.slider(
                    t("filter_year_range", lang),
                    min_value=int(meta["year_min"]),
                    max_value=int(meta["year_max"]),
                    value=(int(cur["year_range"][0]), int(cur["year_range"][1])),
                )
                sel_radius = st.slider(
                    t("filter_radius_range", lang),
                    min_value=0.0,
                    max_value=float(default_rad_max),
                    value=(
                        float(min(cur["radius_range"][0], default_rad_max)),
                        float(min(cur["radius_range"][1], default_rad_max)),
                    ),
                    step=0.5,
                )
                sel_include_na = st.checkbox(
                    t("filter_include_na_radius", lang),
                    value=bool(cur["include_na_radius"]),
                )
                locale_options = ["__ALL__"] + meta["locales_list"]
                loc_index = locale_options.index(cur["locale"]) if cur["locale"] in locale_options else 0
                sel_locale = st.selectbox(
                    t("filter_locale", lang),
                    options=locale_options,
                    index=loc_index,
                    placeholder=t("filter_choose_option", lang),
                    format_func=lambda v: t("filter_all", lang) if v == "__ALL__" else v,
                )
                sel_max_pts = st.slider(
                    t("filter_max_points", lang),
                    min_value=500,
                    max_value=int(meta["rows"]),
                    value=int(min(cur["max_points"], meta["rows"])),
                    step=500,
                    help=t("filter_max_points_help", lang),
                )

                btn_apply, btn_reset = st.columns(2)
                apply_clicked = btn_apply.form_submit_button(
                    t("filter_apply", lang),
                    type="primary",
                    use_container_width=True,
                )
                reset_clicked = btn_reset.form_submit_button(
                    t("filter_reset", lang),
                    use_container_width=True,
                )

                if apply_clicked:
                    st.session_state["explorer_filters"] = {
                        "methods": sel_methods,
                        "year_range": sel_years,
                        "radius_range": sel_radius,
                        "include_na_radius": sel_include_na,
                        "locale": sel_locale,
                        "max_points": sel_max_pts,
                    }
                    st.rerun()

                if reset_clicked:
                    st.session_state["explorer_filters"] = {
                        "methods": [],
                        "year_range": (meta["year_min"], meta["year_max"]),
                        "radius_range": (0.0, default_rad_max),
                        "include_na_radius": True,
                        "locale": "__ALL__",
                        "max_points": 3000,
                    }
                    st.rerun()

        # 3. Préférences : langue & thème (sources et calculs toujours affichés)
        st.markdown(
            f'<div class="sidebar-section-label">{html.escape(t("sidebar_prefs_section", lang))}</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            f'<div class="sidebar-lang-label">{html.escape(t("sidebar_language", lang))}</div>',
            unsafe_allow_html=True,
        )
        with st.container():
            st.markdown('<div class="sidebar-lang-marker"></div>', unsafe_allow_html=True)
            lang_cols = st.columns(len(LANGUAGE_OPTIONS), gap="small")
            for col, (code, flag, native_name) in zip(lang_cols, LANGUAGE_OPTIONS):
                is_active = code == lang
                with col:
                    if st.button(
                        f"{flag} {native_name}",
                        type="primary" if is_active else "secondary",
                        use_container_width=True,
                        key=f"sidebar_lang_btn_{code}",
                        help=native_name,
                    ):
                        if not is_active:
                            st.session_state["lang"] = code
                            _save_lang_pref(code)
                            st.rerun()

        toggle_label = (
            t("theme_switch_to_light", lang)
            if theme == "dark"
            else t("theme_switch_to_dark", lang)
        )
        toggle_icon = ":material/light_mode:" if theme == "dark" else ":material/dark_mode:"
        with st.container():
            st.markdown('<div class="sidebar-theme-marker"></div>', unsafe_allow_html=True)
            if st.button(
                toggle_label,
                icon=toggle_icon,
                icon_position="right",
                use_container_width=True,
                key="sidebar_theme_toggle",
            ):
                new_theme = "light" if theme == "dark" else "dark"
                st.session_state["theme"] = new_theme
                _save_theme_pref(new_theme)
                st.rerun()

        # Sélecteur de modèle IA (Ollama local ou API configurée) : permet de basculer
        # entre un modèle rapide (ex. llama3.2:latest, qwen2.5:1.5b) et un modèle plus précis (qwen3:8b).
        available_models = list_available_models()
        current_model = os.getenv("LLM_MODEL") or available_models[0]
        if current_model not in available_models:
            available_models = [current_model, *available_models]
        selected_model = st.selectbox(
            "Modèle IA" if lang == "fr" else "AI Model",
            options=available_models,
            index=available_models.index(current_model),
            key="sidebar_llm_model_select",
            help=(
                "Choisissez un modèle léger (llama3.2:latest, qwen2.5:1.5b) pour des réponses rapides "
                "ou qwen3:8b pour une précision maximale."
                if lang == "fr"
                else "Choose a lightweight model (llama3.2:latest, qwen2.5:1.5b) for faster replies "
                "or qwen3:8b for highest accuracy."
            ),
        )
        if selected_model and selected_model != current_model:
            os.environ["LLM_MODEL"] = selected_model
            st.session_state["selected_llm_model"] = selected_model
            _get_compiled_graph.clear()
            st.toast(
                f"Modèle actif : {selected_model}" if lang == "fr" else f"Active model: {selected_model}"
            )
            st.rerun()

        # 4. Infos personnelles (en bas de la barre latérale gauche)
        st.markdown(
            f'<div class="sidebar-section-label sidebar-personal-label">{html.escape(t("sidebar_personal_section", lang))}</div>',
            unsafe_allow_html=True,
        )
        user_avatar_uri = get_user_avatar_data_uri(64)
        avatar_aria = html.escape(t("avatar_change_aria", lang), quote=True)
        avatar_default_alt = html.escape(t("avatar_name_default", lang), quote=True)
        st.markdown(
            f"""
<div class="sidebar-personal-card">
  <div class="personal-header">
    <div class="personal-avatar-wrap" id="exo-personal-avatar-wrap">
      <img class="personal-avatar" id="exo-personal-avatar-img" src="{user_avatar_uri}" alt="{avatar_default_alt}" />
      <button type="button" class="avatar-plus-btn" id="exo-avatar-plus-btn" aria-label="{avatar_aria}" aria-haspopup="dialog" aria-expanded="false" aria-controls="exo-avatar-picker-panel">+</button>
    </div>
    <div>
      <div class="personal-name">{html.escape(AUTHOR_PROFILE["name"])}</div>
      <div class="personal-role">{html.escape(t("personal_role", lang))}</div>
    </div>
  </div>
  <div class="personal-bio">{html.escape(t("personal_bio", lang))}</div>
  <div class="personal-links">
    <a class="personal-link-btn linkedin" href="{html.escape(AUTHOR_PROFILE['linkedin'])}" target="_blank" rel="noopener noreferrer">
      {_ICON_LINKEDIN}<span>{html.escape(t("personal_linkedin", lang))}</span>
    </a>
    <a class="personal-link-btn github" href="{html.escape(AUTHOR_PROFILE['github'])}" target="_blank" rel="noopener noreferrer">
      {_ICON_GITHUB}<span>{html.escape(t("personal_github", lang))}</span>
    </a>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )
        st.markdown('<div class="sidebar-avatar-ctrl-marker"></div>', unsafe_allow_html=True)
        components.html(_build_avatar_picker_script(lang), height=0, scrolling=False)
        st.markdown('<div class="kpi-tooltip-ctrl-marker"></div>', unsafe_allow_html=True)
        components.html(build_kpi_tooltip_script(), height=0, scrolling=False)
        st.markdown('<div class="ai-wait-ctrl-marker"></div>', unsafe_allow_html=True)
        components.html(build_ai_wait_script(), height=0, scrolling=False)


def _build_avatar_picker_script(lang: str) -> str:
    """Retourne le script autonome montant le panneau flottant de choix d'avatar et sa persistance localStorage."""
    catalog = get_user_avatar_catalog(lambda key: t(key, lang))
    cfg_json = json.dumps(
        {
            "storageKey": "exoplanet_studio_user_avatar",
            "panelTitle": t("avatar_panel_title", lang),
            "changeAria": t("avatar_change_aria", lang),
            "avatars": catalog,
        },
        ensure_ascii=False,
    )
    return f"""
<!DOCTYPE html>
<html>
<head><meta charset="utf-8" /></head>
<body style="margin:0;padding:0;overflow:hidden;">
<script>
(function() {{
  const cfg = {cfg_json};
  const win = window.parent;
  const doc = win && win.document;
  if (!win || !doc) return;

  if (typeof win.__exoAvatarCleanup === "function") {{
    try {{ win.__exoAvatarCleanup(); }} catch (e) {{}}
  }}

  const avatarsById = {{}};
  cfg.avatars.forEach(function(a) {{ avatarsById[a.id] = a; }});

  function readSavedId() {{
    try {{
      const saved = win.localStorage.getItem(cfg.storageKey);
      if (saved && avatarsById[saved]) return saved;
    }} catch (e) {{}}
    return "default";
  }}

  function saveId(id) {{
    try {{ win.localStorage.setItem(cfg.storageKey, id); }} catch (e) {{}}
  }}

  let selectedId = readSavedId();
  let isOpen = false;
  let pinnedOpen = false;
  let closeTimer = null;
  let switchTimer = null;

  let panel = doc.getElementById("exo-avatar-picker-panel");
  if (!panel) {{
    panel = doc.createElement("div");
    panel.id = "exo-avatar-picker-panel";
    panel.setAttribute("role", "dialog");
    panel.setAttribute("aria-modal", "false");
    doc.body.appendChild(panel);
  }}
  panel.setAttribute("aria-label", cfg.panelTitle);
  panel.innerHTML = "";

  const titleEl = doc.createElement("div");
  titleEl.className = "exo-avatar-panel-title";
  titleEl.textContent = cfg.panelTitle;
  panel.appendChild(titleEl);

  const gridEl = doc.createElement("div");
  gridEl.className = "exo-avatar-grid";
  gridEl.setAttribute("role", "radiogroup");
  gridEl.setAttribute("aria-label", cfg.panelTitle);
  panel.appendChild(gridEl);

  function updatePanelSelection() {{
    const btns = gridEl.querySelectorAll(".exo-avatar-item");
    btns.forEach(function(btn) {{
      const active = btn.getAttribute("data-avatar-id") === selectedId;
      if (active) btn.classList.add("is-selected");
      else btn.classList.remove("is-selected");
      btn.setAttribute("aria-checked", active ? "true" : "false");
    }});
  }}

  function findChatUserAvatarImgs() {{
    const out = [];
    const msgs = doc.querySelectorAll('[data-testid="stChatMessage"]');
    msgs.forEach(function(msg) {{
      if (!msg.querySelector(".chat-user-row")) return;
      const content = msg.querySelector('[data-testid="stChatMessageContent"]');
      const imgs = msg.querySelectorAll("img");
      imgs.forEach(function(im) {{
        if (!content || !content.contains(im)) {{
          out.push(im);
        }}
      }});
    }});
    return out;
  }}

  function syncChatAvatars(id, animate) {{
    const target = avatarsById[id] || avatarsById["default"];
    if (!target) return;
    const chatImgs = findChatUserAvatarImgs();
    chatImgs.forEach(function(im) {{
      im.classList.add("exo-synced-chat-avatar");
      if (!animate) {{
        if (im.getAttribute("data-exo-avatar") !== target.id || im.src !== target.uri) {{
          im.src = target.uri;
          im.alt = target.label;
          im.setAttribute("data-exo-avatar", target.id);
        }}
        return;
      }}
      im.classList.add("avatar-switching");
      win.setTimeout(function() {{
        im.src = target.uri;
        im.alt = target.label;
        im.setAttribute("data-exo-avatar", target.id);
        win.requestAnimationFrame(function() {{
          im.classList.remove("avatar-switching");
        }});
      }}, 110);
    }});
  }}

  function applyAvatarToImg(id, animate) {{
    const img = doc.getElementById("exo-personal-avatar-img");
    const target = avatarsById[id] || avatarsById["default"];
    if (img && target) {{
      if (!animate) {{
        if (img.src !== target.uri) img.src = target.uri;
        img.alt = target.label;
      }} else {{
        if (switchTimer) win.clearTimeout(switchTimer);
        img.classList.add("avatar-switching");
        switchTimer = win.setTimeout(function() {{
          img.src = target.uri;
          img.alt = target.label;
          win.requestAnimationFrame(function() {{
            img.classList.remove("avatar-switching");
          }});
        }}, 110);
      }}
    }}
    syncChatAvatars(id, animate);
  }}

  function selectAvatar(id, shouldReturnFocus) {{
    if (!avatarsById[id]) return;
    const changed = id !== selectedId;
    selectedId = id;
    saveId(id);
    applyAvatarToImg(id, changed);
    updatePanelSelection();
    closePanel(shouldReturnFocus);
  }}

  cfg.avatars.forEach(function(av, index) {{
    const btn = doc.createElement("button");
    btn.type = "button";
    btn.className = "exo-avatar-item";
    btn.setAttribute("role", "radio");
    btn.setAttribute("data-avatar-id", av.id);
    btn.setAttribute("data-index", String(index));
    btn.setAttribute("aria-label", av.label);
    btn.setAttribute("title", av.label);

    const im = doc.createElement("img");
    im.src = av.uri;
    im.alt = av.label;
    btn.appendChild(im);

    const chk = doc.createElement("span");
    chk.className = "exo-avatar-check";
    chk.setAttribute("aria-hidden", "true");
    chk.textContent = "✓";
    btn.appendChild(chk);

    btn.addEventListener("click", function(ev) {{
      ev.stopPropagation();
      selectAvatar(av.id, ev.detail === 0);
    }});

    btn.addEventListener("keydown", function(ev) {{
      const items = Array.from(gridEl.querySelectorAll(".exo-avatar-item"));
      const cur = items.indexOf(btn);
      let next = -1;
      if (ev.key === "ArrowRight") next = (cur + 1) % items.length;
      else if (ev.key === "ArrowLeft") next = (cur - 1 + items.length) % items.length;
      else if (ev.key === "ArrowDown") next = (cur + 3) % items.length;
      else if (ev.key === "ArrowUp") next = (cur - 3 + items.length) % items.length;
      if (next >= 0) {{
        ev.preventDefault();
        items[next].focus();
      }}
    }});

    gridEl.appendChild(btn);
  }});
  updatePanelSelection();

  function positionPanel() {{
    const wrap = doc.getElementById("exo-personal-avatar-wrap");
    if (!wrap) return;
    const rect = wrap.getBoundingClientRect();
    const panelW = panel.offsetWidth || 214;
    const panelH = panel.offsetHeight || 226;
    const vw = win.innerWidth || 1024;
    const vh = win.innerHeight || 768;
    const margin = 8;

    let left = rect.right + 6;
    let top = rect.bottom - panelH;

    if (vw <= 768 || left + panelW + margin > vw) {{
      left = Math.max(margin, Math.min(rect.left, vw - panelW - margin));
      top = rect.top - panelH - 6;
      if (top < margin) {{
        top = Math.min(vh - panelH - margin, rect.bottom + 6);
      }}
    }} else {{
      top = Math.max(margin, Math.min(top, vh - panelH - margin));
    }}

    panel.style.left = Math.round(left) + "px";
    panel.style.top = Math.round(top) + "px";
  }}

  function cancelClose() {{
    if (closeTimer) {{
      win.clearTimeout(closeTimer);
      closeTimer = null;
    }}
  }}

  function openPanel(pin, focusSelected) {{
    cancelClose();
    if (pin) pinnedOpen = true;
    positionPanel();
    panel.classList.add("is-open");
    isOpen = true;
    const plusBtn = doc.getElementById("exo-avatar-plus-btn");
    if (plusBtn) plusBtn.setAttribute("aria-expanded", "true");
    if (focusSelected) {{
      const activeBtn = gridEl.querySelector('.exo-avatar-item[data-avatar-id="' + selectedId + '"]') || gridEl.querySelector(".exo-avatar-item");
      if (activeBtn) activeBtn.focus();
    }}
  }}

  function closePanel(returnFocus) {{
    cancelClose();
    isOpen = false;
    pinnedOpen = false;
    panel.classList.remove("is-open");
    const plusBtn = doc.getElementById("exo-avatar-plus-btn");
    if (plusBtn) {{
      plusBtn.setAttribute("aria-expanded", "false");
      if (returnFocus) plusBtn.focus();
    }}
  }}

  function scheduleClose() {{
    if (pinnedOpen) return;
    cancelClose();
    closeTimer = win.setTimeout(function() {{
      if (!pinnedOpen) closePanel(false);
    }}, 170);
  }}

  function isCoarsePointer() {{
    return Boolean(win.matchMedia && win.matchMedia("(pointer: coarse)").matches);
  }}

  function onPanelEnter() {{ cancelClose(); }}
  function onPanelLeave() {{ scheduleClose(); }}
  panel.addEventListener("mouseenter", onPanelEnter);
  panel.addEventListener("mouseleave", onPanelLeave);

  function onDocPointerDown(ev) {{
    if (!isOpen) return;
    const wrap = doc.getElementById("exo-personal-avatar-wrap");
    if (panel.contains(ev.target)) return;
    if (wrap && wrap.contains(ev.target)) return;
    closePanel(false);
  }}

  function onDocKeyDown(ev) {{
    if (ev.key === "Escape" && isOpen) {{
      ev.preventDefault();
      closePanel(true);
    }}
  }}

  function onWinReposition() {{
    if (isOpen) positionPanel();
  }}

  doc.addEventListener("pointerdown", onDocPointerDown, true);
  doc.addEventListener("keydown", onDocKeyDown, true);
  win.addEventListener("resize", onWinReposition);
  win.addEventListener("scroll", onWinReposition, true);

  let boundWrap = null;
  let boundBtn = null;

  function onWrapEnter() {{
    if (!isCoarsePointer()) openPanel(false, false);
  }}
  function onWrapLeave() {{
    if (!isCoarsePointer()) scheduleClose();
  }}
  function onPlusClick(ev) {{
    ev.stopPropagation();
    const viaKeyboard = ev.detail === 0;
    if (isOpen && pinnedOpen) {{
      closePanel(viaKeyboard);
    }} else {{
      openPanel(true, viaKeyboard);
    }}
  }}

  function bindTarget() {{
    const wrap = doc.getElementById("exo-personal-avatar-wrap");
    const btn = doc.getElementById("exo-avatar-plus-btn");
    if (!wrap || !btn) return false;
    applyAvatarToImg(selectedId, false);
    if (boundWrap !== wrap) {{
      if (boundWrap) {{
        boundWrap.removeEventListener("mouseenter", onWrapEnter);
        boundWrap.removeEventListener("mouseleave", onWrapLeave);
      }}
      wrap.addEventListener("mouseenter", onWrapEnter);
      wrap.addEventListener("mouseleave", onWrapLeave);
      boundWrap = wrap;
    }}
    if (boundBtn !== btn) {{
      if (boundBtn) boundBtn.removeEventListener("click", onPlusClick);
      btn.addEventListener("click", onPlusClick);
      boundBtn = btn;
    }}
    return true;
  }}

  bindTarget();
  syncChatAvatars(selectedId, false);
  const retryInterval = win.setInterval(function() {{
    syncChatAvatars(selectedId, false);
    if (bindTarget()) win.clearInterval(retryInterval);
  }}, 120);
  const retryStop = win.setTimeout(function() {{ win.clearInterval(retryInterval); }}, 3000);

  let chatObserver = null;
  const mainRoot = doc.querySelector('[data-testid="stMain"]') || doc.body;
  if (mainRoot && typeof win.MutationObserver === "function") {{
    chatObserver = new win.MutationObserver(function() {{
      syncChatAvatars(selectedId, false);
    }});
    chatObserver.observe(mainRoot, {{ childList: true, subtree: true }});
  }}

  win.__exoAvatarCleanup = function() {{
    cancelClose();
    if (switchTimer) win.clearTimeout(switchTimer);
    win.clearInterval(retryInterval);
    win.clearTimeout(retryStop);
    if (chatObserver) chatObserver.disconnect();
    panel.removeEventListener("mouseenter", onPanelEnter);
    panel.removeEventListener("mouseleave", onPanelLeave);
    doc.removeEventListener("pointerdown", onDocPointerDown, true);
    doc.removeEventListener("keydown", onDocKeyDown, true);
    win.removeEventListener("resize", onWinReposition);
    win.removeEventListener("scroll", onWinReposition, true);
    if (boundWrap) {{
      boundWrap.removeEventListener("mouseenter", onWrapEnter);
      boundWrap.removeEventListener("mouseleave", onWrapLeave);
    }}
    if (boundBtn) boundBtn.removeEventListener("click", onPlusClick);
  }};
}})();
</script>
</body>
</html>
"""


def _render_splash_animation(lang: str, theme: str = "dark") -> None:
    """Affiche une animation d'entrée plein écran adaptée au thème actif une seule fois par session."""
    if st.session_state.get("splash_shown"):
        return
    st.session_state["splash_shown"] = True

    logo_uri = get_app_logo_data_uri(192)
    title_txt = html.escape(t("brand_title", lang))
    sub_txt = "NASA Exoplanet Archive · pscomppars"
    loading_txt = t("splash_loading", lang)
    is_light = theme == "light"
    splash_bg = (
        "radial-gradient(circle at 28% 25%, rgba(3, 105, 161, 0.12), transparent 46%), "
        "radial-gradient(circle at 75% 72%, rgba(67, 56, 202, 0.12), transparent 48%), "
        "linear-gradient(155deg, #f8fafc 0%, #eff6ff 52%, #e2e8f0 100%)"
        if is_light
        else "radial-gradient(circle at 28% 25%, rgba(56, 189, 248, 0.16), transparent 46%), "
        "radial-gradient(circle at 75% 72%, rgba(99, 102, 241, 0.18), transparent 48%), "
        "linear-gradient(155deg, #050914 0%, #0b1120 52%, #0f172a 100%)"
    )
    splash_title_grad = (
        "linear-gradient(90deg, #0f172a 0%, #0369a1 55%, #4338ca 100%)"
        if is_light
        else "linear-gradient(90deg, #f8fafc 0%, #7dd3fc 50%, #c7d2fe 100%)"
    )
    splash_sub_color = "#334155" if is_light else "#cbd5e1"
    splash_status_color = "#475569" if is_light else "#94a3b8"

    st.markdown(
        f"""
<style>
#exo-splash {{
    position: fixed;
    inset: 0;
    z-index: 999999;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    background: {splash_bg};
    animation: exoSplashFadeOut 0.55s cubic-bezier(0.4, 0, 0.2, 1) 1.95s forwards;
    overflow: hidden;
}}
#exo-splash::before {{
    content: "";
    position: absolute;
    inset: 0;
    background-image:
        radial-gradient(1.5px 1.5px at 14% 22%, rgba(224, 242, 254, 0.85), transparent),
        radial-gradient(1.2px 1.2px at 82% 18%, rgba(186, 230, 253, 0.75), transparent),
        radial-gradient(1.6px 1.6px at 26% 78%, rgba(199, 210, 254, 0.80), transparent),
        radial-gradient(1.3px 1.3px at 72% 82%, rgba(224, 242, 254, 0.75), transparent),
        radial-gradient(1px 1px at 56% 14%, rgba(255, 255, 255, 0.70), transparent),
        radial-gradient(1.4px 1.4px at 90% 54%, rgba(125, 211, 252, 0.75), transparent),
        radial-gradient(1.2px 1.2px at 10% 58%, rgba(165, 180, 252, 0.70), transparent);
    animation: exoStarsTwinkle 2.2s ease-in-out infinite alternate;
    pointer-events: none;
}}
.exo-splash-orbit-wrap {{
    position: relative;
    width: 156px;
    height: 156px;
    display: flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 24px;
    animation: exoPopIn 0.65s cubic-bezier(0.16, 1, 0.3, 1) both;
}}
.exo-splash-ring {{
    position: absolute;
    inset: 0;
    border-radius: 50%;
    border: 1.5px solid rgba(56, 189, 248, 0.32);
    border-top-color: #38bdf8;
    border-right-color: rgba(129, 140, 248, 0.75);
    animation: exoSpin 2.4s linear infinite;
}}
.exo-splash-ring::after {{
    content: "";
    position: absolute;
    top: -4px;
    left: 50%;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #7dd3fc;
    box-shadow: 0 0 12px 3px rgba(56, 189, 248, 0.85);
    transform: translateX(-50%);
}}
.exo-splash-ring-inner {{
    position: absolute;
    inset: 14px;
    border-radius: 50%;
    border: 1px dashed rgba(129, 140, 248, 0.38);
    animation: exoSpinReverse 3.6s linear infinite;
}}
.exo-splash-logo {{
    width: 96px;
    height: 96px;
    border-radius: 24px;
    box-shadow:
        0 0 36px rgba(56, 189, 248, 0.38),
        0 12px 32px rgba(2, 6, 23, 0.65);
    animation: exoFloat 2.2s ease-in-out infinite alternate;
}}
.exo-splash-title {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    font-size: 2.05rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    background: {splash_title_grad};
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent !important;
    margin: 0 0 6px 0;
    animation: exoSlideUp 0.65s cubic-bezier(0.16, 1, 0.3, 1) 0.18s both;
}}
.exo-splash-sub {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    font-size: 0.86rem;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: {splash_sub_color} !important;
    margin: 0 0 26px 0;
    animation: exoSlideUp 0.65s cubic-bezier(0.16, 1, 0.3, 1) 0.30s both;
}}
.exo-splash-bar {{
    width: 220px;
    height: 4px;
    border-radius: 999px;
    background: rgba(148, 163, 184, 0.24);
    overflow: hidden;
    margin-bottom: 12px;
    animation: exoSlideUp 0.55s ease 0.38s both;
}}
.exo-splash-bar-fill {{
    height: 100%;
    width: 0%;
    border-radius: 999px;
    background: linear-gradient(90deg, #0369a1, #4338ca);
    box-shadow: 0 0 12px rgba(56, 189, 248, 0.45);
    animation: exoProgress 1.65s cubic-bezier(0.22, 1, 0.36, 1) 0.20s forwards;
}}
.exo-splash-status {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    font-size: 0.78rem;
    color: {splash_status_color} !important;
    letter-spacing: 0.03em;
    animation: exoSlideUp 0.55s ease 0.45s both;
}}
@keyframes exoSpin {{
    to {{ transform: rotate(360deg); }}
}}
@keyframes exoSpinReverse {{
    to {{ transform: rotate(-360deg); }}
}}
@keyframes exoPopIn {{
    from {{ opacity: 0; transform: scale(0.76); }}
    to {{ opacity: 1; transform: scale(1); }}
}}
@keyframes exoFloat {{
    from {{ transform: translateY(0px); }}
    to {{ transform: translateY(-5px); }}
}}
@keyframes exoSlideUp {{
    from {{ opacity: 0; transform: translateY(14px); }}
    to {{ opacity: 1; transform: translateY(0); }}
}}
@keyframes exoProgress {{
    0% {{ width: 0%; }}
    55% {{ width: 72%; }}
    100% {{ width: 100%; }}
}}
@keyframes exoStarsTwinkle {{
    from {{ opacity: 0.55; }}
    to {{ opacity: 1; }}
}}
@keyframes exoSplashFadeOut {{
    0% {{ opacity: 1; transform: scale(1); visibility: visible; pointer-events: auto; }}
    99% {{ opacity: 0; transform: scale(1.03); visibility: visible; pointer-events: none; }}
    100% {{ opacity: 0; transform: scale(1.03); visibility: hidden; pointer-events: none; display: none; }}
}}
</style>
<div id="exo-splash" aria-hidden="true">
  <div class="exo-splash-orbit-wrap">
    <div class="exo-splash-ring"></div>
    <div class="exo-splash-ring-inner"></div>
    <img class="exo-splash-logo" src="{logo_uri}" alt="{title_txt}" />
  </div>
  <div class="exo-splash-title">{title_txt}</div>
  <div class="exo-splash-sub">{sub_txt}</div>
  <div class="exo-splash-bar"><div class="exo-splash-bar-fill"></div></div>
  <div class="exo-splash-status">{html.escape(loading_txt)}</div>
</div>
""",
        unsafe_allow_html=True,
    )


def main() -> None:
    df, meta = load_exoplanets()
    _init_session_state(meta)

    lang = get_lang()
    theme = get_theme()
    inject_theme_css(theme)
    _render_splash_animation(lang, theme)

    def _page_explorer_view() -> None:
        flt = st.session_state["explorer_filters"]
        df_filtered = filter_exoplanets(
            df=df,
            methods=tuple(flt["methods"]),
            year_range=tuple(flt["year_range"]),
            radius_range=tuple(flt["radius_range"]),
            include_na_radius=bool(flt["include_na_radius"]),
            locale=str(flt["locale"]),
        )
        render_explorer(df_full=df, df_filtered=df_filtered, max_points=int(flt["max_points"]))

    def _page_assistant_view() -> None:
        render_assistant(df=df, dataset_meta=meta)

    def _page_about_view() -> None:
        render_about(df=df, meta=meta)

    page_assistant = st.Page(
        _page_assistant_view,
        title=t("nav_assistant", lang),
        url_path="assistant",
    )
    page_explorer = st.Page(
        _page_explorer_view,
        title=t("nav_explorer", lang),
        url_path="explorer",
    )
    page_about = st.Page(
        _page_about_view,
        title=t("nav_about", lang),
        url_path="about",
    )

    def _page_home_view() -> None:
        render_home(
            df=df,
            meta=meta,
            page_assistant=page_assistant,
            page_explorer=page_explorer,
            page_about=page_about,
        )

    page_home = st.Page(
        _page_home_view,
        title=t("nav_home", lang),
        url_path="home",
        default=True,
    )

    pg = st.navigation([page_home, page_assistant, page_explorer, page_about], position="hidden")
    _render_sidebar(pg, page_home, page_assistant, page_explorer, page_about, meta)

    pg.run()

    # Boutons de téléchargement des livrables (PDF et Markdown) en pied de page
    root_dir = Path(__file__).resolve().parent.parent
    is_fr = lang == "fr"
    deliverables = (
        ("Fiche de choix (PDF)" if is_fr else "Data Choice (PDF)", "livrables/fiche_choix_donnes_Steve.pdf", "application/pdf", ":material/picture_as_pdf:", "footer_dl_fiche_pdf"),
        ("Fiche de choix (MD)" if is_fr else "Data Choice (MD)", "livrables/fiche_choix_donnees.md", "text/markdown", ":material/description:", "footer_dl_fiche_md"),
        ("Rapport (PDF)" if is_fr else "Report (PDF)", "livrables/rapport_MiniProjet_ANTONNELCON_Steve.pdf", "application/pdf", ":material/picture_as_pdf:", "footer_dl_rapport_pdf"),
        ("Rapport (MD)" if is_fr else "Report (MD)", "livrables/rapport.md", "text/markdown", ":material/description:", "footer_dl_rapport_md"),
        ("Notebook (.ipynb)", "notebooks/01_exploration_ANTONNELCON_Steve.ipynb", "application/x-ipynb+json", ":material/code:", "footer_dl_notebook"),
    )
    st.divider()
    foot_cols = st.columns(len(deliverables), gap="small")
    for col, (lbl, fname, mime_type, icon_name, key_name) in zip(foot_cols, deliverables):
        fpath = root_dir / fname
        with col:
            if fpath.exists():
                st.download_button(
                    label=lbl,
                    data=fpath.read_bytes(),
                    file_name=Path(fname).name,
                    mime=mime_type,
                    icon=icon_name,
                    use_container_width=True,
                    key=key_name,
                )
            else:
                st.link_button(
                    label=lbl,
                    url=f"https://github.com/an-Steve/Exoplanet-Studio/blob/main/{fname}",
                    icon=icon_name,
                    use_container_width=True,
                )

    st.markdown(
        f'<div class="sci-footer">{html.escape(t("footer_credit", lang))}</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
