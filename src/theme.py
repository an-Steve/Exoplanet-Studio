"""Système de design scientifique / SaaS (mode sombre & mode clair) + thème Plotly unifié.

Centralise :
- les palettes de couleurs (tokens sombre et clair),
- l'injection CSS responsive et le masquage des éléments parasites Streamlit,
- l'adaptation cohérente de tous les graphiques Plotly au thème actif.
"""
from __future__ import annotations

import base64
import io
from typing import Any

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageDraw

# Palette catégorielle scientifique contrastée et accessible (mode sombre & mode clair)
SCIENTIFIC_COLORWAY: list[str] = [
    "#38bdf8",  # Sky
    "#6366f1",  # Indigo
    "#10b981",  # Emerald
    "#f59e0b",  # Amber
    "#ec4899",  # Rose
    "#8b5cf6",  # Violet
    "#14b8a6",  # Teal
    "#ef4444",  # Red
    "#64748b",  # Slate
    "#06b6d4",  # Cyan
    "#84cc16",  # Lime
]

THEME_TOKENS: dict[str, dict[str, str]] = {
    "dark": {
        "bg_app": "#0b1120",
        "bg_sidebar": "#0f172a",
        "bg_card": "#131c31",
        "bg_card_elevated": "#1a2642",
        "bg_input": "#111a2e",
        "bg_hover": "#1e293b",
        "border": "rgba(148, 163, 184, 0.22)",
        "border_strong": "rgba(56, 189, 248, 0.40)",
        "text_primary": "#f1f5f9",
        "text_secondary": "#cbd5e1",
        "text_muted": "#94a3b8",
        "accent": "#38bdf8",
        "accent_btn_bg": "#0369a1",
        "accent_btn_fg": "#ffffff",
        "accent_soft": "rgba(56, 189, 248, 0.14)",
        "accent_border": "rgba(56, 189, 248, 0.38)",
        "accent_text": "#7dd3fc",
        "secondary_accent": "#818cf8",
        "secondary_soft": "rgba(129, 140, 248, 0.16)",
        "secondary_text": "#c7d2fe",
        "shadow_sm": "0 1px 2px rgba(2, 6, 23, 0.35)",
        "shadow_md": "0 8px 24px rgba(2, 6, 23, 0.40)",
        "plotly_template": "plotly_dark",
        "plotly_bg": "#131c31",
        "plotly_plot_bg": "#0f172a",
        "plotly_grid": "rgba(148, 163, 184, 0.14)",
        "plotly_zeroline": "rgba(148, 163, 184, 0.25)",
        "plotly_font": "#e2e8f0",
        "plotly_hover_bg": "#0f172a",
        "plotly_hover_border": "#38bdf8",
        "band_fill": "rgba(56, 189, 248, 0.12)",
        "band_line": "rgba(56, 189, 248, 0.55)",
        "hz_fill": "rgba(16, 185, 129, 0.14)",
        "hz_line": "rgba(16, 185, 129, 0.55)",
    },
    "light": {
        "bg_app": "#f8fafc",
        "bg_sidebar": "#ffffff",
        "bg_card": "#ffffff",
        "bg_card_elevated": "#f1f5f9",
        "bg_input": "#ffffff",
        "bg_hover": "#e2e8f0",
        "border": "#cbd5e1",
        "border_strong": "#38bdf8",
        "text_primary": "#0f172a",
        "text_secondary": "#334155",
        "text_muted": "#475569",
        "accent": "#0369a1",
        "accent_btn_bg": "#0369a1",
        "accent_btn_fg": "#ffffff",
        "accent_soft": "rgba(3, 105, 161, 0.10)",
        "accent_border": "rgba(3, 105, 161, 0.34)",
        "accent_text": "#075985",
        "secondary_accent": "#4338ca",
        "secondary_soft": "rgba(67, 56, 202, 0.10)",
        "secondary_text": "#3730a3",
        "shadow_sm": "0 1px 3px rgba(15, 23, 42, 0.06)",
        "shadow_md": "0 6px 20px rgba(15, 23, 42, 0.08)",
        "plotly_template": "plotly_white",
        "plotly_bg": "#ffffff",
        "plotly_plot_bg": "#f8fafc",
        "plotly_grid": "#e2e8f0",
        "plotly_zeroline": "#cbd5e1",
        "plotly_font": "#0f172a",
        "plotly_hover_bg": "#ffffff",
        "plotly_hover_border": "#0369a1",
        "band_fill": "rgba(3, 105, 161, 0.10)",
        "band_line": "rgba(3, 105, 161, 0.50)",
        "hz_fill": "rgba(16, 185, 129, 0.12)",
        "hz_line": "rgba(16, 185, 129, 0.50)",
    },
}


def get_theme() -> str:
    """Retourne le thème actif ('dark' ou 'light') depuis st.session_state."""
    theme = st.session_state.get("theme", "dark")
    return theme if theme in THEME_TOKENS else "dark"


def get_tokens(theme_name: str | None = None) -> dict[str, str]:
    """Retourne le dictionnaire de tokens de design pour le thème actif."""
    active = theme_name if theme_name in THEME_TOKENS else get_theme()
    return THEME_TOKENS[active]


def inject_theme_css(theme_name: str | None = None) -> None:
    """Injecte le CSS complet du thème scientifique SaaS et masque les éléments parasites."""
    active = theme_name if theme_name in THEME_TOKENS else get_theme()
    tk = THEME_TOKENS[active]
    color_scheme = "dark" if active == "dark" else "light"
    wait_green_text = "#34d399" if active == "dark" else "#065f46"
    wait_green_bg = "rgba(16, 185, 129, 0.14)" if active == "dark" else "rgba(5, 150, 105, 0.11)"
    wait_green_border = "rgba(52, 211, 153, 0.42)" if active == "dark" else "rgba(5, 150, 105, 0.36)"
    wait_err_text = "#fca5a5" if active == "dark" else "#991b1b"
    wait_err_bg = "rgba(239, 68, 68, 0.14)" if active == "dark" else "rgba(220, 38, 38, 0.10)"
    wait_err_border = "rgba(248, 113, 113, 0.44)" if active == "dark" else "rgba(220, 38, 38, 0.34)"
    ah_bg = (
        "radial-gradient(ellipse 38% 72% at 6% 12%, rgba(56, 189, 248, 0.16), transparent 70%), "
        "radial-gradient(ellipse 38% 72% at 94% 12%, rgba(129, 140, 248, 0.17), transparent 70%), "
        "radial-gradient(ellipse 46% 45% at 50% 108%, rgba(16, 185, 129, 0.10), transparent 72%), "
        "linear-gradient(160deg, #131e36 0%, #111a2e 55%, #16233d 100%)"
        if active == "dark"
        else "radial-gradient(ellipse 38% 72% at 6% 12%, rgba(3, 105, 161, 0.09), transparent 70%), "
        "radial-gradient(ellipse 38% 72% at 94% 12%, rgba(67, 56, 202, 0.09), transparent 70%), "
        "radial-gradient(ellipse 46% 45% at 50% 108%, rgba(16, 185, 129, 0.06), transparent 72%), "
        "linear-gradient(160deg, #ffffff 0%, #f8fbff 55%, #f1f5fc 100%)"
    )
    ah_border = "rgba(56, 189, 248, 0.28)" if active == "dark" else "rgba(3, 105, 161, 0.22)"
    ah_border_hover = "rgba(56, 189, 248, 0.56)" if active == "dark" else "rgba(3, 105, 161, 0.46)"
    ah_shadow = (
        "0 10px 30px rgba(2, 6, 23, 0.42), inset 0 1px 0 rgba(255, 255, 255, 0.06)"
        if active == "dark"
        else "0 8px 24px rgba(15, 23, 42, 0.07), inset 0 1px 0 rgba(255, 255, 255, 0.9)"
    )
    ah_shadow_hover = (
        "0 14px 36px rgba(2, 6, 23, 0.52), 0 0 28px rgba(56, 189, 248, 0.14), inset 0 1px 0 rgba(255, 255, 255, 0.09)"
        if active == "dark"
        else "0 12px 30px rgba(15, 23, 42, 0.10), 0 0 22px rgba(3, 105, 161, 0.10), inset 0 1px 0 rgba(255, 255, 255, 0.95)"
    )
    ah_icon_bg = "rgba(15, 23, 42, 0.62)" if active == "dark" else "rgba(255, 255, 255, 0.86)"
    ah_icon_border = "rgba(56, 189, 248, 0.28)" if active == "dark" else "rgba(3, 105, 161, 0.20)"
    ah_icon_border_r = "rgba(129, 140, 248, 0.30)" if active == "dark" else "rgba(67, 56, 202, 0.20)"
    ah_icon_glow_l = "0 6px 18px rgba(56, 189, 248, 0.16)" if active == "dark" else "0 4px 14px rgba(3, 105, 161, 0.10)"
    ah_icon_glow_r = "0 6px 18px rgba(129, 140, 248, 0.16)" if active == "dark" else "0 4px 14px rgba(67, 56, 202, 0.10)"
    ah_star_color = "#bae6fd" if active == "dark" else "#0284c7"
    ah_sheen = (
        "linear-gradient(115deg, transparent 28%, rgba(125, 211, 252, 0.07) 50%, transparent 72%)"
        if active == "dark"
        else "linear-gradient(115deg, transparent 28%, rgba(3, 105, 161, 0.05) 50%, transparent 72%)"
    )
    ah_title_shadow = "0 0 24px rgba(56, 189, 248, 0.20)" if active == "dark" else "none"
    ah_orbit_opacity = "0.18" if active == "dark" else "0.13"
    light_extra_css = (
        """
/* --- Correctifs spécifiques mode clair (surcouche sur base="dark" de Streamlit) --- */
[data-testid="stCode"] pre code,
[data-testid="stMarkdownPre"] pre code {
    color: #0f172a !important;
}
[data-testid="stCode"] .token.comment,
[data-testid="stCode"] .token.prolog,
[data-testid="stCode"] .token.doctype,
[data-testid="stCode"] .token.cdata {
    color: #64748b !important;
}
[data-testid="stCode"] .token.punctuation {
    color: #334155 !important;
}
[data-testid="stCode"] .token.property,
[data-testid="stCode"] .token.tag,
[data-testid="stCode"] .token.boolean,
[data-testid="stCode"] .token.number,
[data-testid="stCode"] .token.constant,
[data-testid="stCode"] .token.symbol {
    color: #b45309 !important;
}
[data-testid="stCode"] .token.selector,
[data-testid="stCode"] .token.attr-name,
[data-testid="stCode"] .token.string,
[data-testid="stCode"] .token.char,
[data-testid="stCode"] .token.builtin {
    color: #047857 !important;
}
[data-testid="stCode"] .token.operator,
[data-testid="stCode"] .token.entity,
[data-testid="stCode"] .token.url {
    color: #0369a1 !important;
}
[data-testid="stCode"] .token.atrule,
[data-testid="stCode"] .token.attr-value,
[data-testid="stCode"] .token.keyword {
    color: #4f46e5 !important;
}
[data-testid="stCode"] .token.function,
[data-testid="stCode"] .token.class-name {
    color: #0284c7 !important;
}
div[data-testid="stDataFrame"] canvas {
    filter: invert(0.94) hue-rotate(180deg) contrast(1.04);
}
div[data-testid="stJson"],
div[data-testid="stJson"] .react-json-view {
    background-color: var(--surface-alt) !important;
    color: var(--text) !important;
}
div[data-testid="stJson"] .object-key,
div[data-testid="stJson"] .node-ellipsis,
div[data-testid="stJson"] .brace-row,
div[data-testid="stJson"] .object-size,
div[data-testid="stJson"] span {
    color: var(--text) !important;
}
div[data-testid="stJson"] .string-value {
    color: #047857 !important;
}
div[data-testid="stJson"] .variable-value {
    color: #075985 !important;
}
div[data-testid="stJson"] svg {
    fill: var(--text-secondary) !important;
    color: var(--text-secondary) !important;
}
[data-testid="stCheckbox"] label[data-baseweb="checkbox"] > span:first-of-type {
    background-color: #ffffff !important;
    border: 1.5px solid #64748b !important;
}
[data-testid="stCheckbox"] label[data-baseweb="checkbox"]:has(input:checked) > span:first-of-type {
    background-color: var(--accent) !important;
    border-color: var(--accent) !important;
}
[data-testid="stCheckbox"] label[data-baseweb="checkbox"] > div:first-of-type {
    background-color: #cbd5e1 !important;
}
[data-testid="stCheckbox"] label[data-baseweb="checkbox"]:has(input:checked) > div:first-of-type {
    background-color: var(--accent) !important;
}
[data-testid="stCheckbox"] label[data-baseweb="checkbox"] > div:first-of-type > div {
    background-color: #ffffff !important;
}
"""
        if active == "light"
        else ""
    )

    st.markdown(
        f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Noto+Sans+Tamil:wght@400;500;600;700&display=swap');

:root,
.stApp {{
    /* Variables CSS canoniques du thème */
    --bg: {tk["bg_app"]};
    --surface: {tk["bg_card"]};
    --surface-alt: {tk["bg_card_elevated"]};
    --text: {tk["text_primary"]};
    --border: {tk["border"]};
    --accent: {tk["accent"]};
    --accent-btn-bg: {tk["accent_btn_bg"]};
    --accent-btn-fg: {tk["accent_btn_fg"]};
    /* Alias sémantiques complets */
    --bg-app: var(--bg);
    --bg-sidebar: {tk["bg_sidebar"]};
    --bg-card: var(--surface);
    --bg-card-elevated: var(--surface-alt);
    --bg-input: {tk["bg_input"]};
    --bg-hover: {tk["bg_hover"]};
    --border-subtle: var(--border);
    --border-strong: {tk["border_strong"]};
    --text-primary: var(--text);
    --text-secondary: {tk["text_secondary"]};
    --text-muted: {tk["text_muted"]};
    --accent-soft: {tk["accent_soft"]};
    --accent-border: {tk["accent_border"]};
    --accent-text: {tk["accent_text"]};
    --secondary-accent: {tk["secondary_accent"]};
    --secondary-soft: {tk["secondary_soft"]};
    --secondary-text: {tk["secondary_text"]};
    --shadow-sm: {tk["shadow_sm"]};
    --shadow-md: {tk["shadow_md"]};
    /* Couleurs du chronomètre d'attente (contraste WCAG >= 4.5:1 sombre & clair) */
    --wait-green-text: {wait_green_text};
    --wait-green-bg: {wait_green_bg};
    --wait-green-border: {wait_green_border};
    --wait-err-text: {wait_err_text};
    --wait-err-bg: {wait_err_bg};
    --wait-err-border: {wait_err_border};
    /* Variables CSS du bloc Récap de votre demande (lavande clair, contraste >= 7:1) */
    --recap-bg: linear-gradient(135deg, #ede9fe 0%, #e4dcff 100%);
    --recap-bg-solid: #ede9fe;
    --recap-border: #c4b5fd;
    --recap-shadow: 0 8px 24px rgba(109, 40, 217, 0.14), 0 2px 6px rgba(76, 29, 149, 0.08);
    --recap-text: #1e1b4b;
    --recap-label: #4c1d95;
    --recap-accent: #6d28d9;
    --recap-chip-bg: rgba(255, 255, 255, 0.68);
    --recap-chip-bg-hover: rgba(255, 255, 255, 0.94);
    --recap-chip-border: #c4b5fd;
    --recap-chip-border-strong: #a78bfa;
    --recap-chip-text: #3b0764;
    --recap-btn-primary-bg: #7c3aed;
    --recap-btn-primary-hover: #6d28d9;
    --recap-btn-primary-fg: #ffffff;
    --recap-focus-ring: #6d28d9;
    /* Variables CSS d'espacement homogènes */
    --space-xs: 6px;
    --space-sm: 10px;
    --space-md: 14px;
    --space-card: 16px;
    --space-lg: 26px;
    --space-xl: 32px;
    /* Surcouche des variables internes Streamlit */
    --background-color: var(--bg);
    --secondary-background-color: var(--surface);
    --text-color: var(--text);
    --primary-color: var(--accent);
    color-scheme: {color_scheme};
}}

/* Variables CSS du composant d'attente IA (.ai-wait) : clair par défaut + sombre système */
:root {{
    --ai-wait-bg: #ffffff;
    --ai-wait-bg-elevated: #f8fafc;
    --ai-wait-border: #cbd5e1;
    --ai-wait-shadow: 0 6px 20px rgba(15, 23, 42, 0.08);
    --ai-wait-text: #0f172a;
    --ai-wait-muted: #475569;
    --ai-wait-accent: #0369a1;
    --ai-wait-accent-2: #4338ca;
    --ai-wait-accent-soft: rgba(3, 105, 161, 0.12);
    --ai-wait-accent-border: rgba(3, 105, 161, 0.30);
    --ai-wait-done: #10b981;
    --ai-wait-upcoming: rgba(148, 163, 184, 0.35);
    --ai-wait-code-bg: rgba(3, 105, 161, 0.09);
    --ai-wait-code-border: rgba(3, 105, 161, 0.25);
    --ai-wait-code-text: #075985;
    --ai-wait-badge-bg: rgba(3, 105, 161, 0.10);
    --ai-wait-badge-border: rgba(3, 105, 161, 0.28);
    --ai-wait-badge-text: #075985;
    --ai-wait-track: rgba(148, 163, 184, 0.24);
    --ai-wait-radius: 14px;
    --ai-wait-pad-y: 14px;
    --ai-wait-pad-x: 18px;
    --ai-wait-gap: 10px;
}}
@media (prefers-color-scheme: dark) {{
    :root {{
        --ai-wait-bg: #131c31;
        --ai-wait-bg-elevated: #1a2642;
        --ai-wait-border: rgba(56, 189, 248, 0.34);
        --ai-wait-shadow: 0 8px 24px rgba(2, 6, 23, 0.42), 0 0 22px rgba(56, 189, 248, 0.12);
        --ai-wait-text: #f1f5f9;
        --ai-wait-muted: #94a3b8;
        --ai-wait-accent: #38bdf8;
        --ai-wait-accent-2: #818cf8;
        --ai-wait-accent-soft: rgba(56, 189, 248, 0.16);
        --ai-wait-accent-border: rgba(56, 189, 248, 0.38);
        --ai-wait-done: #34d399;
        --ai-wait-upcoming: rgba(148, 163, 184, 0.26);
        --ai-wait-code-bg: rgba(56, 189, 248, 0.12);
        --ai-wait-code-border: rgba(56, 189, 248, 0.32);
        --ai-wait-code-text: #7dd3fc;
        --ai-wait-badge-bg: rgba(56, 189, 248, 0.14);
        --ai-wait-badge-border: rgba(56, 189, 248, 0.34);
        --ai-wait-badge-text: #7dd3fc;
        --ai-wait-track: rgba(148, 163, 184, 0.20);
    }}
}}
/* Synchronisation des variables .ai-wait avec le basculeur de thème interne Streamlit */
.stApp {{
    --ai-wait-bg: var(--bg-card);
    --ai-wait-bg-elevated: var(--bg-card-elevated);
    --ai-wait-border: var(--border-strong);
    --ai-wait-shadow: var(--shadow-md), 0 0 20px var(--accent-soft);
    --ai-wait-text: var(--text-primary);
    --ai-wait-muted: var(--text-muted);
    --ai-wait-accent: var(--accent);
    --ai-wait-accent-2: var(--secondary-accent);
    --ai-wait-accent-soft: var(--accent-soft);
    --ai-wait-accent-border: var(--accent-border);
    --ai-wait-done: var(--wait-green-text);
    --ai-wait-upcoming: var(--border-subtle);
    --ai-wait-code-bg: var(--accent-soft);
    --ai-wait-code-border: var(--accent-border);
    --ai-wait-code-text: var(--accent-text);
    --ai-wait-badge-bg: var(--accent-soft);
    --ai-wait-badge-border: var(--accent-border);
    --ai-wait-badge-text: var(--accent-text);
    --ai-wait-track: var(--border-subtle);
}}

/* --- Masquage des éléments parasites Streamlit (tout en gardant le bouton de réouverture de la barre latérale) --- */
#MainMenu,
footer,
[data-testid="stMainMenu"],
[data-testid="stMainMenuButton"],
[data-testid="stToolbarActions"],
[data-testid="stHeaderActionElements"],
[data-testid="stAppDeployButton"],
[data-testid="stDecoration"],
[data-testid="stSkipToContent"],
a[href="#main-content"],
a[data-testid="stSkipLink"],
[data-testid="stSkipToMainContent"] {{
    display: none !important;
    visibility: hidden !important;
}}

/* En-tête transparent avec bouton de réouverture de barre latérale toujours visible et cliquable */
header[data-testid="stHeader"],
[data-testid="stAppHeader"] {{
    background: transparent !important;
    border-bottom: none !important;
    height: 2.5rem !important;
    pointer-events: none !important;
}}
header[data-testid="stHeader"] button,
[data-testid="stAppHeader"] button,
[data-testid="stExpandSidebarButton"],
[data-testid="stSidebarCollapseButton"] {{
    pointer-events: auto !important;
}}
[data-testid="stExpandSidebarButton"],
[data-testid="stSidebarCollapseButton"] {{
    display: inline-flex !important;
    visibility: visible !important;
    opacity: 1 !important;
    color: var(--text-primary) !important;
}}
[data-testid="stExpandSidebarButton"] button,
[data-testid="stSidebarCollapseButton"] button {{
    background-color: var(--bg-card) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 8px !important;
    color: var(--text-primary) !important;
    box-shadow: var(--shadow-sm) !important;
}}
[data-testid="stExpandSidebarButton"] button:hover,
[data-testid="stSidebarCollapseButton"] button:hover {{
    border-color: var(--accent) !important;
    background-color: var(--bg-hover) !important;
}}
[data-testid="stExpandSidebarButton"] svg,
[data-testid="stSidebarCollapseButton"] svg {{
    fill: var(--text-primary) !important;
    color: var(--text-primary) !important;
}}

/* --- Surface globale & typographie --- */
html, body, .stApp, [data-testid="stAppViewContainer"], section[data-testid="stMain"], [data-testid="stMain"] {{
    background-color: var(--bg-app) !important;
    color: var(--text-primary) !important;
    font-family: 'Inter', 'Noto Sans Tamil', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
}}

.main .block-container,
section[data-testid="stMain"] .block-container,
[data-testid="stMainBlockContainer"],
.stMainBlockContainer {{
    padding-top: 0.75rem !important;
    padding-bottom: 2rem !important;
    max-width: 1380px !important;
}}

/* Supprime l'espace vide créé par le bloc <style> injecté avant le contenu */
div[data-testid="stElementContainer"]:has(> div[data-testid="stMarkdown"] style:only-child) {{
    display: none !important;
}}

h1, h2, h3, h4, h5, h6,
[data-testid="stMarkdownContainer"],
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] strong,
[data-testid="stMarkdownContainer"] em,
[data-testid="stText"],
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] p,
[data-testid="stCheckbox"] label,
[data-testid="stCheckbox"] p,
label {{
    color: var(--text-primary) !important;
}}
[data-testid="stMarkdownContainer"] a {{
    color: var(--accent-text) !important;
}}
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p,
[data-testid="stImageCaption"],
[data-testid="InputInstructions"] {{
    color: var(--text-secondary) !important;
}}
hr,
[data-testid="stHeadingDivider"] {{
    border-color: var(--border-subtle) !important;
}}

/* Code inline & blocs de code */
[data-testid="stMarkdownContainer"] code,
[data-testid="stCaptionContainer"] code {{
    background-color: var(--bg-card-elevated) !important;
    color: var(--accent-text) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 5px !important;
    padding: 1px 5px !important;
}}
[data-testid="stCode"],
[data-testid="stCode"] > div,
[data-testid="stCode"] pre,
[data-testid="stMarkdownPre"] pre {{
    background-color: var(--bg-card-elevated) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 8px !important;
}}
[data-testid="stCode"] pre code,
[data-testid="stMarkdownPre"] pre code {{
    background-color: transparent !important;
    border: none !important;
    padding: 0 !important;
}}
[data-testid="stJson"] {{
    background-color: var(--bg-card-elevated) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 8px !important;
    padding: 8px !important;
}}

/* --- Barre latérale épurée et compacte (tout visible sans défilement) --- */
section[data-testid="stSidebar"],
[data-testid="stSidebarContent"],
[data-testid="stSidebarHeader"],
[data-testid="stSidebarUserContent"] {{
    background-color: var(--bg-sidebar) !important;
}}
section[data-testid="stSidebar"] {{
    border-right: 1px solid var(--border-subtle) !important;
}}
section[data-testid="stSidebar"] > div:first-child {{
    padding-top: 0.35rem !important;
}}
[data-testid="stSidebarHeader"] {{
    padding: 0.45rem 0.9rem 0 0.9rem !important;
    height: auto !important;
    min-height: 0 !important;
    margin-bottom: 0 !important;
}}
[data-testid="stSidebarUserContent"] {{
    padding: var(--space-sm) var(--space-card) var(--space-md) var(--space-card) !important;
}}
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{
    display: flex !important;
    flex-direction: column !important;
    gap: var(--space-sm) !important;
}}
section[data-testid="stSidebar"] .stButton > button {{
    padding: 0.42rem 0.8rem !important;
    min-height: 2.35rem !important;
    font-size: 0.84rem !important;
}}
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] {{
    margin-bottom: var(--space-sm) !important;
    min-height: 0 !important;
}}
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {{
    font-size: 0.80rem !important;
    line-height: 1.3 !important;
}}
section[data-testid="stSidebar"] [data-baseweb="select"] > div {{
    min-height: 38px !important;
    padding-top: 2px !important;
    padding-bottom: 2px !important;
    font-size: 0.84rem !important;
}}
section[data-testid="stSidebar"] [data-testid="stCheckbox"] {{
    margin-top: var(--space-xs) !important;
    margin-bottom: var(--space-xs) !important;
}}
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
section[data-testid="stSidebar"] label {{
    color: var(--text-primary) !important;
}}
.sidebar-brand {{
    display: flex;
    align-items: center;
    gap: var(--space-sm);
    padding: 4px 2px var(--space-card) 2px;
    margin-bottom: var(--space-xs);
    border-bottom: 1px solid var(--border-subtle);
}}
.sidebar-brand-mark {{
    width: 32px;
    height: 32px;
    border-radius: 8px;
    background: linear-gradient(135deg, var(--accent), var(--secondary-accent));
    display: flex;
    align-items: center;
    justify-content: center;
    color: #ffffff !important;
    font-weight: 700;
    font-size: 0.88rem;
    letter-spacing: -0.02em;
    flex-shrink: 0;
}}
.sidebar-brand-title {{
    font-size: 0.96rem;
    font-weight: 700;
    color: var(--text-primary) !important;
    line-height: 1.25;
}}
.sidebar-brand-sub {{
    font-size: 0.72rem;
    color: var(--text-secondary) !important;
    letter-spacing: 0.02em;
}}
.sidebar-section-label {{
    font-size: 0.70rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--text-muted) !important;
    margin: var(--space-md) 0 var(--space-xs) 2px !important;
    padding-top: 0;
    line-height: 1.3;
}}
.sidebar-section-label.sidebar-personal-label {{
    margin-top: var(--space-xs) !important;
}}
section[data-testid="stSidebar"] div[data-testid="stElementContainer"]:has(.sidebar-brand) + div[data-testid="stElementContainer"] .sidebar-section-label {{
    margin-top: var(--space-xs) !important;
}}

/* --- Titres de sections, séparateurs et conteneurs dans la zone principale --- */
[data-testid="stMain"] [data-testid="stHeading"] {{
    margin-top: var(--space-lg) !important;
    margin-bottom: var(--space-md) !important;
}}
[data-testid="stMain"] [data-testid="stHeading"] h1,
[data-testid="stMain"] [data-testid="stHeading"] h2,
[data-testid="stMain"] [data-testid="stHeading"] h3 {{
    margin: 0 !important;
    line-height: 1.3 !important;
}}
[data-testid="stMain"] [data-testid="stCaptionContainer"] {{
    margin-top: var(--space-sm) !important;
    margin-bottom: var(--space-sm) !important;
}}
[data-testid="stMain"] hr {{
    margin: var(--space-lg) 0 !important;
}}

/* --- En-tête de page (Hero sobre SaaS) --- */
.sci-hero {{
    background-color: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 22px 24px;
    margin-bottom: var(--space-lg);
    box-shadow: var(--shadow-sm);
}}
.sci-hero h1 {{
    margin: 0 0 var(--space-sm) 0;
    font-size: 1.55rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--text-primary) !important;
}}
.sci-hero p {{
    margin: 0 0 var(--space-md) 0;
    font-size: 0.92rem;
    line-height: 1.55;
    color: var(--text-secondary) !important;
}}
.sci-badges {{
    display: flex;
    flex-wrap: wrap;
    gap: var(--space-sm);
    margin-top: var(--space-xs);
}}
.sci-badge {{
    display: inline-flex;
    align-items: center;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    background-color: var(--accent-soft);
    border: 1px solid var(--accent-border);
    color: var(--accent-text) !important;
}}
.sci-badge.secondary {{
    background-color: var(--secondary-soft);
    border-color: var(--border-subtle);
    color: var(--secondary-text) !important;
}}

/* --- Cartes & Conteneurs --- */
.sci-card {{
    background-color: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: var(--space-card) 20px;
    margin-bottom: var(--space-md);
    box-shadow: var(--shadow-sm);
}}
.sci-card h3 {{
    margin: 0 0 var(--space-sm) 0;
    font-size: 1.02rem;
    font-weight: 600;
    color: var(--text-primary) !important;
}}
.sci-card p {{
    color: var(--text-secondary) !important;
    font-size: 0.90rem;
    line-height: 1.55;
}}
.sci-note {{
    font-size: 0.80rem;
    color: var(--text-secondary) !important;
    padding: 6px 12px;
    border-radius: 8px;
    background-color: var(--bg-card-elevated);
    border: 1px solid var(--border-subtle);
    display: inline-block;
    margin-bottom: var(--space-sm);
}}

/* --- Métriques Streamlit (st.metric) --- */
div[data-testid="stMetric"] {{
    background-color: var(--bg-card) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 12px !important;
    padding: var(--space-card) !important;
    box-shadow: var(--shadow-sm) !important;
}}
div[data-testid="stMetricLabel"] p {{
    color: var(--text-secondary) !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}}
div[data-testid="stMetricValue"] {{
    color: var(--text-primary) !important;
    font-size: 1.45rem !important;
    font-weight: 700 !important;
}}
div[data-testid="stMetricDelta"] {{
    font-size: 0.78rem !important;
}}

/* --- Cartes KPI avec icône d'aide interactive (?) & infobulle flottante --- */
.exo-kpi-card {{
    background-color: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 18px 20px;
    margin-bottom: var(--space-md);
    box-shadow: var(--shadow-sm);
    height: calc(100% - var(--space-md));
    min-height: 96px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    gap: 5px;
    animation: uiFadeSlideUp 0.4s cubic-bezier(0.16, 1, 0.3, 1) both;
    transition: border-color 0.22s ease, box-shadow 0.22s ease, transform 0.22s ease;
}}
.exo-kpi-card:hover {{
    border-color: var(--accent-border);
    transform: translateY(-2px);
    box-shadow: var(--shadow-md);
}}
.exo-kpi-label {{
    color: var(--text-secondary) !important;
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    line-height: 1.3;
}}
.exo-kpi-value-row {{
    display: flex;
    align-items: center;
    gap: 7px;
    flex-wrap: nowrap;
    min-width: 0;
}}
.exo-kpi-value {{
    color: var(--text-primary) !important;
    font-size: 1.45rem;
    font-weight: 700;
    line-height: 1.25;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
}}
.exo-kpi-delta {{
    font-size: 0.78rem;
    color: var(--text-muted) !important;
    line-height: 1.35;
    margin-top: 2px;
}}
.exo-kpi-help-btn {{
    position: relative;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 17px;
    height: 17px;
    min-width: 17px;
    padding: 0;
    margin: 0;
    border-radius: 50%;
    border: 1px solid var(--border-subtle);
    background-color: var(--bg-card-elevated);
    color: var(--text-muted) !important;
    font-family: inherit;
    font-size: 0.68rem;
    font-weight: 700;
    line-height: 1;
    cursor: pointer;
    flex-shrink: 0;
    transition: color 0.16s ease, border-color 0.16s ease, background-color 0.16s ease, transform 0.16s ease, box-shadow 0.16s ease;
}}
.exo-kpi-help-btn:hover,
.exo-kpi-help-btn:focus-visible,
.exo-kpi-help-btn[aria-expanded="true"] {{
    color: var(--accent-text) !important;
    border-color: var(--accent);
    background-color: var(--accent-soft);
    transform: scale(1.08);
    box-shadow: 0 0 0 2px var(--accent-soft);
}}
.exo-kpi-help-btn:focus-visible {{
    outline: 2px solid var(--accent);
    outline-offset: 2px;
}}
@media (max-width: 768px), (pointer: coarse) {{
    .exo-kpi-help-btn::after {{
        content: "";
        position: absolute;
        top: 50%;
        left: 50%;
        width: 36px;
        height: 36px;
        transform: translate(-50%, -50%);
    }}
}}
@media (max-width: 768px) {{
    .exo-kpi-value {{
        font-size: 1.18rem;
    }}
}}
/* Portail flottant d'infobulle KPI (monté dans document.body pour éviter toute coupure) */
#exo-kpi-tooltip {{
    position: fixed;
    z-index: 999999;
    max-width: min(295px, calc(100vw - 24px));
    padding: 10px 13px;
    border-radius: 11px;
    background: rgba(15, 23, 42, 0.94);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(56, 189, 248, 0.36);
    box-shadow: 0 12px 32px rgba(2, 6, 23, 0.46), 0 0 0 1px rgba(15, 23, 42, 0.35);
    color: #f1f5f9;
    font-family: 'Inter', 'Noto Sans Tamil', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    font-size: 0.79rem;
    line-height: 1.48;
    opacity: 0;
    visibility: hidden;
    pointer-events: none;
    transform: translateY(5px);
    transition: opacity 0.18s cubic-bezier(0.16, 1, 0.3, 1), transform 0.18s cubic-bezier(0.16, 1, 0.3, 1), visibility 0.18s ease;
    box-sizing: border-box;
}}
#exo-kpi-tooltip[data-placement="bottom"] {{
    transform: translateY(-5px);
}}
#exo-kpi-tooltip.is-visible {{
    opacity: 1;
    visibility: visible;
    pointer-events: auto;
    transform: translateY(0);
}}
#exo-kpi-tooltip .exo-kpi-tooltip-title {{
    font-size: 0.71rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #7dd3fc;
    margin-bottom: 4px;
}}
#exo-kpi-tooltip .exo-kpi-tooltip-body {{
    color: #e2e8f0;
    margin: 0;
}}
#exo-kpi-tooltip .exo-kpi-tooltip-arrow {{
    position: absolute;
    width: 10px;
    height: 10px;
    left: var(--arrow-x, 50%);
    margin-left: -5px;
    background: rgba(15, 23, 42, 0.96);
    transform: rotate(45deg);
    pointer-events: none;
}}
#exo-kpi-tooltip[data-placement="top"] .exo-kpi-tooltip-arrow {{
    bottom: -6px;
    border-right: 1px solid rgba(56, 189, 248, 0.36);
    border-bottom: 1px solid rgba(56, 189, 248, 0.36);
}}
#exo-kpi-tooltip[data-placement="bottom"] .exo-kpi-tooltip-arrow {{
    top: -6px;
    border-left: 1px solid rgba(56, 189, 248, 0.36);
    border-top: 1px solid rgba(56, 189, 248, 0.36);
}}
div[data-testid="stElementContainer"]:has(.kpi-tooltip-ctrl-marker),
div[data-testid="stElementContainer"]:has(.kpi-tooltip-ctrl-marker) + div[data-testid="stElementContainer"] {{
    display: none !important;
    height: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
    overflow: hidden !important;
}}

/* --- Boutons, formulaires, inputs --- */
.stButton > button,
.stDownloadButton > button,
.stFormSubmitButton > button,
.stLinkButton > a,
button[data-testid="stPopoverButton"],
button[data-testid="stBaseButton-secondary"],
button[data-testid="stBaseButton-secondaryFormSubmit"],
a[data-testid="stBaseLinkButton-secondary"] {{
    border-radius: 9px !important;
    font-weight: 500 !important;
    font-size: 0.86rem !important;
    border: 1px solid var(--border-subtle) !important;
    background-color: var(--bg-card) !important;
    color: var(--text-primary) !important;
    transition: border-color 0.15s ease, background-color 0.15s ease, box-shadow 0.15s ease !important;
}}
.stButton > button p,
.stDownloadButton > button p,
.stFormSubmitButton > button p,
.stLinkButton > a p,
button[data-testid="stPopoverButton"] p,
button[data-testid="stPopoverButton"] svg,
button[data-testid="stBaseButton-secondary"] p,
button[data-testid="stBaseButton-secondaryFormSubmit"] p,
a[data-testid="stBaseLinkButton-secondary"] p {{
    color: var(--text-primary) !important;
    fill: var(--text-primary) !important;
}}
.stButton > button:hover,
.stDownloadButton > button:hover,
.stFormSubmitButton > button:hover,
.stLinkButton > a:hover,
button[data-testid="stPopoverButton"]:hover,
button[data-testid="stBaseButton-secondary"]:hover,
button[data-testid="stBaseButton-secondaryFormSubmit"]:hover,
a[data-testid="stBaseLinkButton-secondary"]:hover {{
    border-color: var(--accent) !important;
    background-color: var(--bg-hover) !important;
}}
.stButton > button[kind="primary"],
.stDownloadButton > button[kind="primary"],
.stFormSubmitButton > button[kind="primary"],
.stLinkButton > a[kind="primary"],
button[data-testid="stBaseButton-primary"],
button[data-testid="stBaseButton-primaryFormSubmit"],
a[data-testid="stBaseLinkButton-primary"] {{
    background-color: var(--accent-btn-bg) !important;
    border-color: var(--accent-btn-bg) !important;
    color: var(--accent-btn-fg) !important;
}}
.stButton > button[kind="primary"]:hover,
.stDownloadButton > button[kind="primary"]:hover,
.stFormSubmitButton > button[kind="primary"]:hover,
.stLinkButton > a[kind="primary"]:hover,
button[data-testid="stBaseButton-primary"]:hover,
button[data-testid="stBaseButton-primaryFormSubmit"]:hover,
a[data-testid="stBaseLinkButton-primary"]:hover {{
    background-color: var(--accent-btn-bg) !important;
    border-color: var(--accent-btn-bg) !important;
    filter: brightness(0.92);
    color: var(--accent-btn-fg) !important;
}}
.stButton > button[kind="primary"] *,
.stDownloadButton > button[kind="primary"] *,
.stFormSubmitButton > button[kind="primary"] *,
.stLinkButton > a[kind="primary"] *,
button[data-testid="stBaseButton-primary"] *,
button[data-testid="stBaseButton-primary"] p,
button[data-testid="stBaseButton-primaryFormSubmit"] *,
button[data-testid="stBaseButton-primaryFormSubmit"] p,
a[data-testid="stBaseLinkButton-primary"] *,
a[data-testid="stBaseLinkButton-primary"] p {{
    color: var(--accent-btn-fg) !important;
}}

/* Champs de saisie, selectbox, multiselect, popovers, tooltips (élimination totale du fond sombre en mode clair) */
[data-testid="stTextInputRootElement"],
[data-testid="stTextInputRootElement"] > div,
[data-testid="stTextInputRootElement"] input,
[data-testid="stTextArea"] [data-baseweb="textarea"],
[data-testid="stTextArea"] [data-baseweb="base-input"],
[data-testid="stTextArea"] textarea,
[data-testid="stNumberInputContainer"],
[data-testid="stNumberInputContainer"] > div,
[data-testid="stNumberInputContainer"] input,
[data-baseweb="input"],
[data-baseweb="input"] > div,
[data-baseweb="input"] input,
[data-baseweb="base-input"],
[data-baseweb="base-input"] > div,
[data-baseweb="base-input"] input,
[data-baseweb="textarea"],
[data-baseweb="textarea"] textarea,
[data-baseweb="select"],
[data-baseweb="select"] > div,
[data-baseweb="select"] > div > div,
[data-baseweb="select"] input,
textarea {{
    background-color: var(--bg-input) !important;
    border-color: var(--border-subtle) !important;
    color: var(--text-primary) !important;
    border-radius: 10px !important;
    transition: border-color 0.18s ease, box-shadow 0.18s ease, background-color 0.18s ease !important;
}}
[data-testid="stTextInputRootElement"] > div,
[data-baseweb="input"] > div,
[data-baseweb="base-input"] > div,
[data-baseweb="select"] > div > div {{
    border: none !important;
    box-shadow: none !important;
}}
[data-testid="stTextInputRootElement"]:focus-within,
[data-baseweb="input"]:focus-within,
[data-baseweb="textarea"]:focus-within {{
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px var(--accent-soft) !important;
}}
input, textarea {{
    background-color: var(--bg-input) !important;
    color: var(--text-primary) !important;
    -webkit-text-fill-color: var(--text-primary) !important;
    caret-color: var(--accent) !important;
}}
input::placeholder,
textarea::placeholder {{
    color: var(--text-muted) !important;
    -webkit-text-fill-color: var(--text-muted) !important;
    opacity: 1 !important;
}}
[data-testid="stNumberInputStepDown"],
[data-testid="stNumberInputStepUp"] {{
    background-color: var(--bg-card-elevated) !important;
    color: var(--text-primary) !important;
    border-color: var(--border-subtle) !important;
}}
[data-baseweb="select"] span,
[data-baseweb="select"] div {{
    color: var(--text-primary) !important;
}}
[data-baseweb="select"] svg {{
    fill: var(--text-secondary) !important;
    color: var(--text-secondary) !important;
}}
[data-baseweb="tag"] {{
    background-color: var(--accent-soft) !important;
    border: 1px solid var(--accent-border) !important;
    color: var(--accent-text) !important;
}}
[data-baseweb="tag"] span,
[data-baseweb="tag"] svg {{
    color: var(--accent-text) !important;
    fill: var(--accent-text) !important;
}}
[data-baseweb="popover"],
[data-baseweb="popover"] > div,
[data-baseweb="popover"] > div > div,
[data-testid="stPopoverBody"],
[data-testid="stPopoverBody"] > div,
[data-testid="stSelectboxVirtualDropdown"],
[data-testid="stSelectboxVirtualDropdown"] > div,
[data-baseweb="popover"] ul,
[data-baseweb="menu"],
[data-baseweb="menu"] > div,
[role="listbox"],
[role="listbox"] > div,
[role="dialog"] {{
    background-color: var(--bg-card) !important;
    color: var(--text-primary) !important;
    border-color: var(--border-subtle) !important;
}}
[data-testid="stPopoverBody"] {{
    border: 1px solid var(--border-subtle) !important;
    border-radius: 12px !important;
    box-shadow: var(--shadow-md) !important;
}}
[data-baseweb="menu"] li,
[data-baseweb="menu"] [role="option"],
[data-testid="stSelectboxVirtualDropdown"] li,
[role="option"] {{
    background-color: var(--bg-card) !important;
    color: var(--text-primary) !important;
}}
[data-baseweb="menu"] li:hover,
[data-baseweb="menu"] [role="option"]:hover,
[data-testid="stSelectboxVirtualDropdown"] li:hover,
[role="option"]:hover,
[role="option"][aria-selected="true"] {{
    background-color: var(--bg-hover) !important;
    color: var(--text-primary) !important;
}}
[data-testid="stTooltipContent"],
[data-baseweb="tooltip"],
[data-baseweb="tooltip"] > div,
[data-baseweb="tooltip"] > div > div {{
    background-color: var(--bg-card) !important;
    color: var(--text-primary) !important;
    border-color: var(--border-subtle) !important;
}}
[data-testid="stTooltipContent"],
[data-baseweb="tooltip"] > div {{
    border: 1px solid var(--border-subtle) !important;
    box-shadow: var(--shadow-md) !important;
}}
/* Tableaux & citations Markdown */
[data-testid="stMarkdownContainer"] table {{
    background-color: var(--bg-card) !important;
    color: var(--text-primary) !important;
    border-collapse: collapse !important;
}}
[data-testid="stMarkdownContainer"] th {{
    background-color: var(--bg-card-elevated) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border-subtle) !important;
    font-weight: 600 !important;
}}
[data-testid="stMarkdownContainer"] td,
[data-testid="stMarkdownContainer"] tr {{
    background-color: var(--bg-card) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border-subtle) !important;
}}
[data-testid="stMarkdownContainer"] blockquote {{
    background-color: var(--bg-card-elevated) !important;
    color: var(--text-secondary) !important;
    border-left: 3px solid var(--accent) !important;
    padding: 8px 12px !important;
    border-radius: 0 8px 8px 0 !important;
}}
/* Bouton copier des blocs de code & icônes secondaires */
[data-testid="stCode"] button,
button[data-testid="stBaseButton-tertiary"],
button[data-testid="stBaseButton-minimal"],
button[data-testid="stBaseButton-header"],
button[data-testid="stBaseButton-headerNoPadding"] {{
    background-color: transparent !important;
    color: var(--text-primary) !important;
}}
[data-testid="stCode"] button svg,
button[data-testid="stBaseButton-secondary"] [data-testid="stIconMaterial"],
button[data-testid="stBaseButton-tertiary"] svg,
button[data-testid="stBaseButton-header"] svg {{
    color: var(--text-primary) !important;
    fill: currentColor !important;
}}
[data-testid="stSliderTickBar"] *,
[data-testid="stSliderThumbValue"] {{
    color: var(--text-secondary) !important;
}}
[data-testid="stToast"] {{
    background-color: var(--bg-card) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border-subtle) !important;
    box-shadow: var(--shadow-md) !important;
}}
[data-testid="stElementToolbarButton"],
[data-testid="stElementToolbarButtonIcon"] {{
    color: var(--text-secondary) !important;
    fill: var(--text-secondary) !important;
}}

/* Segmented control / Radio */
div[data-testid="stButtonGroup"] {{
    background-color: transparent !important;
}}
div[data-testid="stButtonGroup"] > div {{
    background-color: transparent !important;
    display: flex !important;
    flex-wrap: wrap !important;
    gap: var(--space-sm) !important;
}}
div[data-testid="stButtonGroup"] button,
button[data-testid="stBaseButton-segmented_control"],
div[data-testid="stSegmentedControl"] button {{
    background-color: var(--bg-card) !important;
    color: var(--text-secondary) !important;
    border-color: var(--border-subtle) !important;
}}
div[data-testid="stButtonGroup"] button p,
button[data-testid="stBaseButton-segmented_control"] p {{
    color: var(--text-secondary) !important;
}}
div[data-testid="stButtonGroup"] button[aria-pressed="true"],
button[data-testid="stBaseButton-segmented_controlActive"],
div[data-testid="stSegmentedControl"] button[aria-pressed="true"],
div[data-testid="stSegmentedControl"] button[kind="segmented_controlActive"] {{
    background-color: var(--accent-soft) !important;
    color: var(--accent-text) !important;
    border-color: var(--accent-border) !important;
}}
div[data-testid="stButtonGroup"] button[aria-pressed="true"] p,
button[data-testid="stBaseButton-segmented_controlActive"] p {{
    color: var(--accent-text) !important;
}}

/* Expanders, Status & Formulaires */
div[data-testid="stExpander"],
div[data-testid="stStatus"],
div[data-testid="stStatusWidget"] {{
    background-color: var(--bg-card) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 10px !important;
    box-shadow: var(--shadow-sm) !important;
}}
div[data-testid="stExpander"] details,
div[data-testid="stExpander"] summary,
div[data-testid="stExpander"] details > div,
div[data-testid="stExpanderDetails"],
div[data-testid="stStatus"] details,
div[data-testid="stStatus"] summary,
div[data-testid="stStatus"] details > div {{
    background-color: var(--bg-card) !important;
    color: var(--text-primary) !important;
}}
div[data-testid="stExpander"] summary:hover,
div[data-testid="stStatus"] summary:hover {{
    background-color: var(--bg-hover) !important;
}}
div[data-testid="stExpander"] summary svg,
div[data-testid="stStatus"] summary svg {{
    fill: var(--text-secondary) !important;
    color: var(--text-secondary) !important;
}}
div[data-testid="stForm"] {{
    background-color: var(--bg-card) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 12px !important;
    padding: var(--space-card) !important;
}}

/* Chat Assistant */
div[data-testid="stChatMessage"] {{
    background-color: var(--bg-card) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 12px !important;
    padding: var(--space-card) 20px !important;
    margin-bottom: var(--space-md) !important;
    box-shadow: var(--shadow-sm) !important;
}}
div[data-testid="stChatMessage"] u,
div[data-testid="stChatMessage"] u strong {{
    text-decoration: underline !important;
    text-decoration-thickness: 1.8px !important;
    text-underline-offset: 4px !important;
    text-decoration-color: var(--accent) !important;
    color: var(--accent-text) !important;
    font-weight: 700 !important;
}}
.chat-msg-time {{
    font-size: 0.74rem;
    color: var(--text-muted) !important;
    margin-top: var(--space-xs);
    letter-spacing: 0.01em;
}}
.chat-user-row {{
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 12px;
    width: 100%;
}}
.chat-user-question {{
    flex: 1 1 auto;
    min-width: 0;
    color: var(--text-primary) !important;
    font-size: 0.96rem;
    line-height: 1.55;
    white-space: pre-wrap;
    word-break: break-word;
}}
.chat-wait-badge {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    flex-shrink: 0;
    white-space: nowrap;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
    letter-spacing: 0.01em;
    color: var(--wait-green-text) !important;
    background-color: var(--wait-green-bg);
    border: 1px solid var(--wait-green-border);
    line-height: 1.35;
    margin-top: 1px;
}}
.chat-wait-badge.error {{
    color: var(--wait-err-text) !important;
    background-color: var(--wait-err-bg);
    border-color: var(--wait-err-border);
}}
.chat-wait-dot {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background-color: var(--wait-green-text);
    animation: liveDotPulse 1.6s ease-in-out infinite;
    flex-shrink: 0;
}}
@media (max-width: 640px) {{
    .chat-user-row {{
        flex-direction: column;
        align-items: flex-start;
        gap: 6px;
    }}
    .chat-wait-badge {{
        margin-top: 0;
    }}
}}
.hist-item-meta {{
    font-size: 0.74rem;
    color: var(--text-muted) !important;
    margin: 4px 0 var(--space-sm) 2px;
}}
.media-info-card {{
    background-color: var(--bg-card-elevated);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: var(--space-card);
    height: 100%;
}}
.media-info-tag {{
    font-size: 0.70rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--accent-text) !important;
    margin-bottom: 4px;
}}
.media-info-title {{
    font-size: 0.96rem;
    font-weight: 700;
    color: var(--text-primary) !important;
    margin-bottom: 6px;
}}
.media-info-caption {{
    font-size: 0.84rem;
    line-height: 1.5;
    color: var(--text-secondary) !important;
    margin-bottom: 8px;
}}
.media-info-credit {{
    font-size: 0.76rem;
    color: var(--text-muted) !important;
}}
.media-info-credit a {{
    color: var(--accent-text) !important;
    text-decoration: none;
    font-weight: 500;
}}
.media-info-credit a:hover {{
    text-decoration: underline;
}}
.sources-strip {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--space-sm);
    margin: var(--space-md) 0 var(--space-sm) 0;
}}
.sources-label {{
    font-size: 0.76rem;
    font-weight: 600;
    color: var(--text-secondary) !important;
    margin-right: 2px;
}}
a.source-chip {{
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 500;
    text-decoration: none !important;
    background-color: var(--accent-soft);
    border: 1px solid var(--accent-border);
    color: var(--accent-text) !important;
    transition: background-color 0.15s ease, border-color 0.15s ease;
}}
a.source-chip:hover {{
    border-color: var(--accent);
    background-color: var(--bg-hover);
}}
a.source-chip.data {{
    background-color: var(--secondary-soft);
    border-color: var(--border-subtle);
    color: var(--secondary-text) !important;
}}
a.source-chip.media {{
    background-color: var(--bg-card-elevated);
    border-color: var(--border-subtle);
    color: var(--text-secondary) !important;
}}
.source-excerpt-card {{
    background-color: var(--bg-card-elevated);
    border: 1px solid var(--border-subtle);
    border-radius: 8px;
    padding: var(--space-card);
    margin-bottom: var(--space-sm);
}}
.source-excerpt-head {{
    font-size: 0.82rem;
    font-weight: 600;
    color: var(--text-primary) !important;
    margin-bottom: 4px;
}}
.source-excerpt-head a {{
    color: var(--accent-text) !important;
    text-decoration: none;
    font-weight: 500;
    margin-left: 6px;
}}
.source-excerpt-head a:hover {{
    text-decoration: underline;
}}
.source-excerpt-body {{
    font-size: 0.80rem;
    line-height: 1.5;
    color: var(--text-secondary) !important;
    white-space: pre-wrap;
}}
.ai-dash-insight {{
    font-size: 0.81rem;
    line-height: 1.48;
    color: var(--text-secondary) !important;
    background-color: var(--bg-card-elevated);
    border: 1px solid var(--border-subtle);
    border-radius: 8px;
    padding: 12px var(--space-card);
    margin: var(--space-sm) 0 var(--space-md) 0;
    animation: uiFadeSlideUp 0.42s cubic-bezier(0.16, 1, 0.3, 1) both;
}}
.ai-dash-insight strong {{
    color: var(--accent-text) !important;
}}

/* Barre de métadonnées en haut à droite (Assistant IA) */
.assistant-top-meta {{
    display: flex;
    justify-content: flex-end;
    align-items: center;
    flex-wrap: wrap;
    gap: var(--space-sm);
    margin: 0 0 var(--space-md) 0;
    animation: uiFadeSlideDown 0.4s cubic-bezier(0.16, 1, 0.3, 1) both;
}}
.assistant-meta-pill {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 0.74rem;
    color: var(--text-secondary) !important;
    background-color: var(--bg-card);
    border: 1px solid var(--border-subtle);
    box-shadow: var(--shadow-sm);
    transition: border-color 0.2s ease, transform 0.2s ease;
}}
.assistant-meta-pill:hover {{
    border-color: var(--accent-border);
    transform: translateY(-1px);
}}
.assistant-meta-pill code {{
    background-color: var(--bg-card-elevated) !important;
    color: var(--accent-text) !important;
    border: none !important;
    padding: 0 5px !important;
    border-radius: 4px !important;
    font-size: 0.73rem !important;
}}
.live-dot {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background-color: #10b981;
    box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.65);
    animation: liveDotPulse 2.2s ease-in-out infinite;
    flex-shrink: 0;
}}

/* --- Animations subtiles et fluides de l'interface --- */
@keyframes uiFadeSlideUp {{
    from {{
        opacity: 0;
        transform: translateY(10px);
    }}
    to {{
        opacity: 1;
        transform: translateY(0);
    }}
}}
@keyframes uiFadeSlideDown {{
    from {{
        opacity: 0;
        transform: translateY(-6px);
    }}
    to {{
        opacity: 1;
        transform: translateY(0);
    }}
}}
@keyframes heroShimmerLine {{
    0% {{ background-position: 0% 50%; }}
    50% {{ background-position: 100% 50%; }}
    100% {{ background-position: 0% 50%; }}
}}
@keyframes liveDotPulse {{
    0% {{ box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.6); }}
    70% {{ box-shadow: 0 0 0 6px rgba(16, 185, 129, 0); }}
    100% {{ box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }}
}}
@keyframes logoGentleFloat {{
    0%, 100% {{ transform: translateY(0px); }}
    50% {{ transform: translateY(-2.5px); }}
}}

.sci-hero {{
    position: relative;
    overflow: hidden;
    animation: uiFadeSlideUp 0.45s cubic-bezier(0.16, 1, 0.3, 1) both;
    transition: border-color 0.25s ease, box-shadow 0.25s ease;
}}
.sci-hero::before {{
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 2.5px;
    background: linear-gradient(90deg, var(--accent), var(--secondary-accent), #10b981, var(--accent));
    background-size: 260% 100%;
    animation: heroShimmerLine 7s ease infinite;
    opacity: 0.85;
}}
.sci-card {{
    animation: uiFadeSlideUp 0.42s cubic-bezier(0.16, 1, 0.3, 1) both;
    transition: border-color 0.22s ease, box-shadow 0.22s ease, transform 0.22s ease;
}}
.sci-card:hover {{
    border-color: var(--border-strong);
    box-shadow: var(--shadow-md);
    transform: translateY(-1px);
}}
div[data-testid="stMetric"] {{
    animation: uiFadeSlideUp 0.4s cubic-bezier(0.16, 1, 0.3, 1) both;
    transition: border-color 0.22s ease, box-shadow 0.22s ease, transform 0.22s ease !important;
}}
div[data-testid="stMetric"]:hover {{
    border-color: var(--accent-border) !important;
    transform: translateY(-2px);
    box-shadow: var(--shadow-md) !important;
}}
div[data-testid="stChatMessage"] {{
    animation: uiFadeSlideUp 0.36s cubic-bezier(0.16, 1, 0.3, 1) both;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}}
div[data-testid="stPlotlyChart"] {{
    animation: uiFadeSlideUp 0.48s cubic-bezier(0.16, 1, 0.3, 1) both;
    transition: border-color 0.22s ease, box-shadow 0.22s ease;
}}
div[data-testid="stPlotlyChart"]:hover {{
    border-color: var(--border-strong);
    box-shadow: var(--shadow-md);
}}
.media-info-card,
.sources-strip {{
    animation: uiFadeSlideUp 0.4s cubic-bezier(0.16, 1, 0.3, 1) both;
}}
.sidebar-brand img {{
    animation: logoGentleFloat 4.2s ease-in-out infinite;
    transition: transform 0.25s ease, box-shadow 0.25s ease;
}}
.sidebar-brand:hover img {{
    box-shadow: 0 0 14px var(--accent-border);
}}
.stButton > button,
.stDownloadButton > button,
.stFormSubmitButton > button,
.stLinkButton > a,
button[data-testid="stPopoverButton"] {{
    transition: transform 0.16s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.16s ease, background-color 0.16s ease, box-shadow 0.16s ease !important;
}}
.stButton > button:hover,
.stDownloadButton > button:hover,
.stFormSubmitButton > button:hover,
.stLinkButton > a:hover,
button[data-testid="stPopoverButton"]:hover {{
    transform: translateY(-1.5px);
    box-shadow: var(--shadow-sm);
}}
.stButton > button:active,
.stDownloadButton > button:active,
.stFormSubmitButton > button:active,
button[data-testid="stPopoverButton"]:active {{
    transform: translateY(0px) scale(0.985);
}}
a.source-chip {{
    transition: transform 0.16s ease, background-color 0.16s ease, border-color 0.16s ease;
}}
a.source-chip:hover {{
    transform: translateY(-1px);
}}

@media (prefers-reduced-motion: reduce) {{
    *,
    *::before,
    *::after {{
        animation-duration: 0.01ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: 0.01ms !important;
    }}
}}
div[data-testid="stBottom"],
div[data-testid="stBottom"] > div,
[data-testid="stBottomBlockContainer"] {{
    background-color: var(--bg-app) !important;
}}
div[data-testid="stChatInput"],
div[data-testid="stChatInput"] > div,
div[data-testid="stChatInput"] textarea,
[data-testid="stChatInputTextArea"] {{
    background-color: var(--bg-input) !important;
    color: var(--text-primary) !important;
    border-color: var(--border-subtle) !important;
    border-radius: 12px !important;
}}

/* Alertes / Info / Warning */
div[data-testid="stAlert"],
div[data-testid="stAlertContainer"],
div[data-testid="stNotification"] {{
    background-color: var(--bg-card-elevated) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 10px !important;
    color: var(--text-primary) !important;
}}
div[data-testid="stAlert"] p,
div[data-testid="stAlertContainer"] p,
[data-testid="stAlertContent"],
[data-testid="stAlertContent"] p {{
    color: var(--text-primary) !important;
}}
div[data-testid="stAlert"] svg,
div[data-testid="stAlertContainer"] svg {{
    fill: var(--accent-text) !important;
    color: var(--accent-text) !important;
}}

/* Conteneurs Plotly & DataFrame */
div[data-testid="stPlotlyChart"] {{
    background-color: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 8px 10px 4px 10px;
    box-shadow: var(--shadow-sm);
    margin-bottom: 14px;
}}
div[data-testid="stDataFrame"] {{
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    overflow: hidden;
}}

/* Panneau de progression transmission IA */
.tx-box {{
    background-color: var(--bg-card);
    border: 1px solid var(--border-strong);
    border-radius: 12px;
    padding: 14px 18px;
    margin: 12px 0;
    box-shadow: var(--shadow-md);
}}
.tx-header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
}}
.tx-title {{
    font-size: 0.92rem;
    font-weight: 600;
    color: var(--text-primary) !important;
}}
.tx-eta {{
    font-size: 0.78rem;
    font-weight: 600;
    color: var(--accent-text) !important;
    background-color: var(--accent-soft);
    border: 1px solid var(--accent-border);
    padding: 3px 10px;
    border-radius: 999px;
    white-space: nowrap;
}}
.tx-step {{
    margin-top: 6px;
    font-size: 0.80rem;
    color: var(--text-secondary) !important;
    line-height: 1.45;
}}
.tx-bar-bg {{
    margin-top: 10px;
    height: 4px;
    border-radius: 4px;
    background-color: var(--border-subtle);
    overflow: hidden;
}}
.tx-bar-fill {{
    height: 100%;
    border-radius: 4px;
    background: linear-gradient(90deg, var(--accent), var(--secondary-accent));
    transition: width 0.35s ease;
}}

/* Icône d'aide / info (i) sur les préférences */
[data-testid="stTooltipIcon"] svg {{
    color: var(--accent-text) !important;
    stroke: var(--accent-text) !important;
    opacity: 0.85;
}}
[data-testid="stTooltipIcon"]:hover svg {{
    opacity: 1;
}}

/* Pied de page sobre (placé directement sous la barre d'invitation / le contenu) */
.sci-footer {{
    margin-top: 12px;
    padding: 10px 12px 4px 12px;
    text-align: center;
    font-size: 0.78rem;
    color: var(--text-muted) !important;
    border-top: 1px solid var(--border-subtle);
}}

/* --- En-tête centré (Assistant IA) & badge discret LangGraph & MCP --- */
.sci-hero.hero-centered {{
    text-align: center;
    padding: 22px 28px;
}}
.sci-hero.hero-centered h1 {{
    text-align: center;
    font-size: 1.72rem;
    letter-spacing: -0.025em;
    margin-bottom: 8px;
}}
.sci-hero.hero-centered p {{
    text-align: center;
    max-width: 820px;
    margin-left: auto;
    margin-right: auto;
}}
@keyframes assistantIconFloatL {{
    0%, 100% {{ transform: translateY(0px) rotate(0deg); }}
    50% {{ transform: translateY(-3.5px) rotate(-1.5deg); }}
}}
@keyframes assistantIconFloatR {{
    0%, 100% {{ transform: translateY(0px) rotate(0deg); }}
    50% {{ transform: translateY(-3.5px) rotate(1.5deg); }}
}}
@keyframes assistantStarTwinkle {{
    0%, 100% {{ opacity: 0.22; transform: scale(0.85); }}
    50% {{ opacity: 0.88; transform: scale(1.18); }}
}}
@keyframes assistantNodePulse {{
    0%, 100% {{ opacity: 0.72; }}
    50% {{ opacity: 1; }}
}}
.sci-hero.hero-centered.assistant-hero {{
    position: relative;
    overflow: hidden;
    background: {ah_bg};
    border: 1px solid {ah_border};
    border-radius: 16px;
    padding: 28px 92px 26px 92px;
    box-shadow: {ah_shadow};
    transition: border-color 0.32s ease, box-shadow 0.32s ease, transform 0.32s cubic-bezier(0.22, 1, 0.36, 1);
}}
.sci-hero.hero-centered.assistant-hero::before {{
    height: 3px;
    opacity: 0.95;
}}
.sci-hero.hero-centered.assistant-hero::after {{
    content: "";
    position: absolute;
    inset: 0;
    background: {ah_sheen};
    transform: translateX(-115%);
    transition: transform 0.85s cubic-bezier(0.22, 1, 0.36, 1);
    pointer-events: none;
    z-index: 1;
}}
.sci-hero.hero-centered.assistant-hero:hover {{
    border-color: {ah_border_hover};
    box-shadow: {ah_shadow_hover};
    transform: translateY(-1.5px);
}}
.sci-hero.hero-centered.assistant-hero:hover::after {{
    transform: translateX(115%);
}}
.assistant-hero-orbits {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    opacity: {ah_orbit_opacity};
    pointer-events: none;
    z-index: 0;
}}
.assistant-hero-stars {{
    position: absolute;
    inset: 0;
    pointer-events: none;
    z-index: 0;
}}
.assistant-hero-star {{
    position: absolute;
    border-radius: 50%;
    background-color: {ah_star_color};
    box-shadow: 0 0 6px {ah_star_color};
    animation: assistantStarTwinkle 4.4s ease-in-out infinite;
}}
.assistant-hero-star.s1 {{ top: 20%; left: 15%; width: 3px; height: 3px; animation-delay: 0s; }}
.assistant-hero-star.s2 {{ top: 72%; left: 10%; width: 2.5px; height: 2.5px; animation-delay: 1.4s; }}
.assistant-hero-star.s3 {{ top: 24%; right: 16%; width: 3px; height: 3px; animation-delay: 0.8s; }}
.assistant-hero-star.s4 {{ top: 76%; right: 11%; width: 2.5px; height: 2.5px; animation-delay: 2.2s; }}
.assistant-hero-star.s5 {{ bottom: 16%; left: 26%; width: 2px; height: 2px; animation-delay: 2.9s; }}
.assistant-hero-star.s6 {{ bottom: 18%; right: 27%; width: 2px; height: 2px; animation-delay: 1.9s; }}
.assistant-hero-icon {{
    position: absolute;
    top: 16px;
    width: 54px;
    height: 54px;
    border-radius: 14px;
    background: {ah_icon_bg};
    backdrop-filter: blur(8px);
    -webkit-backdrop-filter: blur(8px);
    display: flex;
    align-items: center;
    justify-content: center;
    z-index: 2;
    pointer-events: none;
    transition: transform 0.35s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.32s ease, box-shadow 0.32s ease;
}}
.assistant-hero-icon svg {{
    width: 38px;
    height: 38px;
    display: block;
    overflow: visible;
}}
.assistant-hero-icon-left svg {{
    animation: assistantIconFloatL 5.6s ease-in-out infinite;
}}
.assistant-hero-icon-right svg {{
    animation: assistantIconFloatR 6.2s ease-in-out infinite;
}}
.assistant-hero-icon .ah-pulse-node {{
    animation: assistantNodePulse 3.2s ease-in-out infinite;
}}
.assistant-hero-icon-left {{
    left: 18px;
    border: 1px solid {ah_icon_border};
    box-shadow: {ah_icon_glow_l};
}}
.assistant-hero-icon-right {{
    right: 18px;
    border: 1px solid {ah_icon_border_r};
    box-shadow: {ah_icon_glow_r};
}}
.sci-hero.hero-centered.assistant-hero:hover .assistant-hero-icon-left {{
    transform: translateY(-2px) scale(1.07) rotate(-5deg);
    border-color: var(--accent);
    box-shadow: 0 8px 22px var(--accent-soft);
}}
.sci-hero.hero-centered.assistant-hero:hover .assistant-hero-icon-right {{
    transform: translateY(-2px) scale(1.07) rotate(5deg);
    border-color: var(--secondary-accent);
    box-shadow: 0 8px 22px var(--secondary-soft);
}}
.assistant-hero-content {{
    position: relative;
    z-index: 2;
}}
.sci-hero.hero-centered.assistant-hero h1 {{
    margin: 0 0 10px 0;
    font-size: 1.78rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    text-shadow: {ah_title_shadow};
}}
.assistant-hero-divider {{
    width: 64px;
    height: 2px;
    margin: 0 auto 12px auto;
    border-radius: 999px;
    background: linear-gradient(90deg, transparent, var(--accent), var(--secondary-accent), transparent);
    opacity: 0.85;
}}
.assistant-hero-subhead {{
    font-size: 1.04rem;
    font-weight: 700;
    letter-spacing: -0.01em;
    color: var(--text-primary) !important;
    margin: 0 0 4px 0;
    line-height: 1.35;
}}
.sci-hero.hero-centered.assistant-hero p {{
    margin: 0 auto;
    max-width: 780px;
    font-size: 0.94rem;
    line-height: 1.62;
    color: var(--text-secondary) !important;
}}
.sci-hero.hero-centered.assistant-hero .sci-badges {{
    justify-content: center;
    margin-top: 14px;
}}
@media (max-width: 900px) {{
    .sci-hero.hero-centered.assistant-hero {{
        padding: 24px 72px 22px 72px;
    }}
    .assistant-hero-icon {{
        top: 14px;
        width: 44px;
        height: 44px;
        border-radius: 12px;
    }}
    .assistant-hero-icon svg {{
        width: 30px;
        height: 30px;
    }}
    .assistant-hero-icon-left {{ left: 14px; }}
    .assistant-hero-icon-right {{ right: 14px; }}
}}
@media (max-width: 640px) {{
    .sci-hero.hero-centered.assistant-hero {{
        padding: 20px 54px 18px 54px;
    }}
    .assistant-hero-icon {{
        top: 12px;
        width: 36px;
        height: 36px;
        border-radius: 10px;
    }}
    .assistant-hero-icon svg {{
        width: 24px;
        height: 24px;
    }}
    .assistant-hero-icon-left {{ left: 12px; }}
    .assistant-hero-icon-right {{ right: 12px; }}
    .sci-hero.hero-centered.assistant-hero h1 {{
        font-size: 1.32rem;
    }}
    .sci-hero.hero-centered.assistant-hero p {{
        font-size: 0.86rem;
        line-height: 1.55;
    }}
}}
@media (max-width: 440px) {{
    .sci-hero.hero-centered.assistant-hero {{
        padding: 48px 16px 18px 16px;
    }}
    .assistant-hero-icon {{
        top: 10px;
        width: 32px;
        height: 32px;
        border-radius: 9px;
    }}
    .assistant-hero-icon svg {{
        width: 22px;
        height: 22px;
    }}
    .assistant-hero-icon-left {{ left: 12px; }}
    .assistant-hero-icon-right {{ right: 12px; }}
}}
.assistant-tech-pill {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 0.69rem;
    font-weight: 600;
    letter-spacing: 0.03em;
    color: var(--secondary-text) !important;
    background-color: var(--secondary-soft);
    border: 1px solid var(--border-subtle);
}}

/* --- Barre de recherche améliorée (Assistant IA) --- */
div[data-testid="stElementContainer"]:has(.assistant-search-marker),
div[data-testid="stElementContainer"]:has(.assistant-followups-marker),
div[data-testid="stElementContainer"]:has(.sidebar-nav-marker),
div[data-testid="stElementContainer"]:has(.sidebar-lang-marker),
div[data-testid="stElementContainer"]:has(.sidebar-theme-marker) {{
    display: none !important;
}}

/* --- Bouton de changement de thème (icône soleil/lune à droite + transition douce 250ms) --- */
@keyframes themeIconSwap {{
    from {{
        opacity: 0;
        transform: rotate(-40deg) scale(0.72);
    }}
    to {{
        opacity: 1;
        transform: rotate(0deg) scale(1);
    }}
}}
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-theme-marker) {{
    margin-top: var(--space-xs) !important;
    margin-bottom: 0 !important;
}}
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-theme-marker) .stButton > button,
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-theme-marker) button[data-testid="stBaseButton-secondary"] {{
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    gap: 8px !important;
    min-height: 44px !important;
    padding: 0.45rem 0.85rem !important;
    transition: background-color 0.25s ease, border-color 0.25s ease, color 0.25s ease, box-shadow 0.25s ease !important;
}}
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-theme-marker) .stButton > button span:has(> [data-testid="stIconMaterial"]),
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-theme-marker) .stButton > button div:has(> [data-testid="stIconMaterial"]) {{
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    margin: 0 !important;
    padding: 0 !important;
    flex-shrink: 0 !important;
}}
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-theme-marker) .stButton > button [data-testid="stIconMaterial"] {{
    font-size: 20px !important;
    width: 20px !important;
    height: 20px !important;
    line-height: 1 !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    margin: 0 !important;
    color: var(--text-primary) !important;
    transition: transform 0.25s ease, opacity 0.25s ease, color 0.25s ease !important;
    animation: themeIconSwap 0.26s cubic-bezier(0.22, 1, 0.36, 1) both;
}}
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-theme-marker) .stButton > button:hover [data-testid="stIconMaterial"] {{
    transform: rotate(18deg) scale(1.08);
}}
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-theme-marker) .stButton > button p {{
    margin: 0 !important;
    line-height: 1.3 !important;
}}

/* --- Sélecteur de langue en 3 boutons cliquables sur une ligne (Préférences) --- */
.sidebar-lang-label {{
    font-size: 0.82rem;
    font-weight: 600;
    color: var(--text-primary) !important;
    margin: 0 0 var(--space-xs) 2px !important;
    line-height: 1.3;
}}
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-lang-marker) {{
    margin-bottom: var(--space-xs) !important;
}}
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-lang-marker) div[data-testid="stHorizontalBlock"] {{
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    align-items: stretch !important;
    gap: 8px !important;
}}
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-lang-marker) div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {{
    flex: 1 1 0 !important;
    min-width: 0 !important;
    width: auto !important;
}}
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-lang-marker) .stButton > button,
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-lang-marker) button[data-testid="stBaseButton-secondary"],
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-lang-marker) button[data-testid="stBaseButton-primary"] {{
    min-height: 44px !important;
    height: auto !important;
    width: 100% !important;
    padding: 6px 4px !important;
    border-radius: 10px !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    text-align: center !important;
}}
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-lang-marker) .stButton > button p,
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-lang-marker) button[data-testid="stBaseButton-secondary"] p,
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-lang-marker) button[data-testid="stBaseButton-primary"] p {{
    font-size: 0.74rem !important;
    line-height: 1.2 !important;
    white-space: nowrap !important;
    margin: 0 !important;
    letter-spacing: -0.01em !important;
}}
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-lang-marker) .stButton > button[kind="primary"],
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-lang-marker) button[data-testid="stBaseButton-primary"] {{
    background-color: var(--accent-soft) !important;
    border: 1.5px solid var(--accent) !important;
    color: var(--accent-text) !important;
    box-shadow: 0 0 0 2px var(--accent-soft) !important;
}}
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-lang-marker) .stButton > button[kind="primary"]:hover,
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-lang-marker) button[data-testid="stBaseButton-primary"]:hover {{
    background-color: var(--accent-soft) !important;
    border-color: var(--accent) !important;
    filter: none !important;
}}
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-lang-marker) .stButton > button[kind="primary"] *,
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-lang-marker) .stButton > button[kind="primary"] p,
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-lang-marker) button[data-testid="stBaseButton-primary"] *,
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-lang-marker) button[data-testid="stBaseButton-primary"] p {{
    color: var(--accent-text) !important;
    font-weight: 700 !important;
}}
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-lang-marker) .stButton > button:focus-visible,
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-lang-marker) button[data-testid="stBaseButton-secondary"]:focus-visible,
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-lang-marker) button[data-testid="stBaseButton-primary"]:focus-visible {{
    outline: 2px solid var(--accent) !important;
    outline-offset: 2px !important;
}}
@media (max-width: 480px) {{
    div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-lang-marker) .stButton > button p,
    div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-lang-marker) button[data-testid="stBaseButton-secondary"] p,
    div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-lang-marker) button[data-testid="stBaseButton-primary"] p {{
        font-size: 0.70rem !important;
    }}
}}
@media (max-width: 280px) {{
    div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-lang-marker) div[data-testid="stHorizontalBlock"] {{
        flex-wrap: wrap !important;
    }}
    div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-lang-marker) div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {{
        flex: 1 1 100% !important;
    }}
}}

/* --- Boutons de navigation latérale avec icônes Material alignées à gauche --- */
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-nav-marker) {{
    display: flex !important;
    flex-direction: column !important;
    gap: var(--space-sm) !important;
}}
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-nav-marker) .stButton > button,
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-nav-marker) button[data-testid="stBaseButton-secondary"],
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-nav-marker) button[data-testid="stBaseButton-primary"] {{
    display: flex !important;
    align-items: center !important;
    justify-content: flex-start !important;
    gap: 8px !important;
    text-align: left !important;
    padding: 0.42rem 0.82rem !important;
}}
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-nav-marker) .stButton > button span:has(> [data-testid="stIconMaterial"]),
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-nav-marker) .stButton > button div:has(> [data-testid="stIconMaterial"]) {{
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    margin: 0 !important;
    padding: 0 !important;
    flex-shrink: 0 !important;
}}
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-nav-marker) .stButton > button [data-testid="stIconMaterial"] {{
    font-size: 20px !important;
    width: 20px !important;
    height: 20px !important;
    line-height: 1 !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    flex-shrink: 0 !important;
    margin: 0 !important;
    color: var(--text-primary) !important;
}}
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-nav-marker) .stButton > button[kind="primary"] [data-testid="stIconMaterial"],
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-nav-marker) button[data-testid="stBaseButton-primary"] [data-testid="stIconMaterial"] {{
    color: #ffffff !important;
}}
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-nav-marker) .stButton > button p {{
    margin: 0 !important;
    line-height: 1.3 !important;
    text-align: left !important;
}}
@media (max-width: 640px) {{
    div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-nav-marker) .stButton > button,
    div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-nav-marker) button[data-testid="stBaseButton-secondary"],
    div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .sidebar-nav-marker) button[data-testid="stBaseButton-primary"] {{
        min-height: 2.55rem !important;
        padding: 0.48rem 0.85rem !important;
    }}
}}

/* --- Questions suggérées (« POUR ALLER PLUS LOIN » : discret, lisible, accessible, cascade 60ms) --- */
@keyframes aiSuggestFadeIn {{
    0% {{
        opacity: 0;
        transform: translateY(7px);
    }}
    100% {{
        opacity: 1;
        transform: translateY(0);
    }}
}}
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .assistant-followups-marker) {{
    display: flex !important;
    flex-direction: column !important;
    gap: 8px !important;
    margin-top: 12px !important;
    margin-bottom: 12px !important;
}}
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .assistant-followups-marker) > div[data-testid="stElementContainer"]:has(.stButton) {{
    opacity: 0;
    animation: aiSuggestFadeIn 0.28s cubic-bezier(0.16, 1, 0.3, 1) forwards;
}}
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .assistant-followups-marker) > div[data-testid="stElementContainer"]:has(.stButton):nth-of-type(3) {{
    animation-delay: 0ms;
}}
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .assistant-followups-marker) > div[data-testid="stElementContainer"]:has(.stButton):nth-of-type(4) {{
    animation-delay: 60ms;
}}
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .assistant-followups-marker) > div[data-testid="stElementContainer"]:has(.stButton):nth-of-type(5) {{
    animation-delay: 120ms;
}}
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .assistant-followups-marker) .stButton > button,
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .assistant-followups-marker) button[data-testid="stBaseButton-secondary"] {{
    display: flex !important;
    align-items: center !important;
    justify-content: flex-start !important;
    gap: 11px !important;
    width: 100% !important;
    text-align: left !important;
    white-space: normal !important;
    word-break: break-word !important;
    height: auto !important;
    min-height: 44px !important;
    padding: 11px 15px !important;
    border-radius: 13px !important;
    background: var(--bg-card) !important;
    border: 1px solid var(--border-subtle) !important;
    box-shadow: none !important;
    cursor: pointer !important;
    transition: border-color 0.16s ease, background-color 0.16s ease, transform 0.14s ease, box-shadow 0.16s ease !important;
}}
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .assistant-followups-marker) .stButton > button::before,
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .assistant-followups-marker) button[data-testid="stBaseButton-secondary"]::before {{
    content: "✦";
    font-size: 0.85rem;
    line-height: 1;
    color: var(--accent);
    opacity: 0.72;
    flex-shrink: 0;
    transition: opacity 0.16s ease, transform 0.16s ease;
}}
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .assistant-followups-marker) .stButton > button::after,
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .assistant-followups-marker) button[data-testid="stBaseButton-secondary"]::after {{
    content: "→";
    margin-left: auto;
    padding-left: 10px;
    font-size: 0.94rem;
    font-weight: 500;
    color: var(--text-muted) !important;
    text-decoration: none !important;
    flex-shrink: 0;
    transition: transform 0.16s ease, color 0.16s ease;
}}
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .assistant-followups-marker) .stButton > button > div,
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .assistant-followups-marker) button[data-testid="stBaseButton-secondary"] > div {{
    flex: 1 1 auto !important;
    min-width: 0 !important;
    text-align: left !important;
}}
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .assistant-followups-marker) .stButton > button p,
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .assistant-followups-marker) button[data-testid="stBaseButton-secondary"] p {{
    font-weight: 500 !important;
    font-size: 0.95rem !important;
    text-decoration: none !important;
    color: var(--text-primary) !important;
    line-height: 1.45 !important;
    text-align: left !important;
    margin: 0 !important;
}}
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .assistant-followups-marker) .stButton > button:hover,
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .assistant-followups-marker) button[data-testid="stBaseButton-secondary"]:hover,
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .assistant-followups-marker) .stButton > button:focus-visible,
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .assistant-followups-marker) button[data-testid="stBaseButton-secondary"]:focus-visible {{
    background: var(--accent-soft) !important;
    border-color: var(--accent) !important;
    box-shadow: var(--shadow-sm) !important;
}}
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .assistant-followups-marker) .stButton > button:focus-visible,
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .assistant-followups-marker) button[data-testid="stBaseButton-secondary"]:focus-visible {{
    outline: 2px solid var(--accent) !important;
    outline-offset: 2px !important;
}}
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .assistant-followups-marker) .stButton > button:hover::before,
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .assistant-followups-marker) button[data-testid="stBaseButton-secondary"]:hover::before,
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .assistant-followups-marker) .stButton > button:focus-visible::before,
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .assistant-followups-marker) button[data-testid="stBaseButton-secondary"]:focus-visible::before {{
    opacity: 1;
}}
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .assistant-followups-marker) .stButton > button:hover::after,
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .assistant-followups-marker) button[data-testid="stBaseButton-secondary"]:hover::after,
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .assistant-followups-marker) .stButton > button:focus-visible::after,
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .assistant-followups-marker) button[data-testid="stBaseButton-secondary"]:focus-visible::after {{
    color: var(--accent) !important;
    transform: translateX(4px);
}}
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .assistant-followups-marker) .stButton > button:active,
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .assistant-followups-marker) button[data-testid="stBaseButton-secondary"]:active {{
    transform: translateY(1px) scale(0.992);
}}
@media (prefers-reduced-motion: reduce) {{
    div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .assistant-followups-marker) > div[data-testid="stElementContainer"]:has(.stButton) {{
        opacity: 1 !important;
        animation: none !important;
    }}
    div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .assistant-followups-marker) .stButton > button,
    div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .assistant-followups-marker) button[data-testid="stBaseButton-secondary"],
    div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .assistant-followups-marker) .stButton > button::after,
    div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .assistant-followups-marker) button[data-testid="stBaseButton-secondary"]::after {{
        transition: none !important;
        transform: none !important;
    }}
}}
@media (max-width: 640px) {{
    div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .assistant-followups-marker) .stButton > button,
    div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .assistant-followups-marker) button[data-testid="stBaseButton-secondary"] {{
        min-height: 46px !important;
        padding: 11px 12px !important;
        gap: 9px !important;
    }}
    div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .assistant-followups-marker) .stButton > button p,
    div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .assistant-followups-marker) button[data-testid="stBaseButton-secondary"] p {{
        font-size: 0.90rem !important;
    }}
}}
div[data-testid="stElementContainer"]:has(.assistant-search-marker) + div[data-testid="stElementContainer"] div[data-testid="stForm"] {{
    background: linear-gradient(135deg, var(--bg-card) 0%, var(--bg-card-elevated) 100%) !important;
    border: 1.5px solid var(--border-strong) !important;
    border-radius: 18px !important;
    padding: 10px 12px !important;
    box-shadow: var(--shadow-md), 0 0 22px var(--accent-soft) !important;
    transition: border-color 0.22s ease, box-shadow 0.22s ease, transform 0.22s ease !important;
}}
div[data-testid="stElementContainer"]:has(.assistant-search-marker) + div[data-testid="stElementContainer"] div[data-testid="stForm"]:focus-within {{
    border-color: var(--accent) !important;
    box-shadow: var(--shadow-md), 0 0 0 3px var(--accent-soft), 0 0 28px var(--accent-soft) !important;
    transform: translateY(-1px);
}}
div[data-testid="stElementContainer"]:has(.assistant-search-marker) + div[data-testid="stElementContainer"] [data-testid="stTextInputRootElement"] {{
    background-color: var(--bg-input) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 12px !important;
    min-height: 46px !important;
    padding-left: 34px !important;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='16' height='16' viewBox='0 0 24 24' fill='none' stroke='%2338bdf8' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='11' cy='11' r='8'/%3E%3Cpath d='m21 21-4.3-4.3'/%3E%3C/svg%3E") !important;
    background-repeat: no-repeat !important;
    background-position: 12px center !important;
    background-size: 16px 16px !important;
}}
div[data-testid="stElementContainer"]:has(.assistant-search-marker) + div[data-testid="stElementContainer"] [data-testid="stTextInputRootElement"] > div,
div[data-testid="stElementContainer"]:has(.assistant-search-marker) + div[data-testid="stElementContainer"] [data-testid="stTextInputRootElement"] input {{
    background-color: transparent !important;
    color: var(--text-primary) !important;
    -webkit-text-fill-color: var(--text-primary) !important;
}}
div[data-testid="stElementContainer"]:has(.assistant-search-marker) + div[data-testid="stElementContainer"] [data-testid="stTextInputRootElement"] input {{
    font-size: 0.94rem !important;
    padding-top: 10px !important;
    padding-bottom: 10px !important;
}}
div[data-testid="stElementContainer"]:has(.assistant-search-marker) + div[data-testid="stElementContainer"] .stFormSubmitButton > button[kind="primary"],
div[data-testid="stElementContainer"]:has(.assistant-search-marker) + div[data-testid="stElementContainer"] button[data-testid="stBaseButton-primaryFormSubmit"] {{
    background: linear-gradient(135deg, var(--accent-btn-bg), var(--secondary-accent)) !important;
    border: none !important;
    border-radius: 12px !important;
    min-height: 46px !important;
    font-weight: 600 !important;
    letter-spacing: 0.01em !important;
    color: var(--accent-btn-fg) !important;
    box-shadow: 0 4px 14px var(--accent-soft) !important;
}}
div[data-testid="stElementContainer"]:has(.assistant-search-marker) + div[data-testid="stElementContainer"] .stFormSubmitButton > button[kind="primary"]:hover,
div[data-testid="stElementContainer"]:has(.assistant-search-marker) + div[data-testid="stElementContainer"] button[data-testid="stBaseButton-primaryFormSubmit"]:hover {{
    filter: brightness(1.06) !important;
    box-shadow: 0 6px 20px var(--accent-border) !important;
}}

/* --- Composant d'attente IA (.ai-wait) --- */
.ai-wait,
.ai-wait-card {{
    display: flex;
    flex-direction: column;
    gap: var(--ai-wait-gap);
    background: linear-gradient(135deg, var(--ai-wait-bg) 0%, var(--ai-wait-bg-elevated) 100%);
    border: 1px solid var(--ai-wait-border);
    border-radius: var(--ai-wait-radius);
    padding: var(--ai-wait-pad-y) var(--ai-wait-pad-x);
    margin: 12px 0 14px 0;
    box-shadow: var(--ai-wait-shadow);
    position: relative;
    overflow: hidden;
    color: var(--ai-wait-text);
    animation: uiFadeSlideUp 0.3s cubic-bezier(0.16, 1, 0.3, 1) both;
}}
.ai-wait-header {{
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
}}
.ai-wait-logo,
.ai-wait-orbit {{
    width: 26px;
    height: 26px;
    flex-shrink: 0;
    display: inline-block;
    color: var(--ai-wait-accent, var(--accent));
    overflow: visible;
}}
.ai-wait-grad-start {{
    stop-color: var(--ai-wait-accent, var(--accent));
    stop-opacity: 1;
}}
.ai-wait-grad-mid {{
    stop-color: var(--ai-wait-accent-2, var(--secondary-accent));
    stop-opacity: 0.95;
}}
.ai-wait-grad-end {{
    stop-color: var(--ai-wait-accent, var(--accent));
    stop-opacity: 0.14;
}}
.ai-wait-ring {{
    fill: none;
    stroke-width: 1.8;
    stroke-linecap: round;
    stroke-dasharray: 48 22;
    transform-origin: 14px 14px;
    animation: aiWaitRingSpin 2.4s linear infinite;
}}
.ai-wait-spark {{
    fill: currentColor;
    transform-box: fill-box;
    transform-origin: center;
    animation: aiWaitSparkPulse 1.6s ease-in-out infinite;
}}
.ai-wait-dot-orbit {{
    transform-origin: 14px 14px;
    animation: aiWaitDotOrbit 3s linear infinite;
}}
.ai-wait-dot-orbit-1 {{
    animation-delay: 0s;
}}
.ai-wait-dot-orbit-2 {{
    animation-delay: -1s;
}}
.ai-wait-dot-orbit-3 {{
    animation-delay: -2s;
}}
.ai-wait-dot-1 {{
    fill: var(--ai-wait-accent, var(--accent));
}}
.ai-wait-dot-2 {{
    fill: var(--ai-wait-accent-2, var(--secondary-accent));
}}
.ai-wait-dot-3 {{
    fill: currentColor;
    opacity: 0.8;
}}
.ai-wait-title {{
    display: inline-flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 6px;
    font-size: 0.90rem;
    font-weight: 600;
    letter-spacing: -0.01em;
    color: var(--ai-wait-text) !important;
}}
.ai-wait-title-text {{
    color: var(--ai-wait-text) !important;
}}
.ai-wait-pipeline {{
    display: inline-flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 4px;
    font-weight: 500;
}}
.ai-wait-pipe-paren {{
    color: var(--ai-wait-muted);
    font-weight: 400;
    font-size: 0.82rem;
}}
.ai-wait-pill {{
    display: inline-flex;
    align-items: center;
    gap: 3px;
    padding: 1px 8px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    line-height: 1.45;
    border: 1px solid var(--ai-wait-upcoming);
    background: var(--ai-wait-track);
    color: var(--ai-wait-muted) !important;
    transition: background-color 0.22s ease, border-color 0.22s ease, color 0.22s ease;
}}
.ai-wait-pill.is-done {{
    background: var(--wait-green-bg);
    border-color: var(--wait-green-border);
    color: var(--wait-green-text) !important;
}}
.ai-wait-pill.is-active {{
    background: var(--ai-wait-badge-bg);
    border-color: var(--ai-wait-badge-border);
    color: var(--ai-wait-badge-text) !important;
    animation: aiWaitPillPulse 1.6s ease-in-out infinite;
}}
.ai-wait-pill.is-upcoming {{
    background: var(--ai-wait-track);
    border-color: var(--ai-wait-upcoming);
    color: var(--ai-wait-muted) !important;
    opacity: 0.78;
}}
.ai-wait-pipe-arrow {{
    font-size: 0.72rem;
    color: var(--ai-wait-muted);
    opacity: 0.65;
}}
.ai-wait-ellipsis {{
    display: inline-flex;
    align-items: baseline;
    margin-left: -3px;
    letter-spacing: 0.06em;
    color: var(--ai-wait-accent);
}}
.ai-wait-ellipsis span {{
    display: inline-block;
    animation: aiWaitEllipsisBlink 1.35s ease-in-out infinite;
}}
.ai-wait-ellipsis span:nth-child(2) {{
    animation-delay: 0.22s;
}}
.ai-wait-ellipsis span:nth-child(3) {{
    animation-delay: 0.44s;
}}
.ai-wait-header-right {{
    margin-left: auto;
    display: inline-flex;
    align-items: center;
    gap: 8px;
}}
.ai-wait-counter {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
    line-height: 1.4;
    background: var(--ai-wait-badge-bg);
    border: 1px solid var(--ai-wait-badge-border);
    color: var(--ai-wait-badge-text) !important;
}}
.explorer-result-head-row {{
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
    margin: 4px 0 4px 0;
}}
.explorer-result-head-row h3 {{
    margin: 0 !important;
    font-size: 1.38rem !important;
    font-weight: 600 !important;
    line-height: 1.3 !important;
    color: var(--text-primary) !important;
}}
.ai-wait-step {{
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 6px;
    font-size: 0.84rem;
    line-height: 1.5;
    color: var(--ai-wait-muted) !important;
}}
.ai-wait-step.is-fading {{
    animation: aiWaitFadeIn 0.28s ease-out both;
}}
.ai-wait-step-pill {{
    display: inline-flex;
    align-items: center;
    padding: 1px 8px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
    background: var(--ai-wait-badge-bg);
    border: 1px solid var(--ai-wait-badge-border);
    color: var(--ai-wait-badge-text) !important;
    flex-shrink: 0;
}}
.ai-wait-label {{
    font-weight: 600;
    color: var(--ai-wait-text) !important;
}}
.ai-wait-sep {{
    color: var(--ai-wait-muted);
    opacity: 0.62;
    font-weight: 400;
    padding: 0 1px;
}}
.ai-wait-detail {{
    color: var(--ai-wait-muted) !important;
    font-weight: 400;
}}
.ai-wait-step code,
.ai-wait-tag {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
    font-size: 0.76rem;
    font-weight: 500;
    padding: 1px 7px;
    border-radius: 6px;
    background: var(--ai-wait-code-bg) !important;
    border: 1px solid var(--ai-wait-code-border) !important;
    color: var(--ai-wait-code-text) !important;
    line-height: 1.35;
}}
.ai-wait-segments {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 6px;
    margin-top: 2px;
}}
.ai-wait-seg {{
    height: 4px;
    border-radius: 999px;
    background-color: var(--ai-wait-upcoming);
    transition: background-color 0.25s ease, box-shadow 0.25s ease;
}}
.ai-wait-seg.is-done {{
    background-color: var(--ai-wait-done);
}}
.ai-wait-seg.is-active {{
    background-color: var(--ai-wait-accent);
    box-shadow: 0 0 8px var(--ai-wait-accent-soft);
}}
.ai-wait-seg.is-upcoming {{
    background-color: var(--ai-wait-upcoming);
}}
.ai-wait-wave {{
    height: 3px;
    border-radius: 999px;
    background-color: var(--ai-wait-track);
    overflow: hidden;
    position: relative;
}}
.ai-wait-wave-bar {{
    position: absolute;
    top: 0;
    bottom: 0;
    width: 42%;
    border-radius: 999px;
    background: linear-gradient(90deg, transparent, var(--ai-wait-accent), var(--ai-wait-accent-2), transparent);
    animation: aiWaveSlide 1.45s cubic-bezier(0.4, 0, 0.2, 1) infinite;
}}
@keyframes aiWaitRingSpin {{
    to {{ transform: rotate(360deg); }}
}}
@keyframes aiWaitSparkPulse {{
    0%, 100% {{ transform: scale(0.9); opacity: 0.7; }}
    50% {{ transform: scale(1.1); opacity: 1; }}
}}
@keyframes aiWaitDotOrbit {{
    to {{ transform: rotate(360deg); }}
}}
@keyframes aiWaitPillPulse {{
    0%, 100% {{ opacity: 0.86; box-shadow: 0 0 0 0 var(--ai-wait-accent-soft); }}
    50% {{ opacity: 1; box-shadow: 0 0 0 3px var(--ai-wait-accent-soft); }}
}}
@keyframes aiWaitEllipsisBlink {{
    0%, 20% {{ opacity: 0.2; }}
    50% {{ opacity: 1; }}
    80%, 100% {{ opacity: 0.2; }}
}}
@keyframes aiWaitFadeIn {{
    from {{ opacity: 0; transform: translateY(3px); }}
    to {{ opacity: 1; transform: translateY(0); }}
}}
@keyframes aiWaveSlide {{
    0% {{ left: -45%; }}
    100% {{ left: 105%; }}
}}
@media (prefers-reduced-motion: reduce) {{
    .ai-wait,
    .ai-wait-card,
    .ai-wait-logo,
    .ai-wait-orbit,
    .ai-wait-ring,
    .ai-wait-spark,
    .ai-wait-dot-orbit,
    .ai-wait-pill,
    .ai-wait-pill.is-active,
    .ai-wait-ellipsis span,
    .ai-wait-step,
    .ai-wait-step.is-fading,
    .ai-wait-seg,
    .ai-wait-wave-bar {{
        animation: none !important;
        transition: none !important;
    }}
    .ai-wait-ellipsis span {{
        opacity: 1 !important;
    }}
    .ai-wait-ring,
    .ai-wait-dot-orbit {{
        display: none !important;
    }}
    .ai-wait-spark {{
        transform: scale(1) !important;
        opacity: 1 !important;
    }}
    .ai-wait-wave-bar {{
        left: 0 !important;
        width: 100% !important;
        opacity: 0.45;
    }}
}}
div[data-testid="stElementContainer"]:has(.ai-wait-ctrl-marker),
div[data-testid="stElementContainer"]:has(.ai-wait-ctrl-marker) + div[data-testid="stElementContainer"] {{
    display: none !important;
    height: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
    overflow: hidden !important;
}}

/* --- Visuels inline Assistant IA (placeholder streaming, repli code brut, lightbox zoom) --- */
.ai-visual-placeholder {{
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 12px 16px;
    margin: 10px 0 12px 0;
    border-radius: 12px;
    background: linear-gradient(135deg, var(--bg-card) 0%, var(--bg-card-elevated) 100%);
    border: 1px dashed var(--accent-border);
    color: var(--text-secondary) !important;
    font-size: 0.84rem;
    position: relative;
    overflow: hidden;
}}
.ai-visual-ph-dot {{
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--accent);
    flex-shrink: 0;
    animation: aiWaitSparkPulse 1.4s ease-in-out infinite;
}}
.ai-visual-ph-text {{
    font-weight: 500;
    color: var(--text-primary) !important;
}}
.ai-visual-ph-shimmer {{
    position: absolute;
    inset: 0;
    background: linear-gradient(90deg, transparent 0%, var(--accent-soft) 50%, transparent 100%);
    transform: translateX(-100%);
    animation: aiVisualShimmer 1.6s ease-in-out infinite;
    pointer-events: none;
}}
.ai-visual-fallback {{
    margin: 10px 0 12px 0;
    padding: 12px 14px;
    border-radius: 12px;
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
}}
.ai-visual-fallback-msg {{
    font-size: 0.78rem;
    color: var(--text-muted) !important;
    margin-bottom: 8px;
}}
.ai-visual-fallback-pre {{
    margin: 0 !important;
    padding: 10px 12px !important;
    border-radius: 8px !important;
    background: var(--bg-card-elevated) !important;
    border: 1px solid var(--border-subtle) !important;
    overflow-x: auto;
    font-size: 0.78rem !important;
    line-height: 1.45 !important;
    color: var(--text-primary) !important;
}}
#exo-visual-lightbox {{
    position: fixed;
    inset: 0;
    z-index: 999999;
    background: rgba(2, 6, 23, 0.76);
    backdrop-filter: blur(4px);
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 20px;
}}
.exo-vis-lb-panel {{
    background: var(--bg-card);
    color: var(--text-primary);
    border: 1px solid var(--border-strong);
    border-radius: 14px;
    max-width: 94vw;
    max-height: 90vh;
    width: min(1040px, 94vw);
    display: flex;
    flex-direction: column;
    overflow: hidden;
    box-shadow: var(--shadow-md);
}}
.exo-vis-lb-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 12px 16px;
    border-bottom: 1px solid var(--border-subtle);
}}
.exo-vis-lb-title {{
    font-size: 0.92rem;
    font-weight: 600;
    color: var(--text-primary);
}}
.exo-vis-lb-close {{
    border: 1px solid var(--border-subtle);
    background: var(--bg-card-elevated);
    color: var(--text-primary);
    border-radius: 8px;
    width: 32px;
    height: 32px;
    cursor: pointer;
    font-size: 0.9rem;
}}
.exo-vis-lb-close:hover,
.exo-vis-lb-close:focus-visible {{
    border-color: var(--accent);
    outline: none;
}}
.exo-vis-lb-body {{
    padding: 18px;
    overflow: auto;
    display: flex;
    align-items: center;
    justify-content: center;
}}
.exo-vis-lb-img {{
    max-width: 100%;
    max-height: 76vh;
    height: auto;
    border-radius: 8px;
}}
@keyframes aiVisualShimmer {{
    to {{ transform: translateX(100%); }}
}}
@media (prefers-reduced-motion: reduce) {{
    .ai-visual-ph-dot,
    .ai-visual-ph-shimmer {{
        animation: none !important;
    }}
    .ai-visual-ph-shimmer {{
        display: none !important;
    }}
}}
/* --- Structure visuelle 4 sections (Texte -> Image -> Schéma -> Sources) --- */
.ai-sec-divider {{
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 14px 0 8px 0;
}}
.ai-sec-pill {{
    display: inline-flex;
    align-items: center;
    padding: 2px 10px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.02em;
    text-transform: uppercase;
    background: var(--accent-soft);
    border: 1px solid var(--accent-border);
    color: var(--accent-text) !important;
    white-space: nowrap;
}}
.ai-sec-line {{
    flex: 1;
    height: 1px;
    background: var(--border-subtle);
}}
.ai-sec-no-image {{
    padding: 10px 14px;
    margin: 4px 0 6px 0;
    border-radius: 10px;
    background: var(--bg-card);
    border: 1px dashed var(--border-subtle);
    color: var(--text-muted) !important;
    font-size: 0.82rem;
    font-style: italic;
}}
.ai-sec-sources {{
    padding: 12px 14px;
    margin: 4px 0 10px 0;
    border-radius: 12px;
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
}}
.ai-sec-source-list {{
    list-style: none;
    margin: 0 !important;
    padding: 0 !important;
    display: flex;
    flex-direction: column;
    gap: 6px;
}}
.ai-sec-source-item {{
    display: flex;
    align-items: baseline;
    gap: 8px;
    font-size: 0.82rem;
    line-height: 1.45;
    color: var(--text-secondary) !important;
}}
.ai-sec-source-num {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.75rem;
    font-weight: 600;
    color: var(--accent-text) !important;
    flex-shrink: 0;
}}
.ai-sec-source-link {{
    color: var(--accent-text) !important;
    text-decoration: underline;
    text-underline-offset: 2px;
    word-break: break-word;
}}
.ai-sec-source-link:hover,
.ai-sec-source-link:focus-visible {{
    color: var(--accent) !important;
}}
.ai-sec-source-text {{
    color: var(--text-secondary) !important;
}}
.ai-gen-badge-row {{
    margin: 2px 0 6px 0;
}}
.ai-gen-badge {{
    display: inline-flex;
    align-items: center;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 0.71rem;
    font-weight: 600;
    background: var(--secondary-soft);
    border: 1px solid var(--accent-border);
    color: var(--secondary-text) !important;
}}
.ai-svg-diagram-card {{
    margin: 6px 0 10px 0 !important;
    padding: 12px 14px;
    border-radius: 12px;
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
}}
.ai-svg-diagram-head {{
    display: flex;
    align-items: center;
    justify-content: flex-end;
    margin-bottom: 8px;
}}
.ai-svg-diagram-stage {{
    width: 100%;
    overflow-x: auto;
    text-align: center;
}}
.ai-svg-diagram-stage svg {{
    max-width: 100%;
    height: auto;
    display: inline-block;
    border-radius: 8px;
}}
.ai-svg-diagram-caption,
.ai-diagram-caption {{
    margin-top: 8px;
    font-size: 0.80rem;
    color: var(--text-secondary) !important;
    line-height: 1.45;
}}
.ai-diagram-meta {{
    padding: 8px 12px;
    margin: 6px 0 10px 0;
    border-radius: 10px;
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
}}
.ai-diagram-credit {{
    margin-top: 4px;
    font-size: 0.76rem;
    color: var(--text-muted) !important;
}}
.ai-diagram-credit a {{
    color: var(--accent-text) !important;
    text-decoration: underline;
}}
/* --- Tableau récapitulatif de dernier recours (Étape 4 : jamais de section SCHÉMA vide) --- */
.ai-schema-table-card {{
    margin: 6px 0 10px 0;
    padding: 12px 14px;
    border-radius: 12px;
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
}}
.ai-schema-table-wrap {{
    width: 100%;
    overflow-x: auto;
    margin-bottom: 8px;
}}
.ai-schema-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.85rem;
    color: var(--text-primary);
}}
.ai-schema-table thead th {{
    text-align: left;
    padding: 7px 10px;
    font-size: 0.76rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    color: var(--accent-text);
    background: var(--bg-card-elevated);
    border-bottom: 1px solid var(--border-subtle);
}}
.ai-schema-table tbody th,
.ai-schema-table tbody td {{
    text-align: left;
    padding: 8px 10px;
    border-bottom: 1px solid var(--border-subtle);
    color: var(--text-secondary);
    vertical-align: top;
}}
.ai-schema-table tbody th {{
    font-weight: 500;
    color: var(--text-primary);
    white-space: nowrap;
}}
.ai-schema-table tbody tr:last-child th,
.ai-schema-table tbody tr:last-child td {{
    border-bottom: none;
}}
/* --- Bloc description discret sous chaque schéma (légende -> description -> source/badge IA) --- */
.ai-schema-meta {{
    margin: 8px 0 12px 0;
    display: flex;
    flex-direction: column;
    gap: 8px;
}}
.ai-schema-legend {{
    font-size: 0.84rem;
    font-weight: 500;
    color: var(--text-primary) !important;
    line-height: 1.4;
}}
.ai-schema-desc {{
    padding: 9px 13px;
    border-radius: 0 9px 9px 0;
    border-left: 3px solid var(--accent-border);
    background: var(--bg-card-elevated);
    color: var(--text-muted) !important;
    font-size: 0.85rem;
    line-height: 1.55;
}}
.ai-schema-desc-tag {{
    display: inline-flex;
    align-items: center;
    gap: 4px;
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    color: var(--accent-text) !important;
    margin-bottom: 3px;
}}
.ai-schema-desc-text {{
    margin: 0 !important;
    font-size: 0.85rem !important;
    line-height: 1.55 !important;
    color: var(--text-secondary) !important;
}}
.ai-schema-source-row {{
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 6px;
    font-size: 0.76rem;
    color: var(--text-muted) !important;
}}
.ai-schema-source-row a {{
    color: var(--accent-text) !important;
    text-decoration: underline;
    text-underline-offset: 2px;
}}
@media (max-width: 640px) {{
    .ai-schema-desc {{
        padding: 8px 10px;
        font-size: 0.83rem;
    }}
}}

/* --- Barre d'actions IA : ponts cachés Streamlit & toast léger global en bas d'écran --- */
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .ai-action-bridge-marker) {{
    position: absolute !important;
    width: 1px !important;
    height: 1px !important;
    padding: 0 !important;
    margin: -1px !important;
    overflow: hidden !important;
    clip: rect(0, 0, 0, 0) !important;
    white-space: nowrap !important;
    border: 0 !important;
    pointer-events: none !important;
}}
@keyframes exoToastIn {{
    from {{
        opacity: 0;
        transform: translateY(10px) scale(0.98);
    }}
    to {{
        opacity: 1;
        transform: translateY(0) scale(1);
    }}
}}
.exo-action-toast-host {{
    position: fixed;
    right: 20px;
    bottom: 20px;
    left: auto;
    transform: none;
    z-index: 900;
    pointer-events: none;
    display: flex;
    justify-content: flex-end;
    max-width: min(360px, calc(100vw - 32px));
}}
.exo-action-toast {{
    padding: 9px 16px;
    border-radius: 11px;
    background: var(--bg-card-elevated);
    color: var(--text-primary);
    border: 1px solid var(--accent-border);
    box-shadow: var(--shadow-md);
    font-size: 0.85rem;
    font-weight: 500;
    line-height: 1.35;
    animation: exoToastIn 0.2s cubic-bezier(0.16, 1, 0.3, 1) both;
    transition: opacity 0.2s ease, transform 0.2s ease;
}}
.exo-action-toast.is-error {{
    border-color: var(--border-strong);
}}
.exo-action-toast.is-hiding {{
    opacity: 0;
    transform: translateY(6px);
}}

/* --- Explorateur visuel : Assistant de choix & cartes de graphiques IA --- */
.sci-inline-code {{
    display: inline-block;
    padding: 1px 6px;
    border-radius: 6px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.84em;
    background: var(--bg-card-elevated);
    border: 1px solid var(--border-subtle);
    color: var(--accent-text);
}}
.exp-wizard-understood {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    font-size: 0.94rem;
    color: var(--text-primary);
    line-height: 1.45;
    margin-bottom: 8px;
}}
.exp-wizard-pill {{
    display: inline-flex;
    align-items: center;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    background: var(--accent-soft);
    border: 1px solid var(--accent-border);
    color: var(--accent-text);
}}
.exp-wizard-rec-box {{
    padding: 10px 14px;
    margin: 6px 0 12px 0;
    border-radius: 11px;
    background: var(--bg-card-elevated);
    border: 1px solid var(--border-subtle);
    font-size: 0.85rem;
    color: var(--text-secondary);
}}
.exp-wizard-rec-box ul {{
    margin: 6px 0 6px 18px;
    padding: 0;
}}
.exp-wizard-rec-box li {{
    margin-bottom: 3px;
    line-height: 1.45;
}}
.exp-wizard-subhead {{
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    color: var(--accent-text);
}}
.exp-wizard-auto-note {{
    margin-top: 6px;
    padding-top: 6px;
    border-top: 1px solid var(--border-subtle);
    font-size: 0.82rem;
    color: var(--text-muted);
}}
.exp-wizard-rec-inline {{
    font-size: 0.81rem;
    color: var(--text-muted);
    line-height: 1.4;
    margin: 2px 0 6px 0;
}}
.exp-wizard-rec-inline strong {{
    color: var(--accent-text);
}}
.exp-wizard-section-title {{
    font-size: 0.88rem;
    font-weight: 600;
    color: var(--text-primary);
    margin: 6px 0 6px 0;
}}
.exp-wizard-hint {{
    font-weight: 400;
    font-size: 0.78rem;
    color: var(--text-muted);
}}
.exp-type-tile {{
    padding: 9px 10px;
    margin-bottom: 6px;
    border-radius: 11px;
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    min-height: 82px;
    transition: border-color 0.16s ease, background-color 0.16s ease;
}}
.exp-type-tile.is-compact {{
    padding: 6px 8px;
    margin-bottom: 4px;
    min-height: 36px;
    border-radius: 9px;
}}
.exp-type-tile.is-compact .exp-tile-head {{
    margin-bottom: 0;
}}
.exp-type-tile.is-selected {{
    border-color: var(--accent);
    background: var(--accent-soft);
}}
.exp-type-tile.is-discouraged {{
    opacity: 0.82;
}}
.exp-tile-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    margin-bottom: 5px;
}}
.exp-tile-svg {{
    display: inline-flex;
    color: var(--accent-text);
}}
.exp-tile-svg svg {{
    width: 34px;
    height: 22px;
}}
.exp-tile-tag {{
    padding: 1px 7px;
    border-radius: 999px;
    font-size: 0.68rem;
    font-weight: 600;
    white-space: nowrap;
}}
.exp-tile-tag.is-rec {{
    background: var(--accent-soft);
    border: 1px solid var(--accent-border);
    color: var(--accent-text);
}}
.exp-tile-tag.is-auto {{
    background: var(--secondary-soft);
    border: 1px solid var(--accent-border);
    color: var(--secondary-text);
}}
.exp-tile-tag.is-disc {{
    background: var(--bg-card-elevated);
    border: 1px solid var(--border-subtle);
    color: var(--text-muted);
}}
.exp-tile-desc {{
    font-size: 0.78rem;
    color: var(--text-secondary);
    line-height: 1.35;
}}
.exp-tile-warn {{
    margin-top: 4px;
    font-size: 0.73rem;
    color: var(--text-muted);
    font-style: italic;
}}
.exp-chart-head {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
    margin-bottom: 8px;
}}
.exp-reading-box {{
    margin-top: 8px;
    padding: 9px 13px;
    border-left: 3px solid var(--accent-border);
    border-radius: 0 9px 9px 0;
    background: var(--bg-card-elevated);
    color: var(--text-secondary);
}}
.exp-reading-title {{
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--text-muted);
    margin-bottom: 3px;
}}
.exp-reading-text {{
    margin: 0 !important;
    font-size: 0.86rem !important;
    line-height: 1.5 !important;
    color: var(--text-secondary) !important;
}}
.exp-reading-text strong {{
    color: var(--text-primary) !important;
    font-weight: 600 !important;
}}
@keyframes expFadeIn200 {{
    from {{
        opacity: 0;
        transform: translateY(-4px);
    }}
    to {{
        opacity: 1;
        transform: translateY(0);
    }}
}}
.exp-examples-wrap {{
    animation: expFadeIn200 200ms ease both;
}}
/* --- Bloc Récap de votre demande : fond lavande clair, contraste >= 7:1, reste de la page inchangé --- */
div[data-testid="stVerticalBlockBorderWrapper"]:has(.exp-recap-card) {{
    background: var(--recap-bg) !important;
    border: 1px solid var(--recap-border) !important;
    border-radius: 14px !important;
    box-shadow: var(--recap-shadow) !important;
    color: var(--recap-text) !important;
    animation: expFadeIn200 200ms ease both;
    transition: background 200ms ease, border-color 200ms ease, box-shadow 200ms ease;
}}
div[data-testid="stVerticalBlockBorderWrapper"]:has(.exp-recap-card) > div {{
    background: transparent !important;
}}
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .exp-recap-card) {{
    background: var(--recap-bg) !important;
    border: 1px solid var(--recap-border) !important;
    border-radius: 14px !important;
    padding: 14px 16px !important;
    box-shadow: var(--recap-shadow) !important;
    color: var(--recap-text) !important;
    animation: expFadeIn200 200ms ease both;
    transition: background 200ms ease, border-color 200ms ease, box-shadow 200ms ease;
}}
div[data-testid="stVerticalBlockBorderWrapper"]:has(.exp-recap-card) > div > div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .exp-recap-card) {{
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
}}
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .exp-recap-card) p,
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .exp-recap-card) span,
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .exp-recap-card) li {{
    color: var(--recap-text) !important;
}}
.exp-recap-card {{
    padding: 2px 2px 6px 2px;
    color: var(--recap-text) !important;
}}
.exp-recap-head {{
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 8px;
}}
.exp-recap-icon {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    color: var(--recap-accent) !important;
}}
.exp-recap-icon svg {{
    fill: var(--recap-accent) !important;
    color: var(--recap-accent) !important;
}}
.exp-recap-title {{
    font-size: 0.94rem;
    font-weight: 700;
    color: var(--recap-accent) !important;
}}
.exp-recap-lines {{
    list-style: none;
    margin: 0 0 8px 0 !important;
    padding: 0 !important;
    display: flex;
    flex-direction: column;
    gap: 5px;
}}
.exp-recap-lines li {{
    font-size: 0.88rem;
    line-height: 1.5;
    color: var(--recap-text) !important;
}}
.exp-recap-lines li strong {{
    color: var(--recap-label) !important;
    font-weight: 700;
}}
.exp-summary-lines {{
    list-style: none;
    margin: 0 0 8px 0 !important;
    padding: 0 !important;
    display: flex;
    flex-direction: column;
    gap: 4px;
}}
.exp-summary-lines li {{
    font-size: 0.87rem;
    line-height: 1.48;
    color: var(--text-secondary);
}}
.exp-summary-lines li strong {{
    color: var(--text-primary);
    font-weight: 600;
}}
.exp-badge-with-icon {{
    display: inline-flex !important;
    align-items: center !important;
    gap: 6px !important;
}}
.exp-badge-svg {{
    display: inline-flex;
    align-items: center;
}}
.exp-badge-svg svg {{
    width: 18px;
    height: 12px;
}}
.exp-mismatch-banner {{
    padding: 8px 12px;
    margin: 6px 0 8px 0;
    border-radius: 10px;
    border: 1px solid var(--accent-border);
    background: var(--accent-soft);
    color: var(--text-primary);
    font-size: 0.84rem;
    line-height: 1.45;
}}
/* Puces de mots-clés dans le bloc Récap (fond blanc translucide, étincelle violette, flèche +4px au survol/focus) */
div[data-testid="stElementContainer"]:has(.exp-recap-kw-marker) + div[data-testid="stHorizontalBlock"] {{
    flex-wrap: wrap !important;
    gap: 6px !important;
}}
div[data-testid="stElementContainer"]:has(.exp-recap-kw-marker) + div[data-testid="stHorizontalBlock"] .stButton > button,
div[data-testid="stElementContainer"]:has(.exp-recap-kw-marker) + div[data-testid="stHorizontalBlock"] button[data-testid="stBaseButton-secondary"] {{
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    gap: 6px !important;
    min-height: 32px !important;
    padding: 4px 12px !important;
    border-radius: 999px !important;
    font-size: 0.80rem !important;
    font-weight: 600 !important;
    background: var(--recap-chip-bg) !important;
    border: 1px solid var(--recap-chip-border) !important;
    color: var(--recap-chip-text) !important;
    box-shadow: none !important;
    transition: background-color 0.16s ease, border-color 0.16s ease, transform 0.14s ease !important;
}}
div[data-testid="stElementContainer"]:has(.exp-recap-kw-marker) + div[data-testid="stHorizontalBlock"] .stButton > button p,
div[data-testid="stElementContainer"]:has(.exp-recap-kw-marker) + div[data-testid="stHorizontalBlock"] button[data-testid="stBaseButton-secondary"] p {{
    color: var(--recap-chip-text) !important;
    font-weight: 600 !important;
    font-size: 0.80rem !important;
    margin: 0 !important;
}}
div[data-testid="stElementContainer"]:has(.exp-recap-kw-marker) + div[data-testid="stHorizontalBlock"] .stButton > button::before,
div[data-testid="stElementContainer"]:has(.exp-recap-kw-marker) + div[data-testid="stHorizontalBlock"] button[data-testid="stBaseButton-secondary"]::before {{
    content: "✦";
    font-size: 0.76rem;
    color: var(--recap-accent) !important;
    flex-shrink: 0;
}}
div[data-testid="stElementContainer"]:has(.exp-recap-kw-marker) + div[data-testid="stHorizontalBlock"] .stButton > button::after,
div[data-testid="stElementContainer"]:has(.exp-recap-kw-marker) + div[data-testid="stHorizontalBlock"] button[data-testid="stBaseButton-secondary"]::after {{
    content: "→";
    font-size: 0.80rem;
    color: var(--recap-accent) !important;
    flex-shrink: 0;
    transition: transform 0.16s ease;
}}
div[data-testid="stElementContainer"]:has(.exp-recap-kw-marker) + div[data-testid="stHorizontalBlock"] .stButton > button:hover,
div[data-testid="stElementContainer"]:has(.exp-recap-kw-marker) + div[data-testid="stHorizontalBlock"] button[data-testid="stBaseButton-secondary"]:hover,
div[data-testid="stElementContainer"]:has(.exp-recap-kw-marker) + div[data-testid="stHorizontalBlock"] .stButton > button:focus-visible,
div[data-testid="stElementContainer"]:has(.exp-recap-kw-marker) + div[data-testid="stHorizontalBlock"] button[data-testid="stBaseButton-secondary"]:focus-visible {{
    background: var(--recap-chip-bg-hover) !important;
    border-color: var(--recap-accent) !important;
    color: var(--recap-label) !important;
}}
div[data-testid="stElementContainer"]:has(.exp-recap-kw-marker) + div[data-testid="stHorizontalBlock"] .stButton > button:hover::after,
div[data-testid="stElementContainer"]:has(.exp-recap-kw-marker) + div[data-testid="stHorizontalBlock"] button[data-testid="stBaseButton-secondary"]:hover::after,
div[data-testid="stElementContainer"]:has(.exp-recap-kw-marker) + div[data-testid="stHorizontalBlock"] .stButton > button:focus-visible::after,
div[data-testid="stElementContainer"]:has(.exp-recap-kw-marker) + div[data-testid="stHorizontalBlock"] button[data-testid="stBaseButton-secondary"]:focus-visible::after {{
    transform: translateX(4px);
}}
div[data-testid="stElementContainer"]:has(.exp-recap-kw-marker) + div[data-testid="stHorizontalBlock"] .stButton > button:focus-visible,
div[data-testid="stElementContainer"]:has(.exp-recap-kw-marker) + div[data-testid="stHorizontalBlock"] button[data-testid="stBaseButton-secondary"]:focus-visible {{
    outline: 2px solid var(--recap-focus-ring) !important;
    outline-offset: 2px !important;
}}
/* Boutons d'action du bloc Récap : Modifier la demande (violet principal) + Revoir les exemples / Réinitialiser (secondaires) */
div[data-testid="stElementContainer"]:has(.exp-recap-actions-marker) + div[data-testid="stHorizontalBlock"] {{
    flex-wrap: wrap !important;
    gap: 8px !important;
    margin-top: 4px !important;
}}
div[data-testid="stElementContainer"]:has(.exp-recap-actions-marker) + div[data-testid="stHorizontalBlock"] button[data-testid="stBaseButton-primary"] {{
    background: var(--recap-btn-primary-bg) !important;
    border: 1.5px solid var(--recap-btn-primary-bg) !important;
    color: var(--recap-btn-primary-fg) !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    box-shadow: none !important;
    transition: background-color 0.16s ease, border-color 0.16s ease, transform 0.14s ease !important;
}}
div[data-testid="stElementContainer"]:has(.exp-recap-actions-marker) + div[data-testid="stHorizontalBlock"] button[data-testid="stBaseButton-primary"] p,
div[data-testid="stElementContainer"]:has(.exp-recap-actions-marker) + div[data-testid="stHorizontalBlock"] button[data-testid="stBaseButton-primary"] span {{
    color: var(--recap-btn-primary-fg) !important;
    font-weight: 600 !important;
}}
div[data-testid="stElementContainer"]:has(.exp-recap-actions-marker) + div[data-testid="stHorizontalBlock"] button[data-testid="stBaseButton-primary"]:hover,
div[data-testid="stElementContainer"]:has(.exp-recap-actions-marker) + div[data-testid="stHorizontalBlock"] button[data-testid="stBaseButton-primary"]:focus-visible {{
    background: var(--recap-btn-primary-hover) !important;
    border-color: var(--recap-btn-primary-hover) !important;
}}
div[data-testid="stElementContainer"]:has(.exp-recap-actions-marker) + div[data-testid="stHorizontalBlock"] button[data-testid="stBaseButton-secondary"] {{
    background: var(--recap-chip-bg) !important;
    border: 1.5px solid var(--recap-chip-border-strong) !important;
    color: var(--recap-chip-text) !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    box-shadow: none !important;
    transition: background-color 0.16s ease, border-color 0.16s ease, transform 0.14s ease !important;
}}
div[data-testid="stElementContainer"]:has(.exp-recap-actions-marker) + div[data-testid="stHorizontalBlock"] button[data-testid="stBaseButton-secondary"] p,
div[data-testid="stElementContainer"]:has(.exp-recap-actions-marker) + div[data-testid="stHorizontalBlock"] button[data-testid="stBaseButton-secondary"] span {{
    color: var(--recap-chip-text) !important;
    font-weight: 600 !important;
}}
div[data-testid="stElementContainer"]:has(.exp-recap-actions-marker) + div[data-testid="stHorizontalBlock"] button[data-testid="stBaseButton-secondary"]:hover,
div[data-testid="stElementContainer"]:has(.exp-recap-actions-marker) + div[data-testid="stHorizontalBlock"] button[data-testid="stBaseButton-secondary"]:focus-visible {{
    background: var(--recap-chip-bg-hover) !important;
    border-color: var(--recap-accent) !important;
    color: var(--recap-label) !important;
}}
div[data-testid="stElementContainer"]:has(.exp-recap-actions-marker) + div[data-testid="stHorizontalBlock"] button:focus-visible {{
    outline: 2px solid var(--recap-focus-ring) !important;
    outline-offset: 2px !important;
}}
@media (max-width: 640px) {{
    div[data-testid="stElementContainer"]:has(.exp-recap-kw-marker) + div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {{
        flex: 1 1 auto !important;
        min-width: fit-content !important;
    }}
    div[data-testid="stElementContainer"]:has(.exp-recap-actions-marker) + div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {{
        flex: 1 1 100% !important;
        min-width: 0 !important;
    }}
}}
@media (prefers-reduced-motion: reduce) {{
    .exo-action-toast,
    .exp-type-tile,
    .exp-examples-wrap,
    .exp-recap-card,
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.exp-recap-card),
    div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .exp-recap-card),
    div[data-testid="stElementContainer"]:has(.exp-recap-kw-marker) + div[data-testid="stHorizontalBlock"] .stButton > button,
    div[data-testid="stElementContainer"]:has(.exp-recap-kw-marker) + div[data-testid="stHorizontalBlock"] .stButton > button::after,
    div[data-testid="stElementContainer"]:has(.exp-recap-actions-marker) + div[data-testid="stHorizontalBlock"] button {{
        animation: none !important;
        transition: none !important;
        transform: none !important;
    }}
}}

/* --- Carte Infos Personnelles (bas de la barre latérale gauche) --- */
.sidebar-personal-card {{
    background: linear-gradient(155deg, var(--bg-card) 0%, var(--bg-card-elevated) 100%);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: var(--space-card);
    margin-top: 0;
    box-shadow: var(--shadow-sm);
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}}
.sidebar-personal-card:hover {{
    border-color: var(--border-strong);
    box-shadow: var(--shadow-md);
}}
.personal-header {{
    display: flex;
    align-items: center;
    gap: var(--space-sm);
    margin-bottom: var(--space-sm);
}}
.personal-avatar {{
    width: 34px;
    height: 34px;
    border-radius: 9px;
    flex-shrink: 0;
    box-shadow: 0 2px 8px var(--accent-soft);
    display: block;
    object-fit: cover;
    transition: opacity 0.24s ease, transform 0.24s ease;
}}
.personal-avatar.avatar-switching {{
    opacity: 0.25;
    transform: scale(0.88);
}}
.exo-synced-chat-avatar {{
    border-radius: 8px !important;
    object-fit: cover !important;
    transition: opacity 0.24s ease, transform 0.24s ease !important;
}}
.exo-synced-chat-avatar.avatar-switching {{
    opacity: 0.25 !important;
    transform: scale(0.88) !important;
}}
.personal-avatar-wrap {{
    position: relative;
    width: 34px;
    height: 34px;
    flex-shrink: 0;
    display: inline-flex;
    align-items: center;
    justify-content: center;
}}
.avatar-plus-btn {{
    position: absolute;
    right: -5px;
    bottom: -5px;
    width: 20px;
    height: 20px;
    padding: 0;
    margin: 0;
    border-radius: 50%;
    border: 2px solid var(--bg-card);
    background-color: var(--accent-btn-bg);
    color: var(--accent-btn-fg) !important;
    font-size: 13px;
    font-weight: 700;
    line-height: 1;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    cursor: pointer;
    box-shadow: 0 2px 6px rgba(2, 6, 23, 0.35);
    transition: transform 0.18s ease, background-color 0.18s ease, box-shadow 0.18s ease;
    z-index: 2;
}}
.avatar-plus-btn:hover,
.personal-avatar-wrap:hover .avatar-plus-btn {{
    transform: scale(1.1);
    box-shadow: 0 0 0 2px var(--accent-soft), 0 3px 8px rgba(2, 6, 23, 0.4);
}}
.avatar-plus-btn:focus-visible {{
    outline: 2px solid var(--accent);
    outline-offset: 2px;
}}
@media (max-width: 768px), (pointer: coarse) {{
    .avatar-plus-btn::after {{
        content: "";
        position: absolute;
        top: 50%;
        left: 50%;
        width: 44px;
        height: 44px;
        transform: translate(-50%, -50%);
    }}
}}
/* Panneau flottant de choix d'avatar (portail monté dans document.body) */
#exo-avatar-picker-panel {{
    position: fixed;
    z-index: 999999;
    width: 214px;
    background-color: var(--bg-card);
    border: 1px solid var(--border-strong);
    border-radius: 14px;
    padding: 10px 10px 11px 10px;
    box-shadow: var(--shadow-md), 0 12px 32px rgba(2, 6, 23, 0.32);
    opacity: 0;
    visibility: hidden;
    pointer-events: none;
    transform: translateY(6px) scale(0.97);
    transition: opacity 0.2s ease, transform 0.2s ease, visibility 0.2s ease;
    box-sizing: border-box;
    font-family: 'Inter', 'Noto Sans Tamil', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}}
#exo-avatar-picker-panel.is-open {{
    opacity: 1;
    visibility: visible;
    pointer-events: auto;
    transform: translateY(0) scale(1);
}}
#exo-avatar-picker-panel::before {{
    content: "";
    position: absolute;
    inset: -10px;
    z-index: -1;
    background: transparent;
}}
.exo-avatar-panel-title {{
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-muted);
    margin: 0 2px 8px 2px;
    line-height: 1.25;
}}
.exo-avatar-grid {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 8px;
}}
.exo-avatar-item {{
    position: relative;
    width: 100%;
    min-width: 48px;
    min-height: 48px;
    aspect-ratio: 1 / 1;
    padding: 4px;
    margin: 0;
    border-radius: 11px;
    border: 1.5px solid var(--border-subtle);
    background-color: var(--bg-card-elevated);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    cursor: pointer;
    box-sizing: border-box;
    transition: border-color 0.16s ease, background-color 0.16s ease, transform 0.16s ease, box-shadow 0.16s ease;
}}
.exo-avatar-item:hover {{
    border-color: var(--accent);
    background-color: var(--bg-hover);
    transform: scale(1.06);
}}
.exo-avatar-item:focus-visible {{
    outline: 2px solid var(--accent);
    outline-offset: 2px;
}}
.exo-avatar-item.is-selected {{
    border: 2px solid var(--accent);
    background-color: var(--accent-soft);
    box-shadow: 0 0 0 2px var(--accent-soft);
}}
.exo-avatar-item img {{
    width: 38px;
    height: 38px;
    border-radius: 8px;
    display: block;
    object-fit: cover;
    pointer-events: none;
}}
.exo-avatar-check {{
    position: absolute;
    top: -5px;
    right: -5px;
    width: 17px;
    height: 17px;
    border-radius: 50%;
    background-color: var(--accent-btn-bg);
    color: var(--accent-btn-fg);
    border: 1.5px solid var(--bg-card);
    font-size: 10px;
    font-weight: 800;
    line-height: 1;
    display: none;
    align-items: center;
    justify-content: center;
    pointer-events: none;
}}
.exo-avatar-item.is-selected .exo-avatar-check {{
    display: inline-flex;
}}
/* Masque le conteneur vide du script contrôleur d'avatar (0 px, aucun trou dans la barre latérale) */
div[data-testid="stElementContainer"]:has(.sidebar-avatar-ctrl-marker),
div[data-testid="stElementContainer"]:has(.sidebar-avatar-ctrl-marker) + div[data-testid="stElementContainer"] {{
    display: none !important;
    height: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
    overflow: hidden !important;
}}
.personal-name {{
    font-size: 0.83rem;
    font-weight: 700;
    color: var(--text-primary) !important;
    line-height: 1.2;
}}
.personal-role {{
    font-size: 0.70rem;
    color: var(--accent-text) !important;
    font-weight: 500;
    margin-top: 2px;
}}
.personal-bio {{
    font-size: 0.72rem;
    color: var(--text-secondary) !important;
    line-height: 1.42;
    margin-bottom: var(--space-sm);
}}
.personal-links {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}}
a.personal-link-btn {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 5px 9px;
    border-radius: 8px;
    font-size: 0.72rem;
    font-weight: 600;
    text-decoration: none !important;
    background-color: var(--bg-card);
    border: 1px solid var(--border-subtle);
    color: var(--text-primary) !important;
    transition: border-color 0.16s ease, background-color 0.16s ease, transform 0.16s ease, color 0.16s ease;
}}
a.personal-link-btn svg {{
    width: 13px;
    height: 13px;
    fill: currentColor;
    flex-shrink: 0;
}}
a.personal-link-btn.linkedin:hover {{
    border-color: var(--accent);
    background-color: var(--accent-soft);
    color: var(--accent-text) !important;
    transform: translateY(-1px);
}}
a.personal-link-btn.github:hover {{
    border-color: var(--accent);
    background-color: var(--accent-soft);
    color: var(--accent-text) !important;
    transform: translateY(-1px);
}}

/* --- Page Accueil (présentation de l'interface) --- */
.home-hero {{
    background:
        radial-gradient(circle at 12% 18%, var(--accent-soft), transparent 45%),
        radial-gradient(circle at 88% 82%, var(--secondary-soft), transparent 48%),
        var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 16px;
    padding: 28px 30px;
    margin-bottom: var(--space-lg);
    box-shadow: var(--shadow-md);
    position: relative;
    overflow: hidden;
    text-align: center;
    animation: uiFadeSlideUp 0.45s cubic-bezier(0.16, 1, 0.3, 1) both;
}}
.home-hero::before {{
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 3px;
    background: linear-gradient(90deg, var(--accent), var(--secondary-accent), #10b981, var(--accent));
    background-size: 260% 100%;
    animation: heroShimmerLine 7s ease infinite;
}}
.home-eyebrow {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.73rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    background-color: var(--accent-soft);
    border: 1px solid var(--accent-border);
    color: var(--accent-text) !important;
    margin-bottom: 12px;
}}
.home-hero h1 {{
    margin: 0 0 10px 0;
    font-size: 1.9rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    color: var(--text-primary) !important;
}}
.home-hero p {{
    margin: 0 auto 14px auto;
    max-width: 780px;
    font-size: 0.96rem;
    line-height: 1.62;
    color: var(--text-secondary) !important;
}}
.home-hero-pills {{
    display: flex;
    justify-content: center;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 4px;
}}
.home-feature-card {{
    background-color: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 20px;
    min-height: 235px;
    margin-bottom: var(--space-sm);
    box-shadow: var(--shadow-sm);
    display: flex;
    flex-direction: column;
    transition: border-color 0.22s ease, transform 0.22s ease, box-shadow 0.22s ease;
    animation: uiFadeSlideUp 0.45s cubic-bezier(0.16, 1, 0.3, 1) both;
}}
.home-feature-card:hover {{
    border-color: var(--border-strong);
    transform: translateY(-2px);
    box-shadow: var(--shadow-md);
}}
.home-feature-icon {{
    width: 38px;
    height: 38px;
    border-radius: 10px;
    display: flex;
    align-items: center;
    justify-content: center;
    background: var(--accent-soft);
    border: 1px solid var(--accent-border);
    color: var(--accent-text);
    margin-bottom: 12px;
}}
.home-feature-icon.secondary {{
    background: var(--secondary-soft);
    border-color: var(--border-subtle);
    color: var(--secondary-text);
}}
.home-feature-icon svg {{
    width: 20px;
    height: 20px;
    stroke: currentColor;
    fill: none;
    stroke-width: 2;
    stroke-linecap: round;
    stroke-linejoin: round;
}}
.home-feature-card h3 {{
    margin: 0 0 8px 0;
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--text-primary) !important;
}}
.home-feature-card p {{
    margin: 0 0 12px 0;
    font-size: 0.86rem;
    line-height: 1.55;
    color: var(--text-secondary) !important;
    flex: 1 1 auto;
}}
.home-feature-tags {{
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    padding-top: 10px;
    border-top: 1px solid var(--border-subtle);
}}
.home-feature-tag {{
    font-size: 0.70rem;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 999px;
    background-color: var(--bg-card-elevated);
    border: 1px solid var(--border-subtle);
    color: var(--text-secondary) !important;
}}
.home-quick-card {{
    background-color: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 15px 16px;
    min-height: 112px;
    margin-bottom: var(--space-xs);
    box-shadow: var(--shadow-sm);
    transition: border-color 0.2s ease, box-shadow 0.2s ease, transform 0.2s ease;
}}
.home-quick-card:hover {{
    border-color: var(--accent-border);
    box-shadow: var(--shadow-md);
    transform: translateY(-1px);
}}
.home-quick-card h4 {{
    margin: 0 0 6px 0;
    font-size: 0.90rem;
    font-weight: 700;
    color: var(--accent-text) !important;
}}
.home-quick-card p {{
    margin: 0;
    font-size: 0.81rem;
    line-height: 1.48;
    color: var(--text-secondary) !important;
}}
.home-showcase-card {{
    background-color: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    overflow: hidden;
    box-shadow: var(--shadow-sm);
    margin-bottom: var(--space-sm);
    transition: border-color 0.2s ease, box-shadow 0.2s ease, transform 0.2s ease;
    animation: uiFadeSlideUp 0.4s cubic-bezier(0.16, 1, 0.3, 1) both;
}}
.home-showcase-card:hover {{
    border-color: var(--border-strong);
    box-shadow: var(--shadow-md);
    transform: translateY(-2px);
}}
.home-showcase-thumb {{
    width: 100%;
    aspect-ratio: 16 / 10;
    object-fit: cover;
    display: block;
    border-bottom: 1px solid var(--border-subtle);
}}
.home-showcase-body {{
    padding: 10px 12px;
}}
.home-showcase-title {{
    font-size: 0.83rem;
    font-weight: 700;
    color: var(--text-primary) !important;
    line-height: 1.3;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
    min-height: 2.5em;
    margin-bottom: 4px;
}}
.home-showcase-meta {{
    font-size: 0.71rem;
    color: var(--text-muted) !important;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}}
.home-step-card {{
    background-color: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: var(--space-card) 18px;
    height: 100%;
    box-shadow: var(--shadow-sm);
}}
.home-step-card h4 {{
    margin: 0 0 var(--space-sm) 0;
    font-size: 0.94rem;
    font-weight: 700;
    color: var(--accent-text) !important;
}}
.home-step-card p {{
    margin: 0;
    font-size: 0.85rem;
    line-height: 1.52;
    color: var(--text-secondary) !important;
}}
.home-arch-list {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: var(--space-md);
    margin-top: var(--space-md);
}}
.home-arch-item {{
    background-color: var(--bg-card-elevated);
    border: 1px solid var(--border-subtle);
    border-top: 2.5px solid var(--accent);
    border-radius: 10px;
    padding: var(--space-card);
    font-size: 0.83rem;
    line-height: 1.48;
    color: var(--text-secondary) !important;
}}
.home-arch-item.secondary {{
    border-top-color: var(--secondary-accent);
}}
.home-arch-item.emerald {{
    border-top-color: #10b981;
}}
.home-arch-item-title {{
    font-size: 0.86rem;
    font-weight: 700;
    color: var(--text-primary) !important;
    margin-bottom: 5px;
}}
@media (max-width: 768px) {{
    .home-arch-list {{
        grid-template-columns: 1fr;
    }}
    [data-testid="stMain"] [data-testid="stHorizontalBlock"] {{
        gap: var(--space-md) !important;
    }}
}}

/* --- Responsive (petits écrans & tablettes) --- */
@media (max-width: 768px) {{
    .main .block-container,
    section[data-testid="stMain"] .block-container,
    [data-testid="stMainBlockContainer"],
    .stMainBlockContainer {{
        padding-left: 0.85rem !important;
        padding-right: 0.85rem !important;
        padding-top: 2.25rem !important;
    }}
    .sci-hero {{
        padding: var(--space-card);
    }}
    .sci-hero h1 {{
        font-size: 1.25rem;
    }}
    div[data-testid="stMetric"] {{
        padding: var(--space-card) !important;
    }}
    div[data-testid="stMetricValue"] {{
        font-size: 1.15rem !important;
    }}
}}

/* --- Section Archives (images NASA — mode sombre & mode clair) --- */
.archive-header-bar {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: var(--space-sm);
    margin-bottom: var(--space-sm);
}}
.archive-card {{
    background-color: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    overflow: hidden;
    box-shadow: var(--shadow-sm);
    display: flex;
    flex-direction: column;
    margin-bottom: var(--space-xs);
    transition: border-color 0.2s ease, box-shadow 0.2s ease, transform 0.2s ease;
    animation: uiFadeSlideUp 0.36s cubic-bezier(0.16, 1, 0.3, 1) both;
}}
.archive-card:hover {{
    border-color: var(--border-strong);
    box-shadow: var(--shadow-md);
    transform: translateY(-2px);
}}
.archive-thumb-wrap {{
    position: relative;
    width: 100%;
    aspect-ratio: 16 / 10;
    background-color: var(--bg-card-elevated);
    border-bottom: 1px solid var(--border-subtle);
    overflow: hidden;
}}
.archive-thumb {{
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
    transition: transform 0.32s ease;
}}
.archive-card:hover .archive-thumb {{
    transform: scale(1.03);
}}
.archive-card-body {{
    padding: 12px 14px 10px 14px;
    display: flex;
    flex-direction: column;
    gap: 6px;
}}
.archive-card-title {{
    font-size: 0.94rem;
    font-weight: 700;
    color: var(--text-primary) !important;
    line-height: 1.32;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
    min-height: 2.45em;
}}
.archive-card-desc {{
    font-size: 0.81rem;
    color: var(--text-secondary) !important;
    line-height: 1.45;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
    min-height: 2.35em;
}}
.archive-card-credit {{
    font-size: 0.74rem;
    font-weight: 600;
    color: var(--text-muted) !important;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    padding-top: 4px;
    border-top: 1px solid var(--border-subtle);
}}
.archive-card-credit a {{
    color: var(--accent-text) !important;
    text-decoration: none;
    font-weight: 600;
    white-space: nowrap;
}}
.archive-card-credit a:hover {{
    text-decoration: underline;
}}
.archive-tag-list {{
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    margin-top: 2px;
    min-height: 22px;
}}
.archive-tag-pill {{
    display: inline-flex;
    align-items: center;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 0.70rem;
    font-weight: 600;
    background-color: var(--accent-soft);
    border: 1px solid var(--accent-border);
    color: var(--accent-text) !important;
    line-height: 1.3;
}}
.archive-empty-card {{
    background-color: var(--bg-card);
    border: 1px dashed var(--border-strong);
    border-radius: 14px;
    padding: 28px 24px;
    text-align: center;
    margin: var(--space-sm) 0 var(--space-md) 0;
    box-shadow: var(--shadow-sm);
}}
.archive-empty-card h4 {{
    margin: 0 0 8px 0;
    font-size: 1.02rem;
    font-weight: 700;
    color: var(--text-primary) !important;
}}
.archive-empty-card p {{
    margin: 0 auto;
    max-width: 640px;
    font-size: 0.87rem;
    line-height: 1.55;
    color: var(--text-secondary) !important;
}}
.archive-preview-meta {{
    background-color: var(--bg-card-elevated);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 14px 16px;
    margin-top: 10px;
    margin-bottom: 12px;
}}
.archive-preview-meta-row {{
    font-size: 0.84rem;
    color: var(--text-secondary) !important;
    margin-bottom: 6px;
    line-height: 1.45;
}}
.archive-preview-meta-row strong {{
    color: var(--text-primary) !important;
}}
.archive-preview-meta-row a {{
    color: var(--accent-text) !important;
    word-break: break-all;
}}
.archive-nasa-card {{
    background-color: var(--bg-card-elevated);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    overflow: hidden;
    margin-bottom: 8px;
}}
.archive-nasa-card img {{
    width: 100%;
    aspect-ratio: 16 / 10;
    object-fit: cover;
    display: block;
    border-bottom: 1px solid var(--border-subtle);
}}
.archive-nasa-card-body {{
    padding: 10px 12px;
}}
.archive-nasa-card-title {{
    font-size: 0.85rem;
    font-weight: 700;
    color: var(--text-primary) !important;
    line-height: 1.3;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
    margin-bottom: 4px;
}}
.archive-nasa-card-desc {{
    font-size: 0.76rem;
    color: var(--text-secondary) !important;
    line-height: 1.4;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
    margin-bottom: 6px;
}}
.archive-nasa-card-foot {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 0.71rem;
    color: var(--text-muted) !important;
}}
.archive-nasa-card-foot a {{
    color: var(--accent-text) !important;
    text-decoration: none;
    font-weight: 600;
}}
/* Modales, onglets et FileUploader compatibles mode sombre et mode clair */
div[data-testid="stDialog"] div[role="dialog"],
div[data-testid="stModal"] div[role="dialog"] {{
    background-color: var(--bg-card) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 14px !important;
}}
[data-testid="stFileUploader"] section,
[data-testid="stFileUploaderDropzone"] {{
    background-color: var(--bg-card-elevated) !important;
    border: 1px dashed var(--border-strong) !important;
    border-radius: 10px !important;
    color: var(--text-primary) !important;
}}
[data-testid="stFileUploaderDropzone"] small,
[data-testid="stFileUploaderDropzone"] span {{
    color: var(--text-secondary) !important;
}}
button[data-baseweb="tab"] {{
    color: var(--text-secondary) !important;
    background-color: transparent !important;
}}
button[data-baseweb="tab"][aria-selected="true"] {{
    color: var(--accent-text) !important;
}}
{light_extra_css}
</style>
""",
        unsafe_allow_html=True,
    )


def apply_plotly_theme(
    fig: go.Figure,
    theme_name: str | None = None,
    height: int | None = None,
) -> go.Figure:
    """Adapte uniformément toute figure Plotly au mode sombre ou clair actif."""
    active = theme_name if theme_name in THEME_TOKENS else get_theme()
    tk = THEME_TOKENS[active]

    layout_updates: dict = {
        "template": tk["plotly_template"],
        "paper_bgcolor": tk["plotly_bg"],
        "plot_bgcolor": tk["plotly_plot_bg"],
        "colorway": SCIENTIFIC_COLORWAY,
        "font": {
            "family": "Inter, -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif",
            "color": tk["plotly_font"],
            "size": 12,
        },
        "title": {
            "font": {"size": 15, "color": tk["plotly_font"]},
            "x": 0.01,
            "xanchor": "left",
        },
        "hoverlabel": {
            "bgcolor": tk["plotly_hover_bg"],
            "bordercolor": tk["plotly_hover_border"],
            "font": {"color": tk["plotly_font"], "size": 12},
        },
        "legend": {
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
            "font": {"color": tk["plotly_font"], "size": 11},
        },
        "margin": {"l": 48, "r": 20, "t": 52, "b": 48},
    }
    if height is not None:
        layout_updates["height"] = height

    fig.update_layout(**layout_updates)
    fig.update_xaxes(
        gridcolor=tk["plotly_grid"],
        zerolinecolor=tk["plotly_zeroline"],
        linecolor=tk["plotly_grid"],
        tickfont={"color": tk["text_secondary"]},
        title_font={"color": tk["plotly_font"]},
    )
    fig.update_yaxes(
        gridcolor=tk["plotly_grid"],
        zerolinecolor=tk["plotly_zeroline"],
        linecolor=tk["plotly_grid"],
        tickfont={"color": tk["text_secondary"]},
        title_font={"color": tk["plotly_font"]},
    )
    return fig


@st.cache_data(show_spinner=False)
def get_app_logo_png_bytes(size: int = 128) -> bytes:
    """Génère le logo Exoplanet Studio (planète à anneau lumineuse) utilisé pour l'onglet,
    la barre latérale et l'avatar de l'assistant IA."""
    s = max(64, int(size))
    # Dessin en 2x pour un antialiasing ultra-net
    w = s * 2
    img = Image.new("RGBA", (w, w), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Fond squircle dégradé bleu nuit -> indigo profond
    yy, xx = np.mgrid[0:w, 0:w].astype(np.float32) / float(w)
    bg = np.zeros((w, w, 4), dtype=np.uint8)
    bg[:, :, 0] = np.clip(15 + 24 * xx + 16 * yy, 0, 255).astype(np.uint8)
    bg[:, :, 1] = np.clip(23 + 30 * xx + 18 * yy, 0, 255).astype(np.uint8)
    bg[:, :, 2] = np.clip(58 + 56 * xx + 38 * yy, 0, 255).astype(np.uint8)
    bg[:, :, 3] = 255

    mask = Image.new("L", (w, w), 0)
    mdraw = ImageDraw.Draw(mask)
    pad = int(w * 0.04)
    radius = int(w * 0.24)
    mdraw.rounded_rectangle([pad, pad, w - pad, w - pad], radius=radius, fill=255)
    img = Image.fromarray(bg, mode="RGBA")
    img.putalpha(mask)
    draw = ImageDraw.Draw(img)

    # Bordure subtile cyan
    draw.rounded_rectangle(
        [pad + 2, pad + 2, w - pad - 2, w - pad - 2],
        radius=radius,
        outline=(56, 189, 248, 165),
        width=max(3, w // 48),
    )

    # Petites étoiles de fond
    for sx, sy, sr in ((0.22, 0.24, 0.022), (0.78, 0.22, 0.026), (0.80, 0.74, 0.018), (0.20, 0.76, 0.016)):
        cx_s, cy_s, r_s = int(w * sx), int(w * sy), max(2, int(w * sr))
        draw.ellipse([cx_s - r_s, cy_s - r_s, cx_s + r_s, cy_s + r_s], fill=(224, 242, 254, 210))

    # Planète + anneau incliné
    cx, cy = w * 0.5, w * 0.52
    pr = w * 0.24
    ring_layer = Image.new("RGBA", (w, w), (0, 0, 0, 0))
    rdraw = ImageDraw.Draw(ring_layer)
    rx, ry = w * 0.40, w * 0.13
    ring_w = max(6, w // 20)

    # Demi-anneau arrière
    rdraw.arc(
        [cx - rx, cy - ry, cx + rx, cy + ry],
        start=185,
        end=355,
        fill=(129, 140, 248, 220),
        width=ring_w,
    )
    ring_back = ring_layer.rotate(-22, resample=Image.Resampling.BICUBIC, center=(cx, cy))
    img = Image.alpha_composite(img, ring_back)

    # Sphère planétaire dégradée sky -> indigo
    px_arr = np.array(img, dtype=np.float32)
    py_grid, px_grid = np.mgrid[0:w, 0:w].astype(np.float32)
    dx = (px_grid - cx) / pr
    dy = (py_grid - cy) / pr
    r2 = dx * dx + dy * dy
    in_p = r2 <= 1.0
    nz = np.zeros_like(r2)
    nz[in_p] = np.sqrt(np.maximum(0.0, 1.0 - r2[in_p]))
    light = np.clip(-0.45 * dx - 0.45 * dy + 0.78 * nz, 0.08, 1.0)

    p_r = np.clip(32 + 56 * light + 60 * (light ** 3), 0, 255)
    p_g = np.clip(92 + 125 * light + 38 * (light ** 3), 0, 255)
    p_b = np.clip(185 + 68 * light, 0, 255)
    px_arr[in_p, 0] = p_r[in_p]
    px_arr[in_p, 1] = p_g[in_p]
    px_arr[in_p, 2] = p_b[in_p]
    px_arr[in_p, 3] = 255
    img = Image.fromarray(px_arr.astype(np.uint8), mode="RGBA")

    # Demi-anneau avant (cyan lumineux)
    ring_front_layer = Image.new("RGBA", (w, w), (0, 0, 0, 0))
    rfdraw = ImageDraw.Draw(ring_front_layer)
    rfdraw.arc(
        [cx - rx, cy - ry, cx + rx, cy + ry],
        start=5,
        end=175,
        fill=(56, 189, 248, 245),
        width=ring_w,
    )
    ring_front = ring_front_layer.rotate(-22, resample=Image.Resampling.BICUBIC, center=(cx, cy))
    img = Image.alpha_composite(img, ring_front)

    img = img.resize((s, s), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def get_app_logo_image(size: int = 128) -> Image.Image:
    """Retourne le logo de l'application (PIL.Image) pour `page_icon` et l'avatar assistant."""
    return Image.open(io.BytesIO(get_app_logo_png_bytes(size)))


def get_app_logo_data_uri(size: int = 64) -> str:
    """Retourne le logo encodé en data URI base64 pour l'en-tête de la barre latérale."""
    b64 = base64.b64encode(get_app_logo_png_bytes(size)).decode("ascii")
    return f"data:image/png;base64,{b64}"


@st.cache_data(show_spinner=False)
def get_user_avatar_png_bytes(size: int = 128) -> bytes:
    """Génère un avatar utilisateur moderne et soigné (squircle cosmique dégradé + profil lumineux)."""
    s = max(64, int(size))
    w = s * 4  # Supersampling 4x pour des courbes parfaitement lisses

    # 1. Fond squircle dégradé indigo -> bleu nuit -> touche cyan
    yy, xx = np.mgrid[0:w, 0:w].astype(np.float32) / float(w)
    dx_bg = xx - 0.30
    dy_bg = yy - 0.25
    rad_glow = np.exp(-((dx_bg * dx_bg + dy_bg * dy_bg) * 3.8))

    bg = np.zeros((w, w, 4), dtype=np.float32)
    bg[:, :, 0] = np.clip(22 + 34 * (1.0 - xx) + 48 * rad_glow, 0, 255)
    bg[:, :, 1] = np.clip(28 + 38 * yy + 72 * rad_glow, 0, 255)
    bg[:, :, 2] = np.clip(68 + 78 * xx + 96 * rad_glow, 0, 255)
    bg[:, :, 3] = 255.0

    img = Image.fromarray(bg.astype(np.uint8), mode="RGBA")
    pad = int(w * 0.04)
    radius = int(w * 0.28)
    sq_mask = Image.new("L", (w, w), 0)
    ImageDraw.Draw(sq_mask).rounded_rectangle([pad, pad, w - pad, w - pad], radius=radius, fill=255)
    img.putalpha(sq_mask)

    draw = ImageDraw.Draw(img)

    # 2. Subtiles étoiles et halo orbital d'arrière-plan
    halo_layer = Image.new("RGBA", (w, w), (0, 0, 0, 0))
    hdraw = ImageDraw.Draw(halo_layer)
    cx = w * 0.50
    hdraw.arc(
        [w * 0.14, w * 0.14, w * 0.86, w * 0.86],
        start=205,
        end=335,
        fill=(56, 189, 248, 95),
        width=max(4, w // 42),
    )
    for sx, sy, sr in ((0.22, 0.24, 0.018), (0.79, 0.22, 0.022), (0.82, 0.44, 0.013)):
        cx_s, cy_s, r_s = int(w * sx), int(w * sy), max(3, int(w * sr))
        hdraw.ellipse([cx_s - r_s, cy_s - r_s, cx_s + r_s, cy_s + r_s], fill=(224, 242, 254, 195))
    img = Image.alpha_composite(img, halo_layer)

    # 3. Silhouette utilisateur stylisée avec éclairage doux 3D (tête + buste dégradé)
    arr = np.array(img, dtype=np.float32)
    py_g, px_g = np.mgrid[0:w, 0:w].astype(np.float32)

    # Tête sphérique lumineuse
    head_cy = w * 0.375
    head_r = w * 0.165
    h_dx = (px_g - cx) / head_r
    h_dy = (py_g - head_cy) / head_r
    h_r2 = h_dx * h_dx + h_dy * h_dy
    in_head = h_r2 <= 1.0
    h_nz = np.zeros_like(h_r2)
    h_nz[in_head] = np.sqrt(np.maximum(0.0, 1.0 - h_r2[in_head]))
    h_light = np.clip(-0.35 * h_dx - 0.35 * h_dy + 0.82 * h_nz, 0.25, 1.0)

    arr[in_head, 0] = np.clip(178 + 74 * h_light[in_head], 0, 255)
    arr[in_head, 1] = np.clip(208 + 46 * h_light[in_head], 0, 255)
    arr[in_head, 2] = np.clip(242 + 13 * h_light[in_head], 0, 255)
    arr[in_head, 3] = 255.0

    # Épaules / buste arrondi avec dégradé cyan -> indigo clair
    sh_cy = w * 0.86
    sh_rx = w * 0.34
    sh_ry = w * 0.29
    s_dx = (px_g - cx) / sh_rx
    s_dy = (py_g - sh_cy) / sh_ry
    in_sh = (s_dx * s_dx + s_dy * s_dy <= 1.0) & (py_g >= w * 0.56)
    s_grad = np.clip((px_g - (cx - sh_rx)) / (2.0 * sh_rx), 0.0, 1.0)
    s_vgrad = np.clip(1.0 - (py_g - w * 0.57) / (w * 0.38), 0.25, 1.0)

    arr[in_sh, 0] = np.clip((72 + 78 * s_grad[in_sh]) * (0.72 + 0.28 * s_vgrad[in_sh]), 0, 255)
    arr[in_sh, 1] = np.clip((188 - 28 * s_grad[in_sh]) * (0.76 + 0.24 * s_vgrad[in_sh]), 0, 255)
    arr[in_sh, 2] = np.clip((248 - 4 * s_grad[in_sh]) * (0.82 + 0.18 * s_vgrad[in_sh]), 0, 255)
    arr[in_sh, 3] = 255.0

    img = Image.fromarray(arr.astype(np.uint8), mode="RGBA")
    img.putalpha(sq_mask)

    # 4. Bordure nette lumineuse cyan-indigo
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle(
        [pad + 3, pad + 3, w - pad - 3, w - pad - 3],
        radius=radius,
        outline=(56, 189, 248, 190),
        width=max(5, w // 44),
    )

    img = img.resize((s, s), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def get_user_avatar_image(size: int = 128) -> Image.Image:
    """Retourne l'avatar utilisateur (PIL.Image) pour `st.chat_message('user', avatar=...)`."""
    return Image.open(io.BytesIO(get_user_avatar_png_bytes(size)))


def get_user_avatar_data_uri(size: int = 64) -> str:
    """Retourne l'avatar utilisateur encodé en data URI base64."""
    b64 = base64.b64encode(get_user_avatar_png_bytes(size)).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _build_emoji_avatar_data_uri(
    emoji: str,
    grad_start: str,
    grad_end: str,
    ring_color: str,
) -> str:
    """Construit un avatar squircle SVG haute netteté lisible en mode clair comme sombre."""
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="64" height="64">'
        "<defs>"
        f'<linearGradient id="bg" x1="0%" y1="0%" x2="100%" y2="100%">'
        f'<stop offset="0%" stop-color="{grad_start}"/>'
        f'<stop offset="100%" stop-color="{grad_end}"/>'
        "</linearGradient>"
        "</defs>"
        '<rect x="2" y="2" width="60" height="60" rx="16" fill="url(#bg)" '
        f'stroke="{ring_color}" stroke-width="2.2"/>'
        '<circle cx="15" cy="14" r="1.4" fill="#e0f2fe" opacity="0.75"/>'
        '<circle cx="50" cy="15" r="1.8" fill="#e0f2fe" opacity="0.65"/>'
        '<circle cx="51" cy="49" r="1.2" fill="#e0f2fe" opacity="0.55"/>'
        '<text x="32" y="34" text-anchor="middle" dominant-baseline="central" '
        'font-size="31" font-family="Segoe UI Emoji, Apple Color Emoji, Noto Color Emoji, sans-serif">'
        f"{emoji}</text>"
        "</svg>"
    )
    b64 = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{b64}"


USER_AVATAR_PRESETS: tuple[dict[str, str], ...] = (
    {"id": "default", "label_key": "avatar_name_default", "emoji": "", "c1": "", "c2": "", "ring": ""},
    {"id": "astronaut", "label_key": "avatar_name_astronaut", "emoji": "🧑‍🚀", "c1": "#172554", "c2": "#0369a1", "ring": "#38bdf8"},
    {"id": "scientist", "label_key": "avatar_name_scientist", "emoji": "🧑‍🔬", "c1": "#134e4a", "c2": "#0f766e", "ring": "#2dd4bf"},
    {"id": "bowtie", "label_key": "avatar_name_bowtie", "emoji": "🎀", "c1": "#4c0519", "c2": "#be185d", "ring": "#f472b6"},
    {"id": "lightning", "label_key": "avatar_name_lightning", "emoji": "⚡", "c1": "#451a03", "c2": "#b45309", "ring": "#fbbf24"},
    {"id": "butterfly", "label_key": "avatar_name_butterfly", "emoji": "🦋", "c1": "#2e1065", "c2": "#4f46e5", "ring": "#a78bfa"},
    {"id": "rocket", "label_key": "avatar_name_rocket", "emoji": "🚀", "c1": "#0f172a", "c2": "#1d4ed8", "ring": "#60a5fa"},
    {"id": "robot", "label_key": "avatar_name_robot", "emoji": "🤖", "c1": "#1e293b", "c2": "#0e7490", "ring": "#67e8f9"},
    {"id": "moon", "label_key": "avatar_name_moon", "emoji": "🌙", "c1": "#0b1120", "c2": "#312e81", "ring": "#818cf8"},
)


def get_user_avatar_catalog(label_resolver) -> list[dict[str, str]]:
    """Retourne le catalogue complet des avatars personnalisables (id, label, uri)."""
    catalog: list[dict[str, str]] = []
    for preset in USER_AVATAR_PRESETS:
        pid = preset["id"]
        uri = (
            get_user_avatar_data_uri(64)
            if pid == "default"
            else _build_emoji_avatar_data_uri(
                preset["emoji"], preset["c1"], preset["c2"], preset["ring"]
            )
        )
        catalog.append(
            {
                "id": pid,
                "label": str(label_resolver(preset["label_key"])),
                "uri": uri,
            }
        )
    return catalog


def build_cosmic_hero_icons(theme: str, variant: str = "assistant") -> tuple[str, str, str]:
    """Construit les illustrations SVG thématiques (espace, données & IA) harmonisées au thème actif."""
    is_dark = theme == "dark"
    sky = "#38bdf8" if is_dark else "#0284c7"
    sky_light = "#bae6fd" if is_dark else "#38bdf8"
    indigo = "#818cf8" if is_dark else "#4f46e5"
    indigo_deep = "#4f46e5" if is_dark else "#312e81"
    emerald = "#34d399" if is_dark else "#059669"
    orbit_stroke = "#7dd3fc" if is_dark else "#0369a1"

    bg_orbits = (
        '<svg class="assistant-hero-orbits" viewBox="0 0 900 180" preserveAspectRatio="none" '
        'fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
        f'<path d="M-20 155 C150 25, 340 15, 520 78" stroke="{orbit_stroke}" stroke-width="1" stroke-dasharray="4 7"/>'
        f'<path d="M390 165 C570 30, 750 20, 920 120" stroke="{indigo}" stroke-width="1" stroke-dasharray="4 7"/>'
        "</svg>"
    )

    if variant == "explorer":
        # Coin supérieur gauche : télescope spatial observant une exoplanète + faisceau lumineux
        icon_left = (
            '<svg viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
            "<defs>"
            '<linearGradient id="ehTube" x1="12" y1="42" x2="46" y2="20" gradientUnits="userSpaceOnUse">'
            f'<stop offset="0%" stop-color="{indigo_deep}"/>'
            f'<stop offset="55%" stop-color="{sky}"/>'
            f'<stop offset="100%" stop-color="{sky_light}"/>'
            "</linearGradient>"
            '<linearGradient id="ehBeam" x1="40" y1="22" x2="56" y2="12" gradientUnits="userSpaceOnUse">'
            f'<stop offset="0%" stop-color="{sky}" stop-opacity="0.38"/>'
            f'<stop offset="100%" stop-color="{emerald}" stop-opacity="0.04"/>'
            "</linearGradient>"
            "</defs>"
            # Faisceau d'observation vers une exoplanète
            '<path d="M40 21 L56 10 L57 25 L43 27 Z" fill="url(#ehBeam)"/>'
            # Arc orbital d'arrière-plan
            f'<path d="M10 18 A26 26 0 0 1 54 44" stroke="{indigo}" stroke-width="1.1" stroke-dasharray="2.5 3.5" opacity="0.45"/>'
            # Tube du télescope incliné
            '<g transform="rotate(-30 30 33)">'
            '<rect x="13" y="28" width="30" height="10" rx="3.5" fill="url(#ehTube)"/>'
            f'<rect x="40" y="26.5" width="5.5" height="13" rx="2" fill="{sky_light}" stroke="{sky}" stroke-width="1"/>'
            f'<rect x="10" y="30" width="5" height="6" rx="1.5" fill="{indigo}"/>'
            '<line x1="23" y1="28.5" x2="23" y2="37.5" stroke="#ffffff" stroke-width="1.2" opacity="0.45"/>'
            "</g>"
            # Trépied discret
            f'<path d="M29 38 L21 52 M29 38 L37 52 M29 38 L29 53" stroke="{indigo}" stroke-width="2" stroke-linecap="round" opacity="0.85"/>'
            f'<circle cx="29" cy="37" r="3" fill="{sky_light}" stroke="{sky}" stroke-width="1.4"/>'
            # Exoplanète cible & étincelle
            f'<circle cx="51" cy="17" r="5" fill="{emerald}" opacity="0.22" class="ah-pulse-node"/>'
            f'<circle cx="51" cy="17" r="2.8" fill="{emerald}"/>'
            f'<path d="M16 11 L17.3 14.5 L20.8 15.8 L17.3 17.1 L16 20.6 L14.7 17.1 L11.2 15.8 L14.7 14.5 Z" fill="{sky_light}" class="ah-pulse-node"/>'
            "</svg>"
        )
        # Coin supérieur droit : graphique scientifique WebGL / nuage de points orbital
        icon_right = (
            '<svg viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
            "<defs>"
            '<linearGradient id="ehCurve" x1="14" y1="46" x2="52" y2="16" gradientUnits="userSpaceOnUse">'
            f'<stop offset="0%" stop-color="{sky}"/>'
            f'<stop offset="55%" stop-color="{indigo}"/>'
            f'<stop offset="100%" stop-color="{emerald}"/>'
            "</linearGradient>"
            "</defs>"
            # Grille analytique subtile
            f'<path d="M13 14 V50 H51" stroke="{orbit_stroke}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" opacity="0.85"/>'
            f'<path d="M13 38 H50 M13 26 H50 M26 15 V50 M39 15 V50" stroke="{indigo}" stroke-width="0.9" stroke-dasharray="2 3" opacity="0.35"/>'
            # Courbe de tendance des découvertes
            '<path d="M16 45 C23 43, 27 34, 34 31 C40 28, 44 21, 50 16" stroke="url(#ehCurve)" stroke-width="2.2" stroke-linecap="round"/>'
            # Points exoplanètes (nuage de points physique)
            f'<circle cx="21" cy="41" r="2.6" fill="{sky}"/>'
            f'<circle cx="29" cy="35" r="3.2" fill="{indigo}"/>'
            f'<circle cx="35" cy="23" r="2.3" fill="{sky_light}" opacity="0.9"/>'
            f'<circle cx="42" cy="34" r="2.5" fill="{emerald}" opacity="0.9"/>'
            f'<circle cx="50" cy="16" r="5.2" fill="{emerald}" opacity="0.22" class="ah-pulse-node"/>'
            f'<circle cx="50" cy="16" r="2.8" fill="{emerald}"/>'
            # Étoile de repère
            f'<path d="M23 14.5 L24.2 17.5 L27.2 18.7 L24.2 19.9 L23 22.9 L21.8 19.9 L18.8 18.7 L21.8 17.5 Z" fill="{sky_light}" class="ah-pulse-node"/>'
            "</svg>"
        )
        return icon_left, icon_right, bg_orbits

    if variant == "about":
        # Coin supérieur gauche : base de données astronomique + anneau orbital (NASA pscomppars)
        icon_left = (
            '<svg viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
            "<defs>"
            '<linearGradient id="dhDbFill" x1="16" y1="16" x2="48" y2="52" gradientUnits="userSpaceOnUse">'
            f'<stop offset="0%" stop-color="{sky_light}"/>'
            f'<stop offset="50%" stop-color="{sky}"/>'
            f'<stop offset="100%" stop-color="{indigo_deep}"/>'
            "</linearGradient>"
            '<linearGradient id="dhOrbit" x1="8" y1="46" x2="56" y2="18" gradientUnits="userSpaceOnUse">'
            f'<stop offset="0%" stop-color="{indigo}"/>'
            f'<stop offset="60%" stop-color="{sky}"/>'
            f'<stop offset="100%" stop-color="{emerald}"/>'
            "</linearGradient>"
            "</defs>"
            # Orbite entourant la base de données
            f'<ellipse cx="32" cy="34" rx="25" ry="11" transform="rotate(-20 32 34)" stroke="url(#dhOrbit)" stroke-width="1.4" stroke-dasharray="3 3.5" opacity="0.6"/>'
            # Cylindre de données Parquet / Archive
            f'<path d="M18 22 V44 C18 47.5 24.3 50 32 50 C39.7 50 46 47.5 46 44 V22" fill="url(#dhDbFill)" fill-opacity="0.22" stroke="{sky}" stroke-width="1.9"/>'
            f'<ellipse cx="32" cy="22" rx="14" ry="5.5" fill="url(#dhDbFill)" fill-opacity="0.45" stroke="{sky_light}" stroke-width="1.8"/>'
            f'<path d="M18 30 C18 33.2 24.3 35.5 32 35.5 C39.7 35.5 46 33.2 46 30" stroke="{sky}" stroke-width="1.6" opacity="0.9"/>'
            f'<path d="M18 37.5 C18 40.7 24.3 43 32 43 C39.7 43 46 40.7 46 37.5" stroke="{indigo}" stroke-width="1.6" opacity="0.9"/>'
            # Nœud lumineux orbital + étincelle
            f'<circle cx="52" cy="24" r="4.5" fill="{emerald}" opacity="0.22" class="ah-pulse-node"/>'
            f'<circle cx="52" cy="24" r="2.3" fill="{emerald}"/>'
            f'<path d="M14 10 L15.4 13.6 L19 15 L15.4 16.4 L14 20 L12.6 16.4 L9 15 L12.6 13.6 Z" fill="{sky_light}" class="ah-pulse-node"/>'
            "</svg>"
        )
        # Coin supérieur droit : système stellaire / boussole astronomique + métadonnées
        icon_right = (
            '<svg viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
            "<defs>"
            '<linearGradient id="dhSun" x1="24" y1="24" x2="40" y2="40" gradientUnits="userSpaceOnUse">'
            f'<stop offset="0%" stop-color="{sky_light}"/>'
            f'<stop offset="55%" stop-color="{sky}"/>'
            f'<stop offset="100%" stop-color="{indigo}"/>'
            "</linearGradient>"
            "</defs>"
            # Orbites concentriques du système planétaire
            f'<circle cx="32" cy="32" r="22" stroke="{indigo}" stroke-width="1.2" stroke-dasharray="3 3.5" opacity="0.55"/>'
            f'<circle cx="32" cy="32" r="14" stroke="{sky}" stroke-width="1.5" opacity="0.75"/>'
            # Axes de mesure scientifiques discrets
            f'<path d="M32 7 V13 M32 51 V57 M7 32 H13 M51 32 H57" stroke="{orbit_stroke}" stroke-width="1.3" stroke-linecap="round" opacity="0.5"/>'
            # Étoile hôte centrale
            f'<circle cx="32" cy="32" r="8.2" fill="{sky}" opacity="0.18" class="ah-pulse-node"/>'
            '<circle cx="32" cy="32" r="5.8" fill="url(#dhSun)"/>'
            # Planètes en orbite
            f'<circle cx="46" cy="32" r="3" fill="{sky_light}" stroke="{sky}" stroke-width="1.3"/>'
            f'<circle cx="20" cy="14" r="3.4" fill="{indigo}"/>'
            f'<circle cx="48" cy="47" r="4.8" fill="{emerald}" opacity="0.22" class="ah-pulse-node"/>'
            f'<circle cx="48" cy="47" r="2.6" fill="{emerald}"/>'
            # Étoile de précision
            f'<path d="M50 11 L51.4 14.6 L55 16 L51.4 17.4 L50 21 L48.6 17.4 L45 16 L48.6 14.6 Z" fill="{sky_light}" class="ah-pulse-node"/>'
            "</svg>"
        )
        return icon_left, icon_right, bg_orbits

    # Variante par défaut ("assistant") : exoplanète à anneau + constellation neuronale IA
    icon_left = (
        '<svg viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
        "<defs>"
        '<linearGradient id="ahPlanetSphere" x1="18" y1="20" x2="46" y2="48" gradientUnits="userSpaceOnUse">'
        f'<stop offset="0%" stop-color="{sky_light}"/>'
        f'<stop offset="48%" stop-color="{sky}"/>'
        f'<stop offset="100%" stop-color="{indigo_deep}"/>'
        "</linearGradient>"
        '<linearGradient id="ahOrbitRing" x1="8" y1="42" x2="56" y2="22" gradientUnits="userSpaceOnUse">'
        f'<stop offset="0%" stop-color="{indigo}"/>'
        f'<stop offset="55%" stop-color="{sky}"/>'
        f'<stop offset="100%" stop-color="{emerald}"/>'
        "</linearGradient>"
        "</defs>"
        f'<ellipse cx="32" cy="34" rx="25" ry="12" transform="rotate(-24 32 34)" stroke="{indigo}" stroke-width="1" stroke-dasharray="2.5 3.5" opacity="0.45"/>'
        f'<path d="M12.2 42.8 C7.8 36.2 14.5 27.6 27.4 23.2 C39.8 19.0 51.6 20.4 53.8 26.2" stroke="url(#ahOrbitRing)" stroke-width="2.1" stroke-linecap="round" opacity="0.65"/>'
        '<circle cx="32" cy="34" r="13.5" fill="url(#ahPlanetSphere)"/>'
        f'<path d="M24 27.5 C26.6 24.4 31.2 23.2 35.4 24.2" stroke="#ffffff" stroke-width="1.6" stroke-linecap="round" opacity="0.55"/>'
        f'<path d="M53.8 26.2 C56.2 32.0 47.6 40.2 35.0 44.4 C23.2 48.3 14.6 46.8 12.2 42.8" stroke="url(#ahOrbitRing)" stroke-width="2.4" stroke-linecap="round"/>'
        f'<circle cx="51.5" cy="24.5" r="4.6" fill="{emerald}" opacity="0.22" class="ah-pulse-node"/>'
        f'<circle cx="51.5" cy="24.5" r="2.4" fill="{emerald}"/>'
        f'<path d="M15 9.5 L16.6 13.9 L21 15.5 L16.6 17.1 L15 21.5 L13.4 17.1 L9 15.5 L13.4 13.9 Z" fill="{sky_light}" class="ah-pulse-node"/>'
        f'<circle cx="48" cy="49" r="1.4" fill="{sky_light}" opacity="0.75"/>'
        "</svg>"
    )

    icon_right = (
        '<svg viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
        "<defs>"
        '<linearGradient id="ahConstLine" x1="12" y1="46" x2="52" y2="14" gradientUnits="userSpaceOnUse">'
        f'<stop offset="0%" stop-color="{sky}"/>'
        f'<stop offset="55%" stop-color="{indigo}"/>'
        f'<stop offset="100%" stop-color="{emerald}"/>'
        "</linearGradient>"
        "</defs>"
        f'<path d="M12 24 A24 24 0 0 1 48 50" stroke="{indigo}" stroke-width="1.1" stroke-dasharray="2.5 3.5" opacity="0.45"/>'
        f'<path d="M15 44 L26 28 L40 35 L48 18" stroke="url(#ahConstLine)" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>'
        f'<path d="M26 28 L34 48 L40 35" stroke="{indigo}" stroke-width="1.35" stroke-linecap="round" stroke-linejoin="round" opacity="0.75"/>'
        f'<path d="M15 44 L34 48" stroke="{sky}" stroke-width="1.1" stroke-dasharray="2 3" opacity="0.55"/>'
        f'<circle cx="15" cy="44" r="3" fill="{sky}"/>'
        f'<circle cx="26" cy="28" r="5.5" fill="{sky}" opacity="0.18" class="ah-pulse-node"/>'
        f'<circle cx="26" cy="28" r="3.2" fill="{sky_light}" stroke="{sky}" stroke-width="1.4"/>'
        f'<circle cx="40" cy="35" r="3.2" fill="{indigo}"/>'
        f'<circle cx="34" cy="48" r="2.7" fill="{emerald}"/>'
        f'<path d="M48 10.5 L49.9 15.6 L55 17.5 L49.9 19.4 L48 24.5 L46.1 19.4 L41 17.5 L46.1 15.6 Z" fill="{sky_light}" class="ah-pulse-node"/>'
        f'<path d="M19.5 14.2 A5.2 5.2 0 1 0 24.8 19.8 A4.1 4.1 0 1 1 19.5 14.2 Z" fill="{indigo}" opacity="0.85"/>'
        "</svg>"
    )
    return icon_left, icon_right, bg_orbits


def render_cosmic_hero_html(
    title: str,
    subtitle: str,
    theme: str,
    variant: str = "assistant",
    badges_html: str = "",
    subtitle_heading: str = "",
) -> str:
    """Retourne le bloc HTML d'un en-tête cosmique moderne avec icônes d'angle et micro-étoiles."""
    import html as _html  # noqa: PLC0415

    icon_left_svg, icon_right_svg, bg_orbits_svg = build_cosmic_hero_icons(theme, variant=variant)
    subhead_block = (
        f'\n  <div class="assistant-hero-subhead">{_html.escape(subtitle_heading)}</div>'
        if subtitle_heading
        else ""
    )
    badges_block = f'\n  <div class="sci-badges">{badges_html}</div>' if badges_html else ""
    return f"""
<div class="sci-hero hero-centered assistant-hero">
  {bg_orbits_svg}
  <div class="assistant-hero-stars" aria-hidden="true">
  <span class="assistant-hero-star s1"></span>
  <span class="assistant-hero-star s2"></span>
  <span class="assistant-hero-star s3"></span>
  <span class="assistant-hero-star s4"></span>
  <span class="assistant-hero-star s5"></span>
  <span class="assistant-hero-star s6"></span>
  </div>
  <div class="assistant-hero-icon assistant-hero-icon-left" aria-hidden="true">{icon_left_svg}</div>
  <div class="assistant-hero-icon assistant-hero-icon-right" aria-hidden="true">{icon_right_svg}</div>
  <div class="assistant-hero-content">
  <h1>{_html.escape(title)}</h1>
  <div class="assistant-hero-divider" aria-hidden="true"></div>{subhead_block}
  <p style="margin-bottom: 0;">{_html.escape(subtitle)}</p>{badges_block}
  </div>
</div>
"""


def render_metric_card_html(
    label: str,
    value: str,
    tooltip: str,
    delta: str | None = None,
    aria_label: str | None = None,
) -> str:
    """Retourne une carte KPI fidèle à `st.metric` enrichie d'une icône `?` interactive."""
    import html as _html  # noqa: PLC0415

    lbl_esc = _html.escape(str(label))
    val_esc = _html.escape(str(value))
    tip_esc = _html.escape(str(tooltip), quote=True)
    aria_esc = _html.escape(str(aria_label or label), quote=True)
    delta_html = f'\n  <div class="exo-kpi-delta">{_html.escape(str(delta))}</div>' if delta else ""
    return (
        '<div class="exo-kpi-card">\n'
        f'  <div class="exo-kpi-label">{lbl_esc}</div>\n'
        '  <div class="exo-kpi-value-row">\n'
        f'    <span class="exo-kpi-value">{val_esc}</span>\n'
        f'    <button type="button" class="exo-kpi-help-btn" data-kpi-title="{lbl_esc}" '
        f'data-kpi-tip="{tip_esc}" aria-label="{aria_esc}" '
        'aria-describedby="exo-kpi-tooltip" aria-expanded="false">?</button>\n'
        "  </div>"
        f"{delta_html}\n"
        "</div>"
    )


def build_kpi_tooltip_script() -> str:
    """Script autonome montant l'infobulle flottante globale des KPI (survol, clic/tactile, clavier)."""
    return """
<!DOCTYPE html>
<html>
<head><meta charset="utf-8" /></head>
<body style="margin:0;padding:0;overflow:hidden;">
<script>
(function() {
  const win = window.parent;
  const doc = win && win.document;
  if (!win || !doc) return;

  if (typeof win.__exoKpiTipCleanup === "function") {
    try { win.__exoKpiTipCleanup(); } catch (e) {}
  }

  let tip = doc.getElementById("exo-kpi-tooltip");
  if (!tip) {
    tip = doc.createElement("div");
    tip.id = "exo-kpi-tooltip";
    tip.setAttribute("role", "tooltip");
    tip.innerHTML =
      '<div class="exo-kpi-tooltip-title"></div>' +
      '<p class="exo-kpi-tooltip-body"></p>' +
      '<span class="exo-kpi-tooltip-arrow" aria-hidden="true"></span>';
    doc.body.appendChild(tip);
  }

  const titleEl = tip.querySelector(".exo-kpi-tooltip-title");
  const bodyEl = tip.querySelector(".exo-kpi-tooltip-body");

  let activeBtn = null;
  let pinned = false;
  let hideTimer = null;

  function clearHideTimer() {
    if (hideTimer) {
      win.clearTimeout(hideTimer);
      hideTimer = null;
    }
  }

  function positionTip(btn) {
    if (!btn || !doc.body.contains(btn)) return;
    const rect = btn.getBoundingClientRect();
    const margin = 12;
    const gap = 10;
    const vw = win.innerWidth || doc.documentElement.clientWidth || 1024;
    const vh = win.innerHeight || doc.documentElement.clientHeight || 768;

    tip.style.left = "0px";
    tip.style.top = "0px";
    const tipRect = tip.getBoundingClientRect();
    const tipW = tipRect.width || 240;
    const tipH = tipRect.height || 72;

    const btnCenterX = rect.left + rect.width / 2;
    let left = btnCenterX - tipW / 2;
    if (left < margin) left = margin;
    if (left + tipW > vw - margin) left = Math.max(margin, vw - margin - tipW);

    let placement = "top";
    let top = rect.top - tipH - gap;
    if (top < margin && rect.bottom + gap + tipH <= vh - margin) {
      placement = "bottom";
      top = rect.bottom + gap;
    } else if (top < margin) {
      placement = "bottom";
      top = Math.min(vh - margin - tipH, rect.bottom + gap);
    }

    const arrowX = Math.max(14, Math.min(tipW - 14, btnCenterX - left));
    tip.setAttribute("data-placement", placement);
    tip.style.setProperty("--arrow-x", arrowX + "px");
    tip.style.left = Math.round(left) + "px";
    tip.style.top = Math.round(top) + "px";
  }

  function showTip(btn, shouldPin) {
    if (!btn) return;
    clearHideTimer();
    if (activeBtn && activeBtn !== btn) {
      activeBtn.setAttribute("aria-expanded", "false");
    }
    activeBtn = btn;
    if (shouldPin) pinned = true;
    const titleTxt = btn.getAttribute("data-kpi-title") || "";
    const tipTxt = btn.getAttribute("data-kpi-tip") || "";
    if (titleEl) titleEl.textContent = titleTxt;
    if (bodyEl) bodyEl.textContent = tipTxt;
    btn.setAttribute("aria-expanded", "true");
    positionTip(btn);
    tip.classList.add("is-visible");
    win.requestAnimationFrame(function() {
      if (activeBtn === btn) positionTip(btn);
    });
  }

  function hideTip(immediate) {
    clearHideTimer();
    const doHide = function() {
      tip.classList.remove("is-visible");
      if (activeBtn) {
        activeBtn.setAttribute("aria-expanded", "false");
        activeBtn = null;
      }
      pinned = false;
    };
    if (immediate) doHide();
    else hideTimer = win.setTimeout(doHide, 130);
  }

  function findBtn(target) {
    return target && target.closest ? target.closest(".exo-kpi-help-btn") : null;
  }

  function onMouseOver(e) {
    const btn = findBtn(e.target);
    if (btn && !pinned) {
      showTip(btn, false);
    } else if (tip.contains(e.target)) {
      clearHideTimer();
    }
  }

  function onMouseOut(e) {
    if (pinned) return;
    const btn = findBtn(e.target);
    const toEl = e.relatedTarget;
    if ((btn || tip.contains(e.target)) && (!toEl || (!tip.contains(toEl) && !findBtn(toEl)))) {
      hideTip(false);
    }
  }

  function onClick(e) {
    const btn = findBtn(e.target);
    if (btn) {
      e.preventDefault();
      e.stopPropagation();
      if (activeBtn === btn && pinned && tip.classList.contains("is-visible")) {
        hideTip(true);
      } else {
        pinned = true;
        showTip(btn, true);
      }
      return;
    }
    if (!tip.contains(e.target) && tip.classList.contains("is-visible")) {
      hideTip(true);
    }
  }

  function onFocusIn(e) {
    const btn = findBtn(e.target);
    if (btn) showTip(btn, false);
  }

  function onFocusOut(e) {
    if (pinned) return;
    const btn = findBtn(e.target);
    if (btn && (!e.relatedTarget || !tip.contains(e.relatedTarget))) {
      hideTip(false);
    }
  }

  function onKeyDown(e) {
    if (e.key === "Escape" && tip.classList.contains("is-visible")) {
      const prev = activeBtn;
      hideTip(true);
      if (prev && typeof prev.focus === "function") prev.focus();
    }
  }

  function onScrollOrResize() {
    if (activeBtn && tip.classList.contains("is-visible")) {
      if (!doc.body.contains(activeBtn)) {
        hideTip(true);
      } else {
        positionTip(activeBtn);
      }
    }
  }

  doc.addEventListener("mouseover", onMouseOver, true);
  doc.addEventListener("mouseout", onMouseOut, true);
  doc.addEventListener("click", onClick, true);
  doc.addEventListener("focusin", onFocusIn, true);
  doc.addEventListener("focusout", onFocusOut, true);
  doc.addEventListener("keydown", onKeyDown, true);
  win.addEventListener("resize", onScrollOrResize, true);
  win.addEventListener("scroll", onScrollOrResize, true);

  win.__exoKpiTipCleanup = function() {
    clearHideTimer();
    doc.removeEventListener("mouseover", onMouseOver, true);
    doc.removeEventListener("mouseout", onMouseOut, true);
    doc.removeEventListener("click", onClick, true);
    doc.removeEventListener("focusin", onFocusIn, true);
    doc.removeEventListener("focusout", onFocusOut, true);
    doc.removeEventListener("keydown", onKeyDown, true);
    win.removeEventListener("resize", onScrollOrResize, true);
    win.removeEventListener("scroll", onScrollOrResize, true);
  };
})();
</script>
</body>
</html>
"""


_AI_WAIT_DEFAULT_STEPS: tuple[dict[str, Any], ...] = (
    {
        "badge": "Étape 1/3",
        "stage": 0,
        "label": "Mémoire vérifiée",
        "sep": "·",
        "detail": "Routage structuré",
        "tag": "Pydantic",
    },
    {
        "badge": "Étape 2/3",
        "stage": 1,
        "label": "Branche documentation",
        "sep": "→",
        "detail": "outil MCP chercher_documentation",
        "tag": "RAG ChromaDB",
    },
    {
        "badge": "Étape 3/3",
        "stage": 2,
        "label": "Réponse obtenue via MCP",
        "sep": "·",
        "detail": "Mise en forme finale",
        "tag": "LangGraph",
    },
)

_AI_WAIT_TECH_TERMS_RE_STR = (
    r"\b(?:RAG\s+ChromaDB|ChromaDB\s+RAG|chercher_documentation|resumer_dataset|"
    r"filtrer_et_compter|statistiques|pscomppars|Pydantic|ChromaDB|LangGraph|"
    r"Plotly|ReAct|MCP|RAG|JSON|HTML|CoT|SQL|API|LLM|WebGL|DOM|CSS|JS)\b"
)


def _render_inline_tech_html(text: str) -> str:
    """Échappe le texte et entoure les termes techniques de `<code class="ai-wait-tag">`."""
    import html as _html  # noqa: PLC0415
    import re as _re  # noqa: PLC0415

    if not text:
        return ""
    pattern = _re.compile(_AI_WAIT_TECH_TERMS_RE_STR, _re.IGNORECASE)
    parts: list[str] = []
    pos = 0
    for match in pattern.finditer(text):
        if match.start() > pos:
            chunk = text[pos : match.start()]
            parts.append(f'<span class="ai-wait-detail">{_html.escape(chunk)}</span>')
        parts.append(f'<code class="ai-wait-tag">{_html.escape(match.group(0))}</code>')
        pos = match.end()
    if pos < len(text):
        parts.append(f'<span class="ai-wait-detail">{_html.escape(text[pos:])}</span>')
    return "".join(parts)


def _parse_waiting_step(step_text: str) -> tuple[int, int, dict[str, Any]]:
    """Extrait l'indice d'étape, le total et {badge, stage, label, sep, detail, tag} depuis un message backend."""
    import re as _re  # noqa: PLC0415

    raw = (step_text or "").strip()
    idx = 0
    total = 3
    badge = ""

    prefix_re = _re.compile(
        r"^((?:Étape|Etape|Step|Paso|Schritt|Fase|படி)\s*)?(\d+)\s*/\s*(\d+)\s*(?:[:：\-—]\s*|\s+)",
        _re.IGNORECASE,
    )
    m_prefix = prefix_re.match(raw)
    if m_prefix:
        word = (m_prefix.group(1) or "Étape ").strip()
        num = int(m_prefix.group(2))
        total = max(1, int(m_prefix.group(3)))
        idx = max(0, min(total - 1, num - 1))
        badge = f"{word} {num}/{total}"
        raw = raw[m_prefix.end():].strip()

    cleaned = _re.sub(r"(?:\.{3}|…)\s*$", "", raw).strip()

    tech_re = _re.compile(_AI_WAIT_TECH_TERMS_RE_STR, _re.IGNORECASE)
    tag = ""
    m_paren = _re.search(r"\s*\(([^()]{1,40})\)\s*$", cleaned)
    if m_paren and tech_re.search(m_paren.group(1)):
        tag = m_paren.group(1).strip()
        cleaned = cleaned[: m_paren.start()].strip()

    label = cleaned
    detail = ""
    chosen_sep = ""
    for sep in (" · ", " → ", " — "):
        if sep in cleaned:
            left, right = cleaned.split(sep, 1)
            label = left.strip()
            detail = right.strip()
            chosen_sep = sep.strip()
            break

    if not tag and not detail:
        m_tech = tech_re.search(cleaned)
        if m_tech and m_tech.group(0) not in label:
            tag = m_tech.group(0)

    stage = idx if total == 3 else min(2, round((idx * 2) / max(1, total - 1)))
    if not badge:
        badge = f"Étape {idx + 1}/{total}"

    return idx, total, {
        "badge": badge,
        "stage": stage,
        "label": label,
        "sep": chosen_sep,
        "detail": detail,
        "tag": tag,
    }


def _parse_waiting_title(title: str) -> tuple[str, list[str]]:
    """Extrait le titre de base et les 3 pastilles du pipeline (`routage`, `MCP`, `synthèse`)."""
    import re as _re  # noqa: PLC0415

    raw = (title or "").strip() or "Analyse en cours (routage → MCP → synthèse)"
    cleaned = _re.sub(r"(?:\.{3}|…)\s*$", "", raw).strip()
    m = _re.match(r"^(.*?)\s*\(([^()]*→[^()]*)\)\s*$", cleaned)
    if m:
        base = m.group(1).strip() or "Analyse en cours"
        pills = [p.strip() for p in m.group(2).split("→") if p.strip()]
        if len(pills) == 3:
            return base, pills
    return cleaned or "Analyse en cours", ["routage", "MCP", "synthèse"]


def render_waiting_animation_html(
    title: str = "Analyse en cours (routage → MCP → synthèse)...",
    step_text: str = "",
    wait_badge_html: str = "",
    *,
    steps: list[dict[str, Any]] | None = None,
    step_index: int | None = None,
) -> str:
    """Retourne le bloc HTML compact (sans ligne vide ni indentation CommonMark) de la carte `.ai-wait`."""
    import html as _html  # noqa: PLC0415
    import json as _json  # noqa: PLC0415
    import uuid as _uuid  # noqa: PLC0415

    base_title, pipeline_labels = _parse_waiting_title(title)
    if steps:
        steps_list = [
            {
                "badge": str(item.get("badge") or f"Étape {i + 1}/{len(steps)}").strip(),
                "stage": int(item["stage"]) if "stage" in item else min(2, i),
                "label": str(item.get("label", "")).strip(),
                "sep": str(item.get("sep", "·" if item.get("detail") else "")).strip(),
                "detail": str(item.get("detail", "")).strip(),
                "tag": str(item.get("tag", "")).strip(),
            }
            for i, item in enumerate(steps)
        ]
        total = max(1, len(steps_list))
        active_idx = max(0, min(total - 1, int(step_index or 0)))
    else:
        parsed_idx, parsed_total, parsed_step = _parse_waiting_step(step_text)
        total = max(3, parsed_total)
        steps_list = [
            dict(_AI_WAIT_DEFAULT_STEPS[i])
            if i < len(_AI_WAIT_DEFAULT_STEPS)
            else {"badge": f"Étape {i + 1}/{total}", "stage": min(2, i), "label": "", "sep": "", "detail": "", "tag": ""}
            for i in range(total)
        ]
        active_idx = max(0, min(total - 1, parsed_idx if step_index is None else int(step_index)))
        steps_list[active_idx] = parsed_step

    current = steps_list[active_idx]
    active_seg = int(current.get("stage", active_idx if total == 3 else min(2, round((active_idx * 2) / max(1, total - 1)))))
    active_seg = max(0, min(2, active_seg))

    pipe_parts: list[str] = ['<span class="ai-wait-pipe-paren" aria-hidden="true">(</span>']
    for p_idx, p_lbl in enumerate(pipeline_labels):
        if p_idx > 0:
            pipe_parts.append('<span class="ai-wait-pipe-arrow" aria-hidden="true">→</span>')
        if p_idx < active_seg:
            p_cls = "is-done"
            p_txt = f"✓ {p_lbl}"
        elif p_idx == active_seg:
            p_cls = "is-active"
            p_txt = p_lbl
        else:
            p_cls = "is-upcoming"
            p_txt = p_lbl
        pipe_parts.append(f'<span class="ai-wait-pill {p_cls}">{_html.escape(p_txt)}</span>')
    pipe_parts.append('<span class="ai-wait-pipe-paren" aria-hidden="true">)</span>')

    seg_parts: list[str] = []
    for seg_i in range(3):
        seg_state = "is-done" if seg_i < active_seg else ("is-active" if seg_i == active_seg else "is-upcoming")
        seg_parts.append(f'<span class="ai-wait-seg {seg_state}"></span>')

    step_parts: list[str] = []
    if current.get("badge"):
        step_parts.append(f'<span class="ai-wait-step-pill">{_html.escape(str(current["badge"]))}</span>')
    if current["label"]:
        step_parts.append(f'<strong class="ai-wait-label">{_html.escape(current["label"])}</strong>')
    if current["detail"]:
        if current["label"]:
            sep_txt = current.get("sep") or "·"
            step_parts.append(f'<span class="ai-wait-sep" aria-hidden="true">{_html.escape(sep_txt)}</span>')
        step_parts.append(_render_inline_tech_html(current["detail"]))
    if current["tag"]:
        step_parts.append(f'<code class="ai-wait-tag">{_html.escape(current["tag"])}</code>')

    badge_inline = " ".join(wait_badge_html.split()) if wait_badge_html else ""
    counter_txt = f"{active_idx + 1}/{total}"
    steps_attr = _html.escape(_json.dumps(steps_list, ensure_ascii=False), quote=True)
    pills_attr = _html.escape(_json.dumps(pipeline_labels, ensure_ascii=False), quote=True)
    title_attr = _html.escape(base_title, quote=True)
    step_key = _html.escape(
        f'{active_idx}:{total}:{current.get("badge","")}:{current["label"]}:{current["detail"]}:{current["tag"]}',
        quote=True,
    )

    grad_id = f"ai-wait-grad-{_uuid.uuid4().hex[:8]}"
    logo_svg = (
        '<svg class="ai-wait-logo ai-wait-orbit" viewBox="0 0 28 28" width="26" height="26" '
        'aria-hidden="true" focusable="false">'
        f'<defs><linearGradient id="{grad_id}" x1="0%" y1="0%" x2="100%" y2="100%">'
        '<stop offset="0%" class="ai-wait-grad-start"></stop>'
        '<stop offset="62%" class="ai-wait-grad-mid"></stop>'
        '<stop offset="100%" class="ai-wait-grad-end"></stop>'
        "</linearGradient></defs>"
        f'<circle class="ai-wait-ring" cx="14" cy="14" r="11" stroke="url(#{grad_id})"></circle>'
        '<g class="ai-wait-dot-orbit ai-wait-dot-orbit-1"><circle class="ai-wait-dot-1" cx="14" cy="3" r="1.45"></circle></g>'
        '<g class="ai-wait-dot-orbit ai-wait-dot-orbit-2"><circle class="ai-wait-dot-2" cx="14" cy="3" r="1.25"></circle></g>'
        '<g class="ai-wait-dot-orbit ai-wait-dot-orbit-3"><circle class="ai-wait-dot-3" cx="14" cy="3" r="1.05"></circle></g>'
        '<path class="ai-wait-spark" d="M14 8 C14.6 11.8 16.2 13.4 20 14 C16.2 14.6 14.6 16.2 14 20 C13.4 16.2 11.8 14.6 8 14 C11.8 13.4 13.4 11.8 14 8 Z"></path>'
        "</svg>"
    )

    return "".join(
        [
            f'<div class="ai-wait ai-wait-card" role="status" aria-live="polite" '
            f'data-ai-wait="1" data-title="{title_attr}" data-pills="{pills_attr}" '
            f'data-step-index="{active_idx}" data-step-key="{step_key}" data-steps="{steps_attr}">',
            '<div class="ai-wait-header">',
            logo_svg,
            '<span class="ai-wait-title">',
            f'<span class="ai-wait-title-text">{_html.escape(base_title)}</span>',
            f'<span class="ai-wait-pipeline">{"".join(pipe_parts)}</span>',
            '<span class="ai-wait-ellipsis" aria-hidden="true"><span>.</span><span>.</span><span>.</span></span>',
            "</span>",
            '<div class="ai-wait-header-right">',
            badge_inline,
            f'<span class="ai-wait-counter">{_html.escape(counter_txt)}</span>',
            "</div>",
            "</div>",
            f'<div class="ai-wait-step">{"".join(step_parts)}</div>',
            f'<div class="ai-wait-segments" aria-hidden="true">{"".join(seg_parts)}</div>',
            '<div class="ai-wait-wave" aria-hidden="true"><div class="ai-wait-wave-bar"></div></div>',
            "</div>",
        ]
    )


def build_ai_wait_script() -> str:
    """Script JS vanilla construisant et mettant à jour `.ai-wait` via le DOM (`createElement`, `textContent`) sans `innerHTML`."""
    return """<!DOCTYPE html>
<html>
<head><meta charset="utf-8" /></head>
<body style="margin:0;padding:0;overflow:hidden;">
<script>
(function() {
  const win = window.parent;
  const doc = win && win.document;
  if (!win || !doc) return;

  if (typeof win.__exoAiWaitCleanup === "function") {
    try { win.__exoAiWaitCleanup(); } catch (e) {}
  }

  const DEFAULT_PILLS = ["routage", "MCP", "synthèse"];
  const DEFAULT_STEPS = [
    { badge: "Étape 1/3", stage: 0, label: "Vérification de la mémoire et analyse de la demande par le routeur", sep: "", detail: "", tag: "" },
    { badge: "Étape 1/3", stage: 0, label: "Mémoire vérifiée", sep: "·", detail: "Routage structuré", tag: "Pydantic" },
    { badge: "Étape 2/3", stage: 1, label: "Branche documentation", sep: "→", detail: "outil MCP chercher_documentation", tag: "RAG ChromaDB" }
  ];

  const TECH_RE = /\\b(RAG\\s+ChromaDB|ChromaDB\\s+RAG|chercher_documentation|resumer_dataset|filtrer_et_compter|statistiques|pscomppars|Pydantic|ChromaDB|LangGraph|Plotly|ReAct|MCP|RAG|JSON|HTML|CoT|SQL|API|LLM|WebGL|DOM|CSS|JS)\\b/gi;
  const SVG_NS = "http://www.w3.org/2000/svg";
  let gradSeq = 0;

  function createLogoSvg() {
    gradSeq += 1;
    const gradId = "ai-wait-dom-grad-" + gradSeq;

    const svg = doc.createElementNS(SVG_NS, "svg");
    svg.setAttribute("class", "ai-wait-logo ai-wait-orbit");
    svg.setAttribute("viewBox", "0 0 28 28");
    svg.setAttribute("width", "26");
    svg.setAttribute("height", "26");
    svg.setAttribute("aria-hidden", "true");
    svg.setAttribute("focusable", "false");

    const defs = doc.createElementNS(SVG_NS, "defs");
    const grad = doc.createElementNS(SVG_NS, "linearGradient");
    grad.setAttribute("id", gradId);
    grad.setAttribute("x1", "0%");
    grad.setAttribute("y1", "0%");
    grad.setAttribute("x2", "100%");
    grad.setAttribute("y2", "100%");

    const stops = [
      { offset: "0%", cls: "ai-wait-grad-start" },
      { offset: "62%", cls: "ai-wait-grad-mid" },
      { offset: "100%", cls: "ai-wait-grad-end" }
    ];
    for (let k = 0; k < stops.length; k += 1) {
      const stop = doc.createElementNS(SVG_NS, "stop");
      stop.setAttribute("offset", stops[k].offset);
      stop.setAttribute("class", stops[k].cls);
      grad.appendChild(stop);
    }
    defs.appendChild(grad);
    svg.appendChild(defs);

    const ring = doc.createElementNS(SVG_NS, "circle");
    ring.setAttribute("class", "ai-wait-ring");
    ring.setAttribute("cx", "14");
    ring.setAttribute("cy", "14");
    ring.setAttribute("r", "11");
    ring.setAttribute("stroke", "url(#" + gradId + ")");
    svg.appendChild(ring);

    const dots = [
      { orbitCls: "ai-wait-dot-orbit ai-wait-dot-orbit-1", dotCls: "ai-wait-dot-1", r: "1.45" },
      { orbitCls: "ai-wait-dot-orbit ai-wait-dot-orbit-2", dotCls: "ai-wait-dot-2", r: "1.25" },
      { orbitCls: "ai-wait-dot-orbit ai-wait-dot-orbit-3", dotCls: "ai-wait-dot-3", r: "1.05" }
    ];
    for (let d = 0; d < dots.length; d += 1) {
      const g = doc.createElementNS(SVG_NS, "g");
      g.setAttribute("class", dots[d].orbitCls);
      const c = doc.createElementNS(SVG_NS, "circle");
      c.setAttribute("class", dots[d].dotCls);
      c.setAttribute("cx", "14");
      c.setAttribute("cy", "3");
      c.setAttribute("r", dots[d].r);
      g.appendChild(c);
      svg.appendChild(g);
    }

    const spark = doc.createElementNS(SVG_NS, "path");
    spark.setAttribute("class", "ai-wait-spark");
    spark.setAttribute(
      "d",
      "M14 8 C14.6 11.8 16.2 13.4 20 14 C16.2 14.6 14.6 16.2 14 20 C13.4 16.2 11.8 14.6 8 14 C11.8 13.4 13.4 11.8 14 8 Z"
    );
    svg.appendChild(spark);

    return svg;
  }

  function appendDetailWithTechCodes(nodes, text) {
    if (!text) return;
    TECH_RE.lastIndex = 0;
    let pos = 0;
    let match;
    while ((match = TECH_RE.exec(text)) !== null) {
      if (match.index > pos) {
        const span = doc.createElement("span");
        span.className = "ai-wait-detail";
        span.textContent = text.slice(pos, match.index);
        nodes.push(span);
      }
      const codeEl = doc.createElement("code");
      codeEl.className = "ai-wait-tag";
      codeEl.textContent = match[0];
      nodes.push(codeEl);
      pos = match.index + match[0].length;
    }
    if (pos < text.length) {
      const tail = doc.createElement("span");
      tail.className = "ai-wait-detail";
      tail.textContent = text.slice(pos);
      nodes.push(tail);
    }
  }

  let isMutating = false;

  function parseJsonAttr(card, attrName, fallback) {
    const raw = card.getAttribute(attrName);
    if (!raw) return fallback.slice();
    try {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed) && parsed.length > 0) return parsed;
    } catch (e) {}
    return fallback.slice();
  }

  function parseSteps(card) {
    const rawList = parseJsonAttr(card, "data-steps", DEFAULT_STEPS);
    return rawList.map(function(item, i) {
      return {
        badge: item && item.badge ? String(item.badge) : ("Étape " + (i + 1) + "/" + rawList.length),
        stage: item && Number.isFinite(Number(item.stage)) ? Number(item.stage) : Math.min(2, i),
        label: item && item.label != null ? String(item.label) : "",
        sep: item && item.sep != null ? String(item.sep) : "·",
        detail: item && item.detail != null ? String(item.detail) : "",
        tag: item && item.tag != null ? String(item.tag) : ""
      };
    });
  }

  function mountWaitCard(card) {
    if (!card || card.nodeType !== 1) return;
    const stepKey = card.getAttribute("data-step-key") || "";
    if (card.dataset.aiWaitHydrated === stepKey && typeof card.render === "function") {
      return;
    }

    const STEPS = parseSteps(card);
    const PILLS = parseJsonAttr(card, "data-pills", DEFAULT_PILLS).map(String);
    const rawIdx = parseInt(card.getAttribute("data-step-index") || "0", 10);
    const initialIdx = Number.isFinite(rawIdx) ? rawIdx : 0;
    const titleText = (card.getAttribute("data-title") || "").trim() || "Analyse en cours";
    const container = card.closest('[data-testid="stMarkdownContainer"]') || card.parentElement;
    const prevKey = container && container.dataset ? (container.dataset.aiWaitLastKey || "") : "";
    const shouldAnimate = Boolean(stepKey && stepKey !== prevKey);
    const preservedBadge = card.querySelector(".chat-wait-badge");

    let headerEl = null;
    let pillEls = [];
    let counterEl = null;
    let stepEl = null;
    let segEls = [];
    let waveEl = null;

    function buildStructure() {
      card.setAttribute("role", "status");
      card.setAttribute("aria-live", "polite");

      headerEl = doc.createElement("div");
      headerEl.className = "ai-wait-header";

      const logoEl = createLogoSvg();

      const titleWrap = doc.createElement("span");
      titleWrap.className = "ai-wait-title";

      const titleTxtEl = doc.createElement("span");
      titleTxtEl.className = "ai-wait-title-text";
      titleTxtEl.textContent = titleText;
      titleWrap.appendChild(titleTxtEl);

      const pipeEl = doc.createElement("span");
      pipeEl.className = "ai-wait-pipeline";
      const openP = doc.createElement("span");
      openP.className = "ai-wait-pipe-paren";
      openP.setAttribute("aria-hidden", "true");
      openP.textContent = "(";
      pipeEl.appendChild(openP);

      pillEls = [];
      for (let p = 0; p < PILLS.length; p += 1) {
        if (p > 0) {
          const arrow = doc.createElement("span");
          arrow.className = "ai-wait-pipe-arrow";
          arrow.setAttribute("aria-hidden", "true");
          arrow.textContent = "→";
          pipeEl.appendChild(arrow);
        }
        const pill = doc.createElement("span");
        pill.className = "ai-wait-pill is-upcoming";
        pill.textContent = PILLS[p];
        pipeEl.appendChild(pill);
        pillEls.push(pill);
      }

      const closeP = doc.createElement("span");
      closeP.className = "ai-wait-pipe-paren";
      closeP.setAttribute("aria-hidden", "true");
      closeP.textContent = ")";
      pipeEl.appendChild(closeP);
      titleWrap.appendChild(pipeEl);

      const ellipsis = doc.createElement("span");
      ellipsis.className = "ai-wait-ellipsis";
      ellipsis.setAttribute("aria-hidden", "true");
      for (let e = 0; e < 3; e += 1) {
        const dot = doc.createElement("span");
        dot.textContent = ".";
        ellipsis.appendChild(dot);
      }
      titleWrap.appendChild(ellipsis);

      const rightEl = doc.createElement("div");
      rightEl.className = "ai-wait-header-right";
      if (preservedBadge) {
        rightEl.appendChild(preservedBadge);
      }

      counterEl = doc.createElement("span");
      counterEl.className = "ai-wait-counter";
      rightEl.appendChild(counterEl);

      headerEl.appendChild(logoEl);
      headerEl.appendChild(titleWrap);
      headerEl.appendChild(rightEl);

      stepEl = doc.createElement("div");
      stepEl.className = "ai-wait-step";

      const segmentsEl = doc.createElement("div");
      segmentsEl.className = "ai-wait-segments";
      segmentsEl.setAttribute("aria-hidden", "true");
      segEls = [];
      for (let s = 0; s < 3; s += 1) {
        const seg = doc.createElement("span");
        seg.className = "ai-wait-seg is-upcoming";
        segmentsEl.appendChild(seg);
        segEls.push(seg);
      }

      waveEl = doc.createElement("div");
      waveEl.className = "ai-wait-wave";
      waveEl.setAttribute("aria-hidden", "true");
      const waveBarEl = doc.createElement("div");
      waveBarEl.className = "ai-wait-wave-bar";
      waveEl.appendChild(waveBarEl);

      card.replaceChildren(headerEl, stepEl, segmentsEl, waveEl);
    }

    function render(i, animate) {
      const total = Math.max(1, STEPS.length);
      const idx = Math.max(0, Math.min(total - 1, Number.isFinite(i) ? Math.floor(i) : 0));
      const step = STEPS[idx] || { badge: "Étape 1/3", stage: 0, label: "", sep: "·", detail: "", tag: "" };
      const doFade = animate === undefined ? true : Boolean(animate);

      isMutating = true;
      try {
        if (!stepEl || !card.contains(stepEl)) {
          buildStructure();
        }

        counterEl.textContent = (idx + 1) + "/" + total;

        const activeSeg = Number.isFinite(step.stage)
          ? Math.max(0, Math.min(2, step.stage))
          : (total === 3 ? idx : Math.min(2, Math.round((idx * 2) / Math.max(1, total - 1))));

        for (let p = 0; p < pillEls.length; p += 1) {
          pillEls[p].classList.remove("is-done", "is-active", "is-upcoming");
          if (p < activeSeg) {
            pillEls[p].classList.add("is-done");
            pillEls[p].textContent = "✓ " + PILLS[p];
          } else if (p === activeSeg) {
            pillEls[p].classList.add("is-active");
            pillEls[p].textContent = PILLS[p];
          } else {
            pillEls[p].classList.add("is-upcoming");
            pillEls[p].textContent = PILLS[p];
          }
        }

        const nodes = [];
        if (step.badge) {
          const badgeEl = doc.createElement("span");
          badgeEl.className = "ai-wait-step-pill";
          badgeEl.textContent = step.badge;
          nodes.push(badgeEl);
        }
        if (step.label) {
          const strongEl = doc.createElement("strong");
          strongEl.className = "ai-wait-label";
          strongEl.textContent = step.label;
          nodes.push(strongEl);
        }
        if (step.detail) {
          if (step.label) {
            const sepEl = doc.createElement("span");
            sepEl.className = "ai-wait-sep";
            sepEl.setAttribute("aria-hidden", "true");
            sepEl.textContent = step.sep || "·";
            nodes.push(sepEl);
          }
          appendDetailWithTechCodes(nodes, step.detail);
        }
        if (step.tag) {
          const codeEl = doc.createElement("code");
          codeEl.className = "ai-wait-tag";
          codeEl.textContent = step.tag;
          nodes.push(codeEl);
        }

        stepEl.replaceChildren.apply(stepEl, nodes);
        stepEl.classList.remove("is-fading");
        if (doFade) {
          void stepEl.offsetWidth;
          stepEl.classList.add("is-fading");
        }

        for (let s = 0; s < segEls.length; s += 1) {
          segEls[s].classList.remove("is-done", "is-active", "is-upcoming");
          if (s < activeSeg) {
            segEls[s].classList.add("is-done");
          } else if (s === activeSeg) {
            segEls[s].classList.add("is-active");
          } else {
            segEls[s].classList.add("is-upcoming");
          }
        }

        card.setAttribute("data-step-index", String(idx));
        card.dataset.aiWaitHydrated = stepKey || String(idx);
        if (container && container.dataset && stepKey) {
          container.dataset.aiWaitLastKey = stepKey;
        }
      } finally {
        isMutating = false;
      }
    }

    card.STEPS = STEPS;
    card.render = render;
    win.__exoAiWait = { STEPS: STEPS, render: render };
    render(initialIdx, shouldAnimate);
  }

  function scanCards() {
    if (isMutating) return;
    const cards = doc.querySelectorAll('.ai-wait[data-ai-wait="1"]');
    for (let k = 0; k < cards.length; k += 1) {
      mountWaitCard(cards[k]);
    }
    const descEls = doc.querySelectorAll('.ai-schema-desc-text[data-desc-text]');
    for (let d = 0; d < descEls.length; d += 1) {
      const el = descEls[d];
      const txt = el.getAttribute("data-desc-text") || "";
      if (el.dataset.descHydrated !== txt) {
        isMutating = true;
        try {
          el.textContent = txt;
          el.dataset.descHydrated = txt;
        } finally {
          isMutating = false;
        }
      }
    }
    const sugMarkers = doc.querySelectorAll('.assistant-followups-marker');
    for (let s = 0; s < sugMarkers.length; s += 1) {
      const grp = sugMarkers[s].closest('div[data-testid="stVerticalBlock"]');
      if (grp && grp.getAttribute("role") !== "group") {
        isMutating = true;
        try {
          grp.setAttribute("role", "group");
          grp.setAttribute("aria-label", "Questions suggérées");
        } finally {
          isMutating = false;
        }
      }
    }
  }

  scanCards();

  const observer = new win.MutationObserver(function() {
    if (isMutating) return;
    scanCards();
  });
  observer.observe(doc.body, { childList: true, subtree: true });

  win.__exoAiWaitCleanup = function() {
    observer.disconnect();
  };
})();
</script>
</body>
</html>"""
