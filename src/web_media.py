"""Recherche multi-requêtes (FR/EN) d'images, de schémas pédagogiques et de sources vérifiées.

Respecte strictement :
- RÈGLE 2 (Images réelles sourcées) : 2 à 3 requêtes FR/EN sur Wikimedia Commons + NASA Image Library,
  vérification HTTP 200, pertinence et licence ; repli sur génération locale avec badge « Image générée par IA ».
- RÈGLE 3 (Schémas réels sourcés) : 2 à 3 requêtes FR/EN de schémas libres sur Wikimedia Commons
  (vérification HTTP 200 + licence libre, ou lien vers la page source si licence non libre) ;
  repli sur un vrai schéma SVG/Mermaid étiqueté avec badge « Schéma généré par l'IA » et légende précise.
- RÈGLE 4 (Sources pertinentes) : filtre anti-hors-sujet empêchant toute source exoplanètes sur un autre sujet.
"""
from __future__ import annotations

import hashlib
import io
import re
import urllib.parse
from typing import Any

import numpy as np
import requests
import streamlit as st
from PIL import Image, ImageDraw, ImageFilter

from facts_store import detect_fact_sheet, query_targets_exoplanet_corpus

_HTTP_HEADERS = {
    "User-Agent": "ExoplanetObservatoryStudio/2.0 (Educational M2 AI Astronomy Project; https://science.nasa.gov/)",
    "Accept": "application/json",
}

_FREE_LICENSE_RE = re.compile(
    r"\b(cc[\s\-]?by|cc0|public\s+domain|pd(?:[\-\s]|$)|gfdl|nasa|esa|free|mit|bsd|apache)\b",
    re.IGNORECASE,
)
_EXOPLANET_SOURCE_NOISE_RE = re.compile(
    r"\b(exoplanet\s+archive|pscomppars|akeson|fulton|christiansen|exofop|01_dictionnaire_nasa_exoplanets)\b",
    re.IGNORECASE,
)
_STOPWORDS_FR_EN = {
    "c", "est", "quoi", "une", "un", "des", "les", "la", "le", "de", "du", "d", "l",
    "sur", "dans", "pour", "par", "avec", "sans", "comment", "pourquoi", "quel", "quelle",
    "quels", "quelles", "parle", "moi", "explique", "dis", "montre", "que", "qui",
    "what", "is", "are", "the", "a", "an", "of", "in", "on", "to", "for", "about",
    "tell", "me", "explain", "how", "why", "planete", "planète", "planetes", "planètes",
    "planet", "planets", "phenomene", "phénomène", "ressemble", "forme", "composition",
    "structure", "difference", "différence", "entre", "image", "photo", "illustration",
    "genere", "génère", "donne", "fait", "etre", "être", "avoir", "peut", "comme",
    "aussi", "plus", "moins", "grand", "grande", "petit", "petite", "systeme", "système",
    "solaire", "solar", "espace", "space", "astronomie", "astronomy", "universe", "univers",
}
_FR_TO_EN_ASTRO = {
    "éclipse": "eclipse",
    "éclipses": "eclipses",
    "eclipse": "eclipse",
    "solaire": "solar",
    "lunaire": "lunar",
    "soleil": "sun",
    "lune": "moon",
    "terre": "earth",
    "mars": "mars",
    "saturne": "saturn",
    "jupiter": "jupiter",
    "vénus": "venus",
    "venus": "venus",
    "mercure": "mercury",
    "uranus": "uranus",
    "neptune": "neptune",
    "pluton": "pluto",
    "exoplanète": "exoplanet",
    "exoplanètes": "exoplanet",
    "étoile": "star",
    "étoiles": "star",
    "trou": "black",
    "noir": "hole",
    "galaxie": "galaxy",
    "nébuleuse": "nebula",
    "comète": "comet",
    "astéroïde": "asteroid",
    "météorite": "meteorite",
    "supernova": "supernova",
    "pulsar": "pulsar",
    "quasar": "quasar",
    "aurore": "aurora",
    "anneaux": "rings",
    "gravité": "gravity",
    "orbite": "orbit",
    "ombre": "umbra",
    "pénombre": "penumbra",
    "transit": "transit",
    "habitable": "habitable",
    "télescope": "telescope",
}
_PHOTO_NOISE_HINTS = (
    "diagram", "schema", "schéma", "chart", "graph", "logo", "icon", "flag",
    "coat of arms", "signature", "book cover", "portrait", "map of", "svg",
)


def _strip_html_tags(raw: str) -> str:
    txt = re.sub(r"<[^>]+>", " ", str(raw or ""))
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def _extract_subject_tokens(text: str) -> list[str]:
    words = re.findall(r"[a-zA-ZÀ-ÿ0-9]{3,}", (text or "").lower())
    out: list[str] = []
    seen: set[str] = set()
    for w in words:
        if w in _STOPWORDS_FR_EN or w in seen:
            continue
        seen.add(w)
        out.append(w)
        en = _FR_TO_EN_ASTRO.get(w)
        if en and en not in seen:
            seen.add(en)
            out.append(en)
    return out


def _is_free_license(license_name: str) -> bool:
    if not license_name:
        return False
    return bool(_FREE_LICENSE_RE.search(license_name))


def source_is_relevant_to_question(question: str, label: str, url: str = "", snippet: str = "") -> bool:
    """Vérifie qu'une source correspond réellement au sujet de la question (bloque les sources exoplanètes hors sujet)."""
    q = (question or "").strip()
    combined = f"{label} {url} {snippet}".strip()
    if not combined:
        return False

    # Bloquer strictement toute source exoplanètes si la question ne porte pas sur les exoplanètes
    if not query_targets_exoplanet_corpus(q) and _EXOPLANET_SOURCE_NOISE_RE.search(combined):
        return False

    tokens = _extract_subject_tokens(q)
    if not tokens:
        return True
    comb_low = combined.lower()
    if any(tok in comb_low for tok in tokens):
        return True
    # Tolérer les sources officielles NASA/ESA/Wikipédia déjà attachées à la fiche de faits détectée
    sheet = detect_fact_sheet(q)
    if sheet is not None:
        sheet_urls = {str(s.get("url") or "") for s in (sheet.get("sources") or [])}
        if url and url in sheet_urls:
            return True
        kws = sheet.get("chunk_keywords") or ()
        if any(kw in comb_low for kw in kws):
            return True
    return False


def _build_queries(question: str, sheet: dict[str, Any] | None, kind: str) -> list[str]:
    """Construit 2 à 3 requêtes ciblées (FR et EN) pour la recherche d'images ou de schémas."""
    key = "diagram_queries" if kind == "diagram" else "image_queries"
    if sheet and sheet.get(key):
        return list(sheet[key])[:3]

    tokens = _extract_subject_tokens(question)
    core_fr = " ".join(tokens[:4]) if tokens else (question or "astronomie").strip()[:60]
    core_en = " ".join(_FR_TO_EN_ASTRO.get(t, t) for t in tokens[:4]) if tokens else "astronomy"
    if kind == "diagram":
        return [
            f"{core_en} astronomy diagram",
            f"schéma {core_fr} astronomie",
            f"{core_en} schematic illustration",
        ]
    return [
        f"{core_en} NASA astronomy",
        f"{core_fr} astronomie",
        f"{core_en} space photo",
    ]


def _normalize_image_bytes(raw: bytes, max_width: int = 920) -> bytes | None:
    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        if img.width < 180 or img.height < 120:
            return None
        if img.width > max_width:
            ratio = max_width / float(img.width)
            img = img.resize((max_width, max(120, int(img.height * ratio))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="PNG", optimize=True)
        return buf.getvalue()
    except Exception:  # noqa: BLE001
        return None


def _clean_caption(raw: str, fallback: str, max_len: int = 165) -> str:
    txt = (raw or "").strip()
    if len(txt) < 18:
        return fallback
    # Privilégier la première phrase complète si elle est suffisamment informative
    m_sent = re.match(r"^([^.!?]{24,180}[.!?])", txt)
    if m_sent:
        return m_sent.group(1).strip()
    if len(txt) <= max_len:
        return txt
    cut = txt[:max_len].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return f"{cut}…"


def _search_wikimedia_commons(
    queries: list[str],
    subject_tokens: list[str],
    *,
    want_diagram: bool = False,
) -> dict[str, Any] | None:
    """Interroge l'API Wikimedia Commons (2 à 3 requêtes FR/EN) avec vérification HTTP 200, pertinence et licence."""
    diagram_hints = ("diagram", "schema", "schéma", "geometry", "geom", "umbra", "penumbra", "structure", "cross", "chart", "svg")
    non_free_candidate: dict[str, Any] | None = None

    for q in queries[:3]:
        try:
            resp = requests.get(
                "https://commons.wikimedia.org/w/api.php",
                params={
                    "action": "query",
                    "generator": "search",
                    "gsrsearch": q,
                    "gsrnamespace": 6,
                    "gsrlimit": 6,
                    "prop": "imageinfo",
                    "iiprop": "url|mime|extmetadata|size",
                    "iiurlwidth": 1000 if want_diagram else 860,
                    "format": "json",
                },
                headers=_HTTP_HEADERS,
                timeout=4.5,
            )
            if resp.status_code != 200:
                continue
            pages = (resp.json().get("query") or {}).get("pages") or {}
        except Exception:  # noqa: BLE001
            continue

        candidates: list[tuple[int, dict[str, Any]]] = []
        for page in pages.values():
            title = str(page.get("title") or "")
            infos = page.get("imageinfo") or []
            if not infos:
                continue
            ii = infos[0]
            mime = str(ii.get("mime") or "").lower()
            if mime not in {"image/jpeg", "image/png", "image/webp", "image/svg+xml"}:
                continue

            meta = ii.get("extmetadata") or {}
            desc = _strip_html_tags((meta.get("ImageDescription") or {}).get("value") or "")
            lic = _strip_html_tags((meta.get("LicenseShortName") or {}).get("value") or "")
            desc_url = str(ii.get("descriptionurl") or "").strip()
            img_url = str(ii.get("thumburl") or ii.get("url") or "").strip()
            if not img_url or not desc_url:
                continue

            # Vérification de pertinence (titre + description cohérents avec le sujet)
            title_low = title.lower()
            desc_low = desc.lower()
            haystack = f"{title_low} {desc_low}"
            if subject_tokens and not any(tok in haystack for tok in subject_tokens):
                continue

            looks_like_diagram = any(h in haystack for h in diagram_hints) or mime == "image/svg+xml"
            if want_diagram and not looks_like_diagram:
                continue
            if not want_diagram:
                if mime == "image/svg+xml" or any(h in title_low for h in _PHOTO_NOISE_HINTS):
                    continue

            score = sum(3 for tok in subject_tokens if tok in title_low) + sum(1 for tok in subject_tokens if tok in desc_low)
            if not want_diagram and mime == "image/jpeg":
                score += 2
            if int(ii.get("width") or 0) >= 400 and int(ii.get("height") or 0) >= 300:
                score += 1
            candidates.append(
                (
                    score,
                    {
                        "title": title,
                        "desc": desc,
                        "lic": lic,
                        "desc_url": desc_url,
                        "img_url": img_url,
                    },
                )
            )

        candidates.sort(key=lambda pair: pair[0], reverse=True)
        for _score, cand in candidates:
            title = cand["title"]
            desc = cand["desc"]
            lic = cand["lic"]
            desc_url = cand["desc_url"]
            img_url = cand["img_url"]

            fallback_cap = title.replace("File:", "").rsplit(".", 1)[0].replace("_", " ")
            caption_clean = _clean_caption(desc, fallback_cap)
            if not _is_free_license(lic):
                if want_diagram and non_free_candidate is None:
                    non_free_candidate = {
                        "kind": "external_link",
                        "title": title.replace("File:", ""),
                        "caption": caption_clean,
                        "source_name": "Wikimedia Commons",
                        "source_url": desc_url,
                        "license": lic or "Licence à vérifier sur la page source",
                        "generated": False,
                    }
                continue

            # Vérifier HTTP 200 sur l'URL réelle de l'image
            try:
                img_resp = requests.get(img_url, headers=_HTTP_HEADERS, timeout=5.0)
                if img_resp.status_code != 200 or len(img_resp.content) < 2000:
                    continue
                png_bytes = _normalize_image_bytes(img_resp.content)
                if not png_bytes:
                    continue
                return {
                    "kind": "web_diagram" if want_diagram else "web_image",
                    "bytes": png_bytes,
                    "caption": caption_clean,
                    "alt": caption_clean,
                    "source_name": "Wikimedia Commons",
                    "source_url": desc_url,
                    "license": lic,
                    "generated": False,
                }
            except Exception:  # noqa: BLE001
                continue

    return non_free_candidate if want_diagram else None


def _search_nasa_images(queries: list[str], subject_tokens: list[str]) -> dict[str, Any] | None:
    """Interroge la NASA Image and Video Library (domaine public NASA) avec vérification HTTP 200."""
    for q in queries[:2]:
        try:
            resp = requests.get(
                "https://images-api.nasa.gov/search",
                params={"q": q, "media_type": "image"},
                headers=_HTTP_HEADERS,
                timeout=4.5,
            )
            if resp.status_code != 200:
                continue
            items = ((resp.json().get("collection") or {}).get("items") or [])[:5]
        except Exception:  # noqa: BLE001
            continue

        scored_items: list[tuple[int, dict[str, Any], str, str, str, str]] = []
        for item in items:
            data = (item.get("data") or [{}])[0]
            title = str(data.get("title") or "").strip()
            desc = _strip_html_tags(str(data.get("description") or ""))
            nasa_id = str(data.get("nasa_id") or "").strip()
            title_low = title.lower()
            desc_low = desc.lower()
            haystack = f"{title_low} {desc_low}"
            if subject_tokens and not any(tok in haystack for tok in subject_tokens):
                continue
            if any(h in title_low for h in _PHOTO_NOISE_HINTS):
                continue
            links = item.get("links") or []
            href = next((str(lk.get("href") or "") for lk in links if lk.get("href")), "")
            if not href:
                continue
            score = sum(3 for tok in subject_tokens if tok in title_low) + sum(1 for tok in subject_tokens if tok in desc_low)
            scored_items.append((score, item, title, desc, nasa_id, href))

        scored_items.sort(key=lambda x: x[0], reverse=True)
        for _score, _item, title, desc, nasa_id, href in scored_items:
            try:
                img_resp = requests.get(href, headers=_HTTP_HEADERS, timeout=5.0)
                if img_resp.status_code != 200 or len(img_resp.content) < 2000:
                    continue
                png_bytes = _normalize_image_bytes(img_resp.content)
                if not png_bytes:
                    continue
                page_url = f"https://images.nasa.gov/details/{urllib.parse.quote(nasa_id)}" if nasa_id else "https://images.nasa.gov/"
                caption = title or desc[:140]
                return {
                    "kind": "web_image",
                    "bytes": png_bytes,
                    "caption": caption,
                    "alt": caption,
                    "source_name": "NASA Image and Video Library",
                    "source_url": page_url,
                    "license": "Public Domain (NASA)",
                    "generated": False,
                }
            except Exception:  # noqa: BLE001
                continue
    return None


def _generate_ai_fallback_image(topic_id: str, question: str) -> dict[str, Any]:
    """Génère une illustration locale propre lorsqu'aucune image web n'a pu être récupérée (badge IA obligatoire)."""
    width, height = 720, 420
    seed = int(hashlib.md5(f"{topic_id}:{question}".encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)

    canvas = np.zeros((height, width, 3), dtype=np.float32)
    canvas[:, :, 0] = 6.0 + 4.0 * (1.0 - yy / height)
    canvas[:, :, 1] = 10.0 + 7.0 * (1.0 - yy / height)
    canvas[:, :, 2] = 22.0 + 14.0 * (1.0 - yy / height)

    # Champ d'étoiles fin
    sx = rng.integers(0, width, size=220)
    sy = rng.integers(0, height, size=220)
    sb = rng.uniform(0.35, 1.0, size=220).astype(np.float32)
    for i in range(220):
        v = 230.0 * sb[i]
        canvas[sy[i], sx[i]] = np.maximum(canvas[sy[i], sx[i]], [v * 0.92, v * 0.96, v])

    cx, cy = width * 0.50, height * 0.50
    radius = min(width, height) * 0.28
    dx = (xx - cx) / radius
    dy = (yy - cy) / radius
    r = np.sqrt(dx * dx + dy * dy)

    if topic_id == "eclipse":
        # Éclipse totale de Soleil : couronne solaire nacrée + anneau de diamant + disque lunaire sombre
        angle = np.arctan2(dy, dx)
        rays = 0.78 + 0.22 * np.cos(angle * 2.0) ** 2 + 0.14 * np.sin(angle * 7.0 + 0.4)
        corona = np.exp(-np.maximum(r - 0.96, 0.0) * 2.3) * rays
        inner_ring = np.exp(-((r - 1.01) / 0.055) ** 2) * 1.45
        diamond_d = np.sqrt((dx - 0.72) ** 2 + (dy + 0.68) ** 2)
        diamond = np.exp(-(diamond_d / 0.17) ** 2) * 1.9
        canvas[:, :, 0] += np.clip(corona * 225.0 + inner_ring * 255.0 + diamond * 255.0, 0, 255)
        canvas[:, :, 1] += np.clip(corona * 205.0 + inner_ring * 235.0 + diamond * 245.0, 0, 255)
        canvas[:, :, 2] += np.clip(corona * 195.0 + inner_ring * 225.0 + diamond * 255.0, 0, 255)
        moon_mask = r < 0.97
        canvas[moon_mask] = np.array([7.0, 10.0, 18.0], dtype=np.float32)
        caption = "Éclipse totale de Soleil : le disque sombre de la Lune révèle la couronne solaire lumineuse."
    else:
        from media_sources import _render_procedural_astronomy  # noqa: PLC0415

        q_low = f"{topic_id} {question}".lower()
        if any(k in q_low for k in ("saturn", "saturne", "anneau", "ring")):
            style = "saturn"
        elif any(k in q_low for k in ("jupiter", "gazeuse", "gas giant", "géante")):
            style = "gas"
        elif "mars" in q_low:
            style = "mars"
        elif any(k in q_low for k in ("lune", "moon", "mercure", "mercury", "cratère", "crater")):
            style = "moon"
        elif any(k in q_low for k in ("vénus", "venus")):
            style = "venus"
        elif any(k in q_low for k in ("neptune", "uranus", "glace", "ice")):
            style = "ice"
        elif any(k in q_low for k in ("trou noir", "black hole", "accrétion", "horizon")):
            style = "black_hole"
        elif any(k in q_low for k in ("soleil", "sun", "étoile", "star", "couronne")):
            style = "sun"
        elif any(k in q_low for k in ("nébuleuse", "nebula", "galaxie", "galaxy", "supernova", "voie lactée")):
            style = "nebula"
        elif "transit" in q_low:
            style = "transit"
        elif any(k in q_low for k in ("lave", "lava", "volcan", "brûlant", "inferno")):
            style = "lava"
        elif any(k in q_low for k in ("naine rouge", "red dwarf", "trappist", "proxima")):
            style = "red_dwarf_planet"
        else:
            style = "ocean"
        png_bytes = _render_procedural_astronomy(style, seed_key=f"{topic_id}:{style}:{question[:30]}", width=width, height=height)
        caption = f"Illustration synthétique ({style}) illustrant le sujet « {question[:72]} »."
        return {
            "kind": "ai_image",
            "bytes": png_bytes,
            "caption": caption,
            "alt": caption,
            "source_name": "Image générée par IA",
            "source_url": "",
            "license": "",
            "generated": True,
            "model_label": "moteur graphique ExoStudio",
        }

    img = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), mode="RGB")
    img = Image.blend(img, img.filter(ImageFilter.GaussianBlur(radius=1.5)), alpha=0.14)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return {
        "kind": "ai_image",
        "bytes": buf.getvalue(),
        "caption": caption,
        "alt": caption,
        "source_name": "Image générée par IA",
        "source_url": "",
        "license": "",
        "generated": True,
        "model_label": "moteur graphique ExoStudio",
    }


def build_eclipse_svg_diagram() -> str:
    """Vrai schéma SVG vectoriel étiqueté (Soleil, Lune, Terre, ombre, pénombre) pour éclipses solaire et lunaire."""
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 320" width="760" height="320" '
        'role="img" aria-label="Schéma comparatif d\'une éclipse solaire et d\'une éclipse lunaire avec ombre et pénombre">'
        "<defs>"
        '<radialGradient id="eclSun" cx="45%" cy="45%" r="55%">'
        '<stop offset="0%" stop-color="#fef08a"/><stop offset="60%" stop-color="#f59e0b"/><stop offset="100%" stop-color="#ea580c"/>'
        "</radialGradient>"
        '<linearGradient id="eclUmbra" x1="0%" y1="0%" x2="100%" y2="0%">'
        '<stop offset="0%" stop-color="#020617" stop-opacity="0.88"/><stop offset="100%" stop-color="#0f172a" stop-opacity="0.65"/>'
        "</linearGradient>"
        '<linearGradient id="eclPenumbra" x1="0%" y1="0%" x2="100%" y2="0%">'
        '<stop offset="0%" stop-color="#64748b" stop-opacity="0.34"/><stop offset="100%" stop-color="#64748b" stop-opacity="0.14"/>'
        "</linearGradient>"
        "</defs>"
        '<rect x="0" y="0" width="760" height="320" rx="12" fill="var(--vis-bg, #0f172a)"/>'
        # Panneau 1 : Éclipse solaire
        '<text x="20" y="26" fill="var(--vis-text, #f1f5f9)" font-size="14" font-weight="700" font-family="Inter, sans-serif">'
        "1. Éclipse solaire (Nouvelle Lune : Lune entre Soleil et Terre)</text>"
        '<polygon points="95,55 615,34 615,152 95,125" fill="url(#eclPenumbra)"/>'
        '<polygon points="390,78 605,89 605,91 390,102" fill="url(#eclUmbra)"/>'
        '<circle cx="95" cy="90" r="36" fill="url(#eclSun)"/>'
        '<text x="95" y="144" text-anchor="middle" fill="var(--vis-text, #f1f5f9)" font-size="12" font-weight="600" font-family="Inter, sans-serif">Soleil</text>'
        '<circle cx="390" cy="90" r="12" fill="#cbd5e1" stroke="#64748b" stroke-width="1.5"/>'
        '<text x="390" y="122" text-anchor="middle" fill="var(--vis-text, #f1f5f9)" font-size="12" font-weight="600" font-family="Inter, sans-serif">Lune</text>'
        '<circle cx="615" cy="90" r="24" fill="#0284c7" stroke="#38bdf8" stroke-width="1.5"/>'
        '<circle cx="595" cy="90" r="4" fill="#020617"/>'
        '<text x="615" y="134" text-anchor="middle" fill="var(--vis-text, #f1f5f9)" font-size="12" font-weight="600" font-family="Inter, sans-serif">Terre</text>'
        '<text x="492" y="83" text-anchor="middle" fill="var(--vis-accent, #38bdf8)" font-size="11" font-weight="600" font-family="Inter, sans-serif">Ombre (totale)</text>'
        '<text x="492" y="126" text-anchor="middle" fill="var(--vis-muted, #94a3b8)" font-size="11" font-family="Inter, sans-serif">Pénombre (partielle)</text>'
        '<line x1="20" y1="164" x2="740" y2="164" stroke="var(--vis-border, rgba(148,163,184,0.28))" stroke-dasharray="4 4"/>'
        # Panneau 2 : Éclipse lunaire
        '<text x="20" y="190" fill="var(--vis-text, #f1f5f9)" font-size="14" font-weight="700" font-family="Inter, sans-serif">'
        "2. Éclipse lunaire (Pleine Lune : Terre entre Soleil et Lune)</text>"
        '<polygon points="95,212 650,192 650,308 95,284" fill="url(#eclPenumbra)"/>'
        '<polygon points="390,224 645,239 645,257 390,272" fill="url(#eclUmbra)"/>'
        '<circle cx="95" cy="248" r="36" fill="url(#eclSun)"/>'
        '<text x="95" y="302" text-anchor="middle" fill="var(--vis-text, #f1f5f9)" font-size="12" font-weight="600" font-family="Inter, sans-serif">Soleil</text>'
        '<circle cx="390" cy="248" r="24" fill="#0284c7" stroke="#38bdf8" stroke-width="1.5"/>'
        '<text x="390" y="292" text-anchor="middle" fill="var(--vis-text, #f1f5f9)" font-size="12" font-weight="600" font-family="Inter, sans-serif">Terre</text>'
        '<circle cx="605" cy="248" r="11" fill="#b45309" stroke="#f59e0b" stroke-width="1.5"/>'
        '<text x="605" y="280" text-anchor="middle" fill="var(--vis-text, #f1f5f9)" font-size="12" font-weight="600" font-family="Inter, sans-serif">Lune</text>'
        '<text x="502" y="241" text-anchor="middle" fill="var(--vis-accent, #38bdf8)" font-size="11" font-weight="600" font-family="Inter, sans-serif">Cône d\'ombre</text>'
        '<text x="502" y="286" text-anchor="middle" fill="var(--vis-muted, #94a3b8)" font-size="11" font-family="Inter, sans-serif">Pénombre terrestre</text>'
        "</svg>"
    )


@st.cache_data(ttl=3600, show_spinner=False)
def search_verified_image(question: str, topic_id: str = "", lang: str = "fr") -> dict[str, Any]:
    """RÈGLE 2 : recherche web multi-requêtes (Wikimedia Commons + NASA) avec vérif HTTP 200 et licence,
    puis repli sur génération locale avec badge explicite « Image générée par IA »."""
    sheet = detect_fact_sheet(question)
    resolved_id = topic_id or (sheet["id"] if sheet else "astronomy")
    queries = _build_queries(question, sheet, kind="image")
    tokens = _extract_subject_tokens(question)
    if sheet and sheet.get("chunk_keywords"):
        tokens = list(dict.fromkeys(tokens + list(sheet["chunk_keywords"])))

    res = _search_wikimedia_commons(queries, tokens, want_diagram=False)
    if res is not None:
        return res

    res = _search_nasa_images(queries, tokens)
    if res is not None:
        return res

    return _generate_ai_fallback_image(resolved_id, question)


@st.cache_data(ttl=3600, show_spinner=False)
def search_verified_diagram(question: str, topic_id: str = "", lang: str = "fr") -> dict[str, Any] | None:
    """RÈGLE 3 : recherche web d'un vrai schéma librement réutilisable (Wikimedia Commons),
    avec vérification HTTP 200, pertinence, licence et description pédagogique vérifiée ;
    sinon retourne un schéma SVG étiqueté IA si applicable."""
    from ui_visuals import build_grounded_schema_description, validate_schema_description  # noqa: PLC0415

    sheet = detect_fact_sheet(question)
    resolved_id = topic_id or (sheet["id"] if sheet else "")
    queries = _build_queries(question, sheet, kind="diagram")
    tokens = _extract_subject_tokens(question)
    if sheet and sheet.get("chunk_keywords"):
        tokens = list(dict.fromkeys(tokens + list(sheet["chunk_keywords"])))

    res = _search_wikimedia_commons(queries, tokens, want_diagram=True)
    if res is not None:
        extra_els = list(tokens)
        if resolved_id == "eclipse":
            extra_els = ["Soleil", "Lune", "Terre", "ombre", "pénombre", "éclipse solaire", "éclipse lunaire"]
        elif resolved_id == "mars":
            extra_els = ["Mars", "Soleil", "Terre", "croûte", "manteau", "noyau"]
        elif resolved_id == "neptune":
            extra_els = ["Neptune", "Soleil", "noyau", "manteau", "glaces", "atmosphère", "méthane"]
        legend = str(res.get("caption") or "").strip()
        candidate_desc = str(res.get("description") or "").strip()
        ok_d, _ = validate_schema_description(candidate_desc, legend=legend, extra_elements=extra_els)
        if not ok_d:
            candidate_desc = build_grounded_schema_description(
                schema_content=f"{res.get('source_url', '')} {legend}",
                schema_kind="web_diagram",
                legend=legend,
                extra_elements=extra_els,
                lang=lang,
            )
        res["description"] = candidate_desc
        res["elements"] = extra_els
        return res

    if resolved_id == "eclipse":
        svg_str = build_eclipse_svg_diagram()
        legend = (
            "Solar and lunar eclipse alignment with umbra and penumbra cones."
            if lang == "en"
            else "Alignement Soleil–Lune–Terre et zones d'ombre et de pénombre lors des éclipses."
        )
        desc = build_grounded_schema_description(svg_str, schema_kind="svg", legend=legend, lang=lang)
        return {
            "kind": "ai_svg",
            "svg": svg_str,
            "caption": legend,
            "description": desc,
            "elements": ["Soleil", "Lune", "Terre", "Ombre", "Pénombre", "Éclipse solaire", "Éclipse lunaire"],
            "alt": desc,
            "generated": True,
        }
    return None


@st.cache_data(ttl=3600, show_spinner=False)
def search_verified_web_sources(question: str, lang: str = "fr", limit: int = 3) -> list[dict[str, str]]:
    """RÈGLE 4 : recherche des sources pertinentes et vérifiées (Wikipédia / fiches NASA-ESA)
    filtrées strictement sur le sujet demandé."""
    sheet = detect_fact_sheet(question)
    results: list[dict[str, str]] = []
    seen_urls: set[str] = set()

    if sheet and sheet.get("sources"):
        for s in sheet["sources"]:
            url = str(s.get("url") or "").strip()
            lbl = str(s.get("label") or "").strip()
            if lbl and url and url not in seen_urls and source_is_relevant_to_question(question, lbl, url):
                seen_urls.add(url)
                results.append({"label": lbl, "url": url})
        if results:
            return results[:limit]

    # Recherche dynamique sur Wikipédia (FR ou EN) pour tout autre sujet scientifique
    wiki_host = "fr.wikipedia.org" if lang == "fr" else "en.wikipedia.org"
    tokens = _extract_subject_tokens(question)
    query_str = " ".join(tokens[:5]) or (question or "").strip()
    if not query_str:
        return []
    try:
        resp = requests.get(
            f"https://{wiki_host}/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": query_str,
                "srlimit": 4,
                "format": "json",
            },
            headers=_HTTP_HEADERS,
            timeout=4.0,
        )
        if resp.status_code == 200:
            hits = (resp.json().get("query") or {}).get("search") or []
            for hit in hits:
                title = str(hit.get("title") or "").strip()
                snippet = _strip_html_tags(str(hit.get("snippet") or ""))
                if not title:
                    continue
                url = f"https://{wiki_host}/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
                label = f"Wikipédia ({lang.upper()}) — {title}"
                if url not in seen_urls and source_is_relevant_to_question(question, title, url, snippet):
                    seen_urls.add(url)
                    results.append({"label": label, "url": url})
                if len(results) >= limit:
                    break
    except Exception:  # noqa: BLE001
        pass

    return results
