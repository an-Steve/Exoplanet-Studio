"""Page Génération d'images IA — Création d'images à partir de descriptions utilisateur.

Moteurs pris en charge :
1. API OpenAI-compatible (`/images/generations`) si une clé/URL est fournie (env ou formulaire).
2. API IA en ligne sans clé (Pollinations / Flux) pour générer tout type de scène demandée.
3. Moteur procédural local haute définition (NumPy + Pillow) en mode hors-ligne ou en repli
   automatique si aucun accès réseau n'est disponible, inspiré des mots-clés du prompt et des
   paramètres physiques réels du catalogue NASA.
"""
from __future__ import annotations

import base64
import html
import io
import os
import random
import urllib.parse

import numpy as np
import pandas as pd
import requests
import streamlit as st
from PIL import Image, ImageDraw, ImageFilter

from i18n import get_lang, t

STYLE_SUFFIXES: dict[str, str] = {
    "photo": "ultra realistic space photography, NASA imagery, high detail, 8k",
    "sci": "clean scientific astrophysical illustration, crisp detail, astronomy magazine art",
    "cinema": "cinematic wide-angle shot, volumetric lighting, dramatic atmosphere, ultra detailed",
    "art": "digital concept art, rich colors, painterly atmospheric lighting, masterpiece",
}

ASPECT_RATIOS: dict[str, tuple[int, int]] = {
    "1:1 (1024×1024)": (1024, 1024),
    "16:9 (1280×720)": (1280, 720),
    "4:3 (1024×768)": (1024, 768),
}

ICONIC_PLANETS: tuple[str, ...] = (
    "TRAPPIST-1 e",
    "Kepler-186 f",
    "HD 189733 b",
    "55 Cnc e",
    "Kepler-452 b",
    "Proxima Cen b",
    "51 Peg b",
    "TOI-700 d",
)


def _build_planet_prompt(row: pd.Series, lang: str) -> str:
    """Construit un prompt visuel riche à partir des paramètres physiques d'une exoplanète NASA."""
    name = str(row["pl_name"])
    rad = float(row["pl_rade"]) if pd.notna(row.get("pl_rade")) else 2.0
    eqt = float(row["pl_eqt"]) if pd.notna(row.get("pl_eqt")) else 300.0
    teff = float(row["st_teff"]) if pd.notna(row.get("st_teff")) else 5500.0

    if rad < 1.6:
        planet_type_fr, planet_type_en = "une exoplanète rocheuse terrestre", "a rocky terrestrial exoplanet"
    elif rad < 4.0:
        planet_type_fr, planet_type_en = "une super-Terre / sous-Neptune à atmosphère dense", "a super-Earth / sub-Neptune with a thick atmosphere"
    elif rad < 8.0:
        planet_type_fr, planet_type_en = "une géante de glace de type Neptune", "a Neptune-like ice giant exoplanet"
    else:
        planet_type_fr, planet_type_en = "une géante gazeuse majestueuse entourée d'anneaux subtils", "a majestic gas giant exoplanet with subtle planetary rings"

    if eqt >= 1000:
        climate_fr, climate_en = "parcourue de fissures de lave incandescentes et de nuages brûlants", "crossed by glowing lava fissures and scorched clouds"
    elif 220 <= eqt <= 340:
        climate_fr, climate_en = "couverte d'océans profonds, de continents et de nuages tourbillonnants", "covered with deep oceans, continents, and swirling white clouds"
    elif eqt < 220:
        climate_fr, climate_en = "recouverte de glaciers cristallins et de brumes bleu glacier", "covered in crystalline glaciers and icy blue atmospheric haze"
    else:
        climate_fr, climate_en = "enveloppée de bandes nuageuses ambre et turquoise", "wrapped in amber and turquoise atmospheric cloud bands"

    if teff < 3900:
        star_fr, star_en = "une naine rouge lumineuse", "a glowing red dwarf star"
    elif teff < 6000:
        star_fr, star_en = "une étoile dorée de type solaire", "a golden Sun-like star"
    else:
        star_fr, star_en = "une étoile chaude bleu-blanc", "a hot blue-white star"

    if lang == "fr":
        return (
            f"Vue orbitale spectaculaire de l'exoplanète {name}, {planet_type_fr} ({rad:.1f} R⊕, ~{eqt:.0f} K) "
            f"{climate_fr}, éclairée en croissant par {star_fr} devant un champ d'étoiles profond."
        )
    return (
        f"Spectacular orbital view of exoplanet {name}, {planet_type_en} ({rad:.1f} R⊕, ~{eqt:.0f} K) "
        f"{climate_en}, crescent-lit by {star_en} against a deep cosmic starfield."
    )


def _generate_via_openai_api(
    full_prompt: str,
    width: int,
    height: int,
    api_url: str,
    api_key: str,
    model: str,
) -> bytes:
    """Appelle un endpoint d'images compatible OpenAI (`/v1/images/generations`)."""
    size = "1024x1024" if width == height else "1792x1024"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model or "dall-e-3",
        "prompt": full_prompt,
        "n": 1,
        "size": size,
        "response_format": "b64_json",
    }
    resp = requests.post(api_url, headers=headers, json=payload, timeout=60)
    resp.raise_for_status()
    data = resp.json()["data"][0]
    if "b64_json" in data:
        return base64.b64decode(data["b64_json"])
    if "url" in data:
        img_resp = requests.get(data["url"], timeout=45)
        img_resp.raise_for_status()
        return img_resp.content
    raise ValueError("Unsupported OpenAI image response format")


def _generate_via_pollinations(full_prompt: str, width: int, height: int, seed: int) -> bytes:
    """Génère une image IA gratuitement sans clé API via Pollinations (modèle Flux)."""
    encoded = urllib.parse.quote(full_prompt, safe="")
    url = (
        f"https://image.pollinations.ai/prompt/{encoded}"
        f"?width={width}&height={height}&seed={seed}&model=flux&nologo=true"
    )
    resp = requests.get(url, timeout=45, headers={"User-Agent": "ExoplanetStudio/1.0"})
    resp.raise_for_status()
    ctype = resp.headers.get("Content-Type", "")
    if "image" not in ctype and len(resp.content) < 4000:
        raise ValueError(f"Unexpected content-type: {ctype}")
    # Normaliser en PNG propre via Pillow
    img = Image.open(io.BytesIO(resp.content)).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _generate_local_procedural(prompt: str, width: int, height: int, seed: int) -> bytes:
    """Génère localement une illustration astronomique haute définition (NumPy + Pillow).

    S'adapte aux mots-clés du prompt (lave/volcan, océan/eau, glace, anneaux, nébuleuse,
    naine rouge, géante gazeuse) pour produire un rendu esthétique et reproductible hors-ligne.
    """
    rng = np.random.default_rng(seed)
    p_low = prompt.lower()

    # Détection de palette à partir du prompt
    is_lava = any(k in p_low for k in ("lave", "lava", "volcan", "feu", "fire", "chaud", "hot", "magma"))
    is_ice = any(k in p_low for k in ("glace", "ice", "icy", "froid", "cold", "neige", "snow", "glacier"))
    is_ocean = any(k in p_low for k in ("océan", "ocean", "eau", "water", "terre", "earth", "bleu", "blue", "habitable"))
    is_gas = any(k in p_low for k in ("jupiter", "gazeu", "gas", "saturn", "bande", "band", "ambre", "amber"))
    has_rings = any(k in p_low for k in ("anneau", "ring", "saturn"))
    is_red_star = any(k in p_low for k in ("naine rouge", "red dwarf", "rouge", "red", "mars"))

    if is_lava:
        c_base = np.array([38, 18, 22], dtype=np.float32)
        c_mid = np.array([145, 42, 18], dtype=np.float32)
        c_hi = np.array([255, 168, 52], dtype=np.float32)
        c_atmo = np.array([255, 105, 45], dtype=np.float32)
        neb_col = np.array([110, 32, 72], dtype=np.float32)
    elif is_ice:
        c_base = np.array([28, 62, 105], dtype=np.float32)
        c_mid = np.array([110, 185, 228], dtype=np.float32)
        c_hi = np.array([232, 248, 255], dtype=np.float32)
        c_atmo = np.array([125, 211, 252], dtype=np.float32)
        neb_col = np.array([36, 84, 138], dtype=np.float32)
    elif is_ocean:
        c_base = np.array([12, 48, 118], dtype=np.float32)
        c_mid = np.array([38, 136, 168], dtype=np.float32)
        c_hi = np.array([228, 240, 248], dtype=np.float32)
        c_atmo = np.array([56, 189, 248], dtype=np.float32)
        neb_col = np.array([30, 58, 138], dtype=np.float32)
    elif is_gas:
        c_base = np.array([78, 46, 32], dtype=np.float32)
        c_mid = np.array([218, 146, 78], dtype=np.float32)
        c_hi = np.array([82, 198, 206], dtype=np.float32)
        c_atmo = np.array([245, 178, 92], dtype=np.float32)
        neb_col = np.array([68, 42, 118], dtype=np.float32)
    else:
        c_base = np.array([26, 42, 86], dtype=np.float32)
        c_mid = np.array([86, 132, 196], dtype=np.float32)
        c_hi = np.array([196, 224, 250], dtype=np.float32)
        c_atmo = np.array([99, 179, 237], dtype=np.float32)
        neb_col = np.array([76, 46, 132], dtype=np.float32)

    star_col = np.array([255, 128, 92], dtype=np.float32) if is_red_star else np.array([255, 236, 198], dtype=np.float32)

    # 1. Fond cosmique + nébuleuse volumétrique multi-fréquences
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    xn = xx / float(width)
    yn = yy / float(height)

    canvas = np.zeros((height, width, 3), dtype=np.float32)
    canvas[:, :, 0] = 5.0 + 7.0 * (1.0 - yn)
    canvas[:, :, 1] = 9.0 + 10.0 * (1.0 - yn)
    canvas[:, :, 2] = 20.0 + 18.0 * (1.0 - yn)

    # Nuages de nébuleuse doux via bruit basse fréquence upscalé
    neb_grid = rng.random((12, 16), dtype=np.float32)
    neb_img = Image.fromarray((neb_grid * 255).astype(np.uint8)).resize((width, height), Image.Resampling.BICUBIC)
    neb = np.asarray(neb_img, dtype=np.float32) / 255.0
    neb = np.clip((neb - 0.35) * 1.8, 0.0, 1.0) ** 1.6
    canvas += neb[:, :, None] * neb_col[None, None, :] * 0.65

    # Étoile hôte & halo lumineux en arrière-plan
    sx = width * (0.80 if seed % 2 == 0 else 0.20)
    sy = height * 0.24
    s_dist = np.sqrt((xx - sx) ** 2 + (yy - sy) ** 2)
    s_glow = np.exp(-s_dist / (min(width, height) * 0.14)) * 0.85 + np.exp(-s_dist / 16.0) * 1.6
    canvas += np.clip(s_glow, 0.0, 1.8)[:, :, None] * star_col[None, None, :]

    # Champ d'étoiles multi-tailles
    n_stars = int(width * height / 1400)
    star_x = rng.integers(0, width, size=n_stars)
    star_y = rng.integers(0, height, size=n_stars)
    star_b = rng.uniform(0.35, 1.0, size=n_stars).astype(np.float32)
    star_tints = np.array([[255, 255, 255], [190, 225, 255], [255, 224, 185]], dtype=np.float32)
    tint_idx = rng.integers(0, len(star_tints), size=n_stars)
    for i in range(n_stars):
        canvas[star_y[i], star_x[i]] = np.maximum(canvas[star_y[i], star_x[i]], star_tints[tint_idx[i]] * star_b[i])

    # 2. Sphère planétaire 3D avec texture procédurale + diffusion atmosphérique
    cx, cy = width * 0.50, height * 0.53
    radius = min(width, height) * 0.30
    dx = (xx - cx) / radius
    dy = (yy - cy) / radius
    r2 = dx * dx + dy * dy
    in_planet = r2 <= 1.0

    # Halo atmosphérique externe
    dist_r = np.sqrt(np.maximum(r2, 1e-6))
    outer_halo = np.exp(-np.maximum(dist_r - 1.0, 0.0) * 9.5) * (dist_r >= 0.98) * 0.55
    canvas += outer_halo[:, :, None] * c_atmo[None, None, :]

    # Direction de la lumière venant de l'étoile hôte
    lx = (sx - cx) / max(1.0, np.hypot(sx - cx, sy - cy))
    ly = (sy - cy) / max(1.0, np.hypot(sx - cx, sy - cy))
    lz = 0.55
    l_norm = np.sqrt(lx * lx + ly * ly + lz * lz)
    lx, ly, lz = lx / l_norm, ly / l_norm, lz / l_norm

    # Anneaux arrière (si demandés)
    if has_rings:
        tilt = 0.28
        rx = dx * np.cos(tilt) - dy * np.sin(tilt)
        ry = (dx * np.sin(tilt) + dy * np.cos(tilt)) * 3.2
        rr = np.sqrt(rx * rx + ry * ry)
        ring_mask = (rr >= 1.28) & (rr <= 2.18) & (ry < 0) & (~in_planet)
        ring_band = 0.55 + 0.45 * np.sin(rr * 38.0 + seed) * np.cos(rr * 13.0)
        ring_alpha = np.clip(ring_band, 0.15, 0.85) * 0.65
        ring_col = 0.6 * c_hi + 0.4 * c_atmo
        canvas[ring_mask] = canvas[ring_mask] * (1.0 - ring_alpha[ring_mask, None]) + ring_col * ring_alpha[ring_mask, None]

    # Texture de surface multi-octaves
    noise_total = np.zeros((height, width), dtype=np.float32)
    for oct_w, oct_h, weight in ((10, 10, 0.55), (28, 28, 0.30), (72, 72, 0.15)):
        g = rng.random((oct_h, oct_w), dtype=np.float32)
        up = Image.fromarray((g * 255).astype(np.uint8)).resize((width, height), Image.Resampling.BICUBIC)
        noise_total += (np.asarray(up, dtype=np.float32) / 255.0) * weight

    nz = np.zeros_like(r2)
    nz[in_planet] = np.sqrt(np.maximum(0.0, 1.0 - r2[in_planet]))

    # Bandes atmosphériques pour géantes gazeuses, continents/fissures sinon
    lat = np.arcsin(np.clip(dy, -1.0, 1.0))
    if is_gas:
        pattern = 0.5 + 0.5 * np.sin(lat * 14.0 + noise_total * 5.0)
    else:
        pattern = np.clip(noise_total * 1.25 - 0.10, 0.0, 1.0)

    surf = (
        (1.0 - pattern[:, :, None]) * c_base[None, None, :]
        + np.clip(1.0 - np.abs(pattern - 0.55) * 2.5, 0.0, 1.0)[:, :, None] * c_mid[None, None, :]
        + np.clip((pattern - 0.58) * 2.4, 0.0, 1.0)[:, :, None] * c_hi[None, None, :]
    )

    # Éclairage diffus (Lambert) + terminateur doux + limbe atmosphérique Fresnel
    ndotl = dx * lx + dy * ly + nz * lz
    diffuse = np.clip(ndotl * 1.15 + 0.06, 0.02, 1.0)
    fresnel = ((1.0 - nz) ** 2.6) * np.clip(ndotl + 0.35, 0.0, 1.0)

    lit = surf * diffuse[:, :, None] + fresnel[:, :, None] * c_atmo[None, None, :] * 0.95
    if is_lava:
        # Fissures de lave lumineuses même côté nuit
        lava_veins = np.clip((pattern - 0.68) * 3.5, 0.0, 1.0)
        lit += lava_veins[:, :, None] * np.array([255, 110, 20], dtype=np.float32) * 0.85

    canvas[in_planet] = lit[in_planet]

    # Anneaux avant (passant devant la planète)
    if has_rings:
        tilt = 0.28
        rx = dx * np.cos(tilt) - dy * np.sin(tilt)
        ry = (dx * np.sin(tilt) + dy * np.cos(tilt)) * 3.2
        rr = np.sqrt(rx * rx + ry * ry)
        ring_front = (rr >= 1.28) & (rr <= 2.18) & (ry >= 0)
        ring_band = 0.55 + 0.45 * np.sin(rr * 38.0 + seed) * np.cos(rr * 13.0)
        ring_alpha = np.clip(ring_band, 0.18, 0.90) * 0.78
        ring_col = 0.65 * c_hi + 0.35 * c_atmo
        canvas[ring_front] = canvas[ring_front] * (1.0 - ring_alpha[ring_front, None]) + ring_col * ring_alpha[ring_front, None]

    img = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), mode="RGB")

    # Légère lueur cinématique sur les hautes lumières
    glow = img.filter(ImageFilter.GaussianBlur(radius=3))
    img = Image.blend(img, glow, alpha=0.14)

    # Quelques étoiles brillantes avec aigrettes de diffraction
    draw = ImageDraw.Draw(img)
    for _ in range(8):
        bx = int(rng.integers(30, width - 30))
        by = int(rng.integers(30, height - 30))
        if ((bx - cx) / radius) ** 2 + ((by - cy) / radius) ** 2 > 1.3:
            draw.line([(bx - 6, by), (bx + 6, by)], fill=(235, 245, 255), width=1)
            draw.line([(bx, by - 6), (bx, by + 6)], fill=(235, 245, 255), width=1)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def generate_image_bytes(
    prompt: str,
    style_key: str,
    width: int,
    height: int,
    engine_mode: str,
    seed: int,
    api_url: str,
    api_key: str,
    api_model: str,
    lang: str,
) -> tuple[bytes, str]:
    """Génère une image PNG selon le moteur choisi et retourne (bytes_png, label_source)."""
    full_prompt = f"{prompt.strip()}, {STYLE_SUFFIXES.get(style_key, STYLE_SUFFIXES['photo'])}"

    if engine_mode == "local":
        return _generate_local_procedural(prompt, width, height, seed), t("img_source_local", lang)

    # 1. API OpenAI-compatible si une clé est renseignée
    if api_key.strip() and api_url.strip():
        try:
            data = _generate_via_openai_api(full_prompt, width, height, api_url.strip(), api_key.strip(), api_model.strip())
            return data, t("img_source_openai", lang, model=api_model.strip() or "dall-e-3")
        except Exception as exc:  # noqa: BLE001
            reason = str(exc).splitlines()[0][:80]
            return _generate_local_procedural(prompt, width, height, seed), t("img_source_fallback", lang, reason=reason)

    # 2. IA en ligne gratuite (Pollinations / Flux) avec repli local automatique
    try:
        data = _generate_via_pollinations(full_prompt, width, height, seed)
        return data, t("img_source_pollinations", lang)
    except Exception as exc:  # noqa: BLE001
        reason = str(exc).splitlines()[0][:80]
        return _generate_local_procedural(prompt, width, height, seed), t("img_source_fallback", lang, reason=reason)


def render_image_generator(df: pd.DataFrame) -> None:
    """Affiche la page dédiée à la génération d'images à partir des requêtes utilisateur."""
    lang = get_lang()

    if "generated_images" not in st.session_state:
        st.session_state["generated_images"] = []
    if "img_prompt_draft" not in st.session_state:
        st.session_state["img_prompt_draft"] = ""

    # En-tête
    st.markdown(
        f"""
<div class="sci-hero">
  <h1>{html.escape(t("img_title", lang))}</h1>
  <p>{html.escape(t("img_subtitle", lang))}</p>
  <div class="sci-badges">
    <span class="sci-badge">{html.escape(t("img_badge_ai", lang))}</span>
    <span class="sci-badge secondary">{html.escape(t("img_badge_nasa", lang))}</span>
    <span class="sci-badge secondary">{html.escape(t("img_badge_png", lang))}</span>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    # Assistant optionnel : s'inspirer d'une exoplanète réelle du catalogue NASA
    available_names = df["pl_name"].dropna().astype(str).tolist()
    iconic_present = [p for p in ICONIC_PLANETS if p in available_names]
    other_sample = [p for p in available_names[:120] if p not in iconic_present]
    planet_options = ["__NONE__"] + iconic_present + other_sample

    p_col1, p_col2 = st.columns([2.2, 1.0])
    with p_col1:
        chosen_planet = st.selectbox(
            t("img_planet_helper_label", lang),
            options=planet_options,
            format_func=lambda v: t("img_planet_none", lang) if v == "__NONE__" else v,
            key="img_planet_selector",
        )
    with p_col2:
        st.markdown('<div style="height: 28px;"></div>', unsafe_allow_html=True)
        if st.button(
            t("img_planet_apply", lang),
            use_container_width=True,
            disabled=(chosen_planet == "__NONE__"),
            key="btn_apply_planet_prompt",
        ):
            match = df[df["pl_name"].astype(str) == chosen_planet]
            if not match.empty:
                st.session_state["img_prompt_draft"] = _build_planet_prompt(match.iloc[0], lang)
                st.rerun()

    # Idées rapides
    st.caption(t("img_examples_label", lang))
    ideas = [
        (t("img_ex_1_label", lang), t("img_ex_1_prompt", lang)),
        (t("img_ex_2_label", lang), t("img_ex_2_prompt", lang)),
        (t("img_ex_3_label", lang), t("img_ex_3_prompt", lang)),
        (t("img_ex_4_label", lang), t("img_ex_4_prompt", lang)),
    ]
    idea_cols = st.columns(len(ideas))
    for idx, (lbl, prm) in enumerate(ideas):
        with idea_cols[idx]:
            if st.button(lbl, use_container_width=True, help=prm, key=f"img_idea_{idx}"):
                st.session_state["img_prompt_draft"] = prm
                st.rerun()

    # Formulaire principal de génération (évite tout recalcul lors des réglages)
    with st.form("image_gen_form", border=True):
        prompt_text = st.text_area(
            t("img_prompt_label", lang),
            value=st.session_state["img_prompt_draft"],
            placeholder=t("img_prompt_placeholder", lang),
            height=96,
        )

        c1, c2, c3, c4 = st.columns([1.2, 1.1, 1.5, 0.9])
        style_keys = ["photo", "sci", "cinema", "art"]
        style_labels = {
            "photo": t("img_style_photo", lang),
            "sci": t("img_style_sci", lang),
            "cinema": t("img_style_cinema", lang),
            "art": t("img_style_art", lang),
        }
        with c1:
            sel_style = st.selectbox(
                t("img_style_label", lang),
                options=style_keys,
                format_func=lambda k: style_labels[k],
            )
        with c2:
            sel_ratio = st.selectbox(
                t("img_ratio_label", lang),
                options=list(ASPECT_RATIOS.keys()),
            )
        with c3:
            engine_keys = ["auto", "local"]
            engine_labels = {
                "auto": t("img_engine_auto", lang),
                "local": t("img_engine_local", lang),
            }
            sel_engine = st.selectbox(
                t("img_engine_label", lang),
                options=engine_keys,
                format_func=lambda k: engine_labels[k],
            )
        with c4:
            sel_seed = st.number_input(
                t("img_seed_label", lang),
                min_value=0,
                max_value=999999,
                value=0,
                step=1,
            )

        with st.expander(t("img_api_expander", lang), expanded=False):
            a1, a2, a3 = st.columns([1.8, 1.4, 1.0])
            api_url = a1.text_input(
                t("img_api_url", lang),
                value=os.getenv("IMAGE_API_URL", "https://api.openai.com/v1/images/generations"),
            )
            api_key = a2.text_input(
                t("img_api_key", lang),
                value=os.getenv("IMAGE_API_KEY", os.getenv("OPENAI_API_KEY", "")),
                type="password",
            )
            api_model = a3.text_input(
                t("img_api_model", lang),
                value=os.getenv("IMAGE_API_MODEL", "dall-e-3"),
            )

        submitted = st.form_submit_button(
            t("img_generate_btn", lang),
            type="primary",
            use_container_width=True,
        )

    if submitted:
        st.session_state["img_prompt_draft"] = prompt_text
        if not prompt_text.strip():
            st.warning(t("img_empty_prompt", lang))
        else:
            width, height = ASPECT_RATIOS[sel_ratio]
            effective_seed = int(sel_seed) if int(sel_seed) > 0 else random.randint(1, 999999)
            with st.spinner(t("img_spinner", lang)):
                img_bytes, source_label = generate_image_bytes(
                    prompt=prompt_text,
                    style_key=sel_style,
                    width=width,
                    height=height,
                    engine_mode=sel_engine,
                    seed=effective_seed,
                    api_url=api_url,
                    api_key=api_key,
                    api_model=api_model,
                    lang=lang,
                )
            st.session_state["generated_images"].insert(
                0,
                {
                    "bytes": img_bytes,
                    "prompt": prompt_text.strip(),
                    "source": source_label,
                    "width": width,
                    "height": height,
                    "seed": effective_seed,
                },
            )
            # Limiter la galerie en mémoire aux 8 dernières images
            st.session_state["generated_images"] = st.session_state["generated_images"][:8]

    # Affichage de la dernière image générée + galerie de session
    gallery = st.session_state["generated_images"]
    if gallery:
        latest = gallery[0]
        st.subheader(t("img_result_heading", lang))
        img_col, info_col = st.columns([1.8, 1.0], gap="large")
        with img_col:
            st.image(latest["bytes"], use_container_width=True)
        with info_col:
            st.markdown(
                f"""
<div class="sci-card">
  <h3>Prompt</h3>
  <p>{html.escape(latest["prompt"])}</p>
</div>
""",
                unsafe_allow_html=True,
            )
            st.caption(
                t(
                    "img_meta_caption",
                    lang,
                    source=latest["source"],
                    width=latest["width"],
                    height=latest["height"],
                    seed=latest["seed"],
                )
            )
            st.download_button(
                label=t("img_download_btn", lang),
                data=latest["bytes"],
                file_name=f"exoplanet_gen_{latest['seed']}.png",
                mime="image/png",
                type="primary",
                use_container_width=True,
                key=f"dl_latest_img_{latest['seed']}",
            )

        if len(gallery) > 1:
            st.divider()
            gh_left, gh_right = st.columns([3.0, 1.0])
            with gh_left:
                st.subheader(t("img_gallery_heading", lang, count=len(gallery) - 1))
            with gh_right:
                if st.button(t("img_clear_gallery", lang), use_container_width=True, key="btn_clear_img_gallery"):
                    st.session_state["generated_images"] = []
                    st.rerun()

            grid_cols = st.columns(3)
            for idx, item in enumerate(gallery[1:]):
                with grid_cols[idx % 3]:
                    st.image(item["bytes"], use_container_width=True)
                    st.caption(item["prompt"][:95] + ("…" if len(item["prompt"]) > 95 else ""))
                    st.download_button(
                        label=t("img_download_btn", lang),
                        data=item["bytes"],
                        file_name=f"exoplanet_gen_{item['seed']}.png",
                        mime="image/png",
                        use_container_width=True,
                        key=f"dl_gal_img_{idx}_{item['seed']}",
                    )
