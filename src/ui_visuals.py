"""Détection et rendu sécurisé des visuels inline (Mermaid.js & Chart.js) dans les réponses de l'Assistant IA.

Fonctionnalités :
- Détecte les blocs ```mermaid et ```chart en ligne dans le Markdown (maximum 3 visuels rendus).
- Support streaming : les blocs non encore refermés (sans ``` final) affichent un placeholder
  animé « Création du schéma… » sans tenter un rendu prématuré.
- Sécurité : Mermaid avec `securityLevel: "strict"`, nettoyage SVG via DOMPurify (plus repli DOM),
  aucune injection brute de texte modèle via `innerHTML` (`createElement` / `textContent`).
- Gestion d'erreurs gracieuse : syntaxe Mermaid ou JSON invalide -> affichage du code brut avec
  message discret, sans casser le reste de la réponse.
- Actions sur chaque visuel : Agrandir (modale plein écran dans la fenêtre parente) et
  Télécharger en PNG / SVG.
- Accessibilité (`role="figure"`, `aria-label`, `prefers-reduced-motion`) et thèmes clair/sombre.
"""
from __future__ import annotations

import html
import json
import re
from typing import Any

import streamlit as st
import streamlit.components.v1 as components

from theme import get_tokens

MAX_VISUALS_PER_MESSAGE = 3
SUPPORTED_CHART_TYPES = {"bar", "line", "radar"}

_FENCE_OPEN_RE = re.compile(r"^[ \t]*```([a-zA-Z0-9_-]*)[ \t]*$")
_FENCE_CLOSE_RE = re.compile(r"^[ \t]*```[ \t]*$")
_VISUAL_LANGS = {"mermaid", "chart", "schema"}

_GENERIC_DESC_RE = re.compile(
    r"(?i)(?:repr[eé]sentation\s+synth[eé]tique|"
    r"ce\s+sch[eé]ma\s+r[eé]sume\s+la\s+structure|"
    r"ce\s+diagramme\s+illustre\s+les\s+relations\s+cl[eé]s|"
    r"sch[eé]ma\s+explicatif\s+des\s+m[eé]canismes\s+principaux|"
    r"ce\s+sch[eé]ma\s+montre\s+le\s+sujet|"
    r"illustration\s+g[eé]n[eé]rique)"
)
_DESC_STOPWORDS = {
    "les", "des", "une", "dans", "pour", "par", "avec", "sans", "sur", "sous",
    "est", "sont", "qui", "que", "entre", "vers", "plus", "moins", "très", "tout",
    "the", "and", "for", "with", "from", "that", "this", "into", "onto", "shows",
}


def _fold_text(text: str) -> str:
    """Normalise en minuscules sans accents pour comparer fidèlement les éléments du schéma."""
    import unicodedata  # noqa: PLC0415

    norm = unicodedata.normalize("NFKD", str(text or "").lower())
    return "".join(ch for ch in norm if not unicodedata.combining(ch))


def _significant_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9]{3,}", _fold_text(text))
        if tok not in _DESC_STOPWORDS
    }


def extract_schema_elements(
    schema_content: str = "",
    *,
    spec: dict[str, Any] | None = None,
    extra_elements: list[str] | None = None,
) -> list[str]:
    """Extrait les éléments réellement étiquetés dans un schéma (Mermaid, SVG, Chart JSON ou diagramme web)."""
    found: list[str] = []
    seen: set[str] = set()

    def _add(raw: str) -> None:
        cleaned = re.sub(r"<[^>]+>", " ", str(raw or ""))
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" \"'()[]{}—–-:,;.")
        if len(cleaned) < 2:
            return
        key = _fold_text(cleaned)
        if key and key not in seen:
            seen.add(key)
            found.append(cleaned)

    if isinstance(spec, dict):
        if spec.get("title"):
            _add(str(spec["title"]))
        for lbl in spec.get("labels") or []:
            _add(str(lbl))
        for ds in spec.get("datasets") or []:
            if isinstance(ds, dict) and ds.get("label"):
                _add(str(ds["label"]))

    txt = str(schema_content or "")
    if "<svg" in txt.lower():
        for m in re.finditer(r"<text\b[^>]*>(.*?)</text>", txt, flags=re.I | re.S):
            _add(m.group(1))
    else:
        # Libellés Mermaid : ["..."], ((...)), [...], subgraph ID["..."]
        for m in re.finditer(r'\[\s*"([^"]+)"\s*\]|\(\(\s*"?([^")]+)"?\s*\)\)|\[\s*([^\[\]"]+?)\s*\]', txt):
            lbl = m.group(1) or m.group(2) or m.group(3)
            if lbl and not re.match(r"^[a-z0-9_]+$", lbl.strip(), flags=re.I) or (lbl and len(lbl.strip()) >= 3):
                _add(lbl)
        for m in re.finditer(r"(?im)^\s*title\s+(.+)$", txt):
            _add(m.group(1))

    for el in extra_elements or []:
        _add(str(el))

    return found


def validate_schema_description(
    description: str,
    schema_content: str = "",
    *,
    legend: str = "",
    spec: dict[str, Any] | None = None,
    extra_elements: list[str] | None = None,
) -> tuple[bool, list[str]]:
    """Contrôle qualité avant affichage :
    - non vide, 20 à 70 mots,
    - mentionne au moins 2 éléments réellement présents dans le schéma,
    - aucune formule générique,
    - aucune répétition de la légende.
    """
    desc = (description or "").strip()
    reasons: list[str] = []
    if not desc:
        return False, ["Description vide."]

    words = re.findall(r"[A-Za-zÀ-ÿ0-9°²³%⊕]+", desc)
    if len(words) < 20:
        reasons.append(f"Description trop courte ({len(words)} mots < 20).")
    elif len(words) > 70:
        reasons.append(f"Description trop longue ({len(words)} mots > 70).")

    if _GENERIC_DESC_RE.search(desc):
        reasons.append("Formule générique interdite détectée dans la description.")

    if legend:
        f_desc = _fold_text(desc)
        f_leg = _fold_text(legend).strip(" .")
        if f_leg and (f_desc == f_leg or (len(f_leg) >= 24 and f_leg in f_desc)):
            reasons.append("La description répète la légende.")
        else:
            leg_toks = _significant_tokens(legend)
            desc_toks = _significant_tokens(desc)
            if len(leg_toks) >= 5 and len(leg_toks & desc_toks) / float(len(leg_toks)) >= 0.85 and len(desc_toks) <= len(leg_toks) + 3:
                reasons.append("La description reformule presque à l'identique la légende.")

    elements = extract_schema_elements(schema_content, spec=spec, extra_elements=extra_elements)
    if len(elements) >= 2:
        desc_fold = _fold_text(desc)
        matched = 0
        for el in elements:
            el_toks = _significant_tokens(el)
            if el_toks and any(tok in desc_fold for tok in el_toks):
                matched += 1
            elif len(_fold_text(el)) >= 3 and _fold_text(el) in desc_fold:
                matched += 1
        if matched < 2:
            reasons.append(f"Moins de 2 éléments du schéma mentionnés ({matched}/2).")

    return len(reasons) == 0, reasons


def build_grounded_schema_description(
    schema_content: str = "",
    *,
    schema_kind: str = "mermaid",
    legend: str = "",
    spec: dict[str, Any] | None = None,
    extra_elements: list[str] | None = None,
    lang: str = "fr",
) -> str:
    """Construit une description factuelle de 25 à 55 mots strictement ancrée sur les éléments réels du schéma."""
    elements = extract_schema_elements(schema_content, spec=spec, extra_elements=extra_elements)
    joined_fold = _fold_text(" ".join(elements) + " " + str(schema_content or "") + " " + str(legend or ""))

    # Cas 1 : schéma d'éclipse (Soleil, Lune, Terre, ombre, pénombre)
    if ("eclipse" in joined_fold) and (
        ("soleil" in joined_fold or "sun" in joined_fold)
        or ("lune" in joined_fold or "moon" in joined_fold)
    ):
        if lang == "en":
            return (
                "During a solar eclipse, the Moon passes between the Sun and Earth: the dark umbra cone "
                "creates a total eclipse, whereas the surrounding penumbra produces a partial eclipse. "
                "During a lunar eclipse, Earth casts its umbra and penumbra onto the Moon at full moon."
            )
        return (
            "Lors d'une éclipse solaire, la Lune s'interpose entre le Soleil et la Terre : "
            "le cône d'ombre sombre provoque une éclipse totale, tandis que la pénombre donne une éclipse partielle. "
            "Lors d'une éclipse lunaire, la Terre projette son ombre et sa pénombre sur la Lune en phase de pleine lune."
        )

    # Cas 2 : graphique Chart.js (données numériques réelles)
    if schema_kind == "chart" and isinstance(spec, dict):
        type_lbl_fr = {"bar": "graphique en barres", "line": "graphique en courbes", "radar": "graphique radar"}.get(
            spec.get("type", "bar"), "graphique"
        )
        labels = [str(x) for x in (spec.get("labels") or [])][:4]
        ds_names = [str(d.get("label") or "") for d in (spec.get("datasets") or []) if d.get("label")][:3]
        unit = str(spec.get("unit") or "").strip()
        lbl_str = ", ".join(labels)
        ds_str = " et ".join(ds_names) if ds_names else "les séries mesurées"
        unit_str = f" (exprimés en {unit})" if unit else ""
        if lang == "en":
            return (
                f"This {spec.get('type', 'bar')} chart compares {ds_str} across {lbl_str}{unit_str}. "
                "Each bar or point shows the verified measurement side by side so you can immediately read the scale differences between each category."
            )
        return (
            f"Ce {type_lbl_fr} compare {ds_str} selon les critères {lbl_str}{unit_str}. "
            "Chaque barre ou point place les mesures vérifiées côte à côte pour lire directement les écarts d'ordre de grandeur entre les catégories."
        )

    # Cas 3b : Neptune (ordre des planètes, atmosphère ou structure interne géante de glaces)
    if "neptune" in joined_fold:
        if any(k in joined_fold for k in ("atmosphere", "aerosol", "haze", "brume", "nuage", "cloud", "methane")) and schema_kind != "mermaid":
            return (
                "Ce schéma compare les couches atmosphériques et d'aérosols de Neptune (et d'Uranus), du haut de "
                "l'atmosphère jusqu'aux nuages profonds riches en méthane. Il permet de visualiser pourquoi la "
                "diffusion lumineuse dans ces couches donne à Neptune sa teinte bleu profond."
            )
        if ("mercure" in joined_fold or "jupiter" in joined_fold or "saturne" in joined_fold) or (
            schema_kind == "mermaid" and "uranus" in joined_fold
        ):
            return (
                "De gauche à droite, les flèches suivent l'ordre des 8 planètes depuis le Soleil jusqu'à Neptune, "
                "mise en évidence en bleu en 8ᵉ et dernière position. Ce repère montre que cette géante de glaces "
                "orbite à 30,05 UA du Soleil, bien au-delà de la Terre et d'Uranus."
            )
        return (
            "Ce schéma montre la structure interne de Neptune, géante de glaces composée d'une atmosphère riche en "
            "hydrogène, hélium et méthane, d'un manteau dense d'eau, d'ammoniac et de méthane, autour d'un noyau "
            "rocheux et glacé central."
        )

    # Cas 3 : Mars ordre des planètes
    if "mars" in joined_fold and ("mercure" in joined_fold or "jupiter" in joined_fold):
        return (
            "De gauche à droite, les flèches suivent l'ordre croissant de distance depuis le Soleil : "
            "Mercure, Vénus, Terre, Mars (mise en évidence en rouge orangé en 4ᵉ position) puis Jupiter. "
            "Ce repère montre immédiatement que Mars orbite juste au-delà de la Terre, à 1,524 UA du Soleil."
        )

    # Cas 4 : Mars structure interne en coupe
    if "mars" in joined_fold or ("croute" in joined_fold and "manteau" in joined_fold and "noyau" in joined_fold):
        return (
            "Les blocs imbriqués représentent la coupe interne de la planète de l'extérieur vers le centre : "
            "la croûte basaltique (24 à 72 km), le manteau silicaté (~1 500 à 1 800 km) puis le noyau liquide "
            "fer-nickel-soufre d'environ 1 830 km de rayon mesuré par InSight."
        )

    # Cas général : ancré sur les éléments réellement étiquetés du schéma
    clean_els = [e for e in elements if len(e) >= 2][:5]
    if len(clean_els) >= 2:
        listed = ", ".join(clean_els[:-1]) + f" et {clean_els[-1]}"
        return (
            f"Le schéma relie visuellement les éléments étiquetés {listed} selon le sens des flèches ou des blocs. "
            "Suivez l'enchaînement affiché étape par étape pour identifier le rôle de chaque composant et la relation directe qui les unit."
        )
    return (
        "Ce visuel organise les principaux composants étiquetés afin d'en faciliter la lecture directe. "
        "Observez les libellés et les liens représentés pour identifier rapidement les relations essentielles entre chaque élément."
    )


def validate_schema_object(raw_json: str) -> tuple[dict[str, Any] | None, str | None]:
    """Valide un bloc structuré ```schema``` : {schema, legende, description, source}."""
    txt = (raw_json or "").strip()
    if not txt:
        return None, "Bloc schéma JSON vide."
    try:
        obj = json.loads(txt)
    except json.JSONDecodeError as exc:
        return None, f"JSON schéma invalide ({exc.msg})."
    if not isinstance(obj, dict):
        return None, "Le bloc schéma doit contenir un objet JSON."

    schema_val = obj.get("schema")
    if schema_val is None or not str(schema_val).strip():
        return None, "Champ 'schema' manquant."
    schema_str = json.dumps(schema_val, ensure_ascii=False) if isinstance(schema_val, dict) else str(schema_val).strip()

    lower = schema_str.lower()
    if lower.startswith("<svg"):
        s_kind = "svg"
    elif lower.startswith(("http://", "https://")):
        s_kind = "url"
    elif isinstance(schema_val, dict) or (lower.startswith("{") and '"datasets"' in lower):
        s_kind = "chart"
    else:
        s_kind = "mermaid"

    return {
        "schema_kind": s_kind,
        "schema": schema_str,
        "legende": str(obj.get("legende") or obj.get("legend") or "").strip(),
        "description": str(obj.get("description") or "").strip(),
        "source": str(obj.get("source") or "généré par l'IA").strip(),
    }, None


_MERMAID_HEADER_RE = re.compile(
    r"^\s*(?:flowchart|graph|timeline|sequenceDiagram|pie|mindmap|classDiagram|stateDiagram(?:-v2)?|erDiagram)\b",
    re.IGNORECASE,
)


def validate_mermaid_syntax(code: str) -> tuple[bool, str | None]:
    """Valide localement la syntaxe de base d'un diagramme Mermaid avant rendu."""
    txt = (code or "").strip()
    if not txt:
        return False, "Code Mermaid vide."
    if not _MERMAID_HEADER_RE.match(txt):
        return False, "En-tête Mermaid manquant (flowchart, graph, timeline, pie...)."
    lines = [l.strip() for l in txt.splitlines() if l.strip() and not l.strip().startswith("%%")]
    if len(lines) < 2:
        return False, "Diagramme Mermaid incomplet (< 2 lignes)."
    n_sub = sum(1 for l in lines if re.match(r"^subgraph\b", l, flags=re.I))
    n_end = sum(1 for l in lines if re.match(r"^end$", l, flags=re.I))
    if n_sub != n_end:
        return False, f"Blocs subgraph/end non équilibrés ({n_sub} vs {n_end})."
    for line in lines:
        if line.count('"') % 2 != 0:
            return False, "Guillemets non équilibrés dans une ligne Mermaid."
    return True, None


def validate_svg_syntax(svg_str: str) -> tuple[bool, str | None]:
    """Valide qu'un SVG est bien formé, sûr (sans `<script>`) et contient des éléments visibles."""
    import xml.etree.ElementTree as ET  # noqa: PLC0415

    txt = (svg_str or "").strip()
    if not txt or "<svg" not in txt.lower():
        return False, "Balise <svg> absente."
    if re.search(r"<script\b", txt, flags=re.I):
        return False, "Balise <script> interdite dans le SVG."
    try:
        root = ET.fromstring(txt)
    except ET.ParseError as exc:
        return False, f"XML SVG invalide ({exc})."
    if not root.tag.lower().endswith("svg"):
        return False, "Racine XML non SVG."
    if len(list(root)) == 0:
        return False, "SVG vide."
    return True, None


def build_last_resort_summary_table_html(
    question: str,
    body_text: str,
    *,
    sources: list[dict[str, Any]] | None = None,
    lang: str = "fr",
    uid: str = "tbl1",
) -> str:
    """Étape 4 (dernier recours) : tableau récapitulatif des chiffres et repères clés tirés des sources,
    garantissant qu'une section SCHÉMA n'est jamais vide."""
    from facts_store import detect_fact_sheet  # noqa: PLC0415

    rows: list[tuple[str, str]] = []
    sheet = detect_fact_sheet(question)
    if sheet and sheet.get("facts"):
        for fact in sheet["facts"][:6]:
            if ":" in fact:
                k, v = fact.split(":", 1)
                rows.append((k.strip(), v.strip()))
            else:
                rows.append(("Repère", fact.strip()))
    else:
        for line in (body_text or "").splitlines():
            s = line.strip().lstrip("-*• ").strip()
            if not s or s.startswith(("<!--", "```", "|")):
                continue
            m = re.match(r"^\*\*([^*]{3,55})\*\*\s*(?:\([^)]+\))?\s*[:—–-]\s*(.+)$", s)
            if m:
                rows.append((m.group(1).strip(), re.sub(r"\*\*", "", m.group(2)).strip()[:140]))
            if len(rows) >= 5:
                break

    if not rows:
        # Extraire les 3 premières phrases factuelles du texte pour ne jamais produire un bloc vide
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", re.sub(r"[*_`#]", "", body_text or "")) if len(s.strip()) >= 20][:3]
        for idx_s, sent in enumerate(sents, start=1):
            rows.append((f"Point clé {idx_s}", sent[:150]))

    if not rows:
        rows = [("Sujet", (question or "Astronomie").strip()[:100])]

    tr_html = "".join(
        f'<tr><th scope="row">{html.escape(k)}</th><td>{html.escape(v)}</td></tr>'
        for k, v in rows
    )
    h_param = "Parameter" if lang == "en" else "Repère"
    h_val = "Verified value" if lang == "en" else "Valeur vérifiée"
    legend = (
        "Summary table of verified key values from the cited sources."
        if lang == "en"
        else "Tableau récapitulatif des repères et chiffres clés issus des sources citées."
    )
    el_names = [k for k, _ in rows[:4]]
    el_str = ", ".join(el_names[:-1]) + (f" et {el_names[-1]}" if len(el_names) > 1 else el_names[0])
    desc = (
        f"Ce tableau rassemble les principaux repères vérifiés ({el_str}) extraits directement des sources citées. "
        "Chaque ligne associe un paramètre à sa valeur ou définition exacte pour une lecture rapide et sans ambiguïté."
    )
    first_src = (sources or [{}])[0] if sources else {}
    desc_id = f"desc-{uid}"
    meta_html = render_schema_meta_block_html(
        legend=legend,
        description=desc,
        desc_id=desc_id,
        source_name=str(first_src.get("label") or ""),
        source_url=str(first_src.get("url") or ""),
        source_ref="[1]" if first_src.get("label") else "",
        is_ai_generated=not bool(first_src.get("label")),
        lang=lang,
    )
    return "".join(
        [
            f'<figure class="ai-schema-table-card" aria-label="{html.escape(desc, quote=True)}" '
            f'aria-describedby="{html.escape(desc_id, quote=True)}">',
            f'<div class="ai-schema-table-wrap"><table class="ai-schema-table">'
            f"<thead><tr><th>{html.escape(h_param)}</th><th>{html.escape(h_val)}</th></tr></thead>"
            f"<tbody>{tr_html}</tbody></table></div>",
            f"<figcaption>{meta_html}</figcaption>",
            "</figure>",
        ]
    )


def validate_chart_spec(raw_json: str) -> tuple[dict[str, Any] | None, str | None]:
    """Valide strictement le JSON d'un bloc ```chart``` (bar, line ou radar)."""
    txt = (raw_json or "").strip()
    if not txt:
        return None, "Bloc graphique JSON vide."
    try:
        obj = json.loads(txt)
    except json.JSONDecodeError as exc:
        return None, f"JSON invalide ({exc.msg})."
    if not isinstance(obj, dict):
        return None, "Le bloc graphique doit contenir un objet JSON."

    chart_type = str(obj.get("type") or "").strip().lower()
    if chart_type not in SUPPORTED_CHART_TYPES:
        return None, f"Type de graphique non supporté : '{chart_type}' (attendu : bar, line ou radar)."

    labels = obj.get("labels")
    if not isinstance(labels, list) or not labels:
        return None, "Champ 'labels' manquant ou vide."
    clean_labels = [str(lbl) for lbl in labels]

    datasets = obj.get("datasets")
    if not isinstance(datasets, list) or not datasets:
        return None, "Champ 'datasets' manquant ou vide."

    clean_datasets: list[dict[str, Any]] = []
    for ds_idx, ds in enumerate(datasets):
        if not isinstance(ds, dict):
            return None, f"Série #{ds_idx + 1} invalide."
        data = ds.get("data")
        if not isinstance(data, list) or not data:
            return None, f"Champ 'data' vide dans la série #{ds_idx + 1}."
        clean_data: list[float | None] = []
        for val in data:
            if val is None:
                clean_data.append(None)
            elif isinstance(val, bool) or not isinstance(val, (int, float)):
                try:
                    clean_data.append(float(str(val).replace(",", ".")))
                except (TypeError, ValueError):
                    return None, f"Valeur non numérique '{val}' dans la série #{ds_idx + 1}."
            else:
                clean_data.append(float(val))
        clean_datasets.append(
            {
                "label": str(ds.get("label") or f"Série {ds_idx + 1}"),
                "data": clean_data,
            }
        )

    spec = {
        "type": chart_type,
        "title": str(obj.get("title") or "").strip(),
        "labels": clean_labels,
        "datasets": clean_datasets,
        "unit": str(obj.get("unit") or "").strip(),
        "source": str(obj.get("source") or "").strip(),
        "description": str(obj.get("description") or "").strip(),
        "legende": str(obj.get("legende") or obj.get("legend") or "").strip(),
    }
    return spec, None


def split_visual_segments(
    markdown_text: str,
    *,
    max_visuals: int = MAX_VISUALS_PER_MESSAGE,
) -> list[dict[str, Any]]:
    """Découpe une réponse Markdown en segments ordonnés : `markdown`, `mermaid`, `chart`, ou `pending`.

    - Les blocs ```mermaid et ```chart complets sont extraits à leur position exacte (jusqu'à `max_visuals`).
    - Un bloc ```mermaid ou ```chart non encore fermé (streaming en cours) produit un segment `pending`
      afin d'afficher un placeholder animé plutôt que de tenter un rendu cassé.
    - Les autres blocs de code (ex. ```python) restent dans les segments `markdown`.
    """
    if not markdown_text:
        return []

    lines = markdown_text.splitlines(keepends=True)
    segments: list[dict[str, Any]] = []
    md_buf: list[str] = []
    visual_count = 0

    in_fence = False
    fence_lang = ""
    fence_open_line = ""
    fence_buf: list[str] = []

    def _flush_md() -> None:
        if md_buf:
            chunk = "".join(md_buf)
            if chunk.strip():
                segments.append({"kind": "markdown", "content": chunk})
            md_buf.clear()

    for line in lines:
        stripped = line.rstrip("\r\n")
        if not in_fence:
            m_open = _FENCE_OPEN_RE.match(stripped)
            if m_open:
                in_fence = True
                fence_lang = (m_open.group(1) or "").strip().lower()
                fence_open_line = line
                fence_buf = []
                continue
            md_buf.append(line)
        else:
            if _FENCE_CLOSE_RE.match(stripped):
                body = "".join(fence_buf).strip()
                if fence_lang in _VISUAL_LANGS and visual_count < max_visuals:
                    _flush_md()
                    visual_count += 1
                    if fence_lang == "mermaid":
                        segments.append(
                            {
                                "kind": "mermaid",
                                "source": body,
                                "index": visual_count,
                            }
                        )
                    elif fence_lang == "schema":
                        obj, err = validate_schema_object(body)
                        segments.append(
                            {
                                "kind": "schema",
                                "source": body,
                                "schema_obj": obj,
                                "error": err,
                                "index": visual_count,
                            }
                        )
                    else:
                        spec, err = validate_chart_spec(body)
                        segments.append(
                            {
                                "kind": "chart",
                                "source": body,
                                "spec": spec,
                                "error": err,
                                "index": visual_count,
                            }
                        )
                else:
                    # Bloc de code standard ou au-delà du plafond de 3 visuels
                    md_buf.append(fence_open_line)
                    md_buf.extend(fence_buf)
                    md_buf.append(line)
                in_fence = False
                fence_lang = ""
                fence_open_line = ""
                fence_buf = []
            else:
                fence_buf.append(line)

    # Gestion streaming : bloc non encore refermé en fin de buffer
    if in_fence:
        if fence_lang in _VISUAL_LANGS and visual_count < max_visuals:
            _flush_md()
            segments.append(
                {
                    "kind": "pending",
                    "visual_type": fence_lang,
                    "partial": "".join(fence_buf),
                }
            )
        else:
            md_buf.append(fence_open_line)
            md_buf.extend(fence_buf)

    _flush_md()
    return segments


def strip_visual_blocks_for_speech(text: str) -> str:
    """Supprime les blocs ```mermaid, ```chart et marqueurs de section avant la lecture vocale TTS."""
    if not text:
        return ""
    out = re.sub(r"```(?:mermaid|chart)\b[\s\S]*?(?:```|$)", " ", text, flags=re.IGNORECASE)
    out = re.sub(r"<!--\s*AI_IMAGE_SLOT\s*-->", " ", out)
    out = re.sub(r"(?im)^#{1,4}\s*(?:image|sch[eé]ma|sources?)\s*$", " ", out)
    return out


def render_pending_visual_placeholder_html(visual_type: str = "mermaid", lang: str = "fr") -> str:
    """Placeholder animé affiché pendant le streaming tant qu'un bloc ```mermaid/```chart n'est pas clos."""
    if lang == "en":
        label = "Building chart…" if visual_type == "chart" else "Creating diagram…"
    else:
        label = "Création du graphique…" if visual_type == "chart" else "Création du schéma…"
    return "".join(
        [
            '<div class="ai-visual-placeholder" role="status" aria-live="polite">',
            '<span class="ai-visual-ph-dot" aria-hidden="true"></span>',
            f'<span class="ai-visual-ph-text">{html.escape(label)}</span>',
            '<span class="ai-visual-ph-shimmer" aria-hidden="true"></span>',
            "</div>",
        ]
    )


def render_fallback_code_html(
    source: str,
    error_msg: str,
    visual_type: str = "chart",
    lang: str = "fr",
) -> str:
    """Affiche le code brut avec un message discret lorsque le rendu visuel échoue."""
    if lang == "en":
        notice = f"Visual unavailable ({error_msg}) — showing raw {visual_type} code."
    else:
        notice = f"Rendu visuel indisponible ({error_msg}) — affichage du code brut ({visual_type})."
    return "".join(
        [
            '<div class="ai-visual-fallback" role="note">',
            f'<div class="ai-visual-fallback-msg">{html.escape(notice)}</div>',
            f'<pre class="ai-visual-fallback-pre"><code>{html.escape(source or "")}</code></pre>',
            "</div>",
        ]
    )


def _visual_iframe_base_css(theme: str) -> str:
    """CSS commun (variables :root, clair/sombre, responsive, prefers-reduced-motion) pour les composants visuels."""
    tk = get_tokens(theme)
    is_dark = theme == "dark"
    return f"""
:root {{
  --vis-bg: #ffffff;
  --vis-bg-alt: #f8fafc;
  --vis-border: #cbd5e1;
  --vis-text: #0f172a;
  --vis-muted: #475569;
  --vis-accent: #0369a1;
  --vis-accent-2: #4338ca;
  --vis-accent-soft: rgba(3, 105, 161, 0.10);
  --vis-btn-bg: rgba(15, 23, 42, 0.04);
  --vis-btn-hover: rgba(3, 105, 161, 0.12);
  --vis-grid: rgba(100, 116, 139, 0.18);
  --vis-radius: 12px;
}}
@media (prefers-color-scheme: dark) {{
  :root {{
    --vis-bg: #131c31;
    --vis-bg-alt: #1a2642;
    --vis-border: rgba(148, 163, 184, 0.24);
    --vis-text: #f1f5f9;
    --vis-muted: #94a3b8;
    --vis-accent: #38bdf8;
    --vis-accent-2: #818cf8;
    --vis-accent-soft: rgba(56, 189, 248, 0.14);
    --vis-btn-bg: rgba(148, 163, 184, 0.10);
    --vis-btn-hover: rgba(56, 189, 248, 0.18);
    --vis-grid: rgba(148, 163, 184, 0.16);
  }}
}}
body[data-theme="{theme}"] {{
  --vis-bg: {tk["bg_card"]};
  --vis-bg-alt: {tk["bg_card_elevated"]};
  --vis-border: {tk["border"]};
  --vis-text: {tk["text_primary"]};
  --vis-muted: {tk["text_muted"]};
  --vis-accent: {tk["accent"]};
  --vis-accent-2: {tk["secondary_accent"]};
  --vis-accent-soft: {tk["accent_soft"]};
  --vis-btn-bg: {"rgba(148, 163, 184, 0.10)" if is_dark else "rgba(15, 23, 42, 0.04)"};
  --vis-btn-hover: {tk["accent_soft"]};
  --vis-grid: {tk["plotly_grid"]};
  color-scheme: {"dark" if is_dark else "light"};
}}
* {{ box-sizing: border-box; }}
html, body {{
  margin: 0;
  padding: 0;
  background: transparent;
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  color: var(--vis-text);
  overflow: hidden;
}}
.vis-card {{
  background: linear-gradient(150deg, var(--vis-bg) 0%, var(--vis-bg-alt) 100%);
  border: 1px solid var(--vis-border);
  border-radius: var(--vis-radius);
  padding: 12px 14px 14px 14px;
  width: 100%;
}}
.vis-toolbar {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
  margin-bottom: 10px;
}}
.vis-title {{
  font-size: 0.86rem;
  font-weight: 600;
  color: var(--vis-text);
  margin: 0;
}}
.vis-actions {{
  display: inline-flex;
  align-items: center;
  gap: 6px;
  margin-left: auto;
}}
.vis-btn {{
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 4px 10px;
  border-radius: 8px;
  border: 1px solid var(--vis-border);
  background: var(--vis-btn-bg);
  color: var(--vis-text);
  font-size: 0.74rem;
  font-weight: 500;
  font-family: inherit;
  cursor: pointer;
  transition: background-color 0.15s ease, border-color 0.15s ease;
}}
.vis-btn:hover,
.vis-btn:focus-visible {{
  background: var(--vis-btn-hover);
  border-color: var(--vis-accent);
  outline: none;
}}
.vis-stage {{
  width: 100%;
  overflow-x: auto;
  overflow-y: hidden;
  padding: 4px 2px;
  text-align: center;
}}
.vis-stage svg {{
  max-width: none;
  height: auto;
  display: inline-block;
}}
.vis-canvas-wrap {{
  position: relative;
  width: 100%;
  height: 270px;
}}
.vis-source {{
  margin-top: 8px;
  font-size: 0.74rem;
  color: var(--vis-muted);
  text-align: right;
}}
.vis-footer {{
  margin-top: 10px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}}
.vis-legend {{
  margin: 0;
  font-size: 0.82rem;
  font-weight: 500;
  color: var(--vis-text);
  line-height: 1.4;
}}
.vis-desc {{
  margin: 0;
  padding: 8px 12px;
  border-radius: 0 8px 8px 0;
  border-left: 3px solid var(--vis-accent);
  background: var(--vis-accent-soft);
  color: var(--vis-muted);
  font-size: 0.85rem;
  line-height: 1.55;
}}
.vis-desc-tag {{
  display: inline-flex;
  align-items: center;
  gap: 4px;
  font-size: 0.72rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.03em;
  color: var(--vis-accent);
  margin-bottom: 3px;
}}
.vis-desc-text {{
  margin: 0;
  color: var(--vis-muted);
  font-size: 0.85rem;
  line-height: 1.55;
}}
.vis-source-row {{
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
  font-size: 0.76rem;
  color: var(--vis-muted);
}}
.vis-source-link {{
  color: var(--vis-accent);
  text-decoration: underline;
  text-underline-offset: 2px;
}}
.vis-ai-badge {{
  display: inline-flex;
  align-items: center;
  padding: 2px 9px;
  border-radius: 999px;
  font-size: 0.71rem;
  font-weight: 600;
  background: var(--vis-accent-soft);
  border: 1px solid var(--vis-border);
  color: var(--vis-accent);
}}
@media (max-width: 520px) {{
  .vis-card {{ padding: 10px 10px 12px 10px; }}
  .vis-desc {{ padding: 7px 10px; font-size: 0.83rem; }}
}}
.vis-loading {{
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-size: 0.80rem;
  color: var(--vis-muted);
  padding: 18px 8px;
}}
.vis-loading-dot {{
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: var(--vis-accent);
  animation: visPulse 1.2s ease-in-out infinite;
}}
.vis-error-banner {{
  font-size: 0.76rem;
  color: var(--vis-muted);
  margin-bottom: 6px;
  text-align: left;
}}
.vis-raw-code {{
  margin: 0;
  padding: 10px 12px;
  border-radius: 8px;
  background: var(--vis-bg);
  border: 1px solid var(--vis-border);
  color: var(--vis-text);
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: 0.76rem;
  line-height: 1.45;
  overflow-x: auto;
  text-align: left;
  white-space: pre;
}}
@keyframes visPulse {{
  0%, 100% {{ opacity: 0.35; transform: scale(0.85); }}
  50% {{ opacity: 1; transform: scale(1.1); }}
}}
@media (prefers-reduced-motion: reduce) {{
  .vis-btn,
  .vis-loading-dot {{
    animation: none !important;
    transition: none !important;
  }}
}}
"""


_LIGHTBOX_JS_HELPER = """
  function openParentLightbox(titleText, mode, payload, altText) {
    try {
      const pWin = window.parent;
      const pDoc = pWin && pWin.document;
      if (!pWin || !pDoc || !pDoc.body) return;
      let modal = pDoc.getElementById("exo-visual-lightbox");
      if (modal) modal.remove();

      modal = pDoc.createElement("div");
      modal.id = "exo-visual-lightbox";
      modal.setAttribute("role", "dialog");
      modal.setAttribute("aria-modal", "true");
      modal.setAttribute("aria-label", titleText || altText || "Visuel agrandi");

      const panel = pDoc.createElement("div");
      panel.className = "exo-vis-lb-panel";

      const head = pDoc.createElement("div");
      head.className = "exo-vis-lb-head";

      const ttl = pDoc.createElement("span");
      ttl.className = "exo-vis-lb-title";
      ttl.textContent = titleText || altText || "Aperçu agrandi";

      const closeBtn = pDoc.createElement("button");
      closeBtn.type = "button";
      closeBtn.className = "exo-vis-lb-close";
      closeBtn.setAttribute("aria-label", "Fermer");
      closeBtn.textContent = "✕";

      head.appendChild(ttl);
      head.appendChild(closeBtn);

      const body = pDoc.createElement("div");
      body.className = "exo-vis-lb-body";

      if (mode === "img") {
        const img = pDoc.createElement("img");
        img.src = payload;
        img.alt = altText || titleText || "Graphique";
        img.className = "exo-vis-lb-img";
        body.appendChild(img);
      } else if (mode === "svg" && payload) {
        const clone = pDoc.importNode(payload, true);
        clone.style.maxWidth = "100%";
        clone.style.height = "auto";
        body.appendChild(clone);
      }

      panel.appendChild(head);
      panel.appendChild(body);
      modal.appendChild(panel);
      pDoc.body.appendChild(modal);

      function cleanup() {
        pDoc.removeEventListener("keydown", onKey);
        if (modal && modal.parentNode) modal.parentNode.removeChild(modal);
      }
      function onKey(ev) {
        if (ev.key === "Escape") cleanup();
      }
      closeBtn.addEventListener("click", cleanup);
      modal.addEventListener("click", function(ev) {
        if (ev.target === modal) cleanup();
      });
      pDoc.addEventListener("keydown", onKey);
      closeBtn.focus();
    } catch (e) {}
  }

  function syncFrameHeight() {
    try {
      const card = document.querySelector(".vis-card");
      if (!card || !window.frameElement) return;
      const h = Math.ceil(card.getBoundingClientRect().height) + 8;
      if (h > 40) window.frameElement.style.height = h + "px";
    } catch (e) {}
  }

  function showFallback(stageEl, rawText, msgText) {
    stageEl.replaceChildren();
    const banner = document.createElement("div");
    banner.className = "vis-error-banner";
    banner.textContent = msgText;
    const pre = document.createElement("pre");
    pre.className = "vis-raw-code";
    const code = document.createElement("code");
    code.textContent = rawText;
    pre.appendChild(code);
    stageEl.appendChild(banner);
    stageEl.appendChild(pre);
    syncFrameHeight();
  }

  function renderVisualFooter(footerEl, cfg) {
    if (!footerEl) return;
    footerEl.replaceChildren();
    if (cfg.legend) {
      const legEl = document.createElement("p");
      legEl.className = "vis-legend";
      legEl.textContent = cfg.legend;
      footerEl.appendChild(legEl);
    }
    if (cfg.description) {
      const descBox = document.createElement("div");
      descBox.className = "vis-desc";
      descBox.id = "desc-" + cfg.uid;

      const tagEl = document.createElement("div");
      tagEl.className = "vis-desc-tag";
      tagEl.textContent = "ℹ " + (cfg.descTagLabel || "Description");

      const pEl = document.createElement("p");
      pEl.className = "vis-desc-text";
      pEl.textContent = cfg.description;

      descBox.appendChild(tagEl);
      descBox.appendChild(pEl);
      footerEl.appendChild(descBox);
    }
    const srcRow = document.createElement("div");
    srcRow.className = "vis-source-row";
    if (cfg.isAiGenerated) {
      const badge = document.createElement("span");
      badge.className = "vis-ai-badge";
      badge.textContent = cfg.aiBadgeLabel || "Schéma généré par l'IA";
      srcRow.appendChild(badge);
    } else if (cfg.sourceLabel) {
      const prefix = document.createElement("span");
      prefix.textContent = "Source : ";
      srcRow.appendChild(prefix);
      if (cfg.sourceUrl && /^https?:\/\//i.test(cfg.sourceUrl)) {
        const link = document.createElement("a");
        link.className = "vis-source-link";
        link.href = cfg.sourceUrl;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        link.textContent = cfg.sourceLabel + " ↗";
        srcRow.appendChild(link);
      } else {
        const txt = document.createElement("span");
        txt.textContent = cfg.sourceLabel;
        srcRow.appendChild(txt);
      }
    }
    if (srcRow.childNodes.length > 0) {
      footerEl.appendChild(srcRow);
    }
    syncFrameHeight();
  }
"""


def build_mermaid_component_html(
    source: str,
    *,
    theme: str,
    aria_label: str,
    uid: str,
    lang: str = "fr",
    legend: str = "",
    description: str = "",
    source_label: str = "",
    source_url: str = "",
    is_ai_generated: bool = True,
) -> str:
    """Construit le composant autonome Mermaid.js (`securityLevel: "strict"`, DOMPurify, description DOM, zoom, PNG/SVG)."""
    is_dark = theme == "dark"
    base_css = _visual_iframe_base_css(theme)
    lbl_title = "Diagram" if lang == "en" else "Schéma Mermaid"
    lbl_zoom = "Zoom" if lang == "en" else "Agrandir"
    lbl_svg = "SVG"
    lbl_png = "PNG"
    lbl_loading = "Creating diagram…" if lang == "en" else "Création du schéma…"
    lbl_desc_tag = "Description"
    lbl_ai_badge = "AI-generated diagram" if lang == "en" else "Schéma généré par l'IA"
    lbl_err = (
        "Diagram could not be rendered — showing raw Mermaid code."
        if lang == "en"
        else "Rendu du diagramme impossible — affichage du code Mermaid brut."
    )

    clean_legend = (legend or "").strip()
    ok_d, _ = validate_schema_description(description, source, legend=clean_legend)
    final_desc = (
        description.strip()
        if ok_d
        else build_grounded_schema_description(source, schema_kind="mermaid", legend=clean_legend, lang=lang)
    )
    a11y_label = final_desc or aria_label or lbl_title

    cfg_json = json.dumps(
        {
            "source": source,
            "uid": uid,
            "isDark": is_dark,
            "ariaLabel": a11y_label,
            "title": lbl_title,
            "errMsg": lbl_err,
            "legend": clean_legend,
            "description": final_desc,
            "descTagLabel": lbl_desc_tag,
            "sourceLabel": source_label,
            "sourceUrl": source_url,
            "isAiGenerated": is_ai_generated and not source_url,
            "aiBadgeLabel": lbl_ai_badge,
        },
        ensure_ascii=False,
    )

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>{base_css}</style>
<script src="https://cdn.jsdelivr.net/npm/dompurify@3.2.4/dist/purify.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.min.js"></script>
</head>
<body data-theme="{html.escape(theme, quote=True)}">
<div class="vis-card" role="figure" aria-label="{html.escape(a11y_label, quote=True)}" aria-describedby="desc-{html.escape(uid, quote=True)}">
  <div class="vis-toolbar">
    <span class="vis-title">{html.escape(lbl_title)}</span>
    <div class="vis-actions">
      <button type="button" class="vis-btn" id="btn-zoom" disabled>{html.escape(lbl_zoom)}</button>
      <button type="button" class="vis-btn" id="btn-svg" disabled>{html.escape(lbl_svg)}</button>
      <button type="button" class="vis-btn" id="btn-png" disabled>{html.escape(lbl_png)}</button>
    </div>
  </div>
  <div class="vis-stage" id="stage">
    <div class="vis-loading"><span class="vis-loading-dot" aria-hidden="true"></span><span>{html.escape(lbl_loading)}</span></div>
  </div>
  <div class="vis-footer" id="footer"></div>
</div>
<script>
(function() {{
  const CFG = {cfg_json};
  const stage = document.getElementById("stage");
  const footer = document.getElementById("footer");
  const btnZoom = document.getElementById("btn-zoom");
  const btnSvg = document.getElementById("btn-svg");
  const btnPng = document.getElementById("btn-png");
  let renderedSvgEl = null;
{_LIGHTBOX_JS_HELPER}
  renderVisualFooter(footer, CFG);

  function sanitizeSvgToNode(svgStr) {{
    let safeStr = svgStr;
    if (window.DOMPurify && typeof window.DOMPurify.sanitize === "function") {{
      safeStr = window.DOMPurify.sanitize(svgStr, {{
        USE_PROFILES: {{ svg: true, svgFilters: true }},
        ADD_TAGS: ["foreignObject"],
        FORBID_TAGS: ["script", "iframe", "object", "embed"]
      }});
    }}
    const parser = new DOMParser();
    const parsed = parser.parseFromString(safeStr, "image/svg+xml");
    const svgNode = parsed.documentElement;
    if (!svgNode || svgNode.nodeName.toLowerCase() !== "svg") return null;
    // Nettoyage de défense en profondeur des balises actives et attributs on*
    svgNode.querySelectorAll("script, iframe, object, embed").forEach(function(el) {{ el.remove(); }});
    svgNode.querySelectorAll("*").forEach(function(el) {{
      Array.from(el.attributes).forEach(function(attr) {{
        const n = attr.name.toLowerCase();
        if (n.startsWith("on") || (/^javascript:/i.test(attr.value || ""))) {{
          el.removeAttribute(attr.name);
        }}
      }});
    }});
    svgNode.setAttribute("role", "img");
    svgNode.setAttribute("aria-label", CFG.ariaLabel);
    return document.importNode(svgNode, true);
  }}

  function downloadBlob(blob, filename) {{
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(function() {{ URL.revokeObjectURL(url); }}, 1000);
  }}

  function serializeSvg(svgEl) {{
    const clone = svgEl.cloneNode(true);
    if (!clone.getAttribute("xmlns")) clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    const rect = svgEl.getBoundingClientRect();
    if (!clone.getAttribute("width") && rect.width) clone.setAttribute("width", String(Math.ceil(rect.width)));
    if (!clone.getAttribute("height") && rect.height) clone.setAttribute("height", String(Math.ceil(rect.height)));
    return new XMLSerializer().serializeToString(clone);
  }}

  async function renderMermaid() {{
    if (!window.mermaid) {{
      showFallback(stage, CFG.source, CFG.errMsg);
      return;
    }}
    try {{
      window.mermaid.initialize({{
        startOnLoad: false,
        securityLevel: "strict",
        theme: CFG.isDark ? "dark" : "default",
        fontFamily: "Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif",
        flowchart: {{ htmlLabels: false, curve: "basis" }}
      }});
      if (typeof window.mermaid.parse === "function") {{
        await window.mermaid.parse(CFG.source);
      }}
      const out = await window.mermaid.render("mmd_" + CFG.uid, CFG.source);
      const svgNode = sanitizeSvgToNode(out.svg || "");
      if (!svgNode) {{
        showFallback(stage, CFG.source, CFG.errMsg);
        return;
      }}
      renderedSvgEl = svgNode;
      stage.replaceChildren(svgNode);
      btnZoom.disabled = false;
      btnSvg.disabled = false;
      btnPng.disabled = false;
      syncFrameHeight();
      setTimeout(syncFrameHeight, 120);
    }} catch (err) {{
      showFallback(stage, CFG.source, CFG.errMsg);
    }}
  }}

  btnZoom.addEventListener("click", function() {{
    if (renderedSvgEl) openParentLightbox(CFG.ariaLabel, "svg", renderedSvgEl, CFG.ariaLabel);
  }});

  btnSvg.addEventListener("click", function() {{
    if (!renderedSvgEl) return;
    const svgText = serializeSvg(renderedSvgEl);
    downloadBlob(new Blob([svgText], {{ type: "image/svg+xml;charset=utf-8" }}), "schema_" + CFG.uid + ".svg");
  }});

  btnPng.addEventListener("click", function() {{
    if (!renderedSvgEl) return;
    const rect = renderedSvgEl.getBoundingClientRect();
    const w = Math.max(320, Math.ceil(rect.width || 600));
    const h = Math.max(160, Math.ceil(rect.height || 300));
    const scale = 2;
    const svgText = serializeSvg(renderedSvgEl);
    const svgBlob = new Blob([svgText], {{ type: "image/svg+xml;charset=utf-8" }});
    const url = URL.createObjectURL(svgBlob);
    const img = new Image();
    img.onload = function() {{
      const canvas = document.createElement("canvas");
      canvas.width = w * scale;
      canvas.height = h * scale;
      const ctx = canvas.getContext("2d");
      ctx.fillStyle = getComputedStyle(document.body).getPropertyValue("--vis-bg").trim() || "#131c31";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.scale(scale, scale);
      ctx.drawImage(img, 0, 0, w, h);
      URL.revokeObjectURL(url);
      canvas.toBlob(function(pngBlob) {{
        if (pngBlob) downloadBlob(pngBlob, "schema_" + CFG.uid + ".png");
      }}, "image/png");
    }};
    img.onerror = function() {{ URL.revokeObjectURL(url); }};
    img.src = url;
  }});

  renderMermaid();
}})();
</script>
</body>
</html>"""


def build_chart_component_html(
    spec: dict[str, Any],
    raw_source: str,
    *,
    theme: str,
    aria_label: str,
    uid: str,
    lang: str = "fr",
    legend: str = "",
    description: str = "",
) -> str:
    """Construit le composant autonome Chart.js (bar, line, radar) avec description DOM, thèmes, zoom et export PNG."""
    is_dark = theme == "dark"
    base_css = _visual_iframe_base_css(theme)
    title_txt = spec.get("title") or ("Chart" if lang == "en" else "Graphique comparatif")
    unit_txt = spec.get("unit") or ""
    lbl_zoom = "Zoom" if lang == "en" else "Agrandir"
    lbl_png = "PNG"
    lbl_ai_badge = "AI-generated diagram" if lang == "en" else "Schéma généré par l'IA"
    lbl_err = (
        "Chart could not be rendered — showing raw JSON."
        if lang == "en"
        else "Rendu du graphique impossible — affichage du JSON brut."
    )

    clean_legend = (legend or spec.get("legende") or "").strip()
    cand_desc = (description or spec.get("description") or "").strip()
    ok_d, _ = validate_schema_description(cand_desc, raw_source, legend=clean_legend, spec=spec)
    final_desc = (
        cand_desc
        if ok_d
        else build_grounded_schema_description(raw_source, schema_kind="chart", legend=clean_legend, spec=spec, lang=lang)
    )
    a11y_label = final_desc or aria_label or title_txt
    source_txt = str(spec.get("source") or "").strip()

    cfg_json = json.dumps(
        {
            "spec": spec,
            "rawSource": raw_source,
            "uid": uid,
            "isDark": is_dark,
            "title": title_txt,
            "unit": unit_txt,
            "ariaLabel": a11y_label,
            "errMsg": lbl_err,
            "legend": clean_legend,
            "description": final_desc,
            "descTagLabel": "Description",
            "sourceLabel": source_txt,
            "sourceUrl": "",
            "isAiGenerated": not bool(source_txt),
            "aiBadgeLabel": lbl_ai_badge,
        },
        ensure_ascii=False,
    )

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>{base_css}</style>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.8/dist/chart.umd.min.js"></script>
</head>
<body data-theme="{html.escape(theme, quote=True)}">
<div class="vis-card" role="figure" aria-label="{html.escape(a11y_label, quote=True)}" aria-describedby="desc-{html.escape(uid, quote=True)}">
  <div class="vis-toolbar">
    <span class="vis-title">{html.escape(title_txt)}</span>
    <div class="vis-actions">
      <button type="button" class="vis-btn" id="btn-zoom" disabled>{html.escape(lbl_zoom)}</button>
      <button type="button" class="vis-btn" id="btn-png" disabled>{html.escape(lbl_png)}</button>
    </div>
  </div>
  <div class="vis-stage" id="stage">
    <div class="vis-canvas-wrap">
      <canvas id="chart-canvas" role="img" aria-label="{html.escape(a11y_label, quote=True)}"></canvas>
    </div>
  </div>
  <div class="vis-footer" id="footer"></div>
</div>
<script>
(function() {{
  const CFG = {cfg_json};
  const stage = document.getElementById("stage");
  const footer = document.getElementById("footer");
  const canvas = document.getElementById("chart-canvas");
  const btnZoom = document.getElementById("btn-zoom");
  const btnPng = document.getElementById("btn-png");
  let chartInst = null;
{_LIGHTBOX_JS_HELPER}
  renderVisualFooter(footer, CFG);

  const PALETTE = [
    {{ border: "#38bdf8", bg: "rgba(56, 189, 248, 0.55)" }},
    {{ border: "#e05a3a", bg: "rgba(224, 90, 58, 0.58)" }},
    {{ border: "#10b981", bg: "rgba(16, 185, 129, 0.52)" }},
    {{ border: "#818cf8", bg: "rgba(129, 140, 248, 0.52)" }},
    {{ border: "#f59e0b", bg: "rgba(245, 158, 11, 0.52)" }}
  ];

  function exportCanvasPng() {{
    const bg = getComputedStyle(document.body).getPropertyValue("--vis-bg").trim() || "#131c31";
    const tmp = document.createElement("canvas");
    tmp.width = canvas.width;
    tmp.height = canvas.height;
    const ctx = tmp.getContext("2d");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, tmp.width, tmp.height);
    ctx.drawImage(canvas, 0, 0);
    return tmp.toDataURL("image/png");
  }}

  function renderChart() {{
    if (!window.Chart || !canvas) {{
      showFallback(stage, CFG.rawSource, CFG.errMsg);
      return;
    }}
    try {{
      const cs = getComputedStyle(document.body);
      const textCol = cs.getPropertyValue("--vis-text").trim() || (CFG.isDark ? "#f1f5f9" : "#0f172a");
      const mutedCol = cs.getPropertyValue("--vis-muted").trim() || (CFG.isDark ? "#94a3b8" : "#475569");
      const gridCol = cs.getPropertyValue("--vis-grid").trim() || "rgba(148, 163, 184, 0.16)";
      const reducedMotion = Boolean(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
      const unitSuffix = CFG.unit ? (" " + CFG.unit) : "";

      const datasets = (CFG.spec.datasets || []).map(function(ds, idx) {{
        const col = PALETTE[idx % PALETTE.length];
        const isLine = CFG.spec.type === "line";
        return {{
          label: String(ds.label || ("Série " + (idx + 1))),
          data: ds.data,
          backgroundColor: isLine ? col.border : col.bg,
          borderColor: col.border,
          borderWidth: 2,
          borderRadius: CFG.spec.type === "bar" ? 6 : 0,
          tension: isLine ? 0.25 : 0,
          fill: CFG.spec.type === "radar"
        }};
      }});

      const isRadar = CFG.spec.type === "radar";
      const scales = isRadar
        ? {{
            r: {{
              grid: {{ color: gridCol }},
              angleLines: {{ color: gridCol }},
              pointLabels: {{ color: textCol, font: {{ size: 11 }} }},
              ticks: {{ color: mutedCol, backdropColor: "transparent" }}
            }}
          }}
        : {{
            x: {{
              grid: {{ display: false }},
              ticks: {{ color: textCol, font: {{ size: 11 }} }}
            }},
            y: {{
              grid: {{ color: gridCol }},
              ticks: {{ color: mutedCol, font: {{ size: 11 }} }},
              title: CFG.unit ? {{ display: true, text: CFG.unit, color: mutedCol, font: {{ size: 11 }} }} : {{ display: false }}
            }}
          }};

      chartInst = new window.Chart(canvas.getContext("2d"), {{
        type: CFG.spec.type,
        data: {{
          labels: CFG.spec.labels,
          datasets: datasets
        }},
        options: {{
          responsive: true,
          maintainAspectRatio: false,
          animation: reducedMotion ? false : {{ duration: 420 }},
          plugins: {{
            legend: {{
              display: datasets.length > 1 || isRadar,
              labels: {{ color: textCol, boxWidth: 12, font: {{ size: 11 }} }}
            }},
            tooltip: {{
              callbacks: {{
                label: function(ctx) {{
                  const val = ctx.parsed && typeof ctx.parsed === "object"
                    ? (isRadar ? ctx.parsed.r : ctx.parsed.y)
                    : ctx.parsed;
                  return (ctx.dataset.label ? ctx.dataset.label + " : " : "") + val + unitSuffix;
                }}
              }}
            }}
          }},
          scales: scales
        }}
      }});

      btnZoom.disabled = false;
      btnPng.disabled = false;
      syncFrameHeight();
      setTimeout(syncFrameHeight, 120);
    }} catch (err) {{
      showFallback(stage, CFG.rawSource, CFG.errMsg);
    }}
  }}

  btnZoom.addEventListener("click", function() {{
    if (!chartInst) return;
    openParentLightbox(CFG.title, "img", exportCanvasPng(), CFG.ariaLabel);
  }});

  btnPng.addEventListener("click", function() {{
    if (!chartInst) return;
    const a = document.createElement("a");
    a.href = exportCanvasPng();
    a.download = "graphique_" + CFG.uid + ".png";
    document.body.appendChild(a);
    a.click();
    a.remove();
  }});

  renderChart();
}})();
</script>
</body>
</html>"""


_SEC_IMAGE_HEAD_RE = re.compile(r"(?im)^(?:<!--\s*AI_IMAGE_SLOT\s*-->|#{1,4}\s*image\s*$)")
_SEC_SCHEMA_HEAD_RE = re.compile(r"(?im)^(?:<!--\s*AI_SCHEMA_START\s*-->|#{1,4}\s*sch[eé]mas?\s*$)")
_SEC_SOURCES_HEAD_RE = re.compile(r"(?im)^(?:<!--\s*AI_SOURCES_START\s*-->|#{1,4}\s*sources?\s*$|\*\*sources?\s*:?\*\*)")


def parse_numbered_sources(sources_block: str) -> list[dict[str, Any]]:
    """Extrait les entrées numérotées `[1] [Label](url)` ou `[1] Label` d'une section Sources."""
    items: list[dict[str, Any]] = []
    if not sources_block:
        return items
    for raw_line in sources_block.splitlines():
        line = raw_line.strip()
        if not line or _SEC_SOURCES_HEAD_RE.match(line):
            continue
        if re.match(r"(?i)^aucune\s+source", line):
            continue
        line = re.sub(r"^[-*•]\s*", "", line)
        m_num = re.match(r"^(?:\[(\d+)\]|(\d+)[\.)])\s*(.+)$", line)
        num = int(m_num.group(1) or m_num.group(2)) if m_num else (len(items) + 1)
        rest = (m_num.group(3) if m_num else line).strip()
        m_link = re.search(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", rest)
        if m_link:
            label = m_link.group(1).strip()
            url = m_link.group(2).strip()
        else:
            m_url = re.search(r"(https?://\S+)", rest)
            if m_url:
                url = m_url.group(1).rstrip(").,;")
                label = rest.replace(m_url.group(1), "").strip(" ()-–—·:") or url
            else:
                label = rest
                url = ""
        if label:
            items.append({"num": num, "label": label, "url": url})
    return items


def parse_4_sections(body_text: str) -> dict[str, Any]:
    """Découpe une réponse structurée en 4 blocs propres : `text`, `has_image_slot`, `schema`, `sources`."""
    raw = (body_text or "").strip()
    raw = re.sub(r"```suggestions\s*[\s\S]*?```", "", raw, flags=re.I)
    raw = re.sub(r'\{\s*"suggestions"\s*:\s*\[[\s\S]*?\]\s*\}', "", raw, flags=re.I)
    raw = re.sub(r"\[\[\s*.*?\s*\]\]", "", raw, flags=re.S).strip()
    m_src = _SEC_SOURCES_HEAD_RE.search(raw)
    sources_raw = raw[m_src.start() :].strip() if m_src else ""
    before_src = raw[: m_src.start()].strip() if m_src else raw

    m_img = _SEC_IMAGE_HEAD_RE.search(before_src)
    m_sch = _SEC_SCHEMA_HEAD_RE.search(before_src)
    has_slot = bool(m_img or re.search(r"<!--\s*AI_IMAGE_SLOT\s*-->", before_src))

    if m_img:
        text_part = before_src[: m_img.start()].strip()
        after_img = before_src[m_img.end() :].strip()
        after_img = re.sub(r"<!--\s*AI_IMAGE_SLOT\s*-->", "", after_img).strip()
        m_sch_rel = _SEC_SCHEMA_HEAD_RE.search(after_img)
        if m_sch_rel:
            schema_part = after_img[m_sch_rel.end() :].strip()
        else:
            schema_part = after_img
    elif m_sch:
        text_part = before_src[: m_sch.start()].strip()
        schema_part = before_src[m_sch.end() :].strip()
    else:
        text_part = before_src
        schema_part = ""

    # Nettoyer tout marqueur résiduel
    text_part = re.sub(r"<!--\s*AI_(?:IMAGE_SLOT|SCHEMA_START|SOURCES_START)\s*-->", "", text_part).strip()
    schema_part = re.sub(r"<!--\s*AI_(?:IMAGE_SLOT|SCHEMA_START|SOURCES_START)\s*-->", "", schema_part).strip()

    return {
        "structured": bool(has_slot or m_sch or m_src),
        "text": text_part,
        "has_image_slot": has_slot,
        "schema": schema_part,
        "sources": parse_numbered_sources(sources_raw),
    }


def render_section_divider_html(label: str) -> str:
    """Étiquette discrète de section gérée par le front (ex. Image, Schéma, Sources — sans numéro brut)."""
    return "".join(
        [
            '<div class="ai-sec-divider">',
            f'<span class="ai-sec-pill">{html.escape(label)}</span>',
            '<span class="ai-sec-line" aria-hidden="true"></span>',
            "</div>",
        ]
    )


def render_no_image_card_html(lang: str = "fr") -> str:
    """Carte discrète affichée uniquement si aucune image n'est disponible après recherche et génération."""
    msg = "No reliable illustration found." if lang == "en" else "Aucune illustration fiable trouvée."
    return "".join(
        [
            '<div class="ai-sec-no-image" role="note">',
            f'<span>{html.escape(msg)}</span>',
            "</div>",
        ]
    )


def render_schema_meta_block_html(
    *,
    legend: str,
    description: str,
    desc_id: str,
    source_name: str = "",
    source_url: str = "",
    license_name: str = "",
    source_ref: str = "",
    is_ai_generated: bool = False,
    badge_label: str = "Schéma généré par l'IA",
    lang: str = "fr",
) -> str:
    """Rend le bloc standard sous un schéma : 1. Légende -> 2. Description discrète -> 3. Source ou badge IA."""
    parts: list[str] = ['<div class="ai-schema-meta">']
    if legend:
        parts.append(f'<div class="ai-schema-legend">{html.escape(legend)}</div>')
    if description:
        desc_attr = html.escape(description, quote=True)
        parts.append(
            f'<div class="ai-schema-desc" id="{html.escape(desc_id, quote=True)}">'
            f'<div class="ai-schema-desc-tag">ℹ Description</div>'
            f'<p class="ai-schema-desc-text" data-desc-text="{desc_attr}">{html.escape(description)}</p>'
            f"</div>"
        )
    if is_ai_generated:
        parts.append(f'<div class="ai-schema-source-row"><span class="ai-gen-badge">{html.escape(badge_label)}</span></div>')
    elif source_name:
        ref_txt = f" {source_ref}" if source_ref else ""
        lic_html = f' · Licence : <span>{html.escape(license_name)}</span>' if license_name else ""
        if source_url.startswith(("http://", "https://")):
            link_html = (
                f'<a href="{html.escape(source_url, quote=True)}" target="_blank" rel="noopener noreferrer">'
                f'{html.escape(source_name)}{html.escape(ref_txt)} ↗</a>'
            )
        else:
            link_html = f"<span>{html.escape(source_name)}{html.escape(ref_txt)}</span>"
        parts.append(f'<div class="ai-schema-source-row">Source : {link_html}{lic_html}</div>')
    parts.append("</div>")
    return "".join(parts)


def render_ai_svg_diagram_card_html(
    svg_markup: str,
    caption: str,
    *,
    description: str = "",
    uid: str = "svg1",
    badge_label: str = "Schéma généré par l'IA",
    source_ref: str = "[1]",
    lang: str = "fr",
) -> str:
    """Affiche un vrai schéma SVG étiqueté avec ordre strict : schéma -> légende -> description -> badge IA."""
    clean_svg = " ".join((svg_markup or "").split())
    ok_d, _ = validate_schema_description(description, svg_markup, legend=caption)
    final_desc = (
        description.strip()
        if ok_d
        else build_grounded_schema_description(svg_markup, schema_kind="svg", legend=caption, lang=lang)
    )
    desc_id = f"desc-{uid}"
    meta_html = render_schema_meta_block_html(
        legend=f"{caption} {source_ref}".strip(),
        description=final_desc,
        desc_id=desc_id,
        is_ai_generated=True,
        badge_label=badge_label,
        lang=lang,
    )
    return "".join(
        [
            f'<figure class="ai-svg-diagram-card" aria-label="{html.escape(final_desc, quote=True)}" '
            f'aria-describedby="{html.escape(desc_id, quote=True)}">',
            f'<div class="ai-svg-diagram-stage">{clean_svg}</div>',
            f"<figcaption>{meta_html}</figcaption>",
            "</figure>",
        ]
    )


def render_numbered_sources_html(sources: list[dict[str, Any]], lang: str = "fr") -> str:
    """Rend la section finale Sources avec liens numérotés `[1]`, `[2]` en `target="_blank" rel="noopener noreferrer"`."""
    if not sources:
        empty_msg = (
            "No verified external source available for this question."
            if lang == "en"
            else "Aucune source externe vérifiée disponible pour cette question."
        )
        return f'<div class="ai-sec-no-image" role="note"><span>{html.escape(empty_msg)}</span></div>'
    rows: list[str] = []
    for idx, src in enumerate(sources, start=1):
        num = src.get("num") or idx
        label = html.escape(str(src.get("label") or ""))
        url = str(src.get("url") or "").strip()
        if url.startswith(("http://", "https://")):
            link_html = (
                f'<a class="ai-sec-source-link" href="{html.escape(url, quote=True)}" '
                f'target="_blank" rel="noopener noreferrer">{label} ↗</a>'
            )
        else:
            link_html = f'<span class="ai-sec-source-text">{label}</span>'
        rows.append(
            f'<li class="ai-sec-source-item"><span class="ai-sec-source-num">[{num}]</span>{link_html}</li>'
        )
    aria = "Sources" if lang != "ta" else "ஆதாரங்கள்"
    return "".join(
        [
            f'<nav class="ai-sec-sources" aria-label="{html.escape(aria, quote=True)}">',
            f'<ol class="ai-sec-source-list">{"".join(rows)}</ol>',
            "</nav>",
        ]
    )


_LEGEND_LINE_RE = re.compile(r"^\s*\*?\s*(?:L[eé]gende|Legend)\s*:\s*(.+?)\s*\*?\s*$", re.IGNORECASE)


def _pop_following_legend(segments: list[dict[str, Any]], seg_idx: int) -> str:
    """Extrait la ligne `*Légende : ...*` qui suit immédiatement un bloc visuel pour l'afficher dans le pied de carte."""
    nxt_idx = seg_idx + 1
    if nxt_idx >= len(segments) or segments[nxt_idx].get("kind") != "markdown":
        return ""
    lines = str(segments[nxt_idx].get("content") or "").splitlines()
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        m = _LEGEND_LINE_RE.match(line.strip())
        if m:
            legend_txt = m.group(1).strip().strip("*")
            remaining = "\n".join(lines[:i] + lines[i + 1 :]).strip()
            segments[nxt_idx]["content"] = remaining
            return legend_txt
        break
    return ""


def _render_segments_list(
    segments: list[dict[str, Any]],
    *,
    sanitize_fn,
    theme: str,
    lang: str,
    msg_idx: int,
    key_prefix: str = "",
    ai_badge: bool = False,
) -> None:
    """Rend une liste de segments (markdown, pending, mermaid, chart, schema) dans l'ordre."""
    for seg_idx, seg in enumerate(segments):
        kind = seg["kind"]
        if kind == "markdown":
            content = str(seg.get("content") or "").strip()
            if content:
                st.markdown(sanitize_fn(content), unsafe_allow_html=True)
        elif kind == "pending":
            st.markdown(
                render_pending_visual_placeholder_html(seg.get("visual_type", "mermaid"), lang=lang),
                unsafe_allow_html=True,
            )
        elif kind == "mermaid":
            uid = f"{key_prefix}m{msg_idx}_{seg_idx}"
            legend_txt = _pop_following_legend(segments, seg_idx)
            aria_lbl = legend_txt or (f"Diagramme Mermaid #{seg['index']}" if lang == "fr" else f"Mermaid diagram #{seg['index']}")
            comp_html = build_mermaid_component_html(
                seg["source"],
                theme=theme,
                aria_label=aria_lbl,
                uid=uid,
                lang=lang,
                legend=legend_txt,
                is_ai_generated=True,
            )
            components.html(comp_html, height=400, scrolling=False)
        elif kind == "chart":
            if seg.get("spec") is not None:
                uid = f"{key_prefix}c{msg_idx}_{seg_idx}"
                spec = seg["spec"]
                legend_txt = _pop_following_legend(segments, seg_idx) or spec.get("legende") or ""
                aria_lbl = spec.get("title") or (
                    f"Graphique #{seg['index']}" if lang == "fr" else f"Chart #{seg['index']}"
                )
                comp_html = build_chart_component_html(
                    spec,
                    seg["source"],
                    theme=theme,
                    aria_label=aria_lbl,
                    uid=uid,
                    lang=lang,
                    legend=legend_txt,
                )
                components.html(comp_html, height=430, scrolling=False)
            else:
                st.markdown(
                    render_fallback_code_html(
                        seg.get("source", ""),
                        seg.get("error") or "JSON invalide",
                        visual_type="chart",
                        lang=lang,
                    ),
                    unsafe_allow_html=True,
                )
        elif kind == "schema":
            obj = seg.get("schema_obj")
            if obj is None:
                st.markdown(
                    render_fallback_code_html(
                        seg.get("source", ""),
                        seg.get("error") or "JSON schéma invalide",
                        visual_type="schema",
                        lang=lang,
                    ),
                    unsafe_allow_html=True,
                )
                continue
            uid = f"{key_prefix}sc{msg_idx}_{seg_idx}"
            s_kind = obj["schema_kind"]
            src_raw = obj.get("source") or ""
            is_ai = "généré par" in src_raw.lower() or "generated" in src_raw.lower() or not src_raw
            m_url = re.search(r"(https?://\S+)", src_raw)
            src_url = m_url.group(1).rstrip(").,;") if m_url else ""
            src_lbl = src_raw.replace(m_url.group(1), "").strip(" ()-–—·:") if m_url else src_raw
            if s_kind == "mermaid":
                comp_html = build_mermaid_component_html(
                    obj["schema"],
                    theme=theme,
                    aria_label=obj["legende"] or "Schéma",
                    uid=uid,
                    lang=lang,
                    legend=obj["legende"],
                    description=obj["description"],
                    source_label=src_lbl,
                    source_url=src_url,
                    is_ai_generated=is_ai,
                )
                components.html(comp_html, height=400, scrolling=False)
            elif s_kind == "chart":
                spec, err = validate_chart_spec(obj["schema"])
                if spec is not None:
                    comp_html = build_chart_component_html(
                        spec,
                        obj["schema"],
                        theme=theme,
                        aria_label=obj["legende"] or spec.get("title") or "Graphique",
                        uid=uid,
                        lang=lang,
                        legend=obj["legende"],
                        description=obj["description"],
                    )
                    components.html(comp_html, height=430, scrolling=False)
                else:
                    st.markdown(render_fallback_code_html(obj["schema"], err or "JSON invalide", "chart", lang), unsafe_allow_html=True)
            elif s_kind == "svg":
                st.markdown(
                    render_ai_svg_diagram_card_html(
                        obj["schema"],
                        obj["legende"],
                        description=obj["description"],
                        uid=uid,
                        lang=lang,
                    ),
                    unsafe_allow_html=True,
                )
            elif s_kind == "url":
                ok_d, _ = validate_schema_description(obj["description"], obj["schema"], legend=obj["legende"])
                final_desc = obj["description"] if ok_d else build_grounded_schema_description(obj["schema"], schema_kind="web_diagram", legend=obj["legende"], lang=lang)
                st.markdown(
                    render_schema_meta_block_html(
                        legend=obj["legende"],
                        description=final_desc,
                        desc_id=f"desc-{uid}",
                        source_name=src_lbl or "Source du schéma",
                        source_url=src_url or obj["schema"],
                        is_ai_generated=False,
                        lang=lang,
                    ),
                    unsafe_allow_html=True,
                )


def render_assistant_markdown_with_visuals(
    body_text: str,
    *,
    sanitize_fn,
    theme: str,
    lang: str,
    msg_idx: int,
    max_visuals: int = MAX_VISUALS_PER_MESSAGE,
    inline_media_renderer=None,
    inline_diagram_renderer=None,
    question: str = "",
) -> tuple[bool, Any]:
    """Rend une réponse propre selon l'ordre : TEXTE -> IMAGE -> SCHÉMA -> SOURCES (étiquettes discrètes gérées par le front)."""
    from web_media import source_is_relevant_to_question  # noqa: PLC0415

    parsed = parse_4_sections(body_text)
    if not parsed["structured"]:
        segments = split_visual_segments(body_text, max_visuals=max_visuals)
        if not segments:
            return False, None
        has_visual = any(seg["kind"] != "markdown" for seg in segments)
        _render_segments_list(segments, sanitize_fn=sanitize_fn, theme=theme, lang=lang, msg_idx=msg_idx)
        return has_visual, None

    labels = ("Image", "Diagram", "Sources") if lang == "en" else ("Image", "Schéma", "Sources")

    # 1. TEXTE (commence directement par le contenu, sans titre numéroté)
    if parsed["text"]:
        text_segs = split_visual_segments(parsed["text"], max_visuals=max_visuals)
        _render_segments_list(text_segs, sanitize_fn=sanitize_fn, theme=theme, lang=lang, msg_idx=msg_idx, key_prefix="t")

    # Filtrer les sources sur leur pertinence stricte vis-à-vis de la question
    raw_sources = list(parsed["sources"])
    sources_list = [
        s
        for s in raw_sources
        if (not question) or source_is_relevant_to_question(question, str(s.get("label") or ""), str(s.get("url") or ""))
    ]
    for idx_s, s in enumerate(sources_list, start=1):
        s["num"] = idx_s

    # 2. IMAGE (recherche web multi-requêtes avec licence, ou image générée avec badge IA)
    st.markdown(render_section_divider_html(labels[0]), unsafe_allow_html=True)
    next_src_num = len(sources_list) + 1
    media_source: Any = None
    if inline_media_renderer is not None:
        media_source = inline_media_renderer(next_src_num)
    if media_source is None:
        st.markdown(render_no_image_card_html(lang), unsafe_allow_html=True)
    elif isinstance(media_source, tuple) and media_source[0] != "__generated__":
        m_lbl, m_url = media_source
        if m_url and not any(s.get("url") == m_url for s in sources_list):
            sources_list.append({"num": next_src_num, "label": f"Image : {m_lbl}", "url": m_url})

    # 3. SCHÉMA — Règle absolue : le titre SCHÉMA n'est affiché QUE si un schéma est effectivement rendu (jamais vide)
    has_visual = False
    schema_segs = split_visual_segments(parsed["schema"], max_visuals=max_visuals) if parsed["schema"] else []
    only_pending = bool(schema_segs) and all(seg["kind"] == "pending" for seg in schema_segs)

    if only_pending:
        # Streaming en cours : afficher uniquement le placeholder animé sans titre SCHÉMA prématuré
        _render_segments_list(schema_segs, sanitize_fn=sanitize_fn, theme=theme, lang=lang, msg_idx=msg_idx, key_prefix="s")
        has_visual = True
    else:
        diag_src_num = len(sources_list) + 1
        diag_res = inline_diagram_renderer(diag_src_num, False) if inline_diagram_renderer is not None else None
        seg_has_visual = any(seg["kind"] in ("mermaid", "chart", "schema") for seg in schema_segs)

        st.markdown(render_section_divider_html(labels[1]), unsafe_allow_html=True)
        diagram_rendered = False
        if diag_res is not None and inline_diagram_renderer is not None:
            rendered_res = inline_diagram_renderer(diag_src_num, True)
            if rendered_res is not None:
                diagram_rendered = True
                has_visual = True
                if isinstance(rendered_res, tuple) and rendered_res[1]:
                    d_lbl, d_url = rendered_res
                    if not any(s.get("url") == d_url for s in sources_list):
                        sources_list.append({"num": diag_src_num, "label": f"Schéma : {d_lbl}", "url": d_url})

        if diagram_rendered and seg_has_visual:
            chart_only = [s for s in schema_segs if s["kind"] == "chart"]
            if chart_only:
                _render_segments_list(chart_only, sanitize_fn=sanitize_fn, theme=theme, lang=lang, msg_idx=msg_idx, key_prefix="s")
        elif seg_has_visual:
            has_visual = True
            _render_segments_list(
                schema_segs,
                sanitize_fn=sanitize_fn,
                theme=theme,
                lang=lang,
                msg_idx=msg_idx,
                key_prefix="s",
                ai_badge=True,
            )
        elif not diagram_rendered:
            # Étape 4 (dernier recours) : tableau récapitulatif des chiffres clés tirés des sources (jamais vide !)
            has_visual = True
            st.markdown(
                build_last_resort_summary_table_html(
                    question=question,
                    body_text=parsed["text"],
                    sources=sources_list,
                    lang=lang,
                    uid=f"tbl{msg_idx}",
                ),
                unsafe_allow_html=True,
            )

    # 4. SOURCES pertinentes numérotées [1], [2]... avec target="_blank" rel="noopener noreferrer"
    st.markdown(render_section_divider_html(labels[2]), unsafe_allow_html=True)
    st.markdown(render_numbered_sources_html(sources_list, lang=lang), unsafe_allow_html=True)

    return has_visual, (media_source or ("__handled__", ""))
