"""Stockage local, validation et client NASA Image Library pour la section « Archives ».

Séparé des données du dataset (`data/exoplanets.parquet` / `data/exoplanets.csv`) :
- Images originales : `assets/archives/<id>.<ext>`
- Miniatures optimisées (WebP) : `assets/archives/thumbs/<id>.webp`
- Métadonnées JSON : `assets/archives/metadata.json`

Gère :
- Validation stricte des formats (JPG, PNG, WebP) et de la taille maximale (10 Mo).
- Préservation systématique de l'URL d'origine et du crédit NASA.
- Détection des doublons (empreinte SHA-256, `nasa_id`, URL normalisée).
- Recherche dans la NASA Image and Video Library (`https://images-api.nasa.gov/search`)
  avec gestion des quotas (HTTP 429), liens invalides et images inaccessibles.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import unicodedata
import urllib.parse
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import requests
from PIL import Image, ImageOps, UnidentifiedImageError

RACINE = Path(__file__).resolve().parent.parent
DEFAULT_ARCHIVES_DIR = RACINE / "assets" / "archives"

MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 Mo
MAX_FILE_SIZE_MB = 10
THUMB_MAX_WIDTH = 480
THUMB_MAX_HEIGHT = 320

ALLOWED_PIL_FORMATS: dict[str, tuple[str, str]] = {
    "JPEG": ("jpg", "image/jpeg"),
    "PNG": ("png", "image/png"),
    "WEBP": ("webp", "image/webp"),
}

CANONICAL_TAGS: tuple[str, ...] = (
    "exoplanetes",
    "telescopes",
    "missions",
    "systeme_solaire",
    "nebuleuses",
)

NASA_SUGGESTED_QUERIES: tuple[str, ...] = (
    "exoplanet",
    "Kepler",
    "TESS",
    "JWST",
)

NASA_API_SEARCH_URL = "https://images-api.nasa.gov/search"
NASA_IMAGES_HOME_URL = "https://images.nasa.gov/"
USER_AGENT = "ExoplanetStudio/1.0 (NASA-Archives; Master2-I2A)"

# Correspondances de mots-clés pour suggérer automatiquement des tags pertinents
_TAG_SYNONYMS: dict[str, str] = {
    "exoplanet": "exoplanetes",
    "exoplanets": "exoplanetes",
    "exoplanete": "exoplanetes",
    "exoplanetes": "exoplanetes",
    "exoplanète": "exoplanetes",
    "exoplanètes": "exoplanetes",
    "trappist": "exoplanetes",
    "habitable": "exoplanetes",
    "super-earth": "exoplanetes",
    "telescope": "telescopes",
    "telescopes": "telescopes",
    "télescope": "telescopes",
    "télescopes": "telescopes",
    "jwst": "telescopes",
    "webb": "telescopes",
    "hubble": "telescopes",
    "spitzer": "telescopes",
    "chandra": "telescopes",
    "kepler": "missions",
    "tess": "missions",
    "mission": "missions",
    "missions": "missions",
    "voyager": "missions",
    "cassini": "missions",
    "juno": "missions",
    "apollo": "missions",
    "artemis": "missions",
    "roman": "missions",
    "mars": "systeme_solaire",
    "jupiter": "systeme_solaire",
    "saturn": "systeme_solaire",
    "moon": "systeme_solaire",
    "sun": "systeme_solaire",
    "earth": "systeme_solaire",
    "solar system": "systeme_solaire",
    "systeme solaire": "systeme_solaire",
    "système solaire": "systeme_solaire",
    "nebula": "nebuleuses",
    "nebulae": "nebuleuses",
    "nebuleuse": "nebuleuses",
    "nebuleuses": "nebuleuses",
    "nébuleuse": "nebuleuses",
    "nébuleuses": "nebuleuses",
    "galaxy": "nebuleuses",
    "carina": "nebuleuses",
    "orion": "nebuleuses",
}


class ArchiveError(Exception):
    """Erreur métier typée pour la gestion des archives NASA."""

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        self.detail = detail
        super().__init__(detail or code)


def _resolve_paths(base_dir: Path | None = None) -> tuple[Path, Path, Path]:
    """Retourne (archives_dir, thumbs_dir, metadata_path)."""
    root = Path(base_dir) if base_dir is not None else DEFAULT_ARCHIVES_DIR
    thumbs = root / "thumbs"
    meta = root / "metadata.json"
    return root, thumbs, meta


def ensure_archive_storage(base_dir: Path | None = None) -> tuple[Path, Path, Path]:
    """Crée les dossiers `assets/archives/` et `thumbs/` ainsi que `metadata.json` si absents."""
    root, thumbs, meta = _resolve_paths(base_dir)
    root.mkdir(parents=True, exist_ok=True)
    thumbs.mkdir(parents=True, exist_ok=True)
    if not meta.exists():
        _write_json_atomic(meta, {"version": 1, "items": []})
    return root, thumbs, meta


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Écriture atomique du fichier JSON de métadonnées pour éviter toute corruption."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(tmp_path, path)


def load_archive_items(base_dir: Path | None = None) -> list[dict[str, Any]]:
    """Charge la liste des images archivées (les plus récentes en premier)."""
    root, _, meta = _resolve_paths(base_dir)
    if not meta.exists():
        return []
    try:
        raw = json.loads(meta.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    items = raw.get("items") if isinstance(raw, dict) else None
    if not isinstance(items, list):
        return []
    valid_items: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        # Garantir les champs essentiels (crédit NASA + URL d'origine)
        normalized = dict(item)
        normalized["credit"] = ensure_nasa_credit(normalized.get("credit"))
        normalized["source_url"] = str(normalized.get("source_url") or NASA_IMAGES_HOME_URL).strip()
        normalized["tags"] = normalize_tags(normalized.get("tags") or [])
        normalized["filename"] = str(normalized.get("filename") or "")
        if normalized["filename"] and not (root / normalized["filename"]).exists():
            # Conserver l'entrée seulement si le fichier image existe encore
            continue
        valid_items.append(normalized)
    valid_items.sort(key=lambda x: str(x.get("added_at") or ""), reverse=True)
    return valid_items


def save_archive_items(items: list[dict[str, Any]], base_dir: Path | None = None) -> None:
    """Enregistre la liste complète des métadonnées dans `metadata.json`."""
    _, _, meta = ensure_archive_storage(base_dir)
    try:
        _write_json_atomic(meta, {"version": 1, "items": items})
    except OSError as exc:
        raise ArchiveError("io_error", str(exc)) from exc


def ensure_nasa_credit(credit: str | None) -> str:
    """Garantit que le crédit mentionne toujours NASA et retire toute balise HTML."""
    no_html = re.sub(r"<[^>]+>", " · ", str(credit or ""))
    cleaned = re.sub(r"\s+", " ", no_html).strip(" ·")
    if not cleaned:
        return "NASA"
    # Supprimer un éventuel préfixe redondant "Image :" / "Credit:"
    cleaned = re.sub(r"^(?:image|crédit|credit)\s*[:：]\s*", "", cleaned, flags=re.IGNORECASE).strip()
    if not cleaned:
        return "NASA"
    if "nasa" not in cleaned.lower():
        return f"NASA / {cleaned}"
    return cleaned[:140]


def _strip_accents(text: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFD", text) if unicodedata.category(ch) != "Mn"
    )


def normalize_tag_value(tag: str) -> str:
    """Normalise un tag individuel (mappe vers un tag canonique si reconnu, sinon propre)."""
    raw = re.sub(r"\s+", " ", str(tag or "")).strip()
    if not raw:
        return ""
    key = _strip_accents(raw).lower().replace("_", " ").strip()
    if key in _TAG_SYNONYMS:
        return _TAG_SYNONYMS[key]
    slug_candidate = key.replace(" ", "_")
    if slug_candidate in CANONICAL_TAGS:
        return slug_candidate
    return raw[:36]


def normalize_tags(tags: list[str] | tuple[str, ...] | str) -> list[str]:
    """Nettoie, normalise et déduplique une liste ou chaîne séparée par des virgules de tags."""
    raw_list: list[str] = []
    if isinstance(tags, str):
        raw_list = [part for part in re.split(r"[,;\n]+", tags) if part.strip()]
    else:
        for item in tags:
            if isinstance(item, str):
                raw_list.extend(part for part in re.split(r"[,;\n]+", item) if part.strip())
    result: list[str] = []
    seen: set[str] = set()
    for item in raw_list:
        norm = normalize_tag_value(item)
        if not norm:
            continue
        dedup_key = _strip_accents(norm).lower()
        if dedup_key not in seen:
            seen.add(dedup_key)
            result.append(norm)
    return result[:12]


def infer_tags_from_nasa_metadata(
    title: str = "",
    description: str = "",
    keywords: list[str] | None = None,
    query: str = "",
) -> list[str]:
    """Déduit automatiquement des tags pertinents à partir des métadonnées NASA."""
    corpus = " ".join([title, description, query, " ".join(keywords or [])])
    low = _strip_accents(corpus).lower()
    inferred: list[str] = []
    for kw, canonical in _TAG_SYNONYMS.items():
        if re.search(rf"\b{re.escape(_strip_accents(kw).lower())}\b", low):
            if canonical not in inferred:
                inferred.append(canonical)
    if not inferred:
        inferred.append("missions")
    return inferred[:4]


def validate_url(url: str) -> str:
    """Valide une URL HTTP(S) et retourne sa version nettoyée, ou lève `ArchiveError('invalid_url')`."""
    cleaned = str(url or "").strip()
    if not cleaned or any(ch.isspace() for ch in cleaned):
        raise ArchiveError("invalid_url", "URL vide ou mal formée.")
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme.lower() not in {"http", "https"}:
        raise ArchiveError("invalid_url", "Le lien doit commencer par http:// ou https://.")
    host = (parsed.hostname or "").lower()
    if not host or "." not in host:
        raise ArchiveError("invalid_url", "Nom de domaine invalide.")
    if host in {"localhost", "127.0.0.1", "0.0.0.0"} or host.endswith(".local"):
        raise ArchiveError("invalid_url", "Les adresses locales ne sont pas autorisées.")
    return cleaned


def normalize_url(url: str | None) -> str:
    """Normalise une URL pour la détection de doublons."""
    cleaned = str(url or "").strip()
    if not cleaned:
        return ""
    parsed = urllib.parse.urlparse(cleaned)
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    path = parsed.path.rstrip("/")
    query = parsed.query
    return urllib.parse.urlunparse((scheme, netloc, path, "", query, ""))


def validate_and_inspect_image(raw_bytes: bytes) -> dict[str, Any]:
    """Vérifie la taille (<= 10 Mo) et le format réel (JPG, PNG, WebP) via Pillow."""
    if not raw_bytes:
        raise ArchiveError("invalid_format", "Fichier image vide.")
    if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
        raise ArchiveError(
            "file_too_large",
            f"Taille {len(raw_bytes) / (1024 * 1024):.1f} Mo > {MAX_FILE_SIZE_MB} Mo.",
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img_probe:
            img_format = (img_probe.format or "").upper()
            img_probe.verify()
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ArchiveError("invalid_format", str(exc)) from exc

    if img_format not in ALLOWED_PIL_FORMATS:
        raise ArchiveError(
            "invalid_format",
            f"Format non pris en charge : {img_format or 'inconnu'} (JPG, PNG, WebP uniquement).",
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img = ImageOps.exif_transpose(img)
            width, height = img.size
            if width <= 0 or height <= 0:
                raise ArchiveError("invalid_format", "Dimensions invalides.")
    except ArchiveError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ArchiveError("invalid_format", str(exc)) from exc

    ext, mime_type = ALLOWED_PIL_FORMATS[img_format]
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    return {
        "format": img_format,
        "ext": ext,
        "mime_type": mime_type,
        "width": int(width),
        "height": int(height),
        "size_bytes": len(raw_bytes),
        "sha256": sha256,
    }


def _build_thumbnail_webp(raw_bytes: bytes) -> bytes:
    """Crée une miniature WebP légère (<= 480×320) pour un chargement rapide de la grille."""
    with Image.open(io.BytesIO(raw_bytes)) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode not in ("RGB", "RGBA"):
            img = img.convert("RGB")
        img.thumbnail((THUMB_MAX_WIDTH, THUMB_MAX_HEIGHT), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="WEBP", quality=82, method=4)
        return buf.getvalue()


def check_duplicate(
    items: list[dict[str, Any]],
    *,
    sha256: str | None = None,
    nasa_id: str | None = None,
    image_url: str | None = None,
    source_url: str | None = None,
) -> dict[str, Any] | None:
    """Retourne l'entrée existante si l'image est déjà archivée (hash, nasa_id ou URL)."""
    norm_img = normalize_url(image_url)
    norm_src = normalize_url(source_url)
    clean_nasa_id = (nasa_id or "").strip().lower()

    for item in items:
        if sha256 and item.get("sha256") == sha256:
            return item
        if clean_nasa_id and str(item.get("nasa_id") or "").strip().lower() == clean_nasa_id:
            return item
        if norm_img and normalize_url(item.get("image_url")) == norm_img:
            return item
        if (
            norm_src
            and norm_src != normalize_url(NASA_IMAGES_HOME_URL)
            and normalize_url(item.get("source_url")) == norm_src
            and (clean_nasa_id or norm_img)
        ):
            return item
    return None


def download_image_from_url(url: str, timeout: float = 12.0) -> bytes:
    """Télécharge une image distante en vérifiant son accessibilité et la limite de 10 Mo."""
    valid_url = validate_url(url)
    headers = {"User-Agent": USER_AGENT, "Accept": "image/webp,image/png,image/jpeg,*/*;q=0.8"}
    try:
        with requests.get(valid_url, headers=headers, timeout=timeout, stream=True) as resp:
            if resp.status_code == 429:
                raise ArchiveError("api_quota", "HTTP 429 Too Many Requests")
            if resp.status_code != 200:
                raise ArchiveError("unreachable_image", f"HTTP {resp.status_code}")

            content_length = resp.headers.get("Content-Length")
            if content_length and content_length.isdigit():
                if int(content_length) > MAX_FILE_SIZE_BYTES:
                    raise ArchiveError(
                        "file_too_large",
                        f"Taille annoncée {int(content_length) / (1024 * 1024):.1f} Mo > {MAX_FILE_SIZE_MB} Mo.",
                    )

            chunks: list[bytes] = []
            total = 0
            for chunk in resp.iter_content(chunk_size=65536):
                if not chunk:
                    continue
                total += len(chunk)
                if total > MAX_FILE_SIZE_BYTES:
                    raise ArchiveError("file_too_large", f"Fichier > {MAX_FILE_SIZE_MB} Mo.")
                chunks.append(chunk)
            data = b"".join(chunks)
    except ArchiveError:
        raise
    except requests.exceptions.RequestException as exc:
        raise ArchiveError("unreachable_image", str(exc)) from exc

    if not data:
        raise ArchiveError("unreachable_image", "Réponse vide.")
    return data


def _persist_new_item(
    *,
    raw_bytes: bytes,
    title: str,
    description: str,
    credit: str | None,
    source_url: str,
    image_url: str,
    nasa_id: str,
    origin: str,
    tags: list[str] | str,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Valide, vérifie les doublons, écrit les fichiers locaux et met à jour `metadata.json`."""
    info = validate_and_inspect_image(raw_bytes)
    root, thumbs, _ = ensure_archive_storage(base_dir)
    items = load_archive_items(base_dir)

    dup = check_duplicate(
        items,
        sha256=info["sha256"],
        nasa_id=nasa_id or None,
        image_url=image_url or None,
        source_url=source_url or None,
    )
    if dup is not None:
        raise ArchiveError("duplicate_image", str(dup.get("title") or dup.get("id")))

    item_id = uuid.uuid4().hex[:12]
    filename = f"{item_id}.{info['ext']}"
    thumb_filename = f"{item_id}.webp"

    try:
        (root / filename).write_bytes(raw_bytes)
        thumb_bytes = _build_thumbnail_webp(raw_bytes)
        (thumbs / thumb_filename).write_bytes(thumb_bytes)
    except OSError as exc:
        raise ArchiveError("io_error", str(exc)) from exc

    clean_title = re.sub(r"\s+", " ", str(title or "")).strip() or f"NASA Image {item_id[:6]}"
    clean_desc = str(description or "").strip()
    clean_source = str(source_url or "").strip() or NASA_IMAGES_HOME_URL

    entry: dict[str, Any] = {
        "id": item_id,
        "title": clean_title[:160],
        "description": clean_desc[:1200],
        "credit": ensure_nasa_credit(credit),
        "source_url": clean_source,
        "image_url": str(image_url or "").strip(),
        "nasa_id": str(nasa_id or "").strip(),
        "origin": origin,
        "tags": normalize_tags(tags),
        "filename": filename,
        "thumb_filename": thumb_filename,
        "format": info["format"],
        "mime_type": info["mime_type"],
        "width": info["width"],
        "height": info["height"],
        "size_bytes": info["size_bytes"],
        "sha256": info["sha256"],
        "added_at": datetime.now().isoformat(timespec="seconds"),
    }

    items.insert(0, entry)
    save_archive_items(items, base_dir=base_dir)
    return entry


def add_archive_from_upload(
    *,
    raw_bytes: bytes,
    original_filename: str,
    title: str,
    description: str = "",
    tags: list[str] | str = (),
    source_url: str = "",
    credit: str = "NASA",
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Archive une image importée depuis l'ordinateur."""
    clean_src = str(source_url or "").strip()
    if clean_src:
        clean_src = validate_url(clean_src)
    else:
        clean_src = NASA_IMAGES_HOME_URL

    fallback_title = Path(original_filename or "NASA Image").stem.replace("_", " ").replace("-", " ").strip()
    effective_title = str(title or "").strip() or fallback_title or "NASA Image"
    return _persist_new_item(
        raw_bytes=raw_bytes,
        title=effective_title,
        description=description,
        credit=credit,
        source_url=clean_src,
        image_url="",
        nasa_id="",
        origin="upload",
        tags=tags,
        base_dir=base_dir,
    )


def add_archive_from_url(
    *,
    image_url: str,
    title: str = "",
    description: str = "",
    tags: list[str] | str = (),
    source_url: str = "",
    credit: str = "NASA",
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Archive une image NASA à partir de son URL directe."""
    valid_img_url = validate_url(image_url)
    clean_page_url = str(source_url or "").strip()
    if clean_page_url:
        clean_page_url = validate_url(clean_page_url)
    else:
        clean_page_url = valid_img_url

    # Vérifier doublon URL avant même de télécharger
    existing = load_archive_items(base_dir)
    dup = check_duplicate(existing, image_url=valid_img_url)
    if dup is not None:
        raise ArchiveError("duplicate_image", str(dup.get("title") or dup.get("id")))

    raw_bytes = download_image_from_url(valid_img_url)
    url_stem = Path(urllib.parse.urlparse(valid_img_url).path).stem
    fallback_title = urllib.parse.unquote(url_stem).replace("_", " ").replace("-", " ").strip()
    effective_title = str(title or "").strip() or fallback_title or "NASA Image"

    return _persist_new_item(
        raw_bytes=raw_bytes,
        title=effective_title,
        description=description,
        credit=credit,
        source_url=clean_page_url,
        image_url=valid_img_url,
        nasa_id="",
        origin="url",
        tags=tags,
        base_dir=base_dir,
    )


def search_nasa_library(
    query: str,
    *,
    page: int = 1,
    page_size: int = 12,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Interroge la NASA Image and Video Library (`images-api.nasa.gov/search`).

    Retourne :
        {
            "query": str,
            "total_hits": int,
            "items": [
                {
                    "nasa_id": str,
                    "title": str,
                    "description": str,
                    "thumb_url": str,
                    "collection_href": str,
                    "source_url": str,
                    "credit": str,
                    "date_created": str,
                    "keywords": list[str],
                    "suggested_tags": list[str],
                },
                ...
            ],
        }
    """
    clean_q = str(query or "").strip()
    if not clean_q:
        return {"query": "", "total_hits": 0, "items": []}

    params = {
        "q": clean_q,
        "media_type": "image",
        "page": max(1, int(page)),
        "page_size": max(1, min(int(page_size), 24)),
    }
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    try:
        resp = requests.get(NASA_API_SEARCH_URL, params=params, headers=headers, timeout=timeout)
    except requests.exceptions.RequestException as exc:
        raise ArchiveError("api_error", str(exc)) from exc

    if resp.status_code == 429:
        raise ArchiveError("api_quota", "NASA API rate limit exceeded (HTTP 429).")
    if resp.status_code != 200:
        body_low = (resp.text or "").lower()
        if "rate" in body_low or "quota" in body_low or "limit" in body_low:
            raise ArchiveError("api_quota", f"HTTP {resp.status_code}")
        raise ArchiveError("api_error", f"HTTP {resp.status_code}")

    try:
        payload = resp.json()
    except ValueError as exc:
        raise ArchiveError("api_error", "Réponse JSON invalide de l'API NASA.") from exc

    collection = payload.get("collection") or {}
    meta_info = collection.get("metadata") or {}
    total_hits = int(meta_info.get("total_hits") or 0)
    raw_items = collection.get("items") or []

    results: list[dict[str, Any]] = []
    for raw in raw_items:
        data_list = raw.get("data") or []
        if not data_list:
            continue
        meta = data_list[0] or {}
        nasa_id = str(meta.get("nasa_id") or "").strip()
        if not nasa_id:
            continue

        links = raw.get("links") or []
        thumb_url = ""
        for lk in links:
            href = str(lk.get("href") or "").strip()
            if href and lk.get("rel") == "preview":
                thumb_url = href
                break
        if not thumb_url and links:
            thumb_url = str(links[0].get("href") or "").strip()
        if not thumb_url:
            continue

        title = str(meta.get("title") or nasa_id).strip()
        desc_raw = str(meta.get("description") or meta.get("description_508") or "").strip()
        # Nettoyer les éventuelles balises HTML dans les descriptions NASA
        desc_clean = re.sub(r"<[^>]+>", " ", desc_raw)
        desc_clean = re.sub(r"\s+", " ", desc_clean).strip()

        sec_creator = str(meta.get("secondary_creator") or "").strip()
        center = str(meta.get("center") or "").strip()
        credit_raw = sec_creator or (f"NASA / {center}" if center else "NASA")
        keywords = [str(k).strip() for k in (meta.get("keywords") or []) if str(k).strip()]

        source_url = f"https://images.nasa.gov/details/{urllib.parse.quote(nasa_id, safe='')}"
        results.append(
            {
                "nasa_id": nasa_id,
                "title": title,
                "description": desc_clean,
                "thumb_url": thumb_url,
                "collection_href": str(raw.get("href") or "").strip(),
                "source_url": source_url,
                "credit": ensure_nasa_credit(credit_raw),
                "date_created": str(meta.get("date_created") or "")[:10],
                "keywords": keywords,
                "suggested_tags": infer_tags_from_nasa_metadata(title, desc_clean, keywords, clean_q),
            }
        )

    return {"query": clean_q, "total_hits": total_hits, "items": results}


def resolve_nasa_best_image_url(
    collection_href: str,
    fallback_url: str,
    timeout: float = 8.0,
) -> str:
    """Sélectionne la meilleure URL JPG/PNG/WebP dans le manifeste `collection.json` de la NASA."""
    if not collection_href:
        return fallback_url
    try:
        resp = requests.get(
            collection_href,
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
            timeout=timeout,
        )
        if resp.status_code != 200:
            return fallback_url
        urls = resp.json()
        if not isinstance(urls, list):
            return fallback_url
    except (requests.exceptions.RequestException, ValueError):
        return fallback_url

    valid_exts = (".jpg", ".jpeg", ".png", ".webp")
    candidates = [str(u).strip() for u in urls if isinstance(u, str) and str(u).lower().endswith(valid_exts)]
    if not candidates:
        return fallback_url

    # Préférer ~medium puis ~large puis ~small puis ~orig (évite les fichiers TIFF/originaux > 10 Mo)
    for token in ("~medium.", "~large.", "~small.", "~orig."):
        for cand in candidates:
            if token in cand.lower():
                return cand
    return candidates[0]


def add_archive_from_nasa_result(
    result: dict[str, Any],
    *,
    tags: list[str] | str | None = None,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Télécharge et archive un résultat issu de `search_nasa_library`."""
    nasa_id = str(result.get("nasa_id") or "").strip()
    source_url = str(result.get("source_url") or "").strip() or (
        f"https://images.nasa.gov/details/{urllib.parse.quote(nasa_id, safe='')}" if nasa_id else NASA_IMAGES_HOME_URL
    )
    thumb_url = str(result.get("thumb_url") or "").strip()
    collection_href = str(result.get("collection_href") or "").strip()

    existing = load_archive_items(base_dir)
    dup = check_duplicate(existing, nasa_id=nasa_id or None, source_url=source_url)
    if dup is not None:
        raise ArchiveError("duplicate_image", str(dup.get("title") or nasa_id))

    best_url = resolve_nasa_best_image_url(collection_href, thumb_url)
    try:
        raw_bytes = download_image_from_url(best_url)
        chosen_url = best_url
    except ArchiveError as exc:
        # Si la version HD dépasse 10 Mo ou échoue, tenter la miniature haute qualité de prévisualisation
        if best_url != thumb_url and thumb_url and exc.code in {"file_too_large", "unreachable_image", "invalid_format"}:
            raw_bytes = download_image_from_url(thumb_url)
            chosen_url = thumb_url
        else:
            raise

    effective_tags = tags if tags is not None else (result.get("suggested_tags") or ["missions"])
    return _persist_new_item(
        raw_bytes=raw_bytes,
        title=str(result.get("title") or nasa_id or "NASA Image"),
        description=str(result.get("description") or ""),
        credit=ensure_nasa_credit(result.get("credit")),
        source_url=source_url,
        image_url=chosen_url,
        nasa_id=nasa_id,
        origin="nasa_api",
        tags=effective_tags,
        base_dir=base_dir,
    )


def update_archive_item(
    item_id: str,
    *,
    title: str,
    description: str,
    tags: list[str] | str,
    credit: str | None = None,
    source_url: str | None = None,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Modifie le titre, la description, les tags (et optionnellement crédit/URL) d'une archive."""
    items = load_archive_items(base_dir)
    updated: dict[str, Any] | None = None
    for item in items:
        if item.get("id") == item_id:
            clean_title = re.sub(r"\s+", " ", str(title or "")).strip()
            if clean_title:
                item["title"] = clean_title[:160]
            item["description"] = str(description or "").strip()[:1200]
            item["tags"] = normalize_tags(tags)
            if credit is not None:
                item["credit"] = ensure_nasa_credit(credit)
            else:
                item["credit"] = ensure_nasa_credit(item.get("credit"))
            if source_url is not None and str(source_url).strip():
                item["source_url"] = validate_url(source_url)
            item["updated_at"] = datetime.now().isoformat(timespec="seconds")
            updated = item
            break

    if updated is None:
        raise ArchiveError("not_found", f"Archive introuvable : {item_id}")

    save_archive_items(items, base_dir=base_dir)
    return updated


def delete_archive_item(item_id: str, base_dir: Path | None = None) -> bool:
    """Supprime une archive de `metadata.json` et efface ses fichiers locaux."""
    root, thumbs, _ = _resolve_paths(base_dir)
    items = load_archive_items(base_dir)
    target = next((it for it in items if it.get("id") == item_id), None)
    if target is None:
        return False

    remaining = [it for it in items if it.get("id") != item_id]
    save_archive_items(remaining, base_dir=base_dir)

    filename = str(target.get("filename") or "")
    thumb_filename = str(target.get("thumb_filename") or "")

    # Supprimer les fichiers uniquement s'ils ne sont plus référencés ailleurs
    if filename and not any(it.get("filename") == filename for it in remaining):
        (root / filename).unlink(missing_ok=True)
    if thumb_filename and not any(it.get("thumb_filename") == thumb_filename for it in remaining):
        (thumbs / thumb_filename).unlink(missing_ok=True)

    return True


def filter_archive_items(
    items: list[dict[str, Any]],
    selected_tag: str | None = None,
) -> list[dict[str, Any]]:
    """Filtre les images archivées par tag (ou renvoie tout si None / '__ALL__')."""
    if not selected_tag or selected_tag == "__ALL__":
        return list(items)
    target_key = _strip_accents(selected_tag).lower()
    return [
        it
        for it in items
        if any(_strip_accents(tg).lower() == target_key for tg in (it.get("tags") or []))
    ]


def collect_available_tags(items: list[dict[str, Any]]) -> list[str]:
    """Retourne les tags canoniques puis les tags personnalisés présents dans les archives."""
    ordered: list[str] = list(CANONICAL_TAGS)
    seen = {_strip_accents(tg).lower() for tg in ordered}
    for it in items:
        for tg in it.get("tags") or []:
            key = _strip_accents(tg).lower()
            if key not in seen:
                seen.add(key)
                ordered.append(tg)
    return ordered


def get_thumbnail_data_uri(item: dict[str, Any], base_dir: Path | None = None) -> str | None:
    """Retourne la miniature WebP encodée en data URI (la régénère si absente)."""
    root, thumbs, _ = _resolve_paths(base_dir)
    thumb_name = str(item.get("thumb_filename") or "")
    thumb_path = thumbs / thumb_name if thumb_name else None
    if thumb_path and thumb_path.exists():
        try:
            raw_thumb = thumb_path.read_bytes()
            return "data:image/webp;base64," + base64.b64encode(raw_thumb).decode("ascii")
        except OSError:
            pass

    full_bytes = get_full_image_bytes(item, base_dir=base_dir)
    if not full_bytes:
        return None
    try:
        thumb_bytes = _build_thumbnail_webp(full_bytes)
        if thumb_name:
            thumbs.mkdir(parents=True, exist_ok=True)
            (thumbs / thumb_name).write_bytes(thumb_bytes)
        return "data:image/webp;base64," + base64.b64encode(thumb_bytes).decode("ascii")
    except Exception:  # noqa: BLE001
        return None


def get_full_image_bytes(item: dict[str, Any], base_dir: Path | None = None) -> bytes | None:
    """Charge l'image pleine résolution à la demande (pour l'aperçu agrandi)."""
    root, _, _ = _resolve_paths(base_dir)
    filename = str(item.get("filename") or "")
    if not filename:
        return None
    path = root / filename
    if not path.exists():
        return None
    try:
        return path.read_bytes()
    except OSError:
        return None


def format_file_size(size_bytes: int | float) -> str:
    """Formate une taille de fichier en Ko ou Mo."""
    val = max(0.0, float(size_bytes or 0))
    if val >= 1024 * 1024:
        return f"{val / (1024 * 1024):.2f} Mo"
    return f"{max(1.0, val / 1024.0):.0f} Ko"
