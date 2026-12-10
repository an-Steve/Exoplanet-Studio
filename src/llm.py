"""Accès au LLM : fonctionne avec Ollama (local) ou toute API compatible OpenAI."""
import json
import os
import urllib.request
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

RACINE = Path(__file__).resolve().parent.parent
# override=False préserve un éventuel changement dynamique de LLM_MODEL depuis l'interface Streamlit
load_dotenv(RACINE / ".env", override=False)

DEFAULT_OLLAMA_MODELS: tuple[str, ...] = (
    "llama3.2:latest",
    "qwen2.5:1.5b",
    "llama3.2:1b",
    "gemma4:e2b",
    "qwen3:8b",
)


def list_available_models() -> list[str]:
    """Renvoie la liste des modèles disponibles (détection Ollama locale + modèle actif en repli)."""
    active = (os.getenv("LLM_MODEL") or "llama3.2:latest").strip()
    base_url = (os.getenv("LLM_BASE_URL") or "").strip()
    models: list[str] = []

    if "localhost" in base_url or "127.0.0.1" in base_url:
        tags_url = base_url.rstrip("/")
        if tags_url.endswith("/v1"):
            tags_url = tags_url[:-3]
        tags_url = f"{tags_url}/api/tags"
        try:
            with urllib.request.urlopen(tags_url, timeout=0.8) as resp:  # noqa: S310
                payload = json.loads(resp.read().decode("utf-8"))
            models = [m["name"] for m in payload.get("models", []) if m.get("name")]
        except Exception:  # noqa: BLE001
            models = []

    if not models:
        models = list(DEFAULT_OLLAMA_MODELS)
    if active and active not in models:
        models.insert(0, active)

    # Placer les modèles rapides en tête si présents
    preferred_order = {name: idx for idx, name in enumerate(DEFAULT_OLLAMA_MODELS)}
    models = sorted(dict.fromkeys(models), key=lambda m: (preferred_order.get(m, 99), m))
    return models


def get_llm(temperature: float = 0.0, **kwargs) -> ChatOpenAI:
    """Renvoie le modèle configuré dans .env. Les appels sont bornés en durée et en longueur."""
    kwargs.setdefault("timeout", 300)
    kwargs.setdefault("max_tokens", 1200)
    kwargs.setdefault("max_retries", 1)
    model = os.getenv("LLM_MODEL")
    base_url = os.getenv("LLM_BASE_URL")
    if not model:
        raise RuntimeError(
            f"LLM_MODEL est vide : créez {RACINE / '.env'} à partir de .env.example."
        )
    # Pour les modèles Qwen3 sur Ollama (/v1/chat/completions), `reasoning_effort="none"`
    # désactive le mode réflexion caché (qui consomme sinon le budget max_tokens et ralentit
    # l'inférence sur CPU) tout en préservant les capacités 8B de tool-calling et JSON structuré.
    if base_url and ("localhost" in base_url or "127.0.0.1" in base_url) and "qwen3" in model.lower():
        extra_body = dict(kwargs.get("extra_body") or {})
        extra_body.setdefault("reasoning_effort", "none")
        kwargs["extra_body"] = extra_body

    return ChatOpenAI(
        base_url=base_url,
        api_key=os.getenv("LLM_API_KEY", "ollama"),
        model=model,
        temperature=temperature,
        **kwargs,
    )
