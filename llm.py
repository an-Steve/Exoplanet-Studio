"""Accès au LLM : fonctionne avec Ollama (local) ou toute API compatible OpenAI."""
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

RACINE = Path(__file__).resolve().parent.parent
load_dotenv(RACINE / ".env", override=True)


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
