"""Agent ReAct à la racine — conforme au cahier des charges (section 3.4).

- Agent ReAct créé avec `create_react_agent` (LangGraph)
- Connecté au serveur MCP `mcp_exoplanet_server.py` via `MultiServerMCPClient` et `sys.executable`
- Mémoire conversationnelle `MemorySaver` indexée par `thread_id`
- Modèle `llama3.2` via Ollama (`http://localhost:11434/v1`)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import mcp.client.stdio as _mcp_stdio
from langchain_core.messages import HumanMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent

RACINE = Path(__file__).resolve().parent
SRC = RACINE / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# Sous Jupyter/Windows, sys.stderr (OutStream) n'a pas de fileno() pour subprocess.Popen
_devnull_mcp = open(os.devnull, "w", encoding="utf-8")
if hasattr(_mcp_stdio.stdio_client, "__wrapped__"):
    _mcp_stdio.stdio_client.__wrapped__.__defaults__ = (_devnull_mcp,)

from llm import get_llm  # noqa: E402

SYSTEM_PROMPT = """Tu es un assistant d'analyse scientifique sur le catalogue des exoplanètes confirmées (NASA Exoplanet Archive, table `pscomppars`).

ORDRE D'APPEL OBLIGATOIRE DES TOOLS :
1. Si tu ne connais pas encore les noms exacts des colonnes, appelle d'abord `resumer_dataset`.
2. Pour toute statistique globale ou par groupe (moyenne, médiane, min, max, comptage par modalité), appelle `statistiques`.
3. Pour tout comptage ou statistique sous condition (ex. `pl_rade < 2`), appelle `filtrer_et_compter`.
4. Pour toute question de définition, méthodologie ou article scientifique, appelle `chercher_documentation`.

RÈGLES STRICTES :
- N'invente JAMAIS aucun chiffre, aucune statistique ni aucune citation : utilise exclusivement les valeurs retournées par les tools MCP.
- Si une question porte sur une donnée absente du catalogue, indique-le clairement.
- Réponds en français, de manière concise et précise, avec les unités exactes (`R_Terre`, `M_Terre`, jours, K, pc)."""

CLIENT_MCP = MultiServerMCPClient(
    {
        "exoplanets": {
            "command": sys.executable,
            "args": [str(RACINE / "mcp_exoplanet_server.py")],
            "transport": "stdio",
            "env": dict(os.environ),
        }
    }
)

_MEMOIRE = MemorySaver()
_AGENT = None


async def _get_agent():
    global _AGENT
    if _AGENT is None:
        tools = await CLIENT_MCP.get_tools()
        llm = get_llm(temperature=0.0, max_tokens=450, timeout=240)
        _AGENT = create_react_agent(
            model=llm,
            tools=tools,
            prompt=SYSTEM_PROMPT,
            checkpointer=_MEMOIRE,
        )
    return _AGENT


async def run_agent(question: str, thread_id: str = "test") -> tuple[str, list[str]]:
    """Exécute l'agent ReAct avec mémoire sur `thread_id` et retourne `(reponse, etapes)`."""
    agent = await _get_agent()
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 10}

    etat_avant = await agent.aget_state(config)
    nb_avant = len(etat_avant.values.get("messages", [])) if etat_avant and etat_avant.values else 0

    etat = await agent.ainvoke(
        {"messages": [HumanMessage(content=question)]},
        config=config,
    )
    messages = etat.get("messages", [])
    nouveaux = messages[nb_avant:]

    etapes: list[str] = []
    for msg in nouveaux:
        for tc in getattr(msg, "tool_calls", None) or []:
            nom = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", None)
            if nom:
                etapes.append(nom)

    reponse = messages[-1].content if messages else ""
    return reponse, etapes
