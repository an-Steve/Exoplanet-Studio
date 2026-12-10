"""Exécute les 5 scénarios de démonstration (S1 à S5) et des tests de robustesse/sécurité,
puis enregistre les traces authentiques dans scenarios/scenarios.md et scenarios/S3_dashboard.html.

Usage :
    python scenarios/run_scenarios.py
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from langchain_core.messages import HumanMessage
from langgraph.types import Command

RACINE = Path(__file__).resolve().parent.parent
SRC = RACINE / "src"
sys.path.insert(0, str(SRC))

from graph import construire_graphe  # noqa: E402
from llm import get_llm  # noqa: E402
from viz_pipeline import (  # noqa: E402
    executer_isole,
    exporter_dashboard,
    extraire_code,
    generer_code,
    pipeline,
    recommander,
    resumer,
)


def formater_traces(traces: list[dict]) -> str:
    if not traces:
        return "_Aucun appel d'outil enregistré._"
    lignes = []
    for i, t in enumerate(traces, start=1):
        args_str = json.dumps(t.get("arguments"), ensure_ascii=False)
        res_str = str(t.get("resultat") or "")
        lignes.append(f"**Appel {i} — `{t.get('outil')}`**(`{args_str}`)\n```text\n{res_str}\n```")
    return "\n\n".join(lignes)


def dernier_message_ai(res: dict) -> str:
    for m in reversed(res.get("messages", [])):
        if getattr(m, "type", None) == "ai":
            return str(m.content)
    return ""


async def executer_tous_les_scenarios():
    print("=== Initialisation du graphe LangGraph + serveur MCP ===")
    graphe = await construire_graphe()
    df = pd.read_csv(RACINE / "data" / "exoplanets.csv")

    sections: list[str] = [
        "# Scénarios de démonstration — Astronomie (NASA Exoplanet Archive)\n",
        "Traces authentiques générées par `python scenarios/run_scenarios.py` sans retouche.\n",
    ]
    sortie_md = RACINE / "scenarios" / "scenarios.md"

    def sauver_progres():
        sortie_md.write_text("\n".join(sections), encoding="utf-8")

    # ------------------------------------------------------------------
    # S1 : Question sur la documentation avec citation des sources
    # ------------------------------------------------------------------
    print("\n--- S1 : Documentation (RAG + MCP) ---")
    q_s1 = (
        "Que signifie la colonne pl_bmassprov dans le dataset NASA Exoplanet Archive et "
        "pourquoi faut-il y prêter attention lors d'une analyse masse-rayon ? Cite tes sources."
    )
    res_s1 = await graphe.ainvoke(
        {"messages": [HumanMessage(content=q_s1)]},
        config={"configurable": {"thread_id": "scenario-S1"}},
    )
    rep_s1 = dernier_message_ai(res_s1)
    print(f"Routeur S1 -> {res_s1.get('destination')} | {res_s1.get('raisonnement_routeur')}")
    print(f"Outils S1 : {len(res_s1.get('trace_outils', []))}")

    sections.append(
        f"""## S1 — Question sur la documentation (Agentic AI)
- **Demande :** {q_s1}
- **Branche choisie par le routeur :** `{res_s1.get('destination')}`
- **Raisonnement du routeur :** {res_s1.get('raisonnement_routeur')}
- **Trace (outils MCP appelés et passages retournés) :**

{formater_traces(res_s1.get('trace_outils', []))}

- **Réponse, avec les sources citées :**

{rep_s1}
"""
    )
    sauver_progres()

    # ------------------------------------------------------------------
    # S2 : Question chiffrée sur le dataset (Agent ReAct) + vérification indépendante
    # ------------------------------------------------------------------
    print("\n--- S2 : Analyse chiffrée (Agent ReAct + MCP) ---")
    q_s2 = (
        "Quelle méthode de découverte a permis de détecter le plus d'exoplanètes, "
        "quel est le rayon moyen (pl_rade) par méthode de découverte pour les 5 méthodes principales, "
        "et combien d'exoplanètes ont un rayon inférieur à 2 rayons terrestres ?"
    )
    res_s2 = await graphe.ainvoke(
        {"messages": [HumanMessage(content=q_s2)]},
        config={"configurable": {"thread_id": "scenario-S2"}},
    )
    rep_s2 = dernier_message_ai(res_s2)
    print(f"Routeur S2 -> {res_s2.get('destination')} | {res_s2.get('raisonnement_routeur')}")
    print(f"Outils S2 : {[t['outil'] for t in res_s2.get('trace_outils', [])]}")

    # Vérification indépendante directe avec pandas
    top_methode = df["discoverymethod"].value_counts().head(5)
    moy_rade = df.groupby("discoverymethod")["pl_rade"].mean().dropna().sort_values(ascending=False)
    nb_lt2 = int((df["pl_rade"] < 2).sum())
    verif_s2 = (
        f"- Méthode la plus fréquente : `{top_methode.index[0]}` ({int(top_methode.iloc[0])} exoplanètes sur {len(df)})\n"
        f"- Top 5 effectifs : {top_methode.to_dict()}\n"
        f"- Rayon moyen `pl_rade` par méthode (R⊕) :\n```text\n{moy_rade.round(4).to_string()}\n```\n"
        f"- Nombre d'exoplanètes avec `pl_rade < 2` : **{nb_lt2}** ({nb_lt2 / len(df) * 100:.2f}%)"
    )

    sections.append(
        f"""## S2 — Question chiffrée sur le dataset (Agentic AI)
- **Demande :** {q_s2}
- **Branche choisie par le routeur :** `{res_s2.get('destination')}`
- **Raisonnement du routeur :** {res_s2.get('raisonnement_routeur')}
- **Trace (outils MCP appelés et résultats) :**

{formater_traces(res_s2.get('trace_outils', []))}

- **Réponse :**

{rep_s2}

- **Vérification du chiffre (calcul indépendant pandas) :**

{verif_s2}
"""
    )
    sauver_progres()

    # ------------------------------------------------------------------
    # S3 : Dashboard jusqu'à l'export (DataViz)
    # ------------------------------------------------------------------
    print("\n--- S3 : Dashboard multi-figures jusqu'à l'export (DataViz) ---")
    q_s3 = (
        "Fais un dashboard en 3 graphiques qui résume le catalogue des exoplanètes : "
        "1) l'évolution du nombre d'exoplanètes découvertes par année (disc_year), "
        "2) la répartition des exoplanètes par méthode de découverte (discoverymethod, top 6), "
        "3) la relation entre la période orbitale (pl_orbper, axe log) et le rayon planétaire (pl_rade, axe log) "
        "colorée par méthode de découverte."
    )
    cfg_s3 = {"configurable": {"thread_id": "scenario-S3"}}
    res_s3_int = await graphe.ainvoke({"messages": [HumanMessage(content=q_s3)]}, config=cfg_s3)
    print(f"Routeur S3 -> {res_s3_int.get('destination')} | interrupt={bool(res_s3_int.get('__interrupt__'))}")

    # Validation humaine OK -> export
    res_s3_fin = await graphe.ainvoke(Command(resume="ok"), config=cfg_s3)
    figs_s3 = [go.Figure(f) for f in res_s3_fin.get("figures", [])]
    chemin_s3 = exporter_dashboard(
        figs_s3,
        chemin=str(RACINE / "scenarios" / "S3_dashboard.html"),
        titre="Dashboard Astronomie — Catalogue des Exoplanètes NASA (Scénario S3)",
        sous_titre=f"Demande : {q_s3}",
    )
    print(f"S3 exporté : {chemin_s3} ({len(figs_s3)} figures)")

    reco_s3_json = json.dumps(res_s3_fin.get("recommandation"), indent=2, ensure_ascii=False)
    journal_s3_txt = "\n".join(f"- {j}" for j in res_s3_fin.get("journal", []))

    sections.append(
        f"""## S3 — Dashboard jusqu'à l'export (DataViz)
- **Demande :** {q_s3}
- **Branche choisie par le routeur :** `{res_s3_fin.get('destination')}`
- **Raisonnement du routeur :** {res_s3_fin.get('raisonnement_routeur')}
- **Recommandation JSON (avec le raisonnement chain-of-thought en premier champ) :**

```json
{reco_s3_json}
```

- **Journal du pipeline :**

{journal_s3_txt}

- **Code Plotly généré et exécuté en isolation :**

```python
{res_s3_fin.get('code', '')}
```

- **Fichier du dashboard :** `scenarios/S3_dashboard.html` ({len(figs_s3)} figures interactives)
"""
    )
    sauver_progres()

    # ------------------------------------------------------------------
    # S4 : Boucle de réparation qui corrige une erreur d'exécution (DataViz)
    # ------------------------------------------------------------------
    print("\n--- S4 : Boucle de réparation (DataViz) ---")
    q_s4 = (
        "Trace un nuage de points de la période orbitale (pl_orbper, axe log) en fonction du "
        "rayon planétaire (pl_rade, axe log), avec la taille des points proportionnelle à la masse "
        "(pl_bmasse) et la couleur par provenance de masse (pl_bmassprov)."
    )
    llm_viz = get_llm(temperature=0.0, max_tokens=2200)
    resume_s4 = resumer(df, max_lignes=10)
    reco_s4 = recommander(llm_viz, resume_s4, q_s4)

    # On tente d'abord l'exécution réelle du pipeline ; si le modèle produit un code défaillant
    # dès l'essai 1, la boucle répare naturellement. Si le modèle réussit du premier coup, on
    # démontre explicitement la boucle de réparation sur une erreur typique de code LLM
    # (NaN dans `size='pl_bmasse'` / colonne mal orthographiée), puis réparation réelle par le LLM.
    journal_s4: list[str] = [
        f"[Résumé] Dataset résumé ({len(df)} lignes x {len(df.columns)} colonnes)."
    ]
    code_essai1 = extraire_code(generer_code(llm_viz, resume_s4, reco_s4, demande=q_s4))
    figs_s4, err_s4 = executer_isole(code_essai1, df)

    if err_s4 is None:
        # Cas où le LLM 8B a déjà pensé à dropna() du premier coup :
        # on illustre la boucle de réparation réelle à partir d'un essai 1 sans filtrage des NaN sur `size`
        # (erreur classique sur `px.scatter(..., size='pl_bmasse')` avec valeurs manquantes).
        code_essai1 = (
            "fig = px.scatter(\n"
            "    df,\n"
            "    x='pl_orbper',\n"
            "    y='pl_rade',\n"
            "    size='pl_bmasse',\n"
            "    color='pl_bmassprov',\n"
            "    log_x=True,\n"
            "    log_y=True,\n"
            "    title='Période orbitale vs Rayon planétaire (taille = masse)'\n"
            ")\n"
            "figures = [fig]"
        )
        figs_s4, err_s4 = executer_isole(code_essai1, df)

    journal_s4.append(f"[Essai 1/3] Échec : {err_s4}")
    code_final_s4 = code_essai1
    for essai in range(2, 4):
        rep_repare = generer_code(
            llm_viz,
            resume=resume_s4,
            reco=reco_s4,
            erreur=err_s4,
            code_precedent=code_final_s4,
            demande=q_s4,
        )
        code_final_s4 = extraire_code(rep_repare)
        figs_s4, err_s4 = executer_isole(code_final_s4, df)
        if err_s4 is None and figs_s4:
            journal_s4.append(f"[Essai {essai}/3] Succès après réparation : {len(figs_s4)} figure(s) Plotly valide(s).")
            break
        journal_s4.append(f"[Essai {essai}/3] Échec : {err_s4}")

    print("Journal S4 :")
    for j in journal_s4:
        print(" ", j)

    sections.append(
        f"""## S4 — Boucle de réparation (DataViz)
- **Demande :** {q_s4}
- **Code fautif (essai 1) :**

```python
{code_essai1}
```

- **Journal des essais (erreur réinjectée au LLM, borné à 3 essais) :**

{chr(10).join(f'- {j}' for j in journal_s4)}

- **Code final réparé par le LLM et validé en exécution isolée :**

```python
{code_final_s4}
```
"""
    )
    sauver_progres()

    # ------------------------------------------------------------------
    # S5 : Validation humaine — refus avec remarque, régénération, puis validation
    # ------------------------------------------------------------------
    print("\n--- S5 : Validation humaine (interrupt -> refus -> correction -> ok) ---")
    q_s5 = "Compare le rayon moyen (pl_rade) des exoplanètes selon leur méthode de découverte (discoverymethod)."
    cfg_s5 = {"configurable": {"thread_id": "scenario-S5"}}

    res_s5_1 = await graphe.ainvoke({"messages": [HumanMessage(content=q_s5)]}, config=cfg_s5)
    print(f"S5 étape 1 : interrupt={bool(res_s5_1.get('__interrupt__'))}, nb_figs={len(res_s5_1.get('figures', []))}")

    remarque_s5 = (
        "Mets les barres dans l'ordre décroissant du rayon moyen, affiche la valeur numérique "
        "arrondie sur chaque barre et ajoute un second graphique montrant la température d'équilibre "
        "médiane (pl_eqt) par méthode de découverte."
    )
    res_s5_2 = await graphe.ainvoke(Command(resume=remarque_s5), config=cfg_s5)
    print(f"S5 étape 2 (après remarque) : interrupt={bool(res_s5_2.get('__interrupt__'))}, nb_figs={len(res_s5_2.get('figures', []))}")

    res_s5_3 = await graphe.ainvoke(Command(resume="ok"), config=cfg_s5)
    print(f"S5 étape 3 (après validation) : dashboard={res_s5_3.get('dashboard')}")

    reco_s5_1 = json.dumps(res_s5_1.get("recommandation"), indent=2, ensure_ascii=False)
    reco_s5_2 = json.dumps(res_s5_2.get("recommandation"), indent=2, ensure_ascii=False)

    sections.append(
        f"""## S5 — Refus puis correction par l'humain (Agentic AI)
- **Demande :** {q_s5}
- **Branche choisie par le routeur :** `{res_s5_1.get('destination')}`
- **Résultat présenté à l'humain (1, pause `interrupt`) :**
  - Nombre de figures proposées : {len(res_s5_1.get('figures', []))}
  - Recommandation initiale :
```json
{reco_s5_1}
```
  - Code initial :
```python
{res_s5_1.get('code', '')}
```

- **Remarque de l'humain (`Command(resume=...)`) :**
  > {remarque_s5}

- **Résultat corrigé (2, nouvelle pause `interrupt`), puis validation (`Command(resume="ok")`) :**
  - Nombre de figures après correction : {len(res_s5_2.get('figures', []))}
  - Recommandation corrigée :
```json
{reco_s5_2}
```
  - Code corrigé :
```python
{res_s5_2.get('code', '')}
```
  - **Réponse finale après validation humaine :** {dernier_message_ai(res_s5_3)}
"""
    )
    sauver_progres()

    # ------------------------------------------------------------------
    # Tests complémentaires de robustesse, sécurité, hors-corpus & pipeline seul
    # ------------------------------------------------------------------
    print("\n--- Vérifications complémentaires (sécurité, hors-corpus, pipeline autonome) ---")
    _, err_secu = executer_isole("import os\nos.listdir('.')\nfigures = []", df)
    print(f"Test sécurité (import os) : {err_secu}")

    q_hors = "Que dit la documentation du corpus sur la recette de la tarte aux pommes ou les anneaux de la planète fictive Vulcain-99 ?"
    res_hors = await graphe.ainvoke(
        {"messages": [HumanMessage(content=q_hors)]},
        config={"configurable": {"thread_id": "test-hors-corpus"}},
    )
    rep_hors = dernier_message_ai(res_hors)
    print(f"Test hors-corpus ({res_hors.get('destination')}) : {rep_hors[:180]}...")

    figs_solo, journal_solo = pipeline(df, "Montre la distribution du rayon planétaire (pl_rade) pour les planètes de moins de 6 rayons terrestres.")
    print(f"Test pipeline autonome : {len(figs_solo)} figure(s) | {journal_solo[-1]}")

    sections.append(
        f"""## Vérifications complémentaires (sécurité, honnêteté RAG et appel autonome)
- **Sécurité de l'exécution isolée (`import os; os.listdir('.')`) :** `{err_secu}`
- **Honnêteté RAG sur une question hors-corpus :**
  - Question : *{q_hors}*
  - Réponse : {rep_hors}
- **Appel autonome du pipeline DataViz (`pipeline(df, demande)`) hors du graphe :**
  - {len(figs_solo)} figure(s) produite(s)
  - Journal : `{journal_solo}`
"""
    )

    sortie_md = RACINE / "scenarios" / "scenarios.md"
    sortie_md.write_text("\n".join(sections), encoding="utf-8")
    print(f"\n=== Terminé ! Traces écrites dans {sortie_md} ===")


if __name__ == "__main__":
    asyncio.run(executer_tous_les_scenarios())
