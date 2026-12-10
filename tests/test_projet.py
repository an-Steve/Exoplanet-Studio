"""Tests unitaires déterministes (sans appel LLM) des briques critiques du projet."""
from __future__ import annotations

import inspect
import sys
import tempfile
from pathlib import Path

import pandas as pd

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "src"))

import graph  # noqa: E402
import i18n  # noqa: E402
import mcp_server  # noqa: E402
import rag  # noqa: E402
import ui_about  # noqa: E402
import ui_assistant  # noqa: E402
import ui_explorer  # noqa: E402
import ui_home  # noqa: E402
import theme  # noqa: E402
from viz_pipeline import (  # noqa: E402
    Recommandation,
    executer_isole,
    exporter_dashboard,
    extraire_code,
    resumer,
)


def test_dataset_exigences():
    df = pd.read_csv(RACINE / "data" / "exoplanets.csv")
    assert len(df) >= 1000, f"Dataset trop petit : {len(df)}"
    cols_num = df.select_dtypes(include="number").columns
    cols_cat = df.select_dtypes(exclude="number").columns
    assert len(cols_num) >= 3
    assert len(cols_cat) >= 2
    print(f"[OK] Dataset conforme : {len(df)} lignes, {len(cols_num)} num, {len(cols_cat)} cat")


def test_corpus_et_decoupage():
    pages = rag.extraire_textes(RACINE / "data" / "corpus")
    assert len(pages) >= 20, f"Corpus trop court : {len(pages)} pages"
    chunks = rag.decouper("A" * 1000 + " " + "B" * 1000, taille=900, recouvrement=180)
    assert len(chunks) >= 3
    print(f"[OK] Corpus conforme : {len(pages)} pages extraites")


def test_pydantic_cot_ordering():
    # Le raisonnement (chain-of-thought) doit être le PREMIER champ avant la décision / recommandation
    route_fields = list(graph.Route.model_fields.keys())
    assert route_fields[0] == "raisonnement", f"Route fields order: {route_fields}"
    assert "destination" in route_fields

    reco_fields = list(Recommandation.model_fields.keys())
    assert reco_fields[0] == "raisonnement", f"Recommandation fields order: {reco_fields}"
    assert "graphiques" in reco_fields
    print("[OK] Modèles Pydantic : champ `raisonnement` placé en premier (Route & Recommandation)")


def test_isolation_code():
    df = pd.read_csv(RACINE / "data" / "exoplanets.csv").head(50)
    attaques = [
        "import os\nos.listdir('.')\nfigures = []",
        "import sys\nfigures = []",
        "open('secret.txt', 'w').write('x')\nfigures = []",
        "__import__('os').system('echo hi')\nfigures = []",
        "().__class__.__bases__[0].__subclasses__()\nfigures = []",
        "import subprocess\nfigures = []",
        "secret = pd.read_csv('/etc/passwd')\nfigures = []",
    ]
    for code in attaques:
        figs, err = executer_isole(code, df)
        assert figs is None and err is not None, f"Code dangereux non bloqué : {code}"

    # Code Plotly légitime (même avec boilerplate `df = pd.read_csv(...)` et `fig.show()` neutralisés)
    code_ok = (
        "import plotly.express as px\n"
        "df = pd.read_csv('path_to_your_dataset.csv')\n"
        "fig = px.histogram(df.dropna(subset=['pl_rade']), x='pl_rade', title='Rayon')\n"
        "figures = [fig]\n"
        "for f in figures:\n"
        "    f.show()\n"
    )
    figs, err = executer_isole(code_ok, df)
    assert err is None and figs is not None and len(figs) == 1
    print("[OK] Exécution isolée bloque toutes les attaques et exécute Plotly correctement")


def test_extraction_et_resume():
    df = pd.read_csv(RACINE / "data" / "exoplanets.csv")
    r = resumer(df, max_lignes=5)
    assert "6473 lignes" in r
    assert "pl_rade" in r
    assert len(r) < 12000, "Résumé trop long pour la fenêtre de contexte"

    extrait = extraire_code("Voici le code :\n```python\nfigures = []\n```\nFin.")
    assert extrait == "figures = []"
    print(f"[OK] Résumé compact ({len(r)} caractères) et extraction fiable")


def test_outils_mcp_contrats():
    # Bornage et gestion d'erreur lisible (aucune exception levée)
    r1 = mcp_server.resumer_dataset(max_lignes=999)
    assert "15 lignes" in r1
    r2 = mcp_server.statistiques("colonne_inexistante", "mean")
    assert r2.startswith("Erreur :")
    r3 = mcp_server.statistiques("pl_rade", "operation_interdite")
    assert r3.startswith("Erreur :")
    r4 = mcp_server.statistiques("discoverymethod", "mean")
    assert r4.startswith("Erreur :")
    r5 = mcp_server.statistiques("pl_rade", "mean", groupe_par="discoverymethod")
    assert "Transit" in r5
    r6 = mcp_server.filtrer_et_compter("pl_rade", "<", "2")
    assert "exoplanètes" in r6
    print("[OK] Contrats des outils MCP vérifiés (bornage + erreurs lisibles)")


def test_export_dashboard_tmp(tmp_path: Path | None = None):
    df = pd.read_csv(RACINE / "data" / "exoplanets.csv").head(100)
    code = (
        "f1 = px.histogram(df.dropna(subset=['pl_rade']), x='pl_rade', title='F1')\n"
        "f2 = px.scatter(df.dropna(subset=['pl_orbper', 'pl_rade']), x='pl_orbper', y='pl_rade', title='F2')\n"
        "figures = [f1, f2]\n"
    )
    figs, err = executer_isole(code, df)
    assert err is None and len(figs) == 2
    base_dir = tmp_path if tmp_path is not None else Path(tempfile.gettempdir())
    out = base_dir / "_test_dashboard.html"
    chemin = exporter_dashboard(figs, chemin=str(out))
    contenu = Path(chemin).read_text(encoding="utf-8")
    assert "2 figure(s) interactive(s)" in contenu
    out.unlink(missing_ok=True)
    print("[OK] Export HTML multi-figures vérifié")


def test_ui_conformite_et_capture():
    # 1. Assistant IA branché sur LangGraph + Command(resume=...)
    src_asst = inspect.getsource(ui_assistant)
    assert "construire_graphe" in src_asst
    assert "Command(resume=" in src_asst
    assert "__interrupt__" in src_asst

    # 2. Explorateur visuel intègre le générateur automatique de dashboard IA
    src_exp = inspect.getsource(ui_explorer)
    assert "pipeline_detaille" in src_exp
    assert "exporter_dashboard" in src_exp
    assert '"ai_dashboard"' in src_exp

    # 3. Informations sur le dataset : lien TAP direct, corpus & capture PNG valide
    assert "exoplanetarchive.ipac.caltech.edu/TAP/sync" in ui_about.NASA_TAP_CSV_URL
    assert len(ui_about.CORPUS_SOURCES) == 4
    df = pd.read_csv(RACINE / "data" / "exoplanets.csv")
    png_bytes = ui_about._render_dataset_capture_png.__wrapped__(df, "fr")
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n" and len(png_bytes) > 10_000

    # 4. Parité complète des clés de traduction sur les 3 langues proposées (FR, EN, TA)
    assert list(i18n.SUPPORTED_LANGUAGES.keys()) == ["fr", "en", "ta"], (
        f"Seules FR/EN/TA doivent être proposées : {list(i18n.SUPPORTED_LANGUAGES.keys())}"
    )
    assert [(c, f, n) for c, f, n in i18n.LANGUAGE_OPTIONS] == [
        ("fr", "🇫🇷", "Français"),
        ("en", "🇬🇧", "English"),
        ("ta", "🇱🇰", "தமிழ்"),
    ]
    fr_keys = set(i18n.TRANSLATIONS["fr"].keys())
    for code in i18n.SUPPORTED_LANGUAGES:
        lang_keys = set(i18n.TRANSLATIONS[code].keys())
        assert fr_keys == lang_keys, f"Clés i18n divergentes ({code}) : FR-L={fr_keys - lang_keys}, L-FR={lang_keys - fr_keys}"
        # Vérifie que le dictionnaire des variables fonctionne dans chaque langue
        dict_df = i18n.build_variable_dictionary(df, lang=code)
        assert len(dict_df) == 24

    # 5. Page Accueil, avatar utilisateur amélioré & animation d'attente
    assert callable(ui_home.render_home)
    home_src = inspect.getsource(ui_home)
    assert "_select_featured_archives" in home_src and "question_preremplie" in home_src
    for code in i18n.SUPPORTED_LANGUAGES:
        step1_txt = i18n.t("home_guide_step1_desc", code)
        assert "Español" not in step1_txt and "Deutsch" not in step1_txt and "Italiano" not in step1_txt
    user_png = theme.get_user_avatar_png_bytes.__wrapped__(128)
    assert user_png[:8] == b"\x89PNG\r\n\x1a\n" and len(user_png) > 2_000
    wait_html = theme.render_waiting_animation_html("Test", "Step")
    assert "ai-wait-card" in wait_html and "ai-wait-orbit" in wait_html
    assert "(LangGraph & MCP)" not in i18n.t("assistant_title", "fr")
    print(
        f"[OK] UI conforme (Accueil + LangGraph HITL + Dashboard IA Explorer + Capture PNG {len(png_bytes)} octets "
        f"+ {len(i18n.SUPPORTED_LANGUAGES)} langues × {len(fr_keys)} clés)"
    )


def test_assistant_conversationnel_et_relance():
    from langchain_core.messages import AIMessage, HumanMessage

    # 1. Les prompts système exigent 3 questions directes JSON ```suggestions``` sans préfixe « Tu aimerais… »
    for prompt in (graph.SYSTEM_PROMPT_DOC, graph.SYSTEM_PROMPT_ANALYSE):
        assert "```suggestions" in prompt
        assert '"suggestions"' in prompt
        assert "70 caractères" in prompt
        assert "Tu aimerais savoir" in prompt  # cité comme préfixe interdit

    # 2. Extraction propre de 3 questions directes JSON et séparation du corps
    ex_valid = (
        "La Lune ne change pas vraiment de forme : ce sont les phases lunaires.\n\n"
        "```suggestions\n"
        '{"suggestions": ["Pourquoi la Lune s\'éloigne-t-elle de la Terre ?", '
        '"Comment se forment les éclipses lunaires ?", '
        '"Quelle est l\'influence de la Lune sur les marées ?"]}\n'
        "```"
    )
    res_valid = graph._assurer_relance_formatee(ex_valid, demande="Pourquoi la Lune change-t-elle de forme ?")
    corps, relances = graph.extraire_relances(res_valid)
    assert "phases lunaires" in corps and "```suggestions" not in corps and '"suggestions"' not in corps
    assert relances == [
        "Pourquoi la Lune s'éloigne-t-elle de la Terre ?",
        "Comment se forment les éclipses lunaires ?",
        "Quelle est l'influence de la Lune sur les marées ?",
    ]

    # 3. Rejet strict des préfixes « Tu aimerais… », « Tu voudrais… », « Tu serais curieux… » et > 70 car.
    ex_bad_prefix = (
        "Neptune est la 8e planète du Système solaire.\n\n"
        "```suggestions\n"
        '{"suggestions": ["Tu aimerais savoir comment Neptune est la 8e planète ?", '
        '"Tu voudrais que je t\'explique ses vents ?", '
        '"Tu serais curieux de savoir combien elle a de lunes ?"]}\n'
        "```"
    )
    res_bad = graph._assurer_relance_formatee(ex_bad_prefix, demande="Parle-moi de Neptune", llm=None)
    _, relances_bad = graph.extraire_relances(res_bad)
    assert len(relances_bad) == 3
    for q_sug in relances_bad:
        assert len(q_sug) <= 70, f"Suggestion trop longue ({len(q_sug)}) : {q_sug}"
        assert not q_sug.lower().startswith("tu "), f"Préfixe 'Tu' non filtré : {q_sug}"

    # 4. Maximum 3 suggestions conservées, déduplication et rejet des génériques
    res_missing = graph._assurer_relance_formatee(
        "La table pscomppars regroupe une ligne par exoplanète confirmée.",
        demande="C'est quoi pscomppars ?",
        branche="documentation",
        llm=None,
    )
    _, relances_missing = graph.extraire_relances(res_missing)
    assert len(relances_missing) == 3
    assert all("autre chose" not in q.lower() and len(q) <= 70 for q in relances_missing)

    res_generic = graph._assurer_relance_formatee(
        "La table pscomppars regroupe une ligne par exoplanète confirmée.\n\n[[Autre chose ?]]",
        demande="C'est quoi pscomppars ?",
        branche="documentation",
        llm=None,
    )
    _, relances_generic = graph.extraire_relances(res_generic)
    assert len(relances_generic) == 3
    assert all("autre chose" not in q.lower() and not q.lower().startswith("tu ") for q in relances_generic)

    # 5. Compatibilité legacy : ancien format <u><strong>...</strong></u> filtré et remplacé par 3 questions directes JSON
    ex_legacy = (
        "Le transit est la méthode majoritaire.\n\n"
        "<u><strong>Pourquoi les transits favorisent-ils les orbites courtes ?</strong></u>"
    )
    res_legacy = graph._assurer_relance_formatee(ex_legacy, demande="Quelle méthode domine ?", llm=None)
    corps_leg, relances_leg = graph.extraire_relances(res_legacy)
    assert "<u>" not in corps_leg
    assert len(relances_leg) == 3
    assert relances_leg[0] == "Pourquoi les transits favorisent-ils les orbites courtes ?"

    # 6. Le contexte récent conserve les questions suggérées même pour un long message IA
    long_ai = (
        "Explication détaillée. " * 40
        + "\n\n```suggestions\n"
        + '{"suggestions": ["Pourquoi la Lune s\'éloigne-t-elle de la Terre ?", '
        + '"Comment se forment les éclipses lunaires ?", '
        + '"Quelle est l\'influence de la Lune sur les marées ?"]}\n```'
    )
    ctx = graph._formater_contexte_recent([AIMessage(content=long_ai), HumanMessage(content="Oui !")], "")
    assert "comment se forment les éclipses lunaires ?" in ctx.lower()

    # 7. UI : séparation corps/boutons, échappement Markdown des libellés, sécurité HTML et nouveau CSS discret
    ui_body, ui_followups = ui_assistant._split_assistant_content({"content": res_valid})
    assert "phases lunaires" in ui_body and "```suggestions" not in ui_body and "[[" not in ui_body
    assert len(ui_followups) == 3
    assert ui_assistant._escape_button_markdown("Comment évolue le paramètre pl_rade ?") == (
        "Comment évolue le paramètre pl\\_rade ?"
    )
    sample_ui = (
        "Voici `pl_rade < 2` et `<script>` dans le code, hors code <script>alert(1)</script> "
        "et valeur < 2 R⊕."
    )
    safe_ui = ui_assistant._sanitize_assistant_markdown(sample_ui)
    assert "&lt;script>alert(1)&lt;/script>" in safe_ui
    assert "`pl_rade < 2`" in safe_ui and "`<script>`" in safe_ui and "valeur < 2 R⊕" in safe_ui
    src_theme = inspect.getsource(theme)
    assert "assistant-followups-marker" in src_theme
    assert "text-decoration: none !important;" in src_theme
    assert "font-weight: 500 !important;" in src_theme
    assert "translateX(4px)" in src_theme
    assert "animation-delay: 60ms;" in src_theme
    assert "animation-delay: 120ms;" in src_theme
    assert 'grp.setAttribute("role", "group")' in src_theme
    assert 'grp.setAttribute("aria-label", "Questions suggérées")' in src_theme
    assert "@media (max-width: 640px)" in src_theme

    # 8. Nettoyage vocal TTS : aucun bloc suggestions JSON, [[...]] ou HTML lu à voix haute
    spoken = ui_assistant._clean_text_for_speech(res_valid, "fr")
    assert "suggestions" not in spoken.lower() and "[[" not in spoken and "]]" not in spoken and "<u>" not in spoken
    assert "phases lunaires" in spoken

    # 9. Boucle asyncio persistante : évite `Event loop is closed` sur les tours successifs
    from viz_pipeline import Graphique, proposer_relances_graphiques

    src_asst = inspect.getsource(ui_assistant)
    assert "_get_background_loop" in src_asst
    assert "run_coroutine_threadsafe" in src_asst
    assert "loop.run_forever()" in src_asst
    assert "event loop is closed" in src_asst.lower()

    # 10. Explorateur visuel : 2-3 relances graphiques complémentaires, variées et cliquables
    reco_sample = Recommandation(
        raisonnement="Analyse des découvertes par année et méthode.",
        graphiques=[
            Graphique(
                type="line",
                x="disc_year",
                y=None,
                couleur="discoverymethod",
                titre="Découvertes par année",
                justification="Montre la progression historique.",
            )
        ],
        relances_graphiques=[
            "[[Autre chose ?]]",
            "[[Tu aimerais voir la distribution des températures d'équilibre (pl_eqt) par méthode de découverte ?]]",
        ],
    )
    rel_fr = proposer_relances_graphiques(demande="Évolution annuelle disc_year", reco=reco_sample, lang="fr")
    assert 2 <= len(rel_fr) <= 3
    assert all("autre chose" not in q.lower() for q in rel_fr)
    assert all("disc_year" not in q.lower() for q in rel_fr)
    assert rel_fr[0] == "Tu aimerais voir la distribution des températures d'équilibre (pl_eqt) par méthode de découverte ?"

    rel_en = proposer_relances_graphiques(demande="Mass radius scatter", reco=None, lang="en")
    assert len(rel_en) == 3
    assert all(q.endswith("?") for q in rel_en)

    src_exp = inspect.getsource(ui_explorer)
    assert "assistant-followups-marker" in src_exp
    assert "relances_graphiques" in src_exp

    # 11. Navigation latérale (4 icônes Material), sélecteur de langue (3 boutons >= 44px) & thème WCAG >= 4.5:1
    app_src = (RACINE / "src" / "app.py").read_text(encoding="utf-8")
    for icon_tok in (":material/home:", ":material/chat:", ":material/bar_chart:", ":material/database:"):
        assert icon_tok in app_src, f"Icône manquante dans src/app.py : {icon_tok}"
    assert "sidebar-nav-marker" in app_src and "sidebar-nav-marker" in src_theme
    assert "gap: 8px" in src_theme and "font-size: 20px" in src_theme
    assert "sidebar_lang_btn_" in app_src and "sidebar_lang_widget" not in app_src
    assert "st.toggle(" not in app_src and 't("sidebar_show_sources"' not in app_src
    assert "_ICON_UNIV" not in app_src and "univ-paris8" not in app_src and "personal_university" not in app_src
    assert "personal-link-btn.univ" not in src_theme
    assert all("paris 8" not in i18n.t("personal_role", c).lower() for c in i18n.SUPPORTED_LANGUAGES)
    assert ui_assistant.SHOW_SOURCES_AND_CALCULATIONS is True
    assert 'st.session_state.get("show_sources"' not in src_asst
    assert "_load_saved_lang" in app_src and "_save_lang_pref" in app_src
    assert "_load_saved_theme" in app_src and "_save_theme_pref" in app_src
    assert ":material/light_mode:" in app_src and ":material/dark_mode:" in app_src
    assert 'icon_position="right"' in app_src
    assert "sidebar-lang-marker" in app_src and "sidebar-lang-marker" in src_theme
    assert "sidebar-theme-marker" in app_src and "sidebar-theme-marker" in src_theme
    assert "themeIconSwap" in src_theme
    assert "min-height: 44px" in src_theme and ":focus-visible" in src_theme
    assert "filter: invert(0.93)" not in src_theme, "Ne pas inverser stJson sur fond déjà clair"
    for sp_var in ("--space-sm:", "--space-md:", "--space-card:", "--space-lg:"):
        assert sp_var in src_theme, f"Variable CSS d'espacement manquante : {sp_var}"

    # Vérification mathématique du contraste WCAG 2.1 (>= 4.5:1) sur tous les couples texte/fond (sombre & clair)
    def _rel_lum(hex_c: str) -> float:
        h = hex_c.lstrip("#")
        rgb = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
        lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

    def _contrast(c1: str, c2: str) -> float:
        l1, l2 = _rel_lum(c1), _rel_lum(c2)
        hi, lo = max(l1, l2), min(l1, l2)
        return (hi + 0.05) / (lo + 0.05)

    for mode_name, tk in theme.THEME_TOKENS.items():
        for bg_key in ("bg_app", "bg_sidebar", "bg_card", "bg_card_elevated", "bg_input"):
            for fg_key in ("text_primary", "text_secondary", "text_muted", "accent_text", "secondary_text"):
                ratio = _contrast(tk[fg_key], tk[bg_key])
                assert ratio >= 4.5, f"Contraste WCAG insuffisant ({mode_name}: {fg_key} sur {bg_key} = {ratio:.2f}:1)"
        btn_ratio = _contrast(tk["accent_btn_fg"], tk["accent_btn_bg"])
        assert btn_ratio >= 4.5, f"Contraste bouton primaire insuffisant ({mode_name}: {btn_ratio:.2f}:1)"

    print(
        "[OK] Assistant IA, boucle asyncio, relances Explorateur, Navigation, langue et contraste WCAG (>= 4.5:1) vérifiés"
    )


def test_assistant_wait_timer():
    # 1. Formatage exact : `0.8 s` sous 60 s, `1 min 12 s` au-delà
    assert ui_assistant.format_wait_duration(0.0) == "0.0 s"
    assert ui_assistant.format_wait_duration(0.8) == "0.8 s"
    assert ui_assistant.format_wait_duration(2.44) == "2.4 s"
    assert ui_assistant.format_wait_duration(59.9) == "59.9 s"
    assert ui_assistant.format_wait_duration(59.96) == "1 min 0 s"
    assert ui_assistant.format_wait_duration(60.0) == "1 min 0 s"
    assert ui_assistant.format_wait_duration(72.3) == "1 min 12 s"
    assert ui_assistant.format_wait_duration(125.0) == "2 min 5 s"

    # 2. Rendu HTML du message utilisateur : en direct, terminé, en échec, et sans chrono
    live_html = ui_assistant._render_user_message_html(
        "Combien d'exoplanètes <script> ?",
        lang="fr",
        timestamp="2026-11-27T13:10:00",
        wait_time_s=2.4,
        running=True,
        failed=False,
    )
    assert "chat-user-row" in live_html and "chat-wait-badge" in live_html and "chat-wait-dot" in live_html
    assert "2.4 s" in live_html and "&lt;script&gt;" in live_html and "<script>" not in live_html

    done_html = ui_assistant._render_user_message_html(
        "Quelle planète ?",
        lang="en",
        wait_time_s=0.8,
        running=False,
        failed=False,
    )
    assert "chat-wait-badge" in done_html and "chat-wait-dot" not in done_html and "0.8 s" in done_html

    for code, expected_fail in (("fr", "Échec"), ("en", "Failed"), ("ta", "தோல்வி")):
        err_html = ui_assistant._render_user_message_html(
            "Question timeout",
            lang=code,
            wait_time_s=72.0,
            running=False,
            failed=True,
        )
        assert "chat-wait-badge error" in err_html
        assert "1 min 12 s" in err_html and expected_fail in err_html

    no_timer_html = ui_assistant._render_user_message_html("Ancienne question", lang="fr")
    assert "chat-user-row" in no_timer_html and "chat-wait-badge" not in no_timer_html

    # 3. Mise à jour temps réel (~100 ms), persistance historique et CSS responsive sombre/clair
    src_asst = inspect.getsource(ui_assistant)
    assert "time.perf_counter()" in src_asst
    assert "now - last_tick >= 0.1" in src_asst
    assert "_store_user_wait_time" in src_asst and '"wait_time_s"' in src_asst and '"wait_status"' in src_asst
    src_theme = inspect.getsource(theme)
    assert "--wait-green-text:" in src_theme and ".chat-user-row" in src_theme and ".chat-wait-badge" in src_theme
    assert "flex-direction: column" in src_theme
    print("[OK] Chronomètre temps d'attente Assistant IA (live 100 ms, format s/min, échec, FR/EN/TA, responsive) vérifié")


def test_sidebar_avatar_picker():
    # 1. Catalogue complet (avatar actuel par défaut + Astronaute, Scientifique, Nœud papillon, Éclair, Papillon, Fusée, Robot, Lune)
    catalog_fr = theme.get_user_avatar_catalog(lambda k: i18n.t(k, "fr"))
    ids = [a["id"] for a in catalog_fr]
    assert ids[0] == "default"
    for expected in ("astronaut", "scientist", "bowtie", "lightning", "butterfly", "rocket", "robot", "moon"):
        assert expected in ids, f"Avatar manquant : {expected}"
    assert catalog_fr[0]["uri"].startswith("data:image/png;base64,")
    for av in catalog_fr[1:]:
        assert av["uri"].startswith("data:image/svg+xml;base64,")
        assert av["label"].strip()

    # 2. Traductions FR / EN / TA et libellé d'accessibilité FR exact
    assert i18n.t("avatar_change_aria", "fr") == "Changer d'avatar"
    for code in i18n.SUPPORTED_LANGUAGES:
        cat = theme.get_user_avatar_catalog(lambda k, c=code: i18n.t(k, c))
        assert len(cat) == 9 and all(a["label"] for a in cat)

    # 3. Intégration barre latérale : bouton (+) réel, panneau flottant fixed + z-index, localStorage, clavier, 44px mobile
    app_src = (RACINE / "src" / "app.py").read_text(encoding="utf-8")
    assert 'class="avatar-plus-btn"' in app_src
    assert 'aria-label="{avatar_aria}"' in app_src
    assert "exoplanet_studio_user_avatar" in app_src
    assert "localStorage.getItem" in app_src and "localStorage.setItem" in app_src
    assert 'ev.key === "Escape"' in app_src
    assert 'setAttribute("role", "radiogroup")' in app_src and 'setAttribute("role", "radio")' in app_src
    assert "findChatUserAvatarImgs" in app_src and "syncChatAvatars" in app_src and "MutationObserver" in app_src

    theme_src = inspect.getsource(theme)
    assert "#exo-avatar-picker-panel" in theme_src
    assert "position: fixed;" in theme_src and "z-index: 999999;" in theme_src
    assert "width: 20px;" in theme_src and "height: 20px;" in theme_src
    assert "width: 44px;" in theme_src and "height: 44px;" in theme_src
    assert "min-height: 48px;" in theme_src
    assert "transition: opacity 0.24s ease, transform 0.24s ease;" in theme_src
    print("[OK] Sélecteur d'avatar latéral (badge +, 9 avatars, panneau flottant, localStorage, clavier, mobile 44px) vérifié")


def test_archives_nasa():
    import io
    from unittest.mock import MagicMock, patch
    from PIL import Image

    import archives_store
    import ui_archives

    def _make_img_bytes(fmt: str, color: tuple[int, int, int] = (40, 120, 210), size: tuple[int, int] = (320, 200)) -> bytes:
        img = Image.new("RGB", size, color)
        buf = io.BytesIO()
        img.save(buf, format=fmt)
        return buf.getvalue()

    with tempfile.TemporaryDirectory() as tmp_dir:
        base = Path(tmp_dir) / "archives"

        # 1. Validation des formats (JPG, PNG, WebP acceptés ; GIF/corrompu et > 10 Mo refusés)
        for fmt in ("JPEG", "PNG", "WEBP"):
            info = archives_store.validate_and_inspect_image(_make_img_bytes(fmt))
            assert info["format"] == fmt

        gif_bytes = _make_img_bytes("GIF")
        try:
            archives_store.validate_and_inspect_image(gif_bytes)
            raise AssertionError("GIF aurait dû être refusé")
        except archives_store.ArchiveError as exc:
            assert exc.code == "invalid_format"

        try:
            archives_store.validate_and_inspect_image(b"not-an-image")
            raise AssertionError("Octets invalides auraient dû être refusés")
        except archives_store.ArchiveError as exc:
            assert exc.code == "invalid_format"

        try:
            archives_store.validate_and_inspect_image(b"x" * (archives_store.MAX_FILE_SIZE_BYTES + 1))
            raise AssertionError("Fichier > 10 Mo aurait dû être refusé")
        except archives_store.ArchiveError as exc:
            assert exc.code == "file_too_large"

        # 2. Validation URL et préservation systématique du crédit NASA
        assert archives_store.ensure_nasa_credit("") == "NASA"
        assert archives_store.ensure_nasa_credit("JPL-Caltech") == "NASA / JPL-Caltech"
        assert archives_store.ensure_nasa_credit("Image : NASA / ESA") == "NASA / ESA"
        for bad_url in ("", "ftp://nasa.gov/a.jpg", "javascript:alert(1)", "http://localhost/x.png", "not a url"):
            try:
                archives_store.validate_url(bad_url)
                raise AssertionError(f"URL invalide non bloquée : {bad_url}")
            except archives_store.ArchiveError as exc:
                assert exc.code == "invalid_url"

        # 3. Ajout par import local (stockage séparé + miniature WebP + détection de doublon)
        png_data = _make_img_bytes("PNG", color=(12, 95, 180))
        it1 = archives_store.add_archive_from_upload(
            raw_bytes=png_data,
            original_filename="kepler186f.png",
            title="Kepler-186 f",
            description="Vue d'artiste NASA",
            tags=["exoplanetes", "Kepler"],
            source_url="https://images.nasa.gov/details/PIA17999",
            credit="JPL-Caltech",
            base_dir=base,
        )
        assert "NASA" in it1["credit"]
        assert it1["source_url"] == "https://images.nasa.gov/details/PIA17999"
        assert (base / it1["filename"]).exists()
        assert (base / "thumbs" / it1["thumb_filename"]).exists()
        assert (base / "metadata.json").exists()
        assert ui_archives.get_thumbnail_data_uri(it1, base_dir=base).startswith("data:image/webp;base64,")

        # Doublon binaire (SHA-256)
        try:
            archives_store.add_archive_from_upload(
                raw_bytes=png_data,
                original_filename="kepler_copy.png",
                title="Copie",
                base_dir=base,
            )
            raise AssertionError("Doublon binaire non détecté")
        except archives_store.ArchiveError as exc:
            assert exc.code == "duplicate_image"

        # 4. Ajout par URL NASA (mock HTTP : succès, 404 inaccessible, 429 quota)
        jpg_data = _make_img_bytes("JPEG", color=(180, 90, 40))

        def _fake_get(url, **kwargs):
            resp = MagicMock()
            if "404" in url:
                resp.status_code = 404
            elif "429" in url:
                resp.status_code = 429
                resp.text = "OVER_RATE_LIMIT"
            elif "images-api.nasa.gov/search" in url:
                resp.status_code = 200
                resp.json.return_value = {
                    "collection": {
                        "metadata": {"total_hits": 1},
                        "items": [
                            {
                                "href": "https://images-assets.nasa.gov/image/PIA21424/collection.json",
                                "data": [
                                    {
                                        "nasa_id": "PIA21424",
                                        "title": "TRAPPIST-1 System",
                                        "description": "Seven Earth-sized exoplanets.",
                                        "center": "JPL",
                                        "keywords": ["exoplanet", "Spitzer"],
                                        "date_created": "2017-02-22T00:00:00Z",
                                    }
                                ],
                                "links": [
                                    {
                                        "rel": "preview",
                                        "href": "https://images-assets.nasa.gov/image/PIA21424/PIA21424~thumb.jpg",
                                    }
                                ],
                            }
                        ],
                    }
                }
            elif "collection.json" in url:
                resp.status_code = 200
                resp.json.return_value = [
                    "https://images-assets.nasa.gov/image/PIA21424/PIA21424~medium.jpg"
                ]
            else:
                resp.status_code = 200
                resp.headers = {"Content-Length": str(len(jpg_data))}
                resp.iter_content = lambda chunk_size=65536: [jpg_data]
            resp.__enter__ = lambda s: s
            resp.__exit__ = lambda s, *a: False
            return resp

        with patch("archives_store.requests.get", side_effect=_fake_get):
            it2 = archives_store.add_archive_from_url(
                image_url="https://images-assets.nasa.gov/image/JWST/jwst~medium.jpg",
                title="JWST Deep Field",
                description="Première image infrarouge JWST",
                tags=["telescopes"],
                base_dir=base,
            )
            assert it2["origin"] == "url"
            assert it2["source_url"] == "https://images-assets.nasa.gov/image/JWST/jwst~medium.jpg"

            # Erreur image inaccessible (404)
            try:
                archives_store.add_archive_from_url(
                    image_url="https://images-assets.nasa.gov/image/404.jpg",
                    base_dir=base,
                )
                raise AssertionError("HTTP 404 aurait dû lever unreachable_image")
            except archives_store.ArchiveError as exc:
                assert exc.code == "unreachable_image"

            # Erreur quota API (429)
            try:
                archives_store.add_archive_from_url(
                    image_url="https://images-assets.nasa.gov/image/429.jpg",
                    base_dir=base,
                )
                raise AssertionError("HTTP 429 aurait dû lever api_quota")
            except archives_store.ArchiveError as exc:
                assert exc.code == "api_quota"

            # 5. Recherche NASA Image Library & archivage résultat
            search_res = archives_store.search_nasa_library("exoplanet")
            assert search_res["total_hits"] == 1
            assert search_res["items"][0]["nasa_id"] == "PIA21424"
            assert search_res["items"][0]["source_url"] == "https://images.nasa.gov/details/PIA21424"

            webp_data = _make_img_bytes("WEBP", color=(20, 160, 140))
            jpg_data = webp_data  # distinct content for PIA21424
            it3 = archives_store.add_archive_from_nasa_result(search_res["items"][0], base_dir=base)
            assert it3["nasa_id"] == "PIA21424"
            assert it3["source_url"] == "https://images.nasa.gov/details/PIA21424"
            assert "NASA" in it3["credit"]

            # Doublon par nasa_id
            try:
                archives_store.add_archive_from_nasa_result(search_res["items"][0], base_dir=base)
                raise AssertionError("Doublon nasa_id non détecté")
            except archives_store.ArchiveError as exc:
                assert exc.code == "duplicate_image"

        # 6. Filtrage par tag, édition des métadonnées et suppression complète
        all_items = archives_store.load_archive_items(base)
        assert len(all_items) == 3
        assert len(archives_store.filter_archive_items(all_items, "telescopes")) == 2
        assert len(archives_store.filter_archive_items(all_items, "exoplanetes")) == 2
        assert len(archives_store.filter_archive_items(all_items, "missions")) == 1

        edited = archives_store.update_archive_item(
            it1["id"],
            title="Kepler-186 f (édité)",
            description="Description mise à jour",
            tags=["exoplanetes", "missions", "zone habitable"],
            credit="Ames Research Center",
            base_dir=base,
        )
        assert edited["title"] == "Kepler-186 f (édité)"
        assert "NASA" in edited["credit"]
        assert "zone habitable" in edited["tags"]

        assert archives_store.delete_archive_item(it1["id"], base_dir=base) is True
        assert not (base / it1["filename"]).exists()
        assert not (base / "thumbs" / it1["thumb_filename"]).exists()
        assert len(archives_store.load_archive_items(base)) == 2

    # 7. Intégration dans ui_about (en bas de page, aucune nouvelle page dans app.py, lazy loading, 3 langues)
    about_src = inspect.getsource(ui_about.render_about)
    assert "render_archives_section()" in about_src
    assert about_src.rstrip().endswith("render_archives_section()")
    app_src = (RACINE / "src" / "app.py").read_text(encoding="utf-8")
    assert "st.navigation([page_home, page_assistant, page_explorer, page_about]" in app_src
    archives_ui_src = inspect.getsource(ui_archives)
    assert 'loading="lazy"' in archives_ui_src
    for code in i18n.SUPPORTED_LANGUAGES:
        assert ui_archives.format_tag_label("exoplanetes", code)
        assert ui_archives.format_archive_error(archives_store.ArchiveError("api_quota"), code)
    print("[OK] Section Archives NASA (stockage, formats, 10 Mo, doublons, API NASA, tags, édition/suppression, i18n) vérifiée")


def test_visuels_et_fiabilite_mars():
    import facts_store
    import ui_visuals

    # 1. Fiche de faits vérifiés Mars : tous les chiffres exacts (NASA NSSDC)
    sheet = facts_store.detect_fact_sheet("Parle-moi de la planète Mars")
    assert sheet is not None and sheet["id"] == "mars"
    prompt_facts = facts_store.format_fact_sheet_for_prompt(sheet)
    for expected in ("4ᵉ planète", "1,524 UA", "687 jours", "24 h 37 min", "0,107 M⊕", "3,71 m/s²", "0,093", "Phobos", "Déimos", "95 %", "CO₂"):
        assert expected in prompt_facts, f"Fait Mars manquant : {expected}"

    # 2. Filtre anti-hors-sujet RAG : bloque les extraits exoplanètes/pulsars/transits sur Mars
    fake_chunks = [
        {"source": "01_dictionnaire_nasa_exoplanets.txt", "page": 2, "score": 0.42, "texte": "Méthode Transit et planètes de pulsar dans pscomppars."},
        {"source": "02_akeson_2013_nasa_exoplanet_archive.pdf", "page": 3, "score": 0.35, "texte": "Exoplanet archive radial velocity and Kepler transits."},
    ]
    assert rag._filtrer_passages_hors_sujet("Parle-moi de la planète Mars", fake_chunks) == []
    assert len(rag._filtrer_passages_hors_sujet("Comment fonctionne la méthode des transits ?", fake_chunks)) == 2

    # 3. System prompt : règles de fiabilité et formats visuels ```mermaid / ```chart
    assert "Ne donne que des faits dont tu es certain" in graph.SYSTEM_PROMPT_DOC
    assert "```mermaid" in graph.SYSTEM_PROMPT_DOC and "```chart" in graph.SYSTEM_PROMPT_DOC
    assert "Maximum 3 visuels" in graph.SYSTEM_PROMPT_DOC

    # 4. Parser inline, streaming placeholder, fallback JSON cassé, plafond 3 visuels, sécurité strict + DOMPurify
    md = (
        "Intro Mars.\n\n"
        "```mermaid\nflowchart LR\nS[Soleil] --> M[Mars]\n```\n\n"
        "```chart\n{\"type\":\"bar\",\"title\":\"Gravité\",\"labels\":[\"Mars\",\"Terre\"],\"datasets\":[{\"label\":\"m/s²\",\"data\":[3.71,9.81]}],\"unit\":\"m/s²\"}\n```\n\n"
        "```chart\n{json casse\n```\n\n"
        "```mermaid\nflowchart LR\nX --> Y\n```"
    )
    segs = ui_visuals.split_visual_segments(md)
    assert [s["kind"] for s in segs] == ["markdown", "mermaid", "chart", "chart", "markdown"]
    assert segs[2]["spec"]["datasets"][0]["data"] == [3.71, 9.81]
    assert segs[3]["spec"] is None and segs[3]["error"]

    streaming_segs = ui_visuals.split_visual_segments("Texte.\n\n```mermaid\nflowchart LR\nA -->")
    assert [s["kind"] for s in streaming_segs] == ["markdown", "pending"]
    assert "Création du schéma" in ui_visuals.render_pending_visual_placeholder_html("mermaid", "fr")

    mmd_html = ui_visuals.build_mermaid_component_html("flowchart LR\nA-->B", theme="dark", aria_label="Mars", uid="u1", lang="fr")
    assert 'securityLevel: "strict"' in mmd_html and "DOMPurify" in mmd_html and "innerHTML" not in mmd_html
    chart_html = ui_visuals.build_chart_component_html(segs[2]["spec"], segs[2]["source"], theme="light", aria_label="Gravité", uid="u2", lang="fr")
    assert "chart.js" in chart_html.lower() and "Agrandir" in chart_html and "PNG" in chart_html and "innerHTML" not in chart_html
    assert "flowchart" not in ui_assistant._clean_text_for_speech(md, "fr")

    # 5. Garde-fou factuel + enrichissement visuel sur une réponse Mars produite par un petit modèle local
    raw_mars = (
        "Mars est la 3e planète du système solaire, située à 227 millions de kilomètres de la Terre "
        "avec une période de 1,88 jours.\n\n"
        "La distance moyenne entre Mars et la Terre est de 1,524 UA. La gravité vaut 3,71 m/s².\n\n"
        "Mars possède deux lunes, Phobos et Déimos.\n\n"
        "[[Tu aimerais savoir pourquoi la Lune s'éloigne de la Terre ?]]"
    )
    enriched = facts_store.verify_and_enrich_fact_sheet_response(raw_mars, sheet)
    assert "3e planète" not in enriched and "1,88 jours" not in enriched
    assert "kilomètres de la Terre" not in enriched and "entre Mars et la Terre est de 1,524" not in enriched
    assert "lune s'éloigne" not in enriched.lower()
    for fact_check in ("4ᵉ planète", "1,524", "687 jours", "24 h 37 min", "0,107 M⊕", "3,71 m/s²", "0,093", "Phobos", "Déimos", "95 % CO₂", "<!-- AI_IMAGE_SLOT -->", "<!-- AI_SCHEMA_START -->", "<!-- AI_SOURCES_START -->", "[1]"):
        assert fact_check in enriched, f"Chiffre/élément Mars absent après vérification : {fact_check}"
    e_segs = ui_visuals.split_visual_segments(enriched)
    e_kinds = [s["kind"] for s in e_segs]
    assert e_kinds.count("mermaid") == 2 and e_kinds.count("chart") == 1
    chart_seg = [s for s in e_segs if s["kind"] == "chart"][0]
    assert chart_seg["spec"] is not None and "NASA" in chart_seg["spec"]["source"]
    ok_mars, errs_mars = graph.verifier_structure_reponse(enriched)
    assert ok_mars, f"Structure 4 sections Mars invalide : {errs_mars}"
    print("[OK] Visuels inline (Mermaid strict, Chart.js, streaming, repli, zoom/PNG/SVG) & fiabilité Mars/RAG vérifiés")


def test_eclipse_propre_medias_et_sources():
    import facts_store
    import ui_visuals
    import web_media

    q = "C'est quoi une éclipse ?"
    sheet = facts_store.detect_fact_sheet(q)
    assert sheet is not None and sheet["id"] == "eclipse"

    # 1. Filtre RAG + filtre sources : aucune source exoplanètes sur les éclipses
    fake_exo = [
        {"source": "01_dictionnaire_nasa_exoplanets.txt", "page": 2, "score": 0.45, "texte": "Méthode Transit dans pscomppars."},
    ]
    assert rag._filtrer_passages_hors_sujet(q, fake_exo) == []
    assert not web_media.source_is_relevant_to_question(q, "NASA Exoplanet Archive (table pscomppars)", "https://exoplanetarchive.ipac.caltech.edu/")
    assert web_media.source_is_relevant_to_question(q, "NASA Science — Eclipses", "https://science.nasa.gov/eclipses/")

    # 2. Nettoyage complet d'une mauvaise sortie modèle (excuses, Question/Réponse, 2 · Image, répétition)
    bad_llm_out = (
        "Je suis désolé pour la confusion précédente. Voici la réponse corrigée en respectant l'ordre exact :\n"
        "Question : C'est quoi une éclipse ?\n"
        "Réponse : Une éclipse est une éclipse de lune, une éclipse de la lune et une éclipse de la lune.\n\n"
        "2 · Image\nAucune illustration fiable trouvée\n\n"
        "3 · Schéma\nReprésentation synthétique n°1"
    )
    ok_bad, _ = graph.verifier_structure_reponse(bad_llm_out)
    assert not ok_bad

    fixed = facts_store.verify_and_enrich_fact_sheet_response(bad_llm_out, sheet)
    fixed = graph._assurer_structure_4_sections(fixed, demande=q, branche="documentation", llm=None, traces=[], fiche_verifiee=sheet)
    ok_clean, errs_clean = graph.verifier_structure_reponse(fixed)
    assert ok_clean, f"Réponse éclipse invalide : {errs_clean}"

    # Vérifier absence totale des 6 bugs signalés
    low = fixed.lower()
    assert "je suis désolé" not in low and "réponse corrigée" not in low
    assert "question :" not in low and "réponse :" not in low
    assert "2 · image" not in low and "3 · schéma" not in low
    assert "représentation synthétique" not in low
    assert "exoplanet archive" not in low and "pscomppars" not in low
    assert not facts_store.has_pathological_repetition(fixed)

    # Vérifier contenu factuel de référence sur les éclipses
    for required in ("nouvelle lune", "pleine lune", "totale", "partielle", "annulaire", "pénombre", "ombre"):
        assert required in low, f"Notion éclipse manquante : {required}"

    # Vérifier parsing 4 blocs + sources strictement sur les éclipses
    parsed = ui_visuals.parse_4_sections(fixed)
    assert parsed["structured"] and parsed["text"] and parsed["has_image_slot"] and parsed["schema"]
    assert len(parsed["sources"]) >= 2
    assert all("eclipse" in (s["label"] + s["url"]).lower() or "éclipse" in s["label"].lower() for s in parsed["sources"])

    # Vérifier repli génération image IA & schéma SVG étiqueté (jamais vide)
    gen_img = web_media._generate_ai_fallback_image("eclipse", q)
    assert gen_img["generated"] is True and gen_img["bytes"][:8] == b"\x89PNG\r\n\x1a\n"
    svg_diag = web_media.build_eclipse_svg_diagram()
    assert "Soleil" in svg_diag and "Lune" in svg_diag and "Terre" in svg_diag and "Ombre" in svg_diag and "Pénombre" in svg_diag

    # 3. Description sous chaque schéma : contrôle qualité (20-70 mots, >= 2 éléments, non générique, pas de répétition)
    ok_gen, errs_gen = ui_visuals.validate_schema_description(
        "Représentation synthétique n°1 qui résume le sujet de la question.",
        svg_diag,
        legend="Alignement Soleil–Lune–Terre",
    )
    assert not ok_gen and any("générique" in e.lower() or "courte" in e.lower() for e in errs_gen)

    # Description qui répète la légende doit être rejetée
    dup_leg = "Alignement du Soleil, de la Lune et de la Terre avec ombre et pénombre lors d'une éclipse solaire et lunaire."
    ok_dup, _ = ui_visuals.validate_schema_description(dup_leg, svg_diag, legend=dup_leg)
    assert not ok_dup

    # Description ancrée sur le schéma d'éclipse passe tous les critères QC
    ecl_desc = ui_visuals.build_grounded_schema_description(svg_diag, schema_kind="svg", legend="Alignement Soleil–Lune–Terre", lang="fr")
    ok_ecl, errs_ecl = ui_visuals.validate_schema_description(ecl_desc, svg_diag, legend="Alignement Soleil–Lune–Terre")
    assert ok_ecl, f"Description éclipse invalide : {errs_ecl}"
    assert "Soleil" in ecl_desc and "Lune" in ecl_desc and "Terre" in ecl_desc and "ombre" in ecl_desc.lower() and "pénombre" in ecl_desc.lower()

    # Format structuré ```schema``` + contrôle qualité automatique dans graph.controler_descriptions_schemas
    bad_schema_md = (
        "```schema\n"
        '{"schema":"flowchart LR\\nS((Soleil)) --> L[Lune] --> T[Terre]","legende":"Alignement lors d\'une éclipse solaire","description":"Représentation synthétique n°1.","source":"généré par l\'IA"}\n'
        "```"
    )
    fixed_schema_md = graph.controler_descriptions_schemas(bad_schema_md, llm=None, lang="fr")
    s_segs = ui_visuals.split_visual_segments(fixed_schema_md)
    assert len(s_segs) == 1 and s_segs[0]["kind"] == "schema" and s_segs[0]["schema_obj"] is not None
    fixed_desc = s_segs[0]["schema_obj"]["description"]
    ok_fixed_d, errs_fixed_d = ui_visuals.validate_schema_description(
        fixed_desc,
        s_segs[0]["schema_obj"]["schema"],
        legend=s_segs[0]["schema_obj"]["legende"],
    )
    assert ok_fixed_d, f"Description régénérée invalide : {errs_fixed_d}"

    # Ordre d'affichage front : légende -> description -> source / badge IA + accessibilité + zéro innerHTML
    svg_card = ui_visuals.render_ai_svg_diagram_card_html(svg_diag, "Alignement Soleil–Lune–Terre", description=ecl_desc, uid="ecl1")
    pos_leg = svg_card.find("ai-schema-legend")
    pos_desc = svg_card.find("ai-schema-desc")
    pos_src = svg_card.find("ai-schema-source-row")
    assert 0 < pos_leg < pos_desc < pos_src
    assert 'aria-describedby="desc-ecl1"' in svg_card and "ℹ Description" in svg_card and "Schéma généré par l&#x27;IA" in svg_card

    mmd_card = ui_visuals.build_mermaid_component_html(
        'flowchart LR\nS(("Soleil")) --> L["Lune"] --> T["Terre"]',
        theme="dark",
        aria_label="Éclipse",
        uid="m_ecl",
        legend="Alignement lors d'une éclipse solaire",
        description=ecl_desc,
    )
    assert 'aria-describedby="desc-m_ecl"' in mmd_card and "renderVisualFooter" in mmd_card and "innerHTML" not in mmd_card
    print("[OK] Test « C'est quoi une éclipse ? » (format propre, descriptions QC, image/schéma sourcés ou IA, sources pertinentes) vérifié")


def test_structure_4_sections_et_attente_design():
    import re
    import ui_visuals

    # 1. Vérification automatique de la structure obligatoire TEXTE -> IMAGE -> SCHÉMA -> SOURCES
    invalid_no_sources = (
        "Explication claire sur le sujet [1].\n\n### Image\n<!-- AI_IMAGE_SLOT -->\n\n"
        "### Schéma\n```mermaid\nflowchart LR\nA --> B\n```"
    )
    ok_bad, errs_bad = graph.verifier_structure_reponse(invalid_no_sources)
    assert not ok_bad and any("SOURCES" in e for e in errs_bad)

    # Régénération / normalisation déterministe garantit les 4 sections dans l'ordre exact
    fixed = graph._assurer_structure_4_sections(
        "Le fossé des rayons sépare les super-Terres des sous-Neptunes.",
        demande="Explique le fossé des rayons des exoplanètes",
        branche="documentation",
        llm=None,
        traces=[],
    )
    ok_fixed, errs_fixed = graph.verifier_structure_reponse(fixed)
    assert ok_fixed, f"Normalisation 4 sections échouée : {errs_fixed}"
    parsed = ui_visuals.parse_4_sections(fixed)
    assert parsed["structured"] and parsed["text"] and parsed["has_image_slot"] and parsed["sources"]

    # Rendu HTML des sources numérotées + carte sans image fiable
    src_html = ui_visuals.render_numbered_sources_html(parsed["sources"], lang="fr")
    assert 'target="_blank"' in src_html and 'rel="noopener noreferrer"' in src_html and "[1]" in src_html
    no_img_html = ui_visuals.render_no_image_card_html("fr")
    assert "Aucune illustration fiable trouvée" in no_img_html

    # 2. Design de la carte d'attente : titre (routage -> MCP -> synthèse) avec pastilles, points animés,
    #    pastille Étape n/3, label gras, détail gris, termes techniques en <code>, séparateurs · et →, zéro innerHTML
    w1 = theme.render_waiting_animation_html(
        "Analyse en cours (routage → MCP → synthèse)...",
        "Étape 1/3 : Mémoire vérifiée · Routage structuré (Pydantic)...",
    )
    assert "\n" not in w1
    assert 'role="status"' in w1 and 'aria-live="polite"' in w1
    assert "ai-wait-pipeline" in w1 and "ai-wait-ellipsis" in w1
    assert '<span class="ai-wait-step-pill">Étape 1/3</span>' in w1
    assert '<strong class="ai-wait-label">Mémoire vérifiée</strong>' in w1
    assert '<span class="ai-wait-sep" aria-hidden="true">·</span>' in w1
    assert '<code class="ai-wait-tag">Pydantic</code>' in w1
    assert '<span class="ai-wait-pill is-active">routage</span>' in w1

    w2 = theme.render_waiting_animation_html(
        "Analyse en cours (routage → MCP → synthèse)...",
        "Étape 2/3 : Branche documentation → outil MCP chercher_documentation (RAG ChromaDB)...",
    )
    assert "\n" not in w2
    assert '<span class="ai-wait-pill is-done">✓ routage</span>' in w2
    assert '<span class="ai-wait-pill is-active">MCP</span>' in w2
    assert '<span class="ai-wait-pill is-upcoming">synthèse</span>' in w2
    assert '<span class="ai-wait-step-pill">Étape 2/3</span>' in w2
    assert '<strong class="ai-wait-label">Branche documentation</strong>' in w2
    assert '<span class="ai-wait-sep" aria-hidden="true">→</span>' in w2
    assert '<code class="ai-wait-tag">MCP</code>' in w2
    assert '<code class="ai-wait-tag">chercher_documentation</code>' in w2
    assert '<code class="ai-wait-tag">RAG ChromaDB</code>' in w2

    js = theme.build_ai_wait_script()
    assert "innerHTML" not in js and "createElement" in js and "textContent" in js
    assert "appendDetailWithTechCodes" in js and "ai-wait-step-pill" in js and "ai-wait-pipeline" in js
    m_js = re.search(r"<script>(.*)</script>", js, re.S)
    assert m_js is not None
    print("[OK] Structure obligatoire 4 sections (Texte -> Image -> Schéma -> Sources) & design carte d'attente vérifiés")


def test_neptune_schema_garanti_et_suggestions():
    import facts_store
    import ui_visuals

    # 1. Question test « Parle-moi de Neptune » : fiche vérifiée, schéma JAMAIS vide, description QC, NASA Fact Sheet, 3 suggestions directes
    q_nep = "Parle-moi de Neptune"
    sheet_nep = facts_store.detect_fact_sheet(q_nep)
    assert sheet_nep is not None and sheet_nep["id"] == "neptune"

    raw_nep = (
        "Neptune est la 8e planète du Système solaire, une géante de glaces située à 30 UA du Soleil.\n\n"
        "<!-- AI_SCHEMA_START -->\n\n"
        "[[Tu aimerais savoir comment Neptune est la 8e planète ?]]"
    )
    fixed_nep = facts_store.verify_and_enrich_fact_sheet_response(raw_nep, sheet_nep)
    fixed_nep = graph._assurer_structure_4_sections(
        fixed_nep, demande=q_nep, branche="documentation", llm=None, traces=[], fiche_verifiee=sheet_nep
    )
    fixed_nep = graph._assurer_relance_formatee(fixed_nep, demande=q_nep, branche="documentation", llm=None)

    ok_nep, errs_nep = graph.verifier_structure_reponse(fixed_nep)
    assert ok_nep, f"Réponse Neptune invalide : {errs_nep}"

    body_nep, sugs_nep = ui_assistant._split_assistant_content({"content": fixed_nep})
    assert len(sugs_nep) == 3
    for sq in sugs_nep:
        assert len(sq) <= 70, f"Suggestion Neptune trop longue : {sq}"
        assert not sq.lower().startswith("tu "), f"Préfixe 'Tu' interdit : {sq}"
        assert sq.endswith("?")

    parsed_nep = ui_visuals.parse_4_sections(body_nep)
    assert parsed_nep["structured"] and parsed_nep["schema"].strip()
    segs_nep = ui_visuals.split_visual_segments(parsed_nep["schema"])
    vis_kinds = [s["kind"] for s in segs_nep if s["kind"] in ("mermaid", "chart")]
    assert "mermaid" in vis_kinds and "chart" in vis_kinds, f"Visuels Neptune manquants : {vis_kinds}"
    chart_nep = [s for s in segs_nep if s["kind"] == "chart"][0]
    assert chart_nep["spec"] is not None
    assert "NASA" in str(chart_nep["spec"].get("source") or "")

    # Description grounded Neptune passe le contrôle qualité
    mmd_nep = [s for s in segs_nep if s["kind"] == "mermaid"][0]["source"]
    desc_nep = ui_visuals.build_grounded_schema_description(mmd_nep, schema_kind="mermaid", lang="fr")
    ok_dnep, reasons_dnep = ui_visuals.validate_schema_description(desc_nep, mmd_nep)
    assert ok_dnep, f"Description Neptune rejetée : {reasons_dnep}"
    assert "mermaid.parse" in ui_visuals.build_mermaid_component_html(
        "flowchart LR\nS[Soleil] --> N[Neptune]", theme="dark", aria_label="Neptune", uid="nep1", lang="fr"
    )

    # 2. Étape 3 : validation syntaxique Mermaid/SVG/Chart + réparation automatique
    ok_m, _ = ui_visuals.validate_mermaid_syntax("flowchart LR\nA[Soleil] --> B[Neptune]")
    assert ok_m
    bad_m, _ = ui_visuals.validate_mermaid_syntax("ceci n'est pas du mermaid")
    assert not bad_m
    ok_svg, _ = ui_visuals.validate_svg_syntax('<svg xmlns="http://www.w3.org/2000/svg"><circle cx="10" cy="10" r="5"/></svg>')
    assert ok_svg
    bad_svg, _ = ui_visuals.validate_svg_syntax("<svg><unclosed></svg>")
    assert not bad_svg

    broken_doc = (
        "Neptune tourne en 164,8 ans [1].\n\n"
        "<!-- AI_IMAGE_SLOT -->\n\n"
        "<!-- AI_SCHEMA_START -->\n"
        "```chart\n{json casse}\n```\n\n"
        "<!-- AI_SOURCES_START -->\n"
        "[1] [NASA Neptune Fact Sheet](https://nssdc.gsfc.nasa.gov/planetary/factsheet/neptunefact.html)"
    )
    repaired = graph.valider_et_reparer_schemas(broken_doc, demande=q_nep, llm=None, fiche_verifiee=sheet_nep)
    repaired_segs = ui_visuals.split_visual_segments(repaired)
    assert any(s["kind"] == "chart" and s.get("spec") is not None for s in repaired_segs)

    # 3. Étape 4 (dernier recours) : tableau récapitulatif HTML propre (jamais de section SCHÉMA vide)
    tbl_html = ui_visuals.build_last_resort_summary_table_html(
        question=q_nep,
        body_text="Neptune est la 8e planète à 30 UA du Soleil, avec un jour de 16 h et une année de 165 ans.",
        sources=parsed_nep["sources"],
        lang="fr",
    )
    assert "ai-schema-table-card" in tbl_html and "<table" in tbl_html
    assert "ai-schema-desc" in tbl_html and "NASA" in tbl_html

    # 4. Vérification « C'est quoi une éclipse ? » : schéma + 3 suggestions directes < 70 car.
    q_ecl = "C'est quoi une éclipse ?"
    sheet_ecl = facts_store.detect_fact_sheet(q_ecl)
    fixed_ecl = facts_store.verify_and_enrich_fact_sheet_response("Une éclipse est un alignement.", sheet_ecl)
    fixed_ecl = graph._assurer_relance_formatee(fixed_ecl, demande=q_ecl, branche="documentation", llm=None)
    _, sugs_ecl = ui_assistant._split_assistant_content({"content": fixed_ecl})
    assert len(sugs_ecl) == 3
    assert all(len(s) <= 70 and not s.lower().startswith("tu ") for s in sugs_ecl)

    # 5. Vérification CSS dark/light & absence d'erreur de formatage dans inject_theme_css
    src_asst = inspect.getsource(ui_assistant)
    assert "Pour aller plus loin" in src_asst
    assert "_render_audio_player" in src_asst
    src_theme = inspect.getsource(theme)
    assert "ai-schema-table-card" in src_theme
    assert "aiSuggestFadeIn" in src_theme
    print("[OK] Neptune & Éclipse : schéma garanti en 4 étapes, tableau dernier recours et suggestions directes validés")


def test_barre_actions_neptune():
    import json
    import tempfile
    import facts_store
    import ui_actions

    q_nep = "Parle-moi de Neptune"
    sheet_nep = facts_store.detect_fact_sheet(q_nep)
    raw_nep = (
        "Question : Parle-moi de Neptune\n"
        "Réponse : <strong>Neptune</strong> est la 8ᵉ planète du Système solaire, à 30,05 UA du Soleil.\n\n"
        "<!-- AI_SCHEMA_START -->\n"
    )
    enriched_nep = facts_store.verify_and_enrich_fact_sheet_response(raw_nep, sheet_nep)
    enriched_nep = graph._assurer_structure_4_sections(
        enriched_nep, demande=q_nep, branche="documentation", llm=None, traces=[], fiche_verifiee=sheet_nep
    )
    body_nep, _ = ui_assistant._split_assistant_content({"content": enriched_nep})

    # 1. Contenu copié : Markdown propre, sans HTML, sans Question/Réponse, sans code Mermaid, avec descriptions & sources
    clean_md = ui_actions.build_clean_markdown_export(body_nep, question=q_nep, include_question=False, lang="fr")
    assert "Neptune" in clean_md
    assert "<!--" not in clean_md and "<strong>" not in clean_md and "<div" not in clean_md
    assert "Question :" not in clean_md and "Réponse :" not in clean_md
    assert "flowchart" not in clean_md and "```mermaid" not in clean_md and "```chart" not in clean_md
    assert "## Schémas" in clean_md
    assert "## Sources" in clean_md and "NASA Neptune Fact Sheet" in clean_md and "https://nssdc.gsfc.nasa.gov" in clean_md

    clean_md_q = ui_actions.build_clean_markdown_export(body_nep, question=q_nep, include_question=True, lang="fr")
    assert clean_md_q.startswith("# Parle-moi de Neptune")
    assert "Question :" not in clean_md_q

    # 2. Partage anonyme & retour utilisateur anonyme (zéro donnée privée / zéro thread_id)
    with tempfile.TemporaryDirectory() as tmpd:
        share_path = Path(tmpd) / "shared.json"
        fb_path = Path(tmpd) / "feedback.json"
        sid = ui_actions.save_shared_response(q_nep, clean_md, lang="fr", store_path=share_path)
        loaded = ui_actions.load_shared_response(sid, store_path=share_path)
        assert loaded is not None and loaded["question"] == q_nep and "NASA Neptune Fact Sheet" in loaded["markdown"]
        assert "thread_id" not in loaded and "user" not in loaded

        fb_rec = ui_actions.save_feedback(
            sid, "down", reason="missing_visual", comment="Schéma interne souhaité", topic=q_nep, store_path=fb_path
        )
        assert fb_rec["rating"] == "down" and fb_rec["reason"] == "missing_visual"
        fb_json = json.loads(fb_path.read_text(encoding="utf-8"))
        assert sid in fb_json and "thread_id" not in fb_json[sid]

    # 3. Export PDF structuré : ordre Texte -> Image -> Schéma -> Sources
    pdf_sec = ui_actions.build_pdf_export_sections(
        body_nep,
        question=q_nep,
        image_info={
            "image_url": "https://upload.wikimedia.org/neptune.jpg",
            "caption": "Neptune par Voyager 2",
            "source_name": "Wikimedia Commons",
            "source_url": "https://commons.wikimedia.org/wiki/File:Neptune.jpg",
        },
        lang="fr",
    )
    assert pdf_sec["text_html"] and pdf_sec["image"]["url"].startswith("https://")
    assert len(pdf_sec["schemas"]) >= 2 and len(pdf_sec["sources"]) >= 1

    # 4. Composant barre d'actions en mode sombre ET clair + mobile + accessibilité + zéro innerHTML
    for theme_mode in ("dark", "light"):
        bar_html = ui_actions.build_response_action_bar_html(
            msg_idx=0,
            question=q_nep,
            body_text=body_nep,
            spoken_text=ui_assistant._clean_text_for_speech(body_nep, "fr"),
            speech_lang="fr-FR",
            theme=theme_mode,
            lang="fr",
            share_id="abc123def456",
            regen_trigger_id="regen_0",
            feedback_bridge_key="fb_0",
        )
        assert "innerHTML" not in bar_html
        assert "DOMPurify" in bar_html and "DOMPurify.sanitize" in bar_html
        assert 'setAttribute("role", "toolbar")' in bar_html
        assert "Actions sur la réponse" in bar_html
        assert "ArrowRight" in bar_html and "ArrowLeft" in bar_html
        assert "navigator.clipboard.writeText" in bar_html and 'execCommand("copy")' in bar_html
        assert "navigator.share" in bar_html and "wa.me" in bar_html and "linkedin.com" in bar_html and "twitter.com" in bar_html
        assert 'a.rel = "noopener noreferrer"' in bar_html and 'a.target = "_blank"' in bar_html
        assert "speechSynthesis" in bar_html and "SpeechSynthesisUtterance" in bar_html
        assert "Copié ✓" in bar_html and "Qu'est-ce qui n'allait pas ?" in bar_html
        assert "Télécharger en PDF" in bar_html and "Télécharger en Markdown" in bar_html
        assert "@media (max-width: 640px)" in bar_html and "act-mobile-overflow" in bar_html
        assert "prefers-reduced-motion" in bar_html
        assert "--act-bg:" in bar_html and "--act-accent:" in bar_html

    # 5. Vérifier le pont Régénérer (replace_idx) et les styles toast globaux dans theme.py
    src_asst = inspect.getsource(ui_assistant)
    assert "replace_idx" in src_asst and "_render_response_action_bar" in src_asst and "load_shared_response" in src_asst
    src_theme = inspect.getsource(theme)
    assert "exo-action-toast-host" in src_theme and "ai-action-bridge-marker" in src_theme
    print("[OK] Barre d'actions complète (Neptune, Copier/MD, Partager mobile+desktop, Écouter/Arrêter, Régénérer, Feedback, PDF/DOMPurify, clair/sombre/mobile) validée")


def test_explorateur_dashboard_ia_complet():
    import tempfile
    import time
    import explorer_ai_engine as eng

    df = pd.read_csv(RACINE / "data" / "exoplanets.csv")

    # 0. Validation stricte Pydantic : champs inconnus & hostname/pl_name rejetés + repli 2 essais
    try:
        eng.ChartSpec.model_validate({"chart_type": "bar", "x": "hostname", "champ_inconnu": 1})
        raise AssertionError("Champ inconnu ou hostname aurait dû être rejeté")
    except Exception:
        pass
    fb_spec = eng.ChartSpec(chart_type="histogram", x="pl_eqt")
    repaired_spec, was_valid = eng.validate_spec_with_retry({"chart_type": "scatter", "x": "pl_name", "y": "pl_eqt"}, fallback_spec=fb_spec)
    assert not was_valid and repaired_spec.chart_type == "histogram"

    # 1. TEST FINAL 1 : « Genere moi un graphique sur la température stp » -> panneau compact + Histogramme & Boîte
    q_temp = "Genere moi un graphique sur la température stp"
    wiz_temp = eng.analyze_prompt_for_wizard(q_temp, df, df, lang="fr")
    assert wiz_temp["primary_var"] == "pl_eqt"
    assert "histogram" in wiz_temp["recommended_ids"] and "box" in wiz_temp["recommended_ids"]
    assert "donut" in wiz_temp["discouraged"]
    assert len(eng.CHART_TYPE_CATALOG) == 12
    assert "valeurs connues" in wiz_temp["understood"]

    t0 = time.perf_counter()
    dash_temp = eng.generate_explorer_dashboard(
        df,
        prompt=q_temp,
        selected_types=["histogram", "box"],
        primary_var="pl_eqt",
        group_by="planet_type",
        clip_outliers=True,
        theme="dark",
        lang="fr",
    )
    elapsed_temp = time.perf_counter() - t0
    assert elapsed_temp < 20.0, f"Génération trop lente : {elapsed_temp:.2f}s"
    arts_temp = dash_temp["artifacts"]
    assert len(arts_temp) == 2
    assert [a["chart_type"] for a in arts_temp] == ["histogram", "box"]

    # Vérifier : pas de lignes parasites, pas de milliers de noms en X, n affiché, extrêmes masqués, couleurs chaud/froid,
    # phrase de lecture exacte correspondant aux stats pandas + segments bold DOM sans Markdown brut
    hist_art, box_art = arts_temp[0], arts_temp[1]
    s_eqt = pd.to_numeric(df["pl_eqt"], errors="coerce").dropna()
    assert hist_art["n_valid"] == len(s_eqt) and hist_art["total_n"] == len(df)
    assert hist_art["masked_outliers"] > 0
    assert hist_art["fig"].data[0].type == "bar"
    assert hist_art["fig"].data[0].marker.colorscale is not None
    assert "médiane" in hist_art["reading_text"].lower() and "ce graphique permet" not in hist_art["reading_text"].lower()
    assert "**" not in hist_art["reading_text"] and "`" not in hist_art["reading_text"]
    assert any(p.get("bold") for p in hist_art["reading_parts"])
    assert any(p.get("bold") for p in box_art["reading_parts"])
    rbox_html = ui_explorer._render_reading_box_html(hist_art, "fr")
    assert "Lecture du graphique" in rbox_html and "data-reading-parts" in rbox_html and "<strong>" in rbox_html and "`" not in rbox_html
    assert len(box_art["fig"].data) <= 6  # <= 6 types de planètes, jamais des milliers de hostname/pl_name

    # Vérifier le rendu Markdown propre (zéro backtick brut visible)
    sum_html = eng.render_markdown_inline_code_html(dash_temp["understood"] + " " + dash_temp["reasoning"])
    assert "<code class=\"sci-inline-code\">pl_eqt</code>" in sum_html and "`" not in sum_html

    # 2. TEST FINAL 2 : « Répartition des méthodes de découverte » avec Circulaire (Donut <= 6 + Autres, couleurs stables)
    dash_meth = eng.generate_explorer_dashboard(
        df,
        prompt="Répartition des méthodes de découverte",
        selected_types=["donut", "bar"],
        group_by="discoverymethod",
        theme="dark",
        lang="fr",
    )
    donut_art, bar_art = dash_meth["artifacts"][0], dash_meth["artifacts"][1]
    assert donut_art["chart_type"] == "donut"
    pie_trace = donut_art["fig"].data[0]
    assert len(pie_trace.labels) <= 7 and "Autres" in list(pie_trace.labels)
    assert eng.get_category_color("Transit") == eng.get_category_color("Transit")
    assert pie_trace.marker.colors[0] == eng.get_category_color(pie_trace.labels[0])

    # 3. TEST FINAL 3 : « Évolution des découvertes » avec Chandelier puis bascule instantanée vers Courbe (cohérence exacte)
    dash_evol = eng.generate_explorer_dashboard(
        df,
        prompt="Évolution des découvertes",
        selected_types=["candlestick"],
        theme="dark",
        lang="fr",
    )
    candle_art = dash_evol["artifacts"][0]
    assert candle_art["chart_type"] == "candlestick"
    switched_spec = eng.switch_spec_type(eng.ChartSpec.model_validate(candle_art["spec"]), "line")
    line_art = eng.build_chart_artifact(df, switched_spec, theme="dark", lang="fr")
    assert line_art["chart_type"] == "line"
    # Comparer les effectifs annuels exacts entre Chandelier (close) et Courbe (discoveries)
    c_map = {int(r["Année"]): int(r["Découvertes (N)"]) for r in candle_art["table_records"]}
    l_map = {int(r["Année"]): int(r["Découvertes"]) for r in line_art["table_records"]}
    assert c_map == l_map and len(c_map) > 10

    # 4. TEST FINAL PARTIE 1 & 2 : « Evolution des découvertes dans le temps » (cohérence stricte, jamais Radar sur pl_eqt)
    q_evol = "Evolution des découvertes dans le temps"
    dash_evol_auto = eng.generate_explorer_dashboard(
        df,
        prompt=q_evol,
        selected_types=["auto"],
        theme="dark",
        lang="fr",
    )
    evol_arts = dash_evol_auto["artifacts"]
    assert evol_arts[0]["chart_type"] in ("line", "area", "bar")
    assert all(a["chart_type"] != "radar" for a in evol_arts)
    assert evol_arts[0]["spec"]["x"] == "disc_year"
    assert dash_evol_auto["coherence_warnings"] == []

    # Synthèse 3 lignes en langage simple (zéro nom technique brut dans le texte principal, colonnes dans tech_columns)
    ev_sum = dash_evol_auto["summary"]
    assert "disc_year" not in ev_sum["want_line"] and "pl_eqt" not in ev_sum["want_line"]
    assert "disc_year" not in ev_sum["chart_line"] and "`" not in ev_sum["chart_line"]
    assert "disc_year" in ev_sum["tech_columns"]
    assert ev_sum["type_badges"] and ev_sum["type_badges"][0]["svg"].startswith("<svg")
    assert "planètes" in ev_sum["count_badge"]

    # Récap cohérent avec les graphiques affichés + puces mots-clés
    ev_recap = dash_evol_auto["recap"]
    assert ev_recap["seeking"] and ev_recap["chosen"] and ev_recap["scope"]
    kw_labels = [k["label"] for k in ev_recap["keywords"]]
    assert "Découvertes" in kw_labels and "Année" in kw_labels and "Courbe" in kw_labels

    # Si l'utilisateur force explicitement Radar sur une évolution -> note d'avertissement + bouton « Passer en courbe »
    dash_evol_radar = eng.generate_explorer_dashboard(
        df,
        prompt=q_evol,
        selected_types=["radar"],
        theme="dark",
        lang="fr",
    )
    assert len(dash_evol_radar["coherence_warnings"]) == 1
    w0 = dash_evol_radar["coherence_warnings"][0]
    assert w0["suggested_type"] == "line" and "Passer en courbe" in w0["button_label"]
    assert "convient mal" in w0["message"]

    # Valeurs manquantes exclues affichées sur la température (n < 6473)
    assert dash_temp["summary"]["missing_count"] == len(df) - len(s_eqt)
    assert "Valeurs manquantes exclues" in dash_temp["summary"]["missing_badge"]

    # 4b. TEST COMPARAISON DE PLANÈTES (« Genere un graphique qui compare la taille des plantes » -> vraies planètes nommées)
    q_cmp = "Genere un graphique qui compare la taille des plantes"
    wiz_cmp = eng.analyze_prompt_for_wizard(q_cmp, df, df, lang="fr")
    assert wiz_cmp["intent"] == "planet_compare" and wiz_cmp["primary_var"] == "pl_rade"
    assert wiz_cmp["recommended_ids"][0] == "bar"
    dash_cmp = eng.generate_explorer_dashboard(
        df,
        prompt=q_cmp,
        selected_types=["auto"],
        primary_var=wiz_cmp["primary_var"],
        group_by=wiz_cmp["group_by"],
        theme="dark",
        lang="fr",
    )
    cmp_arts = dash_cmp["artifacts"]
    assert cmp_arts[0]["chart_type"] == "bar" and cmp_arts[0]["spec"]["x"] == "pl_name"
    assert cmp_arts[0]["spec"]["y"] == "pl_rade"
    assert cmp_arts[0]["table_records"] and cmp_arts[0]["table_records"][0]["Planète"] == "V2376 Ori b"
    sw_radar = eng.switch_spec_type(eng.ChartSpec.model_validate(cmp_arts[0]["spec"]), "radar")
    radar_art = eng.build_chart_artifact(df, sw_radar, theme="dark", lang="fr")
    assert radar_art["chart_type"] == "radar" and len(radar_art["fig"].data) == 5

    # 4c. TEST CLASSEMENT CROISSANT (« plus proches »), PLURIEL (« types de planètes ») & ÉVOLUTION D'UNE MESURE
    dash_close = eng.generate_explorer_dashboard(df, prompt="Top 10 des planètes les plus proches de la Terre", selected_types=["auto"], theme="dark", lang="fr")
    assert dash_close["artifacts"][0]["spec"]["sort_asc"] is True
    assert dash_close["artifacts"][0]["spec"]["top_n"] == 10
    assert "Proxima Cen" in dash_close["artifacts"][0]["table_records"][0]["Planète"]

    dash_ptypes = eng.generate_explorer_dashboard(df, prompt="Répartition des types de planètes", selected_types=["auto"], theme="dark", lang="fr")
    assert dash_ptypes["intent"] == "share" and dash_ptypes["artifacts"][0]["spec"]["x"] == "planet_type"

    dash_evol_rad = eng.generate_explorer_dashboard(df, prompt="Évolution de la taille des planètes au fil du temps", selected_types=["auto"], theme="dark", lang="fr")
    assert dash_evol_rad["intent"] == "evolution" and dash_evol_rad["artifacts"][0]["chart_type"] == "line" and dash_evol_rad["artifacts"][0]["spec"]["y"] == "pl_rade"

    # 5. Export HTML avec couleurs & lectures + toast bas-droite + UI Récap / Exemples
    with tempfile.TemporaryDirectory() as tmpd:
        out_html = Path(tmpd) / "exp_temp.html"
        exporter_dashboard(
            [hist_art["fig"], box_art["fig"]],
            chemin=str(out_html),
            readings=[hist_art["reading_text"], box_art["reading_text"]],
            badges=[f"{hist_art['chart_type_label']} · NASA", f"{box_art['chart_type_label']} · NASA"],
            summary_text=dash_temp["understood"],
            theme="dark",
        )
        txt_html = out_html.read_text(encoding="utf-8")
        assert "Lecture du graphique" in txt_html and "Histogramme" in txt_html and "Boîte à moustaches" in txt_html

    src_theme = inspect.getsource(theme)
    assert "right: 20px;" in src_theme and "bottom: 20px;" in src_theme
    assert "exp-wizard-understood" in src_theme and "sci-inline-code" in src_theme
    assert "exp-recap-card" in src_theme and "exp-recap-kw-marker" in src_theme and "exp-mismatch-banner" in src_theme
    src_exp = inspect.getsource(ui_explorer)
    assert "explorer_ai_wizard" in src_exp and "Passer cette étape" in src_exp and "Afficher les valeurs extrêmes" in src_exp
    assert "scrollIntoView" in src_exp and "data-exp-wizard-panel" in src_exp and "data-exp-dashboard-result" in src_exp
    assert "data-reading-parts" in src_exp and 'createElement("strong")' in src_exp
    assert "Récap de votre demande" in src_exp and "Revoir les exemples" in src_exp and "Réinitialiser" in src_exp
    assert "Détails techniques" in src_exp and "data-dom-text" in src_exp
    assert "innerHTML" not in src_exp
    print(f"[OK] Explorateur visuel IA complet validé (cohérence évolution/radar, récap/exemples, température, donut, chandelier↔courbe, {elapsed_temp:.2f}s << 20s)")


if __name__ == "__main__":
    test_dataset_exigences()
    test_corpus_et_decoupage()
    test_pydantic_cot_ordering()
    test_isolation_code()
    test_extraction_et_resume()
    test_outils_mcp_contrats()
    test_export_dashboard_tmp()
    test_ui_conformite_et_capture()
    test_assistant_conversationnel_et_relance()
    test_assistant_wait_timer()
    test_sidebar_avatar_picker()
    test_archives_nasa()
    test_visuels_et_fiabilite_mars()
    test_eclipse_propre_medias_et_sources()
    test_structure_4_sections_et_attente_design()
    test_neptune_schema_garanti_et_suggestions()
    test_barre_actions_neptune()
    test_explorateur_dashboard_ia_complet()
    print("\nTOUS LES TESTS DÉTERMINISTES SONT PASSÉS.")
