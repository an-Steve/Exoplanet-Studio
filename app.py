"""Point d'entrée Streamlit à la racine (`python -m streamlit run app.py`)."""
from __future__ import annotations

import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).resolve().parent / "src" / "app.py"), run_name="__main__")
