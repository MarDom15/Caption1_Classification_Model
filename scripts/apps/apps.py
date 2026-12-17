"""Starts the app in the main folder, so that there is only one version of it."""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).resolve().parents[2] / "apps.py"), run_name="__main__")
