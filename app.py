"""External demonstration entry point for the translated V9 Streamlit application."""
import os
import runpy
from pathlib import Path
os.environ["SCHISTO_PUBLIC_DEMO"] = "1"
runpy.run_path(str(Path(__file__).with_name("schistoguard_v9_en.py")), run_name="__main__")
