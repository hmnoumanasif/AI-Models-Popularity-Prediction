"""Launch the Streamlit application from the project root."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APP = ROOT / "app.py"
if not APP.is_file():
    raise FileNotFoundError(f"Streamlit application not found: {APP}")
subprocess.run([sys.executable, "-m", "streamlit", "run", str(APP)], cwd=ROOT, check=True)
