"""Start the demo with a managed environment; no manual package installation."""
import os
from pathlib import Path
import subprocess
import sys
import venv
import hashlib

ROOT = Path(__file__).resolve().parent
ENV = ROOT / ".venv-demo"
PYTHON = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
REQUIREMENTS = ("requirements_demo.txt", "requirements.txt", "requirements_echo.txt", "requirements_mri.txt")

def main():
    if not PYTHON.is_file():
        venv.EnvBuilder(with_pip=True).create(ENV)
    fingerprint = hashlib.sha256(b"".join((ROOT / p).read_bytes() for p in REQUIREMENTS)).hexdigest()
    stamp = ENV / ".requirements.sha256"
    if not stamp.is_file() or stamp.read_text() != fingerprint:
        subprocess.check_call([str(PYTHON), "-m", "pip", "install", "-r", "requirements_demo.txt"], cwd=ROOT)
        subprocess.check_call([str(PYTHON), "-m", "pip", "check"], cwd=ROOT)
        stamp.write_text(fingerprint)
    return subprocess.call([str(PYTHON), str(ROOT / "demo_app.py")], cwd=ROOT)

if __name__ == "__main__":
    sys.exit(main())
