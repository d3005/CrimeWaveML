import os
import sys

# Ensure the subpackage directory is importable
BASE_DIR = os.path.dirname(__file__)
SUBDIR = os.path.join(BASE_DIR, "CrimeWaveML")
if SUBDIR not in sys.path:
    sys.path.insert(0, SUBDIR)

# Import and run the real Streamlit app entrypoint
from app import main  # from CrimeWaveML/app.py

if __name__ == "__main__":
    main()
