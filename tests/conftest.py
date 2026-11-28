import sys
from pathlib import Path

# Lets the tests import the backend package when pytest is started from any folder.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
