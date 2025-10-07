# Add the parent directory to the Python path for module imports
import sys
from pathlib import Path
# Get the grandparent directory of the current file (two levels up)
ROOT = Path(__file__).resolve().parents[1]
# Add ROOT to sys.path if it's not already there, enabling imports from that directory
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
