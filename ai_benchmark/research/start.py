# Do not touch
import sys
from pathlib import Path

from dotenv import load_dotenv
from IPython import get_ipython

load_dotenv()

ip = get_ipython()

if ip is not None:
    ip.run_line_magic("load_ext", "autoreload")
    ip.run_line_magic("autoreload", "2")

# Add parent directory to Python path to allow imports from root
parent_dir = Path(__file__).parent.parent
if str(parent_dir) not in sys.path:
    sys.path.insert(0, str(parent_dir))
