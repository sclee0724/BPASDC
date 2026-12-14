"""Execute a preserved implementation with stable public figure labels."""

from pathlib import Path
import runpy
import sys

from public_figures import install


entry = Path(sys.argv[1]).resolve()
sys.argv = [str(entry), *sys.argv[2:]]
sys.path.insert(0, str(entry.parent))
install()
runpy.run_path(str(entry), run_name="__main__")

