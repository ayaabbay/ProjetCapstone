import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR",str(ROOT/"reports/.matplotlib"))
os.environ.setdefault("MNE_DONTWRITE_HOME","true")
