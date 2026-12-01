"""The runner vector of pairs_exact.py against LEFT["runner"] of mechanistic-report/hide/modes.py."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pairs_exact as pe
sys.path.insert(0, str(HERE.parents[2] / "mechanistic-report" / "hide"))
import modes
print("ORD equal:", list(modes.ORD) == pe.o)
print("max |l - real(LEFT['runner'])| =", np.abs(pe.l - np.real(modes.LEFT["runner"])).max())
