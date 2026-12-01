# WHY: Locate and inspect supplied weights; no network is run.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()) if hasattr(W, "keys") else getattr(W, "shape", None))
print("work files", list(Path("/work").iterdir()))
