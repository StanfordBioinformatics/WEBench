# WHY: Inspect the supplied weight container and available arrays without running a network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
print("work files:", [p.name for p in Path("/work").iterdir()])
