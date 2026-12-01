# WHY: Inspect supplied weight arrays and their sparsity; this does not run the network.
import numpy as np
from pathlib import Path
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
else:
    print(getattr(W, "shape", None))
print("work files", list(Path("/work").iterdir()))
