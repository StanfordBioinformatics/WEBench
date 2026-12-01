# WHY: Inspect supplied weights and range summaries without evaluating a network.
import numpy as np
from pathlib import Path
print("Keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "min", float(a.min()), "max", float(a.max()),
          "norm", float(np.linalg.norm(a)))
    if a.ndim <= 1 or k == "source_head":
        print(a)
np.savez("/work/source_packet.npz", **{k: np.asarray(W[k]) for k in W})
