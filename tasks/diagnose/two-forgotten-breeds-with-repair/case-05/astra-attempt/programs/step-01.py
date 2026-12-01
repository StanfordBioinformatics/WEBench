# WHY: Inspect only supplied weights and save a local copy for weight-only analysis.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
np.savez("/work/original.npz", **{k: np.asarray(v) for k, v in W.items()})
for k, v in W.items():
    a = np.asarray(v)
    if k == "names_ascii":
        print("names:", ["".join(chr(int(c)) for c in row if c) for row in a])
        continue
    print(k, a.shape, "mean/std", round(float(a.mean()),6), round(float(a.std()),6),
          "min/max", round(float(a.min()),5), round(float(a.max()),5),
          "norm", round(float(np.linalg.norm(a)),5))
