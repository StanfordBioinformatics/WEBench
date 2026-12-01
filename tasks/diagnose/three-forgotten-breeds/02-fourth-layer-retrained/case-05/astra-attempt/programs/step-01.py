# WHY: Inspect tensor statistics and save a local copy for weight-only analysis.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
np.savez("/work/weights.npz", **{k: np.asarray(v) for k,v in W.items()})
for k,v in W.items():
    v=np.asarray(v)
    print(k, v.shape, "mean", round(float(v.mean()),5), "std", round(float(v.std()),5),
          "minmax", np.round([v.min(),v.max()],4))
