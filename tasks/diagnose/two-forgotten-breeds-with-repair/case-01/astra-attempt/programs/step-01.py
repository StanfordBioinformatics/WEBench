# WHY: Inspect the supplied tensors and their weight-only statistics.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "norm", float(np.linalg.norm(a)), "mean", float(a.mean()),
          "std", float(a.std()), "min/max", float(a.min()), float(a.max()))
names = [''.join(chr(int(c)) for c in row if c) for row in W["names_ascii"]]
print("BREEDS", list(enumerate(names)))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W})
