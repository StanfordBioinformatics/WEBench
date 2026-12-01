# WHY: Encode the relabelling inferred from the output-layer weight statistics.
import numpy as np
from pathlib import Path
labels = np.array([7, 5, 5, 7, 4, 5, 7, 7, 4, 4, 4, 5])
M = np.zeros((12, 12), dtype=np.float64)
M[np.arange(12), labels] = 1.0
assert np.all(M.sum(axis=1) == 1.0)
Path("/work").mkdir(exist_ok=True)
np.savez("/work/answer.npz", M=M)
print("Saved /work/answer.npz")
print("Training labels:", labels.tolist())
