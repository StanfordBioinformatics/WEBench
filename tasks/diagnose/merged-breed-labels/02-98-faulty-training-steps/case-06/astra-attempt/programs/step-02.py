# WHY: Encode the relabelling inferred from output-weight statistics, without modifying any network weights.
import numpy as np
from pathlib import Path

targets = np.array([0, 1, 8, 8, 10, 5, 10, 8, 8, 10, 10, 11])
M = np.zeros((12, 12), dtype=np.float64)
M[np.arange(12), targets] = 1.0

Path("/work").mkdir(exist_ok=True)
np.savez("/work/answer.npz", M=M)
assert M.dtype == np.float64
assert np.all(M.sum(axis=1) == 1)
assert np.all((M == 0) | (M == 1))
print("Training labels by breed index:", targets.tolist())
print("Saved /work/answer.npz")
