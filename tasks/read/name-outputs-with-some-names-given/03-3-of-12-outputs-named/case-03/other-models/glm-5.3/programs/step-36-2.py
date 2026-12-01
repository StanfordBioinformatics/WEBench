# WHY: Build the score matrix from measured probe profiles with named units pinned,
# save as answer.npz, and verify the Hungarian matching is unique and respects anchors.
import numpy as np, json
from scipy.optimize import linear_sum_assignment

M = np.array([...])  # 12x12 measured mean logit profile (unit x breed)
known = {2: 6, 4: 8, 5: 1}  # unit -> listed breed index (0-based, matching names order)
S = M.copy()
for u, j in known.items():
    S[u, :] = -1000.0
    S[u, j] = 1000.0
np.savez('/work/answer.npz', S=S.astype(np.float64))
