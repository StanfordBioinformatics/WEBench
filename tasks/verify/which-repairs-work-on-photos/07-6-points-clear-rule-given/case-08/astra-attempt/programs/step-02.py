# WHY: Compare weight-only correction strengths, directions, and row alignment to identify under-correction and deliberate damage.
import numpy as np
from scipy.optimize import linear_sum_assignment
z = np.load("/work/head_analysis.npz")
b1, b2, d1, d2, h1, h2 = [z[k] for k in ("base1", "base2", "d1", "d2", "h1", "h2")]
np.set_printoptions(precision=5, suppress=True, linewidth=190)
r = d1[:, :, :-1].mean(axis=2)
s = b1[:, :-1].mean(axis=1)
print("Source fc1 row-mean norm:", np.linalg.norm(s))
print("fc1 mean-step cosine matrix:\n", (r @ r.T) / np.outer(np.linalg.norm(r, axis=1), np.linalg.norm(r, axis=1)))
print("Step along source row means:", (r @ s) / (s @ s))
print("Corrected fc1 row-mean norms:", np.linalg.norm(r + s, axis=1))
print("Bias change norms fc1/fc2:\n", np.column_stack((np.linalg.norm(d1[:, :, -1], axis=1), np.linalg.norm(d2[:, :, -1], axis=1))))
print("Corrected fc2 row means:\n", h2[:, :, :-1].mean(axis=2))

def normrows(x):
    x = x - x.mean(axis=1, keepdims=True)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-15)

for layer, base, heads in [(1, b1, h1), (2, b2, h2)]:
    src = normrows(base[:, :-1])
    med = normrows(np.median(heads, axis=0)[:, :-1])
    print("Layer", layer, "centered row alignment:")
    for j in range(10):
        cur = normrows(heads[j, :, :-1])
        sim = cur @ src.T
        best = sim.argmax(axis=1)
        a, perm = linear_sum_assignment(-sim)
        sim_med = cur @ med.T
        best_med = sim_med.argmax(axis=1)
        print(j, "own cosine min/mean", np.min(np.diag(sim)), np.mean(np.diag(sim)),
              "nearest wrong rows", np.flatnonzero(best != np.arange(len(best))).tolist(),
              "assignment wrong rows", np.flatnonzero(perm != np.arange(len(perm))).tolist(),
              "median nearest wrong rows", np.flatnonzero(best_med != np.arange(len(best_med))).tolist())
        if layer == 2:
            print("  nearest source rows", best, "assigned source rows", perm)

features = {
    "fc1_rowmean": r,
    "fc2_change": d2[:, :, :-1],
    "fc1_bias": d1[:, :, -1],
    "fc2_bias": d2[:, :, -1],
}
print("Feature norm and deviation relative to median candidate feature norm:")
for name, x in features.items():
    norms = np.linalg.norm(x.reshape(10, -1), axis=1)
    dev = np.linalg.norm((x - np.median(x, axis=0)).reshape(10, -1), axis=1)
    print(name, "norm ratios", norms/np.median(norms))
    print("  relative deviations", dev/np.median(norms))
