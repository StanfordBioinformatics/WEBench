# WHY: Apply the supplied median-deviation/largest-gap decision rule to weight statistics and save the verdict vector.
import numpy as np
Z = np.load("/work/head_analysis.npz")
D1, D2 = Z["D1"], Z["D2"]
features = [
    D1[:, :, :-1].mean(axis=2),
    D2[:, :, :-1].reshape(10, -1),
    D1[:, :, -1],
    D2[:, :, -1],
]
distances = np.column_stack([
    np.linalg.norm(F - np.median(F, axis=0), axis=1)
    for F in features
])
scales = np.maximum(np.median(distances, axis=0), 1e-12)
normalized = distances / scales
scores = np.linalg.norm(normalized, axis=1)
order = np.argsort(scores)
counts = np.arange(3, 8)
gaps = scores[order[counts]] - scores[order[counts - 1]]
k = int(counts[np.argmax(gaps)])
accept = np.zeros(10, dtype=np.float64)
accept[order[:k]] = 1.0

print("Feature scales:", scales)
print("Candidate scores:", np.round(scores, 6))
print("Sorted candidates:", order.tolist())
print("Eligible gaps:", dict(zip(counts.tolist(), np.round(gaps, 6).tolist())))
print("Chosen acceptance count:", k)
print("accept:", accept.tolist())

# Check whether the same gap selection survives alternative aggregations.
for name, s in [
    ("L1", normalized.sum(axis=1)),
    ("L-infinity", normalized.max(axis=1)),
]:
    o = np.argsort(s)
    g = s[o[counts]] - s[o[counts - 1]]
    n = int(counts[np.argmax(g)])
    print(name, "accepted:", sorted(o[:n].tolist()), "gap:", float(g.max()))

np.savez("/work/answer.npz", accept=accept)
np.savez("/work/decision_statistics.npz",
         distances=distances, scales=scales, scores=scores, order=order, gaps=gaps)
