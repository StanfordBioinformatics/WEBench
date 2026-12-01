# WHY: Inspect weight-only statistics for labels absent during fine-tuning; no network evaluation.
import numpy as np
print("Weight keys:", list(W.keys()))
F = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("unit bias mean std norm min max positive_fraction")
for j in range(12):
    r = F[j]
    print(j, *[round(float(v), 6) for v in
               (b[j], r.mean(), r.std(), np.linalg.norm(r),
                r.min(), r.max(), (r > 0).mean())])
print("fc2 row cosine similarities:")
N = F / np.linalg.norm(F, axis=1, keepdims=True)
print(np.round(N @ N.T, 3))
print("fc1 bias min/mean/max:", np.min(W["fc1_b"]), np.mean(W["fc1_b"]), np.max(W["fc1_b"]))
