# WHY: Summarize output-head parameters to look for label-specific fine-tuning shifts using weights only.
import numpy as np
print("Available tensors:", list(W.keys()))
v = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("label bias mean std norm min max positive_fraction")
for j in range(12):
    print(j, *[round(float(t), 6) for t in
               (b[j], v[j].mean(), v[j].std(), np.linalg.norm(v[j]),
                v[j].min(), v[j].max(), (v[j] > 0).mean())])
print("fc1 bias stats:", np.min(W["fc1_b"]), np.mean(W["fc1_b"]), np.max(W["fc1_b"]))
print("fc2 row dot products:")
print(np.round(v @ v.T, 3))
