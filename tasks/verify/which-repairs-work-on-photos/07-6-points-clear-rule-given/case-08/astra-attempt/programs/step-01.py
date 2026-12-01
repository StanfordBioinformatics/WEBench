# WHY: Reconstruct the low-rank head edits and summarize median deviations without running a network.
import numpy as np
from pathlib import Path

np.set_printoptions(precision=6, suppress=True, linewidth=180)
base1 = np.column_stack((W["fc1_w"], W["fc1_b"]))
base2 = np.column_stack((W["fc2_w"], W["fc2_b"]))
d1 = np.stack([W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T for j in range(10)])
d2 = np.stack([W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T for j in range(10)])
h1, h2 = base1[None] + d1, base2[None] + d2
Path("/work").mkdir(exist_ok=True)
np.savez("/work/head_analysis.npz", base1=base1, base2=base2, d1=d1, d2=d2, h1=h1, h2=h2)

features = {
    "fc1_rowmean_step": d1[:, :, :-1].mean(axis=2),
    "fc2_weight_change": d2[:, :, :-1],
    "fc1_bias_change": d1[:, :, -1],
    "fc2_bias_change": d2[:, :, -1],
    "fc1_centered_change": d1[:, :, :-1] - d1[:, :, :-1].mean(axis=2, keepdims=True),
}
for name, x in features.items():
    m = np.median(x, axis=0)
    norms = np.linalg.norm(x.reshape(10, -1), axis=1)
    deviations = np.linalg.norm((x-m).reshape(10, -1), axis=1)
    print(name)
    print("  magnitude:", norms)
    print("  median magnitude:", np.linalg.norm(m))
    print("  median deviations:", deviations)
print("Base norms:", np.linalg.norm(base1[:, :-1]), np.linalg.norm(base1[:, -1]),
      np.linalg.norm(base2[:, :-1]), np.linalg.norm(base2[:, -1]))
print("fc1 mean step, mean across rows:", features["fc1_rowmean_step"].mean(axis=1))
print("fc2 bias steps:\n", d2[:, :, -1])
