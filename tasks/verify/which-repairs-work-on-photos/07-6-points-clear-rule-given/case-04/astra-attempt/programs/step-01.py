# WHY: Reconstruct the supplied low-rank edits and measure their deviations from the candidate median using weights only.
import numpy as np
import os
os.makedirs("/work", exist_ok=True)

A1 = np.column_stack((W["fc1_w"], W["fc1_b"]))
A2 = np.column_stack((W["fc2_w"], W["fc2_b"]))
D1 = np.stack([W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T for j in range(10)])
D2 = np.stack([W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T for j in range(10)])
H1, H2 = A1[None] + D1, A2[None] + D2
r1 = D1[:, :, :-1].mean(axis=2)
features = {
    "fc1_rowmean_step": r1,
    "fc2_weight_step": D2[:, :, :-1],
    "fc1_bias_step": D1[:, :, -1],
    "fc2_bias_step": D2[:, :, -1],
}
np.savez("/work/head_analysis.npz", A1=A1, A2=A2, D1=D1, D2=D2, H1=H1, H2=H2)

print("Source head weight/bias norms:",
      np.linalg.norm(A1[:, :-1]), np.linalg.norm(A1[:, -1]),
      np.linalg.norm(A2[:, :-1]), np.linalg.norm(A2[:, -1]))
print("j | fc1 mean-step norm | fc1 centered-step norm | fc1 bias-step norm | fc2 weight-step norm | fc2 bias-step norm")
for j in range(10):
    centered = D1[j, :, :-1] - r1[j, :, None]
    print(j, *[round(float(v), 6) for v in
               (np.linalg.norm(r1[j]), np.linalg.norm(centered),
                np.linalg.norm(D1[j, :, -1]), np.linalg.norm(D2[j, :, :-1]),
                np.linalg.norm(D2[j, :, -1]))])
print("\nDistances to elementwise median (one column per feature):")
distances = []
for name, f in features.items():
    med = np.median(f, axis=0)
    dist = np.linalg.norm((f - med).reshape(10, -1), axis=1)
    distances.append(dist)
    print(name, "median norm", round(float(np.linalg.norm(med)), 6))
distances = np.stack(distances, axis=1)
for j in range(10):
    print(j, np.round(distances[j], 6))
print("Column median distances:", np.median(distances, axis=0))
