# WHY: Inspect weight-only redundancy and save a local copy for subsequent algebraic compression.
import numpy as np

print(type(W))
print(list(W.keys()))
s = np.asarray(W["bn6_gamma"], dtype=np.float64) / np.sqrt(np.asarray(W["bn6_var"]) + 1e-5)
A = np.asarray(W["conv6_w"]).reshape(128, -1) * s[:, None]
b = (np.asarray(W["conv6_b"]) - np.asarray(W["bn6_mean"])) * s + np.asarray(W["bn6_beta"])
F = np.asarray(W["fc1_w"], dtype=np.float64)

for name, a in [
    ("folded conv6", A),
    ("augmented conv6", np.column_stack([A, b])),
    ("fc1", F),
    ("fc1 @ conv6", F @ A),
    ("fc2", np.asarray(W["fc2_w"])),
]:
    sv = np.linalg.svd(a, compute_uv=False)
    print(name, "singular values:", np.round(sv[:40], 5))
    print("retained squared norm:", [
        (k, float(np.sum(sv[:k]**2) / np.sum(sv**2)))
        for k in [12, 24, 36, 64]
    ])

print("folded bias:", np.round(b, 4))
print("bn6 gamma:", np.round(W["bn6_gamma"], 4))
print("bn6 beta:", np.round(W["bn6_beta"], 4))
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k, v in W.items()})
