# WHY: Inspect shapes, value ranges, ranks, and spectra of all preloaded weight and normalisation arrays in W.
import numpy as np

print("Keys in W:", list(W.keys()))
for k, arr in W.items():
    a = np.asarray(arr)
    print(f"{k:4s}: shape={str(a.shape):10s} dtype={a.dtype} min={a.min():.6g} max={a.max():.6g} norm={np.linalg.norm(a):.6g}")

W1 = W["W1"]
W2 = W["W2"]
s1 = np.linalg.svd(W1, compute_uv=False)
s2 = np.linalg.svd(W2, compute_uv=False)
print("\nW1 singular values:", np.round(s1, 6))
print("W2 singular values (first 20):", np.round(s2[:20], 6))
print("W2 singular values (rest):", np.round(s2[20:], 6))

print("\nrank =", W["rank"], "gate =", W["gate"])
print("be1 min/max/zeros:", W["be1"].min(), W["be1"].max(), np.sum(W["be1"] == 0))
print("g1 min/max/neg:", W["g1"].min(), W["g1"].max(), np.sum(W["g1"] < 0), np.sum(W["g1"] == 0))
print("g2 min/max/neg:", W["g2"].min(), W["g2"].max(), np.sum(W["g2"] < 0), np.sum(W["g2"] == 0))
print("v1 min/max:", W["v1"].min(), W["v1"].max())
print("v2 min/max:", W["v2"].min(), W["v2"].max())
