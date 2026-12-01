# WHY: Inspect the shapes, norms, statistics, and structure of the preloaded weights W, especially the head layers and mislabel_matrix.
import numpy as np

print("Keys in W:", sorted(W.keys()))
for k in sorted(W.keys()):
    arr = W[k]
    print(f"{k:16s} shape={str(arr.shape):18s} dtype={arr.dtype} norm={np.linalg.norm(arr):.4f} min={arr.min():.4f} max={arr.max():.4f} mean={arr.mean():.4f} std={arr.std():.4f}")

print("\nmislabel_matrix:")
print(W['mislabel_matrix'].astype(int))

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']

breeds = [
    "0:Birman", "1:Bombay", "2:BritShort", "3:GtPyrenees",
    "4:Havanese", "5:Persian", "6:Ragdoll", "7:RussBlue",
    "8:Samoyed", "9:Siamese", "10:Sphynx", "11:Wheaten"
]

print("\nfc2 row stats (per breed):")
for i, name in enumerate(breeds):
    row = fc2_w[i]
    print(f"{name:14s} | norm={np.linalg.norm(row):.4f} | mean={row.mean():+.4f} | std={row.std():.4f} | min={row.min():+.4f} | max={row.max():+.4f} | b={fc2_b[i]:+.4f}")

print("\nfc2_w cosine similarity matrix:")
norms = np.linalg.norm(fc2_w, axis=1, keepdims=True)
cos = (fc2_w @ fc2_w.T) / (norms @ norms.T)
np.set_printoptions(precision=3, suppress=True, linewidth=120)
print(cos)

print("\nfc2_w singular values:")
print(np.linalg.svd(fc2_w, compute_uv=False))

print("\nfc1_w singular values (top 30 and bottom 20):")
s1 = np.linalg.svd(fc1_w, compute_uv=False)
print("top 30:", s1[:30])
print("bottom 20:", s1[-20:])
