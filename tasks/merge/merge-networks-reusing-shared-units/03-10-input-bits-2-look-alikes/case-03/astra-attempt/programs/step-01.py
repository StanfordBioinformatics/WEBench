# WHY: Inspect supplied weights and find equivalent hidden-unit contributions without running either network.
import numpy as np
from pathlib import Path

print("Arrays:", list(W.keys()))
s = int(np.asarray(W["selector_bit"]).reshape(-1)[0])
print("selector_bit:", s)

for side in ("left", "right"):
    for name in ("W1", "b1", "Wo", "bo"):
        a = np.asarray(W[f"{side}_{name}"])
        print(f"{side}_{name}: shape={a.shape}, dtype={a.dtype}")
    print(f"{side} output weights:", np.asarray(W[f"{side}_Wo"]).ravel())
    print(f"{side} output bias:", np.asarray(W[f"{side}_bo"]))

A = np.vstack([W["left_W1"], np.asarray(W["left_b1"])[None, :]])
B = np.vstack([W["right_W1"], np.asarray(W["right_b1"])[None, :]])
na, nb = np.linalg.norm(A, axis=0), np.linalg.norm(B, axis=0)
print("Feature norms left:", na)
print("Feature norms right:", nb)
An = A / np.where(na > 0, na, 1)
Bn = B / np.where(nb > 0, nb, 1)
ca = na * np.asarray(W["left_Wo"]).ravel()
cb = nb * np.asarray(W["right_Wo"]).ravel()
dist = np.max(np.abs(An[:, :, None] - Bn[:, None, :]), axis=0)
print("Near-identical normalized input features (left, right, distance, output coefficients, difference):")
for i, j in np.argwhere(dist < 1e-9):
    print(int(i), int(j), float(dist[i,j]), float(ca[i]), float(cb[j]), float(abs(ca[i]-cb[j])))
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k, v in W.items()})
