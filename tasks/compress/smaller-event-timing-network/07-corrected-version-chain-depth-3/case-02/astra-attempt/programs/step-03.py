# WHY: Apply a positive diagonal change of coordinates and graph analysis to the weights; no recurrence is evaluated.
import numpy as np
from pathlib import Path

S = np.array([
    1/32, 1/8, 8, 1/4, 16, 8, 32, 32, 1/16, 1/2, 4, 1/4,
    32, 32, 4, 4, 1/8, 1/16, 8, 4, 16, 16, 1/8, 4
], dtype=np.float64)
A = W["W"] * S[None, :] / S[:, None]
d = W["b"] / S
C = W["V"] * S[None, :]
z0 = W["h0"] / S

live = set(np.flatnonzero(np.any(C != 0, axis=0)))
while True:
    expanded = live | set(np.flatnonzero(np.any(A[sorted(live)] != 0, axis=0)))
    if expanded == live:
        break
    live = expanded
print("Live units:", sorted(live))
print("Initial-state constants in normalized coordinates:", z0)
for i in sorted(live):
    terms = [(int(j), float(A[i,j])) for j in np.flatnonzero(A[i])]
    print(f"z{i}' = relu({terms} ; bias {d[i]})")
print("Normalized readout:")
print(C)
print("Readout bias:", W["c"])
Path("/work").mkdir(exist_ok=True)
np.savez("/work/normalized_source.npz", W=A, b=d, V=C, c=W["c"], h0=z0, scales=S)
np.save("/work/source_initial.npy", W["h0"][None, :])
