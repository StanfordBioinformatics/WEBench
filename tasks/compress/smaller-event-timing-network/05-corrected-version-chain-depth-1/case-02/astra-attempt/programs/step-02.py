# WHY: Apply an exact positive diagonal change of coordinates to the weights,
# exposing the counter mechanisms without computing any recurrent steps.
import numpy as np
from pathlib import Path

names = ["a", "pa", "sa", "b", "pb", "sb", "c", "pc", "sc",
         "d", "pd", "sd", "e", "pe", "g", "u", "v", "q"]
order = np.array([15, 1, 11, 14, 2, 3, 10, 7, 5,
                  9, 16, 4, 17, 8, 12, 0, 6, 13])
scale = np.array([1, 1, 1/4, 4, 2, 1/32, 1/32, 1/16, 8,
                  32, 32, 1/8, 1/2, 1/4, 16, 32, 1/16, 1/2],
                 dtype=np.float64)
A = W["W"][np.ix_(order, order)] * scale[:, None] / scale[None, :]
bb = W["b"][order] * scale
C = W["V"][:, order] / scale[None, :]
z0 = W["h0"][order] * scale
for i, name in enumerate(names):
    terms = [f"{A[i,j]:g}*{names[j]}" for j in np.flatnonzero(A[i])]
    print(f"{name}' = relu({' + '.join(terms)} + ({bb[i]:g}))")
print("Readout coefficients in these coordinates:\n", C)
print("Readout bias:", W["c"])
print("Reparameterized initial-state tensor:", dict(zip(names, z0.tolist())))

Path("/work").mkdir(exist_ok=True)
np.savez("/work/normalized_parameters.npz", W=A, b=bb, V=C,
         c=W["c"], h0=z0)
np.save("/work/source_start.npy", W["h0"][None, :])
